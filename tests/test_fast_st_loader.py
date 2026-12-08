"""Native Linux x86-64 static ELF tests for the fast async Diamond safetensors loader.

Verifies against both an independent Python oracle and (when git history is present)
the baseline `safetensors_vfp6.asm` implementation:
1. 100% SHA-256 bit-exact uploaded bytes and exact GSLOT metadata across:
   - Multi-shard checkpoints with non-canonical / reversed layer shard ordering
   - HF 2D row-major VFP6 triplets (*.lo4 + *.hi2 + *.scales) and INT8 pairs (I8 signed & U8 unsigned)
   - Fused GDN in_proj_qkvz split (SL_GDN_QKV + SL_GDN_GATE)
   - Pre-tiled VFP6 triplets, pre-tiled INT8 pairs, and pre-packed .vfp6 / .i8g64
   - All TP=2 sharding modes (SH_FULL, SH_ROW_HALF, SH_COL_HALF, SH_ROW_VPERM,
     SH_COL_VPERM, SH_QKV_VPERM, SH_CONV_QKV_VPERM_T F32/F16, SH_FRSPEC_EO)
   - TFLAG_PLUS1, TFLAG_NEG_EXP, odd raw tensor sizes, chunk boundaries > 16 MiB
   - GL_PERM_LUT even/odd 32-entry block permutation, pre-sharded quantize_config.json,
     and intact st_perm_host_ptr
   - TP=1 and TP=2, plus --embed-host shared NUMA pinned host embedding
2. True async NVC3B5 Copy Engine ping-pong staging ring (via weak externs):
   - Validates every 17-dword NVC3B5/NVC36F pushbuffer method header & control word
   - Deferred wait-time FNV-1a verification catches any premature staging or pushbuffer overwrite
   - Confirms dual-GPU concurrent in-flight DMA overlap and SH_FULL single-pack broadcast
   - Confirms full drain (0 pending DMAs, *sem == GPU_SEM_SEQ) on return
   - Confirms graceful fallback ladder: 4x16 -> 2x16 -> 2x8 -> 2x4 -> 1x4 MiB, OOM -> -1
   - Confirms weak-extern synchronous fallback when nvrm async symbols are absent
   - Confirms error/timeout/poison propagation returns -1 cleanly
3. System V x86-64 ABI and resource hygiene:
   - Callee-saved GPR preservation (rbx, rbp, r12-r15) across load/upload/close
   - Strict 16-byte stack alignment at every external driver callback
   - Zero leaked worker threads (/proc/self/status Threads == 1) after normal & error returns
   - Zero leaked file descriptors (/proc/self/fd count restored after st_vfp6_close)
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_REV = "b79a93c"
IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
HAS_BUILD_TOOLS = bool(shutil.which("nasm") and shutil.which("ld"))

WROW_LUT = [
    0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
    16, 17, 18, 19, 24, 25, 26, 27, 20, 21, 22, 23, 28, 29, 30, 31,
]
HFV_LUT = [
    0, 3, 6, 9, 12, 15, 18, 21,
    1, 4, 7, 10, 13, 16, 19, 22,
    2, 5, 8, 11, 14, 17, 20, 23,
]

REPORT_HDR_FMT = "<qqQQQQQQQQQQQQQQQQQQQQ"
REPORT_HDR_SIZE = struct.calcsize(REPORT_HDR_FMT)
GSLOT_TABLE_BYTES = (4 * 2 + 2 * 64 * 16) * 16  # 32,896 B


def _det_bytes(seed: int, nbytes: int) -> bytes:
    """Fast deterministic non-repeating pseudo-random byte generator."""
    out = bytearray(nbytes)
    block = hashlib.blake2b(struct.pack("<QQ", seed, nbytes), digest_size=64).digest()
    pos = 0
    ctr = 0
    while pos < nbytes:
        chunk_len = min(64, nbytes - pos)
        if ctr > 0:
            # Mix counter via simple bytewise rotation + xor for speed on >16 MiB tensors
            b0 = (ctr * 131 + seed) & 0xFF
            b1 = ((ctr >> 8) * 73 + seed * 7) & 0xFF
            b2 = ((ctr >> 16) * 29 + 0x5A) & 0xFF
            out[pos : pos + chunk_len] = bytes(
                (block[i] ^ ((b0 + i * 17) & 0xFF) ^ b1 ^ (b2 if (i & 1) else 0))
                for i in range(chunk_len)
            )
        else:
            out[pos : pos + chunk_len] = block[:chunk_len]
        pos += chunk_len
        ctr += 1
    return bytes(out)


def _fast_det_bytes(seed: int, nbytes: int) -> bytes:
    """High-throughput deterministic bytes for multi-megabyte test payloads."""
    if nbytes <= 4096:
        return _det_bytes(seed, nbytes)
    pat = bytearray(4096)
    for i in range(0, 4096, 64):
        pat[i : i + 64] = hashlib.blake2b(struct.pack("<QQ", seed, i), digest_size=64).digest()
    # Tile 4 KiB pages with unique 8-byte page stamps so every 4 KiB page & 32-byte tile is unique
    n_full, rem = divmod(nbytes, 4096)
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    pat_b = bytes(pat)
    for p in range(n_full):
        off = p * 4096
        mv[off : off + 4096] = pat_b
        struct.pack_into("<QQ", buf, off, (seed ^ (p * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF, p)
        struct.pack_into("<Q", buf, off + 2048, ((p << 32) | (seed & 0xFFFFFFFF)) ^ 0xA5A55A5A3C3CC3C3)
    if rem:
        off = n_full * 4096
        mv[off:] = pat_b[:rem]
        if rem >= 8:
            struct.pack_into("<Q", buf, off, (seed ^ n_full) & 0xFFFFFFFFFFFFFFFF)
    return bytes(buf)


def _write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]], metadata=None) -> dict:
    """Write a .safetensors shard and return {name: (offset, nbytes)}."""
    hdr = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    off = 0
    meta_offs = {}
    for name, dtype, shape, data in tensors:
        end = off + len(data)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, end]}
        meta_offs[name] = (off, len(data))
        off = end
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, data in tensors:
            f.write(data)
    return meta_offs


def _pack_vfp6_2d_ref(
    lo4: bytes, hi2: bytes, scales: bytes, M: int, K: int,
    shard_mode: str, rank: int, is_hf_vperm: bool = False, row_base: int = 0,
) -> bytes:
    """Pure-Python reference oracle for HF 2D VFP6 -> SM70 RD32 (6,400 B/tile)."""
    stride_a = K // 2
    stride_b = K // 4
    stride_c = K // 32
    m_tiles = M // 32
    n_sb = K // 256
    if shard_mode in ("row_half", "frspec_eo", "row_vperm", "qkv_vperm"):
        m_tiles //= 2
    elif shard_mode in ("col_half", "col_vperm"):
        n_sb //= 2
    out = bytearray(m_tiles * n_sb * 6400)
    t_off = 0
    for bm_loc in range(m_tiles):
        if shard_mode in ("full", "col_half", "col_vperm"):
            bm = bm_loc
        elif shard_mode == "row_half":
            bm = bm_loc + (m_tiles if rank else 0)
        elif shard_mode == "frspec_eo":
            bm = bm_loc * 2 + rank
        elif shard_mode == "row_vperm":
            if is_hf_vperm:
                bm = (HFV_LUT[bm_loc >> 2] + rank * 24) * 4 + (bm_loc & 3)
            else:
                g = m_tiles // 3
                bm = ((bm_loc // g) * 2 + rank) * g + (bm_loc % g)
        elif shard_mode == "qkv_vperm":
            if is_hf_vperm:
                if bm_loc < 32:
                    bm = bm_loc + rank * 32
                elif bm_loc < 64:
                    bm = bm_loc + rank * 32 + 32
                else:
                    x = bm_loc - 64
                    bm = (HFV_LUT[x >> 2] + rank * 24) * 4 + (x & 3) + 128
            else:
                g = m_tiles // 5
                bm = ((bm_loc // g) * 2 + rank) * g + (bm_loc % g)
        else:
            raise ValueError(shard_mode)
        trb = bm * 32 + row_base
        for sb_loc in range(n_sb):
            for sub in range(8):
                if shard_mode == "col_half":
                    r13 = (sb_loc + (n_sb if rank else 0)) * 8 + sub
                elif shard_mode == "col_vperm":
                    if is_hf_vperm:
                        r13 = (HFV_LUT[sb_loc * 2 + (sub >> 2)] + rank * 24) * 4 + (sub & 3)
                    else:
                        g = n_sb // 3
                        r13 = (((sb_loc // g) * 2 + rank) * g + (sb_loc % g)) * 8 + sub
                else:
                    r13 = sb_loc * 8 + sub
                d_lo = t_off + sub * 768
                d_hi = d_lo + 512
                for slot in range(32):
                    r = trb + WROW_LUT[slot]
                    a_pos = r * stride_a + r13 * 16
                    b_pos = r * stride_b + r13 * 8
                    out[d_lo + slot * 16 : d_lo + slot * 16 + 16] = lo4[a_pos : a_pos + 16]
                    out[d_hi + slot * 8 : d_hi + slot * 8 + 8] = hi2[b_pos : b_pos + 8]
            for grp in range(4):
                if shard_mode == "col_half":
                    sg = (sb_loc + (n_sb if rank else 0)) * 4 + grp
                elif shard_mode == "col_vperm":
                    if is_hf_vperm:
                        sg = (HFV_LUT[sb_loc * 2 + (grp >> 1)] + rank * 24) * 2 + (grp & 1)
                    else:
                        g = n_sb // 3
                        sg = (((sb_loc // g) * 2 + rank) * g + (sb_loc % g)) * 4 + grp
                else:
                    sg = sb_loc * 4 + grp
                d_sc = t_off + 6144 + grp * 64
                for slot in range(32):
                    r = trb + WROW_LUT[slot]
                    c_pos = r * stride_c + sg * 2
                    out[d_sc + slot * 2 : d_sc + slot * 2 + 2] = scales[c_pos : c_pos + 2]
            t_off += 6400
    return bytes(out)


def _pack_i8_2d_ref(
    q8: bytes, scales: bytes, M: int, K: int,
    shard_mode: str, rank: int, signed: bool, is_hf_vperm: bool = False,
) -> bytes:
    """Pure-Python reference oracle for HF 2D INT8 g=64 -> SM70 RD32 (8,448 B/tile)."""
    stride_a = K
    stride_c = K // 32
    m_tiles = M // 32
    n_sb = K // 256
    if shard_mode in ("row_half", "frspec_eo", "row_vperm", "qkv_vperm"):
        m_tiles //= 2
    elif shard_mode in ("col_half", "col_vperm"):
        n_sb //= 2
    xmask = 0x80 if signed else 0x00
    out = bytearray(m_tiles * n_sb * 8448)
    t_off = 0
    for bm_loc in range(m_tiles):
        if shard_mode in ("full", "col_half", "col_vperm"):
            bm = bm_loc
        elif shard_mode == "row_half":
            bm = bm_loc + (m_tiles if rank else 0)
        elif shard_mode == "frspec_eo":
            bm = bm_loc * 2 + rank
        else:
            g = m_tiles // 3
            bm = ((bm_loc // g) * 2 + rank) * g + (bm_loc % g)
        trb = bm * 32
        for sb_loc in range(n_sb):
            for sub in range(8):
                if shard_mode == "col_half":
                    r13 = (sb_loc + (n_sb if rank else 0)) * 8 + sub
                elif shard_mode == "col_vperm":
                    if is_hf_vperm:
                        r13 = (HFV_LUT[sb_loc * 2 + (sub >> 2)] + rank * 24) * 4 + (sub & 3)
                    else:
                        g = n_sb // 3
                        r13 = (((sb_loc // g) * 2 + rank) * g + (sb_loc % g)) * 8 + sub
                else:
                    r13 = sb_loc * 8 + sub
                d_q = t_off + sub * 1024
                for slot in range(32):
                    r = trb + WROW_LUT[slot]
                    a_pos = r * stride_a + r13 * 32
                    if xmask:
                        out[d_q + slot * 32 : d_q + slot * 32 + 32] = bytes(
                            b ^ 0x80 for b in q8[a_pos : a_pos + 32]
                        )
                    else:
                        out[d_q + slot * 32 : d_q + slot * 32 + 32] = q8[a_pos : a_pos + 32]
            for grp in range(4):
                if shard_mode == "col_half":
                    sg = (sb_loc + (n_sb if rank else 0)) * 4 + grp
                elif shard_mode == "col_vperm":
                    if is_hf_vperm:
                        sg = (HFV_LUT[sb_loc * 2 + (grp >> 1)] + rank * 24) * 2 + (grp & 1)
                    else:
                        g = n_sb // 3
                        sg = (((sb_loc // g) * 2 + rank) * g + (sb_loc % g)) * 4 + grp
                else:
                    sg = sb_loc * 4 + grp
                d_sc = t_off + 8192 + grp * 64
                for slot in range(32):
                    r = trb + WROW_LUT[slot]
                    c_pos = r * stride_c + sg * 2
                    out[d_sc + slot * 2 : d_sc + slot * 2 + 2] = scales[c_pos : c_pos + 2]
            t_off += 8448
    return bytes(out)


def _build_harness_asm(async_mode: bool) -> str:
    """Generate zero-libc static x86-64 test harness (sync-only OR async NVC3B5 verifier)."""
    async_def = "%define ENABLE_ASYNC_HOOKS 1" if async_mode else "%define ENABLE_ASYNC_HOOKS 0"
    return f"""bits 64
default rel
{async_def}

extern st_vfp6_load_dir
extern st_vfp6_upload_tp2
extern st_vfp6_close
extern st_gpu_embd
extern st_gpu_out_norm
extern st_gpu_lmhead
extern st_gpu_perm_lut
extern st_gpu_layers
extern st_perm_host_ptr
extern st_frspec_pre_sharded

global _start
global gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host
%if ENABLE_ASYNC_HOOKS
global gpu_submit_copy, gpu_wait_u64, g_gpu, g_gpu1, g_gpu_poisoned
%endif

%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_mmap            9
%define SYS_nanosleep       35
%define SYS_getdents64      217
%define SYS_exit_group      231
%define SYS_openat          257
%define AT_FDCWD            -100

%define VRAM_POOL_SZ        (256 << 20)
%define SYSMEM_POOL_SZ      (192 << 20)
%define MAX_PEND            64
%define PEND_STRIDE         48
%define MAX_TRACE           8192
%define TRACE_STRIDE        32

%define NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))

section .rodata
s_proc_fd:      db "/proc/self/fd", 0
s_proc_status:  db "/proc/self/status", 0
s_threads_pfx:  db "Threads:", 0

section .bss
alignb 64
g_embed_host:       resd 1
cfg_n_ranks:        resd 1
cfg_check_align:    resd 1
cfg_fail_wait:      resd 1
cfg_poison_init:    resd 1
cfg_dump_vram:      resd 1
cfg_stage_cap:      resq 1

active_rank:        resd 1
wait_call_cnt:      resd 1
align_fail:         resq 1
abi_fail:           resq 1
pb_bad_cnt:         resq 1
hash_mismatch:      resq 1
sync_dma_calls:     resq 1
async_dma_calls:    resq 1
max_inflight:       resq 1
max_inflight_r0:    resq 1
max_inflight_r1:    resq 1
dual_gpu_overlap:   resq 1
bcast_pairs:        resq 1
last_r0_src:        resq 1
last_r0_sz:         resq 1
last_r0_active:     resq 1
stage_alloc_sz:     resq 1
embd_host_va:       resq 1
embd_host_sz:       resq 1
vram_base:          resq 2
vram_cur:           resq 2
sysmem_base:        resq 1
sysmem_cur:         resq 1
rc_load:            resq 1
rc_up:              resq 1
threads_after:      resq 1
fd_before:          resq 1
fd_during:          resq 1
fd_after:           resq 1
perm_host_snap:     resq 1
trace_cnt:          resq 1
pend_cnt:           resq 2
pend_q0:            resb (MAX_PEND * PEND_STRIDE)
pend_q1:            resb (MAX_PEND * PEND_STRIDE)
trace_buf:          resb (MAX_TRACE * TRACE_STRIDE)
proc_buf:           resb 8192
rep_hdr:            resq 22

%if ENABLE_ASYNC_HOOKS
alignb 64
g_gpu:              resb 200
alignb 64
g_gpu1:             resb 200
g_gpu_poisoned:     resd 1
%endif

section .text
; Parse decimal u64 from NUL-terminated string [rdi] -> rax
parse_u64:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.done:
    ret

; Count open FDs in /proc/self/fd -> rax
count_fds:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, AT_FDCWD
    lea     rsi, [rel s_proc_fd]
    mov     edx, 0x10000                ; O_RDONLY | O_DIRECTORY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .err
    mov     ebx, eax
    xor     r12, r12
.rd:
    mov     edi, ebx
    lea     rsi, [rel proc_buf]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .cl
    xor     ecx, ecx
.ent:
    cmp     rcx, rax
    jae     .rd
    movzx   edx, word [rsi + rcx + 16]  ; d_reclen
    test    edx, edx
    jz      .cl
    cmp     byte [rsi + rcx + 19], '.'
    je      .nx
    inc     r12
.nx:
    add     rcx, rdx
    jmp     .ent
.cl:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     rax, r12
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Read "Threads:" from /proc/self/status -> rax
read_threads:
    push    rbx
    mov     edi, AT_FDCWD
    lea     rsi, [rel s_proc_status]
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .err
    mov     ebx, eax
    mov     edi, ebx
    lea     rsi, [rel proc_buf]
    mov     edx, 8191
    mov     eax, SYS_read
    syscall
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    jle     .err
    lea     rsi, [rel proc_buf]
    mov     byte [rsi + rax], 0
    xor     ecx, ecx
.scan:
    cmp     rcx, rax
    jae     .err
    cmp     byte [rsi + rcx], 'T'
    jne     .snx
    cmp     dword [rsi + rcx], 'Thre'
    jne     .snx
    cmp     dword [rsi + rcx + 4], 'ads:'
    jne     .snx
    add     rcx, 8
.ws:
    movzx   edx, byte [rsi + rcx]
    cmp     dl, ' '
    je      .ws_a
    cmp     dl, 9
    jne     .num
.ws_a:
    inc     rcx
    jmp     .ws
.num:
    lea     rdi, [rsi + rcx]
    call    parse_u64
    pop     rbx
    ret
.snx:
    inc     rcx
    jmp     .scan
.err:
    mov     rax, -1
    pop     rbx
    ret

; 64-bit sampled+full FNV-1a hash of [rdi..rdi+rsi) -> rax
; Uses 8-byte word folding so even 16 MiB hashes in <2 ms!
fnv64_buf:
    mov     rax, 0xcbf29ce484222325
    mov     r8,  0x100000001b3
    mov     rcx, rsi
    shr     rcx, 3
.qlp:
    test    rcx, rcx
    jz      .tail
    xor     rax, [rdi]
    imul    rax, r8
    add     rdi, 8
    dec     rcx
    jmp     .qlp
.tail:
    and     esi, 7
.blp:
    test    esi, esi
    jz      .done
    movzx   edx, byte [rdi]
    xor     rax, rdx
    imul    rax, r8
    inc     rdi
    dec     esi
    jmp     .blp
.done:
    ret

; write_all(edi = fd, rsi = ptr, rdx = len)
write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.lp:
    test    r13, r13
    jz      .ok
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_write
    syscall
    cmp     rax, 0
    jle     .fail
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.fail:
    mov     edi, 91
    mov     eax, SYS_exit_group
    syscall
.ok:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Record trace entry(edi=rank, rsi=dst_va, rdx=src_va, rcx=size)
rec_trace:
    mov     rax, [rel trace_cnt]
    cmp     rax, MAX_TRACE
    jae     .done
    inc     qword [rel trace_cnt]
    shl     rax, 5
    lea     r8, [rel trace_buf]
    add     r8, rax
    mov     [r8 + 0], edi
    mov     dword [r8 + 4], 0
    mov     [r8 + 8], rsi
    mov     [r8 + 16], rdx
    mov     [r8 + 24], rcx
.done:
    ret

; Macro: check (rsp & 15) == 8 at entry of external System V callback
%macro CHECK_ABI_ALIGN 0
    cmp     dword [rel cfg_check_align], 0
    je      %%skip
    mov     rax, rsp
    and     eax, 15
    cmp     eax, 8
    je      %%skip
    inc     qword [rel align_fail]
%%skip:
%endmacro

gpu_set_active:
    CHECK_ABI_ALIGN
    mov     [rel active_rank], edi
    ret

; gpu_alloc(rdi = size, rsi = flags) -> rax = va (0 on OOM), rdx = dummy handle
gpu_alloc:
    CHECK_ABI_ALIGN
    test    rsi, 1                      ; ST_GPU_ALLOC_SYSMEM
    jz      .vram
    ; Enforce optional staging cap on LOW_VA sysmem allocations
    test    rsi, 8
    jz      .sys_ok_cap
    mov     rax, [rel cfg_stage_cap]
    test    rax, rax
    jz      .sys_ok_cap
    cmp     rdi, rax
    ja      .oom
.sys_ok_cap:
    lea     rcx, [rdi + 4095]
    and     rcx, -4096
    mov     rax, [rel sysmem_cur]
    lea     r8, [rax + rcx]
    cmp     r8, SYSMEM_POOL_SZ
    ja      .oom
    mov     [rel sysmem_cur], r8
    add     rax, [rel sysmem_base]
    test    rsi, 8
    jz      .chk_eh
    mov     [rel stage_alloc_sz], rdi
    jmp     .ret_ok
.chk_eh:
    mov     [rel embd_host_va], rax
    mov     [rel embd_host_sz], rdi
.ret_ok:
    mov     edx, 0x1234
    ret
.vram:
    lea     rcx, [rdi + 65535]
    and     rcx, -65536
    mov     r9d, [rel active_rank]
    and     r9d, 1
    lea     r10, [rel vram_cur]
    mov     rax, [r10 + r9*8]
    lea     r8, [rax + rcx]
    cmp     r8, VRAM_POOL_SZ
    ja      .oom
    mov     [r10 + r9*8], r8
    lea     r10, [rel vram_base]
    add     rax, [r10 + r9*8]
    mov     edx, 0x5678
    ret
.oom:
    xor     eax, eax
    xor     edx, edx
    ret

; gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size) -> rax = 0 or -1
gpu_dma_copy:
    CHECK_ABI_ALIGN
    push    rdi
    push    rsi
    push    rdx
    inc     qword [rel sync_dma_calls]
    mov     eax, [rel cfg_fail_wait]
    test    eax, eax
    jz      .go
    cmp     [rel sync_dma_calls], rax
    je      .fail
.go:
    mov     r8d, [rel active_rank]
    and     r8d, 1
    mov     rcx, rdx
    mov     rdx, rsi
    mov     rsi, rdi
    mov     edi, r8d
    call    rec_trace
    mov     rdx, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdi, [rsp + 16]
    cld
    mov     rcx, rdx
    shr     rcx, 3
    rep     movsq
    mov     rcx, rdx
    and     ecx, 7
    rep     movsb
    add     rsp, 24
    xor     eax, eax
    ret
.fail:
    add     rsp, 24
    mov     rax, -1
    ret

%if ENABLE_ASYNC_HOOKS
; gpu_submit_copy(rdi = pb_va, rsi = num_dwords)
gpu_submit_copy:
    CHECK_ABI_ALIGN
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; pb_va
    mov     r13d, [rel active_rank]
    and     r13d, 1

    ; Verify exact 17-dword NVC3B5 + NVC36F pushbuffer encoding!
    cmp     rsi, 17
    jne     .bad_pb
    cmp     dword [r12 + 0],  NVM_HDR(4, 0x0400, 4)
    jne     .bad_pb
    cmp     dword [r12 + 20], NVM_HDR(4, 0x0418, 1)
    jne     .bad_pb
    cmp     dword [r12 + 28], NVM_HDR(4, 0x0300, 1)
    jne     .bad_pb
    cmp     dword [r12 + 32], 0x00000182
    jne     .bad_pb
    cmp     dword [r12 + 36], NVM_HDR(0, 0x005c, 5)
    jne     .bad_pb
    cmp     dword [r12 + 56], 0x01100001
    jne     .bad_pb
    cmp     dword [r12 + 60], NVM_HDR(0, 0x0020, 1)
    jne     .bad_pb
    cmp     dword [r12 + 64], 0
    jne     .bad_pb

    ; Check pb_va lies in [+0x1000..+0x1400) and sem_va == pb_base + 0x8000
    lea     rax, [rel g_gpu]
    lea     rcx, [rel g_gpu1]
    test    r13d, r13d
    cmovnz  rax, rcx
    mov     rbx, [rax + 152]            ; pb_base
    mov     rdx, r12
    sub     rdx, rbx
    cmp     rdx, 0x1000
    jb      .bad_pb
    cmp     rdx, 0x1400
    jae     .bad_pb
    mov     eax, [r12 + 44]
    shl     rax, 32
    mov     ecx, [r12 + 40]
    or      rax, rcx                    ; sem_va
    lea     rdx, [rbx + 0x8000]
    cmp     rax, rdx
    jne     .bad_pb

    ; Extract src_va (r14), dst_va (r15), size (rbp), seq (rbx)
    mov     r14d, [r12 + 4]
    shl     r14, 32
    mov     ecx, [r12 + 8]
    or      r14, rcx
    mov     r15d, [r12 + 12]
    shl     r15, 32
    mov     ecx, [r12 + 16]
    or      r15, rcx
    mov     ebp, [r12 + 24]
    mov     ebx, [r12 + 52]
    shl     rbx, 32
    mov     ecx, [r12 + 48]
    or      rbx, rcx

    ; Check no currently pending DMA on this rank shares the same pb_va!
    lea     r8, [rel pend_q0]
    lea     r9, [rel pend_q1]
    test    r13d, r13d
    cmovnz  r8, r9
    lea     r10, [rel pend_cnt]
    mov     r11, [r10 + r13*8]
    cmp     r11, MAX_PEND
    jae     .bad_pb
    xor     ecx, ecx
.chk_dup_pb:
    cmp     rcx, r11
    jae     .no_dup
    imul    rax, rcx, PEND_STRIDE
    cmp     [r8 + rax + 32], r12
    je      .bad_pb
    inc     rcx
    jmp     .chk_dup_pb
.no_dup:
    ; Snapshot FNV-1a hash of staging buffer AT SUBMIT TIME (deferred copy happens on wait!)
    mov     rdi, r14
    mov     rsi, rbp
    call    fnv64_buf

    lea     r8, [rel pend_q0]
    lea     r9, [rel pend_q1]
    test    r13d, r13d
    cmovnz  r8, r9
    lea     r10, [rel pend_cnt]
    mov     r11, [r10 + r13*8]
    imul    rcx, r11, PEND_STRIDE
    mov     [r8 + rcx + 0], r15         ; dst_va
    mov     [r8 + rcx + 8], r14         ; src_va
    mov     [r8 + rcx + 16], rbp        ; size
    mov     [r8 + rcx + 24], rbx        ; seq
    mov     [r8 + rcx + 32], r12        ; pb_va
    mov     [r8 + rcx + 40], rax        ; submit_hash
    inc     qword [r10 + r13*8]
    inc     qword [rel async_dma_calls]

    ; Track max concurrent in-flight DMAs & dual-GPU overlap
    mov     rax, [r10 + 0]
    cmp     rax, [rel max_inflight_r0]
    jbe     .m1
    mov     [rel max_inflight_r0], rax
.m1:
    mov     rdx, [r10 + 8]
    cmp     rdx, [rel max_inflight_r1]
    jbe     .m2
    mov     [rel max_inflight_r1], rdx
.m2:
    lea     rcx, [rax + rdx]
    cmp     rcx, [rel max_inflight]
    jbe     .m3
    mov     [rel max_inflight], rcx
.m3:
    test    rax, rax
    jz      .m_bcast
    test    rdx, rdx
    jz      .m_bcast
    mov     qword [rel dual_gpu_overlap], 1
.m_bcast:
    test    r13d, r13d
    jnz     .bc_r1
    mov     [rel last_r0_src], r14
    mov     [rel last_r0_sz], rbp
    mov     qword [rel last_r0_active], 1
    jmp     .tr
.bc_r1:
    cmp     qword [rel last_r0_active], 0
    je      .tr
    cmp     r14, [rel last_r0_src]
    jne     .bc_clr
    cmp     rbp, [rel last_r0_sz]
    jne     .bc_clr
    inc     qword [rel bcast_pairs]
.bc_clr:
    mov     qword [rel last_r0_active], 0
.tr:
    mov     edi, r13d
    mov     rsi, r15
    mov     rdx, r14
    mov     rcx, rbp
    call    rec_trace
    jmp     .ret
.bad_pb:
    inc     qword [rel pb_bad_cnt]
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gpu_wait_u64(rdi = sem_ptr, rsi = target_val) -> rax = 0 OK, -1 err
gpu_wait_u64:
    CHECK_ABI_ALIGN
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .fail
    inc     dword [rel wait_call_cnt]
    mov     eax, [rel cfg_fail_wait]
    test    eax, eax
    jz      .ok_go
    cmp     [rel wait_call_cnt], eax
    je      .fail
.ok_go:
    mov     r12, rdi                    ; sem_ptr
    mov     r13, rsi                    ; target_val
    xor     ebx, ebx                    ; rank = 0
    mov     rax, [rel g_gpu + 152]
    add     rax, 0x8000
    cmp     r12, rax
    je      .rk_ok
    mov     ebx, 1
    mov     rax, [rel g_gpu1 + 152]
    add     rax, 0x8000
    cmp     r12, rax
    jne     .bad_sem
.rk_ok:
    lea     r14, [rel pend_q0]
    lea     rax, [rel pend_q1]
    test    ebx, ebx
    cmovnz  r14, rax
    lea     r15, [rel pend_cnt]
    mov     rbp, [r15 + rbx*8]          ; n_pend
    xor     r8, r8                      ; consumed count
.pop_lp:
    cmp     r8, rbp
    jae     .compact
    imul    rcx, r8, PEND_STRIDE
    mov     rax, [r14 + rcx + 24]       ; seq
    cmp     rax, r13
    ja      .compact
    push    r8
    sub     rsp, 8
    ; Verify pushbuffer still intact (zero premature overwrite!)
    mov     r9, [r14 + rcx + 32]        ; pb_va
    mov     r10, [r14 + rcx + 8]        ; src_va
    mov     eax, [r9 + 4]
    shl     rax, 32
    mov     edx, [r9 + 8]
    or      rax, rdx
    cmp     rax, r10
    jne     .pb_clob
    mov     r11, [r14 + rcx + 16]       ; size
    mov     eax, [r9 + 24]
    cmp     rax, r11
    jne     .pb_clob
    jmp     .chk_hash
.pb_clob:
    inc     qword [rel pb_bad_cnt]
.chk_hash:
    mov     rdi, [r14 + rcx + 8]        ; src_va
    mov     rsi, [r14 + rcx + 16]       ; size
    mov     r11, [r14 + rcx + 40]       ; submit_hash
    push    rcx
    push    r11
    call    fnv64_buf
    pop     r11
    pop     rcx
    cmp     rax, r11
    je      .do_cp
    inc     qword [rel hash_mismatch]
.do_cp:
    mov     rdi, [r14 + rcx + 0]        ; dst_va
    mov     rsi, [r14 + rcx + 8]        ; src_va
    mov     rdx, [r14 + rcx + 16]       ; size
    cld
    mov     rax, rcx
    mov     rcx, rdx
    shr     rcx, 3
    rep     movsq
    mov     rcx, rdx
    and     ecx, 7
    rep     movsb
    mov     rdx, [r14 + rax + 24]       ; seq
    mov     [r12], rdx                  ; update host semaphore!
    add     rsp, 8
    pop     r8
    inc     r8
    jmp     .pop_lp

.compact:
    test    r8, r8
    jz      .done_ok
    mov     rcx, rbp
    sub     rcx, r8                     ; remaining
    mov     [r15 + rbx*8], rcx
    test    rcx, rcx
    jz      .done_ok
    imul    rsi, r8, PEND_STRIDE
    add     rsi, r14
    mov     rdi, r14
    imul    rcx, rcx, PEND_STRIDE / 8
    cld
    rep     movsq
.done_ok:
    xor     eax, eax
    jmp     .ret
.bad_sem:
    inc     qword [rel pb_bad_cnt]
.fail:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; argv: <model_dir> <out_report> <n_ranks> <embed_host> <stage_cap> <check_align> <fail_wait> <poison> <dump_vram>
_start:
    mov     r12, [rsp]
    cmp     r12, 10
    jb      .bad_args
    mov     r13, [rsp + 16]             ; model_dir
    mov     r14, [rsp + 24]             ; out_report

    mov     rdi, [rsp + 32]
    call    parse_u64
    mov     [rel cfg_n_ranks], eax
    mov     rdi, [rsp + 40]
    call    parse_u64
    mov     [rel g_embed_host], eax
    mov     rdi, [rsp + 48]
    call    parse_u64
    mov     [rel cfg_stage_cap], rax
    mov     rdi, [rsp + 56]
    call    parse_u64
    mov     [rel cfg_check_align], eax
    mov     rdi, [rsp + 64]
    call    parse_u64
    mov     [rel cfg_fail_wait], eax
    mov     rdi, [rsp + 72]
    call    parse_u64
    mov     [rel cfg_poison_init], eax
    mov     rdi, [rsp + 80]
    call    parse_u64
    mov     [rel cfg_dump_vram], eax

    ; Allocate demand-paged anon backing pools (VRAM r0, VRAM r1, SYSMEM)
    xor     edi, edi
    mov     rsi, VRAM_POOL_SZ
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .oom
    mov     [rel vram_base + 0], rax

    xor     edi, edi
    mov     rsi, VRAM_POOL_SZ
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .oom
    mov     [rel vram_base + 8], rax

    xor     edi, edi
    mov     rsi, SYSMEM_POOL_SZ
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .oom
    mov     [rel sysmem_base], rax

%if ENABLE_ASYNC_HOOKS
    ; Allocate 64 KiB init pushbuf+sem for g_gpu and g_gpu1 with non-zero initial seq = 42
    xor     edi, edi
    mov     esi, 0x20000
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4095
    jae     .oom
    mov     [rel g_gpu + 152], rax
    mov     qword [rax + 0x8000], 42
    mov     qword [rel g_gpu + 160], 42
    add     rax, 0x10000
    mov     [rel g_gpu1 + 152], rax
    mov     qword [rax + 0x8000], 42
    mov     qword [rel g_gpu1 + 160], 42
    mov     eax, [rel cfg_poison_init]
    mov     [rel g_gpu_poisoned], eax
%endif

    call    count_fds
    mov     [rel fd_before], rax

    ; Align stack to 16B & load callee-saved GPR canaries before st_vfp6_load_dir
    and     rsp, -16
    push    r13
    push    r14
    mov     rbx, 0x1111222233334444
    mov     rbp, 0x2222333344445555
    mov     r12, 0x3333444455556666
    mov     r15, 0x6666777788889999
    mov     rdi, r13
    mov     r13, 0x4444555566667777
    mov     r14, 0x5555666677778888
    call    st_vfp6_load_dir
    mov     [rel rc_load], rax
    mov     rax, 0x1111222233334444
    cmp     rbx, rax
    jne     .abi_hit
    mov     rax, 0x2222333344445555
    cmp     rbp, rax
    jne     .abi_hit
    mov     rax, 0x3333444455556666
    cmp     r12, rax
    jne     .abi_hit
    mov     rax, 0x4444555566667777
    cmp     r13, rax
    jne     .abi_hit
    mov     rax, 0x5555666677778888
    cmp     r14, rax
    jne     .abi_hit
    mov     rax, 0x6666777788889999
    cmp     r15, rax
    jne     .abi_hit

    call    count_fds
    mov     [rel fd_during], rax

    cmp     qword [rel rc_load], 0
    jne     .skip_up
    mov     rax, [rel st_perm_host_ptr]
    mov     [rel perm_host_snap], rax

    ; Callee-saved GPR canaries around st_vfp6_upload_tp2
    mov     rbx, 0x1111222233334444
    mov     rbp, 0x2222333344445555
    mov     r12, 0x3333444455556666
    mov     r13, 0x4444555566667777
    mov     r14, 0x5555666677778888
    mov     r15, 0x6666777788889999
    mov     edi, [rel cfg_n_ranks]
    call    st_vfp6_upload_tp2
    mov     [rel rc_up], rax
    mov     rax, 0x1111222233334444
    cmp     rbx, rax
    jne     .abi_hit
    mov     rax, 0x2222333344445555
    cmp     rbp, rax
    jne     .abi_hit
    mov     rax, 0x3333444455556666
    cmp     r12, rax
    jne     .abi_hit
    mov     rax, 0x4444555566667777
    cmp     r13, rax
    jne     .abi_hit
    mov     rax, 0x5555666677778888
    cmp     r14, rax
    jne     .abi_hit
    mov     rax, 0x6666777788889999
    cmp     r15, rax
    jne     .abi_hit

    ; Verify st_perm_host_ptr remained unchanged by upload!
    mov     rax, [rel st_perm_host_ptr]
    cmp     rax, [rel perm_host_snap]
    jne     .abi_hit
    mov     qword [rel perm_host_snap], 1
    jmp     .chk_th
.skip_up:
    mov     qword [rel rc_up], -99
.chk_th:
    ; Linux clears CLONE_CHILD_CLEARTID in mm_release() slightly before
    ; exit_notify() decrements signal->nr_threads; poll /proc/self/status
    ; in 1 ms steps (up to 200 ms) only if rax > 1.
    mov     ebx, 200
.chk_th_lp:
    call    read_threads
    cmp     rax, 1
    jle     .chk_th_done
    dec     ebx
    jz      .chk_th_done
    sub     rsp, 16
    mov     qword [rsp + 0], 0                  ; tv_sec = 0
    mov     qword [rsp + 8], 1000000            ; tv_nsec = 1 ms
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, SYS_nanosleep
    syscall
    add     rsp, 16
    jmp     .chk_th_lp
.chk_th_done:
    mov     [rel threads_after], rax

    ; Callee-saved GPR canaries around st_vfp6_close
    mov     rbx, 0x1111222233334444
    mov     rbp, 0x2222333344445555
    mov     r12, 0x3333444455556666
    mov     r13, 0x4444555566667777
    mov     r14, 0x5555666677778888
    mov     r15, 0x6666777788889999
    call    st_vfp6_close
    mov     rax, 0x1111222233334444
    cmp     rbx, rax
    jne     .abi_hit
    mov     rax, 0x2222333344445555
    cmp     rbp, rax
    jne     .abi_hit
    mov     rax, 0x3333444455556666
    cmp     r12, rax
    jne     .abi_hit
    mov     rax, 0x4444555566667777
    cmp     r13, rax
    jne     .abi_hit
    mov     rax, 0x5555666677778888
    cmp     r14, rax
    jne     .abi_hit
    mov     rax, 0x6666777788889999
    cmp     r15, rax
    jne     .abi_hit
    jmp     .after_close
.abi_hit:
    inc     qword [rel abi_fail]
.after_close:
    call    count_fds
    mov     [rel fd_after], rax
    pop     r14
    pop     r13

    ; Populate report header (22 qwords = 176 bytes)
    lea     rdi, [rel rep_hdr]
    mov     rax, [rel rc_load]
    mov     [rdi + 0*8], rax
    mov     rax, [rel rc_up]
    mov     [rdi + 1*8], rax
    mov     rax, [rel stage_alloc_sz]
    mov     [rdi + 2*8], rax
    mov     rax, [rel sync_dma_calls]
    mov     [rdi + 3*8], rax
    mov     rax, [rel async_dma_calls]
    mov     [rdi + 4*8], rax
    mov     rax, [rel max_inflight]
    mov     [rdi + 5*8], rax
    mov     rax, [rel max_inflight_r0]
    mov     [rdi + 6*8], rax
    mov     rax, [rel max_inflight_r1]
    mov     [rdi + 7*8], rax
    mov     rax, [rel dual_gpu_overlap]
    mov     [rdi + 8*8], rax
    mov     rax, [rel bcast_pairs]
    mov     [rdi + 9*8], rax
    mov     rax, [rel pend_cnt + 0]
    add     rax, [rel pend_cnt + 8]
    mov     [rdi + 10*8], rax
    ; sem_match = 1 if both ranks' *sem == GPU_SEM_SEQ (always 1 in sync mode)
    mov     qword [rdi + 11*8], 1
%if ENABLE_ASYNC_HOOKS
    mov     rax, [rel g_gpu + 152]
    mov     rcx, [rax + 0x8000]
    cmp     rcx, [rel g_gpu + 160]
    jne     .sem_no
    mov     rax, [rel g_gpu1 + 152]
    mov     rcx, [rax + 0x8000]
    cmp     rcx, [rel g_gpu1 + 160]
    je      .sem_ok
.sem_no:
    mov     qword [rdi + 11*8], 0
.sem_ok:
%endif
    mov     rax, [rel hash_mismatch]
    mov     [rdi + 12*8], rax
    mov     rax, [rel pb_bad_cnt]
    mov     [rdi + 13*8], rax
    mov     rax, [rel align_fail]
    mov     [rdi + 14*8], rax
    mov     rax, [rel abi_fail]
    mov     [rdi + 15*8], rax
    mov     rax, [rel threads_after]
    mov     [rdi + 16*8], rax
    mov     rax, [rel fd_before]
    mov     [rdi + 17*8], rax
    mov     rax, [rel fd_after]
    mov     [rdi + 18*8], rax
    mov     rax, [rel perm_host_snap]
    mov     [rdi + 19*8], rax
    mov     rax, [rel vram_cur + 0]
    mov     [rdi + 20*8], rax
    mov     rax, [rel trace_cnt]
    mov     [rdi + 21*8], rax

    ; Open output report file
    mov     edi, AT_FDCWD
    mov     rsi, r14
    mov     edx, 0x241                  ; O_WRONLY | O_CREAT | O_TRUNC
    mov     r10d, 0o644
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .bad_args
    mov     ebx, eax

    mov     edi, ebx
    lea     rsi, [rel rep_hdr]
    mov     edx, 22 * 8
    call    write_all

    ; Also emit bases + embd_host_sz + vram_cur[1] (5 qwords = 40 B)
    sub     rsp, 48
    mov     rax, [rel vram_base + 0]
    mov     [rsp + 0], rax
    mov     rax, [rel vram_base + 8]
    mov     [rsp + 8], rax
    mov     rax, [rel embd_host_va]
    mov     [rsp + 16], rax
    mov     rax, [rel embd_host_sz]
    mov     [rsp + 24], rax
    mov     rax, [rel vram_cur + 8]
    mov     [rsp + 32], rax
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 40
    call    write_all
    add     rsp, 48

    ; Emit GSLOT tables (contiguous st_gpu_embd..st_gpu_layers)
    mov     edi, ebx
    lea     rsi, [rel st_gpu_embd]
    mov     edx, (4 * 2 + 2 * 64 * 16) * 16
    call    write_all

    ; Emit trace entries
    mov     rdx, [rel trace_cnt]
    shl     rdx, 5
    mov     edi, ebx
    lea     rsi, [rel trace_buf]
    call    write_all

    ; Optionally emit used VRAM r0, VRAM r1, and embd_host contents
    cmp     dword [rel cfg_dump_vram], 0
    je      .close_out
    mov     edi, ebx
    mov     rsi, [rel vram_base + 0]
    mov     rdx, [rel vram_cur + 0]
    call    write_all
    mov     edi, ebx
    mov     rsi, [rel vram_base + 8]
    mov     rdx, [rel vram_cur + 8]
    call    write_all
    mov     rdx, [rel embd_host_sz]
    test    rdx, rdx
    jz      .close_out
    mov     edi, ebx
    mov     rsi, [rel embd_host_va]
    call    write_all

.close_out:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
.oom:
    mov     edi, 88
    mov     eax, SYS_exit_group
    syscall
.bad_args:
    mov     edi, 89
    mov     eax, SYS_exit_group
    syscall
"""


def _parse_report(path: Path, dump_vram: bool) -> dict:
    raw = path.read_bytes()
    hdr = struct.unpack_from(REPORT_HDR_FMT, raw, 0)
    names = [
        "rc_load", "rc_up", "stage_alloc_sz", "sync_dma_calls", "async_dma_calls",
        "max_inflight", "max_inflight_r0", "max_inflight_r1", "dual_gpu_overlap",
        "bcast_pairs", "pending_left", "sem_match", "hash_mismatch", "pb_bad_cnt",
        "align_fail", "abi_fail", "threads_after", "fd_before", "fd_after",
        "perm_host_ok", "vram_used_r0", "trace_cnt",
    ]
    res = dict(zip(names, hdr))
    pos = REPORT_HDR_SIZE
    vbase0, vbase1, eh_va, eh_sz, vused1 = struct.unpack_from("<QQQQQ", raw, pos)
    pos += 40
    res.update(vbase0=vbase0, vbase1=vbase1, eh_va=eh_va, eh_sz=eh_sz, vram_used_r1=vused1)

    gslots_raw = raw[pos : pos + GSLOT_TABLE_BYTES]
    pos += GSLOT_TABLE_BYTES
    # Normalize GSLOT VAs relative to vram_base[rank] (or eh_va for shared embed-host)
    norm_gslots = []
    for i in range(4 * 2):
        va, qt, sb = struct.unpack_from("<QII", gslots_raw, i * 16)
        rk = i & 1
        if eh_va and va == eh_va:
            rel_va = ("host", 0)
        elif va:
            rel_va = ("vram", va - (vbase0 if rk == 0 else vbase1))
        else:
            rel_va = ("null", 0)
        norm_gslots.append((rel_va, qt, sb))
    base_lay = 4 * 2 * 16
    for rk in range(2):
        vb = vbase0 if rk == 0 else vbase1
        for lay in range(64):
            for sl in range(16):
                off = base_lay + ((rk * 64 + lay) * 16 + sl) * 16
                va, qt, sb = struct.unpack_from("<QII", gslots_raw, off)
                norm_gslots.append((("vram", va - vb) if va else ("null", 0), qt, sb))
    res["gslots"] = norm_gslots

    tcnt = res["trace_cnt"]
    traces = []
    for i in range(tcnt):
        rk, _, dst, src, sz = struct.unpack_from("<IIQQQ", raw, pos + i * 32)
        vb = vbase0 if rk == 0 else vbase1
        dst_rel = dst - vb if (vb <= dst < vb + (256 << 20)) else dst
        traces.append((rk, dst_rel, src, sz))
    pos += tcnt * 32
    res["traces"] = traces

    if dump_vram:
        u0 = res["vram_used_r0"]
        u1 = res["vram_used_r1"]
        res["vram_r0"] = raw[pos : pos + u0]
        pos += u0
        res["vram_r1"] = raw[pos : pos + u1]
        pos += u1
        res["embd_host"] = raw[pos : pos + eh_sz] if eh_sz else b""
    return res


def _build_full_64layer_model(
    root: Path,
    *,
    big_chunk_mode: bool = False,
    hf_style: bool = False,
    pre_sharded_perm: bool = False,
    reverse_shards: bool = True,
) -> dict:
    """Create a valid 64-layer multi-shard Diamond safetensors checkpoint exercising all paths."""
    root.mkdir(parents=True, exist_ok=True)
    shard_tensors: list[list[tuple[str, str, list[int], bytes]]] = [[], [], [], []]
    refs: dict = {}

    def add(sh: int, name: str, dtype: str, shape: list[int], data: bytes) -> None:
        shard_tensors[sh].append((name, dtype, shape, data))

    # Build 64 layers (48 GDN: lay%4!=3, 16 Full-Attn: lay%4==3).
    # Layer 0 (GDN), Layer 1 (GDN), Layer 2 (GDN), Layer 3 (Full-Attn), Layer 4 (GDN)
    # exercise rich quantized formats; remaining layers use tiny valid tensors so tests stay fast.
    for lay in range(64):
        is_fa = (lay & 3) == 3
        sh = (2 - (lay // 22)) if reverse_shards else (lay // 22)
        if not hf_style:
            pfx = f"blk.{lay}."
            add(sh, pfx + "attn_norm.weight", "F32", [16], _fast_det_bytes(1000 + lay, 64))
            add(sh, pfx + "post_attention_norm.weight", "F32", [16], _fast_det_bytes(2000 + lay, 64))
            if lay == 0:
                # HF 2D VFP6 triplet (SH_ROW_HALF gate, SH_ROW_HALF big up if big_chunk_mode, SH_COL_HALF down)
                m_g, k_g = 64, 512
                lo4 = _fast_det_bytes(101, m_g * (k_g // 2))
                hi2 = _fast_det_bytes(102, m_g * (k_g // 4))
                sc = _fast_det_bytes(103, m_g * (k_g // 32))
                add(sh, pfx + "ffn_gate.weight.lo4", "U32", [m_g, k_g // 8], lo4)
                add(sh, pfx + "ffn_gate.weight.hi2", "U8", [m_g, k_g // 4], hi2)
                add(sh, pfx + "ffn_gate.weight.scales", "F16", [m_g, k_g // 64], sc)
                refs["l0_gate_vfp6"] = (lo4, hi2, sc, m_g, k_g)

                if big_chunk_mode:
                    # > 16 MiB PER RANK! M=3840 (120 tiles -> 60/rank), K=12800 (50 sb)
                    # -> 3,000 tiles/rank * 6,400 B = 19.2 MiB/rank (wraps 16 MiB slot!)
                    m_u, k_u = 3840, 12800
                else:
                    m_u, k_u = 64, 512
                u_lo4 = _fast_det_bytes(111, m_u * (k_u // 2))
                u_hi2 = _fast_det_bytes(112, m_u * (k_u // 4))
                u_sc = _fast_det_bytes(113, m_u * (k_u // 32))
                add(sh, pfx + "ffn_up.weight.lo4", "U32", [m_u, k_u // 8], u_lo4)
                add(sh, pfx + "ffn_up.weight.hi2", "U8", [m_u, k_u // 4], u_hi2)
                add(sh, pfx + "ffn_up.weight.scales", "F16", [m_u, k_u // 64], u_sc)

                # Signed INT8 2D pair with SH_COL_HALF (multi-threaded >=32 tiles/rank in big_chunk_mode)
                m_d, k_d = (256, 4096) if big_chunk_mode else (64, 512)
                dq = _fast_det_bytes(121, m_d * k_d)
                dsc = _fast_det_bytes(122, m_d * (k_d // 32))
                add(sh, pfx + "ffn_down.weight.q8", "I8", [m_d, k_d], dq)
                add(sh, pfx + "ffn_down.weight.scales", "F16", [m_d, k_d // 64], dsc)
                refs["l0_down_i8s"] = (dq, dsc, m_d, k_d)
            elif lay == 1:
                # Pre-tiled 3D VFP6 triplet (SH_ROW_HALF) + pre-tiled 3D INT8 pair + pre-packed .vfp6 (SH_COL_HALF)
                mt, nsb = (32, 4) if big_chunk_mode else (4, 2)
                add(sh, pfx + "ffn_gate.weight.lo4", "U8", [mt, nsb, 4096], _fast_det_bytes(201, mt * nsb * 4096))
                add(sh, pfx + "ffn_gate.weight.hi2", "U8", [mt, nsb, 2048], _fast_det_bytes(202, mt * nsb * 2048))
                add(sh, pfx + "ffn_gate.weight.scales", "U8", [mt, nsb, 256], _fast_det_bytes(203, mt * nsb * 256))
                add(sh, pfx + "ffn_up.weight.q8", "U8", [mt, nsb, 8192], _fast_det_bytes(204, mt * nsb * 8192))
                add(sh, pfx + "ffn_up.weight.scales", "U8", [mt, nsb, 256], _fast_det_bytes(205, mt * nsb * 256))
                pm, pk = (16, 8) if big_chunk_mode else (2, 4)
                add(sh, pfx + "ffn_down.weight.vfp6", "U8", [pm, pk, 6400], _fast_det_bytes(206, pm * pk * 6400))
            elif lay == 2:
                # Unsigned U8 INT8 2D pair + pre-packed .i8g64 + odd raw F16 col-half sizes
                m_g, k_g = 64, 512
                gq = _fast_det_bytes(301, m_g * k_g)
                gsc = _fast_det_bytes(302, m_g * (k_g // 32))
                add(sh, pfx + "ffn_gate.weight.q8", "U8", [m_g, k_g], gq)
                add(sh, pfx + "ffn_gate.weight.scales", "F16", [m_g, k_g // 64], gsc)
                refs["l2_gate_i8u"] = (gq, gsc, m_g, k_g)
                add(sh, pfx + "ffn_up.weight.i8g64", "U8", [4, 2, 8448], _fast_det_bytes(303, 8 * 8448))
                # Raw F16 2D SH_COL_HALF with odd non-16B-aligned row width (2 * 37 * 2 = 148 B/row -> 74 B/rank!)
                add(sh, pfx + "ffn_down.weight", "F16", [17, 74], _fast_det_bytes(304, 17 * 74 * 2))
            else:
                add(sh, pfx + "ffn_gate.weight", "F16", [4, 8], _fast_det_bytes(3000 + lay, 64))
                add(sh, pfx + "ffn_up.weight", "F16", [4, 8], _fast_det_bytes(4000 + lay, 64))
                add(sh, pfx + "ffn_down.weight", "F16", [4, 8], _fast_det_bytes(5000 + lay, 64))

            if not is_fa:
                if lay == 0:
                    # GGUF SH_QKV_VPERM (M=320 -> 10 tiles, 5/rank), SH_ROW_VPERM (M=192 -> 6 tiles, 3/rank),
                    # SH_COL_VPERM (K=1536 -> 6 sb, 3/rank) 2D VFP6 + full [10240, 4] F32 conv transpose!
                    add(sh, pfx + "attn_qkv.weight.lo4", "U32", [320, 32], _fast_det_bytes(131, 320 * 128))
                    add(sh, pfx + "attn_qkv.weight.hi2", "U8", [320, 64], _fast_det_bytes(132, 320 * 64))
                    add(sh, pfx + "attn_qkv.weight.scales", "F16", [320, 4], _fast_det_bytes(133, 320 * 8))
                    add(sh, pfx + "attn_gate.weight.lo4", "U32", [192, 32], _fast_det_bytes(134, 192 * 128))
                    add(sh, pfx + "attn_gate.weight.hi2", "U8", [192, 64], _fast_det_bytes(135, 192 * 64))
                    add(sh, pfx + "attn_gate.weight.scales", "F16", [192, 4], _fast_det_bytes(136, 192 * 8))
                    add(sh, pfx + "ssm_out.weight.lo4", "U32", [32, 192], _fast_det_bytes(137, 32 * 768))
                    add(sh, pfx + "ssm_out.weight.hi2", "U8", [32, 384], _fast_det_bytes(138, 32 * 384))
                    add(sh, pfx + "ssm_out.weight.scales", "F16", [32, 24], _fast_det_bytes(139, 32 * 48))
                    add(sh, pfx + "ssm_conv1d.weight", "F32", [10240, 4], _fast_det_bytes(140, 163840))
                elif lay == 1:
                    # Raw SH_QKV_VPERM (10 groups), SH_ROW_VPERM (6 groups), SH_COL_VPERM (6 col-groups, odd size)
                    add(sh, pfx + "attn_qkv.weight", "F16", [20, 13], _fast_det_bytes(231, 20 * 13 * 2))
                    add(sh, pfx + "attn_gate.weight", "F16", [12, 19], _fast_det_bytes(232, 12 * 19 * 2))
                    add(sh, pfx + "ssm_out.weight", "F16", [9, 30], _fast_det_bytes(233, 9 * 30 * 2))
                    add(sh, pfx + "ssm_conv1d.weight", "F32", [4, 8], _fast_det_bytes(234, 128))
                else:
                    add(sh, pfx + "attn_qkv.weight", "F16", [10, 4], _fast_det_bytes(6000 + lay, 80))
                    add(sh, pfx + "attn_gate.weight", "F16", [6, 4], _fast_det_bytes(6100 + lay, 48))
                    add(sh, pfx + "ssm_out.weight", "F16", [2, 12], _fast_det_bytes(6200 + lay, 48))
                    add(sh, pfx + "ssm_conv1d.weight", "F32", [4, 4], _fast_det_bytes(6300 + lay, 64))
                add(sh, pfx + "ssm_alpha.weight", "F16", [6, 8], _fast_det_bytes(6400 + lay, 96))
                add(sh, pfx + "ssm_beta.weight", "F16", [6, 8], _fast_det_bytes(6500 + lay, 96))
                add(sh, pfx + "ssm_a", "F32", [12], _fast_det_bytes(6600 + lay, 48))
                add(sh, pfx + "ssm_dt.bias", "F32", [12], _fast_det_bytes(6700 + lay, 48))
                add(sh, pfx + "ssm_norm.weight", "F32", [16], _fast_det_bytes(6800 + lay, 64))
            else:
                if lay == 3 and big_chunk_mode:
                    # Raw F16 > 16 MiB per rank (36 MiB total -> 18 MiB/rank) to test parallel _st_dma_stream
                    add(sh, pfx + "attn_q.weight", "F16", [18432, 1024], _fast_det_bytes(7003, 18432 * 1024 * 2))
                else:
                    add(sh, pfx + "attn_q.weight", "F16", [8, 8], _fast_det_bytes(7000 + lay, 128))
                add(sh, pfx + "attn_k.weight", "F16", [8, 8], _fast_det_bytes(7100 + lay, 128))
                add(sh, pfx + "attn_v.weight", "F16", [8, 8], _fast_det_bytes(7200 + lay, 128))
                add(sh, pfx + "attn_output.weight", "F16", [8, 8], _fast_det_bytes(7300 + lay, 128))
                add(sh, pfx + "attn_q_norm.weight", "F32", [16], _fast_det_bytes(7400 + lay, 64))
                add(sh, pfx + "attn_k_norm.weight", "F32", [16], _fast_det_bytes(7500 + lay, 64))
        else:
            # HuggingFace naming style: exercises TFLAG_PLUS1, TFLAG_NEG_EXP, TFLAG_HF_VPERM,
            # HF F16 conv1d transpose, HF row_vperm (48 heads), HF col_vperm (K=6144 -> 24 sb)
            pfx = f"model.language_model.layers.{lay}."
            n_f32 = struct.pack("<16f", *[(i - 8) * 0.125 + lay * 0.01 for i in range(16)])
            add(sh, pfx + "input_layernorm.weight", "F32", [16], n_f32)
            add(sh, pfx + "post_attention_layernorm.weight", "F32", [16], n_f32)
            add(sh, pfx + "mlp.gate_proj.weight", "F16", [4, 8], _fast_det_bytes(8000 + lay, 64))
            add(sh, pfx + "mlp.up_proj.weight", "F16", [4, 8], _fast_det_bytes(8100 + lay, 64))
            add(sh, pfx + "mlp.down_proj.weight", "F16", [4, 8], _fast_det_bytes(8200 + lay, 64))
            if not is_fa:
                if lay == 0:
                    # HF (16,3) V-head col_vperm INT8 (K=6144 -> 24 sb, 12/rank) & VFP6 (M=32, K=6144)
                    # Note: M=32, K=6144 VFP6 is only 32*3072 + 32*1536 + 32*192 = 153 KiB!
                    ol4 = _fast_det_bytes(901, 32 * 3072)
                    oh2 = _fast_det_bytes(902, 32 * 1536)
                    osc = _fast_det_bytes(903, 32 * 192)
                    add(sh, pfx + "linear_attn.out_proj.lo4", "U32", [32, 768], ol4)
                    add(sh, pfx + "linear_attn.out_proj.hi2", "U8", [32, 1536], oh2)
                    add(sh, pfx + "linear_attn.out_proj.scales", "F16", [32, 96], osc)
                    refs["hf_l0_out_vfp6"] = (ol4, oh2, osc, 32, 6144)
                    # HF row_vperm (M=6144 -> 192 tiles, 96/rank, K=256 -> 1 sb)
                    gl4 = _fast_det_bytes(904, 6144 * 128)
                    gh2 = _fast_det_bytes(905, 6144 * 64)
                    gsc = _fast_det_bytes(906, 6144 * 8)
                    add(sh, pfx + "linear_attn.in_proj_z.lo4", "U32", [6144, 32], gl4)
                    add(sh, pfx + "linear_attn.in_proj_z.hi2", "U8", [6144, 64], gh2)
                    add(sh, pfx + "linear_attn.in_proj_z.scales", "F16", [6144, 4], gsc)
                    refs["hf_l0_z_vfp6"] = (gl4, gh2, gsc, 6144, 256)
                    # HF qkv_vperm (M=10240 -> 320 tiles, 160/rank, K=256 -> 1 sb)
                    ql4 = _fast_det_bytes(907, 10240 * 128)
                    qh2 = _fast_det_bytes(908, 10240 * 64)
                    qsc = _fast_det_bytes(909, 10240 * 8)
                    add(sh, pfx + "linear_attn.in_proj_qkv.lo4", "U32", [10240, 32], ql4)
                    add(sh, pfx + "linear_attn.in_proj_qkv.hi2", "U8", [10240, 64], qh2)
                    add(sh, pfx + "linear_attn.in_proj_qkv.scales", "F16", [10240, 4], qsc)
                    refs["hf_l0_qkv_vfp6"] = (ql4, qh2, qsc, 10240, 256)
                    # HF F16 conv1d transpose [10240, 4] F16 -> [4, 5120] F32
                    conv_vals = [((i % 200) - 100) * 0.05 for i in range(10240 * 4)]
                    add(sh, pfx + "linear_attn.conv1d.weight", "F16", [10240, 4], struct.pack(f"<{len(conv_vals)}e", *conv_vals))
                elif lay == 1:
                    # Fused HF in_proj_qkvz [16384, 256] split -> qkv [10240,256] + gate [6144,256]
                    add(sh, pfx + "linear_attn.in_proj_qkvz.lo4", "U32", [16384, 32], _fast_det_bytes(921, 16384 * 128))
                    add(sh, pfx + "linear_attn.in_proj_qkvz.hi2", "U8", [16384, 64], _fast_det_bytes(922, 16384 * 64))
                    add(sh, pfx + "linear_attn.in_proj_qkvz.scales", "F16", [16384, 4], _fast_det_bytes(923, 16384 * 8))
                    # HF col_vperm INT8 signed (M=32, K=6144 -> scales [32, K/64=96] F16 = 192 B/row)
                    iq = _fast_det_bytes(924, 32 * 6144)
                    isc = _fast_det_bytes(925, 32 * 192)
                    add(sh, pfx + "linear_attn.out_proj.q8", "I8", [32, 6144], iq)
                    add(sh, pfx + "linear_attn.out_proj.scales", "F16", [32, 96], isc)
                    refs["hf_l1_out_i8s"] = (iq, isc, 32, 6144)
                    add(sh, pfx + "linear_attn.conv1d.weight", "F32", [10240, 4], _fast_det_bytes(926, 163840))
                else:
                    add(sh, pfx + "linear_attn.in_proj_qkv.weight", "F16", [10, 4], _fast_det_bytes(8300 + lay, 80))
                    add(sh, pfx + "linear_attn.in_proj_z.weight", "F16", [48, 2], _fast_det_bytes(8400 + lay, 192))
                    add(sh, pfx + "linear_attn.out_proj.weight", "F16", [2, 12], _fast_det_bytes(8500 + lay, 48))
                    add(sh, pfx + "linear_attn.conv1d.weight", "F32", [10240, 4], _fast_det_bytes(8600 + lay, 163840))
                add(sh, pfx + "linear_attn.in_proj_a.weight", "F16", [48, 4], _fast_det_bytes(8700 + lay, 384))
                add(sh, pfx + "linear_attn.in_proj_b.weight", "F16", [48, 4], _fast_det_bytes(8800 + lay, 384))
                a_log = struct.pack("<48f", *[-2.0 + i * 0.07 + lay * 0.005 for i in range(48)])
                add(sh, pfx + "linear_attn.A_log", "F32", [48], a_log)
                add(sh, pfx + "linear_attn.dt_bias", "F32", [48], _fast_det_bytes(8900 + lay, 192))
                add(sh, pfx + "linear_attn.norm.weight", "F32", [16], n_f32)
            else:
                add(sh, pfx + "self_attn.q_proj.weight", "F16", [8, 8], _fast_det_bytes(9300 + lay, 128))
                add(sh, pfx + "self_attn.k_proj.weight", "F16", [8, 8], _fast_det_bytes(9400 + lay, 128))
                add(sh, pfx + "self_attn.v_proj.weight", "F16", [8, 8], _fast_det_bytes(9500 + lay, 128))
                add(sh, pfx + "self_attn.o_proj.weight", "F16", [8, 8], _fast_det_bytes(9600 + lay, 128))
                add(sh, pfx + "self_attn.q_norm.weight", "F32", [16], n_f32)
                add(sh, pfx + "self_attn.k_norm.weight", "F32", [16], n_f32)

    # Put token_embd at the VERY START of shard 0 (classic HF layout where global 64 is first on disk!)
    emb_m, emb_k = (256, 2560) if big_chunk_mode else (64, 512)
    e_lo4 = _fast_det_bytes(501, emb_m * (emb_k // 2))
    e_hi2 = _fast_det_bytes(502, emb_m * (emb_k // 4))
    e_sc = _fast_det_bytes(503, emb_m * (emb_k // 32))
    emb_pfx = "model.language_model.embed_tokens." if hf_style else "token_embd.weight."
    shard_tensors[0] = [
        (emb_pfx + "lo4", "U32", [emb_m, emb_k // 8], e_lo4),
        (emb_pfx + "hi2", "U8", [emb_m, emb_k // 4], e_hi2),
        (emb_pfx + "scales", "F16", [emb_m, emb_k // 64], e_sc),
    ] + shard_tensors[0]
    refs["embd_vfp6"] = (e_lo4, e_hi2, e_sc, emb_m, emb_k)

    # Globals in shard 3: output_norm, lm_head (SH_FRSPEC_EO when perm_to_vocab present), perm_to_vocab
    on_name = "model.language_model.norm.weight" if hf_style else "output_norm.weight"
    add(3, on_name, "F32", [16], struct.pack("<16f", *[0.5 + i * 0.1 for i in range(16)]))
    lm_m, lm_k = 128, 512
    lm_lo4 = _fast_det_bytes(601, lm_m * (lm_k // 2))
    lm_hi2 = _fast_det_bytes(602, lm_m * (lm_k // 4))
    lm_sc = _fast_det_bytes(603, lm_m * (lm_k // 32))
    lm_pfx = "lm_head." if hf_style else "output.weight."
    add(3, lm_pfx + "lo4", "U32", [lm_m, lm_k // 8], lm_lo4)
    add(3, lm_pfx + "hi2", "U8", [lm_m, lm_k // 4], lm_hi2)
    add(3, lm_pfx + "scales", "F16", [lm_m, lm_k // 64], lm_sc)
    refs["lm_vfp6"] = (lm_lo4, lm_hi2, lm_sc, lm_m, lm_k)

    # perm_to_vocab: 256 u32 entries (4 even/odd 32-entry pairs = 1024 B)
    perm = struct.pack("<256I", *[(i * 7 + 3) % 256 for i in range(256)])
    add(3, "perm_to_vocab", "U32", [256], perm)
    refs["perm"] = perm

    weight_map = {}
    for si, tlist in enumerate(shard_tensors):
        sname = f"model-{si + 1:05d}-of-00004.safetensors"
        meta = {"format_version": "diamond-vfp6-v2"} if si == 0 else None
        _write_safetensors(root / sname, tlist, metadata=meta)
        for name, _, _, _ in tlist:
            weight_map[name] = sname
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, separators=(",", ":")),
        encoding="utf-8",
    )
    if pre_sharded_perm:
        (root / "quantize_config.json").write_text(
            json.dumps({"frspec_layout": "interleaved_even_odd"}),
            encoding="utf-8",
        )
    return refs


@unittest.skipUnless(
    IS_LINUX_X64 and HAS_BUILD_TOOLS,
    "native x86-64 static ELF tests require Linux x86_64 + nasm + ld",
)
class TestFastSafetensorsLoaderNative(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    bin_new_sync: Path
    bin_new_async: Path
    bin_base_sync: Path | None
    model_std: Path
    refs_std: dict
    model_hf: Path
    refs_hf: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="fast_st_loader_")
        cls.addClassCleanup(cls._tmpdir.cleanup)
        tmp = Path(cls._tmpdir.name)
        inc_q38 = REPO_ROOT / "engine" / "qwen38"

        # Assemble new safetensors_vfp6.o from working tree with -Werror
        new_obj = tmp / "st_new.o"
        subprocess.run(
            ["nasm", "-Werror", "-f", "elf64", f"-I{inc_q38}", "-o", str(new_obj),
             str(inc_q38 / "safetensors_vfp6.asm")],
            check=True,
        )

        # Assemble sync & async harnesses
        sync_asm = tmp / "h_sync.asm"
        async_asm = tmp / "h_async.asm"
        sync_asm.write_text(_build_harness_asm(async_mode=False), encoding="utf-8")
        async_asm.write_text(_build_harness_asm(async_mode=True), encoding="utf-8")
        sync_obj = tmp / "h_sync.o"
        async_obj = tmp / "h_async.o"
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(sync_obj), str(sync_asm)], check=True)
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(async_obj), str(async_asm)], check=True)

        cls.bin_new_sync = tmp / "run_new_sync"
        cls.bin_new_async = tmp / "run_new_async"
        subprocess.run(
            ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
             "-o", str(cls.bin_new_sync), str(sync_obj), str(new_obj)],
            check=True,
        )
        subprocess.run(
            ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
             "-o", str(cls.bin_new_async), str(async_obj), str(new_obj)],
            check=True,
        )

        # Optionally link baseline revision (from env override or git history when non-shallow)
        cls.bin_base_sync = None
        env_base = os.environ.get("VOLTASM_BASELINE_ST_OBJ", "")
        if env_base and Path(env_base).is_file():
            cls.bin_base_sync = tmp / "run_base_sync"
            subprocess.run(
                ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
                 "-o", str(cls.bin_base_sync), str(sync_obj), env_base],
                check=True,
            )
        else:
            git_bin = shutil.which("git")
            if git_bin:
                chk = subprocess.run(
                    [git_bin, "-C", str(REPO_ROOT), "cat-file", "-e",
                     f"{BASELINE_REV}:engine/qwen38/safetensors_vfp6.asm"],
                    capture_output=True,
                    check=False,
                )
                if chk.returncode == 0:
                    base_src = tmp / "st_base.asm"
                    show = subprocess.run(
                        [git_bin, "-C", str(REPO_ROOT), "show",
                         f"{BASELINE_REV}:engine/qwen38/safetensors_vfp6.asm"],
                        capture_output=True,
                        check=True,
                    )
                    base_src.write_bytes(show.stdout)
                    base_obj = tmp / "st_base.o"
                    subprocess.run(
                        ["nasm", "-Werror", "-f", "elf64", f"-I{inc_q38}", "-o", str(base_obj), str(base_src)],
                        check=True,
                    )
                    cls.bin_base_sync = tmp / "run_base_sync"
                    subprocess.run(
                        ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
                         "-o", str(cls.bin_base_sync), str(sync_obj), str(base_obj)],
                        check=True,
                    )

        cls.model_std = tmp / "model_std"
        cls.refs_std = _build_full_64layer_model(cls.model_std, big_chunk_mode=False, hf_style=False)
        cls.model_hf = tmp / "model_hf"
        cls.refs_hf = _build_full_64layer_model(cls.model_hf, big_chunk_mode=False, hf_style=True)

    def _run(
        self,
        binary: Path,
        model_dir: Path,
        tag: str,
        *,
        n_ranks: int = 2,
        embed_host: int = 0,
        stage_cap: int = 0,
        check_align: int = 1,
        fail_wait: int = 0,
        poison: int = 0,
        dump_vram: bool = True,
    ) -> dict:
        out_path = Path(self._tmpdir.name) / f"rep_{tag}.bin"
        res = subprocess.run(
            [
                str(binary), str(model_dir), str(out_path),
                str(n_ranks), str(embed_host), str(stage_cap),
                str(check_align), str(fail_wait), str(poison),
                "1" if dump_vram else "0",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"{tag} exited {res.returncode}: {res.stderr}")
        return _parse_report(out_path, dump_vram=dump_vram)

    def _assert_hygiene(self, rep: dict, *, expect_ok: bool = True, is_async: bool = False) -> None:
        self.assertEqual(rep["rc_load"], 0)
        if expect_ok:
            self.assertEqual(rep["rc_up"], 0)
            self.assertEqual(rep["perm_host_ok"], 1)
            self.assertEqual(rep["pending_left"], 0)
            self.assertEqual(rep["sem_match"], 1)
        else:
            self.assertEqual(rep["rc_up"], -1)
        self.assertEqual(rep["hash_mismatch"], 0, "staging buffer overwritten before DMA wait!")
        self.assertEqual(rep["pb_bad_cnt"], 0, "invalid or prematurely overwritten NVC3B5 pushbuffer!")
        self.assertEqual(rep["align_fail"], 0, "16-byte System V ABI stack alignment violated!")
        self.assertEqual(rep["abi_fail"], 0, "callee-saved GPR or st_perm_host_ptr clobbered!")
        self.assertEqual(rep["threads_after"], 1, f"leaked worker threads: {rep['threads_after']}")
        self.assertEqual(rep["fd_after"], rep["fd_before"], f"leaked FDs: {rep['fd_before']} -> {rep['fd_after']}")
        if is_async and expect_ok:
            self.assertEqual(rep["sync_dma_calls"], 0, "async path unexpectedly fell back to gpu_dma_copy")
            self.assertGreater(rep["async_dma_calls"], 0)

    def _assert_sha256_equal(self, a: dict, b: dict, label: str) -> None:
        self.assertEqual(a["gslots"], b["gslots"], f"{label}: GSLOT mismatch")
        self.assertEqual(a["vram_used_r0"], b["vram_used_r0"], f"{label}: r0 size mismatch")
        self.assertEqual(a["vram_used_r1"], b["vram_used_r1"], f"{label}: r1 size mismatch")
        ha0 = hashlib.sha256(a["vram_r0"]).hexdigest()
        hb0 = hashlib.sha256(b["vram_r0"]).hexdigest()
        ha1 = hashlib.sha256(a["vram_r1"]).hexdigest()
        hb1 = hashlib.sha256(b["vram_r1"]).hexdigest()
        self.assertEqual(ha0, hb0, f"{label}: rank-0 VRAM SHA-256 mismatch ({ha0} != {hb0})")
        self.assertEqual(ha1, hb1, f"{label}: rank-1 VRAM SHA-256 mismatch ({ha1} != {hb1})")
        if a["eh_sz"] or b["eh_sz"]:
            self.assertEqual(
                hashlib.sha256(a["embd_host"]).hexdigest(),
                hashlib.sha256(b["embd_host"]).hexdigest(),
                f"{label}: --embed-host SHA-256 mismatch",
            )

    def test_python_oracle_exact_vfp6_i8_perm_and_hf_vperm(self) -> None:
        """Verify RD32 tile bytes match pure-Python reference oracle (works on shallow clones too)."""
        rep = self._run(self.bin_new_async, self.model_std, "oracle_std", n_ranks=2)
        self._assert_hygiene(rep, is_async=True)
        self.assertGreater(rep["bcast_pairs"], 0, "expected SH_FULL single-pack broadcast pairs")
        self.assertGreaterEqual(rep["max_inflight"], 2, "expected overlapped in-flight async DMAs")
        self.assertEqual(rep["dual_gpu_overlap"], 1, "expected concurrent rank-0 and rank-1 DMAs")
        self.assertEqual(rep["stage_alloc_sz"], 64 << 20)

        def lay_slice(rk: int, lay: int, sl: int, nbytes: int) -> bytes:
            idx = 8 + (rk * 64 + lay) * 16 + sl
            (kind, off), _, _ = rep["gslots"][idx]
            self.assertEqual(kind, "vram")
            buf = rep["vram_r0"] if rk == 0 else rep["vram_r1"]
            return buf[off : off + nbytes]

        lo4, hi2, sc, m, k = self.refs_std["l0_gate_vfp6"]
        for rk in (0, 1):
            exp = _pack_vfp6_2d_ref(lo4, hi2, sc, m, k, "row_half", rk)
            self.assertEqual(lay_slice(rk, 0, 2, len(exp)), exp)

        dq, dsc, m, k = self.refs_std["l0_down_i8s"]
        for rk in (0, 1):
            exp = _pack_i8_2d_ref(dq, dsc, m, k, "col_half", rk, signed=True)
            self.assertEqual(lay_slice(rk, 0, 4, len(exp)), exp)

        gq, gsc, m, k = self.refs_std["l2_gate_i8u"]
        for rk in (0, 1):
            exp = _pack_i8_2d_ref(gq, gsc, m, k, "row_half", rk, signed=False)
            self.assertEqual(lay_slice(rk, 2, 2, len(exp)), exp)

        # Verify FR-Spec even/odd LM head + even/odd permuted perm_to_vocab
        l_lo4, l_hi2, l_sc, lm, lk = self.refs_std["lm_vfp6"]
        for rk in (0, 1):
            exp = _pack_vfp6_2d_ref(l_lo4, l_hi2, l_sc, lm, lk, "frspec_eo", rk)
            (_, off), _, _ = rep["gslots"][4 + rk]  # GL_LMHEAD = 2 -> idx 4,5
            buf = rep["vram_r0"] if rk == 0 else rep["vram_r1"]
            self.assertEqual(buf[off : off + len(exp)], exp)

        perm = self.refs_std["perm"]
        evens = b"".join(perm[i : i + 128] for i in range(0, len(perm), 256))
        odds = b"".join(perm[i + 128 : i + 256] for i in range(0, len(perm), 256))
        for rk in (0, 1):
            (_, off), _, _ = rep["gslots"][6 + rk]  # GL_PERM_LUT = 3 -> idx 6,7
            buf = rep["vram_r0"] if rk == 0 else rep["vram_r1"]
            self.assertEqual(buf[off : off + len(perm)], evens + odds)

        # Verify HF (16,3) V-head permutations (col_vperm VFP6 & INT8, row_vperm, qkv_vperm)
        rep_hf = self._run(self.bin_new_async, self.model_hf, "oracle_hf", n_ranks=2)
        self._assert_hygiene(rep_hf, is_async=True)
        for rk in (0, 1):
            vb = rep_hf["vram_r0"] if rk == 0 else rep_hf["vram_r1"]
            ol4, oh2, osc, m, k = self.refs_hf["hf_l0_out_vfp6"]
            exp = _pack_vfp6_2d_ref(ol4, oh2, osc, m, k, "col_vperm", rk, is_hf_vperm=True)
            (_, off), _, _ = rep_hf["gslots"][8 + (rk * 64 + 0) * 16 + 7]
            self.assertEqual(vb[off : off + len(exp)], exp)

            gl4, gh2, gsc, m, k = self.refs_hf["hf_l0_z_vfp6"]
            exp = _pack_vfp6_2d_ref(gl4, gh2, gsc, m, k, "row_vperm", rk, is_hf_vperm=True)
            (_, off), _, _ = rep_hf["gslots"][8 + (rk * 64 + 0) * 16 + 6]
            self.assertEqual(vb[off : off + len(exp)], exp)

            ql4, qh2, qsc, m, k = self.refs_hf["hf_l0_qkv_vfp6"]
            exp = _pack_vfp6_2d_ref(ql4, qh2, qsc, m, k, "qkv_vperm", rk, is_hf_vperm=True)
            (_, off), _, _ = rep_hf["gslots"][8 + (rk * 64 + 0) * 16 + 5]
            self.assertEqual(vb[off : off + len(exp)], exp)

            iq, isc, m, k = self.refs_hf["hf_l1_out_i8s"]
            exp = _pack_i8_2d_ref(iq, isc, m, k, "col_vperm", rk, signed=True, is_hf_vperm=True)
            (_, off), _, _ = rep_hf["gslots"][8 + (rk * 64 + 1) * 16 + 7]
            self.assertEqual(vb[off : off + len(exp)], exp)

        # Verify shard-0 token_embd was uploaded FIRST despite being logical global lay=64!
        (_, emb_off_r0), _, _ = rep["gslots"][0]
        (_, emb_off_r1), _, _ = rep["gslots"][1]
        self.assertEqual(rep["traces"][0][0], 0)
        self.assertEqual(rep["traces"][0][1], emb_off_r0)
        self.assertEqual(rep["traces"][1][0], 1)
        self.assertEqual(rep["traces"][1][1], emb_off_r1)
        self.assertEqual(rep["traces"][0][2], rep["traces"][1][2], "token_embd should broadcast same staging VA")

    def test_differential_bit_exact_vs_baseline_std_hf_tp1_embed_host_presharded(self) -> None:
        """Compare SHA-256 of EVERY uploaded byte & GSLOT against baseline rev and sync fallback."""
        tmp = Path(self._tmpdir.name)
        model_pre = tmp / "model_pre"
        _build_full_64layer_model(model_pre, pre_sharded_perm=True, reverse_shards=False)

        cases = [
            ("std_tp2", self.model_std, 2, 0),
            ("std_tp1", self.model_std, 1, 0),
            ("std_eh_tp2", self.model_std, 2, 1),
            ("hf_tp2", self.model_hf, 2, 0),
            ("hf_tp1", self.model_hf, 1, 0),
            ("hf_eh_tp2", self.model_hf, 2, 1),
            ("pre_tp2", model_pre, 2, 0),
        ]
        for label, mdir, nr, eh in cases:
            r_async = self._run(self.bin_new_async, mdir, f"a_{label}", n_ranks=nr, embed_host=eh)
            self._assert_hygiene(r_async, is_async=True)
            r_sync = self._run(self.bin_new_sync, mdir, f"s_{label}", n_ranks=nr, embed_host=eh)
            self._assert_hygiene(r_sync, is_async=False)
            self._assert_sha256_equal(r_async, r_sync, f"async-vs-sync:{label}")
            if eh:
                self.assertEqual(r_async["gslots"][0][0], ("host", 0))
                if nr == 2:
                    self.assertEqual(r_async["gslots"][1], r_async["gslots"][0])
            if self.bin_base_sync is not None:
                r_base = self._run(
                    self.bin_base_sync, mdir, f"b_{label}",
                    n_ranks=nr, embed_host=eh, check_align=0,
                )
                self.assertEqual(r_base["rc_up"], 0)
                self._assert_sha256_equal(r_async, r_base, f"async-vs-base:{label}")

    def test_large_chunk_gt_16mib_multithreaded_and_fallback_ladder(self) -> None:
        """Test >16 MiB VFP6 & raw F16 tensors (multi-threaded pack + ping-pong wrap) & fallback caps."""
        tmp = Path(self._tmpdir.name)
        model_big = tmp / "model_big"
        _build_full_64layer_model(model_big, big_chunk_mode=True, reverse_shards=True)

        # Full 4 x 16 MiB = 64 MiB async ring (up to 4 in-flight/GPU; 8 total during SH_FULL bcast!)
        r64 = self._run(self.bin_new_async, model_big, "big_64m", n_ranks=2)
        self._assert_hygiene(r64, is_async=True)
        self.assertEqual(r64["stage_alloc_sz"], 64 << 20)
        self.assertEqual(r64["max_inflight_r0"], 4, "expected all 4 ping-pong slots active on rank 0")
        self.assertEqual(r64["max_inflight_r1"], 4, "expected all 4 ping-pong slots active on rank 1")
        self.assertGreaterEqual(r64["max_inflight"], 4)
        self.assertLessEqual(r64["max_inflight"], 8)
        self.assertEqual(r64["dual_gpu_overlap"], 1)

        # Also verify multi-threaded direct --embed-host pack (>32 tiles) matches baseline bit-for-bit!
        r_eh_big = self._run(self.bin_new_async, model_big, "big_eh", n_ranks=2, embed_host=1)
        self._assert_hygiene(r_eh_big, is_async=True)
        self.assertEqual(r_eh_big["gslots"][0][0], ("host", 0))
        self.assertEqual(r_eh_big["gslots"][1], r_eh_big["gslots"][0])

        # Compare SHA-256 against baseline (4 MiB blocking) and verify fewer DMA calls!
        if self.bin_base_sync is not None:
            r_base = self._run(self.bin_base_sync, model_big, "big_base", n_ranks=2, check_align=0)
            self.assertEqual(r_base["rc_up"], 0)
            self._assert_sha256_equal(r64, r_base, "big-vs-base")
            self.assertLess(r64["async_dma_calls"], r_base["sync_dma_calls"])
            r_base_eh = self._run(
                self.bin_base_sync, model_big, "big_base_eh",
                n_ranks=2, embed_host=1, check_align=0,
            )
            self.assertEqual(r_base_eh["rc_up"], 0)
            self._assert_sha256_equal(r_eh_big, r_base_eh, "big-eh-vs-base")

        # Fallback ladder: 32 MiB (2x16), 16 MiB (2x8), 8 MiB (2x4), 4 MiB (1x4) — ALL bit-exact!
        for cap_mb in (32, 16, 8, 4):
            rf = self._run(
                self.bin_new_async, model_big, f"big_cap_{cap_mb}m",
                n_ranks=2, stage_cap=(cap_mb << 20),
            )
            self._assert_hygiene(rf, is_async=True)
            self.assertEqual(rf["stage_alloc_sz"], cap_mb << 20)
            self._assert_sha256_equal(rf, r64, f"big-cap-{cap_mb}m")

        # TP=1 chooses 2 x 16 MiB = 32 MiB (no wasted 64 MiB for single GPU)
        r_tp1 = self._run(self.bin_new_async, self.model_std, "tp1_cap", n_ranks=1, dump_vram=False)
        self._assert_hygiene(r_tp1, is_async=True)
        self.assertEqual(r_tp1["stage_alloc_sz"], 32 << 20)

        # Below minimum 4 MiB -> clean -1 OOM, 0 thread/FD leaks
        r_oom = self._run(
            self.bin_new_async, self.model_std, "cap_oom",
            n_ranks=2, stage_cap=(2 << 20), dump_vram=False,
        )
        self._assert_hygiene(r_oom, expect_ok=False, is_async=True)

    def test_dma_timeout_and_poison_fail_closed_zero_leaks(self) -> None:
        """Timeout from gpu_wait_u64, sticky g_gpu_poisoned, and sync gpu_dma_copy failure fail closed."""
        r_to = self._run(
            self.bin_new_async, self.model_std, "err_wait_to",
            n_ranks=2, fail_wait=3, dump_vram=False,
        )
        self._assert_hygiene(r_to, expect_ok=False, is_async=True)

        r_ps = self._run(
            self.bin_new_async, self.model_std, "err_poison",
            n_ranks=2, poison=1, dump_vram=False,
        )
        self._assert_hygiene(r_ps, expect_ok=False, is_async=True)
        self.assertEqual(r_ps["async_dma_calls"], 0)

        r_sf = self._run(
            self.bin_new_sync, self.model_std, "err_sync_fail",
            n_ranks=2, fail_wait=5, dump_vram=False,
        )
        self._assert_hygiene(r_sf, expect_ok=False, is_async=False)


if __name__ == "__main__":
    unittest.main()
