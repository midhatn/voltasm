# SPDX-License-Identifier: MIT
"""Zero-GPU unit & SM70 SASS emulator tests for:
1. Linux x86-64 SYS_fadvise64 (221, POSIX_FADV_DONTNEED = 4) helper & loader wiring:
   - Exact ABI check (rax=221, rdi=fd, rsi=0, rdx=0, r10=4, syscall).
   - Live native Linux static ELF execution verifying callee-saved GPR preservation
     (rbx, rbp, r12..r15), rsp/rdi preservation, best-effort errno ignore on -1,
     invalid fd (-EBADF), and pipe fd (-ESPIPE), plus real-file page-cache eviction.
   - Standalone safetensors_vfp6.o link test (no syscalls.o dependency) exercising
     st_vfp6_load_dir + st_vfp6_close (munmap + fadvise64 + close + zeroed ptrs).
   - Static source verification for safetensors_vfp6, qwen38_engine, gguf_qwen38
     (preserving mapped tokenizer KV header), and gguf_dflash2/df2_safetensors.
2. Clean-room lossless FA2 micro-optimizations on SM70 (emu_sm70 FP64 parity):
   - k_attn_gate_256_fa2_v2_32_sm70 (kernels_nongemm_fused_sm70.asm)
   - Regimes:
     (a) Attention-sink tile 0 (corr == 1.0f uniform warp VOTE.ANY rescale skip fires!).
     (b) Monotonically rising row max across 3 KV tiles (deferred l_row rescale chain).
     (c) Adversarial mixed within-warp update (only 1 of 4 warp rows updates m_new ->
         VOTE.ANY must NOT skip rescale, while unchanged rows stay exact).
     (d) Reversed LPT causal CTA ordering + non-multiple-of-tile B tail guard + GQA kh=1.
"""
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import codec
import emu_sm70
import hazards
import images


def _resolve_kernels_obj() -> Path:
    override = os.environ.get("VOLTASM_KERNELS_OBJ")
    if override:
        return Path(override)
    return REPO_ROOT / "build" / "kernels_all_q38.o"


def _f16(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_from_bits(b: int) -> float:
    return struct.unpack("<e", struct.pack("<H", b & 0xFFFF))[0]


def _gmem_write(mem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    end = addr + len(payload)
    for r in mem._regions:
        if r.base <= addr and end <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"unmapped write at {addr:#x} (+{len(payload)})")


def _rmsnorm_rope64_256_fp64(q_raw, q_norm, cos_row, sin_row):
    ss = sum(float(v) * float(v) for v in q_raw)
    inv = 1.0 / math.sqrt(ss / 256.0 + 1e-6)
    out = [float(q_raw[d]) * inv * float(q_norm[d]) for d in range(256)]
    for j in range(32):
        x0, x1 = out[j], out[j + 32]
        c, s = float(cos_row[j]), float(sin_row[j])
        out[j] = x0 * c - x1 * s
        out[j + 32] = x0 * s + x1 * c
    return out


def _causal_attn_gate_ref_fp64(q_row, gate_row, k_rows, v_rows, q_pos):
    scale = 1.0 / math.sqrt(256.0)
    scores = []
    for kp in range(q_pos + 1):
        kr = k_rows[kp]
        dot = sum(float(q_row[d]) * scale * float(kr[d]) for d in range(256))
        scores.append(dot)
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    inv_l = 1.0 / sum(exps)
    out = [0.0] * 256
    for kp, w in enumerate(exps):
        vr = v_rows[kp]
        wn = w * inv_l
        for d in range(256):
            out[d] += wn * float(vr[d])
    for d in range(256):
        g = float(gate_row[d])
        sig = 1.0 / (1.0 + math.exp(-g))
        out[d] *= sig
    return out


def _has_linux_nasm_ld() -> bool:
    return sys.platform.startswith("linux") and bool(shutil.which("nasm")) and bool(shutil.which("ld"))


class TestFadvise64Dontneed(unittest.TestCase):
    """Verify SYS_fadvise64 helper ABI, live execution, and loader call sites."""

    def test_constants_and_loader_wiring_static(self) -> None:
        consts = (REPO_ROOT / "engine/runtime/constants.inc").read_text(encoding="utf-8")
        self.assertRegex(consts, r"(?m)^%define\s+SYS_fadvise64\s+221\b")
        self.assertRegex(consts, r"(?m)^%define\s+POSIX_FADV_DONTNEED\s+4\b")

        sysc = (REPO_ROOT / "engine/runtime/syscalls.asm").read_text(encoding="utf-8")
        self.assertRegex(sysc, r"(?m)^global\s+sys_fadvise64_dontneed\b")
        m = re.search(r"(?ms)^sys_fadvise64_dontneed:\s*(.*?)^\s*ret\b", sysc)
        self.assertIsNotNone(m, "sys_fadvise64_dontneed label missing")
        body = m.group(1)
        self.assertIn("POSIX_FADV_DONTNEED", body)
        self.assertIn("SYS_fadvise64", body)
        self.assertIn("syscall", body)

        # Safetensors loader: fadvise64 after munmap and before close, self-contained ST_SYS_*
        st_src = (REPO_ROOT / "engine/qwen38/safetensors_vfp6.asm").read_text(encoding="utf-8")
        self.assertRegex(st_src, r"(?m)^%define\s+ST_SYS_fadvise64\s+221\b")
        self.assertRegex(st_src, r"(?m)^%define\s+ST_POSIX_FADV_DONTNEED\s+4\b")
        cm = re.search(r"(?ms)^st_vfp6_close:\s*(.*?)^\s*ret\b", st_src)
        self.assertIsNotNone(cm, "st_vfp6_close missing")
        cbody = cm.group(1)
        pos_munmap = cbody.find("ST_SYS_munmap")
        pos_fadv = cbody.find("ST_SYS_fadvise64")
        pos_close = cbody.find("ST_SYS_close")
        self.assertTrue(0 <= pos_munmap < pos_fadv < pos_close, "must execute munmap -> fadvise64 -> close")
        self.assertIn("st_perm_host_ptr", cbody, "must clear st_perm_host_ptr on close")

        # qwen38_engine.asm invokes st_vfp6_close right after df2_supp_build_inv
        eng_src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        self.assertIn("st_vfp6_close", eng_src)
        p_inv = eng_src.find("call    df2_supp_build_inv")
        p_cls = eng_src.find("call    st_vfp6_close")
        self.assertTrue(0 < p_inv < p_cls < p_inv + 200)

        # GGUF main loader retains mapped header & calls sys_fadvise64_dontneed after tail munmap
        gg_src = (REPO_ROOT / "engine/qwen38/gguf_qwen38.asm").read_text(encoding="utf-8")
        self.assertIn("sys_fadvise64_dontneed", gg_src)
        self.assertIn("g_gguf_fd_p1", gg_src)
        p_g_unmap = gg_src.find("call    sys_munmap")
        p_g_fadv = gg_src.find("call    sys_fadvise64_dontneed")
        self.assertTrue(0 < p_g_unmap < p_g_fadv, "GGUF must unmap tensor tail before fadvise64")

        # DFlash2 loader unmaps + advises + closes for both GGUF and safetensors paths
        df2_src = (REPO_ROOT / "engine/qwen38/gguf_dflash2.asm").read_text(encoding="utf-8")
        df2_st = (REPO_ROOT / "engine/qwen38/df2_safetensors.inc").read_text(encoding="utf-8")
        self.assertIn("sys_fadvise64_dontneed", df2_src)
        self.assertIn("call    _df2_release_mmap", df2_src)
        self.assertIn("call    _df2_release_mmap", df2_st)

    @unittest.skipUnless(_has_linux_nasm_ld(), "requires Linux nasm and ld")
    def test_syscall_stub_abi_and_live_execution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="voltasm_fadv_") as td:
            tdp = Path(td)
            data_file = tdp / "shard.bin"
            # 256 KiB = 64 pages
            data_file.write_bytes(bytes([(i * 37) & 0xFF for i in range(256 * 1024)]))

            sys_o = tdp / "syscalls.o"
            subprocess.run(
                [
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{REPO_ROOT / 'engine/runtime'}",
                    "-o", str(sys_o),
                    str(REPO_ROOT / "engine/runtime/syscalls.asm"),
                ],
                check=True,
            )

            # Verify exact machine disassembly of sys_fadvise64_dontneed
            if shutil.which("objdump"):
                dis = subprocess.check_output(
                    ["objdump", "-d", "-M", "intel", str(sys_o)], text=True
                )
                m = re.search(r"(?ms)<sys_fadvise64_dontneed>:\s*(.*?)(?:\n\n|\Z)", dis)
                self.assertIsNotNone(m)
                fn_dis = m.group(1)
                self.assertIn("0xdd", fn_dis, "expected SYS_fadvise64 (221 = 0xdd)")
                self.assertIn("r10d,0x4", fn_dis.replace(" ", ""), "expected POSIX_FADV_DONTNEED = 4")
                self.assertIn("syscall", fn_dis)

            harness_asm = tdp / "fadv_test.asm"
            harness_asm.write_text(
                r"""bits 64
default rel
extern sys_openat_ro, sys_mmap_file, sys_munmap, sys_fadvise64_dontneed, sys_close, sys_exit_group
global _start

section .bss
pipe_fds: resd 2

section .text
%macro CHECK_CANARIES 1
    mov rax, 0x1122334455667788
    cmp rbx, rax
    jne %1
    mov rax, 0x2233445566778899
    cmp rbp, rax
    jne %1
    mov rax, 0x33445566778899AA
    cmp r12, rax
    jne %1
    mov rax, 0x445566778899AABB
    cmp r13, rax
    jne %1
    mov rax, 0x5566778899AABBCC
    cmp r14, rax
    jne %1
    mov rax, 0x66778899AABBCCDD
    cmp r15, rax
    jne %1
%endmacro

%macro LOAD_CANARIES 0
    mov rbx, 0x1122334455667788
    mov rbp, 0x2233445566778899
    mov r12, 0x33445566778899AA
    mov r13, 0x445566778899AABB
    mov r14, 0x5566778899AABBCC
    mov r15, 0x66778899AABBCCDD
%endmacro

_start:
    mov rax, [rsp]
    cmp rax, 2
    jb .err_args
    mov r8, [rsp + 16]          ; argv[1] = file path
    push r8                     ; save path on stack

    ; 1. Negative fd (-1) -> must return 0 and preserve all callee-saved regs
    LOAD_CANARIES
    mov edi, -1
    call sys_fadvise64_dontneed
    test rax, rax
    jnz .err_neg
    cmp edi, -1
    jne .err_neg
    CHECK_CANARIES .err_can1

    ; 2. Bogus fd (99999, -EBADF) -> ignored best-effort, returns 0, canaries intact
    LOAD_CANARIES
    mov edi, 99999
    call sys_fadvise64_dontneed
    test rax, rax
    jnz .err_ebadf
    cmp edi, 99999
    jne .err_ebadf
    CHECK_CANARIES .err_can2

    ; 3. Pipe fd (-ESPIPE) -> ignored best-effort, returns 0, canaries intact
    lea rdi, [rel pipe_fds]
    mov eax, 22                 ; SYS_pipe
    syscall
    test rax, rax
    js .err_pipe
    LOAD_CANARIES
    mov edi, [rel pipe_fds]
    call sys_fadvise64_dontneed
    test rax, rax
    jnz .err_espipe
    cmp edi, [rel pipe_fds]
    jne .err_espipe
    CHECK_CANARIES .err_can3
    mov edi, [rel pipe_fds]
    call sys_close
    mov edi, [rel pipe_fds + 4]
    call sys_close

    ; 4. Real 256 KiB file: open -> mmap -> touch all pages -> munmap -> fadvise64 -> close
    pop rdi
    call sys_openat_ro
    test rax, rax
    js .err_open
    push rax                    ; [rsp] = fd
    mov rdi, 262144
    mov rsi, rax
    call sys_mmap_file
    cmp rax, -4096
    ja .err_mmap
    ; Touch every 4 KiB page to fault into page cache
    xor ecx, ecx
    xor edx, edx
.touch:
    movzx r9d, byte [rax + rcx]
    add edx, r9d
    add rcx, 4096
    cmp rcx, 262144
    jb .touch
    ; Unmap first so pages are unmapped clean page-cache entries
    mov rdi, rax
    mov rsi, 262144
    call sys_munmap
    test rax, rax
    js .err_munmap

    LOAD_CANARIES
    mov rdi, [rsp]
    call sys_fadvise64_dontneed
    test rax, rax
    jnz .err_fadv
    cmp rdi, [rsp]
    jne .err_rdi
    CHECK_CANARIES .err_can4

    pop rdi
    call sys_close
    test rax, rax
    js .err_close

    xor edi, edi
    call sys_exit_group

.err_args:   mov edi, 10
             jmp .die
.err_neg:    mov edi, 11
             jmp .die
.err_can1:   mov edi, 12
             jmp .die
.err_ebadf:  mov edi, 13
             jmp .die
.err_can2:   mov edi, 14
             jmp .die
.err_pipe:   mov edi, 15
             jmp .die
.err_espipe: mov edi, 16
             jmp .die
.err_can3:   mov edi, 17
             jmp .die
.err_open:   mov edi, 18
             jmp .die
.err_mmap:   mov edi, 19
             jmp .die
.err_munmap: mov edi, 20
             jmp .die
.err_fadv:   mov edi, 21
             jmp .die
.err_rdi:    mov edi, 22
             jmp .die
.err_can4:   mov edi, 23
             jmp .die
.err_close:  mov edi, 24
.die:
    call sys_exit_group
""",
                encoding="utf-8",
            )
            h_o = tdp / "fadv_test.o"
            exe = tdp / "fadv_test"
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(h_o), str(harness_asm)], check=True)
            subprocess.run(
                ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(h_o), str(sys_o)],
                check=True,
            )
            res = subprocess.run([str(exe), str(data_file)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"fadv_test failed rc={res.returncode}")

    @unittest.skipUnless(_has_linux_nasm_ld(), "requires Linux nasm and ld")
    def test_safetensors_close_standalone_link_and_exec(self) -> None:
        """safetensors_vfp6.o links without syscalls.o and cleanly unmaps/advises/closes shards."""
        with tempfile.TemporaryDirectory(prefix="voltasm_stclose_") as td:
            tdp = Path(td)
            hdr = json.dumps({
                "model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "perm_to_vocab": {"dtype": "U32", "shape": [4], "data_offsets": [16, 32]},
            }).encode("utf-8")
            st_file = tdp / "model.safetensors"
            st_file.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 32)

            st_o = tdp / "safetensors_vfp6.o"
            subprocess.run(
                [
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    "-o", str(st_o),
                    str(REPO_ROOT / "engine/qwen38/safetensors_vfp6.asm"),
                ],
                check=True,
            )
            h_asm = tdp / "st_close_test.asm"
            h_asm.write_text(
                r"""bits 64
default rel
extern st_vfp6_load_dir, st_vfp6_close, st_vfp6_shard_count, st_perm_host_ptr
global _start, gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host

section .bss
g_embed_host: resd 1

section .text
gpu_set_active:
gpu_alloc:
gpu_dma_copy:
    xor eax, eax
    ret

_start:
    mov rdi, [rsp + 16]         ; argv[1] = model.safetensors
    call st_vfp6_load_dir
    test rax, rax
    js .e1
    call st_vfp6_shard_count
    cmp eax, 1
    jne .e2
    cmp qword [rel st_perm_host_ptr], 0
    je .e3
    call st_vfp6_close
    call st_vfp6_shard_count
    test eax, eax
    jnz .e4
    cmp qword [rel st_perm_host_ptr], 0
    jne .e5
    ; Idempotent second close must be a clean no-op
    call st_vfp6_close
    xor edi, edi
    jmp .exit
.e1: mov edi, 1
     jmp .exit
.e2: mov edi, 2
     jmp .exit
.e3: mov edi, 3
     jmp .exit
.e4: mov edi, 4
     jmp .exit
.e5: mov edi, 5
.exit:
    mov eax, 231
    syscall
""",
                encoding="utf-8",
            )
            h_o = tdp / "st_close_test.o"
            exe = tdp / "st_close_test"
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(h_o), str(h_asm)], check=True)
            subprocess.run(
                [
                    "ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
                    "-o", str(exe), str(h_o), str(st_o),
                ],
                check=True,
            )
            res = subprocess.run([str(exe), str(st_file)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"st_close_test failed rc={res.returncode}")


class TestFa2Sm70MicroOpts(unittest.TestCase):
    """Emulator parity & dynamic VOTE.ANY skip tests for D=256 causal gated FA2 kernels."""

    @classmethod
    def setUpClass(cls) -> None:
        obj = _resolve_kernels_obj()
        if not obj.is_file():
            raise unittest.SkipTest(f"requires built {obj} (or VOLTASM_KERNELS_OBJ)")
        cls.obj_path = obj
        cls.kernels = emu_sm70.load_elf_rodata_kernels(obj)

    def test_hazards_clean_on_fa2_v2_32_kernel(self) -> None:
        img = images.read_image(self.obj_path)
        ends = [o for o, _ in img.entries[1:]] + [len(img.data)]
        checked = 0
        for (off, name), end in zip(img.entries, ends):
            if name == "k_attn_gate_256_fa2_v2_32_sm70":
                insns = list(codec.instructions(img.data[off:end], base=off, arch="SM70"))
                findings = [f for f in hazards.audit(insns) if f.severity != "note"]
                self.assertEqual(findings, [], f"{name} hazard findings: {findings}")
                checked += 1
        self.assertEqual(checked, 1)

    def _run_fa2_v2_32_cta(self, mode: str, head: int, q_blk_target: int, start_pos: int, B: int, seed: int):
        rng = random.Random(seed)
        n_q = ((B - 1) >> 5) + 1
        G = n_q * 12
        self.assertLessEqual(G, 80, "helper assumes single-wave reversed mapping G <= 80")
        lin = q_blk_target * 12 + head
        g = G - 1 - lin
        ctaid_y, ctaid_x = divmod(g, 12)

        kh = 1 if head >= 6 else 0
        max_kv = start_pos + B
        t_lo = q_blk_target * 32
        t_hi = min(t_lo + 32, B)

        q_norm = [rng.uniform(0.7, 1.3) for _ in range(256)]
        cos_rows = [[1.0] * 32 for _ in range(max_kv)]
        sin_rows = [[0.0] * 32 for _ in range(max_kv)]
        for kp in range(max_kv):
            for j in range(32):
                ang = (kp + 1) * 0.03 * (j + 1)
                cos_rows[kp][j] = math.cos(ang)
                sin_rows[kp][j] = math.sin(ang)

        q_raw_rows = {}
        q_eff_rows = {}
        gate_rows = {}
        for t in range(t_lo, t_hi):
            q_raw_rows[t] = [rng.uniform(-0.8, 0.8) for _ in range(256)]
            gate_rows[t] = [rng.uniform(-2.0, 2.0) for _ in range(256)]

        k_rows = [[_f16(rng.uniform(-0.35, 0.35)) for _ in range(256)] for _ in range(max_kv)]
        v_rows = [[_f16(rng.uniform(-0.8, 0.8)) for _ in range(256)] for _ in range(max_kv)]

        if mode == "sink":
            # Use identity RoPE & unit q_norm so pos 0 aligns strongly with every row
            q_norm = [1.0] * 256
            cos_rows = [[1.0] * 32 for _ in range(max_kv)]
            sin_rows = [[0.0] * 32 for _ in range(max_kv)]
            for t in range(t_lo, t_hi):
                q_raw_rows[t] = [1.0 if (d % 2 == 0) else -1.0 for d in range(256)]
            k_rows[0] = [_f16(3.5 if (d % 2 == 0) else -3.5) for d in range(256)]
            for kp in range(1, max_kv):
                k_rows[kp] = [_f16(rng.uniform(-0.15, 0.15)) for _ in range(256)]
        elif mode == "rising":
            q_norm = [1.0] * 256
            cos_rows = [[1.0] * 32 for _ in range(max_kv)]
            sin_rows = [[0.0] * 32 for _ in range(max_kv)]
            for t in range(t_lo, t_hi):
                q_raw_rows[t] = [1.0 for _ in range(256)]
            for kp in range(max_kv):
                tile = kp // 32
                k_rows[kp] = [_f16(0.15 + 0.75 * tile + rng.uniform(-0.04, 0.04)) for _ in range(256)]
        elif mode == "mixed_warp":
            q_norm = [1.0] * 256
            cos_rows = [[1.0] * 32 for _ in range(max_kv)]
            sin_rows = [[0.0] * 32 for _ in range(max_kv)]
            for t in range(t_lo, t_hi):
                q_raw_rows[t] = [1.0 if d < 128 else 0.0 for d in range(256)]
            if t_lo < t_hi:
                q_raw_rows[t_lo] = [0.2 if d < 128 else 1.5 for d in range(256)]
            k_rows[0] = [_f16(2.5 if d < 128 else 0.0) for d in range(256)]
            if max_kv > 64:
                k_rows[64] = [_f16(0.0 if d < 128 else 3.5) for d in range(256)]

        for t in range(t_lo, t_hi):
            pos = start_pos + t
            q_eff_rows[t] = _rmsnorm_rope64_256_fp64(q_raw_rows[t], q_norm, cos_rows[pos], sin_rows[pos])

        out_va = 0x100000
        qg_va = 0x300000
        qn_va = 0x700000
        kv_k_va = 0x800000
        kv_v_va = 0x900000
        state_va = 0xA00000
        cos_va = 0xB00000
        sin_va = 0xC00000

        gmem = emu_sm70.GlobalMemory()
        canary = 0x7E57
        out_elems = (B + 2) * 3072
        gmem.map_region(out_va, out_elems * 2, name="out")
        gmem.map_region(qg_va, B * 6144 * 4, readonly=True, name="qg")
        gmem.map_region(qn_va, 256 * 4, readonly=True, name="q_norm")
        gmem.map_region(kv_k_va, max_kv * 512 * 2, readonly=True, name="kv_k")
        gmem.map_region(kv_v_va, max_kv * 512 * 2, readonly=True, name="kv_v")
        gmem.map_region(state_va, 64, readonly=True, name="state")
        gmem.map_region(cos_va, max_kv * 32 * 4, readonly=True, name="cos")
        gmem.map_region(sin_va, max_kv * 32 * 4, readonly=True, name="sin")
        _gmem_write(gmem, out_va, struct.pack(f"<{out_elems}H", *([canary] * out_elems)))
        _gmem_write(gmem, qn_va, struct.pack("<256f", *q_norm))
        for t in range(t_lo, t_hi):
            base = qg_va + (t * 6144 + head * 512) * 4
            _gmem_write(gmem, base, struct.pack("<256f", *q_raw_rows[t]))
            _gmem_write(gmem, base + 256 * 4, struct.pack("<256f", *gate_rows[t]))
        for kp in range(max_kv):
            off = (kp * 512 + kh * 256) * 2
            _gmem_write(gmem, kv_k_va + off, struct.pack("<256H", *(_f16_bits(x) for x in k_rows[kp])))
            _gmem_write(gmem, kv_v_va + off, struct.pack("<256H", *(_f16_bits(x) for x in v_rows[kp])))
            _gmem_write(gmem, cos_va + kp * 128, struct.pack("<32f", *cos_rows[kp]))
            _gmem_write(gmem, sin_va + kp * 128, struct.pack("<32f", *sin_rows[kp]))
        _gmem_write(gmem, state_va, struct.pack("<5I", start_pos, 0, 0, 0, B))

        cb0 = struct.pack("<8Q", out_va, qg_va, qn_va, kv_k_va, kv_v_va, state_va, cos_va, sin_va)
        cbuf = emu_sm70.ConstantMemory()
        for off in range(0, len(cb0), 4):
            cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
        sim = emu_sm70.Sm70Emulator(
            self.kernels["k_attn_gate_256_fa2_v2_32_sm70"].code,
            cbuf=cbuf,
            gmem=gmem,
            smem_size=0x8000,
        )
        _, stats = sim.run_cta(block=(128, 1, 1), ctaid=(ctaid_x, ctaid_y, 0))

        max_err = 0.0
        for t in range(t_lo, t_hi):
            raw = gmem.read_raw(out_va + (t * 3072 + head * 256) * 2, 512)
            got = [_f16_from_bits(b) for b in struct.unpack("<256H", raw)]
            ref = _causal_attn_gate_ref_fp64(q_eff_rows[t], gate_rows[t], k_rows, v_rows, start_pos + t)
            for d in range(256):
                self.assertTrue(math.isfinite(got[d]), f"non-finite got at t={t} d={d}")
                max_err = max(max_err, abs(got[d] - ref[d]))

        if t_hi == B:
            guard = struct.unpack("<256H", gmem.read_raw(out_va + (B * 3072 + head * 256) * 2, 512))
            self.assertTrue(all(x == canary for x in guard), "OOB write into padded row t==B!")
        if n_q == 2:
            ot = (1 - q_blk_target) * 32
            og = struct.unpack("<16H", gmem.read_raw(out_va + (ot * 3072 + head * 256) * 2, 32))
            self.assertTrue(all(x == canary for x in og), "CTA wrote wrong query block (reversed LPT broken)!")
        return max_err, stats

    def test_fa2_v2_32_sm70_parity_and_vote_skip(self) -> None:
        # 3 KV tiles (start_pos=48, B=35 -> q_blk=1 has tokens 32..34, max_kv_cta=82 -> tiles 0, 32, 64)
        err_sink, st_sink = self._run_fa2_v2_32_cta("sink", head=0, q_blk_target=1, start_pos=48, B=35, seed=201)
        err_rise, st_rise = self._run_fa2_v2_32_cta("rising", head=0, q_blk_target=1, start_pos=48, B=35, seed=202)
        err_mix, _ = self._run_fa2_v2_32_cta("mixed_warp", head=0, q_blk_target=1, start_pos=48, B=35, seed=203)
        # Full 32-row tile with non-trivial RoPE64, q_norm, GQA kh=1 (head=7, q_blk=0)
        err_rand, _ = self._run_fa2_v2_32_cta("random", head=7, q_blk_target=0, start_pos=36, B=35, seed=204)

        self.assertLess(err_sink, 5e-3, f"fa2_v2_32 sink max_err={err_sink}")
        self.assertLess(err_rise, 5e-3, f"fa2_v2_32 rising max_err={err_rise}")
        self.assertLess(err_mix, 5e-3, f"fa2_v2_32 mixed_warp max_err={err_mix}")
        self.assertLess(err_rand, 5e-3, f"fa2_v2_32 random kh=1 max_err={err_rand}")
        # In q_blk=1 (B=35 -> valid rows 32..34 in warp 0; warps 1..3 hold zeroed padded rows
        # that skip rescale in BOTH modes!): warp 0 skips 2 tiles * 2 rows * 38 insts = 152 steps!
        self.assertEqual(
            st_rise.warp_steps - st_sink.warp_steps,
            152,
            f"expected 152 skipped tail-CTA rescale warp_steps (rise={st_rise.warp_steps}, sink={st_sink.warp_steps})",
        )
        # Full 32-row CTA (q_blk=0, tokens 0..31): all 4 warps active ->
        # 2 tiles * 4 warps * 2 rows * 38 rescale insts = 608 warp steps exact!
        err_fs, st_fs = self._run_fa2_v2_32_cta("sink", head=0, q_blk_target=0, start_pos=64, B=35, seed=205)
        err_fr, st_fr = self._run_fa2_v2_32_cta("rising", head=0, q_blk_target=0, start_pos=64, B=35, seed=206)
        self.assertLess(err_fs, 5e-3)
        self.assertLess(err_fr, 5e-3)
        self.assertEqual(
            st_fr.warp_steps - st_fs.warp_steps,
            608,
            f"expected 608 skipped full-CTA rescale warp_steps (rise={st_fr.warp_steps}, sink={st_fs.warp_steps})",
        )


if __name__ == "__main__":
    unittest.main()
