"""End-to-end SM70 emulator and native x86-64 static ELF tests for:
1. Per-channel FP4-NoPE KV value centering (`v - mu` in pack, `+ mu` once in split-K
   reduce strictly after 1/l softmax normalization and strictly before sigmoid(gate)).
2. Exact zero-overhead bit-identity when `v_center_va == 0`.
3. Strict fail-closed `st_parse_kv_v_center_file` safetensors validation & TP=2 slicing.
4. QMDv02_02 256-byte shared-memory alignment rounding in `gpu_fill_qmd_base`.
"""
import json
import math
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (TOOLCHAIN_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import emu_sm70
import vfp6_v2_codec as v2_codec

IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
HAS_BUILD_TOOLS = bool(shutil.which("nasm") and shutil.which("ld"))


def _make_safetensors(header_obj, payload: bytes, pad_spaces: int = 0) -> bytes:
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8") + (b" " * pad_spaces)
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _run_sm70(kernels, name, grid, block, cb0_bytes, gmem, smem_size=65536):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        kernels[name].code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=smem_size,
    )
    return sim.run_grid(grid, block)


@unittest.skipUnless(
    (REPO_ROOT / "build" / "kernels_all_q38.o").is_file(),
    "requires built build/kernels_all_q38.o",
)
class TestKvValueCenteringSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(REPO_ROOT / "build" / "kernels_all_q38.o")

    def test_splitk_pack_decode_reduce_centering_and_gate_order(self) -> None:
        """Verify split-K=3 adds +mu EXACTLY ONCE after 1/l and strictly BEFORE sigmoid(gate),
        dramatically improves SQNR on large-mean V channels, respects per-head kh=0 vs kh=1,
        and preserves bit-exact identity when v_center_va == 0."""
        rng = random.Random(2026)
        ctx_len = 34       # chunk=max(16, ceil(34/3))=16 -> 3 active splits: [0..16), [16..32), [32..34)
        split_k = 3
        B_ver = 2
        start_pos = ctx_len - B_ver
        n_kh, n_qh, hd = 2, 12, 256

        # Distinct large per-head channel means mimicking deep full-attention layers (L59/L63)
        mu = [
            [v2_codec.f32_round((-40.0 if d == 0 else 24.0 if d == 17 else rng.uniform(-6.0, 6.0))) for d in range(hd)],
            [v2_codec.f32_round((28.0 if d == 0 else -35.0 if d == 17 else rng.uniform(-6.0, 6.0))) for d in range(hd)],
        ]
        k_in = [[[v2_codec.f32_round(rng.uniform(-1.0, 1.0)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(ctx_len)]
        v_res = [[[v2_codec.f32_round(rng.uniform(-0.8, 0.8)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(ctx_len)]
        v_in = [
            [[v2_codec.f32_round(mu[kh][d] + v_res[p][kh][d]) for d in range(hd)] for kh in range(n_kh)]
            for p in range(ctx_len)
        ]
        q_in = [[[v2_codec.f32_round(rng.uniform(-0.6, 0.6)) for _ in range(hd)] for _ in range(n_qh)] for _ in range(B_ver)]
        # Gate lives in qg_f32[t, qh*512 + 256 .. +512]
        qg_in = [[0.0] * (n_qh * 512) for _ in range(B_ver)]
        for t in range(B_ver):
            for qh in range(n_qh):
                for d in range(hd):
                    qg_in[t][qh * 512 + 256 + d] = v2_codec.f32_round(rng.uniform(-2.0, 2.0))

        def run_pipeline(use_mu: bool, use_gate: bool):
            mem = emu_sm70.GlobalMemory()
            k_va, v_va, mu_va = 0x100000, 0x180000, 0x1E0000
            kr_q8, kr_sc = 0x200000, 0x220000
            kn_fp4, kn_sc = 0x240000, 0x260000
            v_fp4, v_sc = 0x280000, 0x2A0000
            sk_va, q_va, qg_va, out_va = 0x300000, 0x500000, 0x580000, 0x600000

            mem.map_region(k_va, struct.pack(f"<{ctx_len * n_kh * hd}f", *[x for t in k_in for h in t for x in h]), readonly=True)
            mem.map_region(v_va, struct.pack(f"<{ctx_len * n_kh * hd}f", *[x for t in v_in for h in t for x in h]), readonly=True)
            mem.map_region(mu_va, struct.pack(f"<{n_kh * hd}f", *[x for h in mu for x in h]), readonly=True)
            mem.map_region(kr_q8, ctx_len * n_kh * 64)
            mem.map_region(kr_sc, ctx_len * n_kh * 4)
            mem.map_region(kn_fp4, ctx_len * n_kh * 96)
            mem.map_region(kn_sc, ctx_len * n_kh * 12)
            mem.map_region(v_fp4, ctx_len * n_kh * 128)
            mem.map_region(v_sc, ctx_len * n_kh * 16)
            mem.map_region(sk_va, split_k * 98304 + split_k * 8 * 12 * 8 + 4096)
            mem.map_region(q_va, struct.pack(f"<{B_ver * n_qh * hd}f", *[x for row in q_in for h in row for x in h]), readonly=True)
            mem.map_region(qg_va, struct.pack(f"<{B_ver * n_qh * 512}f", *[x for row in qg_in for x in row]), readonly=True)
            mem.map_region(out_va, B_ver * n_qh * hd * 2)

            vc_arg = mu_va if use_mu else 0
            cb_pack = struct.pack(
                "<QQQQQQQQQIIQQQQ",
                k_va, v_va, kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc,
                0, 0, ctx_len, 0, 0, 0, vc_arg,
            )
            _run_sm70(self.kernels, "k_pr7_kv_pack_fp4_nope_sm70", (n_kh, ctx_len, 1), (256, 1, 1), cb_pack, mem, smem_size=1024)

            cb_dec = struct.pack(
                "<QQQQQQQQQIII",
                sk_va, q_va, kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc,
                0, split_k, start_pos, B_ver,
            )
            _run_sm70(self.kernels, "k_pr7_flash_decode_q8rope_fp4nope_sm70", (n_qh, split_k, 1), (32, 1, 1), cb_dec, mem)

            cb_red = struct.pack(
                "<QQQQIIIIQ",
                out_va, sk_va, qg_va if use_gate else 0, 0,
                split_k, start_pos, B_ver, 0, vc_arg,
            )
            _run_sm70(self.kernels, "k_flash_decode_q8_0_64_red_sm70", (n_qh, B_ver, 1), (32, 1, 1), cb_red, mem)

            raw_out = mem.read_raw(out_va, B_ver * n_qh * hd * 2)
            raw_v = mem.read_raw(v_fp4, ctx_len * n_kh * 128) + mem.read_raw(v_sc, ctx_len * n_kh * 16)
            return raw_out, raw_v, mem, (kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc)

        # 1. Centered gated run matches exact FP32 identity: sigmoid(gate) * ((sum p_t vhat'_t) + mu)
        out_c_g, v_c_bytes, mem_c, ptrs_c = run_pipeline(use_mu=True, use_gate=True)
        # 2. Centered ungated run reuses mem_c partial split-K sums (fast & exact): (sum p_t vhat'_t) + mu
        cb_red_u = struct.pack(
            "<QQQQIIIIQ",
            0x600000, 0x300000, 0, 0,
            split_k, start_pos, B_ver, 0, 0x1E0000,
        )
        _run_sm70(self.kernels, "k_flash_decode_q8_0_64_red_sm70", (n_qh, B_ver, 1), (32, 1, 1), cb_red_u, mem_c)
        out_c_u = mem_c.read_raw(0x600000, B_ver * n_qh * hd * 2)
        # 3. Uncentered gated run (mu_ptr == 0)
        out_u_g, v_u_bytes, _, _ = run_pipeline(use_mu=False, use_gate=True)

        # Verify bit-exact V pack match against reference v_in - mu (centered) and v_in (uncentered)
        kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc = ptrs_c
        k_hat = [[None] * n_kh for _ in range(ctx_len)]
        v_hat_c = [[None] * n_kh for _ in range(ctx_len)]
        for p in range(ctx_len):
            for kh in range(n_kh):
                v_sub = [v2_codec.f32_round(v_in[p][kh][d] - mu[kh][d]) for d in range(hd)]
                exp_k, exp_vc = v2_codec.pack_kv_token_q8rope_fp4nope(k_in[p][kh], v_sub)
                _, exp_vu = v2_codec.pack_kv_token_q8rope_fp4nope(k_in[p][kh], v_in[p][kh])
                got_k = (
                    mem_c.read_raw(kr_q8 + (p * 2 + kh) * 64, 64)
                    + mem_c.read_raw(kr_sc + (p * 2 + kh) * 4, 4)
                    + mem_c.read_raw(kn_fp4 + (p * 2 + kh) * 96, 96)
                    + mem_c.read_raw(kn_sc + (p * 2 + kh) * 12, 12)
                )
                got_vc = mem_c.read_raw(v_fp4 + (p * 2 + kh) * 128, 128) + mem_c.read_raw(v_sc + (p * 2 + kh) * 16, 16)
                got_vu = (
                    v_u_bytes[(p * 2 + kh) * 128 : (p * 2 + kh + 1) * 128]
                    + v_u_bytes[ctx_len * n_kh * 128 + (p * 2 + kh) * 16 : ctx_len * n_kh * 128 + (p * 2 + kh + 1) * 16]
                )
                self.assertEqual(got_k, exp_k)
                self.assertEqual(got_vc, exp_vc)
                self.assertEqual(got_vu, exp_vu)
                k_hat[p][kh], v_hat_c[p][kh] = v2_codec.unpack_kv_token_q8rope_fp4nope(got_k, got_vc)

        got_cg = [_f16_to_f32(h) for h in struct.unpack(f"<{B_ver * n_qh * hd}H", out_c_g)]
        got_cu = [_f16_to_f32(h) for h in struct.unpack(f"<{B_ver * n_qh * hd}H", out_c_u)]
        got_ug = [_f16_to_f32(h) for h in struct.unpack(f"<{B_ver * n_qh * hd}H", out_u_g)]

        scale = 1.0 / math.sqrt(hd)
        max_rel_cg, max_rel_cu = 0.0, 0.0
        sig_pow, err_c_pow, err_u_pow = 0.0, 0.0, 0.0
        wrong_gate_err = 0.0
        for t in range(B_ver):
            n_valid = start_pos + t + 1
            for qh in range(n_qh):
                kh = qh // 6
                scores = [sum(q_in[t][qh][d] * k_hat[p][kh][d] for d in range(hd)) * scale for p in range(n_valid)]
                m_s = max(scores)
                ws = [math.exp(s - m_s) for s in scores]
                l_s = sum(ws)
                for d in range(hd):
                    idx = (t * n_qh + qh) * hd + d
                    g = _sigmoid(qg_in[t][qh * 512 + 256 + d])
                    o_c_ref = sum(ws[p] * v_hat_c[p][kh][d] for p in range(n_valid)) / l_s + mu[kh][d]
                    o_true = sum(ws[p] * v_in[p][kh][d] for p in range(n_valid)) / l_s
                    o_cg_ref = o_c_ref * g
                    o_wrong_gate = (o_c_ref - mu[kh][d]) * g + mu[kh][d]
                    wrong_gate_err = max(wrong_gate_err, abs(got_cg[idx] - o_wrong_gate))
                    denom_g = max(1.0, abs(o_cg_ref))
                    denom_u = max(1.0, abs(o_c_ref))
                    max_rel_cg = max(max_rel_cg, abs(got_cg[idx] - o_cg_ref) / denom_g)
                    max_rel_cu = max(max_rel_cu, abs(got_cu[idx] - o_c_ref) / denom_u)
                    ref_true_g = o_true * g
                    sig_pow += ref_true_g * ref_true_g
                    err_c_pow += (got_cg[idx] - ref_true_g) ** 2
                    err_u_pow += (got_ug[idx] - ref_true_g) ** 2

        # Exact FP16-quantized match (<= 1.5e-3 relative; catches any split-K double-add or kh swap!)
        self.assertLess(max_rel_cg, 2e-3, f"gated centered max_rel_err={max_rel_cg:.6e}")
        self.assertLess(max_rel_cu, 2e-3, f"ungated centered max_rel_err={max_rel_cu:.6e}")
        # Confirm +mu happened BEFORE sigmoid(gate), not after
        self.assertGreater(wrong_gate_err, 5.0)
        # Confirm huge SQNR win on large-mean V distribution
        sqnr_c = 10.0 * math.log10(sig_pow / max(err_c_pow, 1e-30))
        sqnr_u = 10.0 * math.log10(sig_pow / max(err_u_pow, 1e-30))
        self.assertGreater(sqnr_c - sqnr_u, 15.0, f"expected >15 dB gain, got {sqnr_c:.2f} vs {sqnr_u:.2f} dB")


@unittest.skipUnless(
    IS_LINUX_X64 and HAS_BUILD_TOOLS,
    "native x86-64 static ELF tests require Linux x86_64 + nasm + ld",
)
class TestKvCenterLoaderAndQmdGuardNative(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    loader_bin: Path
    qmd_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="kv_vcenter_test_")
        cls.addClassCleanup(cls._tmpdir.cleanup)
        tmp = Path(cls._tmpdir.name)
        inc_drv = REPO_ROOT / "engine" / "driver"
        inc_rt = REPO_ROOT / "engine" / "runtime"
        inc_q38 = REPO_ROOT / "engine" / "qwen38"

        st_obj = REPO_ROOT / "build" / "safetensors_vfp6.o"
        if not st_obj.is_file():
            st_obj = tmp / "safetensors_vfp6.o"
            subprocess.run(
                ["nasm", "-Werror", "-f", "elf64", f"-I{inc_q38}", "-o", str(st_obj),
                 str(REPO_ROOT / "engine" / "qwen38" / "safetensors_vfp6.asm")],
                check=True,
            )

        # CLI wrapper: loader_bin <path> <dump_out_bin>
        # Exit codes: 0 = ok (writes r0[32K] + r1[32K] + hash[8B] to dump_out_bin),
        #             2 = -2 (ENOENT), 1 = -1 (validation error, also writes canary check byte),
        #             3 = atomic canary violated on error!
        loader_asm = tmp / "loader_harness.asm"
        loader_asm.write_text(
            r"""bits 64
default rel
extern st_parse_kv_v_center_file
global _start
global gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host

section .bss
alignb 64
g_embed_host: resd 1
out_r0:       resb 32768
out_r1:       resb 32768
out_hash:     resq 1

section .text
gpu_set_active:
gpu_alloc:
gpu_dma_copy:
    xor eax, eax
    ret

_start:
    mov r12, [rsp]          ; argc
    cmp r12, 2
    jb .bad_args
    mov r13, [rsp + 16]     ; argv[1] = safetensors path
    xor r14, r14
    cmp r12, 3
    jb .no_dump
    mov r14, [rsp + 24]     ; argv[2] = optional output dump path
.no_dump:
    ; Fill out_r0/out_r1 with 0xA5 canary to verify atomic zero-partial-write on error
    cld
    mov al, 0xA5
    lea rdi, [rel out_r0]
    mov ecx, 65536
    rep stosb
    mov rax, 0xDEADBEEFCAFEBABE
    mov [rel out_hash], rax

    mov rdi, r13
    lea rsi, [rel out_r0]
    lea rdx, [rel out_r1]
    lea rcx, [rel out_hash]
    call st_parse_kv_v_center_file
    mov rbx, rax
    test rbx, rbx
    jz .ok

    ; On error, verify canary completely untouched!
    lea rsi, [rel out_r0]
    xor ecx, ecx
.chk_can:
    cmp byte [rsi + rcx], 0xA5
    jne .canary_hit
    inc ecx
    cmp ecx, 65536
    jb .chk_can
    mov rax, 0xDEADBEEFCAFEBABE
    cmp [rel out_hash], rax
    jne .canary_hit

    mov edi, 1
    cmp rbx, -2
    jne .exit
    mov edi, 2
    jmp .exit

.ok:
    test r14, r14
    jz .exit_zero
    mov eax, 257            ; openat
    mov edi, -100
    mov rsi, r14
    mov edx, 0x241          ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, 0o644
    syscall
    test rax, rax
    js .bad_args
    mov r15d, eax
    mov eax, 1              ; write
    mov edi, r15d
    lea rsi, [rel out_r0]
    mov edx, (65536 + 8)
    syscall
    cmp rax, (65536 + 8)
    jne .bad_args
    mov eax, 3              ; close
    mov edi, r15d
    syscall
.exit_zero:
    xor edi, edi
    jmp .exit
.canary_hit:
    mov edi, 3
    jmp .exit
.bad_args:
    mov edi, 9
.exit:
    mov eax, 231            ; exit_group
    syscall
""",
            encoding="utf-8",
        )
        loader_obj = tmp / "loader_harness.o"
        cls.loader_bin = tmp / "loader_harness"
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(loader_obj), str(loader_asm)], check=True)
        subprocess.run(
            ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
             "-o", str(cls.loader_bin), str(loader_obj), str(st_obj)],
            check=True,
        )

        # Native ELF test for gpu_fill_qmd_base 256-byte shmem alignment guard
        nvrm_obj = REPO_ROOT / "build" / "nvrm.o"
        if not nvrm_obj.is_file():
            nvrm_obj = tmp / "nvrm.o"
            subprocess.run(
                ["nasm", "-Werror", "-f", "elf64", f"-I{inc_drv}", f"-I{inc_rt}", "-o", str(nvrm_obj),
                 str(REPO_ROOT / "engine" / "driver" / "nvrm.asm")],
                check=True,
            )
        qmd_asm = tmp / "qmd_harness.asm"
        qmd_asm.write_text(
            r"""bits 64
default rel
extern gpu_fill_qmd_base
global _start

section .rodata
cases_in:  dd 0, 64, 0x3ff, 0x400, 0x401, 0x480, 0x4ff, 0x500, 0x1234, 0x9f00
cases_exp: dd 0x400, 0x400, 0x400, 0x400, 0x500, 0x500, 0x500, 0x500, 0x1300, 0x9f00

section .bss
alignb 256
qmd_buf:   resb 256
cbuf_buf:  resb 512

section .text
_start:
    xor r12d, r12d
.lp:
    lea rdi, [rel qmd_buf]
    mov rsi, 0x100000
    mov rdx, 4096
    lea rcx, [rel cbuf_buf]
    mov r8d, 48
    lea rax, [rel cases_in]
    mov r9d, [rax + r12*4]
    call gpu_fill_qmd_base
    mov eax, [rel qmd_buf + 17*4]
    and eax, 0x3ffff
    lea rcx, [rel cases_exp]
    cmp eax, [rcx + r12*4]
    jne .fail
    inc r12d
    cmp r12d, 10
    jb .lp
    xor edi, edi
    jmp .exit
.fail:
    lea edi, [r12d + 1]
.exit:
    mov eax, 231
    syscall
""",
            encoding="utf-8",
        )
        qmd_obj = tmp / "qmd_harness.o"
        cls.qmd_bin = tmp / "qmd_harness"
        subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(qmd_obj), str(qmd_asm)], check=True)
        subprocess.run(
            ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
             "-o", str(cls.qmd_bin), str(qmd_obj), str(nvrm_obj)],
            check=True,
        )

    def _run_loader(self, path: Path, dump: Path | None = None) -> int:
        cmd = [str(self.loader_bin), str(path)]
        if dump is not None:
            cmd.append(str(dump))
        return subprocess.run(cmd, check=False).returncode

    def test_valid_parse_tp2_slice_and_distinct_hash(self) -> None:
        tmp = Path(self._tmpdir.name)
        vals = [float(((fa * 4 + kh) * 256 + d) - 8192) * 0.01 for fa in range(16) for kh in range(4) for d in range(256)]
        payload = struct.pack("<16384f", *vals)
        hdr = {
            "__metadata__": {"format": "pt", "note": "padded header test"},
            "kv_v_center": {"dtype": "F32", "shape": [16, 4, 256], "data_offsets": [0, 65536]},
        }
        p1 = tmp / "valid1.safetensors"
        d1 = tmp / "dump1.bin"
        p1.write_bytes(_make_safetensors(hdr, payload, pad_spaces=5))
        self.assertEqual(self._run_loader(p1, d1), 0)
        blob = d1.read_bytes()
        r0, r1, (h1,) = blob[:32768], blob[32768:65536], struct.unpack("<Q", blob[65536:])
        self.assertNotEqual(h1, 0)
        for fa in range(16):
            self.assertEqual(r0[fa * 2048 : (fa + 1) * 2048], payload[fa * 4096 : fa * 4096 + 2048])
            self.assertEqual(r1[fa * 2048 : (fa + 1) * 2048], payload[fa * 4096 + 2048 : (fa + 1) * 4096])

        # Flipping 1 float produces a distinct non-zero URC namespace salt hash
        vals2 = list(vals)
        vals2[16383] += 1.0
        p2 = tmp / "valid2.safetensors"
        d2 = tmp / "dump2.bin"
        p2.write_bytes(_make_safetensors({"kv_v_center": hdr["kv_v_center"]}, struct.pack("<16384f", *vals2)))
        self.assertEqual(self._run_loader(p2, d2), 0)
        (h2,) = struct.unpack("<Q", d2.read_bytes()[65536:])
        self.assertNotEqual(h2, 0)
        self.assertNotEqual(h1, h2)

    def test_rejects_missing_dir_corrupt_shape_dtype_nan_inf_atomically(self) -> None:
        tmp = Path(self._tmpdir.name)
        good_payload = bytes(65536)
        good_entry = {"dtype": "F32", "shape": [16, 4, 256], "data_offsets": [0, 65536]}

        self.assertEqual(self._run_loader(tmp / "does_not_exist.safetensors"), 2)
        self.assertEqual(self._run_loader(tmp), 1)

        bad_files: list[tuple[str, bytes]] = [
            ("empty", b""),
            ("trunc_payload", _make_safetensors({"kv_v_center": good_entry}, good_payload[:-4])),
            ("extra_payload", _make_safetensors({"kv_v_center": good_entry}, good_payload + b"\x00\x00\x00\x00")),
            ("hdr_len_overflow", struct.pack("<Q", 0xFFFFFFFFFFFFFFFF) + good_payload),
            ("hdr_trailing_junk", struct.pack("<Q", 71) + b'{"kv_v_center":{"dtype":"F32","shape":[16,4,256],"data_offsets":[0,65536]}}X'[:71] + good_payload),
            ("empty_json", _make_safetensors({}, good_payload)),
            ("wrong_key", _make_safetensors({"kv_v_center.mu": good_entry}, good_payload)),
            ("extra_key", _make_safetensors({"kv_v_center": good_entry, "extra": good_entry}, good_payload)),
            ("wrong_dtype_f16", _make_safetensors({"kv_v_center": {**good_entry, "dtype": "F16"}}, good_payload)),
            ("wrong_shape_heads", _make_safetensors({"kv_v_center": {**good_entry, "shape": [16, 2, 256]}}, good_payload)),
            ("wrong_shape_rank4", _make_safetensors({"kv_v_center": {**good_entry, "shape": [16, 4, 256, 1]}}, good_payload)),
            ("wrong_shape_wrap32", _make_safetensors({"kv_v_center": {**good_entry, "shape": [4294967312, 4, 256]}}, good_payload)),
            ("wrong_offsets_nz", _make_safetensors({"kv_v_center": {**good_entry, "data_offsets": [4, 65540]}}, good_payload)),
            ("wrong_offsets_len", _make_safetensors({"kv_v_center": {**good_entry, "data_offsets": [0, 65532]}}, good_payload)),
            ("qnan_last", _make_safetensors({"kv_v_center": good_entry}, good_payload[:-4] + struct.pack("<I", 0x7FC00000))),
            ("snan_first", _make_safetensors({"kv_v_center": good_entry}, struct.pack("<I", 0x7F800001) + good_payload[4:])),
            ("pos_inf", _make_safetensors({"kv_v_center": good_entry}, good_payload[:-4] + struct.pack("<I", 0x7F800000))),
            ("neg_inf", _make_safetensors({"kv_v_center": good_entry}, good_payload[:-4] + struct.pack("<I", 0xFF800000))),
        ]
        # Duplicate key crafted as raw JSON
        dup_hdr = b'{"kv_v_center":{"dtype":"F32","shape":[16,4,256],"data_offsets":[0,65536]},"kv_v_center":{"dtype":"F32","shape":[16,4,256],"data_offsets":[0,65536]}}'
        bad_files.append(("dup_key", struct.pack("<Q", len(dup_hdr)) + dup_hdr + good_payload))
        junk_hdr = b'{"kv_v_center":{"dtype":"F32","shape":[16,4,256],"data_offsets":[0,65536]}} X'
        bad_files.append(("trailing_token", struct.pack("<Q", len(junk_hdr)) + junk_hdr + good_payload))

        for name, data in bad_files:
            with self.subTest(case=name):
                p = tmp / f"bad_{name}.safetensors"
                p.write_bytes(data)
                rc = self._run_loader(p)
                self.assertEqual(rc, 1, f"{name}: expected rc=1 (fail-closed & canary intact), got {rc}")

    def test_gpu_fill_qmd_base_rounds_shmem_up_to_256b(self) -> None:
        r = subprocess.run([str(self.qmd_bin)], check=False)
        self.assertEqual(r.returncode, 0, f"gpu_fill_qmd_base alignment case {r.returncode - 1} failed")


if __name__ == "__main__":
    unittest.main()
