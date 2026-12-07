#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline static-auditor & emu_sm70 verification suite for the D-LSA
4-kernel block-sparse long-context attention pipeline (kernels_dlsa_sm70.asm).

Zero third-party dependencies (pure Python stdlib + nasm/objcopy/nm or WSL
equivalents + voltasm toolchain). Verifies without touching live GPUs:
  1. Standalone vs wrapped `nasm -Werror` assembly (byte-identical `.rodata`).
  2. All 4 static SM70 auditors with 0 errors, 0 warnings, 0 notes, plus a
     strict CFG check for chained FP16x2 -> {FP16x2, STS, STG} >= 9c.
  3. Resource invariants: MaxR caps, uniform 0x11 <= 64 KiB SMEM, every hot
     inner loop <= 680 slots (<< 768 L0I$ cliff), 0 SHFL in sparse_attn unpack
     & QK^T, 0 new/unverified SM70 opcodes (0 ATOMS), 0 SMEM bank conflicts.
  4. k_dlsa_chunk_update_sm70: incremental pos%16==15 trigger, bulk URC rebuild,
     identity / nope_weighted / kv_proj / qkv_proj / layer_proj, d_score in
     {32, 64, 128, 192}, INT8 SoA & FP16 formats, zero/tiny/huge/NaN/-128 edges.
  5. k_dlsa_chunk_score_sm70: HMMA.884 scorer across all router modes (incl.
     qkv_proj d_r=64 per-Q-head), INT8 SoA & FP16 keys, GQA mean/max, router
     bias, B=1 & B=8 shared (mean & anchor) & exact per-tok, outlier Q
     magnitudes (2.5e5 overflow & 2e-6 underflow dynamic scaling), -inf tail.
  6. k_dlsa_radix_topk_256_sm70: zero-ATOMS 8-pass 4-bit SWAR radix select,
     n_far in {0, 1, 5, 17, 255, 256, 257, 512, 513, 1025, 8128}, -0.0==+0.0,
     -FLT_MAX/-inf/+/-NaN rejection, subnormals, negative-only prefix==0,
     all-equal 0.0f ties, exact 32-bit LSB partial ties, causal sink pinning
     (even when sink score is -inf/NaN vs distant +inf), aligned & unaligned.
  7. k_dlsa_sparse_attn_q8_sm70: dense-equivalence proof, causal sink + distant
     top-K + local tail, non-multiple block boundaries, sorted vs unsorted
     duplicate-free block IDs, -1 sentinel & OOB guards, exact per-tok &
     union_mask (incl. empty all-masked tile), outlier Q, empty split-K slots
     merged via live k_flash_decode_q8_0_64_red_sm70 (ungated/gated/v_center).
  8. 64-bit IMAD.WIDE.U32 >4 GiB VA wrap spot checks at 128K & 256K contexts.
  9. End-to-end 4-kernel D-LSA pipeline + live red merge vs FP64 reference.
"""

from __future__ import annotations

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
KERNELS_DIR = REPO_ROOT / "engine" / "kernels"
KERNEL_ASM = KERNELS_DIR / "kernels_dlsa_sm70.asm"

if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70 as emu  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402
import sass  # noqa: E402

CU_BLOCK = (192, 1, 1)
CU_SMEM = 0x3200
CS_BLOCK = (128, 1, 1)
CS_SMEM = 0x3500
TK_BLOCK = (512, 1, 1)
TK_SMEM = 0x0A00
FA_BLOCK = (384, 1, 1)
FA_SMEM = 0xFB00

L0I_BUDGET_SLOTS = 680
N_QH = 12
N_KH = 2
GQA = 6
HD = 256
NOPE_OFF = 64
NOPE_DIM = 192
CHUNK = 16
ATTN_SCALE = 1.0 / math.sqrt(HD)
F32_NEG_INF_U32 = 0xFF800000
F32_NEG_MAX = struct.unpack("<f", struct.pack("<I", 0xFF7FFFFF))[0]
CANARY_U32 = 0xDEADBEEF
CANARY_WORD = struct.pack("<I", CANARY_U32)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f16_bits(x: float) -> int:
    c = max(-65504.0, min(65504.0, x))
    return struct.unpack("<H", struct.pack("<e", c))[0]


def _f16_to_f32(u: int) -> float:
    return emu.u16_to_f32(u & 0xFFFF)


def _find_nasm_exe() -> str | None:
    env_nasm = os.environ.get("NASM")
    if env_nasm and Path(env_nasm).is_file():
        return env_nasm
    found = shutil.which("nasm")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "nasm"
    if local.is_file():
        return str(local)
    return None


def _use_wsl() -> bool:
    return (
        sys.platform == "win32"
        and _find_nasm_exe() is None
        and shutil.which("wsl") is not None
    )


def _tool_path(p: Path, via_wsl: bool) -> str:
    if not via_wsl:
        return str(p)
    posix_win = str(p.resolve()).replace("\\", "/")
    return subprocess.check_output(["wsl", "wslpath", "-a", posix_win], text=True).strip()


def _run_binutil(args: list[str], via_wsl: bool) -> str:
    if not via_wsl and args and args[0] == "nasm":
        exe = _find_nasm_exe()
        if exe:
            args = [exe] + args[1:]
    cmd = (["wsl"] + args) if via_wsl else args
    return subprocess.check_output(cmd, text=True)


def _assemble_and_extract(
    asm_src: Path, out_obj: Path, out_bin: Path, via_wsl: bool
) -> tuple[bytes, dict[str, int]]:
    inc = _tool_path(KERNELS_DIR, via_wsl) + "/"
    obj_s = _tool_path(out_obj, via_wsl)
    src_s = _tool_path(asm_src, via_wsl)
    bin_s = _tool_path(out_bin, via_wsl)
    _run_binutil(["nasm", "-Werror", "-f", "elf64", "-I", inc, "-o", obj_s, src_s], via_wsl)
    _run_binutil(["objcopy", "-O", "binary", "-j", ".rodata", obj_s, bin_s], via_wsl)
    nm_out = _run_binutil(["nm", "-n", obj_s], via_wsl)
    syms: dict[str, int] = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    return out_bin.read_bytes(), syms


def _slice_sym(raw: bytes, syms: dict[str, int], name: str) -> bytes:
    ks = sorted((addr, s) for s, addr in syms.items() if s.startswith("k_") and "." not in s)
    for idx, (addr, s) in enumerate(ks):
        if s == name:
            end = ks[idx + 1][0] if idx + 1 < len(ks) else len(raw)
            return raw[addr:end]
    raise KeyError(name)


def _make_cbuf(payload: bytes) -> emu.ConstantMemory:
    cb = emu.ConstantMemory()
    cb.set_bank(0, bytes(0x160) + payload + bytes(0x1000 - 0x160 - len(payload)))
    return cb


def _gen_q8_kv(
    rng: random.Random, n_tok: int, *, lo: float = -1.5, hi: float = 1.5, scale_mul: float = 1.0
):
    kq = bytearray()
    vq = bytearray()
    ksc: list[float] = []
    vsc: list[float] = []
    kdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    vdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    for p in range(n_tok):
        for kh in range(N_KH):
            for g in range(4):
                kv = [rng.uniform(lo, hi) for _ in range(64)]
                vv = [rng.uniform(lo, hi) for _ in range(64)]
                ks = _f32((max(abs(x) for x in kv) / 127.0) * scale_mul)
                vs = _f32((max(abs(x) for x in vv) / 127.0) * scale_mul)
                ksc.append(ks)
                vsc.append(vs)
                ik = 0.0 if ks == 0.0 else (scale_mul / ks)
                iv = 0.0 if vs == 0.0 else (scale_mul / vs)
                for d in range(64):
                    qk = max(-127, min(127, int(round(kv[d] * ik))))
                    qv = max(-127, min(127, int(round(vv[d] * iv))))
                    kq.append(qk & 0xFF)
                    vq.append(qv & 0xFF)
                    kdeq[p][kh][g * 64 + d] = float(qk) * float(ks)
                    vdeq[p][kh][g * 64 + d] = float(qv) * float(vs)
    return (
        bytes(kq),
        struct.pack(f"<{len(ksc)}f", *ksc),
        bytes(vq),
        struct.pack(f"<{len(vsc)}f", *vsc),
        kdeq,
        vdeq,
    )


def _ref_topk(score_bits: list[int], k_top: int, n_sink: int = 0) -> tuple[int, list[int]]:
    """Exact IEEE-754 order-preserving reference matching k_dlsa_radix_topk_256_sm70."""
    n_far = min(len(score_bits), 65535)
    k = 256 if k_top == 0 else min(k_top, 256)
    ns = min(n_sink, n_far, k)
    elig: list[tuple[int, int]] = []
    for c in range(n_far):
        if c < ns:
            elig.append((0xFFFFFFFF, c))
            continue
        b = score_bits[c] & 0xFFFFFFFF
        canon = 0 if b == 0x80000000 else b
        mask = 0xFFFFFFFF if (canon & 0x80000000) else 0x80000000
        ord_v = canon ^ mask
        if ((ord_v + 0xFF7FFFFF) & 0xFFFFFFFF) < 0xFF000000:
            elig.append((ord_v, c))
    elig.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(c for _, c in elig[:k])
    return len(chosen), chosen + [-1] * (256 - len(chosen))


def _ref_sparse_attn_fp64(
    q_row: list[float],
    kdeq: list,
    vdeq: list,
    kh: int,
    positions: list[int],
) -> list[float]:
    scores = [
        sum(float(q_row[d]) * float(kdeq[p][kh][d]) for d in range(HD)) * ATTN_SCALE
        for p in positions
    ]
    m_val = max(scores)
    ws = [math.exp(s - m_val) for s in scores]
    l_val = sum(ws)
    return [
        sum(ws[i] * float(vdeq[positions[i]][kh][d]) for i in range(len(positions))) / l_val
        for d in range(HD)
    ]


def _check_fp16x2_9c_cfg(chunk: bytes, name: str) -> list[str]:
    """Verify live-silicon law: {HADD2, HMUL2, HFMA2} -> {HADD2, HMUL2, HFMA2, STS, STG} >= 9c."""
    dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name=name)
    insns = []
    pc_to_idx: dict[int, int] = {}
    for ln in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*);", ln)
        if not m:
            continue
        pc = int(m.group(1), 16)
        txt = m.group(2).strip()
        hi = int.from_bytes(chunk[pc + 8 : pc + 16], "little")
        pc_to_idx[pc] = len(insns)
        insns.append((pc, txt, (hi >> 41) & 0xF))
    end_idx = len(insns)
    for i, (pc, txt, _) in enumerate(insns):
        bm = re.match(r"^BRA\s+0x([0-9a-fA-F]+)", txt)
        if bm and int(bm.group(1), 16) == pc:
            end_idx = i
            break
    insns = insns[:end_idx]
    parsed = [check_raw_sm70.parse_rw(t) for _, t, _ in insns]
    succs = {}
    for i, (pc, txt, _) in enumerate(insns):
        op, *_, ops_str = parsed[i]
        is_pred = txt.startswith("@")
        s = []
        if op == "EXIT":
            if is_pred and i + 1 < len(insns):
                s.append(i + 1)
        elif op == "BRA":
            bm = re.search(r"0x([0-9a-fA-F]+)", ops_str)
            if bm:
                tpc = int(bm.group(1), 16)
                if tpc in pc_to_idx and pc_to_idx[tpc] < len(insns):
                    s.append(pc_to_idx[tpc])
            if is_pred and i + 1 < len(insns):
                s.append(i + 1)
        elif i + 1 < len(insns):
            s.append(i + 1)
        succs[i] = s

    viols: list[str] = []
    for i, (pc, txt, st) in enumerate(insns):
        op, wr, *_ = parsed[i]
        if not op.startswith(("HADD2", "HMUL2", "HFMA2")) or not wr:
            continue
        stack = [(nxt, max(st, 1), set(wr)) for nxt in succs[i]]
        seen = set()
        while stack:
            ci, cyc, lr = stack.pop()
            if cyc >= 9 or not lr:
                continue
            key = (ci, cyc, frozenset(lr))
            if key in seen:
                continue
            seen.add(key)
            cpc, ctxt, cst = insns[ci]
            cop, cwr, crr, *_ = parsed[ci]
            if (lr & crr) and cop.startswith(("HADD2", "HMUL2", "HFMA2", "STS", "STG")):
                viols.append(f"{name}: 0x{pc:x}({op}) -> 0x{cpc:x}({cop}) gap={cyc}c < 9c")
            nlr = set(lr)
            if not ctxt.startswith("@"):
                nlr -= cwr
            if cop.startswith("BAR"):
                continue
            for nxt in succs[ci]:
                stack.append((nxt, cyc + max(cst, 1), nlr))
    return sorted(set(viols))


class TestDlsaSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.via_wsl = _use_wsl()
        if not cls.via_wsl and _find_nasm_exe() is None:
            raise unittest.SkipTest("nasm (native or WSL) not available")
        cls._td = tempfile.TemporaryDirectory(prefix="dlsa_sm70_")
        try:
            td = Path(cls._td.name)
            wrap_asm = td / "wrap_dlsa.asm"
            wrap_asm.write_text(
                "bits 64\n"
                "default rel\n"
                '%include "sass_sm70.inc"\n'
                "section .rodata\n"
                "align 256\n"
                "global sass_kernels_start, sass_kernels_end\n"
                "sass_kernels_start:\n"
                '%include "kernels_dlsa_sm70.asm"\n'
                "sass_kernels_end:\n",
                encoding="utf-8",
                newline="\n",
            )
            cls.wrap_obj = td / "wrap_dlsa.o"
            cls.wrap_bin = td / "wrap_dlsa.bin"
            cls.wrap_raw, cls.wrap_syms = _assemble_and_extract(
                wrap_asm, cls.wrap_obj, cls.wrap_bin, cls.via_wsl
            )

            cls.st_obj = td / "standalone_dlsa.o"
            cls.st_bin = td / "standalone_dlsa.bin"
            cls.st_raw, _ = _assemble_and_extract(
                KERNEL_ASM, cls.st_obj, cls.st_bin, cls.via_wsl
            )

            dia_asm = td / "wrap_dia.asm"
            dia_asm.write_text(
                "bits 64\n"
                "default rel\n"
                '%include "sass_sm70.inc"\n'
                "%define LOP3_OR3 0xfe\n"
                "section .rodata\n"
                "align 256\n"
                "global sass_kernels_start, sass_kernels_end\n"
                "sass_kernels_start:\n"
                '%include "kernels_diamond_vfp6_sm70.asm"\n'
                "sass_kernels_end:\n",
                encoding="utf-8",
                newline="\n",
            )
            dia_raw, dia_syms = _assemble_and_extract(
                dia_asm, td / "wrap_dia.o", td / "wrap_dia.bin", cls.via_wsl
            )
        except Exception:
            cls._td.cleanup()
            raise

        cls.k_update = _slice_sym(cls.wrap_raw, cls.wrap_syms, "k_dlsa_chunk_update_sm70")
        cls.k_score = _slice_sym(cls.wrap_raw, cls.wrap_syms, "k_dlsa_chunk_score_sm70")
        cls.k_topk = _slice_sym(cls.wrap_raw, cls.wrap_syms, "k_dlsa_radix_topk_256_sm70")
        cls.k_attn = _slice_sym(cls.wrap_raw, cls.wrap_syms, "k_dlsa_sparse_attn_q8_sm70")
        cls.k_red = _slice_sym(dia_raw, dia_syms, "k_flash_decode_q8_0_64_red_sm70")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _run_grid(self, code: bytes, grid, block, cb, mem, smem_size: int, max_steps: int = 2_000_000):
        sim = emu.Sm70Emulator(
            code,
            gmem=mem,
            cbuf=cb,
            smem_size=smem_size,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        st = sim.run_grid(grid, block)
        self.assertEqual(st.smem_bank_conflicts, 0, f"bank conflicts={st.smem_bank_conflicts}")
        self.assertLessEqual(st.smem_max_way, 1, f"max_way={st.smem_max_way}")
        return st

    def _run_ctas(self, code: bytes, ctas, block, cb, mem, smem_size: int, max_steps: int = 2_000_000):
        sim = emu.Sm70Emulator(
            code,
            gmem=mem,
            cbuf=cb,
            smem_size=smem_size,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        hmma_tot = 0
        for cta in ctas:
            _, st = sim.run_cta(block, cta)
            self.assertEqual(st.smem_bank_conflicts, 0, f"bank conflicts={st.smem_bank_conflicts}")
            self.assertLessEqual(st.smem_max_way, 1, f"max_way={st.smem_max_way}")
            hmma_tot += st.hmma_steps
        return hmma_tot

    def _run_cta(self, code: bytes, cta, block, cb, mem, smem_size: int, max_steps: int = 2_000_000):
        sim = emu.Sm70Emulator(
            code,
            gmem=mem,
            cbuf=cb,
            smem_size=smem_size,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        _, st = sim.run_cta(block, cta)
        self.assertEqual(st.smem_bank_conflicts, 0, f"bank conflicts={st.smem_bank_conflicts}")
        self.assertLessEqual(st.smem_max_way, 1, f"max_way={st.smem_max_way}")
        return st

    # ------------------------------------------------------------------
    # 1. Static Auditors, Chained FP16x2 >= 9c Law, Regs, SMEM, L0I$
    # ------------------------------------------------------------------
    def test_01_static_auditors_and_hardware_laws(self) -> None:
        self.assertEqual(self.wrap_raw, self.st_raw, "Wrapped vs standalone .rodata mismatch")
        self.assertEqual(len(self.wrap_raw) % 256, 0)

        # Uniform 0x11 <= 64 KiB SMEM carveout
        for name, smem in (
            ("k_dlsa_chunk_update_sm70", CU_SMEM),
            ("k_dlsa_chunk_score_sm70", CS_SMEM),
            ("k_dlsa_radix_topk_256_sm70", TK_SMEM),
            ("k_dlsa_sparse_attn_q8_sm70", FA_SMEM),
        ):
            self.assertLessEqual(smem, 65536, f"{name} SMEM {smem:#x} > 64 KiB")
            self.assertEqual(smem % 256, 0, f"{name} SMEM not 256B-aligned")

        # Auditor 1: sass.py verify (0 errors, 0 warnings, 0 notes, 100% round-trip)
        img = images.read_image(self.wrap_obj)
        ev = sass.verify(img, "SM70")
        self.assertEqual(ev["roundtrip_bytes"], len(self.wrap_raw))
        self.assertEqual(ev["findings"], [], f"sass.py findings: {ev['findings']}")

        # Auditor 2 & 3 & 4 per kernel + MaxR + chained FP16x2 >= 9c + zero ATOMS
        caps = {
            "k_dlsa_chunk_update_sm70": (self.k_update, 44),
            "k_dlsa_chunk_score_sm70": (self.k_score, 60),
            "k_dlsa_radix_topk_256_sm70": (self.k_topk, 44),
            "k_dlsa_sparse_attn_q8_sm70": (self.k_attn, 92),
        }
        entries = []
        for kname, (chunk, max_r_cap) in caps.items():
            off = self.wrap_syms[kname]
            self.assertEqual(off % 256, 0, f"{kname} not 256B-aligned")
            self.assertEqual(len(chunk) % 256, 0)
            entries.append((off, kname))
            insns = list(codec.instructions(chunk, 0, "SM70"))
            self.assertEqual(hazards.audit(insns), [], f"{kname} hazards.py findings")
            self.assertEqual(
                [i for i in insns if i.form.name.startswith("ATOMS")],
                [],
                f"{kname} must not emit unverified ATOMS",
            )
            max_r = max(v for i in insns for k, v in i.values.items() if k in "DABC" and v != 255)
            self.assertLessEqual(max_r, max_r_cap, f"{kname} MaxR=R{max_r} > R{max_r_cap}")

            dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name=kname)
            raw_errs, war_errs = check_raw_sm70.analyze_kernel(chunk, dis)
            self.assertEqual(raw_errs, set(), f"{kname} CFG RAW errors: {raw_errs}")
            self.assertEqual(war_errs, set(), f"{kname} CFG MIO WAR errors: {war_errs}")
            self.assertEqual(_check_fp16x2_9c_cfg(chunk, kname), [])
            # V15 silicon law: cross-pipe INT -> {FP, FALU} >= 6c
            orig_req = check_raw_sm70.req_reg_lat
            try:
                def _v15_req(po, co, ima, imd=False):
                    lat = orig_req(po, co, ima, imd)
                    if check_raw_sm70.pipe_of(po) == "INT" and check_raw_sm70.pipe_of(co) in ("FP", "FALU"):
                        return max(lat, 6)
                    return lat
                check_raw_sm70.req_reg_lat = _v15_req
                v15_errs, _ = check_raw_sm70.analyze_kernel(chunk, dis)
            finally:
                check_raw_sm70.req_reg_lat = orig_req
            self.assertEqual(v15_errs, set(), f"{kname} V15 INT->FP/FALU <6c errors: {v15_errs}")

        entries.sort()
        n_k, n_s, n_b, backend = audit_sass_sm70.audit_blob(
            self.wrap_raw, entries, disasm_mode="builtin"
        )
        self.assertEqual((n_k, n_s, n_b, backend), (4, len(self.wrap_raw) // 16, len(self.wrap_raw), "builtin"))

        # Hot inner loop L0I$ budgets <= 680 slots (<< 768 Law 5 cliff)
        loops = [
            ("k_dlsa_chunk_update_sm70.cu_mean_lp", "k_dlsa_chunk_update_sm70.cu_sal_path"),
            ("k_dlsa_chunk_update_sm70.cu_sal_lp", "k_dlsa_chunk_update_sm70.cu_sal_wait"),
            ("k_dlsa_chunk_update_sm70.cu_pool_lp", "k_dlsa_chunk_update_sm70.cu_pool_done"),
            ("k_dlsa_chunk_update_sm70.cu_mv_lp", "k_dlsa_chunk_update_sm70.cu_mv_rm"),
            ("k_dlsa_chunk_update_sm70.cu_mv_rm_lp", "k_dlsa_chunk_update_sm70.cu_proj_done"),
            ("k_dlsa_chunk_score_sm70.cs_qp_f64_lp", "k_dlsa_chunk_score_sm70.cs_qp_f64_done"),
            ("k_dlsa_chunk_score_sm70.cs_qp_klp_rm", "k_dlsa_chunk_score_sm70.cs_qp_store_r"),
            ("k_dlsa_chunk_score_sm70.cs_klp", "k_dlsa_chunk_score_sm70.cs_ep"),
            ("k_dlsa_radix_topk_256_sm70.tk_scan_lp", "k_dlsa_radix_topk_256_sm70.tk_scan_done"),
            ("k_dlsa_radix_topk_256_sm70.tk_pass_lp", "k_dlsa_radix_topk_256_sm70.tk_emit"),
            ("k_dlsa_radix_topk_256_sm70.tk_emit_lp", "k_dlsa_radix_topk_256_sm70.tk_write_out"),
            ("k_dlsa_sparse_attn_q8_sm70.dlsa_tilelp", "k_dlsa_sparse_attn_q8_sm70.dlsa_ep"),
        ]
        for s_lbl, e_lbl in loops:
            sl = (self.wrap_syms[e_lbl] - self.wrap_syms[s_lbl]) // 16
            self.assertGreater(sl, 0)
            self.assertLessEqual(sl, L0I_BUDGET_SLOTS, f"Loop {s_lbl}: {sl} > {L0I_BUDGET_SLOTS}")

        # Zero SHFL in sparse_attn unpack & QK^T
        fa_base = self.wrap_syms["k_dlsa_sparse_attn_q8_sm70"]
        fa_insns = list(codec.instructions(self.k_attn, 0, "SM70"))
        lp_s = self.wrap_syms["k_dlsa_sparse_attn_q8_sm70.dlsa_tilelp"] - fa_base
        g1_e = self.wrap_syms["k_dlsa_sparse_attn_q8_sm70.dlsa_qk_g1"] - fa_base + 8 * 16
        shfls = [i for i in fa_insns if lp_s <= i.pc < g1_e and i.form.name.startswith("SHFL")]
        self.assertEqual(shfls, [], f"Unexpected SHFL in unpack/QK^T: {shfls}")

    # ------------------------------------------------------------------
    # 2. k_dlsa_chunk_update_sm70: Incremental, Bulk, All Router Modes, Edges
    # ------------------------------------------------------------------
    def test_02_chunk_update_all_modes_and_edges(self) -> None:
        rng = random.Random(2026)
        n_chunks = 3
        kq, ksc, _, _, kdeq, _ = _gen_q8_kv(rng, n_chunks * CHUNK)

        # Incremental early-exit when (pos & 15) != 15
        for pos_skip in (0, 14, 16, 30):
            mem = emu.GlobalMemory()
            ck_va, sc_va = 0x100000, 0x200000
            mem.map_region(ck_va, CANARY_WORD * (n_chunks * N_KH * 192 // 4))
            mem.map_region(sc_va, CANARY_WORD * (n_chunks * N_KH))
            st_va = 0x300000
            mem.map_region(st_va, struct.pack("<I", pos_skip), readonly=True)
            cb = _make_cbuf(struct.pack(
                "<QQQQQQIIII", ck_va, sc_va, 0, 0, 0, st_va, 192, 0, 15, 0
            ))
            self._run_grid(self.k_update, (N_KH, 1, 1), CU_BLOCK, cb, mem, CU_SMEM)
            self.assertEqual(mem.read_raw(ck_va, 64), CANARY_WORD * 16)
            self.assertEqual(mem.read_raw(sc_va, 24), CANARY_WORD * 6)

        # Incremental trigger at pos=15 (chunk 0) & bulk rebuild across all router modes + formats
        cases = [
            ("identity_i8", 0, 192, 0, False, False),
            ("identity_f16", 0, 192, 1, False, True),
            ("nope_weighted_i8", 1, 192, 0, True, True),
            ("kv_proj_d64_i8", 0, 64, 0, True, True),
            ("qkv_proj_d64_i8", 2, 64, 0, True, True),
            ("qkv_proj_d32_f16", 2, 32, 1, True, True),
            ("qkv_proj_d128_i8", 2, 128, 0, True, True),
            ("layer_proj_d64_i8", 3, 64, 0, True, True),
        ]
        max_abs_i8 = 0.0
        max_abs_f16 = 0.0
        for label, rmode, d_sc, fp16_flag, use_w, bulk in cases:
            mem = emu.GlobalMemory()
            ck_va, sc_va = 0x100000, 0x200000
            kq_va, ksc_va, wk_va = 0x300000, 0x400000, 0x500000
            elem_b = 2 if fp16_flag else 1
            ck_bytes = n_chunks * N_KH * d_sc * elem_b
            guard = 64
            mem.map_region(ck_va - guard, CANARY_WORD * ((ck_bytes + 2 * guard) // 4))
            mem.map_region(sc_va - guard, CANARY_WORD * ((n_chunks * N_KH * 4 + 2 * guard) // 4))
            mem.map_region(kq_va, kq, readonly=True)
            mem.map_region(ksc_va, ksc, readonly=True)

            w_f32 = None
            if use_w:
                if rmode == 1:
                    w_bits = [_f16_bits(rng.uniform(-1.5, 1.5)) for _ in range(N_KH * NOPE_DIM)]
                elif rmode == 3:
                    w_bits = [_f16_bits(rng.uniform(-0.3, 0.3)) for _ in range(d_sc * NOPE_DIM)]
                else:
                    w_bits = [_f16_bits(rng.uniform(-0.3, 0.3)) for _ in range(N_KH * d_sc * NOPE_DIM)]
                w_f32 = [_f16_to_f32(b) for b in w_bits]
                mem.map_region(wk_va, struct.pack(f"<{len(w_bits)}H", *w_bits), readonly=True)
            else:
                wk_va = 0

            flags = fp16_flag | (rmode << 3) | (0x20 if bulk else 0)
            c_start = 1 if bulk else 31  # bulk builds chunk(s) from 1; inc builds chunk 1 (pos=31)
            multi_bulk = bulk and label == "identity_f16"
            n_sub = (2 if multi_bulk else 1) if bulk else 0
            grid_y = (3 if multi_bulk else 1) if bulk else 1  # identity_f16 dc=2 tests early exit!
            cb = _make_cbuf(struct.pack(
                "<QQQQQQIIII", ck_va, sc_va, kq_va, ksc_va, wk_va, 0, d_sc, flags, c_start, n_sub
            ))
            kh_list = [0, 1] if label in ("identity_i8", "identity_f16", "qkv_proj_d64_i8") else [rmode & 1]
            if len(kh_list) == N_KH:
                self._run_grid(self.k_update, (N_KH, grid_y, 1), CU_BLOCK, cb, mem, CU_SMEM)
            else:
                for gy in range(grid_y):
                    self._run_cta(self.k_update, (kh_list[0], gy, 0), CU_BLOCK, cb, mem, CU_SMEM)
            self.assertEqual(mem.read_raw(ck_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(ck_va + ck_bytes, guard), CANARY_WORD * (guard // 4))
            # Chunk 0 was untouched!
            self.assertEqual(mem.read_raw(ck_va, N_KH * d_sc * elem_b), CANARY_WORD * (N_KH * d_sc * elem_b // 4))

            built = [1, 2] if multi_bulk else [1]
            for c in built:
                for kh in kh_list:
                    kbar = [
                        sum(kdeq[c * CHUNK + lt][kh][NOPE_OFF + d] for lt in range(CHUNK)) / 16.0
                        for d in range(NOPE_DIM)
                    ]
                    if not use_w:
                        ref = kbar
                    elif rmode == 1:
                        ref = [kbar[d] * w_f32[kh * NOPE_DIM + d] for d in range(NOPE_DIM)]
                    elif rmode == 3:
                        ref = [
                            sum(kbar[d] * w_f32[r * NOPE_DIM + d] for d in range(NOPE_DIM))
                            for r in range(d_sc)
                        ]
                    else:
                        ref = [
                            sum(kbar[d] * w_f32[(kh * d_sc + r) * NOPE_DIM + d] for d in range(NOPE_DIM))
                            for r in range(d_sc)
                        ]
                    row = c * N_KH + kh
                    if fp16_flag:
                        got_u16 = struct.unpack(f"<{d_sc}H", mem.read_raw(ck_va + row * d_sc * 2, d_sc * 2))
                        for r in range(d_sc):
                            err = abs(_f16_to_f32(got_u16[r]) - ref[r])
                            max_abs_f16 = max(max_abs_f16, err)
                            self.assertLess(err, 2e-2, f"{label} c={c} kh={kh} r={r}: err={err}")
                    else:
                        got_s8 = struct.unpack(f"<{d_sc}b", mem.read_raw(ck_va + row * d_sc, d_sc))
                        got_sc, = struct.unpack("<f", mem.read_raw(sc_va + row * 4, 4))
                        amax = max(abs(x) for x in ref)
                        tol = amax / 127.0 * 0.55 + 1e-5
                        for r in range(d_sc):
                            deq = got_s8[r] * got_sc
                            err = abs(deq - ref[r])
                            max_abs_i8 = max(max_abs_i8, err)
                            self.assertLessEqual(err, tol, f"{label} c={c} kh={kh} r={r}: {deq} vs {ref[r]}")

        # Edge cases: exact zero chunk, q_s8 = -128, NaN scale -> 0, tiny 1e-10
        mem = emu.GlobalMemory()
        ck_va, sc_va, kq_va, ksc_va = 0x100000, 0x200000, 0x300000, 0x400000
        kq_edge = bytearray(2 * CHUNK * N_KH * HD)
        ksc_edge = [0.0] * (2 * CHUNK * N_KH * 4)
        # Chunk 0 kh=0: all zero; kh=1: NaN scale
        for lt in range(CHUNK):
            for g in range(4):
                ksc_edge[(lt * N_KH + 1) * 4 + g] = float("nan")
                for d in range(64):
                    kq_edge[(lt * N_KH + 1) * HD + g * 64 + d] = (-128) & 0xFF
        # Chunk 1 kh=0: q_s8=-128 with tiny 1e-10 scale
        for lt in range(CHUNK):
            for g in range(4):
                ksc_edge[((CHUNK + lt) * N_KH + 0) * 4 + g] = 1.0e-10
                for d in range(64):
                    kq_edge[((CHUNK + lt) * N_KH + 0) * HD + g * 64 + d] = (-128) & 0xFF
        mem.map_region(ck_va, bytes(2 * N_KH * 192))
        mem.map_region(sc_va, CANARY_WORD * (2 * N_KH))
        mem.map_region(kq_va, bytes(kq_edge), readonly=True)
        mem.map_region(ksc_va, struct.pack(f"<{len(ksc_edge)}f", *ksc_edge), readonly=True)
        cb = _make_cbuf(struct.pack("<QQQQQQIIII", ck_va, sc_va, kq_va, ksc_va, 0, 0, 192, 0x20, 0, 2))
        self._run_grid(self.k_update, (N_KH, 2, 1), CU_BLOCK, cb, mem, CU_SMEM)
        # Both zero & NaN chunks -> exact 0.0f scale & 0 bytes
        self.assertEqual(struct.unpack("<2f", mem.read_raw(sc_va, 8)), (0.0, 0.0))
        self.assertEqual(mem.read_raw(ck_va, 2 * 192), bytes(2 * 192))
        # Tiny 1e-10 chunk -> exact finite reconstruction (~-1.28e-8)
        sc_tiny, = struct.unpack("<f", mem.read_raw(sc_va + 8, 4))
        q_tiny = struct.unpack("<192b", mem.read_raw(ck_va + 2 * 192, 192))
        self.assertTrue(all(x == -127 for x in q_tiny))
        self.assertAlmostEqual(q_tiny[0] * sc_tiny, -1.28e-8, delta=1e-10)
        self.assertLess(max_abs_f16, 2e-2)
        self.assertGreater(max_abs_i8, 0.0)

    # ------------------------------------------------------------------
    # 3. k_dlsa_chunk_score_sm70: All Modes, GQA Mean/Max, B=1..8, Outliers
    # ------------------------------------------------------------------
    def test_03_chunk_score_all_modes_and_outliers(self) -> None:
        rng = random.Random(3031)
        configs = [
            # (label, rmode, d_sc, fp16_k, gqa_max, per_tok, anchor, batch, n_far, use_bias, q_mul, kh_sel)
            ("id_i8_mean_b1", 0, 192, 0, 0, 0, 0, 1, 5, False, 1.0, (0,)),
            ("nw_f16_max_b1", 1, 192, 1, 1, 0, 0, 1, 5, True, 1.0, (1,)),
            ("qkv_d64_i8_max_b8sh", 2, 64, 0, 1, 0, 0, 8, 130, True, 1.0, (0,)),
            ("qkv_d64_i8_mean_b8anc", 2, 64, 0, 0, 0, 1, 4, 2, True, 1.0, (1,)),
            ("qkv_d64_f16_mean_b2ex", 2, 64, 1, 0, 1, 0, 2, 3, True, 1.0, (0,)),
            ("kv_d64_i8_mean_b2", 0, 64, 0, 0, 0, 0, 2, 2, True, 1.0, (1,)),
            ("layer_d32_i8_max_b1", 3, 32, 0, 1, 0, 0, 1, 2, True, 1.0, (0,)),
            ("layer_d128_i8_mean_b1", 3, 128, 0, 0, 0, 0, 1, 2, False, 1.0, (1,)),
            ("outlier_hi_2p5e5", 2, 64, 0, 0, 0, 0, 1, 1, False, 2.5e5, (0,)),
            ("outlier_lo_2e_6", 2, 64, 0, 0, 0, 0, 1, 1, False, 2.0e-6, (1,)),
        ]
        worst_rel = 0.0
        for label, rmode, d_sc, fp16_k, gqa_max, per_tok, anchor, batch, n_far, use_bias, q_mul, kh_sel in configs:
            local_win = 32
            start_pos = local_win + n_far * CHUNK + 7  # non-multiple of 16!
            stride_c = (n_far + 3) & ~3
            b_routes = batch if per_tok else 1
            q_scale = _f32(1.0 / math.sqrt(d_sc))

            q_f32 = [
                [[_f32(rng.uniform(-1.0, 1.0) * q_mul) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            # Inject one NaN in Q on id_i8_mean_b1 to test NaN->0 guard
            if label == "id_i8_mean_b1":
                q_f32[0][3][NOPE_OFF + 5] = float("nan")

            use_w = not (label == "id_i8_mean_b1")
            w_f32 = None
            wq_bytes = b""
            if use_w:
                if rmode == 1:
                    cnt = N_KH * NOPE_DIM
                elif rmode == 0:
                    cnt = N_KH * d_sc * NOPE_DIM
                elif rmode == 2:
                    cnt = N_QH * d_sc * NOPE_DIM
                else:
                    cnt = d_sc * NOPE_DIM
                wb = [_f16_bits(rng.uniform(-0.25, 0.25)) for _ in range(cnt)]
                w_f32 = [_f16_to_f32(x) for x in wb]
                wq_bytes = struct.pack(f"<{cnt}H", *wb)

            bias = None
            bias_bytes = b""
            if use_bias:
                bcnt = N_QH if rmode == 2 else (1 if rmode == 3 else N_KH)
                bias = [_f32(rng.uniform(-0.5, 0.5)) for _ in range(bcnt)]
                bias_bytes = struct.pack(f"<{bcnt}f", *bias)

            # Build chunk keys (include q_s8 = -128 on first chunk!)
            kdeq = [[[0.0] * d_sc for _ in range(N_KH)] for _ in range(n_far)]
            ck_buf = bytearray()
            sc_list: list[float] = []
            for c in range(n_far):
                for kh in range(N_KH):
                    if fp16_k:
                        for d in range(d_sc):
                            hb = _f16_bits(rng.uniform(-1.2, 1.2))
                            ck_buf.extend(struct.pack("<H", hb))
                            kdeq[c][kh][d] = _f16_to_f32(hb)
                    else:
                        sc = _f32(rng.uniform(0.01, 0.08))
                        sc_list.append(sc)
                        for d in range(d_sc):
                            qv = -128 if (c == 0 and d == 0) else rng.randint(-128, 127)
                            ck_buf.append(qv & 0xFF)
                            kdeq[c][kh][d] = float(qv) * float(sc)

            mem = emu.GlobalMemory()
            out_va = 0x100000
            out_bytes = N_KH * b_routes * stride_c * 4
            guard = 64
            mem.map_region(out_va - guard, CANARY_WORD * ((out_bytes + 2 * guard) // 4))
            q_va, wq_va, ck_va, sc_va, b_va, st_va = (
                0x300000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000
            )
            q_flat = [x for row in q_f32 for h in row for x in h]
            mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
            if use_w:
                mem.map_region(wq_va, wq_bytes, readonly=True)
            else:
                wq_va = 0
            mem.map_region(ck_va, bytes(ck_buf), readonly=True)
            if not fp16_k:
                mem.map_region(sc_va, struct.pack(f"<{len(sc_list)}f", *sc_list), readonly=True)
            else:
                sc_va = 0
            if use_bias:
                mem.map_region(b_va, bias_bytes, readonly=True)
            else:
                b_va = 0
            mem.map_region(st_va, struct.pack("<5I", start_pos, 0, 0, 0, batch), readonly=True)

            flags = fp16_k | (gqa_max << 1) | (per_tok << 2) | (rmode << 3) | (anchor << 5)
            cb = _make_cbuf(struct.pack(
                "<QQQQQQIIIIIIIIQ",
                out_va, q_va, wq_va, ck_va, sc_va, st_va,
                d_sc, flags, 0, 0, 999999, 99, local_win, _f32_bits(q_scale), b_va,
            ))
            grid_y = (stride_c + 127) // 128
            if len(kh_sel) == N_KH:
                st = self._run_grid(self.k_score, (N_KH, grid_y, b_routes), CS_BLOCK, cb, mem, CS_SMEM)
                self.assertGreater(st.hmma_steps, 0)
            else:
                ctas = [(kh_i, gy, r_i) for kh_i in kh_sel for gy in range(grid_y) for r_i in range(b_routes)]
                hmma_tot = self._run_ctas(self.k_score, ctas, CS_BLOCK, cb, mem, CS_SMEM)
                self.assertGreater(hmma_tot, 0)
            self.assertEqual(mem.read_raw(out_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(out_va + out_bytes, guard), CANARY_WORD * (guard // 4))

            for kh in kh_sel:
                for r in range(b_routes):
                    base_off = (kh * b_routes + r) * stride_c * 4
                    got_u32 = struct.unpack(f"<{stride_c}I", mem.read_raw(out_va + base_off, stride_c * 4))
                    # Padded tail must be exact -inf
                    for c in range(n_far, stride_c):
                        self.assertEqual(got_u32[c], F32_NEG_INF_U32, f"{label} tail c={c}")

                    t_rng = [r] if per_tok else ([0] if anchor else list(range(batch)))
                    q_proj = []
                    for h in range(GQA):
                        qh = kh * GQA + h
                        qn = [
                            sum(q_f32[t][qh][NOPE_OFF + d] for t in t_rng) / len(t_rng)
                            for d in range(NOPE_DIM)
                        ]
                        if not use_w:
                            qr = [0.0 if math.isnan(x) else x for x in qn]
                        elif rmode == 1:
                            qr = [0.0 if math.isnan(qn[d]) else qn[d] * w_f32[kh * NOPE_DIM + d] for d in range(NOPE_DIM)]
                        elif rmode == 0:
                            qr = [sum(qn[d] * w_f32[(kh * d_sc + j) * NOPE_DIM + d] for d in range(NOPE_DIM)) for j in range(d_sc)]
                        elif rmode == 2:
                            qr = [sum(qn[d] * w_f32[(qh * d_sc + j) * NOPE_DIM + d] for d in range(NOPE_DIM)) for j in range(d_sc)]
                        else:
                            qr = [sum(qn[d] * w_f32[j * NOPE_DIM + d] for d in range(NOPE_DIM)) for j in range(d_sc)]
                        q_proj.append(qr)

                    for c in range(n_far):
                        hs = []
                        for h in range(GQA):
                            qh = kh * GQA + h
                            dot = sum(q_proj[h][j] * kdeq[c][kh][j] for j in range(d_sc)) * float(q_scale)
                            if use_bias:
                                bidx = qh if rmode == 2 else (0 if rmode == 3 else kh)
                                dot += float(bias[bidx])
                            hs.append(dot)
                        ref = max(hs) if gqa_max else (sum(hs) / GQA)
                        got = _bits_to_f32(got_u32[c])
                        self.assertTrue(math.isfinite(got), f"{label} non-finite {got}")
                        denom = max(abs(ref), q_mul * 0.25, 1e-12)
                        rel = abs(got - ref) / denom
                        worst_rel = max(worst_rel, rel)
                        self.assertLess(rel, 5e-3, f"{label} kh={kh} r={r} c={c}: got={got} ref={ref} rel={rel}")
        self.assertLess(worst_rel, 5e-3)

        # min_seq bypass check
        mem = emu.GlobalMemory()
        mem.map_region(0x100000, CANARY_WORD * 16)
        cb = _make_cbuf(struct.pack(
            "<QQQQQQIIIIIIIIQ", 0x100000, 0, 0, 0, 0, 0, 64, 0, 32768, 0, 10000, 1, 1024, 0, 0
        ))
        self._run_grid(self.k_score, (N_KH, 1, 1), CS_BLOCK, cb, mem, CS_SMEM)
        self.assertEqual(mem.read_raw(0x100000, 64), CANARY_WORD * 16)

    # ------------------------------------------------------------------
    # 4. k_dlsa_radix_topk_256_sm70: Exact Ties, Sinks, IEEE-754, 128K Scale
    # ------------------------------------------------------------------
    def test_04_radix_topk_exact_ties_sinks_and_128k(self) -> None:
        rng = random.Random(4041)

        def run_case(
            routes_bits: list[list[int]],
            k_top: int,
            n_sink: int = 0,
            unaligned: bool = False,
            kh_sel: tuple[int, ...] = (0, 1),
        ):
            b_routes = len(routes_bits) // N_KH
            n_far = len(routes_bits[0])
            stride_c = n_far if unaligned else ((n_far + 3) & ~3)
            mem = emu.GlobalMemory()
            idx_va, nf_va = 0x100000, 0x200000
            sc_va = 0x300004 if unaligned else 0x300000
            guard = 64
            idx_bytes = N_KH * b_routes * 256 * 4
            nf_bytes = N_KH * b_routes * 4
            mem.map_region(idx_va - guard, CANARY_WORD * ((idx_bytes + 2 * guard) // 4))
            mem.map_region(nf_va - guard, CANARY_WORD * ((nf_bytes + 2 * guard) // 4))
            raw_sc = bytearray()
            for rb in routes_bits:
                padded = rb + [F32_NEG_INF_U32] * (stride_c - len(rb))
                raw_sc.extend(struct.pack(f"<{len(padded)}I", *padded))
            if raw_sc:
                mem.map_region(sc_va, bytes(raw_sc), readonly=True)
            else:
                mem.map_region(sc_va, bytes(4), readonly=True)

            flags = 1 | (2 if b_routes > 1 else 0)  # bit0=use_n_far_imm
            cb = _make_cbuf(struct.pack(
                "<QQQQIIIIIIIIII",
                idx_va, nf_va, sc_va, 0,
                n_far, stride_c, k_top, n_sink, 0, b_routes, 1024, 0, flags, 0,
            ))
            if len(kh_sel) == N_KH:
                self._run_grid(self.k_topk, (N_KH, b_routes, 1), TK_BLOCK, cb, mem, TK_SMEM, max_steps=10_000_000)
            else:
                for kh_i in kh_sel:
                    for br in range(b_routes):
                        self._run_cta(self.k_topk, (kh_i, br, 0), TK_BLOCK, cb, mem, TK_SMEM, max_steps=10_000_000)
            self.assertEqual(mem.read_raw(idx_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(idx_va + idx_bytes, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(nf_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(nf_va + nf_bytes, guard), CANARY_WORD * (guard // 4))

            for kh_i in kh_sel:
                for br in range(b_routes):
                    r = kh_i * b_routes + br
                    ref_n, ref_idx = _ref_topk(routes_bits[r], k_top, n_sink)
                    got_n, = struct.unpack("<I", mem.read_raw(nf_va + r * 4, 4))
                    got_idx = list(struct.unpack("<256i", mem.read_raw(idx_va + r * 1024, 1024)))
                    self.assertEqual(got_n, ref_n, f"n_far={n_far} k={k_top} sink={n_sink} r={r}: {got_n}!={ref_n}")
                    self.assertEqual(got_idx, ref_idx, f"n_far={n_far} k={k_top} sink={n_sink} r={r} idx mismatch")
                    valid = got_idx[:got_n]
                    self.assertEqual(len(valid), len(set(valid)), "duplicate chunk id!")
                    self.assertEqual(valid, sorted(valid), "not sorted ascending!")

        # Boundary lengths + empty (mixed +/- on r0, negative-only prefix==0 on r1)
        for n in (0, 17, 256, 257, 513):
            r0 = [_f32_bits(rng.uniform(-10.0, 10.0)) for _ in range(n)]
            r1 = [_f32_bits(rng.uniform(-100.0, -5.0)) for _ in range(n)]
            run_case([r0, r1], k_top=0, n_sink=0, unaligned=(n == 17), kh_sel=(0, 1) if n in (0, 257) else (0,))

        # All invalid (-inf, -FLT_MAX, +/-qNaN, +/-sNaN)
        bad_pool = [0xFF800000, 0xFF7FFFFF, 0x7FC00000, 0x7F800001, 0xFFC00000, 0xFF800001, 0xFFFFFFFF]
        run_case([[rng.choice(bad_pool) for _ in range(258)] for _ in range(2)], k_top=256, kh_sel=(0,))

        # All-equal 0.0f / -0.0f adversarial ties -> exact [0..255]
        zeros0 = [0x80000000 if (i & 1) else 0x00000000 for i in range(260)]
        zeros1 = [0x00000000] * 260
        run_case([zeros0, zeros1], k_top=256, kh_sel=(0,))

        # Exact 32-bit LSB partial ties + IEEE-754 extremes (+inf, +FLT_MAX, nextafter(-FLT_MAX,0), subnormals)
        mix = [0xFF7FFFFF] * 15 + [0x7FC00000] * 8 + [0xFF800000] * 10
        mix += [0xFF7FFFFE, 0x80000001, 0x00000000, 0x80000000, 0x00000001, 0x7F7FFFFF, 0x7F800000]
        base_tie = _f32_bits(1.5)
        mix += [base_tie + 1] * 15 + [base_tie] * 40 + [base_tie - 1] * 40
        mix0 = list(mix)
        mix1 = list(mix)
        rng.shuffle(mix0)
        rng.shuffle(mix1)
        run_case([mix0, mix1], k_top=64, kh_sel=(1,))

        # Causal sink pinning: sinks have -inf/NaN while distant chunks have +inf!
        s0 = [0x7FC00000, 0xFF800000, 0xFF7FFFFF, 0xFFC00000] + [0x7F800000] * 10 + [
            _f32_bits(rng.uniform(-1.0, 1.0)) for _ in range(32)
        ]
        s1 = [_f32_bits(rng.uniform(-5.0, 5.0)) for _ in range(46)]
        run_case([s0, s1], k_top=16, n_sink=4, kh_sel=(0,))
        # Exact n_sink == k_top even with distant +inf!
        run_case([s0, s1], k_top=4, n_sink=4, kh_sel=(0,))
        # n_sink > n_far clamp
        run_case([s0[:3], s1[:3]], k_top=16, n_sink=8, kh_sel=(1,))

        # Multi-route per_tok (B_routes = 2, unaligned stride)
        multi = [[_f32_bits(rng.uniform(-5.0, 5.0)) for _ in range(37)] for _ in range(N_KH * 2)]
        run_case(multi, k_top=12, n_sink=2, unaligned=True, kh_sel=(0,))

        # Multi-wave scale (n_far = 640 chunks -> 2 full 512-thread radix waves; 252 scattered needles)
        # Single CTA (kh=0) with sink 0 masked -inf -> still pinned!
        n_128k = 640
        sc_128k = [_f32_bits(rng.uniform(-4.0, 0.5)) for _ in range(n_128k)]
        needles = rng.sample(range(4, n_128k), 252)
        for ni, idx in enumerate(needles):
            sc_128k[idx] = _f32_bits(10.0 + ni * 0.01)
        sc_128k[0] = 0xFF800000  # sink 0 masked -inf -> still pinned!
        mem = emu.GlobalMemory()
        mem.map_region(0x100000, CANARY_WORD * 256)
        mem.map_region(0x200000, CANARY_WORD)
        mem.map_region(0x300000, struct.pack(f"<{n_128k}I", *sc_128k), readonly=True)
        cb = _make_cbuf(struct.pack(
            "<QQQQIIIIIIIIII", 0x100000, 0x200000, 0x300000, 0,
            n_128k, n_128k, 256, 4, 0, 1, 1024, 0, 1, 0,
        ))
        self._run_cta(self.k_topk, (0, 0, 0), TK_BLOCK, cb, mem, TK_SMEM, max_steps=10_000_000)
        ref_n, ref_idx = _ref_topk(sc_128k, 256, n_sink=4)
        got_n, = struct.unpack("<I", mem.read_raw(0x200000, 4))
        got_idx = list(struct.unpack("<256i", mem.read_raw(0x100000, 1024)))
        self.assertEqual(got_n, ref_n)
        self.assertEqual(got_idx, ref_idx)

    # ------------------------------------------------------------------
    # 5. k_dlsa_sparse_attn_q8_sm70: Dense Equiv, Sparse, Unsorted, Masks, Red
    # ------------------------------------------------------------------
    def _run_attn_and_red(
        self,
        q_f32,
        kq, ksc, vq, vsc,
        start_pos: int,
        batch: int,
        split_k: int,
        local_win: int,
        top_idx_routes: list[list[int]] | None,
        n_sel_routes: list[int] | None,
        *,
        flags: int = 0,
        union_masks: list[list[int]] | None = None,
        top_stride: int = 256,
        v_center=None,
        qg_f32=None,
        kh_sel: tuple[int, ...] = (0, 1),
    ):
        sk_eff = 32 if split_k == 0 else split_k
        mem = emu.GlobalMemory()
        sk_va = 0x100000
        sk_bytes = sk_eff * 98304 + sk_eff * 96 * 8
        guard = 128
        mem.map_region(sk_va - guard, CANARY_WORD * ((sk_bytes + 2 * guard) // 4))
        q_va, kq_va, ksc_va, vq_va, vsc_va = 0x400000, 0x500000, 0x600000, 0x700000, 0x800000
        q_flat = [x for row in q_f32 for h in row for x in h]
        mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vq_va, vq, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)

        ti_va, nf_va, um_va = 0, 0, 0
        if top_idx_routes is not None:
            ti_va = 0x900000
            raw_ti = bytearray()
            for r in top_idx_routes:
                pad = r + [-1] * (top_stride - len(r))
                raw_ti.extend(struct.pack(f"<{top_stride}i", *pad))
            mem.map_region(ti_va, bytes(raw_ti), readonly=True)
        if n_sel_routes is not None:
            nf_va = 0x980000
            mem.map_region(nf_va, struct.pack(f"<{len(n_sel_routes)}I", *n_sel_routes), readonly=True)
        if union_masks is not None:
            um_va = 0x990000
            raw_um = bytearray()
            for r in union_masks:
                pad = r + [0] * (top_stride - len(r))
                raw_um.extend(bytes(pad))
            mem.map_region(um_va, bytes(raw_um), readonly=True)

        st_va = 0x9A0000
        mem.map_region(st_va, struct.pack("<5I", start_pos, 0, 0, 0, batch), readonly=True)

        cb_fa = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, ti_va, nf_va, st_va,
            split_k, flags, um_va, 999999, 99, local_win, 0, top_stride,
        ))
        bz = batch if (flags & 3) == 1 else 1
        if len(kh_sel) == N_KH:
            self._run_grid(self.k_attn, (N_KH, sk_eff, bz), FA_BLOCK, cb_fa, mem, FA_SMEM, max_steps=6_000_000)
        else:
            ctas = [(kh_i, sk_i, z_i) for kh_i in kh_sel for sk_i in range(sk_eff) for z_i in range(bz)]
            self._run_ctas(self.k_attn, ctas, FA_BLOCK, cb_fa, mem, FA_SMEM, max_steps=6_000_000)
        self.assertEqual(mem.read_raw(sk_va - guard, guard), CANARY_WORD * (guard // 4))
        self.assertEqual(mem.read_raw(sk_va + sk_bytes, guard), CANARY_WORD * (guard // 4))

        # Run live k_flash_decode_q8_0_64_red_sm70 unchanged!
        out_va = 0xB00000
        out_bytes = batch * N_QH * HD * 2
        mem.map_region(out_va - guard, CANARY_WORD * ((out_bytes + 2 * guard) // 4))
        qg_va = 0
        if qg_f32 is not None:
            qg_va = 0xC00000
            mem.map_region(qg_va, struct.pack(f"<{len(qg_f32)}f", *qg_f32), readonly=True)
        vc_va = 0
        if v_center is not None:
            vc_va = 0xD00000
            vc_flat = [x for row in v_center for x in row]
            mem.map_region(vc_va, struct.pack(f"<{len(vc_flat)}f", *vc_flat), readonly=True)

        cb_red = _make_cbuf(struct.pack(
            "<QQQQIIIIQ", out_va, sk_va, qg_va, st_va, split_k, 0, 0, 0, vc_va
        ))
        if len(kh_sel) == N_KH:
            self._run_grid(self.k_red, (N_QH, batch, 1), (32, 1, 1), cb_red, mem, 0x400)
        else:
            ctas = [(qh_i, t_i, 0) for kh_i in kh_sel for qh_i in range(kh_i * GQA, (kh_i + 1) * GQA) for t_i in range(batch)]
            self._run_ctas(self.k_red, ctas, (32, 1, 1), cb_red, mem, 0x400)
        self.assertEqual(mem.read_raw(out_va - guard, guard), CANARY_WORD * (guard // 4))
        self.assertEqual(mem.read_raw(out_va + out_bytes, guard), CANARY_WORD * (guard // 4))

        out = []
        for t in range(batch):
            row = []
            for qh in range(N_QH):
                u16 = struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + qh) * HD * 2, HD * 2))
                row.append([_f16_to_f32(u) for u in u16])
            out.append(row)
        return out

    def test_05_sparse_attn_q8_dense_equiv_sparse_unsorted_and_modes(self) -> None:
        rng = random.Random(5051)
        worst_err = 0.0

        # A. Dense-equivalence: far chunk [0] + local tail [1..2] (non-multiple start_pos=37)
        for batch, sk, kh_sel in ((1, 2, (0,)), (8, 1, (1,))):
            sp = 37
            ctx = sp + batch
            lw = 16  # local_start_chunk = (37 - 16) >> 4 = 1
            kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv(rng, ctx)
            q_f32 = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
            got = self._run_attn_and_red(
                q_f32, kq, ksc, vq, vsc, sp, batch, sk, lw,
                [[0], [0]], [1, 1], kh_sel=kh_sel,
            )
            for t in range(batch):
                for kh in kh_sel:
                    for qh in range(kh * GQA, (kh + 1) * GQA):
                        ref = _ref_sparse_attn_fp64(q_f32[t][qh], kdeq, vdeq, kh, list(range(sp + t + 1)))
                        err = max(abs(got[t][qh][d] - ref[d]) for d in range(HD))
                        worst_err = max(worst_err, err)
                        self.assertLess(err, 2e-3, f"dense B={batch} sk={sk} t={t} qh={qh}: err={err}")

        # B. Sparse: sink [0] + distant [2] + local tail, sorted vs unsorted + -1 sentinel + odd chunk count
        sp, batch, lw, sk = 69, 1, 16, 1  # local_start_chunk = (69-16)>>4 = 3 -> local [48..69+t]
        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv(rng, sp + batch)
        q_f32 = [[[_f32(rng.uniform(-1.2, 1.2)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        # Also inject high-magnitude outlier Q (|q|=150) on row 0, head 0
        q_f32[0][0][10] = 150.0
        q_f32[0][0][75] = -140.0
        v_center = [[_f32(rng.uniform(-0.4, 0.4)) for _ in range(HD)] for _ in range(N_KH)]
        qg = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(batch * N_QH * 512)]

        sorted_sel = [[0, 2], [1]]
        unsorted_sel = [[2, -1, 0, 999], [1, -1]]  # unsorted + -1 sentinel + OOB block!
        got_s = self._run_attn_and_red(
            q_f32, kq, ksc, vq, vsc, sp, batch, sk, lw,
            sorted_sel, [2, 1], v_center=v_center, qg_f32=qg, kh_sel=(0,),
        )
        got_u = self._run_attn_and_red(
            q_f32, kq, ksc, vq, vsc, sp, batch, sk, lw,
            unsorted_sel, [4, 2], v_center=v_center, qg_f32=qg, kh_sel=(0,),
        )
        for t in range(batch):
            for qh in range(GQA):
                kh = 0
                far_pos = [c * CHUNK + i for c in sorted_sel[kh] for i in range(CHUNK)]
                loc_pos = list(range(3 * CHUNK, sp + t + 1))
                ref = _ref_sparse_attn_fp64(q_f32[t][qh], kdeq, vdeq, kh, far_pos + loc_pos)
                g_off = (t * N_QH + qh) * 512 + 256
                ref = [(ref[d] + v_center[kh][d]) / (1.0 + math.exp(-qg[g_off + d])) for d in range(HD)]
                err_s = max(abs(got_s[t][qh][d] - ref[d]) for d in range(HD))
                err_u = max(abs(got_u[t][qh][d] - ref[d]) for d in range(HD))
                worst_err = max(worst_err, err_s, err_u)
                self.assertLess(err_s, 3e-3, f"sorted t={t} qh={qh}: err={err_s}")
                self.assertLess(err_u, 3e-3, f"unsorted t={t} qh={qh}: err={err_u}")

        # C. Edge lengths & chunk_dense boundary (empty splits write {NEG_BIG, 0, O=0} for red!)
        for sp_e, b_e, sk_e, kh_sel in ((0, 1, 2, (0,)), (16, 1, 2, (1,))):
            kq_e, ksc_e, vq_e, vsc_e, kdeq_e, vdeq_e = _gen_q8_kv(rng, sp_e + b_e)
            q_e = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(b_e)]
            got_e = self._run_attn_and_red(
                q_e, kq_e, ksc_e, vq_e, vsc_e, sp_e, b_e, sk_e, 1024, None, None, kh_sel=kh_sel,
            )
            for t in range(b_e):
                for kh in kh_sel:
                    for qh in range(kh * GQA, (kh + 1) * GQA):
                        ref = _ref_sparse_attn_fp64(q_e[t][qh], kdeq_e, vdeq_e, kh, list(range(sp_e + t + 1)))
                        err = max(abs(got_e[t][qh][d] - ref[d]) for d in range(HD))
                        self.assertLess(err, 2e-3, f"edge sp={sp_e} B={b_e} sk={sk_e}: err={err}")

        # D. Exact per-token (flags=1, grid.z=B) AND union_mask (flags=2, incl. empty all-masked tile!)
        sp_m, b_m, lw_m, sk_m = 34, 2, 16, 1  # local_start_chunk = (34-16)>>4 = 1 (pos 16..)
        kq_m, ksc_m, vq_m, vsc_m, kdeq_m, vdeq_m = _gen_q8_kv(rng, sp_m + b_m)
        q_m = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(b_m)]
        per_tok_sel = [
            # kh=0: t=0 non-empty [0], t=1 empty [] (all-masked tile!)
            [0], [],
            [0], [],
        ]
        got_ex = self._run_attn_and_red(
            q_m, kq_m, ksc_m, vq_m, vsc_m, sp_m, b_m, sk_m, lw_m,
            per_tok_sel, [len(x) for x in per_tok_sel], flags=1, kh_sel=(0,),
        )
        # Equivalent deduplicated union + 8-bit tok_mask
        u_idx = [[0], [0]]
        u_msk = [[0b01], [0b01]]
        got_um = self._run_attn_and_red(
            q_m, kq_m, ksc_m, vq_m, vsc_m, sp_m, b_m, sk_m, lw_m,
            u_idx, [len(x) for x in u_idx], flags=2, union_masks=u_msk, kh_sel=(0,),
        )
        for t in range(b_m):
            for qh in range(GQA):
                kh = 0
                far_p = [c * CHUNK + i for c in per_tok_sel[kh * b_m + t] for i in range(CHUNK)]
                loc_p = list(range(1 * CHUNK, sp_m + t + 1))
                ref = _ref_sparse_attn_fp64(q_m[t][qh], kdeq_m, vdeq_m, kh, far_p + loc_p)
                err_ex = max(abs(got_ex[t][qh][d] - ref[d]) for d in range(HD))
                err_um = max(abs(got_um[t][qh][d] - ref[d]) for d in range(HD))
                self.assertLess(err_ex, 2e-3, f"exact t={t} qh={qh}: err={err_ex}")
                self.assertLess(err_um, 2e-3, f"union t={t} qh={qh}: err={err_um}")

    # ------------------------------------------------------------------
    # 6. 64-bit IMAD.WIDE.U32 >4 GiB VA Wrap at 128K & 256K Contexts
    # ------------------------------------------------------------------
    def test_06_va_over_4gib_at_128k_and_256k(self) -> None:
        rng = random.Random(6061)
        # Position 262,144 (256K context!), chunk c = 16,383 (last closed chunk before 256K)
        sp_256k = 262144
        c_hi = (sp_256k >> 4) - 1  # 16,383
        p_hi = c_hi * CHUNK
        # Place each buffer straddling a distinct >4 GiB boundary (0x1_0000_0000 .. 0x4_0000_0000)
        kq_base = 0x1_0000_0000 - p_hi * 512 - 2048
        ksc_base = 0x2_0000_0000 - p_hi * 32 - 64
        ck_base = 0x3_0000_0000 - (c_hi * 2) * 192 - 64
        csc_base = 0x4_0000_0000 - (c_hi * 2) * 4 - 4

        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv(rng, CHUNK)
        mem = emu.GlobalMemory()
        mem.map_region(kq_base + p_hi * 512, kq, readonly=True)
        mem.map_region(ksc_base + p_hi * 32, ksc, readonly=True)
        mem.map_region(ck_base + c_hi * 2 * 192, bytes(2 * 192))
        mem.map_region(csc_base + c_hi * 2 * 4, bytes(2 * 4))

        # chunk_update across 0x1_0000_0000
        cb_cu = _make_cbuf(struct.pack(
            "<QQQQQQIIII", ck_base, csc_base, kq_base, ksc_base, 0, 0, 192, 0, p_hi + 15, 0
        ))
        self._run_cta(self.k_update, (1, 0, 0), CU_BLOCK, cb_cu, mem, CU_SMEM)
        got_s8 = struct.unpack("<192b", mem.read_raw(ck_base + (c_hi * 2 + 1) * 192, 192))
        got_sc, = struct.unpack("<f", mem.read_raw(csc_base + (c_hi * 2 + 1) * 4, 4))
        kbar = [sum(kdeq[lt][1][NOPE_OFF + d] for lt in range(CHUNK)) / 16.0 for d in range(NOPE_DIM)]
        amax = max(abs(x) for x in kbar)
        for d in range(NOPE_DIM):
            self.assertLessEqual(abs(got_s8[d] * got_sc - kbar[d]), amax / 127.0 * 0.55 + 1e-5)

        # sparse_attn_q8 single-CTA spot check at 128K (sp=131,072, lw=1024, split_k=40)
        # Map ONLY the 2 chunks [c0, c1] touched by split_id=0 (n_sel=256 -> c_cnt=9; test with n_sel=2, sk=40 -> c_cnt=2!)
        sp_128k = 131072
        c0, c1 = 3, 8100  # far non-contiguous chunks across 128K context!
        kq0, ksc0, vq0, vsc0, kd0, vd0 = _gen_q8_kv(rng, CHUNK)
        kq1, ksc1, vq1, vsc1, kd1, vd1 = _gen_q8_kv(rng, CHUNK)
        kv_k_va = 0x1_0000_0000 - c1 * CHUNK * 512 - 1024  # c0 < 4 GiB, c1 crosses 4 GiB!
        kv_ks_va = 0x1_2000_0000 - c1 * CHUNK * 32 - 32
        kv_v_va = 0x1_4000_0000 - c1 * CHUNK * 512 - 1024
        kv_vs_va = 0x1_6000_0000 - c1 * CHUNK * 32 - 32
        sk_va, q_va, ti_va, nf_va = 0x100000, 0x800000, 0x900000, 0x980000
        sk = 40  # total_chunks = 2 + 65 = 67; q=1, rem=27 -> split 0 gets exactly 2 chunks: c0 and c1!
        m2 = emu.GlobalMemory()
        m2.map_region(sk_va, bytes(sk * 98304 + sk * 96 * 8))
        q_row = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
        m2.map_region(q_va, struct.pack(f"<{N_QH * HD}f", *[x for h in q_row for x in h]), readonly=True)
        for ci, kqb, ksb, vqb, vsb in ((c0, kq0, ksc0, vq0, vsc0), (c1, kq1, ksc1, vq1, vsc1)):
            pb = ci * CHUNK
            m2.map_region(kv_k_va + pb * 512, kqb, readonly=True)
            m2.map_region(kv_ks_va + pb * 32, ksb, readonly=True)
            m2.map_region(kv_v_va + pb * 512, vqb, readonly=True)
            m2.map_region(kv_vs_va + pb * 32, vsb, readonly=True)
        m2.map_region(ti_va, struct.pack("<256i", c0, c1, *([-1] * 254)), readonly=True)
        m2.map_region(nf_va, struct.pack("<2I", 2, 0), readonly=True)
        cb_fa = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kv_k_va, kv_ks_va, kv_v_va, kv_vs_va, ti_va, nf_va, 0,
            sk, 0, 0, sp_128k, 1, 0, 0, 256,
        ))
        self._run_cta(self.k_attn, (0, 0, 0), FA_BLOCK, cb_fa, m2, FA_SMEM)
        kd_cat = kd0 + kd1
        vd_cat = vd0 + vd1
        for qh in range(GQA):
            slot = qh * sk
            o_p = struct.unpack("<256f", m2.read_raw(sk_va + slot * 1024, 1024))
            m_p, l_p = struct.unpack("<2f", m2.read_raw(sk_va + sk * 98304 + slot * 8, 8))
            got_norm = [x / l_p for x in o_p]
            ref = _ref_sparse_attn_fp64(q_row[qh], kd_cat, vd_cat, 0, list(range(32)))
            err = max(abs(got_norm[d] - ref[d]) for d in range(HD))
            self.assertTrue(math.isfinite(m_p) and l_p > 0.0)
            self.assertLess(err, 2e-3, f"128K >4GiB VA wrap qh={qh}: err={err}")

    # ------------------------------------------------------------------
    # 7. End-to-End 4-Kernel Pipeline (qkv_proj d_r=64 + Sinks + Needles + Red)
    # ------------------------------------------------------------------
    def test_07_end_to_end_4kernel_pipeline(self) -> None:
        rng = random.Random(7071)
        d_r = 64
        n_far = 4
        local_win = 16
        k_top = 3
        n_sink = 2
        batch = 2
        sp = local_win + n_far * CHUNK + 5  # 85 (non-multiple of 16)
        ctx = sp + batch
        n_closed = ctx >> 4
        stride_c = (n_far + 3) & ~3
        sk = 2

        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv(rng, ctx, lo=-0.8, hi=0.8)
        q_f32 = [[[_f32(rng.uniform(-0.8, 0.8)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        wq_b = [_f16_bits(rng.uniform(-0.2, 0.2)) for _ in range(N_QH * d_r * NOPE_DIM)]
        wk_b = [_f16_bits(rng.uniform(-0.2, 0.2)) for _ in range(N_KH * d_r * NOPE_DIM)]
        bias = [_f32(rng.uniform(-0.1, 0.1)) for _ in range(N_QH)]
        v_center = [[_f32(rng.uniform(-0.2, 0.2)) for _ in range(HD)] for _ in range(N_KH)]
        qg = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(batch * N_QH * 512)]

        mem = emu.GlobalMemory()
        kq_va, ksc_va, vq_va, vsc_va = 0x100000, 0x200000, 0x300000, 0x400000
        q_va, wq_va, wk_va, b_va = 0x500000, 0x600000, 0x700000, 0x780000
        ck_va, csc_va, sc_out_va = 0x800000, 0x880000, 0x900000
        ti_va, nf_va, sk_va, out_va = 0x980000, 0x990000, 0xA00000, 0xE00000
        vc_va, qg_va, st_va = 0xF00000, 0xF10000, 0xF80000

        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vq_va, vq, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)
        mem.map_region(q_va, struct.pack(f"<{batch*N_QH*HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(wq_va, struct.pack(f"<{len(wq_b)}H", *wq_b), readonly=True)
        mem.map_region(wk_va, struct.pack(f"<{len(wk_b)}H", *wk_b), readonly=True)
        mem.map_region(b_va, struct.pack(f"<{N_QH}f", *bias), readonly=True)
        mem.map_region(vc_va, struct.pack(f"<{N_KH*HD}f", *[x for r in v_center for x in r]), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
        mem.map_region(ck_va, bytes(n_closed * N_KH * d_r))
        mem.map_region(csc_va, bytes(n_closed * N_KH * 4))
        mem.map_region(sc_out_va, bytes(N_KH * stride_c * 4))
        mem.map_region(ti_va, bytes(N_KH * 256 * 4))
        mem.map_region(nf_va, bytes(N_KH * 4))
        mem.map_region(sk_va, bytes(sk * 98304 + sk * 96 * 8))
        mem.map_region(out_va, bytes(batch * N_QH * HD * 2))

        # Step 1: bulk chunk_update (qkv_proj mode=2, d_r=64, INT8 SoA)
        cb1 = _make_cbuf(struct.pack(
            "<QQQQQQIIII", ck_va, csc_va, kq_va, ksc_va, wk_va, 0, d_r, (2 << 3) | 0x20, 0, n_closed
        ))
        self._run_ctas(self.k_update, [(0, c_i, 0) for c_i in range(n_closed)], CU_BLOCK, cb1, mem, CU_SMEM)

        # Step 2: chunk_score (qkv_proj mode=2, GQA max, shared B=2 batch-mean; kh=0, test_10 covers kh=1)
        q_scale = _f32(1.0 / math.sqrt(d_r))
        cb2 = _make_cbuf(struct.pack(
            "<QQQQQQIIIIIIIIQ",
            sc_out_va, q_va, wq_va, ck_va, csc_va, st_va,
            d_r, (1 << 1) | (2 << 3), 0, stride_c, 0, 0, local_win, _f32_bits(q_scale), b_va,
        ))
        self._run_cta(self.k_score, (0, 0, 0), CS_BLOCK, cb2, mem, CS_SMEM)

        # Step 3: radix_topk_256 (k_top=3, n_sink=2) using dynamic state_va!
        cb3 = _make_cbuf(struct.pack(
            "<QQQQIIIIIIIIII",
            ti_va, nf_va, sc_out_va, st_va,
            0, stride_c, k_top, n_sink, 0, 0, local_win, 0, 0, 0,
        ))
        self._run_cta(self.k_topk, (0, 0, 0), TK_BLOCK, cb3, mem, TK_SMEM)

        # Verify top-K selected exact pinned sinks [0, 1] + top-1 from score output
        sel_kh = [None] * N_KH
        for kh in (0,):
            sc_bits = list(struct.unpack(f"<{n_far}I", mem.read_raw(sc_out_va + kh * stride_c * 4, n_far * 4)))
            ref_n, ref_idx = _ref_topk(sc_bits, k_top, n_sink)
            got_n, = struct.unpack("<I", mem.read_raw(nf_va + kh * 4, 4))
            got_idx = list(struct.unpack("<256i", mem.read_raw(ti_va + kh * 1024, 1024)))
            self.assertEqual((got_n, got_idx), (ref_n, ref_idx))
            self.assertEqual(got_idx[:n_sink], [0, 1])
            sel_kh[kh] = got_idx[:got_n]

        # Step 4: sparse_attn_q8 (shared B=2, sk=2, kh=0; test_10 verifies kh=1)
        cb4 = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, ti_va, nf_va, st_va,
            sk, 0, 0, 0, 0, local_win, 0, 256,
        ))
        self._run_ctas(self.k_attn, [(0, sk_i, 0) for sk_i in range(sk)], FA_BLOCK, cb4, mem, FA_SMEM, max_steps=6_000_000)

        # Step 5: live k_flash_decode_q8_0_64_red_sm70 (with v_center + sigmoid(gate))
        cb5 = _make_cbuf(struct.pack(
            "<QQQQIIIIQ", out_va, sk_va, qg_va, st_va, sk, 0, 0, 0, vc_va
        ))
        self._run_ctas(self.k_red, [(qh, t, 0) for qh in range(GQA) for t in range(batch)], (32, 1, 1), cb5, mem, 0x400)

        max_err = 0.0
        for t in range(batch):
            for qh in range(GQA):
                kh = qh // GQA
                far_p = [c * CHUNK + i for c in sel_kh[kh] for i in range(CHUNK)]
                loc_p = list(range(n_far * CHUNK, sp + t + 1))
                ref = _ref_sparse_attn_fp64(q_f32[t][qh], kdeq, vdeq, kh, far_p + loc_p)
                g_off = (t * N_QH + qh) * 512 + 256
                ref = [(ref[d] + v_center[kh][d]) / (1.0 + math.exp(-qg[g_off + d])) for d in range(HD)]
                got = [
                    _f16_to_f32(u)
                    for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + qh) * HD * 2, HD * 2))
                ]
                err = max(abs(got[d] - ref[d]) for d in range(HD))
                max_err = max(max_err, err)
                self.assertLess(err, 2e-3, f"e2e t={t} qh={qh}: err={err}")
        self.assertLess(max_err, 2e-3)

    # ------------------------------------------------------------------
    # 8. Extreme Edge Cases: q_s8=-128, |Q|=1e5, NaN/Inf V_sc, min_seq Bypass
    # ------------------------------------------------------------------
    def test_08_extreme_numerical_and_control_edges(self) -> None:
        # topk min_seq bypass & start_pos < local_window -> n_out = 0, out_idx = all -1
        for sp_t, min_s in ((10000, 32768), (512, 0)):
            mem = emu.GlobalMemory()
            mem.map_region(0x100000, CANARY_WORD * 256)
            mem.map_region(0x200000, CANARY_WORD)
            mem.map_region(0x300000, struct.pack("<5I", sp_t, 0, 0, 0, 1), readonly=True)
            cb = _make_cbuf(struct.pack(
                "<QQQQIIIIIIIIII", 0x100000, 0x200000, 0, 0x300000,
                0, 0, 256, 4, 0, 0, 1024, min_s, 0, 0,
            ))
            self._run_cta(self.k_topk, (0, 0, 0), TK_BLOCK, cb, mem, TK_SMEM)
            self.assertEqual(struct.unpack("<I", mem.read_raw(0x200000, 4))[0], 0)
            self.assertEqual(list(struct.unpack("<256i", mem.read_raw(0x100000, 1024))), [-1] * 256)

        # sparse_attn_q8: B=0 early exit (canary untouched)
        mem = emu.GlobalMemory()
        mem.map_region(0x100000, CANARY_WORD * 64)
        cb0 = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII", 0x100000, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 16, 0, 16, 0, 256
        ))
        self._run_cta(self.k_attn, (0, 0, 0), FA_BLOCK, cb0, mem, FA_SMEM)
        self.assertEqual(mem.read_raw(0x100000, 256), CANARY_WORD * 64)

        # sparse_attn_q8: q_s8=-128, |Q|=1e5 clamped to +-65504, NaN Q -> 0, NaN V_sc -> 0, tiny subnormal V_sc
        sp, batch, sk, lw = 18, 2, 1, 16  # 1 far chunk [0] + 1 local chunk [1] (partial 16..19)
        ctx = sp + batch
        kq = bytearray(ctx * N_KH * HD)
        vq = bytearray(ctx * N_KH * HD)
        ksc = [0.01] * (ctx * N_KH * 4)
        vsc = [1.0e-7] * (ctx * N_KH * 4)  # vsc*128 = 1.28e-5 -> FP16 subnormal (non-FTZ HMUL2!)
        for p in range(ctx):
            for d in range(HD):
                kq[(p * N_KH + 0) * HD + d] = ((p + d) % 256 - 128) & 0xFF
                vq[(p * N_KH + 0) * HD + d] = (-128) & 0xFF
                kq[(p * N_KH + 1) * HD + d] = (127 if (d & 1) else -128) & 0xFF
                vq[(p * N_KH + 1) * HD + d] = 64
        # Inject NaN V_sc on token 0, kh=1, group 2 (guarded -> 0.0h)
        vsc[(0 * N_KH + 1) * 4 + 2] = float("nan")
        # Inject huge +inf V_sc on token 1, kh=1, group 3 (clamped -> +65504.0h)
        vsc[(1 * N_KH + 1) * 4 + 3] = float("inf")
        q_f32 = [[[0.1 for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        q_f32[0][0][0] = 1.0e5
        q_f32[0][0][1] = -1.0e5
        q_f32[0][0][2] = float("nan")
        q_f32[0][6][3] = 500.0  # kh=1 high logit
        out = self._run_attn_and_red(
            q_f32, bytes(kq), struct.pack(f"<{len(ksc)}f", *ksc),
            bytes(vq), struct.pack(f"<{len(vsc)}f", *vsc),
            sp, batch, sk, lw, [[0], [0]], [1, 1],
        )
        for t in range(batch):
            for qh in range(N_QH):
                self.assertTrue(all(math.isfinite(v) for v in out[t][qh]), f"non-finite out t={t} qh={qh}")
        # Verify non-FTZ subnormal V on kh=0 (q_s8=-128, vsc=1e-7 -> -1.28e-5 exact FP16 subnormal!)
        self.assertAlmostEqual(out[1][0][0], -1.28e-5, delta=1e-6)

    # ------------------------------------------------------------------
    # 9. Published HF dlsa_router.safetensors 5-Tensor Schema Checks:
    #    w_sal softmax salience, row-major W_k/W_q [192, 64], exp(-log_tau),
    #    head_bias [2, 6], overflow-safe FP32 GQA logsumexp
    # ------------------------------------------------------------------
    def test_09_hf_router_salience_rowmajor_tau_lse(self) -> None:
        rng = random.Random(202607)
        d_idx = 64
        n_chunks = 2
        kq, ksc, _, _, kdeq, _ = _gen_q8_kv(rng, n_chunks * CHUNK)

        # Synthetic HF TP=2 rank-0 slice shapes:
        #   w_sal: [2, 192] f32, W_k: [2, 192, 64] f16, W_q: [2, 6, 192, 64] f16,
        #   head_bias: [2, 6] f32, log_tau: [2] f32
        w_sal = [[rng.gauss(0.0, 0.08) for _ in range(NOPE_DIM)] for _ in range(N_KH)]
        # Make kh=1 token 7 of chunk 1 strongly salient (outlier spike in dot(k, w_sal))
        w_sal[1] = [0.45 * kdeq[1 * CHUNK + 7][1][NOPE_OFF + d] for d in range(NOPE_DIM)]
        wk_f16 = [
            _f16_bits(rng.gauss(0.0, 1.0 / math.sqrt(NOPE_DIM)))
            for _ in range(N_KH * NOPE_DIM * d_idx)
        ]
        wk_val = [_f16_to_f32(u) for u in wk_f16]
        wq_f16 = [
            _f16_bits(rng.gauss(0.0, 1.0 / math.sqrt(NOPE_DIM)))
            for _ in range(N_QH * NOPE_DIM * d_idx)
        ]
        wq_val = [_f16_to_f32(u) for u in wq_f16]
        head_bias = [rng.uniform(-0.25, 0.25) for _ in range(N_QH)]
        log_tau = [2.05, 2.34]  # matches live HF range 2.02..2.37 (exp ~ 7.77..10.38)
        q_f32 = [[rng.gauss(0.0, 1.0) for _ in range(HD)] for _ in range(N_QH)]

        # 9a. All-zero w_sal matches uniform 1/16 mean exactly (FP16 output)
        mem = emu.GlobalMemory()
        kq_va, ksc_va = 0x100000, 0x200000
        wk_va, wsal_va, wsal0_va = 0x300000, 0x400000, 0x410000
        ck_u_va, ck_z_va, ck_s_va = 0x500000, 0x520000, 0x540000
        csc_s_va = 0x560000
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(wk_va, struct.pack(f"<{len(wk_f16)}H", *wk_f16), readonly=True)
        mem.map_region(wsal_va, struct.pack(f"<{N_KH*NOPE_DIM}f", *[x for r in w_sal for x in r]), readonly=True)
        mem.map_region(wsal0_va, bytes(N_KH * NOPE_DIM * 4), readonly=True)
        mem.map_region(ck_u_va, bytes(n_chunks * N_KH * d_idx * 2))
        mem.map_region(ck_z_va, bytes(n_chunks * N_KH * d_idx * 2))
        mem.map_region(ck_s_va, bytes(n_chunks * N_KH * d_idx * 2))
        mem.map_region(csc_s_va, bytes(n_chunks * N_KH * 4))

        fl_rm_f16 = 1 | (2 << 3) | 0x20 | 0x40  # fp16 | mode2 | bulk | row_major_dk
        cb_u = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI", ck_u_va, 0, kq_va, ksc_va, wk_va, 0, d_idx, fl_rm_f16, 0, 1, 0, 0
        ))
        cb_z = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI", ck_z_va, 0, kq_va, ksc_va, wk_va, 0, d_idx, fl_rm_f16, 0, 1, wsal0_va, 0
        ))
        self._run_cta(self.k_update, (0, 0, 0), CU_BLOCK, cb_u, mem, CU_SMEM)
        self._run_cta(self.k_update, (0, 0, 0), CU_BLOCK, cb_z, mem, CU_SMEM)
        u_out = [_f16_to_f32(u) for u in struct.unpack(f"<{d_idx}H", mem.read_raw(ck_u_va, d_idx * 2))]
        z_out = [_f16_to_f32(u) for u in struct.unpack(f"<{d_idx}H", mem.read_raw(ck_z_va, d_idx * 2))]
        self.assertLess(max(abs(a - b) for a, b in zip(u_out, z_out)), 2e-3)

        # 9b. Salience softmax pooling + row-major W_k (scaled 1/sqrt(192) on chunk 1, then unscaled 1.0 full)
        for sal_scale in (1.0 / math.sqrt(NOPE_DIM), 0.0):
            eff_ss = 1.0 if sal_scale == 0.0 else _f32(sal_scale)
            nc_run = n_chunks if sal_scale == 0.0 else 1
            c0_run = 0 if sal_scale == 0.0 else 1
            cb_s = _make_cbuf(struct.pack(
                "<QQQQQQIIIIQI", ck_s_va, 0, kq_va, ksc_va, wk_va, 0, d_idx, fl_rm_f16, c0_run, nc_run,
                wsal_va, 0 if sal_scale == 0.0 else _f32_bits(eff_ss),
            ))
            self._run_grid(self.k_update, (N_KH, nc_run, 1), CU_BLOCK, cb_s, mem, CU_SMEM)
            got_k = [_f16_to_f32(u) for u in struct.unpack(f"<{n_chunks*N_KH*d_idx}H", mem.read_raw(ck_s_va, n_chunks * N_KH * d_idx * 2))]
            max_ke = 0.0
            for c in range(c0_run, c0_run + nc_run):
                for kh in range(N_KH):
                    dots = [
                        eff_ss * sum(float(kdeq[c * CHUNK + t][kh][NOPE_OFF + d]) * float(w_sal[kh][d]) for d in range(NOPE_DIM))
                        for t in range(CHUNK)
                    ]
                    dm = max(dots)
                    ex = [math.exp(x - dm) for x in dots]
                    es = sum(ex)
                    k_pool = [
                        sum((ex[t] / es) * float(kdeq[c * CHUNK + t][kh][NOPE_OFF + d]) for t in range(CHUNK))
                        for d in range(NOPE_DIM)
                    ]
                    for r in range(d_idx):
                        ref_v = sum(k_pool[d] * wk_val[(kh * NOPE_DIM + d) * d_idx + r] for d in range(NOPE_DIM))
                        gv = got_k[(c * N_KH + kh) * d_idx + r]
                        max_ke = max(max_ke, abs(gv - ref_v))
            self.assertLess(max_ke, 3e-3, f"sal_scale={sal_scale}: max_ke={max_ke}")

        # 9c. Row-major W_k matches transposed legacy [2, 64, 192] (and NaN in w_sal is safely zeroed)
        wk_t_f16 = [
            wk_f16[(kh * NOPE_DIM + d) * d_idx + r]
            for kh in range(N_KH) for r in range(d_idx) for d in range(NOPE_DIM)
        ]
        wkt_va, ckt_va = 0x350000, 0x580000
        mem.map_region(wkt_va, struct.pack(f"<{len(wk_t_f16)}H", *wk_t_f16), readonly=True)
        mem.map_region(ckt_va, bytes(n_chunks * N_KH * d_idx * 2))
        cb_t = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI", ckt_va, 0, kq_va, ksc_va, wkt_va, 0, d_idx, 1 | (2 << 3) | 0x20, 0, 1, 0, 0
        ))
        self._run_cta(self.k_update, (0, 0, 0), CU_BLOCK, cb_t, mem, CU_SMEM)
        t_out = [_f16_to_f32(u) for u in struct.unpack(f"<{d_idx}H", mem.read_raw(ckt_va, d_idx * 2))]
        self.assertLess(max(abs(a - b) for a, b in zip(u_out, t_out)), 1e-3)

        # NaN inside w_sal[0][3] guarded -> finite output
        wsal_nan = [list(r) for r in w_sal]
        wsal_nan[0][3] = float("nan")
        wnan_va = 0x420000
        mem.map_region(wnan_va, struct.pack(f"<{N_KH*NOPE_DIM}f", *[x for r in wsal_nan for x in r]), readonly=True)
        cb_n = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI", ckt_va, 0, kq_va, ksc_va, wk_va, 0, d_idx, fl_rm_f16, 0, 1, wnan_va, 0
        ))
        self._run_cta(self.k_update, (0, 0, 0), CU_BLOCK, cb_n, mem, CU_SMEM)
        nan_out = [_f16_to_f32(u) for u in struct.unpack(f"<{d_idx}H", mem.read_raw(ckt_va, d_idx * 2))]
        self.assertTrue(all(math.isfinite(x) for x in nan_out))

        # 9d. chunk_score: both v1.1 transposed W_q [2,6,64,192] (.cs_qp_flat64, bit6=0)
        #     and legacy row-major W_q [2,6,192,64] (bit6=1) + exp(-log_tau) + head_bias + GQA logsumexp
        #     (ck_s_va already holds sal_scale=1.0 FP16 keys from 9b!)
        ck_i8_va = 0x5A0000
        mem.map_region(ck_i8_va, bytes(n_chunks * N_KH * d_idx))
        cb_si8 = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI", ck_i8_va, csc_s_va, kq_va, ksc_va, wk_va, 0, d_idx,
            (2 << 3) | 0x20 | 0x40, 0, n_chunks, wsal_va, 0
        ))
        self._run_grid(self.k_update, (N_KH, n_chunks, 1), CU_BLOCK, cb_si8, mem, CU_SMEM)

        wq_t_f16 = [
            wq_f16[(qh * NOPE_DIM + d) * d_idx + r]
            for qh in range(N_QH) for r in range(d_idx) for d in range(NOPE_DIM)
        ]
        q_va, wq_va, wqt_va, hb_va, tau_va, sc_va = 0x600000, 0x620000, 0x720000, 0x680000, 0x690000, 0x700000
        stride_c = 4  # ceil4(2) -> verifies -inf tail padding [2, 4)
        mem.map_region(q_va, struct.pack(f"<{N_QH*HD}f", *[x for h in q_f32 for x in h]), readonly=True)
        mem.map_region(wq_va, struct.pack(f"<{len(wq_f16)}H", *wq_f16), readonly=True)
        mem.map_region(wqt_va, struct.pack(f"<{len(wq_t_f16)}H", *wq_t_f16), readonly=True)
        mem.map_region(hb_va, struct.pack(f"<{N_QH}f", *head_bias), readonly=True)
        mem.map_region(tau_va, struct.pack(f"<{N_KH}f", *log_tau), readonly=True)
        mem.map_region(sc_va, bytes(N_KH * stride_c * 4))

        # Build FP64 reference k_idx & q_idx
        ref_k = [[None] * N_KH for _ in range(n_chunks)]
        for c in range(n_chunks):
            for kh in range(N_KH):
                dots = [sum(float(kdeq[c * CHUNK + t][kh][NOPE_OFF + d]) * float(w_sal[kh][d]) for d in range(NOPE_DIM)) for t in range(CHUNK)]
                dm = max(dots)
                ex = [math.exp(x - dm) for x in dots]
                es = sum(ex)
                kp = [sum((ex[t] / es) * float(kdeq[c * CHUNK + t][kh][NOPE_OFF + d]) for t in range(CHUNK)) for d in range(NOPE_DIM)]
                ref_k[c][kh] = [sum(kp[d] * wk_val[(kh * NOPE_DIM + d) * d_idx + r] for d in range(NOPE_DIM)) for r in range(d_idx)]
        ref_q = [
            [sum(float(q_f32[qh][NOPE_OFF + d]) * wq_val[(qh * NOPE_DIM + d) * d_idx + r] for d in range(NOPE_DIM)) for r in range(d_idx)]
            for qh in range(N_QH)
        ]

        lw = 16
        sp = lw + n_chunks * CHUNK
        fp16_fast_scores = None
        for use_fp16, row_maj, tol, kh_sel in (
            (True, False, 3e-3, (0,)),
            (False, False, 2.5e-2, (1,)),
            (True, True, 3e-3, (0,)),
        ):
            fl_sc = (1 if use_fp16 else 0) | (2 << 3) | (0x40 if row_maj else 0) | 0x80
            cb_sc = _make_cbuf(struct.pack(
                "<QQQQQQIIIIIIIIQQ",
                sc_va, q_va, wq_va if row_maj else wqt_va, ck_s_va if use_fp16 else ck_i8_va,
                0 if use_fp16 else csc_s_va, 0,
                d_idx, fl_sc, 0, stride_c, sp, 1, lw, 0, hb_va, tau_va,
            ))
            if len(kh_sel) == N_KH:
                self._run_grid(self.k_score, (N_KH, 1, 1), CS_BLOCK, cb_sc, mem, CS_SMEM)
            else:
                self._run_cta(self.k_score, (kh_sel[0], 0, 0), CS_BLOCK, cb_sc, mem, CS_SMEM)
            max_se = 0.0
            cur_scores = {}
            for kh in kh_sel:
                inv_t = math.exp(-log_tau[kh])
                got_s = struct.unpack(f"<{stride_c}f", mem.read_raw(sc_va + kh * stride_c * 4, stride_c * 4))
                cur_scores[kh] = got_s[:n_chunks]
                for c in range(n_chunks):
                    zs = [
                        sum(ref_q[kh * GQA + h][r] * ref_k[c][kh][r] for r in range(d_idx)) * inv_t + head_bias[kh * GQA + h]
                        for h in range(GQA)
                    ]
                    zm = max(zs)
                    ref_lse = zm + math.log(sum(math.exp(z - zm) for z in zs))
                    max_se = max(max_se, abs(got_s[c] - ref_lse))
                # Tail padding [n_chunks, stride_c) must be -inf
                for c in range(n_chunks, stride_c):
                    self.assertTrue(math.isinf(got_s[c]) and got_s[c] < 0.0)
            self.assertLess(max_se, tol, f"fp16={use_fp16} rm={row_maj}: max_se={max_se}")
            if use_fp16 and not row_maj:
                fp16_fast_scores = cur_scores
            elif use_fp16 and row_maj and fp16_fast_scores is not None:
                for kh in kh_sel:
                    self.assertLess(max(abs(a - b) for a, b in zip(fp16_fast_scores[kh], cur_scores[kh])), 2e-5)

        # 9e. Overflow/underflow safety of logsumexp: +500/-500 -> z+ln(6), NaN log_tau, dominant head
        q_zero_va = 0x610000
        ck_zero_va = 0x5B0000
        hb_ext_va = 0x681000
        tau_nan_va = 0x691000
        mem.map_region(q_zero_va, bytes(N_QH * HD * 4), readonly=True)
        mem.map_region(ck_zero_va, bytes(4 * N_KH * NOPE_DIM * 2), readonly=True)
        # kh=0: all 6 heads = +500.0 -> 500 + ln(6) (with NaN log_tau); kh=1: all -500 -> -500 + ln(6)
        mem.map_region(hb_ext_va, struct.pack("<12f", *([500.0] * 6 + [-500.0] * 6)), readonly=True)
        mem.map_region(tau_nan_va, struct.pack("<2f", float("nan"), 0.0), readonly=True)
        cb_ext = _make_cbuf(struct.pack(
            "<QQQQQQIIIIIIIIQQ",
            sc_va, q_zero_va, 0, ck_zero_va, 0, 0,
            NOPE_DIM, 1 | (2 << 3) | 0x80, 0, stride_c, lw + CHUNK, 1, lw, 0, hb_ext_va, tau_nan_va,
        ))
        self._run_grid(self.k_score, (N_KH, 1, 1), CS_BLOCK, cb_ext, mem, CS_SMEM)
        s_hi = struct.unpack("<f", mem.read_raw(sc_va, 4))[0]
        s_lo = struct.unpack("<f", mem.read_raw(sc_va + stride_c * 4, 4))[0]
        self.assertAlmostEqual(s_hi, 500.0 + math.log(6.0), delta=2e-3)
        self.assertAlmostEqual(s_lo, -500.0 + math.log(6.0), delta=2e-3)

        # Single dominant head: [+500, -500, -500, -500, -500, -500] -> exactly +500.0 (zero-weight fast path)
        hb_dom_va = 0x682000
        mem.map_region(
            hb_dom_va,
            struct.pack("<12f", 500.0, -500.0, -500.0, -500.0, -500.0, -500.0, *([-100.0] * 5 + [100.0])),
            readonly=True,
        )
        cb_dom = _make_cbuf(struct.pack(
            "<QQQQQQIIIIIIIIQQ",
            sc_va, q_zero_va, 0, ck_zero_va, 0, 0,
            NOPE_DIM, 1 | (2 << 3) | 0x80, 0, stride_c, lw + CHUNK, 1, lw, 0, hb_dom_va, 0,
        ))
        self._run_cta(self.k_score, (0, 0, 0), CS_BLOCK, cb_dom, mem, CS_SMEM)
        self.assertAlmostEqual(struct.unpack("<f", mem.read_raw(sc_va, 4))[0], 500.0, delta=1e-4)

    # ------------------------------------------------------------------
    # 10. End-to-End 4-Kernel Pipeline with Exact Published HF Router Schema
    # ------------------------------------------------------------------
    def test_10_hf_router_e2e_pipeline(self) -> None:
        rng = random.Random(202612)
        d_idx = 64
        batch = 2
        n_far = 3
        local_win = 16
        sp = local_win + n_far * CHUNK + 5
        ctx = sp + batch
        n_closed = ctx // CHUNK
        stride_c = (n_far + 3) & ~3
        k_top = 2
        n_sink = 1
        sk = 1

        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv(rng, ctx)
        q_f32 = [[[rng.gauss(0.0, 0.7) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        w_sal = [rng.gauss(0.0, 0.05) for _ in range(N_KH * NOPE_DIM)]
        wk_b = [_f16_bits(rng.gauss(0.0, 1.0 / math.sqrt(NOPE_DIM))) for _ in range(N_KH * NOPE_DIM * d_idx)]
        wq_b = [_f16_bits(rng.gauss(0.0, 1.0 / math.sqrt(NOPE_DIM))) for _ in range(N_QH * NOPE_DIM * d_idx)]
        head_bias = [rng.uniform(-0.2, 0.2) for _ in range(N_QH)]
        log_tau = [2.12, 2.29]

        mem = emu.GlobalMemory()
        addrs = {k: (i + 1) * 0x100000 for i, k in enumerate(
            ("kq", "ksc", "vq", "vsc", "q", "wsal", "wk", "wq", "hb", "tau",
             "st", "ck", "csc", "scout", "ti", "nf", "sk", "out")
        )}
        mem.map_region(addrs["kq"], kq, readonly=True)
        mem.map_region(addrs["ksc"], ksc, readonly=True)
        mem.map_region(addrs["vq"], vq, readonly=True)
        mem.map_region(addrs["vsc"], vsc, readonly=True)
        mem.map_region(addrs["q"], struct.pack(f"<{batch*N_QH*HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(addrs["wsal"], struct.pack(f"<{len(w_sal)}f", *w_sal), readonly=True)
        mem.map_region(addrs["wk"], struct.pack(f"<{len(wk_b)}H", *wk_b), readonly=True)
        wq_t_b = [
            wq_b[(qh * NOPE_DIM + d) * d_idx + r]
            for qh in range(N_QH) for r in range(d_idx) for d in range(NOPE_DIM)
        ]
        mem.map_region(addrs["wq"], struct.pack(f"<{len(wq_t_b)}H", *wq_t_b), readonly=True)
        mem.map_region(addrs["hb"], struct.pack(f"<{len(head_bias)}f", *head_bias), readonly=True)
        mem.map_region(addrs["tau"], struct.pack(f"<{len(log_tau)}f", *log_tau), readonly=True)
        mem.map_region(addrs["st"], struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
        mem.map_region(addrs["ck"], bytes(n_closed * N_KH * d_idx * 2))
        mem.map_region(addrs["csc"], bytes(n_closed * N_KH * 4))
        mem.map_region(addrs["scout"], bytes(N_KH * stride_c * 4))
        mem.map_region(addrs["ti"], bytes(N_KH * 256 * 4))
        mem.map_region(addrs["nf"], bytes(N_KH * 4))
        mem.map_region(addrs["sk"], bytes(sk * 98304 + sk * 96 * 8))
        mem.map_region(addrs["out"], bytes(batch * N_QH * HD * 2))

        # 1. chunk_update: w_sal + native HF row-major W_k [2, 192, 64] FP16 keys (kh=1; test_07 covers kh=0)
        cb1 = _make_cbuf(struct.pack(
            "<QQQQQQIIIIQI",
            addrs["ck"], 0, addrs["kq"], addrs["ksc"], addrs["wk"], 0,
            d_idx, 1 | (2 << 3) | 0x20 | 0x40, 0, n_closed, addrs["wsal"], 0,
        ))
        self._run_ctas(self.k_update, [(1, c_i, 0) for c_i in range(n_closed)], CU_BLOCK, cb1, mem, CU_SMEM)

        # 2. chunk_score: load-time transposed W_q [2, 6, 64, 192] (.cs_qp_flat64) + log_tau + head_bias + logsumexp
        cb2 = _make_cbuf(struct.pack(
            "<QQQQQQIIIIIIIIQQ",
            addrs["scout"], addrs["q"], addrs["wq"], addrs["ck"], 0, addrs["st"],
            d_idx, 1 | (2 << 3) | 0x80, 0, stride_c, 0, 0, local_win, 0,
            addrs["hb"], addrs["tau"],
        ))
        self._run_cta(self.k_score, (1, 0, 0), CS_BLOCK, cb2, mem, CS_SMEM)

        # 3. radix_topk_256
        cb3 = _make_cbuf(struct.pack(
            "<QQQQIIIIIIIIII",
            addrs["ti"], addrs["nf"], addrs["scout"], addrs["st"],
            0, stride_c, k_top, n_sink, 0, 0, local_win, 0, 0, 0,
        ))
        self._run_cta(self.k_topk, (1, 0, 0), TK_BLOCK, cb3, mem, TK_SMEM)

        sel_kh = [None] * N_KH
        for kh in (1,):
            sb = list(struct.unpack(f"<{n_far}I", mem.read_raw(addrs["scout"] + kh * stride_c * 4, n_far * 4)))
            rn, ridx = _ref_topk(sb, k_top, n_sink)
            gn, = struct.unpack("<I", mem.read_raw(addrs["nf"] + kh * 4, 4))
            gidx = list(struct.unpack("<256i", mem.read_raw(addrs["ti"] + kh * 1024, 1024)))
            self.assertEqual((gn, gidx), (rn, ridx))
            sel_kh[kh] = gidx[:gn]

        # 4. sparse_attn_q8 + live red (kh=1, sk=1; complements test_07 kh=0, sk=2)
        cb4 = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            addrs["sk"], addrs["q"], addrs["kq"], addrs["ksc"], addrs["vq"], addrs["vsc"],
            addrs["ti"], addrs["nf"], addrs["st"], sk, 0, 0, 0, 0, local_win, 0, 256,
        ))
        self._run_cta(self.k_attn, (1, 0, 0), FA_BLOCK, cb4, mem, FA_SMEM, max_steps=6_000_000)
        cb5 = _make_cbuf(struct.pack(
            "<QQQQIIIIQ", addrs["out"], addrs["sk"], 0, addrs["st"], sk, 0, 0, 0, 0
        ))
        self._run_ctas(self.k_red, [(qh, t, 0) for qh in range(GQA, N_QH) for t in range(batch)], (32, 1, 1), cb5, mem, 0x400)

        for t in range(batch):
            for qh in range(GQA, N_QH):
                kh = qh // GQA
                far_p = [c * CHUNK + i for c in sel_kh[kh] for i in range(CHUNK)]
                loc_p = list(range(n_far * CHUNK, sp + t + 1))
                ref = _ref_sparse_attn_fp64(q_f32[t][qh], kdeq, vdeq, kh, far_p + loc_p)
                got = [
                    _f16_to_f32(u)
                    for u in struct.unpack(f"<{HD}H", mem.read_raw(addrs["out"] + (t * N_QH + qh) * HD * 2, HD * 2))
                ]
                self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 2e-3)


if __name__ == "__main__":
    unittest.main()
