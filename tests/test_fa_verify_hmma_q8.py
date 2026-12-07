#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline static-auditor & emu_sm70 verification suite for k_fa_verify_hmma_q8_0_64_sm70.

Zero third-party dependencies (pure Python stdlib + nasm/objcopy/nm or WSL equivalents
+ voltasm toolchain). Verifies without touching live GPUs:
  1. Standalone and wrapped `nasm -Werror` assembly (byte-identical `.rodata`).
  2. All 4 static SM70 auditors with 0 errors, 0 warnings, 0 notes:
     - toolchain/sass.py verify --arch SM70
     - toolchain/hazards.py
     - toolchain/audit_sass_sm70.py --disasm builtin
     - toolchain/check_raw_sm70.py --disasm builtin
  3. Resource invariants: MaxR <= R92 (regs=96), SMEM=0xFB00 <= 64 KiB (0x11),
     inner KV loop < 768 slots (12 KiB L0I$, Law 5), 0 SHFL inside KV unpack / QK^T,
     0 SMEM bank conflicts (max_way == 1) at runtime.
  4. Full batch sweep B=1..8 (+ B=0 early exit, B>8 clamp, dynamic state_va, sk=0->32).
  5. Sequence lengths L=1, 17, 31, 32, 33, 640, 4097, 65536, 262143.
  6. 64-bit IMAD.WIDE >4 GiB VA wrap (straddling 0x1_0000_0000 inside tile & across
     +16384/+1024 multi-tile pointer advance at L=262143).
  7. Numerical edge cases: q_s8=-128 (all 256 s8 values), amax=0, tiny subnormal scales
     (non-FTZ HMUL2), huge K/V scales (+inf/NaN V_sc clamp), extreme logits (+300/-inf),
     and VOTE.ANY O-rescale skip when corr == 1.0f.
  8. OOB canary protection on sk_buf_va and tight exact-bounds GlobalMemory mappings.
  9. Drop-in ABI merge via live k_flash_decode_q8_0_64_red_sm70 (ungated & gated).
 10. Direct accuracy comparison vs baseline k_flash_decode_q8_0_64_idp4a_sm70.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
KERNELS_DIR = REPO_ROOT / "engine" / "kernels"
KERNEL_ASM = KERNELS_DIR / "kernels_fa_verify_hmma_q8_sm70.asm"
DIAMOND_ASM = KERNELS_DIR / "kernels_diamond_vfp6_sm70.asm"

if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70 as emu  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402
import sass  # noqa: E402

FAV_SMEM_BYTES = 0xFB00
FAV_BLOCK = (384, 1, 1)
FAV_MAX_REG_ALLOWED = 92  # regs=96 minus >=3 Volta ITS reserved registers
FAV_L0I_MAX_SLOTS = 768   # Law 5: 12 KiB L0I$ cliff
N_QH = 12
N_KH = 2
GQA = 6
HD = 256
ATTN_SCALE = 1.0 / math.sqrt(HD)
CANARY_U32 = 0xDEADBEEF
CANARY_WORD = struct.pack("<I", CANARY_U32)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_to_f32(u: int) -> float:
    return emu.u16_to_f32(u)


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
    out = subprocess.check_output(["wsl", "wslpath", "-a", posix_win], text=True)
    return out.strip()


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


def _chunk_size(start_pos: int, batch: int, split_k: int) -> int:
    sk = 32 if split_k == 0 else split_k
    max_end = start_pos + batch
    return max(16, (max_end + sk - 1) // sk)


def _make_cbuf(
    sk_va: int,
    q_va: int,
    kq_va: int,
    ksc_va: int,
    vq_va: int,
    vsc_va: int,
    state_va: int,
    split_k: int,
    start_pos: int,
    batch: int,
) -> emu.ConstantMemory:
    cb = emu.ConstantMemory()
    payload = struct.pack(
        "<QQQQQQQIII",
        sk_va,
        q_va,
        kq_va,
        ksc_va,
        vq_va,
        vsc_va,
        state_va,
        split_k,
        start_pos,
        batch,
    )
    cb.set_bank(0, bytes(0x160) + payload + bytes(0x1000 - 0x160 - len(payload)))
    return cb


def _gen_q8_kv_slice(
    rng: random.Random,
    n_tok: int,
    *,
    lo: float = -1.5,
    hi: float = 1.5,
    scale_mul: float = 1.0,
) -> tuple[bytes, bytes, bytes, bytes, list, list]:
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


def _fp64_attn_slice(
    q_row: list[float],
    kdeq: list,
    vdeq: list,
    kh: int,
    p_lo: int,
    p_hi: int,
) -> tuple[list[float], float, float]:
    """Exact FP64 unnormalized split-K reference (O_part, m_part, l_part) for [p_lo, p_hi)."""
    scores = [
        sum(float(q_row[d]) * float(kdeq[p][kh][d]) for d in range(HD)) * ATTN_SCALE
        for p in range(p_lo, p_hi)
    ]
    m_val = max(scores)
    if math.isinf(m_val) and m_val < 0:
        return [0.0] * HD, float("-inf"), 0.0
    ws = [0.0 if (math.isinf(s) and s < 0) else math.exp(s - m_val) for s in scores]
    l_val = sum(ws)
    o_val = [
        sum(ws[i] * float(vdeq[p_lo + i][kh][d]) for i in range(p_hi - p_lo))
        for d in range(HD)
    ]
    return o_val, m_val, l_val


def _merge_splits_fp64(parts: list[tuple[list[float], float, float]]) -> list[float]:
    m_all = max(m for _, m, _ in parts)
    l_all = 0.0
    acc = [0.0] * HD
    for o_p, m_p, l_p in parts:
        if l_p <= 0.0:
            continue
        w = math.exp(m_p - m_all)
        l_all += l_p * w
        for d in range(HD):
            acc[d] += o_p[d] * w
    return [x / l_all for x in acc]


def _read_slot(mem: emu.GlobalMemory, sk_va: int, sk: int, t: int, qh: int, sp: int):
    slot = (t * N_QH + qh) * sk + sp
    o_p = list(struct.unpack("<256f", mem.read_raw(sk_va + slot * 1024, 1024)))
    m_p, l_p = struct.unpack("<2f", mem.read_raw(sk_va + sk * 98304 + slot * 8, 8))
    return o_p, m_p, l_p


class TestFaVerifyHmmaQ8Sm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.via_wsl = _use_wsl()
        if not cls.via_wsl and _find_nasm_exe() is None:
            raise unittest.SkipTest("nasm (native or WSL) not available")
        cls._td = tempfile.TemporaryDirectory(prefix="fav_hmma_q8_")
        try:
            td = Path(cls._td.name)

            # 1. Wrapped build (%include sass_sm70.inc + kernel module)
            wrap_asm = td / "wrap_fav.asm"
            wrap_asm.write_text(
                "bits 64\n"
                "default rel\n"
                '%include "sass_sm70.inc"\n'
                "section .rodata\n"
                "align 256\n"
                "global sass_kernels_start, sass_kernels_end\n"
                "sass_kernels_start:\n"
                '%include "kernels_fa_verify_hmma_q8_sm70.asm"\n'
                "sass_kernels_end:\n",
                encoding="utf-8",
                newline="\n",
            )
            cls.wrap_obj = td / "wrap_fav.o"
            cls.wrap_bin = td / "wrap_fav.bin"
            cls.fav_raw, cls.fav_syms = _assemble_and_extract(
                wrap_asm, cls.wrap_obj, cls.wrap_bin, cls.via_wsl
            )

            # 2. Standalone build
            cls.standalone_obj = td / "standalone_fav.o"
            cls.standalone_bin = td / "standalone_fav.bin"
            cls.standalone_raw, _ = _assemble_and_extract(
                KERNEL_ASM, cls.standalone_obj, cls.standalone_bin, cls.via_wsl
            )

            # 3. Existing DIAMOND module (for drop-in red + IDP4A comparison)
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
            cls.dia_obj = td / "wrap_dia.o"
            cls.dia_bin = td / "wrap_dia.bin"
            cls.dia_raw, cls.dia_syms = _assemble_and_extract(
                dia_asm, cls.dia_obj, cls.dia_bin, cls.via_wsl
            )
        except Exception:
            cls._td.cleanup()
            raise

        def _slice_sym(raw: bytes, syms: dict[str, int], name: str) -> bytes:
            ks = sorted(
                (addr, s)
                for s, addr in syms.items()
                if s.startswith("k_") and "." not in s
            )
            for idx, (addr, s) in enumerate(ks):
                if s == name:
                    end = ks[idx + 1][0] if idx + 1 < len(ks) else len(raw)
                    return raw[addr:end]
            raise KeyError(name)

        cls.red_raw = _slice_sym(cls.dia_raw, cls.dia_syms, "k_flash_decode_q8_0_64_red_sm70")
        cls.idp4a_raw = _slice_sym(cls.dia_raw, cls.dia_syms, "k_flash_decode_q8_0_64_idp4a_sm70")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _run_fav_grid(
        self,
        mem: emu.GlobalMemory,
        cb: emu.ConstantMemory,
        split_k: int,
        *,
        max_steps: int = 800000,
    ) -> emu.EmuStats:
        em = emu.Sm70Emulator(
            self.fav_raw,
            gmem=mem,
            cbuf=cb,
            smem_size=FAV_SMEM_BYTES,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        return em.run_grid((N_KH, split_k, 1), FAV_BLOCK)

    def _run_fav_cta(
        self,
        mem: emu.GlobalMemory,
        cb: emu.ConstantMemory,
        kh: int,
        split_id: int,
        *,
        max_steps: int = 800000,
    ) -> emu.EmuStats:
        em = emu.Sm70Emulator(
            self.fav_raw,
            gmem=mem,
            cbuf=cb,
            smem_size=FAV_SMEM_BYTES,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        _, st = em.run_cta(FAV_BLOCK, (kh, split_id, 0))
        return st

    # ------------------------------------------------------------------
    # 1. All 4 Static Auditors + L0I$ / Reg / SMEM / Zero-SHFL Invariants
    # ------------------------------------------------------------------
    def test_01_static_auditors_and_hardware_laws(self) -> None:
        self.assertEqual(self.fav_raw, self.standalone_raw, "Wrapped vs standalone .rodata mismatch")
        self.assertEqual(len(self.fav_raw) % 256, 0, "Kernel not 256B-aligned")
        self.assertLessEqual(FAV_SMEM_BYTES, 65536, "SMEM exceeds 0x11 64 KiB carveout")

        # Auditor 1: sass.py verify --arch SM70 (100% round-trip + all_entries hazard report)
        img = images.read_image(self.wrap_bin)
        ev = sass.verify(img, "SM70")
        self.assertEqual(ev["roundtrip_bytes"], len(self.fav_raw))
        self.assertEqual(ev["findings"], [], f"sass.py findings: {ev['findings']}")

        # Auditor 2: hazards.py (0 errors, 0 warnings, 0 notes)
        insns = list(codec.instructions(self.fav_raw, 0, "SM70"))
        fs = hazards.audit(insns)
        self.assertEqual(fs, [], f"hazards.py findings: {fs}")

        # Auditor 3: audit_sass_sm70.py --disasm builtin
        entries = [(0, "k_fa_verify_hmma_q8_0_64_sm70")]
        n_k, n_slots, n_bytes, backend = audit_sass_sm70.audit_blob(
            self.fav_raw, entries, disasm_mode="builtin"
        )
        self.assertEqual((n_k, n_slots, n_bytes, backend), (1, len(insns), len(self.fav_raw), "builtin"))

        # Auditor 4: check_raw_sm70.py --disasm builtin (CFG RAW + MIO addr/src WAR)
        dis = check_raw_sm70.disassemble_chunk(self.fav_raw, "builtin", name="k_fa_verify_hmma_q8_0_64_sm70")
        raw_errs, war_errs = check_raw_sm70.analyze_kernel(self.fav_raw, dis)
        self.assertEqual(raw_errs, set(), f"check_raw_sm70 RAW errors: {raw_errs}")
        self.assertEqual(war_errs, set(), f"check_raw_sm70 WAR errors: {war_errs}")

        # Resource checks: MaxR <= R92 (regs=96), L0I$ inner loop < 768 slots
        max_r = max(
            v for ins in insns for k, v in ins.values.items() if k in "DABC" and v != 255
        )
        self.assertLessEqual(max_r, FAV_MAX_REG_ALLOWED, f"MaxR=R{max_r} exceeds R{FAV_MAX_REG_ALLOWED}")

        loop_start = self.fav_syms["k_fa_verify_hmma_q8_0_64_sm70.fav_tilelp"]
        loop_end = self.fav_syms["k_fa_verify_hmma_q8_0_64_sm70.fav_ep"]
        loop_slots = (loop_end - loop_start) // 16
        self.assertLess(loop_slots, FAV_L0I_MAX_SLOTS, f"Inner loop {loop_slots} >= 768 L0I$ slots")

        # Zero SHFL inside KV unpack (fav_tilelp .. fav_kv_ready) and QK^T (fav_g0_lp .. fav_g1_lp+...)
        kv_ready = self.fav_syms["k_fa_verify_hmma_q8_0_64_sm70.fav_kv_ready"]
        upk_shfl = [ins for ins in insns if loop_start <= ins.pc < kv_ready and ins.form.name.startswith("SHFL")]
        self.assertEqual(upk_shfl, [], f"Forbidden SHFL inside KV unpack: {upk_shfl}")

        g0_lp = self.fav_syms["k_fa_verify_hmma_q8_0_64_sm70.fav_g0_lp"]
        g1_lp = self.fav_syms["k_fa_verify_hmma_q8_0_64_sm70.fav_g1_lp"]
        qk_shfl = [ins for ins in insns if kv_ready <= ins.pc < g1_lp + 0x200 and ins.form.name.startswith("SHFL")]
        self.assertEqual(qk_shfl, [], f"Unexpected SHFL inside QK^T: {qk_shfl}")
        self.assertGreater(g1_lp, g0_lp)

        # CLI invocation smoke check for sass.py subprocess
        cli_out = subprocess.check_output(
            [sys.executable, "-B", str(TOOLCHAIN_DIR / "sass.py"), "verify", "--arch", "SM70", str(self.wrap_bin)],
            text=True,
        )
        self.assertIn("'errors': 0, 'warnings': 0, 'notes': 0", cli_out)

    # ------------------------------------------------------------------
    # 2. Full Batch Sweep B = 1..8 + B=0 early exit + B>8 clamp + state_va + sk=0
    # ------------------------------------------------------------------
    def test_02_batch_sweep_b1_to_b8_and_controls(self) -> None:
        rng = random.Random(101)
        worst_err = 0.0
        for batch in range(1, 9):
            ctx_len = 20 + batch  # spans 21..28 (partial tile + causal mask!)
            start_pos = ctx_len - batch
            split_k = 2
            sk_eff = split_k
            chunk = _chunk_size(start_pos, batch, split_k)

            q_f32 = [
                [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv_slice(rng, ctx_len)

            mem = emu.GlobalMemory()
            sk_va = 0x100000
            sk_bytes = sk_eff * 98304 + sk_eff * 96 * 8
            guard = 256
            mem.map_region(sk_va - guard, CANARY_WORD * ((sk_bytes + 2 * guard) // 4))
            q_va, kq_va, ksc_va, vq_va, vsc_va = 0x400000, 0x500000, 0x600000, 0x700000, 0x800000
            q_flat = [x for row in q_f32 for h in row for x in h]
            # Exact tight byte mappings (0 padding -> traps any 1-byte OOB LDG!)
            mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
            mem.map_region(kq_va, kq, readonly=True)
            mem.map_region(ksc_va, ksc, readonly=True)
            mem.map_region(vq_va, vq, readonly=True)
            mem.map_region(vsc_va, vsc, readonly=True)

            use_state = (batch % 2 == 0)
            st_va = 0
            if use_state:
                st_va = 0x900000
                mem.map_region(st_va, struct.pack("<5I", start_pos, 0, 0, 0, batch), readonly=True)
                cb = _make_cbuf(sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, st_va, split_k, 99999, 99)
            else:
                cb = _make_cbuf(sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, 0, split_k, start_pos, batch)

            st = self._run_fav_grid(mem, cb, sk_eff)
            self.assertEqual(st.smem_bank_conflicts, 0, f"B={batch}: bank conflicts={st.smem_bank_conflicts}")
            self.assertEqual(st.smem_max_way, 1, f"B={batch}: max_way={st.smem_max_way}")
            self.assertGreater(st.hmma_steps, 0)

            # Verify guard pages untouched
            self.assertEqual(mem.read_raw(sk_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(sk_va + sk_bytes, guard), CANARY_WORD * (guard // 4))

            # Verify valid outputs + unused row/split canaries
            for t in range(8):
                for qh in range(N_QH):
                    kh = qh // GQA
                    if t >= batch:
                        for sp in range(sk_eff):
                            slot = (t * N_QH + qh) * sk_eff + sp
                            self.assertEqual(mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256)
                            self.assertEqual(mem.read_raw(sk_va + sk_eff * 98304 + slot * 8, 8), CANARY_WORD * 2)
                        continue
                    end_pos = start_pos + t + 1
                    parts = []
                    for sp in range(sk_eff):
                        p_lo = sp * chunk
                        slot = (t * N_QH + qh) * sk_eff + sp
                        if p_lo >= end_pos:
                            self.assertEqual(mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256)
                            self.assertEqual(mem.read_raw(sk_va + sk_eff * 98304 + slot * 8, 8), CANARY_WORD * 2)
                            continue
                        parts.append(_read_slot(mem, sk_va, sk_eff, t, qh, sp))
                    o_got = _merge_splits_fp64(parts)
                    o_ref_u, _, l_ref = _fp64_attn_slice(q_f32[t][qh], kdeq, vdeq, kh, 0, end_pos)
                    o_ref = [x / l_ref for x in o_ref_u]
                    err = max(abs(a - b) for a, b in zip(o_got, o_ref))
                    worst_err = max(worst_err, err)
                    self.assertLessEqual(err, 1e-3, f"B={batch} t={t} qh={qh}: err={err:.6e}")

        # B=0 early exit (zero memory touched)
        mem0 = emu.GlobalMemory()
        mem0.map_region(0x100000, CANARY_WORD * 256)
        cb0 = _make_cbuf(0x100000, 0, 0, 0, 0, 0, 0, 1, 0, 0)
        st0 = self._run_fav_cta(mem0, cb0, 0, 0)
        self.assertEqual(st0.hmma_steps, 0)
        self.assertEqual(mem0.read_raw(0x100000, 1024), CANARY_WORD * 256)

        # B=13 clamped to 8 + split_k=0 defaults to 32 (only split_id=0 active for L=8)
        mem_c = emu.GlobalMemory()
        sk_def = 32
        sk_sz = sk_def * 98304 + sk_def * 96 * 8
        mem_c.map_region(0x100000, CANARY_WORD * (sk_sz // 4))
        q8 = [0.25] * (8 * N_QH * HD)  # exact B=8 bytes (no rows 8..12 mapped!)
        kq, ksc, vq, vsc, _, _ = _gen_q8_kv_slice(rng, 8)
        mem_c.map_region(0x500000, struct.pack(f"<{len(q8)}f", *q8), readonly=True)
        mem_c.map_region(0x600000, kq, readonly=True)
        mem_c.map_region(0x700000, ksc, readonly=True)
        mem_c.map_region(0x800000, vq, readonly=True)
        mem_c.map_region(0x900000, vsc, readonly=True)
        cb_c = _make_cbuf(0x100000, 0x500000, 0x600000, 0x700000, 0x800000, 0x900000, 0, 0, 0, 13)
        self._run_fav_cta(mem_c, cb_c, 0, 0)
        st_empty = self._run_fav_cta(mem_c, cb_c, 0, 1)  # p_start=16 >= max_end=8 -> early exit!
        self.assertEqual(st_empty.hmma_steps, 0)
        o_t7, m_t7, l_t7 = _read_slot(mem_c, 0x100000, sk_def, 7, 0, 0)
        self.assertTrue(all(math.isfinite(x) for x in o_t7) and math.isfinite(m_t7) and l_t7 > 0.0)
        self.assertLessEqual(worst_err, 1e-3)
        print(f"[B=1..8 SWEEP] worst max_abs_err={worst_err:.6e} (0 bank conflicts)", flush=True)

    # ------------------------------------------------------------------
    # 3. Exact Sequence Lengths L = 1, 17, 31, 32, 33 (incl. 2-tile pipeline!)
    # ------------------------------------------------------------------
    def test_03_short_and_boundary_lengths(self) -> None:
        rng = random.Random(202)
        cases = [
            (1, 1, 2),    # L=1, split 1 early-exits
            (17, 3, 2),   # L=17, chunk=16 -> split 1 has 1 tok, empty for t=0,1
            (31, 5, 1),   # L=31, partial single tile (<32)
            (32, 8, 1),   # L=32, exact single full tile (==32)
            (33, 8, 1),   # L=33, 2-tile SW-pipelined loop (32 + 1)
            (33, 8, 2),   # L=33, non-pow2 splits (17 + 16)
        ]
        for ctx_len, batch, split_k in cases:
            start_pos = ctx_len - batch
            chunk = _chunk_size(start_pos, batch, split_k)
            q_f32 = [
                [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv_slice(rng, ctx_len)
            mem = emu.GlobalMemory()
            sk_va = 0x100000
            sk_sz = split_k * 98304 + split_k * 96 * 8
            mem.map_region(sk_va, CANARY_WORD * (sk_sz // 4))
            q_flat = [x for row in q_f32 for h in row for x in h]
            mem.map_region(0x400000, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
            mem.map_region(0x500000, kq, readonly=True)
            mem.map_region(0x600000, ksc, readonly=True)
            mem.map_region(0x700000, vq, readonly=True)
            mem.map_region(0x800000, vsc, readonly=True)
            cb = _make_cbuf(sk_va, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, split_k, start_pos, batch)
            st = self._run_fav_grid(mem, cb, split_k)
            self.assertEqual(st.smem_bank_conflicts, 0, f"L={ctx_len} sk={split_k}: bank conflicts")

            max_err = 0.0
            for t in range(batch):
                end_pos = start_pos + t + 1
                for qh in range(N_QH):
                    kh = qh // GQA
                    parts = []
                    for sp in range(split_k):
                        if sp * chunk < end_pos:
                            parts.append(_read_slot(mem, sk_va, split_k, t, qh, sp))
                    o_got = _merge_splits_fp64(parts)
                    o_ref_u, _, l_ref = _fp64_attn_slice(q_f32[t][qh], kdeq, vdeq, kh, 0, end_pos)
                    o_ref = [x / l_ref for x in o_ref_u]
                    max_err = max(max_err, max(abs(a - b) for a, b in zip(o_got, o_ref)))
            self.assertLessEqual(
                max_err, 1e-3, f"L={ctx_len} B={batch} sk={split_k}: max_err={max_err:.6e}"
            )
            print(f"[LEN] L={ctx_len} B={batch} sk={split_k}: max_abs_err={max_err:.6e}", flush=True)

    # ------------------------------------------------------------------
    # 4. Long-Context L = 640, 4097, 65536, 262143 + >4 GiB VA Wrap!
    # ------------------------------------------------------------------
    def test_04_long_context_and_4gib_va_wrap(self) -> None:
        rng = random.Random(303)
        # (L, B, split_k, splits_to_run, wrap_4gib)
        # Sparse GlobalMemory maps ONLY the active split's exact token range so any
        # 32-bit offset truncation or off-by-one addressing immediately raises OOBMemoryError!
        cases = [
            (640, 8, 40, [0, 19, 39], False),
            (4097, 8, 129, [0, 64, 128], False),
            (65536, 8, 2048, [0, 1023, 2047], False),
            # L=262143, 1-tile tail (31 tok) crossing 0x1_0000_0000 4 GiB boundary!
            (262143, 8, 8192, [8191], True),
            # L=262143, 2-tile tail (32 + 31 = 63 tok) crossing 0x1_0000_0000 across +16384/+1024 advance!
            (262143, 8, 4096, [4095], True),
        ]
        for ctx_len, batch, split_k, split_ids, wrap_4g in cases:
            start_pos = ctx_len - batch
            chunk = _chunk_size(start_pos, batch, split_k)
            q_f32 = [
                [[_f32(rng.uniform(-0.8, 0.8)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            q_flat = [x for row in q_f32 for h in row for x in h]

            for sp in split_ids:
                p_lo = sp * chunk
                p_hi = min(p_lo + chunk, ctx_len)
                n_tok = p_hi - p_lo
                kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv_slice(rng, n_tok)

                mem = emu.GlobalMemory()
                if wrap_4g:
                    # Place midpoint of this split's K_q8, V_q8, K_sc, V_sc right at 0x1_0000_0000!
                    mid_tok = p_lo + (n_tok // 2)
                    kq_va = (0x1_0000_0000 - mid_tok * 512) & ~0xFF
                    vq_va = (0x2_0000_0000 - mid_tok * 512) & ~0xFF
                    ksc_va = (0x3_0000_0000 - mid_tok * 32) & ~0xF
                    vsc_va = (0x4_0000_0000 - mid_tok * 32) & ~0xF
                    q_va = 0x5_0000_0000 - 4096  # wraps 0x5_0000_0000!
                    sk_va = 0x6_0000_0000 - (sp * 1024 + 512)  # >4 GiB + wraps!
                    # Confirm K_q8 slice strictly straddles 0x1_0000_0000
                    self.assertLess(kq_va + p_lo * 512, 0x1_0000_0000)
                    self.assertGreater(kq_va + p_hi * 512, 0x1_0000_0000)
                else:
                    kq_va = 0x1_0000_0000
                    ksc_va = 0x1_4000_0000
                    vq_va = 0x1_8000_0000
                    vsc_va = 0x1_C000_0000
                    q_va = 0x0_0040_0000
                    sk_va = 0x2_0000_0000

                # Map ONLY exact active token slice (p_lo .. p_hi)
                mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
                mem.map_region(kq_va + p_lo * 512, kq, readonly=True)
                mem.map_region(ksc_va + p_lo * 32, ksc, readonly=True)
                mem.map_region(vq_va + p_lo * 512, vq, readonly=True)
                mem.map_region(vsc_va + p_lo * 32, vsc, readonly=True)

                # Sparse-map ONLY this split_id's output slots across all (t, qh)
                for t in range(batch):
                    for qh in range(N_QH):
                        slot = (t * N_QH + qh) * split_k + sp
                        mem.map_region(sk_va + slot * 1024, CANARY_WORD * 256)
                        mem.map_region(sk_va + split_k * 98304 + slot * 8, CANARY_WORD * 2)

                cb = _make_cbuf(
                    sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, 0, split_k, start_pos, batch
                )
                kh_check = 1 if (sp % 2 == 1) else 0
                st = self._run_fav_cta(mem, cb, kh_check, sp)
                self.assertEqual(st.smem_bank_conflicts, 0)

                max_err = 0.0
                for t in range(batch):
                    end_pos = start_pos + t + 1
                    loc_hi = min(n_tok, end_pos - p_lo)
                    for qh in range(kh_check * GQA, (kh_check + 1) * GQA):
                        if loc_hi <= 0:
                            # Empty causal split for this token: canary must be untouched!
                            slot = (t * N_QH + qh) * split_k + sp
                            self.assertEqual(mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256)
                            self.assertEqual(
                                mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8), CANARY_WORD * 2
                            )
                            continue
                        o_got, m_got, l_got = _read_slot(mem, sk_va, split_k, t, qh, sp)
                        o_ref, m_ref, l_ref = _fp64_attn_slice(
                            q_f32[t][qh], kdeq, vdeq, kh_check, 0, loc_hi
                        )
                        # Compare normalized slice output (o/l) + m_part + l_part relative
                        o_gn = [x / l_got for x in o_got]
                        o_rn = [x / l_ref for x in o_ref]
                        err = max(abs(a - b) for a, b in zip(o_gn, o_rn))
                        max_err = max(max_err, err)
                        self.assertAlmostEqual(m_got, m_ref, delta=max(2e-3, abs(m_ref) * 1e-3))
                        self.assertLessEqual(abs(l_got - l_ref) / max(l_ref, 1e-12), 5e-3)
                self.assertLessEqual(
                    max_err, 1e-3, f"L={ctx_len} sk={split_k} sp={sp}: max_err={max_err:.6e}"
                )
                print(
                    f"[LONG] L={ctx_len} B={batch} sk={split_k} sp={sp} wrap4g={wrap_4g}: "
                    f"max_abs_err={max_err:.6e}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # 5. Numerical Edge Cases: q=-128 (all 256 s8), amax=0, tiny/huge scales,
    #    extreme logits (+300/-inf), and corr==1.0f O-rescale skip!
    # ------------------------------------------------------------------
    def test_05_numerical_edge_cases_and_rescale_skip(self) -> None:
        # 5a. All 256 signed int8 values including -128 (0x80) in BOTH K and V
        ctx_len, batch, split_k = 16, 2, 1
        start_pos = ctx_len - batch
        q_f32 = [[[0.5 if (d % 3 == 0) else -0.25 for d in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        kq, vq = bytearray(), bytearray()
        ksc, vsc = [], []
        kdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(ctx_len)]
        vdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(ctx_len)]
        for p in range(ctx_len):
            for kh in range(N_KH):
                for g in range(4):
                    # Token 0 has all -128; token 1 has amax=0 (sc=0) with -128 payload!
                    ks = 0.0 if p == 1 else _f32(0.0078125)  # 1/128 exact power of 2
                    vs = 0.0 if p == 1 else _f32(0.0078125)
                    ksc.append(ks)
                    vsc.append(vs)
                    for d in range(64):
                        gd = g * 64 + d
                        if p in (0, 1):
                            qk = -128
                            qv = -128
                        else:
                            # Covers all 256 values -128..+127 across d=0..255!
                            qk = ((gd + p * 17) & 0xFF) - 128
                            qv = ((255 - gd + p * 13) & 0xFF) - 128
                        kq.append(qk & 0xFF)
                        vq.append(qv & 0xFF)
                        kdeq[p][kh][gd] = qk * ks
                        vdeq[p][kh][gd] = qv * vs

        mem = emu.GlobalMemory()
        mem.map_region(0x100000, 98304 + 96 * 8)
        mem.map_region(0x400000, struct.pack(f"<{batch*N_QH*HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(0x500000, bytes(kq), readonly=True)
        mem.map_region(0x600000, struct.pack(f"<{len(ksc)}f", *ksc), readonly=True)
        mem.map_region(0x700000, bytes(vq), readonly=True)
        mem.map_region(0x800000, struct.pack(f"<{len(vsc)}f", *vsc), readonly=True)
        cb = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, split_k, start_pos, batch)
        self._run_fav_grid(mem, cb, split_k)
        max_err_s8 = 0.0
        for t in range(batch):
            for qh in range(N_QH):
                og, _, lg = _read_slot(mem, 0x100000, 1, t, qh, 0)
                or_, _, lr = _fp64_attn_slice(q_f32[t][qh], kdeq, vdeq, qh // GQA, 0, start_pos + t + 1)
                max_err_s8 = max(max_err_s8, max(abs(a / lg - b / lr) for a, b in zip(og, or_)))
        self.assertLessEqual(max_err_s8, 5e-4, f"All-256 s8 (incl -128 & amax=0) err={max_err_s8:.6e}")
        print(f"[EDGE] all-256 s8 (incl -128 & amax=0): max_abs_err={max_err_s8:.6e}", flush=True)

        # 5b. Tiny subnormal V_sc (non-FTZ HMUL2: V_sc=1e-7 -> sc*128=1.28e-5 FP16 subnormal!)
        #     & tiny K_sc=1e-12
        mem_t = emu.GlobalMemory()
        mem_t.map_region(0x100000, 98304 + 96 * 8)
        mem_t.map_region(0x400000, struct.pack(f"<{N_QH*HD}f", *([1.0] * (N_QH * HD))), readonly=True)
        mem_t.map_region(0x500000, bytes([64] * (4 * N_KH * HD)), readonly=True)
        mem_t.map_region(0x600000, struct.pack(f"<{4*N_KH*4}f", *([1e-12] * (4 * N_KH * 4))), readonly=True)
        mem_t.map_region(0x700000, bytes([128] * (4 * N_KH * HD)), readonly=True)  # -128
        mem_t.map_region(0x800000, struct.pack(f"<{4*N_KH*4}f", *([1e-7] * (4 * N_KH * 4))), readonly=True)
        cb_t = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, 1, 3, 1)
        self._run_fav_cta(mem_t, cb_t, 0, 0)
        og_t, _, lg_t = _read_slot(mem_t, 0x100000, 1, 0, 0, 0)
        expected_tiny = -128.0 * 1e-7  # -1.28e-5 (must NOT flush to 0!)
        self.assertLess(og_t[0] / lg_t, -1.0e-5, "Subnormal V_sc flushed to zero (FTZ bug!)")
        self.assertLessEqual(abs(og_t[0] / lg_t - expected_tiny), 1e-6)

        # 5c. Huge scales: K_sc=1000.0 (exact FP32), V_sc=600.0 / +inf / NaN (clamped finite, 0 NaN!)
        mem_h = emu.GlobalMemory()
        mem_h.map_region(0x100000, 98304 + 96 * 8)
        mem_h.map_region(0x400000, struct.pack(f"<{N_QH*HD}f", *([0.01] * (N_QH * HD))), readonly=True)
        mem_h.map_region(0x500000, bytes([1] * (4 * N_KH * HD)), readonly=True)
        mem_h.map_region(0x600000, struct.pack(f"<{4*N_KH*4}f", *([1000.0] * (4 * N_KH * 4))), readonly=True)
        mem_h.map_region(0x700000, bytes([0, 1] * (2 * N_KH * HD)), readonly=True)
        vsc_bad = [600.0, float("inf"), float("-inf"), float("nan")] * (4 * N_KH)
        mem_h.map_region(0x800000, struct.pack(f"<{len(vsc_bad)}f", *vsc_bad), readonly=True)
        cb_h = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, 1, 3, 1)
        self._run_fav_cta(mem_h, cb_h, 0, 0)
        og_h, mg_h, lg_h = _read_slot(mem_h, 0x100000, 1, 0, 0, 0)
        self.assertTrue(all(math.isfinite(x) for x in og_h) and math.isfinite(mg_h) and lg_h > 0.0)
        # Group 3 had NaN V_sc -> guarded to 0.0!
        self.assertEqual(og_h[192], 0.0)
        # Exact FP32 K_sc=1000: dot = 256 * 0.01 * 1 * 1000 / 16 = 160.0!
        self.assertAlmostEqual(mg_h, 160.0, delta=0.25)

        # 5d. Extreme logits: Tile 0 all -inf (K_sc=1e38, k=-1), Tile 1 has +300 on tok 35 & -300 elsewhere
        #     Plus all -inf split test -> safe F32_NEG_BIG & l=0!
        n_ext = 40
        kq_e = bytearray()
        vq_e = bytearray()
        ksc_e, vsc_e = [], []
        for p in range(n_ext):
            for kh in range(N_KH):
                if p < 32:
                    kb, ks_v, vb = (-1) & 0xFF, 1e38, 10
                elif p == 35:
                    # score = 256 * 1.0 * 100 * (3/16) / 16 = +300.0 exact!
                    kb, ks_v, vb = 100, 0.1875, 42
                else:
                    kb, ks_v, vb = (-100) & 0xFF, 0.1875, (-77) & 0xFF
                kq_e.extend([kb] * HD)
                vq_e.extend([vb] * HD)
                ksc_e.extend([ks_v] * 4)
                vsc_e.extend([0.0078125] * 4)  # 1/128 exact
        mem_e = emu.GlobalMemory()
        mem_e.map_region(0x100000, 98304 + 96 * 8)
        mem_e.map_region(0x400000, struct.pack(f"<{N_QH*HD}f", *([1.0] * (N_QH * HD))), readonly=True)
        mem_e.map_region(0x500000, bytes(kq_e), readonly=True)
        mem_e.map_region(0x600000, struct.pack(f"<{len(ksc_e)}f", *ksc_e), readonly=True)
        mem_e.map_region(0x700000, bytes(vq_e), readonly=True)
        mem_e.map_region(0x800000, struct.pack(f"<{len(vsc_e)}f", *vsc_e), readonly=True)
        cb_e = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, 1, n_ext - 1, 1)
        self._run_fav_cta(mem_e, cb_e, 0, 0)
        og_e, mg_e, lg_e = _read_slot(mem_e, 0x100000, 1, 0, 0, 0)
        self.assertAlmostEqual(mg_e, 300.0, delta=1e-3)
        self.assertAlmostEqual(lg_e, 1.0, delta=1e-5)
        self.assertAlmostEqual(og_e[0] / lg_e, 42.0 / 128.0, delta=1e-4)

        # All -inf split (only tokens 0..15)
        cb_ni = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, 1, 15, 1)
        self._run_fav_cta(mem_e, cb_ni, 0, 0)
        og_ni, mg_ni, lg_ni = _read_slot(mem_e, 0x100000, 1, 0, 0, 0)
        self.assertTrue(all(x == 0.0 for x in og_ni))
        self.assertEqual(lg_ni, 0.0)
        self.assertTrue(math.isfinite(mg_ni) and mg_ni < -1e29)

        # 5e. Prove VOTE.ANY skips O-rescale when corr == 1.0f (Tile 0 max > Tile 1 max)
        def _run_2tile_insts(hi_first: bool) -> int:
            kq2 = bytearray()
            for p in range(64):
                v = 100 if ((p < 32) == hi_first) else 10
                kq2.extend([v] * (N_KH * HD))
            m2 = emu.GlobalMemory()
            m2.map_region(0x100000, 98304 + 96 * 8)
            m2.map_region(0x400000, struct.pack(f"<{8*N_QH*HD}f", *([0.5] * (8 * N_QH * HD))), readonly=True)
            m2.map_region(0x500000, bytes(kq2), readonly=True)
            m2.map_region(0x600000, struct.pack(f"<{64*N_KH*4}f", *([0.05] * (64 * N_KH * 4))), readonly=True)
            m2.map_region(0x700000, bytes([16] * (64 * N_KH * HD)), readonly=True)
            m2.map_region(0x800000, struct.pack(f"<{64*N_KH*4}f", *([0.01] * (64 * N_KH * 4))), readonly=True)
            c2 = _make_cbuf(0x100000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, 1, 56, 8)
            return self._run_fav_cta(m2, c2, 0, 0).instructions_executed

        inst_skip = _run_2tile_insts(hi_first=True)
        inst_rescale = _run_2tile_insts(hi_first=False)
        # 12 warps * 32 skipped FMULs = 384 fewer warp instructions!
        self.assertEqual(inst_rescale - inst_skip, 12 * 32)

    # ------------------------------------------------------------------
    # 6. Drop-In Split-K Merge via REAL k_flash_decode_q8_0_64_red_sm70
    # ------------------------------------------------------------------
    def test_06_dropin_red_kernel_ungated_and_gated(self) -> None:
        rng = random.Random(404)
        ctx_len, batch, split_k = 33, 4, 2
        start_pos = ctx_len - batch
        q_f32 = [
            [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
            for _ in range(batch)
        ]
        qg_f32 = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(batch * 6144)]
        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv_slice(rng, ctx_len)

        mem = emu.GlobalMemory()
        sk_va, out_va, q_va, qg_va = 0x100000, 0x200000, 0x300000, 0x380000
        kq_va, ksc_va, vq_va, vsc_va = 0x500000, 0x600000, 0x700000, 0x800000
        mem.map_region(sk_va, split_k * 98304 + split_k * 96 * 8)
        mem.map_region(out_va, batch * N_QH * HD * 2)
        mem.map_region(q_va, struct.pack(f"<{batch*N_QH*HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{len(qg_f32)}f", *qg_f32), readonly=True)
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vq_va, vq, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)

        cb_fav = _make_cbuf(sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, 0, split_k, start_pos, batch)
        self._run_fav_grid(mem, cb_fav, split_k)

        for gated in (False, True):
            cb_r = emu.ConstantMemory()
            red_p = struct.pack(
                "<QQQQIIIIQ",
                out_va,
                sk_va,
                qg_va if gated else 0,
                0,
                split_k,
                start_pos,
                batch,
                0,
                0,
            )
            cb_r.set_bank(0, bytes(0x160) + red_p + bytes(0x1000 - 0x160 - len(red_p)))
            em_r = emu.Sm70Emulator(self.red_raw, gmem=mem, cbuf=cb_r, smem_size=0x400, check_scoreboard=True)
            em_r.run_grid((N_QH, batch, 1), (32, 1, 1))

            out_u16 = struct.unpack(f"<{batch*N_QH*HD}H", mem.read_raw(out_va, batch * N_QH * HD * 2))
            max_err = 0.0
            for t in range(batch):
                for qh in range(N_QH):
                    o_ref_u, _, l_ref = _fp64_attn_slice(
                        q_f32[t][qh], kdeq, vdeq, qh // GQA, 0, start_pos + t + 1
                    )
                    for d in range(HD):
                        ref = o_ref_u[d] / l_ref
                        if gated:
                            g_val = qg_f32[t * 6144 + qh * 512 + 256 + d]
                            ref *= 1.0 / (1.0 + math.exp(-g_val))
                        got = _f16_to_f32(out_u16[(t * N_QH + qh) * HD + d])
                        max_err = max(max_err, abs(got - ref))
            self.assertLessEqual(max_err, 1e-3, f"Drop-in red (gated={gated}) max_err={max_err:.6e}")
            print(f"[RED] L={ctx_len} B={batch} sk={split_k} gated={gated}: max_abs_err={max_err:.6e}", flush=True)

    # ------------------------------------------------------------------
    # 7. Exact Comparison vs Baseline IDP4A (Superior FP16-Q Accuracy!)
    # ------------------------------------------------------------------
    def test_07_superior_fp16q_accuracy_vs_idp4a(self) -> None:
        rng = random.Random(505)
        ctx_len, batch, split_k = 33, 4, 2
        start_pos = ctx_len - batch
        # Outlier channel in Q (d=0 in RoPE block = 32.0, rest ~[-0.25, 0.25]):
        # crushes INT8-Q IDP4A precision while FP16-Q HMMA.884 stays sub-1e-3!
        q_f32 = []
        for _ in range(batch):
            heads = []
            for _ in range(N_QH):
                row = [_f32(rng.uniform(-0.35, 0.35)) for _ in range(HD)]
                row[0] = 32.0
                row[64] = -28.0
                heads.append(row)
            q_f32.append(heads)

        kq, ksc, vq, vsc, kdeq, vdeq = _gen_q8_kv_slice(rng, ctx_len, lo=-1.0, hi=1.0)
        # Keep d=0, d=64 small in K so softmax stays non-degenerate across all 33 tokens
        kq_m = bytearray(kq)
        for p in range(ctx_len):
            for kh in range(N_KH):
                for d_out in (0, 64):
                    kq_m[p * 512 + kh * 256 + d_out] = 0
                    kdeq[p][kh][d_out] = 0.0
        kq = bytes(kq_m)

        def _eval_kernel(code: bytes, smem_sz: int, grid: tuple[int, int, int]) -> float:
            mem = emu.GlobalMemory()
            sk_va = 0x100000
            mem.map_region(sk_va, split_k * 98304 + split_k * 96 * 8)
            mem.map_region(0x400000, struct.pack(f"<{batch*N_QH*HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
            mem.map_region(0x500000, kq, readonly=True)
            mem.map_region(0x600000, ksc, readonly=True)
            mem.map_region(0x700000, vq, readonly=True)
            mem.map_region(0x800000, vsc, readonly=True)
            cb = _make_cbuf(sk_va, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0, split_k, start_pos, batch)
            em = emu.Sm70Emulator(code, gmem=mem, cbuf=cb, smem_size=smem_sz, check_scoreboard=True, max_steps=1500000)
            em.run_grid(grid, (384, 1, 1))
            worst = 0.0
            for t in range(batch):
                nv = start_pos + t + 1
                for qh in range(N_QH):
                    parts = [_read_slot(mem, sk_va, split_k, t, qh, sp) for sp in range(split_k)]
                    og = _merge_splits_fp64(parts)
                    or_, _, lr = _fp64_attn_slice(q_f32[t][qh], kdeq, vdeq, qh // GQA, 0, nv)
                    worst = max(worst, max(abs(a - b / lr) for a, b in zip(og, or_)))
            return worst

        err_hmma = _eval_kernel(self.fav_raw, FAV_SMEM_BYTES, (N_KH, split_k, 1))
        # PR #26 3-CTA/SM IDP4A launches grid=(ceil(B/2), 2, split_k), smem=0x2200
        err_idp4a = _eval_kernel(self.idp4a_raw, 0x2200, ((batch + 1) // 2, N_KH, split_k))
        self.assertLessEqual(err_hmma, 1e-3, f"HMMA FP16-Q err={err_hmma:.6e}")
        self.assertGreater(
            err_idp4a,
            err_hmma * 10.0,
            f"Expected >10x better accuracy vs IDP4A: hmma={err_hmma:.6e}, idp4a={err_idp4a:.6e}",
        )
        print(
            f"[ACCURACY] outlier-Q L={ctx_len} B={batch} sk={split_k}: "
            f"HMMA.884 max_abs_err={err_hmma:.6e} vs IDP4A max_abs_err={err_idp4a:.6e} "
            f"({err_idp4a / max(err_hmma, 1e-12):.1f}x better!)",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
