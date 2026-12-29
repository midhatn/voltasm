#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator 0-ULP parity, static invariants, and runtime wiring
tests for Upgrade #11a (kernels_i3g128_v2_sm70.asm):
  1. k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70  (Split-Lane BM=16, 8w, smem=0x2400)
  2. k_gemv_bn8_i3g128_bm32_multi_v2_sm70  (1/2/3-Way BM=32, 8w, smem=0x2400)
  3. k_gemv_bn8_i3g128_16w_v2_sm70         (16-Warp BM=32 K_STEP=512, smem=0x4800)

Verifies:
  1. Strict 213-kernel .rodata prefix invariance (0..1,823,232 B SHA-256 unchanged)
     and tail placement of all 3 v2 kernels.
  2. Static SM70 audit: exact 128-bit codec round-trip, slots < 768 (12 KiB L0I$),
     MaxR <= R61 (regs=64 GV100 reserved-register law), 0 bar-6, 0 spills,
     0 HMUL2.FTZ (preserves FP16 subnormal scales), all SMEM offsets in bounds
     with disjoint cached-B slots (0x23f0 / 0x47f0), 0 <2c bar-arm windows,
     0 hazards/warnings/register-bank notes.
  3. Exact 0-ULP bit-for-bit SASS-vs-SASS identity against legacy
     kernels_diamond_v3_decode_sm70.asm across B=0..8 & 12->8, even & odd
     n_sb/n_pair (including K=0), swap_gu=0/1, 1/2/3-way multi-proj, out_flag=0/1/2,
     padded strides, non-multiple-of-16/32 M OOB guards, subnormal scales
     (0x001F / 0x0001), adversarial inputs, >4 GiB VAs, check_scoreboard=True,
     and stats.smem_bank_conflicts == 0.
  4. Host wiring with -DI3G128_V2_LEGACY ablation toggle in qwen38_engine.asm,
     tp1_engine.inc, and loop_engine.inc.
"""

from __future__ import annotations

import hashlib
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
TOOLS_DIR = REPO_ROOT / "tools"
for _d in (TOOLCHAIN_DIR, TOOLS_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import pack_diamond_v3_gsq as p3  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"
TP1_INC = REPO_ROOT / "engine" / "qwen38" / "tp1_engine.inc"
LOOP_INC = REPO_ROOT / "engine" / "qwen38" / "loop_engine.inc"

PREFIX_213_BYTES = 1823232
PREFIX_213_SLOTS = 113952
PREFIX_213_SHA256 = "4d04a850fc88fec7cb0557f7b3d82894667bdf5fed30c054afddf23501e0dfbf"
PREFIX_217_BYTES = 1854976
PREFIX_217_SLOTS = 115936
PREFIX_217_SHA256 = "331f39f5ed95b18979877b5d83b8375fe9a2241facc461e9f9bd204fb1a3e389"

SUBNORMAL_SCALE_U16 = 0x001F  # 31 * 2^-24 (IEEE-754 binary16 subnormal)
MIN_SUBNORMAL_U16 = 0x0001    # 1 * 2^-24 (smallest binary16 subnormal)

V2_SPECS: dict[str, tuple[int, int]] = {
    "k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70": (0x2400, 0x23F0),
    "k_gemv_bn8_i3g128_bm32_multi_v2_sm70": (0x2400, 0x23F0),
    "k_gemv_bn8_i3g128_16w_v2_sm70": (0x4800, 0x47F0),
}


def _cbuf_u64(cb: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cb.write_u32(off, val & 0xFFFFFFFF, bank=0)
    cb.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF, bank=0)


def _f16_bits(val: float) -> int:
    return p3.f32_to_f16_bits_strict(val)


def _make_i3_rows(m: int, k: int, rng: random.Random, mode: str = "normal") -> list[list[int]]:
    rows: list[list[int]] = []
    for r in range(m):
        if mode == "zeros":
            rows.append([4] * k)  # exact q - 4 == 0
        elif mode == "negative":
            rows.append([rng.randint(0, 3) for _ in range(k)])
        elif r == 0:
            rows.append([c & 7 for c in range(k)])
        elif r == 1:
            rows.append([4] * k)
        elif r == 16:
            rows.append([7 - (c & 7) for c in range(k)])
        else:
            rows.append([rng.randint(0, 7) for _ in range(k)])
    return rows


def _make_i3_scales(
    m: int, k: int, rng: random.Random, mode: str = "normal"
) -> list[list[int]]:
    n_grp = k // 128
    out: list[list[int]] = []
    for r in range(m):
        if mode == "subnormal":
            out.append([
                SUBNORMAL_SCALE_U16 if ((r + g) & 1) == 0 else MIN_SUBNORMAL_U16
                for g in range(n_grp)
            ])
        elif mode == "large":
            out.append([_f16_bits(rng.uniform(0.5, 2.0)) for _ in range(n_grp)])
        else:
            out.append([
                _f16_bits(0.03125 + 0.015625 * ((r * 3 + g * 5) % 7))
                for g in range(n_grp)
            ])
    return out


def _make_x_f16(b: int, k: int, rng: random.Random, mode: str = "normal") -> bytes:
    vals: list[int] = []
    for _ in range(b * k):
        if mode == "zeros":
            vals.append(_f16_bits(0.0))
        elif mode == "negative":
            vals.append(_f16_bits(-rng.uniform(0.05, 0.75)))
        elif mode == "large":
            vals.append(_f16_bits(rng.choice((-2.5, -0.5, 0.5, 2.5))))
        elif mode == "subnormal":
            vals.append(_f16_bits(rng.choice((-8.0, -4.0, 4.0, 8.0))))
        else:
            vals.append(_f16_bits(rng.uniform(-0.5, 0.5)))
    return struct.pack(f"<{len(vals)}H", *vals)


def _pack_w(m_pad: int, k: int, rng: random.Random, mode: str = "normal") -> bytes:
    if k == 0:
        return bytes(64)
    return p3.pack_i3g128_rd32_matrix(
        _make_i3_rows(m_pad, k, rng, mode=mode),
        _make_i3_scales(m_pad, k, rng, mode=mode),
        m_pad,
        k,
    )


def _check_cumulative_bar_stall_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    n = len(blob) // 16
    hits: list[tuple[int, str, int, int]] = []
    for i in range(n):
        _, hi = struct.unpack_from("<QQ", blob, i * 16)
        ctrl = hi >> 41
        stall = ctrl & 0xF
        wr_bar = (ctrl >> 5) & 0x7
        rd_bar = (ctrl >> 8) & 0x7
        for kind, bar in (("wr", wr_bar), ("rd", rd_bar)):
            if bar >= 6:
                continue
            cum = stall
            j = i + 1
            while j < n and cum < 2:
                _, jhi = struct.unpack_from("<QQ", blob, j * 16)
                jc = jhi >> 41
                jwait = (jc >> 11) & 0x3F
                if jwait & (1 << bar):
                    hits.append((i, kind, bar, cum))
                    break
                cum += jc & 0xF
                j += 1
    return hits


class TestI3G128V2Sm70(unittest.TestCase):
    """Static audit, 0-ULP differential parity, and host wiring for I3G128 v2."""

    kernels: dict[str, emu_sm70.ElfKernelImage] = {}
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        obj = OBJ_PATH
        if not obj.is_file():
            if not shutil.which("nasm"):
                raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="i3g128_v2_")
            obj = Path(cls._tmpdir.name) / "kernels_all_q38.o"
            subprocess.run(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{REPO_ROOT / 'engine/driver'}",
                    f"-I{REPO_ROOT / 'engine/runtime'}",
                    f"-I{REPO_ROOT / 'engine/kernels'}",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    "-o",
                    str(obj),
                    str(REPO_ROOT / "engine/kernels/kernels_all_q38.asm"),
                ],
                check=True,
            )
        cls.obj_path = obj
        cls.kernels = emu_sm70.load_elf_rodata_kernels(obj)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def test_01_prefix_invariance_and_static_sm70_audit(self) -> None:
        if shutil.which("objcopy"):
            with tempfile.TemporaryDirectory() as td:
                ro_p = Path(td) / "ro.bin"
                subprocess.check_call(
                    ["objcopy", "-O", "binary", "-j", ".rodata", str(self.obj_path), str(ro_p)]
                )
                raw = ro_p.read_bytes()
            self.assertGreater(len(raw), PREFIX_217_BYTES)
            self.assertEqual(len(raw) % 256, 0)
            prefix = raw[:PREFIX_213_BYTES]
            self.assertEqual(len(prefix) // 16, PREFIX_213_SLOTS)
            self.assertEqual(hashlib.sha256(prefix).hexdigest(), PREFIX_213_SHA256)
            prefix217 = raw[:PREFIX_217_BYTES]
            self.assertEqual(len(prefix217) // 16, PREFIX_217_SLOTS)
            self.assertEqual(hashlib.sha256(prefix217).hexdigest(), PREFIX_217_SHA256)

        for name, (smem_bytes, b_slot) in V2_SPECS.items():
            with self.subTest(kernel=name):
                img = self.kernels[name]
                self.assertGreaterEqual(img.offset, PREFIX_217_BYTES)
                self.assertEqual(img.offset % 256, 0)

                slots = len(img.code) // 16
                self.assertLess(slots, 768, f"{name}: slots={slots} >= 768 L0I$ cliff")

                insns = list(codec.instructions(img.code, base=0, arch="SM70"))
                self.assertEqual(len(insns), slots)
                text = "\n".join(i.text("SM70") for i in insns)
                self.assertEqual(codec.assemble(text, arch="SM70", base=0), img.code)

                self.assertNotIn("STL", text)
                self.assertNotIn("LDL", text)
                self.assertNotIn("HMUL2.FTZ", text, f"{name}: must preserve FP16 subnormals")
                self.assertEqual(_check_cumulative_bar_stall_lt2(img.code), [])

                max_r = -1
                for ins in insns:
                    self.assertNotEqual(ins.control.wr, 6)
                    self.assertNotEqual(ins.control.rd, 6)
                    eff = hazards.operands(ins)
                    self.assertEqual(eff.malformed, [])
                    rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
                    if rmask:
                        max_r = max(max_r, rmask.bit_length() - 1)
                    if ins.form.name.startswith(("LDS", "STS")):
                        off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                        self.assertGreaterEqual(off, 0)
                        self.assertLess(off, smem_bytes)
                self.assertLessEqual(max_r, 61, f"{name}: MaxR=R{max_r} > R61 (regs=64 limit)")

                # Verify disjoint cached-B slot (past 8w/16w epilogue staging end)
                self.assertIn(f"STS [RZ+{hex(b_slot)}], R14", text)
                self.assertIn(f"LDS R24, [RZ+{hex(b_slot)}]", text)

                fs = hazards.audit(insns)
                self.assertEqual(fs, [], f"{name}: unexpected hazards/warnings/notes: {fs}")

    def _compare_ffn_swiglu(
        self,
        *,
        m: int,
        k: int,
        b: int,
        swap_gu: int = 0,
        use_state_va: bool = True,
        cta_xs: list[int] | None = None,
        base_va: int = 0x1_5000_0000,
        mode: str = "normal",
        seed: int = 11,
    ) -> None:
        rng = random.Random(seed)
        m_pad = ((m + 31) // 32) * 32
        b_eff = min(max(b, 0), 8)
        b_alloc = max(b_eff, 1)
        w0_bytes = _pack_w(m_pad, k, rng, mode=mode)
        w1_bytes = _pack_w(m_pad, k, rng, mode=mode)
        x_bytes = _make_x_f16(b_alloc, k, rng, mode=mode) if k > 0 else bytes(64)
        init_out = b"\x5a\xa5" * (b_alloc * m)
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)
        if cta_xs is None:
            cta_xs = list(range((m + 15) // 16))

        def run_one(kname: str, va0: int) -> tuple[bytes, int]:
            mem = emu_sm70.GlobalMemory()
            out_va = va0
            w0_va = va0 + 0x0010_0000
            w1_va = va0 + 0x0040_0000
            x_va = va0 + 0x0080_0000
            st_va = (va0 + 0x00A0_0000) if use_state_va else 0
            mem.map_region(out_va, bytearray(init_out))
            mem.map_region(w0_va, w0_bytes, readonly=True)
            mem.map_region(w1_va, w1_bytes, readonly=True)
            mem.map_region(x_va, x_bytes, readonly=True)
            if use_state_va:
                mem.map_region(st_va, bytes(st_bytes), readonly=True)

            cbuf = emu_sm70.ConstantMemory()
            _cbuf_u64(cbuf, 0x160, out_va)
            _cbuf_u64(cbuf, 0x168, w0_va)
            _cbuf_u64(cbuf, 0x170, x_va)
            _cbuf_u64(cbuf, 0x178, st_va)
            cbuf.write_u32(0x180, m, bank=0)
            cbuf.write_u32(0x184, k, bank=0)
            cbuf.write_u32(0x188, swap_gu, bank=0)
            cbuf.write_u32(0x198, b if not use_state_va else 1, bank=0)
            _cbuf_u64(cbuf, 0x1A0, w1_va)

            sim = emu_sm70.Sm70Emulator(
                self.kernels[kname].code,
                gmem=mem,
                cbuf=cbuf,
                smem_size=0x2400,
                check_scoreboard=True,
            )
            bc = 0
            for cx in cta_xs:
                _, st = sim.run_cta(block=(256, 1, 1), ctaid=(cx, 0, 0))
                bc += st.smem_bank_conflicts
            return mem.read_raw(out_va, len(init_out)), bc

        got, bc = run_one("k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70", base_va)
        self.assertEqual(bc, 0, f"SMEM bank conflict in ffn_swiglu_v2: {bc}")
        ref, _ = run_one("k_gemv_bn8_ffn_swiglu_i3g128_sm70", 0x0010_0000)
        self.assertEqual(
            got, ref, f"0-ULP mismatch ffn_swiglu m={m} k={k} b={b} swap={swap_gu} mode={mode}"
        )

    def test_02_ffn_swiglu_i3g128_v2_0ulp_parity(self) -> None:
        # B=0,1,2,3,5,8,12->8 + even/odd n_sb (K=0,256,512,768,1280) + swap_gu + >4GiB VA
        cases = [
            (32, 0, 1, 0, True, "normal"),
            (32, 512, 0, 0, True, "normal"),
            (32, 256, 1, 0, True, "normal"),    # odd n_sb=1
            (32, 512, 2, 1, False, "normal"),   # even n_sb=2, swap_gu=1, B_imm
            (32, 768, 3, 1, True, "normal"),    # odd n_sb=3
            (32, 1280, 5, 0, True, "normal"),   # odd n_sb=5
            (32, 512, 8, 0, True, "normal"),    # full B=8
            (32, 512, 12, 0, True, "normal"),   # B=12 -> clamped to 8
            (24, 768, 4, 0, False, "normal"),   # non-mult-16 M OOB guard
            (32, 512, 4, 0, True, "subnormal"), # FP16 subnormal scales
            (32, 768, 3, 0, True, "zeros"),
            (32, 512, 3, 1, True, "negative"),
            (32, 512, 3, 0, True, "large"),
        ]
        for idx, (m, k, b, sw, use_st, mode) in enumerate(cases):
            with self.subTest(m=m, k=k, b=b, swap_gu=sw, mode=mode):
                cta_xs = [0, 1, 2] if m == 24 else [0, 1]
                self._compare_ffn_swiglu(
                    m=m,
                    k=k,
                    b=b,
                    swap_gu=sw,
                    use_state_va=use_st,
                    cta_xs=cta_xs,
                    base_va=0x1_8000_0000 + idx * 0x0200_0000,
                    mode=mode,
                    seed=100 + idx,
                )

    def _compare_bm32_multi(
        self,
        *,
        m_parts: tuple[int, ...],
        k: int,
        b: int,
        out_flag: int = 0,
        use_state_va: bool = True,
        base_va: int = 0x1_6000_0000,
        mode: str = "normal",
        seed: int = 21,
    ) -> None:
        assert 1 <= len(m_parts) <= 3
        rng = random.Random(seed)
        m_total = sum(m_parts)
        b_eff = min(max(b, 0), 8)
        b_alloc = max(b_eff, 1)
        elem_b = 2 if out_flag == 2 else 4

        ws = [_pack_w(mp, k, rng, mode=mode) for mp in m_parts]
        x_bytes = _make_x_f16(b_alloc, k, rng, mode=mode) if k > 0 else bytes(64)
        init_ys = [
            (
                struct.pack(f"<{b_alloc * mp}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * mp)])
                if out_flag == 1
                else b"\x3c\xc3" * ((b_alloc * mp * elem_b) // 2)
            )
            for mp in m_parts
        ]
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)
        split1 = (m_parts[0] // 32) if len(m_parts) >= 2 else 0
        split2 = ((m_parts[0] + m_parts[1]) // 32) if len(m_parts) == 3 else 0
        cta_xs = list(range(m_total // 32))

        def run_one(kname: str, va0: int) -> tuple[list[bytes], int]:
            mem = emu_sm70.GlobalMemory()
            y_vas = [va0 + 0x0010_0000 * i for i in range(len(m_parts))]
            w_vas = [va0 + 0x0040_0000 + 0x0020_0000 * i for i in range(len(m_parts))]
            x_va = va0 + 0x00B0_0000
            st_va = (va0 + 0x00D0_0000) if use_state_va else 0
            for yva, yinit in zip(y_vas, init_ys):
                mem.map_region(yva, bytearray(yinit))
            for wva, wraw in zip(w_vas, ws):
                mem.map_region(wva, wraw, readonly=True)
            mem.map_region(x_va, x_bytes, readonly=True)
            if use_state_va:
                mem.map_region(st_va, bytes(st_bytes), readonly=True)

            cbuf = emu_sm70.ConstantMemory()
            _cbuf_u64(cbuf, 0x160, y_vas[0])
            _cbuf_u64(cbuf, 0x168, w_vas[0])
            _cbuf_u64(cbuf, 0x170, x_va)
            _cbuf_u64(cbuf, 0x178, st_va)
            cbuf.write_u32(0x180, m_total, bank=0)
            cbuf.write_u32(0x184, k, bank=0)
            cbuf.write_u32(0x188, m_parts[0] if len(m_parts) > 1 else 0, bank=0)
            cbuf.write_u32(0x18C, out_flag, bank=0)
            cbuf.write_u32(0x190, split1, bank=0)
            cbuf.write_u32(0x194, split2, bank=0)
            cbuf.write_u32(0x198, b if not use_state_va else 1, bank=0)
            _cbuf_u64(cbuf, 0x1A0, w_vas[1] if len(m_parts) >= 2 else 0)
            _cbuf_u64(cbuf, 0x1A8, y_vas[1] if len(m_parts) >= 2 else 0)
            cbuf.write_u32(0x1B0, m_parts[1] if len(m_parts) >= 2 else 0, bank=0)
            cbuf.write_u32(0x1B4, m_parts[2] if len(m_parts) == 3 else 0, bank=0)
            _cbuf_u64(cbuf, 0x1B8, w_vas[2] if len(m_parts) == 3 else 0)
            _cbuf_u64(cbuf, 0x1C0, y_vas[2] if len(m_parts) == 3 else 0)

            sim = emu_sm70.Sm70Emulator(
                self.kernels[kname].code,
                gmem=mem,
                cbuf=cbuf,
                smem_size=0x2400,
                check_scoreboard=True,
            )
            bc = 0
            for cx in cta_xs:
                _, st = sim.run_cta(block=(256, 1, 1), ctaid=(cx, 0, 0))
                bc += st.smem_bank_conflicts
            return [mem.read_raw(yva, len(yinit)) for yva, yinit in zip(y_vas, init_ys)], bc

        got, bc = run_one("k_gemv_bn8_i3g128_bm32_multi_v2_sm70", base_va)
        self.assertEqual(bc, 0, f"SMEM bank conflict in bm32_multi_v2: {bc}")
        ref, _ = run_one("k_gemv_bn8_i3g128_bm32_multi_sm70", 0x0010_0000)
        self.assertEqual(
            got, ref, f"0-ULP mismatch bm32_multi parts={m_parts} k={k} b={b} flag={out_flag} mode={mode}"
        )

    def test_03_bm32_multi_i3g128_v2_0ulp_parity(self) -> None:
        cases = [
            ((32,), 0, 1, 0, True, "normal"),              # K=0 1-way
            ((32,), 512, 0, 0, True, "normal"),            # B=0 early exit
            ((64, 32), 256, 1, 0, True, "normal"),         # 2-way GDN shape, odd n_sb=1
            ((64, 32), 512, 4, 0, True, "normal"),         # 2-way GDN shape, even n_sb=2
            ((64, 32), 768, 8, 2, True, "normal"),         # 2-way FP16, odd n_sb=3, B=8
            ((32, 32, 32), 512, 7, 0, False, "normal"),    # 3-way ATT shape, B_imm=7
            ((32, 32, 32), 1280, 5, 1, True, "normal"),    # 3-way FP32 accum, odd n_sb=5
            ((64, 32), 512, 10, 0, True, "normal"),        # B=10 -> clamped to 8
            ((32, 32), 512, 4, 0, True, "subnormal"),
            ((32, 32), 768, 3, 2, True, "zeros"),
            ((32, 32), 512, 3, 0, True, "negative"),
            ((32, 32), 512, 3, 0, True, "large"),
        ]
        for idx, (parts, k, b, flag, use_st, mode) in enumerate(cases):
            with self.subTest(parts=parts, k=k, b=b, flag=flag, mode=mode):
                self._compare_bm32_multi(
                    m_parts=parts,
                    k=k,
                    b=b,
                    out_flag=flag,
                    use_state_va=use_st,
                    base_va=0x2_0000_0000 + idx * 0x0200_0000,
                    mode=mode,
                    seed=200 + idx,
                )

    def _compare_16w(
        self,
        *,
        m: int,
        k: int,
        b: int,
        out_flag: int = 2,
        out_stride: int = 0,
        use_state_va: bool = True,
        cta_xs: list[int] | None = None,
        base_va: int = 0x1_7FFF_0000,
        mode: str = "normal",
        seed: int = 31,
    ) -> None:
        rng = random.Random(seed)
        m_pad = ((m + 31) // 32) * 32
        b_eff = min(max(b, 0), 8)
        b_alloc = max(b_eff, 1)
        ldy = out_stride if out_stride != 0 else m
        elem_b = 2 if out_flag == 2 else 4

        w_bytes = _pack_w(m_pad, k, rng, mode=mode)
        x_bytes = _make_x_f16(b_alloc, k, rng, mode=mode) if k > 0 else bytes(64)
        init_out = (
            struct.pack(
                f"<{b_alloc * ldy}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * ldy)]
            )
            if out_flag == 1
            else (b"\x5a\xa5" * ((b_alloc * ldy * elem_b) // 2))
        )
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)
        if cta_xs is None:
            cta_xs = list(range(m_pad // 32))

        def run_one(kname: str, va0: int) -> tuple[bytes, int]:
            mem = emu_sm70.GlobalMemory()
            out_va = va0
            w_va = va0 + 0x0010_0000
            x_va = va0 + 0x0080_0000
            st_va = (va0 + 0x00A0_0000) if use_state_va else 0
            mem.map_region(out_va, bytearray(init_out))
            mem.map_region(w_va, w_bytes, readonly=True)
            mem.map_region(x_va, x_bytes, readonly=True)
            if use_state_va:
                mem.map_region(st_va, bytes(st_bytes), readonly=True)

            cbuf = emu_sm70.ConstantMemory()
            cb0 = struct.pack(
                "<QQQQIIIIIII",
                out_va,
                w_va,
                x_va,
                st_va,
                m,
                k,
                out_stride,
                out_flag,
                1,
                0,
                b if not use_state_va else 1,
            )
            for off in range(0, len(cb0), 4):
                cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)

            sim = emu_sm70.Sm70Emulator(
                self.kernels[kname].code,
                gmem=mem,
                cbuf=cbuf,
                smem_size=0x4800,
                check_scoreboard=True,
            )
            bc = 0
            for cx in cta_xs:
                _, st = sim.run_cta(block=(512, 1, 1), ctaid=(cx, 0, 0))
                bc += st.smem_bank_conflicts
            return mem.read_raw(out_va, len(init_out)), bc

        got, bc = run_one("k_gemv_bn8_i3g128_16w_v2_sm70", base_va)
        self.assertEqual(bc, 0, f"SMEM bank conflict in 16w_v2: {bc}")
        ref, _ = run_one("k_gemv_bn8_i3g128_16w_sm70", 0x0010_0000)
        self.assertEqual(
            got, ref, f"0-ULP mismatch 16w m={m} k={k} b={b} flag={out_flag} mode={mode}"
        )

    def test_04_16w_i3g128_v2_0ulp_parity(self) -> None:
        # Exhaustive even & odd n_pair (K=0,512,1024,1536,2560; real ffn_down is odd n_pair=17!)
        cases = [
            (32, 0, 1, 2, 0, True, "normal"),
            (32, 1024, 0, 2, 0, True, "normal"),       # B=0 early exit
            (32, 512, 1, 2, 0, True, "normal"),        # odd n_pair=1, B=1
            (32, 512, 8, 2, 0, True, "normal"),        # odd n_pair=1, B=8
            (64, 1024, 2, 2, 0, True, "normal"),       # even n_pair=2, 2 CTAs
            (32, 1536, 5, 0, 0, True, "normal"),       # odd n_pair=3, FP32 write
            (32, 1536, 7, 1, 0, True, "normal"),       # odd n_pair=3, FP32 accum
            (32, 2560, 8, 2, 0, True, "normal"),       # odd n_pair=5, B=8
            (32, 1024, 12, 2, 0, True, "normal"),      # B=12 -> clamped to 8
            (40, 1536, 4, 0, 48, False, "normal"),     # B_imm, padded stride, non-mult-32 M OOB
            (32, 1024, 4, 2, 0, True, "subnormal"),    # FP16 subnormal scales
            (32, 1536, 4, 2, 0, True, "zeros"),
            (32, 1024, 4, 2, 0, True, "negative"),
            (32, 1024, 4, 2, 0, True, "large"),
        ]
        for idx, (m, k, b, flag, stride, use_st, mode) in enumerate(cases):
            with self.subTest(m=m, k=k, b=b, flag=flag, mode=mode):
                cta_xs = [0, 1, 2] if m == 40 else None
                self._compare_16w(
                    m=m,
                    k=k,
                    b=b,
                    out_flag=flag,
                    out_stride=stride,
                    use_state_va=use_st,
                    cta_xs=cta_xs,
                    base_va=0x2_4000_0000 + idx * 0x0200_0000,
                    mode=mode,
                    seed=300 + idx,
                )

    def test_05_host_wiring_and_legacy_toggle(self) -> None:
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        for sym in V2_SPECS:
            self.assertIn(f"extern {sym}", eng)
            self.assertIn(sym, eng)
        self.assertGreaterEqual(eng.count("%ifdef I3G128_V2_LEGACY"), 4)

        tp1 = TP1_INC.read_text(encoding="utf-8")
        self.assertIn("k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70", tp1)
        self.assertIn("k_gemv_bn8_i3g128_bm32_multi_v2_sm70", tp1)
        self.assertGreaterEqual(tp1.count("%ifdef I3G128_V2_LEGACY"), 3)

        loop = LOOP_INC.read_text(encoding="utf-8")
        self.assertIn("k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70", loop)
        self.assertIn("k_gemv_bn8_i3g128_bm32_multi_v2_sm70", loop)
        self.assertGreaterEqual(loop.count("%ifdef I3G128_V2_LEGACY"), 3)


if __name__ == "__main__":
    unittest.main()
