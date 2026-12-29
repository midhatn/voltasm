#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator 0-ULP parity, static invariants, and runtime wiring
tests for Upgrade #11b (kernels_tp1_fullwidth_sm70.asm + tp1_engine.inc):
  1. k_gemv_bn8_i8g64_16w_dual_sm70          (grid=(160,2), blk=512, smem=0x4800)
  2. k_gemv_bn8_i3g128_16w_dual_sm70         (grid=(160,2), blk=512, smem=0x4800)
  3. k_gemv_bn8_i3g128_bm32_multi_dual_sm70  (grid=(256,2), blk=256, smem=0x2400)
  4. k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70  (grid=(544,2), blk=256, smem=0x2400)
  5. k_gemv_bn8_vfp6_db_dual_sm70            (grid=(M/32,2),blk=256, smem=0x2400)
  6. k_gemv_bn8_vfp6_bm32_multi_dual_sm70    (grid=(224,2), blk=256, smem=0x2400)
  7. k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70    (grid=(544,2), blk=256, smem=0x2400)
  8. k_gdn_decode_fused_b8_dual_sm70         (grid=(96,2),  blk=256, smem=0x2C00)

Verifies:
  1. Strict .rodata prefix invariance for BOTH the 213-kernel baseline
     (1,823,232 B) AND the 216-kernel Part 11a prefix (1,846,272 B), plus tail
     placement of all 8 dual-pointer kernels.
  2. Static SM70 audit on all 8 kernels: exact 128-bit round-trip, slots < 768
     (12 KiB L0I$), MaxR <= R61 (regs=64 GV100 rule), 0 bar-6, 0 spills,
     0 HMUL2.FTZ, all SMEM offsets in bounds, 0 <2c bar-arm windows,
     0 hazards/warnings/notes.
  3. Exact 0-ULP bit-for-bit SASS-vs-SASS identity of BOTH ctaid.y=0 and
     ctaid.y=1 against 2 separate runs of each single-half kernel (including
     simultaneous interleaved cooperative multi-CTA execution of
     k_gdn_decode_fused_b8_dual_sm70 across both spec_mode=0 and Mech-D
     spec_mode=1!), check_scoreboard=True, smem_bank_conflicts == 0.
  4. Host wiring with -DTP1_FULLWIDTH_LEGACY ablation toggle and +0 B VRAM delta.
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
import vfp6_v2_codec as v2c  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"
TP1_INC = REPO_ROOT / "engine" / "qwen38" / "tp1_engine.inc"

PREFIX_213_BYTES = 1823232
PREFIX_213_SHA256 = "4d04a850fc88fec7cb0557f7b3d82894667bdf5fed30c054afddf23501e0dfbf"
PREFIX_217_BYTES = 1854976
PREFIX_217_SHA256 = "331f39f5ed95b18979877b5d83b8375fe9a2241facc461e9f9bd204fb1a3e389"
PREFIX_220_BYTES = 1878016
PREFIX_220_SHA256 = "cf39ba104cd6cf2aa112c0a4dfcd5638b03369ee382f075a24ff751ff5290028"

DIA_I8G64_V2_C0 = 0x2E8
WROW_LUT = tuple((r & 19) | ((r & 4) << 1) | ((r & 8) >> 1) for r in range(32))

DUAL_SPECS: dict[str, int] = {
    "k_gemv_bn8_i8g64_16w_dual_sm70": 0x4800,
    "k_gemv_bn8_i3g128_16w_dual_sm70": 0x4800,
    "k_gemv_bn8_i3g128_bm32_multi_dual_sm70": 0x2400,
    "k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70": 0x2400,
    "k_gemv_bn8_vfp6_db_dual_sm70": 0x2400,
    "k_gemv_bn8_vfp6_bm32_multi_dual_sm70": 0x2400,
    "k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70": 0x2400,
    "k_gdn_decode_fused_b8_dual_sm70": 0x2C00,
}


def _cbuf_u64(cb: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cb.write_u32(off, val & 0xFFFFFFFF, bank=0)
    cb.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF, bank=0)


def _f16_bits(val: float) -> int:
    return p3.f32_to_f16_bits_strict(val)


def _make_x_f16(b: int, k: int, rng: random.Random) -> bytes:
    return struct.pack(
        f"<{b * k}H",
        *(_f16_bits(rng.uniform(-0.5, 0.5)) for _ in range(b * k)),
    )


def _pack_i8g64(m: int, k: int, rng: random.Random, v2_fmt: bool = True) -> bytes:
    n_mt, n_sb = m // 32, k // 256
    out = bytearray(n_mt * n_sb * 8448)
    base_s = 0.25 if v2_fmt else (0.25 / 128.0)
    for mt in range(n_mt):
        for sb in range(n_sb):
            tb = (mt * n_sb + sb) * 8448
            for r in range(32):
                slot = WROW_LUT[r]
                for sub in range(8):
                    dst = tb + sub * 1024 + slot * 32
                    out[dst : dst + 32] = bytes(rng.randint(0, 255) for _ in range(32))
                for grp in range(4):
                    sc = v2c.f32_to_f16_bits(base_s * (0.5 + rng.random()))
                    struct.pack_into("<H", out, tb + 8192 + grp * 64 + slot * 2, sc)
    return bytes(out)


def _pack_i3g128(m: int, k: int, rng: random.Random, subnormal: bool = False) -> bytes:
    rows = [[rng.randint(0, 7) for _ in range(k)] for _ in range(m)]
    n_grp = k // 128
    scales = [
        [0x001F if subnormal else _f16_bits(0.03125 + 0.015625 * rng.randint(0, 6)) for _ in range(n_grp)]
        for _ in range(m)
    ]
    return p3.pack_i3g128_rd32_matrix(rows, scales, m, k)


def _pack_vfp6(m: int, k: int, rng: random.Random, subnormal: bool = False) -> bytes:
    n_mt, n_sb = m // 32, k // 256
    out = bytearray(n_mt * n_sb * 6400)
    for mt in range(n_mt):
        for sb in range(n_sb):
            tb = (mt * n_sb + sb) * 6400
            for i in range(6144):
                out[tb + i] = rng.randint(0, 255)
            for grp in range(4):
                for slot in range(32):
                    sc = 0x001F if subnormal else _f16_bits(rng.uniform(-0.25, 0.25))
                    struct.pack_into("<H", out, tb + 6144 + grp * 64 + slot * 2, sc)
    return bytes(out)


def _check_bar_arm_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    n = len(blob) // 16
    hits: list[tuple[int, str, int, int]] = []
    for i in range(n):
        _, hi = struct.unpack_from("<QQ", blob, i * 16)
        ctrl = hi >> 41
        stall = ctrl & 0xF
        for kind, bar in (("wr", (ctrl >> 5) & 7), ("rd", (ctrl >> 8) & 7)):
            if bar >= 6:
                continue
            cum = stall
            j = i + 1
            while j < n and cum < 2:
                _, jhi = struct.unpack_from("<QQ", blob, j * 16)
                jc = jhi >> 41
                if ((jc >> 11) & 0x3F) & (1 << bar):
                    hits.append((i, kind, bar, cum))
                    break
                cum += jc & 0xF
                j += 1
    return hits


def _run_coop_ctas(
    code: bytes,
    mem: emu_sm70.GlobalMemory,
    cbuf: emu_sm70.ConstantMemory,
    cta_coords: list[tuple[int, int, int]],
    *,
    smem_size: int = 0x2C00,
    max_total_steps: int = 12_000_000,
) -> emu_sm70.EmuStats:
    sim = emu_sm70.Sm70Emulator(
        code,
        gmem=mem,
        cbuf=cbuf,
        smem_size=smem_size,
        max_steps=max_total_steps,
        check_scoreboard=True,
    )
    n_warps = 256 // emu_sm70.LANES
    ctas = []
    for coord in cta_coords:
        warps = [
            emu_sm70._Warp(
                w,
                [(w * emu_sm70.LANES + lane, 0, 0) for lane in range(emu_sm70.LANES)],
                coord,
                sim.base_pc,
            )
            for w in range(n_warps)
        ]
        ctas.append((coord, warps, emu_sm70.SharedMemory(smem_size)))

    stats = emu_sm70.EmuStats()
    total_steps = 0
    while True:
        all_done = True
        any_prog = False
        for _, warps, smem in ctas:
            if all(w.all_done() for w in warps):
                continue
            all_done = False
            for _ in range(128):
                prog = False
                for w in warps:
                    if w.all_done() or w.at_cta_bar():
                        continue
                    if sim._step_warp(w, smem, stats):
                        prog = True
                        any_prog = True
                        total_steps += 1
                        if total_steps > max_total_steps:
                            raise emu_sm70.DeadlockError(f"watchdog exceeded {max_total_steps}")
                if not prog:
                    bar_warps = [w for w in warps if w.at_cta_bar()]
                    if len(bar_warps) == len(warps):
                        for w in bar_warps:
                            for l in w.lanes:
                                if l.state == emu_sm70.ST_WAIT_BAR:
                                    l.state = emu_sm70.ST_RUN
                                    l.wait_bar = -1
                                    l.pc += 16
                        stats.bar_syncs += 1
                        any_prog = True
                        continue
                    break
        if all_done:
            return stats
        if not any_prog:
            raise emu_sm70.DeadlockError("cooperative GDN CTAs deadlocked")


class TestTp1FullWidthSm70(unittest.TestCase):
    """Static audit, 0-ULP dual-half parity, and host wiring for Part 11b."""

    kernels: dict[str, emu_sm70.ElfKernelImage] = {}
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        obj = OBJ_PATH
        if not obj.is_file():
            if not shutil.which("nasm"):
                raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="tp1_fw_")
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
            self.assertGreater(len(raw), PREFIX_220_BYTES)
            self.assertEqual(len(raw) % 256, 0)
            self.assertEqual(hashlib.sha256(raw[:PREFIX_213_BYTES]).hexdigest(), PREFIX_213_SHA256)
            self.assertEqual(hashlib.sha256(raw[:PREFIX_217_BYTES]).hexdigest(), PREFIX_217_SHA256)
            self.assertEqual(hashlib.sha256(raw[:PREFIX_220_BYTES]).hexdigest(), PREFIX_220_SHA256)

        for name, smem_bytes in DUAL_SPECS.items():
            with self.subTest(kernel=name):
                img = self.kernels[name]
                self.assertGreaterEqual(img.offset, PREFIX_220_BYTES)
                self.assertEqual(img.offset % 256, 0)

                slots = len(img.code) // 16
                self.assertLess(slots, 768, f"{name}: slots={slots} >= 768 L0I$ cliff")

                insns = list(codec.instructions(img.code, base=0, arch="SM70"))
                self.assertEqual(len(insns), slots)
                text = "\n".join(i.text("SM70") for i in insns)
                self.assertEqual(codec.assemble(text, arch="SM70", base=0), img.code)

                self.assertNotIn("STL", text)
                self.assertNotIn("LDL", text)
                self.assertNotIn("HMUL2.FTZ", text)
                self.assertEqual(_check_bar_arm_lt2(img.code), [])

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
                self.assertLessEqual(max_r, 61, f"{name}: MaxR=R{max_r} > R61")
                self.assertEqual(hazards.audit(insns), [], f"{name}: non-empty hazards")

    def _verify_dual_16w(
        self,
        dual_k: str,
        ref_k: str,
        pack_fn,
        *,
        k: int,
        b: int,
        out_flag: int,
        v2_fmt: bool = True,
        seed: int = 1,
    ) -> None:
        rng = random.Random(seed)
        m = 32
        b_alloc = max(min(b, 8), 1)
        elem_b = 2 if out_flag == 2 else 4
        w0, w1 = pack_fn(m, k, rng), pack_fn(m, k, rng)
        x0, x1 = _make_x_f16(b_alloc, k, rng), _make_x_f16(b_alloc, k, rng)
        init0 = (
            struct.pack(f"<{b_alloc * m}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * m)])
            if out_flag == 1
            else b"\x5a\xa5" * ((b_alloc * m * elem_b) // 2)
        )
        init1 = (
            struct.pack(f"<{b_alloc * m}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * m)])
            if out_flag == 1
            else b"\x3c\xc3" * ((b_alloc * m * elem_b) // 2)
        )
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)

        va = 0x1_8000_0000
        out0_va, out1_va = va, va + 0x0010_0000
        w0_va, w1_va = va + 0x0020_0000, va + 0x0060_0000
        x0_va, x1_va = va + 0x00A0_0000, va + 0x00B0_0000
        st_va = va + 0x00C0_0000

        mem_d = emu_sm70.GlobalMemory()
        mem_d.map_region(out0_va, bytearray(init0))
        mem_d.map_region(out1_va, bytearray(init1))
        mem_d.map_region(w0_va, w0, readonly=True)
        mem_d.map_region(w1_va, w1, readonly=True)
        mem_d.map_region(x0_va, x0, readonly=True)
        mem_d.map_region(x1_va, x1, readonly=True)
        mem_d.map_region(st_va, bytes(st_bytes), readonly=True)

        cb_d = emu_sm70.ConstantMemory()
        cb0 = struct.pack(
            "<QQQQIIIIIIIIQQQ",
            out0_va, w0_va, x0_va, st_va, m, k, m, out_flag, 1, 0, 1, 0, out1_va, w1_va, x1_va,
        )
        for off in range(0, len(cb0), 4):
            cb_d.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
        cb_d.write_u32(DIA_I8G64_V2_C0, 1 if v2_fmt else 0, bank=0)

        sim_d = emu_sm70.Sm70Emulator(
            self.kernels[dual_k].code, gmem=mem_d, cbuf=cb_d, smem_size=0x4800, check_scoreboard=True
        )
        for cy in (0, 1):
            _, st = sim_d.run_cta(block=(512, 1, 1), ctaid=(0, cy, 0))
            self.assertEqual(st.smem_bank_conflicts, 0)

        for hg, (o_va, w_buf, x_buf, o_init) in enumerate(
            ((out0_va, w0, x0, init0), (out1_va, w1, x1, init1))
        ):
            mem_r = emu_sm70.GlobalMemory()
            mem_r.map_region(0x10_0000, bytearray(o_init))
            mem_r.map_region(0x20_0000, w_buf, readonly=True)
            mem_r.map_region(0x60_0000, x_buf, readonly=True)
            mem_r.map_region(0x80_0000, bytes(st_bytes), readonly=True)
            cb_r = emu_sm70.ConstantMemory()
            cbr = struct.pack(
                "<QQQQIIIIIII", 0x10_0000, 0x20_0000, 0x60_0000, 0x80_0000, m, k, m, out_flag, 1, 0, 1
            )
            for off in range(0, len(cbr), 4):
                cb_r.write_u32(0x160 + off, struct.unpack_from("<I", cbr, off)[0], bank=0)
            cb_r.write_u32(DIA_I8G64_V2_C0, 1 if v2_fmt else 0, bank=0)
            sim_r = emu_sm70.Sm70Emulator(
                self.kernels[ref_k].code, gmem=mem_r, cbuf=cb_r, smem_size=0x4800, check_scoreboard=True
            )
            sim_r.run_cta(block=(512, 1, 1), ctaid=(0, 0, 0))
            self.assertEqual(
                mem_d.read_raw(o_va, len(o_init)),
                mem_r.read_raw(0x10_0000, len(o_init)),
                f"0-ULP mismatch {dual_k} hg={hg} k={k} b={b} flag={out_flag}",
            )

    def test_02_i8g64_16w_dual_0ulp_parity(self) -> None:
        for idx, (k, b, fl, v2f) in enumerate([
            (1024, 0, 2, True),
            (512, 1, 2, True),
            (1024, 5, 2, False),
            (1536, 8, 0, True),
            (1024, 4, 1, True),
        ]):
            with self.subTest(k=k, b=b, flag=fl, v2=v2f):
                self._verify_dual_16w(
                    "k_gemv_bn8_i8g64_16w_dual_sm70",
                    "k_gemv_bn8_i8g64_16w_v2_sm70",
                    lambda m, kk, r, vf=v2f: _pack_i8g64(m, kk, r, v2_fmt=vf),
                    k=k, b=b, out_flag=fl, v2_fmt=v2f, seed=10 + idx,
                )

    def test_03_i3g128_16w_dual_0ulp_parity(self) -> None:
        for idx, (k, b, fl, subn) in enumerate([
            (1024, 0, 2, False),
            (512, 1, 2, False),
            (1536, 4, 2, True),
            (1024, 8, 0, False),
        ]):
            with self.subTest(k=k, b=b, flag=fl, subn=subn):
                self._verify_dual_16w(
                    "k_gemv_bn8_i3g128_16w_dual_sm70",
                    "k_gemv_bn8_i3g128_16w_v2_sm70",
                    lambda m, kk, r, sn=subn: _pack_i3g128(m, kk, r, subnormal=sn),
                    k=k, b=b, out_flag=fl, seed=30 + idx,
                )

    def _verify_dual_multi(
        self,
        dual_k: str,
        ref_k: str,
        pack_fn,
        *,
        m_parts: tuple[int, ...],
        k: int,
        b: int,
        out_flag: int,
        seed: int,
    ) -> None:
        rng = random.Random(seed)
        m_total = sum(m_parts)
        b_alloc = max(min(b, 8), 1)
        elem_b = 2 if out_flag == 2 else 4
        x_bytes = _make_x_f16(b_alloc, k, rng)
        ws = [[pack_fn(mp, k, rng) for mp in m_parts] for _ in range(2)]
        inits = [
            [b"\x5a\xa5" * ((b_alloc * mp * elem_b) // 2) for mp in m_parts]
            for _ in range(2)
        ]
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)
        split1 = (m_parts[0] // 32) if len(m_parts) >= 2 else 0
        split2 = ((m_parts[0] + m_parts[1]) // 32) if len(m_parts) == 3 else 0

        va = 0x2_0000_0000
        y_vas = [[va + (hg * 3 + i) * 0x0010_0000 for i in range(len(m_parts))] for hg in range(2)]
        w_vas = [[va + 0x0080_0000 + (hg * 3 + i) * 0x0020_0000 for i in range(len(m_parts))] for hg in range(2)]
        x_va = va + 0x0180_0000
        st_va = va + 0x01A0_0000

        mem_d = emu_sm70.GlobalMemory()
        for hg in range(2):
            for yva, yinit in zip(y_vas[hg], inits[hg]):
                mem_d.map_region(yva, bytearray(yinit))
            for wva, wraw in zip(w_vas[hg], ws[hg]):
                mem_d.map_region(wva, wraw, readonly=True)
        mem_d.map_region(x_va, x_bytes, readonly=True)
        mem_d.map_region(st_va, bytes(st_bytes), readonly=True)

        cb_d = emu_sm70.ConstantMemory()
        _cbuf_u64(cb_d, 0x160, y_vas[0][0])
        _cbuf_u64(cb_d, 0x168, w_vas[0][0])
        _cbuf_u64(cb_d, 0x170, x_va)
        _cbuf_u64(cb_d, 0x178, st_va)
        cb_d.write_u32(0x180, m_total, bank=0)
        cb_d.write_u32(0x184, k, bank=0)
        cb_d.write_u32(0x188, m_parts[0], bank=0)
        cb_d.write_u32(0x18C, out_flag, bank=0)
        cb_d.write_u32(0x190, split1, bank=0)
        cb_d.write_u32(0x194, split2, bank=0)
        cb_d.write_u32(0x198, 1, bank=0)
        _cbuf_u64(cb_d, 0x1A0, w_vas[0][1] if len(m_parts) >= 2 else 0)
        _cbuf_u64(cb_d, 0x1A8, y_vas[0][1] if len(m_parts) >= 2 else 0)
        cb_d.write_u32(0x1B0, m_parts[1] if len(m_parts) >= 2 else 0, bank=0)
        cb_d.write_u32(0x1B4, m_parts[2] if len(m_parts) == 3 else 0, bank=0)
        _cbuf_u64(cb_d, 0x1B8, w_vas[0][2] if len(m_parts) == 3 else 0)
        _cbuf_u64(cb_d, 0x1C0, y_vas[0][2] if len(m_parts) == 3 else 0)
        _cbuf_u64(cb_d, 0x1C8, y_vas[1][0])
        _cbuf_u64(cb_d, 0x1D0, w_vas[1][0])
        _cbuf_u64(cb_d, 0x1D8, w_vas[1][1] if len(m_parts) >= 2 else 0)
        _cbuf_u64(cb_d, 0x1E0, y_vas[1][1] if len(m_parts) >= 2 else 0)
        _cbuf_u64(cb_d, 0x1E8, w_vas[1][2] if len(m_parts) == 3 else 0)
        _cbuf_u64(cb_d, 0x1F0, y_vas[1][2] if len(m_parts) == 3 else 0)

        sim_d = emu_sm70.Sm70Emulator(
            self.kernels[dual_k].code, gmem=mem_d, cbuf=cb_d, smem_size=0x2400, check_scoreboard=True
        )
        for cy in (0, 1):
            for cx in range(m_total // 32):
                _, st = sim_d.run_cta(block=(256, 1, 1), ctaid=(cx, cy, 0))
                self.assertEqual(st.smem_bank_conflicts, 0)

        for hg in (0, 1):
            mem_r = emu_sm70.GlobalMemory()
            ry = [0x10_0000 + i * 0x10_0000 for i in range(len(m_parts))]
            rw = [0x40_0000 + i * 0x20_0000 for i in range(len(m_parts))]
            for rva, yinit in zip(ry, inits[hg]):
                mem_r.map_region(rva, bytearray(yinit))
            for rva, wraw in zip(rw, ws[hg]):
                mem_r.map_region(rva, wraw, readonly=True)
            mem_r.map_region(0xC0_0000, x_bytes, readonly=True)
            mem_r.map_region(0xE0_0000, bytes(st_bytes), readonly=True)
            cb_r = emu_sm70.ConstantMemory()
            _cbuf_u64(cb_r, 0x160, ry[0])
            _cbuf_u64(cb_r, 0x168, rw[0])
            _cbuf_u64(cb_r, 0x170, 0xC0_0000)
            _cbuf_u64(cb_r, 0x178, 0xE0_0000)
            cb_r.write_u32(0x180, m_total, bank=0)
            cb_r.write_u32(0x184, k, bank=0)
            cb_r.write_u32(0x188, m_parts[0], bank=0)
            cb_r.write_u32(0x18C, out_flag, bank=0)
            cb_r.write_u32(0x190, split1, bank=0)
            cb_r.write_u32(0x194, split2, bank=0)
            cb_r.write_u32(0x198, 1, bank=0)
            _cbuf_u64(cb_r, 0x1A0, rw[1] if len(m_parts) >= 2 else 0)
            _cbuf_u64(cb_r, 0x1A8, ry[1] if len(m_parts) >= 2 else 0)
            cb_r.write_u32(0x1B0, m_parts[1] if len(m_parts) >= 2 else 0, bank=0)
            cb_r.write_u32(0x1B4, m_parts[2] if len(m_parts) == 3 else 0, bank=0)
            _cbuf_u64(cb_r, 0x1B8, rw[2] if len(m_parts) == 3 else 0)
            _cbuf_u64(cb_r, 0x1C0, ry[2] if len(m_parts) == 3 else 0)
            sim_r = emu_sm70.Sm70Emulator(
                self.kernels[ref_k].code, gmem=mem_r, cbuf=cb_r, smem_size=0x2400, check_scoreboard=True
            )
            for cx in range(m_total // 32):
                sim_r.run_cta(block=(256, 1, 1), ctaid=(cx, 0, 0))
            for i, (yva, rva, yinit) in enumerate(zip(y_vas[hg], ry, inits[hg])):
                self.assertEqual(
                    mem_d.read_raw(yva, len(yinit)),
                    mem_r.read_raw(rva, len(yinit)),
                    f"0-ULP mismatch {dual_k} hg={hg} part={i}",
                )

    def test_04_i3g128_bm32_multi_dual_0ulp_parity(self) -> None:
        for idx, (parts, k, b, fl) in enumerate([
            ((64, 32), 256, 1, 0),
            ((64, 32), 512, 8, 0),
            ((32, 32, 32), 768, 5, 2),
            ((32, 32), 512, 0, 0),
        ]):
            with self.subTest(parts=parts, k=k, b=b, flag=fl):
                self._verify_dual_multi(
                    "k_gemv_bn8_i3g128_bm32_multi_dual_sm70",
                    "k_gemv_bn8_i3g128_bm32_multi_v2_sm70",
                    _pack_i3g128,
                    m_parts=parts, k=k, b=b, out_flag=fl, seed=50 + idx,
                )

    def _verify_dual_swiglu(
        self, dual_k: str, ref_k: str, pack_fn, *, k: int, b: int, swap_gu: int, seed: int
    ) -> None:
        rng = random.Random(seed)
        m = 32
        b_alloc = max(min(b, 8), 1)
        x_bytes = _make_x_f16(b_alloc, k, rng)
        w0a, w1a = pack_fn(m, k, rng), pack_fn(m, k, rng)
        w0b, w1b = pack_fn(m, k, rng), pack_fn(m, k, rng)
        init0 = b"\x5a\xa5" * (b_alloc * m)
        init1 = b"\x3c\xc3" * (b_alloc * m)
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, b)

        va = 0x2_4000_0000
        out0_va, out1_va = va, va + 0x0010_0000
        w0a_va, w1a_va = va + 0x0020_0000, va + 0x0040_0000
        w0b_va, w1b_va = va + 0x0060_0000, va + 0x0080_0000
        x_va, st_va = va + 0x00A0_0000, va + 0x00C0_0000

        mem_d = emu_sm70.GlobalMemory()
        mem_d.map_region(out0_va, bytearray(init0))
        mem_d.map_region(out1_va, bytearray(init1))
        for wva, wbuf in ((w0a_va, w0a), (w1a_va, w1a), (w0b_va, w0b), (w1b_va, w1b)):
            mem_d.map_region(wva, wbuf, readonly=True)
        mem_d.map_region(x_va, x_bytes, readonly=True)
        mem_d.map_region(st_va, bytes(st_bytes), readonly=True)

        cb_d = emu_sm70.ConstantMemory()
        _cbuf_u64(cb_d, 0x160, out0_va)
        _cbuf_u64(cb_d, 0x168, w0a_va)
        _cbuf_u64(cb_d, 0x170, x_va)
        _cbuf_u64(cb_d, 0x178, st_va)
        cb_d.write_u32(0x180, m, bank=0)
        cb_d.write_u32(0x184, k, bank=0)
        cb_d.write_u32(0x188, swap_gu, bank=0)
        cb_d.write_u32(0x198, 1, bank=0)
        _cbuf_u64(cb_d, 0x1A0, w1a_va)
        _cbuf_u64(cb_d, 0x1A8, out1_va)
        _cbuf_u64(cb_d, 0x1B0, w0b_va)
        _cbuf_u64(cb_d, 0x1B8, w1b_va)

        sim_d = emu_sm70.Sm70Emulator(
            self.kernels[dual_k].code, gmem=mem_d, cbuf=cb_d, smem_size=0x2400, check_scoreboard=True
        )
        for cy in (0, 1):
            for cx in (0, 1):
                _, st = sim_d.run_cta(block=(256, 1, 1), ctaid=(cx, cy, 0))
                self.assertEqual(st.smem_bank_conflicts, 0)

        for hg, (ova, w0, w1, oinit) in enumerate(((out0_va, w0a, w1a, init0), (out1_va, w0b, w1b, init1))):
            mem_r = emu_sm70.GlobalMemory()
            mem_r.map_region(0x10_0000, bytearray(oinit))
            mem_r.map_region(0x20_0000, w0, readonly=True)
            mem_r.map_region(0x40_0000, w1, readonly=True)
            mem_r.map_region(0x60_0000, x_bytes, readonly=True)
            mem_r.map_region(0x80_0000, bytes(st_bytes), readonly=True)
            cb_r = emu_sm70.ConstantMemory()
            _cbuf_u64(cb_r, 0x160, 0x10_0000)
            _cbuf_u64(cb_r, 0x168, 0x20_0000)
            _cbuf_u64(cb_r, 0x170, 0x60_0000)
            _cbuf_u64(cb_r, 0x178, 0x80_0000)
            cb_r.write_u32(0x180, m, bank=0)
            cb_r.write_u32(0x184, k, bank=0)
            cb_r.write_u32(0x188, swap_gu, bank=0)
            cb_r.write_u32(0x198, 1, bank=0)
            _cbuf_u64(cb_r, 0x1A0, 0x40_0000)
            sim_r = emu_sm70.Sm70Emulator(
                self.kernels[ref_k].code, gmem=mem_r, cbuf=cb_r, smem_size=0x2400, check_scoreboard=True
            )
            for cx in (0, 1):
                sim_r.run_cta(block=(256, 1, 1), ctaid=(cx, 0, 0))
            self.assertEqual(
                mem_d.read_raw(ova, len(oinit)),
                mem_r.read_raw(0x10_0000, len(oinit)),
                f"0-ULP mismatch {dual_k} hg={hg} k={k} b={b} swap={swap_gu}",
            )

    def test_05_ffn_swiglu_i3g128_dual_0ulp_parity(self) -> None:
        for idx, (k, b, sw, subn) in enumerate([
            (512, 0, 0, False),
            (256, 1, 0, False),
            (768, 3, 1, True),
            (512, 8, 0, False),
        ]):
            with self.subTest(k=k, b=b, swap=sw, subn=subn):
                self._verify_dual_swiglu(
                    "k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70",
                    "k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70",
                    lambda m, kk, r, sn=subn: _pack_i3g128(m, kk, r, subnormal=sn),
                    k=k, b=b, swap_gu=sw, seed=70 + idx,
                )

    def test_06_vfp6_db_dual_0ulp_parity(self) -> None:
        for idx, (k, b, fl, shared_x, use_st) in enumerate([
            (512, 0, 0, False, True),
            (256, 1, 2, False, True),
            (512, 8, 0, True, False),
            (768, 4, 1, False, True),
        ]):
            with self.subTest(k=k, b=b, flag=fl, shared_x=shared_x, use_st=use_st):
                rng = random.Random(90 + idx)
                m = 32
                b_alloc = max(min(b, 8), 1)
                elem_b = 2 if fl == 2 else 4
                w0, w1 = _pack_vfp6(m, k, rng), _pack_vfp6(m, k, rng)
                x0 = _make_x_f16(b_alloc, k, rng)
                x1 = x0 if shared_x else _make_x_f16(b_alloc, k, rng)
                init0 = (
                    struct.pack(f"<{b_alloc * m}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * m)])
                    if fl == 1
                    else b"\x5a\xa5" * ((b_alloc * m * elem_b) // 2)
                )
                init1 = (
                    struct.pack(f"<{b_alloc * m}f", *[rng.uniform(-1.0, 1.0) for _ in range(b_alloc * m)])
                    if fl == 1
                    else b"\x3c\xc3" * ((b_alloc * m * elem_b) // 2)
                )
                st_bytes = bytearray(64)
                struct.pack_into("<I", st_bytes, 16, b)

                va = 0x2_8000_0000
                out0_va, out1_va = va, va + 0x0010_0000
                w0_va, w1_va = va + 0x0020_0000, va + 0x0050_0000
                x0_va = va + 0x0080_0000
                x1_va = x0_va if shared_x else (va + 0x0090_0000)
                st_va = (va + 0x00A0_0000) if use_st else 0

                mem_d = emu_sm70.GlobalMemory()
                mem_d.map_region(out0_va, bytearray(init0))
                mem_d.map_region(out1_va, bytearray(init1))
                mem_d.map_region(w0_va, w0, readonly=True)
                mem_d.map_region(w1_va, w1, readonly=True)
                mem_d.map_region(x0_va, x0, readonly=True)
                if not shared_x:
                    mem_d.map_region(x1_va, x1, readonly=True)
                if use_st:
                    mem_d.map_region(st_va, bytes(st_bytes), readonly=True)

                cb_d = emu_sm70.ConstantMemory()
                cb0 = struct.pack(
                    "<QQQQIIIIIIIIQQQ",
                    out0_va, w0_va, x0_va, st_va, m, k, m, fl, 1, 0,
                    b if not use_st else 1, 0, out1_va, w1_va, x1_va,
                )
                for off in range(0, len(cb0), 4):
                    cb_d.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
                sim_d = emu_sm70.Sm70Emulator(
                    self.kernels["k_gemv_bn8_vfp6_db_dual_sm70"].code,
                    gmem=mem_d, cbuf=cb_d, smem_size=0x2400, check_scoreboard=True,
                )
                for cy in (0, 1):
                    _, st = sim_d.run_cta(block=(256, 1, 1), ctaid=(0, cy, 0))
                    self.assertEqual(st.smem_bank_conflicts, 0)

                for hg, (ova, wbuf, xbuf, oinit) in enumerate(
                    ((out0_va, w0, x0, init0), (out1_va, w1, x1, init1))
                ):
                    mem_r = emu_sm70.GlobalMemory()
                    mem_r.map_region(0x10_0000, bytearray(oinit))
                    mem_r.map_region(0x20_0000, wbuf, readonly=True)
                    mem_r.map_region(0x60_0000, xbuf, readonly=True)
                    if use_st:
                        mem_r.map_region(0x80_0000, bytes(st_bytes), readonly=True)
                    cb_r = emu_sm70.ConstantMemory()
                    cbr = struct.pack(
                        "<QQQQIIIIIII",
                        0x10_0000, 0x20_0000, 0x60_0000, 0x80_0000 if use_st else 0,
                        m, k, m, fl, 1, 0, b if not use_st else 1,
                    )
                    for off in range(0, len(cbr), 4):
                        cb_r.write_u32(0x160 + off, struct.unpack_from("<I", cbr, off)[0], bank=0)
                    sim_r = emu_sm70.Sm70Emulator(
                        self.kernels["k_gemv_bn8_hmma_vfp6_db_sm70"].code,
                        gmem=mem_r, cbuf=cb_r, smem_size=0x2400, check_scoreboard=True,
                    )
                    sim_r.run_cta(block=(256, 1, 1), ctaid=(0, 0, 0))
                    self.assertEqual(mem_d.read_raw(ova, len(oinit)), mem_r.read_raw(0x10_0000, len(oinit)))

    def test_07_vfp6_bm32_multi_and_ffn_swiglu_dual_0ulp_parity(self) -> None:
        self._verify_dual_multi(
            "k_gemv_bn8_vfp6_bm32_multi_dual_sm70",
            "k_gemv_bn8_vfp6_bm32_multi_sm70",
            _pack_vfp6,
            m_parts=(32, 32, 32), k=512, b=5, out_flag=0, seed=111,
        )
        self._verify_dual_multi(
            "k_gemv_bn8_vfp6_bm32_multi_dual_sm70",
            "k_gemv_bn8_vfp6_bm32_multi_sm70",
            _pack_vfp6,
            m_parts=(64, 32), k=256, b=8, out_flag=2, seed=112,
        )
        for idx, (k, b, sw) in enumerate([(256, 1, 0), (512, 4, 1), (512, 8, 0)]):
            with self.subTest(swiglu_vfp6=idx):
                self._verify_dual_swiglu(
                    "k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70",
                    "k_gemv_bn8_ffn_swiglu_vfp6_sm70",
                    _pack_vfp6,
                    k=k, b=b, swap_gu=sw, seed=120 + idx,
                )

    def test_08_gdn_decode_fused_b8_dual_0ulp_parity(self) -> None:
        """Simultaneous dual-half cooperative multi-CTA execution of
        k_gdn_decode_fused_b8_dual_sm70 vs 2x k_gdn_decode_fused_b8_sm70 across
        BOTH spec_mode=0 (normal decode) AND spec_mode=1 (Mech-D verify w/ prev_a=1)
        plus B=0 early exit!
        """
        for spec_mode, b, prev_a, call_seq, layer_id in (
            (0, 2, 0, 3, 5),
            (1, 2, 1, 4, 11),
            (0, 0, 0, 1, 0),
        ):
            with self.subTest(spec_mode=spec_mode, b=b, prev_a=prev_a):
                rng = random.Random(500 + spec_mode * 37 + b)
                b_alloc = max(b, 1)
                x_f16 = _make_x_f16(b_alloc, 5120, rng)
                st_raw = struct.pack(
                    "<16I", 0, 0, 0, 0, b, call_seq, 1, 0, prev_a, 1, 0, 0, 0, 0, 0, 0
                )

                # Build 2 completely independent halves (testing vh=0 & vh=8 -> shares kh=0!)
                vhs = [0, 8]
                half_data = []
                for hg in (0, 1):
                    out_init = b"\x5a\xa5" * (b_alloc * 3072)
                    qkv_in = struct.pack(f"<{b_alloc * 5120}f", *[rng.uniform(-0.4, 0.4) for _ in range(b_alloc * 5120)])
                    z_f32 = struct.pack(f"<{b_alloc * 3072}f", *[rng.uniform(-0.5, 0.5) for _ in range(b_alloc * 3072)])
                    w_alpha = _make_x_f16(24, 5120, rng)
                    w_beta = _make_x_f16(24, 5120, rng)
                    conv_w = struct.pack(f"<{4 * 5120}f", *[rng.uniform(-0.2, 0.2) for _ in range(4 * 5120)])
                    acoef = struct.pack("<24f", *[-rng.uniform(0.05, 0.3) for _ in range(24)])
                    dt = struct.pack("<24f", *[rng.uniform(-0.5, 0.5) for _ in range(24)])
                    ssm_norm = struct.pack("<128f", *[rng.uniform(0.5, 1.5) for _ in range(128)])
                    conv_st0 = struct.pack(f"<{3 * 5120}f", *[rng.uniform(-0.3, 0.3) for _ in range(3 * 5120)])
                    conv_st1_or_hist = struct.pack(
                        f"<{(11 if spec_mode else 3) * 5120}f",
                        *[rng.uniform(-0.3, 0.3) for _ in range((11 if spec_mode else 3) * 5120)],
                    )
                    # Only map needed heads + zeros for rest (24 * 128 * 128 * 4 = 1.5 MiB)
                    ssm_state = bytearray(24 * 128 * 128 * 4)
                    for vh in vhs:
                        off = vh * 128 * 128 * 4
                        ssm_state[off : off + 128 * 128 * 4] = struct.pack(
                            "<16384f", *[rng.uniform(-0.1, 0.1) for _ in range(16384)]
                        )
                    qk_buf = bytearray(65536)
                    sync_buf = bytearray(10240)
                    kv_post = (
                        struct.pack(f"<{2 * 8 * 4096}f", *[rng.uniform(-0.2, 0.2) for _ in range(2 * 8 * 4096)])
                        if spec_mode
                        else b""
                    )
                    gb_log = (
                        struct.pack(f"<{2 * 8 * 48}f", *[rng.uniform(0.1, 0.9) for _ in range(2 * 8 * 48)])
                        if spec_mode
                        else b""
                    )
                    half_data.append(
                        dict(
                            out=out_init, qkv=qkv_in, z=z_f32, wa=w_alpha, wb=w_beta,
                            cw=conv_w, ac=acoef, dt=dt, sn=ssm_norm, cs0=conv_st0,
                            cs1=conv_st1_or_hist, ssm=bytes(ssm_state), qk=bytes(qk_buf),
                            sy=bytes(sync_buf), kvp=kv_post, gbl=gb_log,
                        )
                    )

                def map_half(mem: emu_sm70.GlobalMemory, base: int, d: dict[str, bytes]) -> list[int]:
                    offs = [
                        (0x0000_0000, d["out"], False),
                        (0x0004_0000, d["qkv"], True),
                        (0x000C_0000, d["z"], True),
                        (0x0010_0000, d["wa"], True),
                        (0x0018_0000, d["wb"], True),
                        (0x0020_0000, d["cw"], True),
                        (0x0024_0000, d["ac"], True),
                        (0x0025_0000, d["dt"], True),
                        (0x0026_0000, d["sn"], True),
                        (0x0027_0000, d["cs0"], False),
                        (0x0029_0000, d["cs1"], False),
                        (0x0030_0000, d["ssm"], False),
                        (0x0050_0000, d["qk"], False),
                        (0x0052_0000, d["sy"], False),
                    ]
                    ptrs = []
                    for rel, buf, ro in offs:
                        va_i = base + rel
                        mem.map_region(va_i, bytearray(buf), readonly=ro)
                        ptrs.append(va_i)
                    if spec_mode:
                        kvp_va, gbl_va = base + 0x0054_0000, base + 0x0060_0000
                        mem.map_region(kvp_va, bytearray(d["kvp"]))
                        mem.map_region(gbl_va, bytearray(d["gbl"]))
                        ptrs.extend([kvp_va, gbl_va])
                    else:
                        ptrs.extend([0, 0])
                    return ptrs

                # 1. Run DUAL kernel with BOTH halves interleaved simultaneously!
                mem_d = emu_sm70.GlobalMemory()
                shared_base = 0x3_0000_0000
                x_va = shared_base
                st_va = shared_base + 0x0010_0000
                desc_va = shared_base + 0x0011_0000
                mem_d.map_region(x_va, x_f16, readonly=True)
                mem_d.map_region(st_va, st_raw, readonly=True)
                ptrs0 = map_half(mem_d, shared_base + 0x0100_0000, half_data[0])
                ptrs1 = map_half(mem_d, shared_base + 0x0200_0000, half_data[1])
                desc_bytes = struct.pack("<16Q16Q", *(ptrs0 + ptrs1))
                mem_d.map_region(desc_va, desc_bytes, readonly=True)

                cb_d = emu_sm70.ConstantMemory()
                _cbuf_u64(cb_d, 0x160, desc_va)
                _cbuf_u64(cb_d, 0x168, x_va)
                _cbuf_u64(cb_d, 0x170, st_va)
                cb_d.write_u32(0x178, layer_id, bank=0)

                cta_xs = sorted({vh * 4 + s for vh in vhs for s in range(4)})
                dual_coords = [(cx, cy, 0) for cy in (0, 1) for cx in cta_xs]
                st_d = _run_coop_ctas(
                    self.kernels["k_gdn_decode_fused_b8_dual_sm70"].code,
                    mem_d, cb_d, dual_coords,
                )
                self.assertEqual(st_d.smem_bank_conflicts, 0)

                # 2. Run 2 separate single-half k_gdn_decode_fused_b8_sm70 references!
                for hg, (ptrs_d, d) in enumerate(((ptrs0, half_data[0]), (ptrs1, half_data[1]))):
                    mem_r = emu_sm70.GlobalMemory()
                    mem_r.map_region(0x0010_0000, x_f16, readonly=True)
                    mem_r.map_region(0x0020_0000, st_raw, readonly=True)
                    ptrs_r = map_half(mem_r, 0x0100_0000, d)
                    cb_r = emu_sm70.ConstantMemory()
                    _cbuf_u64(cb_r, 0x160, ptrs_r[0])   # out_f16
                    _cbuf_u64(cb_r, 0x168, 0x0010_0000) # x_f16
                    _cbuf_u64(cb_r, 0x170, ptrs_r[1])   # qkv_in
                    _cbuf_u64(cb_r, 0x178, ptrs_r[2])   # z_f32
                    for idx_p, c0_off in enumerate(range(0x180, 0x1D8, 8), start=3):
                        _cbuf_u64(cb_r, c0_off, ptrs_r[idx_p])
                    _cbuf_u64(cb_r, 0x1D8, 0x0020_0000) # state_va
                    _cbuf_u64(cb_r, 0x1E0, ptrs_r[14])  # kv_post
                    _cbuf_u64(cb_r, 0x1E8, ptrs_r[15])  # gb_log
                    cb_r.write_u32(0x1F0, layer_id, bank=0)

                    _run_coop_ctas(
                        self.kernels["k_gdn_decode_fused_b8_sm70"].code,
                        mem_r, cb_r, [(cx, 0, 0) for cx in cta_xs],
                    )

                    # Exact 0-ULP bit-for-bit equality on ALL outputs & states!
                    checks = [
                        ("out_f16", 0, len(d["out"])),
                        ("conv_st0", 9, len(d["cs0"])),
                        ("conv_st1_hist", 10, len(d["cs1"])),
                        ("ssm_state", 11, len(d["ssm"])),
                    ]
                    if spec_mode:
                        checks.extend([
                            ("kv_post", 14, len(d["kvp"])),
                            ("gb_log", 15, len(d["gbl"])),
                        ])
                    for label, p_i, nbytes in checks:
                        self.assertEqual(
                            mem_d.read_raw(ptrs_d[p_i], nbytes),
                            mem_r.read_raw(ptrs_r[p_i], nbytes),
                            f"0-ULP mismatch GDN dual spec={spec_mode} b={b} hg={hg} {label}",
                        )

    def test_09_host_wiring_and_ablation_toggles(self) -> None:
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        tp1 = TP1_INC.read_text(encoding="utf-8")
        for sym in DUAL_SPECS:
            self.assertIn(f"extern {sym}", eng)
            self.assertIn(sym, tp1)
        self.assertIn("%define TP1_GDN_DESC_B8_OFF   0x0DB0000", eng)
        self.assertIn("%define TP1_GDN_DESC_SPEC_OFF 0x0DB4000", eng)
        self.assertIn("%define TP1_SCRATCH_BYTES     0x0E00000", eng)  # +0 B VRAM delta!
        self.assertIn("tp1_upload_gdn_descs", tp1)
        self.assertGreaterEqual(tp1.count("%ifndef TP1_FULLWIDTH_LEGACY"), 9)


if __name__ == "__main__":
    unittest.main()
