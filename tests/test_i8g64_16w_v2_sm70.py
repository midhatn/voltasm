#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator 0-ULP parity, static invariants, and runtime wiring
tests for k_gemv_bn8_i8g64_16w_v2_sm70 (2-pair deep pipelined 16w I8G64 GEMV).

Verifies:
  1. Strict 212-kernel .rodata prefix invariance (0..1,816,576 B SHA-256 unchanged)
     and tail placement of k_gemv_bn8_i8g64_16w_v2_sm70.
  2. Static SM70 audit: exact 128-bit codec round-trip, slots < 768 (12 KiB L0I$),
     MaxR <= R61 (regs=64 GV100 reserved-register law), 0 bar-6, 0 spills,
     all SMEM offsets < 0x4800, 0 hazard errors/warnings/register-bank notes.
  3. Exact 0-ULP bit-for-bit SASS-vs-SASS identity against legacy
     k_gemv_bn8_i8g64_16w_sm70 across:
       - Both diamond-vfp6-v1 (c0[0x2e8]=0) and diamond-vfp6-v2 (c0[0x2e8]=1),
         including tiny subnormal-saving scales (s_v2 = 1e-4) and exhaustive
         u in 0..255 coverage.
       - All batch sizes B in {0, 1, 2, 4, 5, 7, 8, 12->8}, both state_va!=0
         and state_va==0 (B_imm).
       - Both EVEN n_pair (K=1024 n_pair=2, K=3072 n_pair=6 gdn_out/att_o shape)
         AND ODD n_pair (K=512 n_pair=1, K=1536 n_pair=3, K=2560 n_pair=5),
         plus K=0 guard.
       - All out_flag modes: 0 (FP32 write), 1 (FP32 accum), 2 (FP16 write),
         padded out_stride != M, non-multiple-of-32 M edge guard, >4 GiB VAs,
         and adversarial inputs (zeros, negative, large).
  4. Strict check_scoreboard=True and stats.smem_bank_conflicts == 0 on every CTA.
  5. Host emit_bn8_gemm wiring in qwen38_engine.asm (with -DI8G64_16W_LEGACY toggle).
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
import vfp6_v2_codec as v2c  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"

PREFIX_212_BYTES = 1816576
PREFIX_212_SLOTS = 113536
PREFIX_212_SHA256 = "f80551d2cf009502723c5b4e705c629e459fb0adf6228458c65de6a988a251c2"

SMEM_BYTES = 0x4800
DIA_I8G64_V2_C0 = 0x2E8
TILE_BYTES = 8448
WROW_LUT = tuple((r & 19) | ((r & 4) << 1) | ((r & 8) >> 1) for r in range(32))


def _f16_bits(val: float) -> int:
    return v2c.f32_to_f16_bits(val)


def _pack_i8g64_tiles(
    u_rows: list[bytes],
    sc_rows: list[list[int]],
    m: int,
    k: int,
) -> bytes:
    assert m % 32 == 0 and k % 256 == 0
    n_mt = m // 32
    n_sb = k // 256
    out = bytearray(n_mt * n_sb * TILE_BYTES)
    for mt in range(n_mt):
        for sb in range(n_sb):
            tbase = (mt * n_sb + sb) * TILE_BYTES
            kbase = sb * 256
            gbase = sb * 4
            for r in range(32):
                slot = WROW_LUT[r]
                urow = u_rows[mt * 32 + r]
                srow = sc_rows[mt * 32 + r]
                for sub in range(8):
                    dst = tbase + sub * 1024 + slot * 32
                    src = kbase + sub * 32
                    out[dst : dst + 32] = urow[src : src + 32]
                for grp in range(4):
                    struct.pack_into(
                        "<H", out, tbase + 8192 + grp * 64 + slot * 2, srow[gbase + grp]
                    )
    return bytes(out)


def _make_u_rows(m: int, k: int, rng: random.Random, mode: str = "normal") -> list[bytes]:
    rows: list[bytes] = []
    for r in range(m):
        if mode == "zeros":
            rows.append(bytes([128] * k))
        elif mode == "negative":
            rows.append(bytes(rng.randint(0, 127) for _ in range(k)))
        else:
            row = bytearray(k)
            for c in range(k):
                if r == 0 and c < 256:
                    row[c] = c
                else:
                    row[c] = rng.randint(0, 255)
            rows.append(bytes(row))
    return rows


def _make_x_f16(b: int, k: int, rng: random.Random, mode: str = "normal") -> bytes:
    vals: list[float] = []
    for _ in range(b * k):
        if mode == "zeros":
            vals.append(0.0)
        elif mode == "negative":
            vals.append(-rng.uniform(0.05, 0.75))
        elif mode == "large":
            vals.append(rng.choice((-2.5, -0.5, 0.5, 2.5)))
        else:
            vals.append(rng.uniform(-0.5, 0.5))
    return struct.pack(f"<{b * k}e", *vals)


class TestI8G6416wV2Sm70(unittest.TestCase):
    """Static invariants, 0-ULP differential parity, and host wiring for 16w_v2."""

    kernels: dict[str, emu_sm70.ElfKernelImage] = {}
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        obj = OBJ_PATH
        if not obj.is_file():
            if not shutil.which("nasm"):
                raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="i8g64_16w_v2_")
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

    def _compare_v2_vs_legacy(
        self,
        *,
        m: int,
        k: int,
        b: int,
        out_flag: int = 2,
        out_stride: int = 0,
        use_state_va: bool = True,
        v2_format: bool = True,
        tiny_scale: bool = False,
        cta_xs: list[int] | None = None,
        base_va: int = 0x1_7FFF_0000,
        mode: str = "normal",
        seed: int = 123,
    ) -> None:
        rng = random.Random(seed)
        m_pad = ((m + 31) // 32) * 32
        b_eff = min(max(b, 0), 8)
        b_alloc = max(b_eff, 1)
        ldy = out_stride if out_stride != 0 else m
        elem_b = 2 if out_flag == 2 else 4

        u_rows = _make_u_rows(m_pad, k, rng, mode=mode)
        n_grp = k // 64
        sc_rows: list[list[int]] = []
        for r in range(m_pad):
            if tiny_scale:
                sc_rows.append([_f16_bits(1e-4 if v2_format else 1e-4 / 128.0) for _ in range(n_grp)])
            else:
                base_s = 0.25 if v2_format else (0.25 / 128.0)
                sc_rows.append(
                    [_f16_bits(base_s * (0.5 + ((r * 7 + g * 13) % 9) * 0.125)) for g in range(n_grp)]
                )
        w_bytes = _pack_i8g64_tiles(u_rows, sc_rows, m_pad, k) if k > 0 else bytes(64)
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

        def run_one(kname: str, va0: int) -> tuple[emu_sm70.GlobalMemory, int, int]:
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
            cbuf.write_u32(DIA_I8G64_V2_C0, 1 if v2_format else 0, bank=0)

            sim = emu_sm70.Sm70Emulator(
                self.kernels[kname].code,
                gmem=mem,
                cbuf=cbuf,
                smem_size=SMEM_BYTES,
                check_scoreboard=True,
            )
            total_bc = 0
            for cx in cta_xs:
                _, st = sim.run_cta(block=(512, 1, 1), ctaid=(cx, 0, 0))
                total_bc += st.smem_bank_conflicts
            return mem, out_va, total_bc

        mem_v2, out_v2, bc_v2 = run_one("k_gemv_bn8_i8g64_16w_v2_sm70", base_va)
        self.assertEqual(bc_v2, 0, f"SMEM bank conflict in 16w_v2: {bc_v2}")
        mem_ref, out_ref, _ = run_one("k_gemv_bn8_i8g64_16w_sm70", 0x0010_0000)

        self.assertEqual(
            mem_v2.read_raw(out_v2, len(init_out)),
            mem_ref.read_raw(out_ref, len(init_out)),
            f"0-ULP mismatch m={m} k={k} b={b} flag={out_flag} v2={v2_format} mode={mode}",
        )

    def test_01_prefix_invariance_and_static_sm70_audit(self) -> None:
        if shutil.which("objcopy"):
            with tempfile.TemporaryDirectory() as td:
                ro_p = Path(td) / "ro.bin"
                subprocess.check_call(
                    ["objcopy", "-O", "binary", "-j", ".rodata", str(self.obj_path), str(ro_p)]
                )
                raw = ro_p.read_bytes()
            self.assertGreater(len(raw), PREFIX_212_BYTES)
            self.assertEqual(len(raw) % 256, 0)
            prefix = raw[:PREFIX_212_BYTES]
            self.assertEqual(len(prefix) // 16, PREFIX_212_SLOTS)
            self.assertEqual(hashlib.sha256(prefix).hexdigest(), PREFIX_212_SHA256)

        img = self.kernels["k_gemv_bn8_i8g64_16w_v2_sm70"]
        self.assertGreaterEqual(img.offset, PREFIX_212_BYTES)
        self.assertEqual(img.offset % 256, 0)

        slots = len(img.code) // 16
        self.assertLess(slots, 768, f"slots={slots} exceeds 768-slot 12 KiB L0I$ cliff")

        insns = list(codec.instructions(img.code, base=0, arch="SM70"))
        self.assertEqual(len(insns), slots)
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=0), img.code)

        self.assertNotIn("STL", text)
        self.assertNotIn("LDL", text)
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
                self.assertLess(off, SMEM_BYTES)
        self.assertLessEqual(max_r, 61, f"MaxR=R{max_r} exceeds R61 (regs=64 GV100 limit)")

        # Regression guard: cached B must live in [0x47F0..0x47FC] (disjoint from both
        # K-loop X [0x0000..0x3FFF] and epilogue accumulator staging [0x0000..0x47EF]).
        epilogue_end = 15 * 1152 + 7 * 144 + 128
        self.assertEqual(epilogue_end, 0x47F0)
        self.assertIn("STS [RZ+0x47f0], R14", text)
        self.assertIn("LDS R24, [RZ+0x47f0]", text)
        self.assertNotIn("0x4000", text)

        fs = hazards.audit(insns)
        self.assertEqual(fs, [], f"unexpected hazards/warnings/notes in 16w_v2: {fs}")

    def test_02_real_gdn_out_att_o_shape_k3072_and_all_b(self) -> None:
        # Real gdn_out / att_o K=3072 (n_pair=6) across B=1,2,4,5,7,8,12->8 and v1/v2
        for idx, (bv, v2f, flag) in enumerate(
            [
                (1, True, 2),
                (2, False, 2),
                (4, True, 2),
                (5, True, 0),
                (7, False, 1),
                (8, True, 2),
                (12, True, 2),
            ]
        ):
            with self.subTest(B=bv, v2=v2f, flag=flag):
                self._compare_v2_vs_legacy(
                    m=64,
                    k=3072,
                    b=bv,
                    out_flag=flag,
                    v2_format=v2f,
                    cta_xs=[0, 1],
                    base_va=0x2_0000_0000 + idx * 0x0200_0000,
                    seed=100 + idx,
                )

    def test_03_even_and_odd_n_pair_and_k0_edges(self) -> None:
        # Exhaustive odd & even n_pair: 0 (K=0), 1 (K=512), 2 (K=1024), 3 (K=1536), 5 (K=2560)
        for idx, (k, bv) in enumerate([(0, 1), (512, 1), (512, 8), (1024, 3), (1536, 5), (2560, 7)]):
            with self.subTest(K=k, B=bv):
                self._compare_v2_vs_legacy(
                    m=32, k=k, b=bv, out_flag=2, v2_format=bool(idx & 1), seed=200 + idx
                )

    def test_04_b0_state_imm_padded_stride_m_edge_and_adversarial(self) -> None:
        # B=0 early exit
        self._compare_v2_vs_legacy(m=32, k=1024, b=0, out_flag=2, seed=301)
        # state_va=0 (B_imm=4), padded out_stride=48, non-multiple-of-32 M=40 (OOB row guard!)
        self._compare_v2_vs_legacy(
            m=40, k=1536, b=4, out_flag=0, out_stride=48, use_state_va=False,
            cta_xs=[0, 1, 2], seed=302,
        )
        # Tiny subnormal-saving v2 scale + adversarial zeros, negative, large
        self._compare_v2_vs_legacy(
            m=32, k=1024, b=4, out_flag=2, v2_format=True, tiny_scale=True, seed=303
        )
        for adv in ("zeros", "negative", "large"):
            with self.subTest(mode=adv):
                self._compare_v2_vs_legacy(
                    m=32, k=1536, b=5, out_flag=2, v2_format=True, mode=adv, seed=310
                )

    def test_05_host_emit_bn8_gemm_wiring(self) -> None:
        src = ENGINE_ASM.read_text(encoding="utf-8")
        self.assertIn("extern k_gemv_bn8_i8g64_16w_v2_sm70", src)
        self.assertIn("lea     rbx, [rel k_gemv_bn8_i8g64_16w_v2_sm70]", src)
        self.assertIn("%ifdef I8G64_16W_LEGACY", src)


if __name__ == "__main__":
    unittest.main()
