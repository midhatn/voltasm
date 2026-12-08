#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU regression tests for Diamond v3 hybrid INT3 g=128 + INT4 g=64 (SM70).

Covers:
  1. Static binary audit & prefix invariance of all 5 appended SM70 kernels:
     - First 1,547,776 B (183 prior kernels / 96,736 slots) byte-identical
     - 188 total kernels, 98,448 slots (1,575,168 B), all 5 strictly at tail
     - Exact maxR bounds, 0 hazards.audit errors/warnings, 128-bit round-trip
     - 0 rd_bar/wr_bar arm-window (<2c) hits, 0 MUFU (XU) instructions
  2. Full emu_sm70 (check_scoreboard=True) bit-exact execution of all 5 kernels:
     - k_dq_i3g128_f16_sm70 (all 8 codes, zeros, extremes, g=128 split,
       subnormal 0x001F scale, multi-tile M=64 K=512, >4 GiB VA, OOB exit)
     - k_gemv_bn8_hmma_i3g128_sm70 (B=1/3/8, out_flag=0 F32 & 2 F16,
       split_k=1 & 2, M_active truncation, subnormal scale, >4 GiB VA)
     - k_gemv_bn16_hmma_i3g128_sm70 (B=9/16, K=512 DB, F32 & F16, M_active, subnormal)
     - k_gemv_bn32_hmma_i3g128_sm70 (B=17/24 Sarathi, K=512 reload, F32 & F16, subnormal)
     - k_embed_i4g64_batch_q38 (B=2, all 16 codes, 4 g=64 groups, subnormal 0x001F,
       >4 GiB VA, sb_blk=0 & 4, state_va fields written only by CTA(0,0) tid 0)
  3. Native x86-64 static ELF tests linking build/safetensors_vfp6.o (zero libc):
     - diamond-vfp6-v3 metadata with scale_shift=128.0 (v2 i8g64) & 1.0/omitted (v1)
     - Fail-closed rejection: ob=1 without 128.0 (err=3), cross-shard v3/v2 & v3/v1 (err=1)
     - TP=2 (n_ranks=2) pre-packed .i3g128 (3200 B) across ALL 5 sharding modes:
       SH_ROW_HALF, SH_COL_HALF, SH_ROW_VPERM, SH_COL_VPERM, SH_QKV_VPERM + attn_output
     - .i4g64 (4352 B) token_embd in both VRAM (SH_FULL) and --embed-host (shared VA)
     - Fail-closed rejection on bad shape[2], bad ndim (1/2), bad dtype (I8)
     - End-to-end native-uploaded .i3g128 & .i4g64 bytes fed straight into emu_sm70
  4. Offline packer tool (tools/pack_diamond_v3_gsq.py):
     - Subprocess --self-test with -W error
     - Mini multi-shard s2b splice (U8 + I32 packed 3-bit, dangling 15 mtp.* index keys,
       skipped visual.* & *.weight_shape, subnormal BF16 scale, donor VFP6 & I8G64 copy,
       ATTRIBUTION_NOTICE.txt) -> native loader -> emu_sm70 round-trip
     - Fail-closed NaN/Inf/overflow scale & non-I8G64 lm_head rejection
  5. Host runtime dispatch wiring checks (all 5 embed sites incl. batched DFlash2, DQ, bn8/16/32, lm_head guard).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "toolchain"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402
import pack_diamond_v3_gsq as p3  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ST_OBJ_PATH = REPO_ROOT / "build" / "safetensors_vfp6.o"

IS_LINUX_X64 = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64")
HAS_BUILD_TOOLS = shutil.which("nasm") is not None and shutil.which("ld") is not None

PRIOR_PREFIX_BYTES = 1_547_776
PRIOR_PREFIX_SHA256 = "ac4a4f8efadefc7b68be81a2da6d56b30efdecba50dca0eb5f5a90104a0b867e"
EXPECTED_TAIL_BYTES = 27_392
EXPECTED_TAIL_SHA256 = "1918237349efb9d9220751efc4371fa0a70492b6e0b79976050bf25d821f85e8"
EXPECTED_TOTAL_KERNELS = 188
EXPECTED_TOTAL_SLOTS = 98_448
EXPECTED_TOTAL_BYTES = EXPECTED_TOTAL_SLOTS * 16

SUBNORMAL_SCALE_F32 = 1.8253922462463379e-06
SUBNORMAL_SCALE_U16 = 0x001F  # exact IEEE-754 binary16 subnormal (31 * 2^-24)

NEW_V3_KERNELS: dict[str, int] = {
    # name -> max allowed register index (strictly < declared regs)
    "k_dq_i3g128_f16_sm70": 63,
    "k_gemv_bn8_hmma_i3g128_sm70": 59,
    "k_gemv_bn16_hmma_i3g128_sm70": 60,
    "k_gemv_bn32_hmma_i3g128_sm70": 77,
    "k_embed_i4g64_batch_q38": 39,
}


def _load_image_and_map() -> tuple[images.Image, dict[str, tuple[int, bytes]]]:
    if not OBJ_PATH.is_file():
        raise unittest.SkipTest(f"missing {OBJ_PATH}; run `make all` first")
    img = images.read_image(OBJ_PATH)
    out: dict[str, tuple[int, bytes]] = {}
    for idx, (off, name) in enumerate(img.entries):
        end = img.entries[idx + 1][0] if idx + 1 < len(img.entries) else len(img.data)
        out[name] = (off, img.data[off:end])
    return img, out


def _cbuf_set_u64(cbuf: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cbuf.write_u32(off, val & 0xFFFFFFFF)
    cbuf.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


def _f16_bits(val: float) -> int:
    return p3.f32_to_f16_bits_strict(val)


def _f16_val(bits: int) -> float:
    return p3.f16_bits_to_f32(bits)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _make_i3_rows(m: int, k: int, seed: int = 7) -> list[list[int]]:
    rows: list[list[int]] = []
    for r in range(m):
        if r == 0:
            row = [c & 7 for c in range(k)]  # exhaustive 0..7 in every 8-col window
        elif r == 1:
            row = [4] * k                    # exact zero (q - 4 == 0)
        elif r == 2:
            row = [0 if (c & 1) == 0 else 7 for c in range(k)]  # extremes -4 / +3
        else:
            row = [(r * 13 + c * 5 + (c // 32) * 3 + seed) & 7 for c in range(k)]
        rows.append(row)
    return rows


def _make_i3_scales(m: int, k: int, subnormal: bool = False) -> list[list[int]]:
    n_grp = k // 128
    if subnormal:
        return [
            [SUBNORMAL_SCALE_U16 if (r + g) % 2 == 0 else (SUBNORMAL_SCALE_U16 + 7) for g in range(n_grp)]
            for r in range(m)
        ]
    # Distinct scales per row AND per g=128 group to catch any grp/sub indexing bug.
    out: list[list[int]] = []
    for r in range(m):
        sr = []
        for g in range(n_grp):
            val = (0.0625 + 0.03125 * ((r * 3 + g * 5) % 9)) * (1.0 if g % 2 == 0 else 1.5)
            sr.append(_f16_bits(val))
        out.append(sr)
    return out


def _make_x_f16(b: int, k: int, scale: float = 0.125) -> list[list[int]]:
    rows: list[list[int]] = []
    for bi in range(b):
        rows.append([_f16_bits((((bi * 19 + c * 7 + 3) % 13) - 6) * scale) for c in range(k)])
    return rows


def _ref_i3_f16_matrix(q_rows: list[list[int]], sc_rows: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for qr, sr in zip(q_rows, sc_rows):
        out.append([p3.ref_unpack_i3_f16_bits(qr[c], sr[c >> 7]) for c in range(len(qr))])
    return out


def _ref_matmul_f32(x_bits: list[list[int]], w_bits: list[list[int]]) -> list[list[float]]:
    wf = [[_f16_val(h) for h in wr] for wr in w_bits]
    res: list[list[float]] = []
    for xb in x_bits:
        xf = [_f16_val(h) for h in xb]
        res.append([sum(a * b for a, b in zip(xf, wr)) for wr in wf])
    return res


def _check_cumulative_bar_stall_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    hits: list[tuple[int, str, int, int]] = []
    n = len(blob) // 16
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


def _write_safetensors(
    path: Path,
    tensors: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    hdr: dict[str, object] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    body = bytearray()
    for name, dtype, shape, data in tensors:
        start = len(body)
        body.extend(data)
        hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


class TestDiamondV3StaticAndEmu(unittest.TestCase):
    """Static binary checks and emu_sm70 execution oracle for all 5 Diamond v3 SM70 kernels."""

    img: images.Image
    kmap: dict[str, tuple[int, bytes]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.img, cls.kmap = _load_image_and_map()

    def _run_kernel(
        self,
        name: str,
        gmem: emu_sm70.GlobalMemory,
        cbuf: emu_sm70.ConstantMemory,
        block: tuple[int, int, int],
        ctaid: tuple[int, int, int] = (0, 0, 0),
        smem_size: int = 0x4000,
    ) -> None:
        off, chunk = self.kmap[name]
        emu = emu_sm70.Sm70Emulator(
            chunk, base_pc=off, gmem=gmem, cbuf=cbuf, check_scoreboard=True
        )
        emu.run_cta(block=block, ctaid=ctaid, smem=emu_sm70.SharedMemory(max(smem_size, 0x400)))

    def test_01_static_table_prefix_invariance_and_hazards(self) -> None:
        self.assertGreaterEqual(len(self.img.entries), EXPECTED_TOTAL_KERNELS)
        self.assertGreaterEqual(len(self.img.data), EXPECTED_TOTAL_BYTES)
        prefix_sha = hashlib.sha256(self.img.data[:PRIOR_PREFIX_BYTES]).hexdigest()
        self.assertEqual(prefix_sha, PRIOR_PREFIX_SHA256, "existing 183 kernels modified!")
        tail_sha = hashlib.sha256(
            self.img.data[PRIOR_PREFIX_BYTES : PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES]
        ).hexdigest()
        self.assertEqual(tail_sha, EXPECTED_TAIL_SHA256, "Diamond v3 5-kernel tail changed!")

        for name, max_allowed_r in NEW_V3_KERNELS.items():
            self.assertIn(name, self.kmap)
            off, chunk = self.kmap[name]
            self.assertGreaterEqual(off, PRIOR_PREFIX_BYTES, f"{name} not appended at tail")
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
            self.assertLessEqual(max_r, max_allowed_r, f"{name}: maxR {max_r} > {max_allowed_r}")
            findings = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
            self.assertEqual(findings, [], f"{name}: hazards {findings}")
            dis = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk, f"{name}: round-trip")
            self.assertEqual(_check_cumulative_bar_stall_lt2(chunk), [], f"{name}: <2c bar arm")
            # Zero XU (MUFU) inside unpack/K-loop (shared split_k prologue may emit 1 MUFU.RCP).
            mufu_lines = [ln for ln in dis.splitlines() if "MUFU" in ln]
            if name in ("k_dq_i3g128_f16_sm70", "k_embed_i4g64_batch_q38"):
                self.assertEqual(mufu_lines, [], f"{name}: unexpected MUFU {mufu_lines}")
            else:
                self.assertLessEqual(len(mufu_lines), 1, f"{name}: >1 MUFU {mufu_lines}")
                after_bias = dis.split("0x64006400", 1)[1]
                self.assertNotIn("MUFU", after_bias, f"{name}: MUFU in hot K-loop/unpack")
            self.assertNotIn("HMUL2.FTZ", dis, f"{name}: HMUL2 must be non-FTZ for subnormals")

    def test_02_k_dq_i3g128_f16_all_codes_subnormal_groups_high_va(self) -> None:
        # Multi-tile M=64, K=512 (2 x 2 tiles) at >4 GiB VAs + distinct g=128 scales
        m, k = 64, 512
        q_rows = _make_i3_rows(m, k, seed=11)
        sc_norm = _make_i3_scales(m, k, subnormal=False)
        # Inject real GSQ minimum subnormal 0x001F in tile (1, 1) row 32 (all 8 codes via override)
        q_rows[32][256:264] = [0, 1, 2, 3, 4, 5, 6, 7]
        sc_norm[32][2] = SUBNORMAL_SCALE_U16
        sc_norm[32][3] = SUBNORMAL_SCALE_U16 + 3
        w_bytes = p3.pack_i3g128_rd32_matrix(q_rows, sc_norm, m, k)

        out_va = 0x1_2000_0000
        src_va = 0x1_3000_0000
        g = emu_sm70.GlobalMemory()
        g.map_region(out_va, bytearray(m * k * 2))
        g.map_region(src_va, bytearray(w_bytes))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, out_va)
        _cbuf_set_u64(cb, 0x168, src_va)
        cb.write_u32(0x170, k // 256)  # n_sb = 2
        cb.write_u32(0x174, m // 32)   # M_tiles = 2

        # Run tile (0, 0) and tile (1, 1) + out-of-bounds CTA (2, 0) early exit
        for bm, sb in ((0, 0), (1, 1)):
            self._run_kernel("k_dq_i3g128_f16_sm70", g, cb, (256, 1, 1), ctaid=(bm, sb, 0))
        self._run_kernel("k_dq_i3g128_f16_sm70", g, cb, (256, 1, 1), ctaid=(2, 0, 0))

        got = struct.unpack(f"<{m * k}H", g.read_bytes(out_va, m * k * 2))
        ref = _ref_i3_f16_matrix(q_rows, sc_norm)
        for bm, sb in ((0, 0), (1, 1)):
            for r in range(bm * 32, (bm + 1) * 32):
                for c in range(sb * 256, (sb + 1) * 256):
                    self.assertEqual(
                        got[r * k + c], ref[r][c], f"mismatch at ({r},{c})"
                    )
        # Untouched tiles remain zero
        self.assertEqual(got[0 * k + 256], 0)
        self.assertEqual(got[32 * k + 0], 0)
        # Verify q=4 -> exact +0.0h on row 1 and subnormal tile row 32
        self.assertTrue(all(got[1 * k + c] == 0x0000 for c in range(256)))
        self.assertEqual(got[32 * k + 260], 0x0000)
        self.assertNotEqual(got[32 * k + 256], 0x0000)  # subnormal -4 * 0x001F NOT flushed!

    def _run_gemv(
        self,
        kname: str,
        smem_size: int,
        q_rows: list[list[int]],
        sc_rows: list[list[int]],
        x_bits: list[list[int]],
        *,
        out_flag: int = 0,
        split_k: int = 1,
        m_active: int | None = None,
        base_va: int = 0x1000_0000,
    ) -> list[list[float]]:
        m = len(q_rows)
        k = len(q_rows[0])
        b = len(x_bits)
        ma = m if m_active is None else m_active
        w_bytes = p3.pack_i3g128_rd32_matrix(q_rows, sc_rows, m, k)
        x_raw = b"".join(struct.pack(f"<{k}H", *row) for row in x_bits)
        elem_b = 2 if out_flag == 2 else 4
        out_va = base_va
        w_va = base_va + 0x0100_0000
        x_va = base_va + 0x0200_0000
        g = emu_sm70.GlobalMemory()
        n_slices = split_k if split_k > 1 else 1
        g.map_region(out_va, bytearray(n_slices * b * m * elem_b))
        g.map_region(w_va, bytearray(w_bytes))
        g.map_region(x_va, bytearray(x_raw))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, out_va)
        _cbuf_set_u64(cb, 0x168, w_va)
        _cbuf_set_u64(cb, 0x170, x_va)
        _cbuf_set_u64(cb, 0x178, 0)  # state_va = 0 -> B_imm
        cb.write_u32(0x180, m)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, m)
        cb.write_u32(0x18C, out_flag)
        cb.write_u32(0x190, split_k)
        cb.write_u32(0x194, ma)
        cb.write_u32(0x198, b)
        for sk_id in range(split_k):
            self._run_kernel(
                kname, g, cb, (256, 1, 1), ctaid=(0, sk_id, 0), smem_size=smem_size
            )
        raw_out = g.read_bytes(out_va, n_slices * b * m * elem_b)
        fmt = f"<{n_slices * b * m}e" if out_flag == 2 else f"<{n_slices * b * m}f"
        flat = struct.unpack(fmt, raw_out)
        if n_slices == 1:
            return [list(flat[bi * m : (bi + 1) * m]) for bi in range(b)]
        # split_k > 1 writes [split_k, B, M] FP32 partial slices reduced by host k-reduce kernel
        acc = [[0.0] * m for _ in range(b)]
        stride_s = b * m
        for s in range(n_slices):
            for bi in range(b):
                base_i = s * stride_s + bi * m
                for r in range(m):
                    acc[bi][r] += flat[base_i + r]
        return acc

    def test_03_k_gemv_bn8_hmma_i3g128_b1_b3_b8_f32_f16_splitk_high_va(self) -> None:
        m, k = 32, 512
        q_rows = _make_i3_rows(m, k, seed=19)
        sc_rows = _make_i3_scales(m, k, subnormal=False)
        w_ref = _ref_i3_f16_matrix(q_rows, sc_rows)

        # B=1 F32 at >4 GiB VA
        x1 = _make_x_f16(1, k, scale=0.0625)
        y1 = self._run_gemv(
            "k_gemv_bn8_hmma_i3g128_sm70", 0x2400, q_rows, sc_rows, x1, base_va=0x1_1000_0000
        )
        r1 = _ref_matmul_f32(x1, w_ref)
        for r in range(m):
            self.assertAlmostEqual(y1[0][r], r1[0][r], delta=2e-3)

        # B=3 F16 write (out_flag=2) + M_active=19 truncation
        x3 = _make_x_f16(3, k, scale=0.0625)
        y3_f16 = self._run_gemv(
            "k_gemv_bn8_hmma_i3g128_sm70", 0x2400, q_rows, sc_rows, x3, out_flag=2, m_active=19
        )
        r3 = _ref_matmul_f32(x3, w_ref)
        for bi in range(3):
            for r in range(19):
                self.assertAlmostEqual(y3_f16[bi][r], r3[bi][r], delta=max(0.02, abs(r3[bi][r]) * 0.01))
            for r in range(19, m):
                self.assertEqual(y3_f16[bi][r], 0.0)

        # B=8 F32: split_k=1 vs split_k=2 parity
        x8 = _make_x_f16(8, k, scale=0.0625)
        y8_sk1 = self._run_gemv("k_gemv_bn8_hmma_i3g128_sm70", 0x2400, q_rows, sc_rows, x8, split_k=1)
        y8_sk2 = self._run_gemv("k_gemv_bn8_hmma_i3g128_sm70", 0x2400, q_rows, sc_rows, x8, split_k=2)
        r8 = _ref_matmul_f32(x8, w_ref)
        for bi in range(8):
            for r in range(m):
                self.assertAlmostEqual(y8_sk1[bi][r], r8[bi][r], delta=2e-3)
                self.assertAlmostEqual(y8_sk2[bi][r], r8[bi][r], delta=2e-3)

        # Subnormal scale 0x001F exactness (K=256)
        qs = _make_i3_rows(m, 256, seed=3)
        ss = _make_i3_scales(m, 256, subnormal=True)
        xs = _make_x_f16(1, 256, scale=0.5)
        ys = self._run_gemv("k_gemv_bn8_hmma_i3g128_sm70", 0x2400, qs, ss, xs)
        rs = _ref_matmul_f32(xs, _ref_i3_f16_matrix(qs, ss))
        for r in range(m):
            self.assertAlmostEqual(ys[0][r], rs[0][r], delta=1e-7)
        self.assertTrue(any(abs(v) > 1e-5 for v in ys[0]))

    def test_04_k_gemv_bn16_hmma_i3g128_b9_b16_subnormal_and_mactive(self) -> None:
        m, k = 32, 512
        q_rows = _make_i3_rows(m, k, seed=29)
        sc_rows = _make_i3_scales(m, k, subnormal=False)
        w_ref = _ref_i3_f16_matrix(q_rows, sc_rows)

        # B=9 F16 write + M_active=21 (exercises g0+g1 partial batch + DB K-loop flip)
        x9 = _make_x_f16(9, k, scale=0.0625)
        y9 = self._run_gemv(
            "k_gemv_bn16_hmma_i3g128_sm70", 0x4000, q_rows, sc_rows, x9, out_flag=2, m_active=21
        )
        r9 = _ref_matmul_f32(x9, w_ref)
        for bi in range(9):
            for r in range(21):
                self.assertAlmostEqual(y9[bi][r], r9[bi][r], delta=max(0.02, abs(r9[bi][r]) * 0.01))
            for r in range(21, m):
                self.assertEqual(y9[bi][r], 0.0)

        # B=16 F32 full tile with subnormal scale (K=256 for speed)
        qs = _make_i3_rows(m, 256, seed=31)
        ss = _make_i3_scales(m, 256, subnormal=True)
        x16 = _make_x_f16(16, 256, scale=0.5)
        y16 = self._run_gemv("k_gemv_bn16_hmma_i3g128_sm70", 0x4000, qs, ss, x16)
        r16 = _ref_matmul_f32(x16, _ref_i3_f16_matrix(qs, ss))
        for bi in (0, 7, 8, 15):
            for r in range(m):
                self.assertAlmostEqual(y16[bi][r], r16[bi][r], delta=1e-7)

    def test_05_k_gemv_bn32_hmma_i3g128_b17_b24_sarathi(self) -> None:
        m, k = 32, 512
        q_rows = _make_i3_rows(m, k, seed=41)
        sc_rows = _make_i3_scales(m, k, subnormal=False)
        w_ref = _ref_i3_f16_matrix(q_rows, sc_rows)

        # B=17 F32 across K=512 (2 SBs -> exercises inter-SB S_BAR_SYNC reload + g2 partial)
        x17 = _make_x_f16(17, k, scale=0.0625)
        y17 = self._run_gemv("k_gemv_bn32_hmma_i3g128_sm70", 0x4000, q_rows, sc_rows, x17)
        r17 = _ref_matmul_f32(x17, w_ref)
        for bi in (0, 8, 15, 16):
            for r in range(m):
                self.assertAlmostEqual(y17[bi][r], r17[bi][r], delta=2e-3)

        # B=24 F16 (out_flag=2) at K=256 (Sarathi mixed batch)
        q256 = [row[:256] for row in q_rows]
        s256 = [row[:2] for row in sc_rows]
        x24 = _make_x_f16(24, 256, scale=0.0625)
        y24 = self._run_gemv(
            "k_gemv_bn32_hmma_i3g128_sm70", 0x4000, q256, s256, x24, out_flag=2
        )
        r24 = _ref_matmul_f32(x24, _ref_i3_f16_matrix(q256, s256))
        for bi in (0, 11, 17, 23):
            for r in range(m):
                self.assertAlmostEqual(y24[bi][r], r24[bi][r], delta=max(0.02, abs(r24[bi][r]) * 0.01))

    def test_06_k_embed_i4g64_batch_all_16_codes_subnormal_state_and_high_va(self) -> None:
        m, k = 64, 5120  # 2 tile rows x 20 SBs
        q_rows = [[(r * 7 + c * 3 + (c // 64)) & 15 for c in range(k)] for r in range(m)]
        # Exhaustive 0..15 across all 4 g=64 groups on tok 5 and tok 37 (second tile row mt=1!)
        q_rows[5][:256] = [c & 15 for c in range(256)]
        q_rows[37][4096:4352] = [(15 - c) & 15 for c in range(256)]
        sc_rows = [
            [
                SUBNORMAL_SCALE_U16 if (g % 4 == 0 and r in (5, 37))
                else _f16_bits(0.03125 * (1 + ((r + g * 3) % 7)))
                for g in range(k // 64)
            ]
            for r in range(m)
        ]
        emb_bytes = p3.pack_i4g64_rd32_matrix(q_rows, sc_rows, m, k)

        base = 0x1_4000_0000
        out_va = base
        emb_va = base + 0x0010_0000
        tok_va = base + 0x0100_0000
        st_va = base + 0x0101_0000
        g = emu_sm70.GlobalMemory()
        g.map_region(out_va, bytearray(2 * k * 4))
        g.map_region(emb_va, bytearray(emb_bytes))
        g.map_region(tok_va, bytearray(struct.pack("<2I", 5, 37)))
        g.map_region(st_va, bytearray(128))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, out_va)
        _cbuf_set_u64(cb, 0x168, emb_va)
        _cbuf_set_u64(cb, 0x170, tok_va)
        _cbuf_set_u64(cb, 0x178, st_va)
        cb.write_u32(0x180, 2)       # B
        cb.write_u32(0x184, 1234)    # start_pos
        cb.write_u32(0x188, 77)      # call_seq
        cb.write_u32(0x18C, 1)       # conv_parity
        cb.write_u32(0x190, 99)      # ce_call_seq

        # First run non-(0,0) CTA (4, 1) -> must NOT overwrite state_va!
        self._run_kernel("k_embed_i4g64_batch_q38", g, cb, (128, 1, 1), ctaid=(4, 1, 0), smem_size=0x400)
        self.assertEqual(g.read_bytes(st_va, 64), b"\x00" * 64)

        # Now run CTA (0, 0) -> writes tok 5 dims [0..1023] AND state_va fields
        self._run_kernel("k_embed_i4g64_batch_q38", g, cb, (128, 1, 1), ctaid=(0, 0, 0), smem_size=0x400)
        st = g.read_bytes(st_va, 64)
        self.assertEqual(struct.unpack_from("<I", st, 0)[0], 1234)
        self.assertEqual(struct.unpack_from("<I", st, 16)[0], 2)
        self.assertEqual(struct.unpack_from("<I", st, 20)[0], 77)
        self.assertEqual(struct.unpack_from("<I", st, 24)[0], 1)
        self.assertEqual(struct.unpack_from("<I", st, 60)[0], 99)

        # 0-ULP FP32 exactness on tok 5 [0..1023] and tok 37 [4096..5119]
        got0 = struct.unpack("<1024I", g.read_bytes(out_va, 1024 * 4))
        for c in range(1024):
            exp_h = p3.ref_unpack_i4_f16_bits(q_rows[5][c], sc_rows[5][c >> 6])
            self.assertEqual(got0[c], _f32_bits(_f16_val(exp_h)), f"tok0 dim {c}")
        self.assertEqual(got0[8], 0x00000000)       # q=8 -> +0.0f
        self.assertNotEqual(got0[0], 0x00000000)    # subnormal -8 * 0x001F preserved!

        got1 = struct.unpack("<1024I", g.read_bytes(out_va + (k + 4096) * 4, 1024 * 4))
        for i in range(1024):
            c = 4096 + i
            exp_h = p3.ref_unpack_i4_f16_bits(q_rows[37][c], sc_rows[37][c >> 6])
            self.assertEqual(got1[i], _f32_bits(_f16_val(exp_h)), f"tok1 dim {c}")


V3_LOADER_HARNESS_ASM = r"""bits 64
default rel

extern st_vfp6_load_dir, st_vfp6_upload_tp2, st_vfp6_close, st_vfp6_shard_count
extern st_gpu_embd, st_gpu_layers
extern g_vfp6_v3, g_vfp6_i8g64_v2, g_vfp6_i8g64_offset_bin, g_vfp6_meta_err

global _start, gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host

section .bss
g_embed_host:   resd 1
alignb 8
; res_buf: 12 x i32 = 48 B:
;  [0]=rc_load [1]=v3 [2]=v2 [3]=offbin [4]=meta_err [5]=rc_up
;  [6]=v3_after_close [7]=v2_after_close [8]=shards_after_close
;  [9]=embd_qtype_r0 [10]=embd_shared_va [11]=slot_qtype_r0
res_buf:        resd 12
dump_buf_len:   resq 1

section .text
gpu_set_active:
    xor     eax, eax
    ret

gpu_alloc:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9                  ; sys_mmap
    syscall
    cmp     rax, -4096
    jae     .ga_fail
    ret
.ga_fail:
    xor     eax, eax
    ret

gpu_dma_copy:
    mov     rcx, rdx
    cld
    rep     movsb
    xor     eax, eax
    ret

; write_file(path [rdi], ptr [rsi], len [rdx])
write_file:
    push    rbp
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     esi, 0x241              ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 0644o
    mov     eax, 2
    syscall
    test    rax, rax
    js      .wf_done
    mov     rbp, rax
    mov     rdi, rbp
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, 1
    syscall
    mov     rdi, rbp
    mov     eax, 3
    syscall
.wf_done:
    pop     r13
    pop     r12
    pop     rbp
    ret

; parse_u32(str [rdi]) -> eax
parse_u32:
    xor     eax, eax
.pu_lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pu_ret
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .pu_lp
.pu_ret:
    ret

; argv[1] = model_path
; argv[2] = mode: '0' load only, '1' upload tp2 (embed_host=0), '2' upload tp2 (embed_host=1)
; argv[3] = meta_out_bin
; argv[4] = lay (64=embd, 0..63=layer)   [optional]
; argv[5] = slot (0..15)                 [optional]
; argv[6] = dump_nbytes per rank         [optional]
; argv[7] = dump_r0_path                 [optional]
; argv[8] = dump_r1_path                 [optional]
; Mode 'R': argv[4] = second_model_path (reload test, appends second 48 B record)
_start:
    mov     r12, [rsp + 0]          ; argc
    mov     r13, [rsp + 16]         ; argv[1]
    mov     rax, [rsp + 24]         ; argv[2]
    movzx   r14d, byte [rax]        ; mode
    mov     r15, [rsp + 32]         ; argv[3]

    mov     dword [rel g_embed_host], 0
    cmp     r14d, '2'
    jne     .do_load
    mov     dword [rel g_embed_host], 1
.do_load:
    mov     rdi, r13
    call    st_vfp6_load_dir
    mov     [rel res_buf + 0], eax
    mov     ecx, [rel g_vfp6_v3]
    mov     [rel res_buf + 4], ecx
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 8], ecx
    mov     ecx, [rel g_vfp6_i8g64_offset_bin]
    mov     [rel res_buf + 12], ecx
    mov     ecx, [rel g_vfp6_meta_err]
    mov     [rel res_buf + 16], ecx
    mov     dword [rel res_buf + 20], 0
    mov     dword [rel res_buf + 36], 0
    mov     dword [rel res_buf + 40], 0
    mov     dword [rel res_buf + 44], 0
    test    eax, eax
    js      .after_up
    cmp     r14d, '0'
    je      .after_up
    cmp     r14d, 'R'
    je      .after_up

    mov     edi, 2                  ; n_ranks = 2 (full TP=2!)
    call    st_vfp6_upload_tp2
    mov     [rel res_buf + 20], eax
    mov     ecx, [rel st_gpu_embd + 8]
    mov     [rel res_buf + 36], ecx
    mov     rax, [rel st_gpu_embd + 0]
    test    rax, rax
    jz      .chk_dump
    cmp     rax, [rel st_gpu_embd + 16]
    jne     .chk_dump
    mov     dword [rel res_buf + 40], 1

.chk_dump:
    cmp     r12, 9
    jb      .after_up
    mov     rdi, [rsp + 40]         ; lay
    call    parse_u32
    mov     ebx, eax
    mov     rdi, [rsp + 48]         ; slot
    call    parse_u32
    mov     ebp, eax
    mov     rdi, [rsp + 56]         ; dump_nbytes
    call    parse_u32
    mov     [rel dump_buf_len], rax

    cmp     ebx, 64
    je      .dump_embd
    ; layer slot address: rank * (64*256) + lay * 256 + slot * 16
    shl     ebx, 8
    shl     ebp, 4
    add     ebx, ebp
    lea     r8, [rel st_gpu_layers]
    add     r8, rbx                 ; rank 0 GSLOT*
    lea     r9, [r8 + 16384]        ; rank 1 GSLOT*
    jmp     .dump_both
.dump_embd:
    lea     r8, [rel st_gpu_embd]
    lea     r9, [r8 + 16]
.dump_both:
    mov     eax, [r8 + 8]
    mov     [rel res_buf + 44], eax
    mov     rsi, [r8 + 0]
    test    rsi, rsi
    jz      .dump_r1
    push    r9
    mov     rdi, [rsp + 72]         ; argv[7] (+8 for push)
    mov     rdx, [rel dump_buf_len]
    call    write_file
    pop     r9
.dump_r1:
    mov     rsi, [r9 + 0]
    test    rsi, rsi
    jz      .after_up
    mov     rdi, [rsp + 72]         ; argv[8]
    mov     rdx, [rel dump_buf_len]
    call    write_file

.after_up:
    call    st_vfp6_close
    mov     ecx, [rel g_vfp6_v3]
    mov     [rel res_buf + 24], ecx
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 28], ecx
    call    st_vfp6_shard_count
    mov     [rel res_buf + 32], eax

    mov     rdi, r15
    mov     esi, 0x241
    mov     edx, 0644o
    mov     eax, 2
    syscall
    test    rax, rax
    js      .fail
    mov     rbp, rax
    mov     rdi, rbp
    lea     rsi, [rel res_buf]
    mov     edx, 48
    mov     eax, 1
    syscall

    cmp     r14d, 'R'
    jne     .close_out
    cmp     r12, 5
    jb      .close_out
    mov     rdi, [rsp + 40]
    call    st_vfp6_load_dir
    mov     [rel res_buf + 0], eax
    mov     ecx, [rel g_vfp6_v3]
    mov     [rel res_buf + 4], ecx
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 8], ecx
    mov     ecx, [rel g_vfp6_i8g64_offset_bin]
    mov     [rel res_buf + 12], ecx
    mov     ecx, [rel g_vfp6_meta_err]
    mov     [rel res_buf + 16], ecx
    call    st_vfp6_close
    mov     ecx, [rel g_vfp6_v3]
    mov     [rel res_buf + 24], ecx
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 28], ecx
    call    st_vfp6_shard_count
    mov     [rel res_buf + 32], eax
    mov     rdi, rbp
    lea     rsi, [rel res_buf]
    mov     edx, 48
    mov     eax, 1
    syscall

.close_out:
    mov     rdi, rbp
    mov     eax, 3
    syscall
    xor     edi, edi
    mov     eax, 231
    syscall
.fail:
    mov     edi, 1
    mov     eax, 231
    syscall
"""


@unittest.skipUnless(
    IS_LINUX_X64 and HAS_BUILD_TOOLS,
    "native x86-64 static ELF tests require Linux x86_64 + nasm + ld",
)
class TestDiamondV3LoaderPackerAndWiring(unittest.TestCase):
    """Native safetensors_vfp6.o TP=2 loader, offline packer, and host wiring tests."""

    _tmp: tempfile.TemporaryDirectory[str]
    harness: Path
    kmap: dict[str, tuple[int, bytes]]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="dia_v3_test_")
        cls.addClassCleanup(cls._tmp.cleanup)
        td = Path(cls._tmp.name)
        st_obj = ST_OBJ_PATH
        if not st_obj.is_file():
            st_obj = td / "safetensors_vfp6.o"
            subprocess.check_call(
                [
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{REPO_ROOT / 'engine' / 'qwen38'}",
                    "-o", str(st_obj),
                    str(REPO_ROOT / "engine" / "qwen38" / "safetensors_vfp6.asm"),
                ]
            )
        h_asm = td / "harness_v3.asm"
        h_obj = td / "harness_v3.o"
        h_asm.write_text(V3_LOADER_HARNESS_ASM, encoding="utf-8")
        subprocess.check_call(["nasm", "-Werror", "-f", "elf64", "-o", str(h_obj), str(h_asm)])
        cls.harness = td / "harness_v3"
        subprocess.check_call(
            [
                "ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack",
                "-o", str(cls.harness), str(h_obj), str(st_obj),
            ]
        )
        _, cls.kmap = _load_image_and_map()

    def _run_harness(
        self,
        model_path: Path,
        mode: str = "0",
        extra: list[str] | None = None,
    ) -> list[tuple[int, ...]]:
        td = Path(self._tmp.name)
        out = td / f"meta_{id(model_path)}_{mode}_{len(extra or [])}.bin"
        cmd = [str(self.harness), str(model_path), mode, str(out)]
        if extra:
            cmd.extend(extra)
        subprocess.check_call(cmd)
        raw = out.read_bytes()
        return [struct.unpack_from("<12i", raw, off) for off in range(0, len(raw), 48)]

    def test_07_native_loader_v3_metadata_and_fail_closed(self) -> None:
        td = Path(self._tmp.name)
        dummy = [("output_norm.weight", "F32", [4], b"\x00" * 16)]

        # v3 + scale_shift=128.0 + ob=1 (spliced Diamond v2 I8G64 head)
        p_v3_v2 = td / "v3_s128.safetensors"
        _write_safetensors(
            p_v3_v2, dummy,
            p3.build_v3_metadata("s2b", "i4g64", "i8g64", "128.0", "1"),
        )
        r = self._run_harness(p_v3_v2, "0")[0]
        # (rc_load, v3, v2, offbin, meta_err, v3_after, v2_after, shards_after)
        self.assertEqual((r[0], r[1], r[2], r[3], r[4], r[6], r[7], r[8]), (0, 1, 1, 1, 0, 1, 1, 0))

        # v3 + scale_shift=1.0 (spliced Diamond v1 I8G64 head)
        p_v3_v1 = td / "v3_s1.safetensors"
        _write_safetensors(
            p_v3_v1, dummy,
            p3.build_v3_metadata("s0", "i4g64", "i8g64", "1.0", "0"),
        )
        r = self._run_harness(p_v3_v1, "0")[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[4], r[6], r[7], r[8]), (0, 1, 0, 0, 0, 1, 0, 0))

        # v3 with omitted scale_shift defaults to v1 i8g64 semantics (v3=1, v2=0)
        p_v3_min = td / "v3_min.safetensors"
        _write_safetensors(p_v3_min, dummy, {"format_version": "diamond-vfp6-v3"})
        r = self._run_harness(p_v3_min, "0")[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[4]), (0, 1, 0, 0, 0))

        # Reload v1 after v3 resets g_vfp6_v3 and g_vfp6_i8g64_v2 cleanly
        p_v1 = td / "v1_plain.safetensors"
        _write_safetensors(p_v1, dummy, {"format_version": "diamond-vfp6-v1"})
        pair = self._run_harness(p_v3_v2, "R", [str(p_v1)])
        self.assertEqual(pair[0][:5], (0, 1, 1, 1, 0))
        self.assertEqual(pair[1][:5], (0, 0, 0, 0, 0))

        # Fail-closed: v3 + ob=1 without scale_shift=128.0 -> meta_err=3
        p_bad_ob = td / "v3_bad_ob.safetensors"
        _write_safetensors(
            p_bad_ob, dummy,
            {"format_version": "diamond-vfp6-v3", "i8g64_scale_shift": "1.0", "i8g64_v2_offset_binary": "1"},
        )
        r = self._run_harness(p_bad_ob, "0")[0]
        self.assertEqual((r[0], r[1], r[2], r[4], r[8]), (-1, 0, 0, 3, 0))

        # Fail-closed: cross-shard v3 vs v2 conflict -> meta_err=1
        d_c1 = td / "conflict_v3_v2"
        d_c1.mkdir()
        _write_safetensors(d_c1 / "a.safetensors", dummy, {"format_version": "diamond-vfp6-v3"})
        _write_safetensors(
            d_c1 / "b.safetensors",
            [("blk.0.attn_norm.weight", "F32", [4], b"\x00" * 16)],
            {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "128.0"},
        )
        (d_c1 / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {
                "output_norm.weight": "a.safetensors",
                "blk.0.attn_norm.weight": "b.safetensors",
            }}),
            encoding="utf-8",
        )
        r = self._run_harness(d_c1, "0")[0]
        self.assertEqual((r[0], r[1], r[4], r[8]), (-1, 0, 1, 0))

        # Fail-closed: cross-shard v3 vs v1 conflict -> meta_err=1
        d_c2 = td / "conflict_v3_v1"
        d_c2.mkdir()
        _write_safetensors(d_c2 / "a.safetensors", dummy, {"format_version": "diamond-vfp6-v3"})
        _write_safetensors(
            d_c2 / "b.safetensors",
            [("blk.0.attn_norm.weight", "F32", [4], b"\x00" * 16)],
            {"format_version": "diamond-vfp6-v1"},
        )
        (d_c2 / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {
                "output_norm.weight": "a.safetensors",
                "blk.0.attn_norm.weight": "b.safetensors",
            }}),
            encoding="utf-8",
        )
        r = self._run_harness(d_c2, "0")[0]
        self.assertEqual((r[0], r[1], r[4], r[8]), (-1, 0, 1, 0))

    def test_08_native_loader_tp2_prepacked_sharding_embed_host_and_emu_e2e(self) -> None:
        td = Path(self._tmp.name)

        def tagged_tiles(n: int, tb: int, tag_base: int) -> list[bytes]:
            return [
                struct.pack("<II", tag_base + i, i) + bytes(((tag_base + i * 17 + j) & 0xFF) for j in range(tb - 8))
                for i in range(n)
            ]

        # Build valid real INT4 g=64 embed [1, 20, 4352] and valid real INT3 g=128 tile
        emb_q = [[(r * 5 + c) & 15 for c in range(5120)] for r in range(32)]
        emb_s = [[SUBNORMAL_SCALE_U16 if g == 0 else _f16_bits(0.125) for g in range(80)] for _ in range(32)]
        emb_blob = p3.pack_i4g64_rd32_matrix(emb_q, emb_s, 32, 5120)

        t_rh = tagged_tiles(4, 3200, 100)    # [2, 2, 3200] SH_ROW_HALF
        t_ch = tagged_tiles(2, 3200, 200)    # [1, 2, 3200] SH_COL_HALF
        t_rv = tagged_tiles(6, 3200, 300)    # [6, 1, 3200] SH_ROW_VPERM
        t_cv = tagged_tiles(6, 3200, 400)    # [1, 6, 3200] SH_COL_VPERM
        t_qv = tagged_tiles(10, 3200, 500)   # [10, 1, 3200] SH_QKV_VPERM
        # Put a real INT3 g=128 tile in attn_output col 0 for end-to-end emu_sm70 check!
        ao_q = _make_i3_rows(32, 256, seed=71)
        ao_s = _make_i3_scales(32, 256, subnormal=False)
        ao_t0 = p3.pack_i3g128_rd32_matrix(ao_q, ao_s, 32, 256)
        ao_t1 = tagged_tiles(1, 3200, 601)[0]

        shard = td / "tp2_prepacked.safetensors"
        _write_safetensors(
            shard,
            [
                ("token_embd.weight.i4g64", "U8", [1, 20, 4352], emb_blob),
                ("blk.0.ffn_gate.weight.i3g128", "U8", [2, 2, 3200], b"".join(t_rh)),
                ("blk.0.ffn_down.weight.i3g128", "U8", [1, 2, 3200], b"".join(t_ch)),
                ("blk.0.attn_gate.weight.i3g128", "U8", [6, 1, 3200], b"".join(t_rv)),
                ("blk.0.ssm_out.weight.i3g128", "U8", [1, 6, 3200], b"".join(t_cv)),
                ("blk.0.attn_qkv.weight.i3g128", "U8", [10, 1, 3200], b"".join(t_qv)),
                ("blk.3.attn_output.weight.i3g128", "U8", [1, 2, 3200], ao_t0 + ao_t1),
            ],
            p3.build_v3_metadata("s0", "i4g64", "i8g64", "128.0", "1"),
        )

        # (a) token_embd.weight.i4g64 in VRAM (SH_FULL: replicated, distinct VA) & --embed-host (shared VA)
        er0, er1 = td / "emb_r0.bin", td / "emb_r1.bin"
        rv = self._run_harness(shard, "1", ["64", "0", str(len(emb_blob)), str(er0), str(er1)])[0]
        self.assertEqual((rv[0], rv[1], rv[9], rv[10]), (0, 1, 125, 0))
        self.assertEqual(er0.read_bytes(), emb_blob)
        self.assertEqual(er1.read_bytes(), emb_blob)

        eh0, eh1 = td / "emb_h0.bin", td / "emb_h1.bin"
        rh = self._run_harness(shard, "2", ["64", "0", str(len(emb_blob)), str(eh0), str(eh1)])[0]
        self.assertEqual((rh[0], rh[1], rh[9], rh[10]), (0, 1, 125, 1))
        self.assertEqual(eh0.read_bytes(), emb_blob)

        # (b) All 5 TP=2 sharding modes + GGUF attn_output.weight
        cases = [
            ("0", "2", t_rh[0] + t_rh[1], t_rh[2] + t_rh[3]),                           # SH_ROW_HALF
            ("0", "4", t_ch[0], t_ch[1]),                                               # SH_COL_HALF
            ("0", "6", t_rv[0] + t_rv[2] + t_rv[4], t_rv[1] + t_rv[3] + t_rv[5]),       # SH_ROW_VPERM
            ("0", "7", t_cv[0] + t_cv[2] + t_cv[4], t_cv[1] + t_cv[3] + t_cv[5]),       # SH_COL_VPERM
            ("0", "5", b"".join(t_qv[i] for i in (0, 2, 4, 6, 8)),
                       b"".join(t_qv[i] for i in (1, 3, 5, 7, 9))),                     # SH_QKV_VPERM
            ("3", "8", ao_t0, ao_t1),                                                   # attn_output SH_COL_HALF
        ]
        for lay, slot, exp0, exp1 in cases:
            f0, f1 = td / f"l{lay}_s{slot}_r0.bin", td / f"l{lay}_s{slot}_r1.bin"
            r = self._run_harness(shard, "1", [lay, slot, str(len(exp0)), str(f0), str(f1)])[0]
            self.assertEqual(r[11], 124, f"lay={lay} slot={slot} qtype != 124")
            self.assertEqual(f0.read_bytes(), exp0, f"lay={lay} slot={slot} rank 0 mismatch")
            self.assertEqual(f1.read_bytes(), exp1, f"lay={lay} slot={slot} rank 1 mismatch")

        # (c) Feed native-uploaded attn_output rank-0 .i3g128 straight into emu_sm70 k_dq_i3g128_f16_sm70!
        up_ao = (td / "l3_s8_r0.bin").read_bytes()
        off_dq, ch_dq = self.kmap["k_dq_i3g128_f16_sm70"]
        g = emu_sm70.GlobalMemory()
        g.map_region(0x1000_0000, bytearray(32 * 256 * 2))
        g.map_region(0x1100_0000, bytearray(up_ao))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, 0x1000_0000)
        _cbuf_set_u64(cb, 0x168, 0x1100_0000)
        cb.write_u32(0x170, 1)
        cb.write_u32(0x174, 1)
        emu_sm70.Sm70Emulator(ch_dq, base_pc=off_dq, gmem=g, cbuf=cb, check_scoreboard=True).run_cta(
            block=(256, 1, 1), smem=emu_sm70.SharedMemory(0x4000)
        )
        got_dq = struct.unpack("<8192H", g.read_bytes(0x1000_0000, 16384))
        ref_dq = _ref_i3_f16_matrix(ao_q, ao_s)
        self.assertEqual(list(got_dq), [h for row in ref_dq for h in row])

        # (d) Feed native-uploaded --embed-host .i4g64 straight into emu_sm70 k_embed_i4g64_batch_q38!
        off_em, ch_em = self.kmap["k_embed_i4g64_batch_q38"]
        g2 = emu_sm70.GlobalMemory()
        g2.map_region(0x1000_0000, bytearray(5120 * 4))
        g2.map_region(0x1100_0000, bytearray(eh0.read_bytes()))
        g2.map_region(0x1200_0000, bytearray(struct.pack("<I", 7)))
        g2.map_region(0x1300_0000, bytearray(128))
        cb2 = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb2, 0x160, 0x1000_0000)
        _cbuf_set_u64(cb2, 0x168, 0x1100_0000)
        _cbuf_set_u64(cb2, 0x170, 0x1200_0000)
        _cbuf_set_u64(cb2, 0x178, 0x1300_0000)
        cb2.write_u32(0x180, 1)
        emu_sm70.Sm70Emulator(ch_em, base_pc=off_em, gmem=g2, cbuf=cb2, check_scoreboard=True).run_cta(
            block=(128, 1, 1), smem=emu_sm70.SharedMemory(0x400)
        )
        got_em = struct.unpack("<256I", g2.read_bytes(0x1000_0000, 256 * 4))
        for c in range(256):
            exp_h = p3.ref_unpack_i4_f16_bits(emb_q[7][c], emb_s[7][c >> 6])
            self.assertEqual(got_em[c], _f32_bits(_f16_val(exp_h)))

        # (e) Fail-closed malformed pre-packed tensors (wrong shape[2], ndim=1, ndim=2, dtype=I8)
        bad_cases = [
            ("bad_i3_tb", "blk.0.ffn_gate.weight.i3g128", "U8", [2, 1, 3201], b"\x00" * (2 * 3201)),
            ("bad_i4_tb", "token_embd.weight.i4g64", "U8", [1, 1, 4351], b"\x00" * 4351),
            ("bad_i3_1d", "blk.0.ffn_gate.weight.i3g128", "U8", [6400], b"\x00" * 6400),
            ("bad_i3_2d", "blk.0.ffn_gate.weight.i3g128", "U8", [2, 3200], b"\x00" * 6400),
            ("bad_i3_dt", "blk.0.ffn_gate.weight.i3g128", "I8", [2, 1, 3200], b"\x00" * 6400),
        ]
        for label, key, dt, sh, blob in bad_cases:
            bp = td / f"{label}.safetensors"
            # Put a sentinel tensor AFTER nothing; rc_up must fail with -1 before upload succeeds
            _write_safetensors(bp, [(key, dt, sh, blob)], {"format_version": "diamond-vfp6-v3"})
            r = self._run_harness(bp, "1")[0]
            self.assertEqual(r[0], 0, label)
            self.assertEqual(r[5], -1, f"{label}: expected fail-closed upload rc=-1")

    def test_09_packer_self_test_and_mini_splice_e2e(self) -> None:
        # Subprocess pure-stdlib --self-test with -W error
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", str(REPO_ROOT / "tools" / "pack_diamond_v3_gsq.py"), "--self-test"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("pack_diamond_v3_gsq self-test OK", proc.stdout)

        td = Path(self._tmp.name)
        gsq_dir = td / "mini_gsq"
        donor_dir = td / "mini_donor"
        out_dir = td / "mini_v3_out"
        gsq_dir.mkdir()
        donor_dir.mkdir()

        # Synthetic 3Bit-GSQ: U8 packed (blk.0.ffn_gate) + I32 packed (blk.3.ffn_down)
        # + INT4 embed + actual mtp.* & model.visual.* + *.weight_shape + 15 dangling index keys
        q_fg = _make_i3_rows(64, 256, seed=5)
        raw_fg = b"".join(p3.pack_lsb_3bit_row(r) for r in q_fg)
        sc_fg_bf16 = struct.pack(
            "<128H",
            *[p3.f32_to_bf16_bits(SUBNORMAL_SCALE_F32 if i == 0 else 0.125) for i in range(128)],
        )
        q_fd3 = _make_i3_rows(32, 512, seed=9)
        raw_fd3 = b"".join(p3.pack_lsb_3bit_row(r) for r in q_fd3)  # 32 x 192 B = 32 x 48 int32!
        sc_fd3_f16 = struct.pack("<128H", *([_f16_bits(0.25)] * 128))
        q_em = [[(r + c) & 15 for c in range(256)] for r in range(32)]
        raw_em = b"".join(p3.pack_lsb_4bit_row(r) for r in q_em)
        sc_em_bf16 = struct.pack("<128H", *([p3.f32_to_bf16_bits(0.0625)] * 128))

        _write_safetensors(
            gsq_dir / "model-00001-of-00001.safetensors",
            [
                ("model.language_model.embed_tokens.weight_packed", "U8", [32, 128], raw_em),
                ("model.language_model.embed_tokens.weight_scale", "BF16", [32, 4], sc_em_bf16),
                ("model.language_model.embed_tokens.weight_shape", "I64", [2], struct.pack("<2q", 32, 256)),
                ("model.language_model.layers.0.mlp.gate_proj.weight_packed", "U8", [64, 96], raw_fg),
                ("model.language_model.layers.0.mlp.gate_proj.weight_scale", "BF16", [64, 2], sc_fg_bf16),
                ("model.language_model.layers.3.mlp.down_proj.weight_packed", "I32", [32, 48], raw_fd3),
                ("model.language_model.layers.3.mlp.down_proj.weight_scale", "F16", [32, 4], sc_fd3_f16),
                ("mtp.fc.weight", "BF16", [4], b"\x00" * 8),
                ("model.visual.patch_embed.weight", "BF16", [4], b"\x00" * 8),
            ],
        )
        # Write 15 dangling mtp.* keys in index.json — packer MUST ignore index.json cleanly!
        (gsq_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {f"mtp.dangling_{i}.weight": "missing.safetensors" for i in range(15)}}),
            encoding="utf-8",
        )

        # Synthetic Diamond v2 donor containing promoted s2b slots + I8G64 lm_head + norm + sidecar
        vfp6_dummy = b"\xAB" * 6400
        i8_dummy = b"\xCD" * 8448
        _write_safetensors(
            donor_dir / "model.safetensors",
            [
                ("blk.3.attn_k.weight.vfp6", "U8", [1, 1, 6400], vfp6_dummy),
                ("blk.0.ssm_out.weight.vfp6", "U8", [1, 1, 6400], vfp6_dummy),
                ("blk.48.ffn_down.weight.vfp6", "U8", [1, 1, 6400], vfp6_dummy),
                ("output.weight.i8g64", "U8", [1, 1, 8448], i8_dummy),
                ("output_norm.weight", "F32", [4], b"\x00" * 16),
                ("blk.0.ffn_gate.weight.vfp6", "U8", [1, 1, 6400], b"\xEE" * 6400),  # replaced by i3g128!
                # Fused GDN in_proj_qkvz present in real Diamond v1/v2 donors must NOT leak as misc!
                ("model.language_model.layers.0.linear_attn.in_proj_qkvz.lo4", "U32", [4], b"\x00" * 16),
                ("model.language_model.layers.0.linear_attn.in_proj_qkvz.hi2", "U32", [4], b"\x00" * 16),
                ("model.language_model.layers.0.linear_attn.in_proj_qkvz.scales", "F16", [4], b"\x00" * 8),
            ],
            metadata={
                "format_version": "diamond-vfp6-v2",
                "i8g64_scale_shift": "128.0",
                "i8g64_v2_offset_binary": "1",
            },
        )
        (donor_dir / "config.json").write_text('{"model_type":"qwen3_next"}\n', encoding="utf-8")

        rep = p3.pack_hybrid_checkpoint(
            gsq_dir, donor_dir, out_dir, profile="s2b", embed_mode="i4g64",
            head_mode="i8g64", allow_partial=True,
        )
        self.assertEqual(rep["counts"]["int3_packed"], 2)
        self.assertEqual(rep["counts"]["donor_promoted_slots"], 3)
        self.assertEqual(rep["counts"]["donor_lmhead_tensors"], 1)
        self.assertEqual(rep["counts"]["donor_misc_tensors"], 1)
        self.assertEqual(rep["skipped"]["gsq_mtp"], 1)
        self.assertEqual(rep["skipped"]["gsq_visual"], 1)
        self.assertEqual(rep["skipped"]["gsq_weight_shape"], 1)
        self.assertEqual(rep["skipped"]["donor_fused_qkvz"], 3)
        self.assertEqual(rep["scale_audit_i3g128"]["below_fp16_min_normal"], 1)
        self.assertIn("config.json", rep["copied_sidecars"])
        notice = (out_dir / "ATTRIBUTION_NOTICE.txt").read_text(encoding="utf-8")
        self.assertIn("ISTA-DASLab/Qwen3.8-27B-3Bit-GSQ", notice)
        self.assertIn("Apache License 2.0", notice)

        out_idx, out_metas, _ = p3.scan_safetensors_dir(out_dir)
        self.assertEqual(out_metas[0]["format_version"], "diamond-vfp6-v3")
        self.assertEqual(out_metas[0]["i8g64_scale_shift"], "128.0")
        self.assertIn("token_embd.weight.i4g64", out_idx)
        self.assertIn("blk.0.ffn_gate.weight.i3g128", out_idx)
        self.assertIn("blk.3.ffn_down.weight.i3g128", out_idx)
        self.assertNotIn("blk.0.ffn_gate.weight.vfp6", out_idx)
        self.assertNotIn("model.language_model.layers.0.linear_attn.in_proj_qkvz.lo4", out_idx)
        self.assertIn("blk.3.attn_k.weight.vfp6", out_idx)
        self.assertIn("blk.0.ssm_out.weight.vfp6", out_idx)
        self.assertIn("blk.48.ffn_down.weight.vfp6", out_idx)
        self.assertIn("output.weight.i8g64", out_idx)

        # Load spliced output through native safetensors_vfp6.o!
        r = self._run_harness(out_dir, "0")[0]
        self.assertEqual(r[:5], (0, 1, 1, 1, 0))

        # Fail-closed NaN scale & non-I8G64 lm_head checks
        min_donor = td / "min_donor"
        min_donor.mkdir()
        _write_safetensors(min_donor / "m.safetensors", [("output_norm.weight", "F32", [4], b"\x00" * 16)])
        bad_gsq = td / "bad_nan_gsq"
        bad_gsq.mkdir()
        _write_safetensors(
            bad_gsq / "m.safetensors",
            [
                ("model.language_model.layers.0.mlp.gate_proj.weight_packed", "U8", [32, 96], raw_fg[: 32 * 96]),
                ("model.language_model.layers.0.mlp.gate_proj.weight_scale", "F16", [32, 2], struct.pack("<64H", 0x7E00, *([0x3000] * 63))),
            ],
        )
        with self.assertRaises(ValueError):
            p3.pack_hybrid_checkpoint(bad_gsq, min_donor, td / "bad_out1", profile="s0", allow_partial=True)

        bad_donor = td / "bad_lmh_donor"
        bad_donor.mkdir()
        _write_safetensors(bad_donor / "m.safetensors", [("output.weight.vfp6", "U8", [1, 1, 6400], vfp6_dummy)])
        with self.assertRaises(ValueError):
            p3.pack_hybrid_checkpoint(gsq_dir, bad_donor, td / "bad_out2", profile="s0", allow_partial=True)

    def test_10_host_runtime_dispatch_wiring(self) -> None:
        eng = (REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm").read_text(encoding="utf-8")
        srv = (REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc").read_text(encoding="utf-8")
        df2 = (REPO_ROOT / "engine" / "qwen38" / "dflash2_runtime.inc").read_text(encoding="utf-8")
        jspec = (REPO_ROOT / "engine" / "qwen38" / "joint_spec_runtime.inc").read_text(encoding="utf-8")
        vis = (REPO_ROOT / "engine" / "qwen38" / "vision_engine.inc").read_text(encoding="utf-8")
        mn = (REPO_ROOT / "engine" / "qwen38" / "main.asm").read_text(encoding="utf-8")

        for sym in (
            "k_dq_i3g128_f16_sm70",
            "k_gemv_bn8_hmma_i3g128_sm70",
            "k_gemv_bn16_hmma_i3g128_sm70",
            "k_gemv_bn32_hmma_i3g128_sm70",
            "k_embed_i4g64_batch_q38",
        ):
            self.assertIn(sym, eng)
        self.assertIn("QT_I3G128_RD32", eng)
        self.assertIn("QT_I4G64_RD32", eng)
        # Fail-closed lm_head guard rejects non-I8G64 Diamond qtypes
        for qt in ("QT_I3G128_RD32", "QT_I4G64_RD32", "QT_VFP6_RD32"):
            self.assertIn(f"cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], {qt}", eng)
        # All 5 embed dispatch sites wired (incl. batched multi-slot DFlash2 draft)
        self.assertIn("k_embed_i4g64_batch_q38", srv)
        self.assertIn("k_embed_i4g64_batch_q38", df2)
        self.assertIn("QT_I4G64_RD32", jspec)
        self.assertIn("k_embed_i4g64_batch_q38", jspec)
        self.assertIn("k_embed_i4g64_batch_q38", vis)
        # Continuous-batching BN=16 & Sarathi BN=32 wired
        self.assertIn("k_gemv_bn16_hmma_i3g128_sm70", srv)
        self.assertIn("k_gemv_bn32_hmma_i3g128_sm70", srv)
        # main.asm banner
        self.assertIn("g_vfp6_v3", mn)


if __name__ == "__main__":
    unittest.main()
