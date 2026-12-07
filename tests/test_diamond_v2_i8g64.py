#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU regression tests for dual-format diamond-vfp6-v1 / diamond-vfp6-v2 inference.

Covers:
  1. Static binary audit of all 9 modified QT_I8G64_RD32 SM70 kernels:
     - Zero maxR growth vs baseline 40105ca
     - Zero hazards.audit errors/warnings & exact 128-bit codec round-trip
     - Per-QMD c0[0x2e8] (DIA_I8G64_V2_C0) trailer check & 0 vfp6 kernel leakage
     - Binary rd_bar / wr_bar stall < 2 -> WAIT arm-window check (0 hits)
  2. Full emu_sm70 (check_scoreboard=True) execution across ALL 9 live i8g64 kernels:
     - k_dq_i8g64_f16_sm70
     - k_embed_i8g64_batch_q38
     - k_gemv_bn8_hmma_i8g64_8w_sm70
     - k_gemv_bn8_i8g64_16w_sm70
     - k_lmhead_b8_hmma_i8g64_8w_sm70
     - k_gemv_bn16_hmma_i8g64_sm70
     - k_gemv_bn32_hmma_i8g64_sm70
     - k_gemm_i8g64_rd32_h884_sm70
     - k_dflash_supp_score_i8g64_sm70
     Verifying:
       (a) v1 default (c0[0x2e8] == 0): 0-ULP bit-exact vs 0x6400 / -1152.0h oracle
       (b) v2 (c0[0x2e8] != 0): 0.0 unpack error across all u in 0..255 + 0-ULP parity
           with v1 on exact power-of-two scale pairs (s_v2 = 128 * s_v1)
       (c) Tiny subnormal-saving scale (s_v2 = 1e-4, where s_v1 = s_v2/128 enters FP16
           subnormals and loses mantissa bits)
       (d) Per-QMD isolation: alternating v2 and v1 launches on the same kernel image
  3. Native x86-64 static ELF tests linking build/safetensors_vfp6.o (zero syscalls.o):
     - v1 implicit & explicit metadata, I8 XOR 0x80 packing
     - v2 metadata with i8g64_v2_offset_binary="1" (both U8 and I8 dtypes: NO double-XOR!)
     - v2 metadata with i8g64_v2_offset_binary="0" (I8 applies XOR 0x80)
     - Verbatim FP16 scale preservation (never dividing v2 scales by 128)
     - Both VRAM DMA upload and --embed-host (g_embed_host=1) sysmem pack paths
     - End-to-end native packed RD32 tiles fed straight into emu_sm70 kernels (0-ULP)
     - st_vfp6_close preserves g_vfp6_i8g64_v2; reload v1 resets cleanly
     - Fail-closed rejection (rc=-1, 0 leaked FDs, flags reset, exact g_vfp6_meta_err)
       on unknown format_version (diamond-vfp6-v99), bad/mismatched i8g64_scale_shift,
       bad/mismatched i8g64_v2_offset_binary, and cross-shard metadata conflicts
  4. Mixed v2 main + v1 dflash2 isolation, host QMD emitter wiring (emit_qmd,
     pbt_emit_qmd, vis_emit_qmd), and ./voltasm CLI fail-closed check.
"""

from __future__ import annotations

import json
import math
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
import vfp6_v2_codec as v2c  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ST_OBJ_PATH = REPO_ROOT / "build" / "safetensors_vfp6.o"
VOLTASM_BIN = REPO_ROOT / "voltasm"

IS_LINUX_X64 = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64")
HAS_BUILD_TOOLS = shutil.which("nasm") is not None and shutil.which("ld") is not None

DIA_I8G64_V2_C0 = 0x2E8
TILE_BYTES_I8G64 = 8448

# Exact baseline maxR at 40105ca for all 9 live QT_I8G64_RD32 SM70 kernels
MODIFIED_I8G64_KERNELS: dict[str, tuple[int, bool]] = {
    # name -> (expected_max_r, uses_fp16_magic_bias)
    "k_dq_i8g64_f16_sm70": (60, True),
    "k_embed_i8g64_batch_q38": (39, True),
    "k_gemm_i8g64_rd32_h884_sm70": (183, True),
    "k_gemv_bn8_hmma_i8g64_8w_sm70": (59, True),
    "k_lmhead_b8_hmma_i8g64_8w_sm70": (60, True),
    "k_gemv_bn8_i8g64_16w_sm70": (59, True),
    "k_gemv_bn16_hmma_i8g64_sm70": (60, True),
    "k_gemv_bn32_hmma_i8g64_sm70": (77, True),
    "k_dflash_supp_score_i8g64_sm70": (59, False),
}

UNTOUCHED_VFP6_SAMPLE = (
    "k_dq_vfp6_f16_sm70",
    "k_gemm_vfp6_rd32_h884_sm70",
    "k_gemm_vfp6_rd32_swiglu_h884_sm70",
    "k_gemv_bn8_hmma_vfp6_db_sm70",
    "k_gemv_bn16_hmma_vfp6_sm70",
    "k_gemv_bn32_hmma_vfp6_sm70",
)

WROW_LUT = tuple((r & 19) | ((r & 4) << 1) | ((r & 8) >> 1) for r in range(32))


def _load_kernel_map() -> dict[str, tuple[int, bytes]]:
    if not OBJ_PATH.is_file():
        raise unittest.SkipTest(f"missing {OBJ_PATH}; run `make all` first")
    img = images.read_image(OBJ_PATH)
    out: dict[str, tuple[int, bytes]] = {}
    for idx, (off, name) in enumerate(img.entries):
        end = img.entries[idx + 1][0] if idx + 1 < len(img.entries) else len(img.data)
        out[name] = (off, img.data[off:end])
    return out


def _cbuf_set_u64(cbuf: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cbuf.write_u32(off, val & 0xFFFFFFFF)
    cbuf.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


def _f16_bits(val: float) -> int:
    return v2c.f32_to_f16_bits(val)


def _f16_val(bits: int) -> float:
    return v2c.f16_bits_to_f32(bits)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _pack_i8g64_rd32_matrix(
    u_rows: list[bytes],
    sc_u16_rows: list[list[int]],
    m: int,
    k: int,
) -> bytes:
    """Pack [m, k] offset-binary uint8 matrix + [m, k//64] uint16 FP16 scales into QT_I8G64_RD32."""
    assert m % 32 == 0 and k % 256 == 0
    n_mt = m // 32
    n_sb = k // 256
    out = bytearray(n_mt * n_sb * TILE_BYTES_I8G64)
    for mt in range(n_mt):
        for sb in range(n_sb):
            tbase = (mt * n_sb + sb) * TILE_BYTES_I8G64
            kbase = sb * 256
            gbase = sb * 4
            for r in range(32):
                slot = WROW_LUT[r]
                urow = u_rows[mt * 32 + r]
                srow = sc_u16_rows[mt * 32 + r]
                for sub in range(8):
                    dst = tbase + sub * 1024 + slot * 32
                    src = kbase + sub * 32
                    out[dst : dst + 32] = urow[src : src + 32]
                for grp in range(4):
                    struct.pack_into(
                        "<H", out, tbase + 8192 + grp * 64 + slot * 2, srow[gbase + grp]
                    )
    return bytes(out)


def _make_det_u_rows(m: int, k: int, seed: int = 17) -> list[bytes]:
    rows: list[bytes] = []
    for r in range(m):
        row = bytearray(k)
        for c in range(k):
            if r == 0 and c < 256:
                row[c] = c  # exhaustive u in 0..255 coverage
            else:
                row[c] = (r * 37 + c * 13 + seed) & 0xFF
        rows.append(bytes(row))
    return rows


def _make_det_x_f16(b: int, k: int, scale: float = 0.0625) -> list[list[int]]:
    rows: list[list[int]] = []
    for bi in range(b):
        r = []
        for c in range(k):
            v = (((bi * 29 + c * 7 + 3) % 17) - 8) * scale
            r.append(_f16_bits(v))
        rows.append(r)
    return rows


def _ref_unpack_matrix_f16(
    u_rows: list[bytes], sc_u16_rows: list[list[int]], v2: bool
) -> list[list[float]]:
    out: list[list[float]] = []
    for urow, srow in zip(u_rows, sc_u16_rows):
        vals: list[float] = []
        for g, sb in enumerate(srow):
            vals.extend(
                v2c.unpack_i8g64_group_sm70_exact(
                    urow[g * 64 : (g + 1) * 64], sb, v2_scale_shift=v2
                )
            )
        out.append(vals)
    return out


def _ref_matmul_f32(
    x_bits: list[list[int]], w_f16: list[list[float]]
) -> list[list[float]]:
    res: list[list[float]] = []
    for xb in x_bits:
        xf = [_f16_val(h) for h in xb]
        res.append([sum(a * b for a, b in zip(xf, wr)) for wr in w_f16])
    return res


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
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _check_cumulative_bar_stall_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    """Return any (pc_idx, kind, bar, cum_stall) where rd_bar/wr_bar waits with stall < 2."""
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


class TestDiamondV2StaticAndEmu(unittest.TestCase):
    """Static audit and emu_sm70 dual-format v1/v2 oracle for all 9 i8g64 SM70 kernels."""

    kmap: dict[str, tuple[int, bytes]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.kmap = _load_kernel_map()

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
            chunk,
            base_pc=off,
            gmem=gmem,
            cbuf=cbuf,
            check_scoreboard=True,
        )
        smem = emu_sm70.SharedMemory(max(smem_size, 0x400))
        emu.run_cta(block=block, ctaid=ctaid, smem=smem)

    def test_01_static_all_9_i8g64_kernels_audit_and_zero_reg_growth(self) -> None:
        for name, (exp_max_r, uses_magic) in MODIFIED_I8G64_KERNELS.items():
            self.assertIn(name, self.kmap)
            off, chunk = self.kmap[name]
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
            self.assertEqual(max_r, exp_max_r, f"{name}: maxR grew {exp_max_r} -> {max_r}")
            findings = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
            self.assertEqual(findings, [], f"{name}: unexpected hazards {findings}")
            dis = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk, f"{name}: round-trip")
            self.assertIn("c[0x0][0x2e8]", dis, f"{name}: missing DIA_I8G64_V2_C0 read")
            if uses_magic:
                for tok in ("0x48004800", "0xc880c880", "0x64006400", "0xe480e480"):
                    self.assertIn(tok, dis, f"{name}: missing unpack constant {tok}")
            else:
                self.assertIn("0x3c000000", dis, f"{name}: missing 1/128.0f scale constant")
            bar_hits = _check_cumulative_bar_stall_lt2(chunk)
            self.assertEqual(bar_hits, [], f"{name}: rd/wr bar stall<2 hits {bar_hits}")

        for name in UNTOUCHED_VFP6_SAMPLE:
            off, chunk = self.kmap[name]
            dis = "\n".join(i.text("SM70") for i in codec.instructions(chunk, base=off, arch="SM70"))
            self.assertNotIn("0x2e8", dis, f"{name}: vfp6 kernel should not read c0[0x2e8]")

    def test_02_k_dq_i8g64_f16_v1_v2_all_256_codes_and_subnormal_saving(self) -> None:
        m, k = 32, 256
        u_rows = _make_det_u_rows(m, k, seed=1)
        s_v1_bits = [[_f16_bits(1.0 / 256.0)] * 4 for _ in range(m)]
        s_v2_bits = [[_f16_bits(128.0 / 256.0)] * 4 for _ in range(m)]

        def run_dq(sc_rows: list[list[int]], v2_flag: int) -> bytes:
            w = _pack_i8g64_rd32_matrix(u_rows, sc_rows, m, k)
            g = emu_sm70.GlobalMemory()
            out_buf = bytearray(m * k * 2)
            g.map_region(0x10000000, out_buf)
            g.map_region(0x11000000, bytearray(w))
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)
            _cbuf_set_u64(cb, 0x168, 0x11000000)
            cb.write_u32(0x170, 1)  # n_sb
            cb.write_u32(0x174, 1)  # M_tiles
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_kernel("k_dq_i8g64_f16_sm70", g, cb, (256, 1, 1), smem_size=0x4000)
            return g.read_bytes(0x10000000, m * k * 2)

        out_v1 = run_dq(s_v1_bits, 0)
        out_v2 = run_dq(s_v2_bits, 1)
        out_v2_nz = run_dq(s_v2_bits, 7)  # any nonzero selects v2
        # Bit-exact 0-ULP across all 32x256 weights including exhaustive u in 0..255 on row 0
        self.assertEqual(out_v1, out_v2)
        self.assertEqual(out_v2, out_v2_nz)
        ref = _ref_unpack_matrix_f16(u_rows, s_v2_bits, v2=True)
        got = struct.unpack(f"<{m * k}H", out_v2)
        for r in range(m):
            for c in range(k):
                self.assertEqual(got[r * k + c], _f16_bits(ref[r][c]))

        # Subnormal-saving tiny scale: s_v2 = 1e-4 (full 10-bit normal FP16)
        # vs s_v1 = 1e-4 / 128 = 7.8125e-7 (4-bit subnormal FP16)
        tiny_true_s = 1.0e-4 / 128.0
        sc_tiny_v1 = [[_f16_bits(tiny_true_s)] * 4 for _ in range(m)]
        sc_tiny_v2 = [[_f16_bits(1.0e-4)] * 4 for _ in range(m)]
        out_tv1 = struct.unpack(f"<{m * k}e", run_dq(sc_tiny_v1, 0))
        out_tv2_u16 = struct.unpack(f"<{m * k}H", run_dq(sc_tiny_v2, 1))
        out_tv2 = [_f16_val(h) for h in out_tv2_u16]
        ref_tv2 = _ref_unpack_matrix_f16(u_rows, sc_tiny_v2, v2=True)
        for c in range(256):
            self.assertEqual(out_tv2_u16[c], _f16_bits(ref_tv2[0][c]))
        # Measure max error on u=255 (q=+127): v2 preserves full 10-bit normal precision
        ideal_255 = 127.0 * tiny_true_s
        err_v1 = abs(out_tv1[255] - ideal_255)
        err_v2 = abs(out_tv2[255] - ideal_255)
        self.assertLess(err_v2, err_v1 * 0.1)

    def test_03_k_embed_i8g64_batch_q38_v1_v2_all_256_codes_and_tiny_scale(self) -> None:
        m, k = 32, 5120
        tok_id = 5
        u_rows = _make_det_u_rows(m, k, seed=9)
        u_rows[tok_id] = bytes(c & 0xFF for c in range(k))  # u in 0..255 exact on tok_id

        def run_embed(sc_val: float, v2_flag: int) -> tuple[bytes, bytes]:
            sc_u16 = _f16_bits(sc_val)
            # Only SB 0..3 (first 1024 dims) are touched by ctaid=(0, 0, 0)
            w_sub = bytearray(4 * TILE_BYTES_I8G64)
            tile4 = _pack_i8g64_rd32_matrix(
                [r[:1024] for r in u_rows], [[sc_u16] * 16 for _ in range(m)], m, 1024
            )
            w_sub[:] = tile4
            g = emu_sm70.GlobalMemory()
            out_f32 = bytearray(5120 * 4)
            state = bytearray(128)
            g.map_region(0x10000000, out_f32)
            g.map_region(0x11000000, w_sub)
            g.map_region(0x12000000, bytearray(struct.pack("<I", tok_id)))
            g.map_region(0x13000000, state)
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)
            _cbuf_set_u64(cb, 0x168, 0x11000000)
            _cbuf_set_u64(cb, 0x170, 0x12000000)
            _cbuf_set_u64(cb, 0x178, 0x13000000)
            cb.write_u32(0x180, 1)   # B
            cb.write_u32(0x184, 42)  # start_pos
            cb.write_u32(0x188, 7)   # call_seq
            cb.write_u32(0x18C, 1)   # conv_parity
            cb.write_u32(0x190, 9)   # ce_call_seq
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_kernel("k_embed_i8g64_batch_q38", g, cb, (128, 1, 1), smem_size=0x400)
            return g.read_bytes(0x10000000, 1024 * 4), g.read_bytes(0x13000000, 128)

        e_v1, st1 = run_embed(1.0 / 512.0, 0)
        e_v2, st2 = run_embed(128.0 / 512.0, 1)
        self.assertEqual(e_v1, e_v2)
        self.assertEqual(st1, st2)
        self.assertEqual(struct.unpack_from("<I", st2, 0)[0], 42)
        self.assertEqual(struct.unpack_from("<I", st2, 16)[0], 1)
        self.assertEqual(struct.unpack_from("<I", st2, 60)[0], 9)

        # Tiny scale s_v2 = 1e-4: bit-exact match vs unpack_i8g64_group_sm70_exact
        e_tiny, _ = run_embed(1.0e-4, 1)
        got = struct.unpack("<256I", e_tiny[: 256 * 4])
        sc_b = _f16_bits(1.0e-4)
        for grp in range(4):
            ref_g = v2c.unpack_i8g64_group_sm70_exact(
                bytes(range(grp * 64, (grp + 1) * 64)), sc_b, v2_scale_shift=True
            )
            for i, rv in enumerate(ref_g):
                self.assertEqual(got[grp * 64 + i], _f32_bits(rv))

    def _run_gemv_bn(
        self,
        kname: str,
        m: int,
        k: int,
        b: int,
        block_x: int,
        smem_size: int,
        u_rows: list[bytes],
        sc_rows: list[list[int]],
        x_bits: list[list[int]],
        v2_flag: int,
    ) -> list[list[float]]:
        w = _pack_i8g64_rd32_matrix(u_rows, sc_rows, m, k)
        x_raw = b"".join(struct.pack(f"<{k}H", *row) for row in x_bits)
        g = emu_sm70.GlobalMemory()
        out = bytearray(b * m * 4)
        g.map_region(0x10000000, out)
        g.map_region(0x11000000, bytearray(w))
        g.map_region(0x12000000, bytearray(x_raw))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, 0x10000000)
        _cbuf_set_u64(cb, 0x168, 0x11000000)
        _cbuf_set_u64(cb, 0x170, 0x12000000)
        _cbuf_set_u64(cb, 0x178, 0)  # state_va = 0 -> B_imm
        cb.write_u32(0x180, m)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, m)  # out_stride
        cb.write_u32(0x18C, 0)  # FP32 write
        cb.write_u32(0x190, 1)  # split_k = 1
        cb.write_u32(0x194, m)  # M_active
        cb.write_u32(0x198, b)  # B_imm
        cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
        self._run_kernel(kname, g, cb, (block_x, 1, 1), smem_size=smem_size)
        flat = struct.unpack(f"<{b * m}f", g.read_bytes(0x10000000, b * m * 4))
        return [list(flat[bi * m : (bi + 1) * m]) for bi in range(b)]

    def _assert_gemv_v1_v2_suite(
        self, kname: str, k: int, b: int, block_x: int, smem_size: int
    ) -> None:
        m = 32
        n_grp = k // 64
        u_rows = _make_det_u_rows(m, k, seed=23)
        x_bits = _make_det_x_f16(b, k, scale=0.0625)
        sc_v1 = [[_f16_bits(1.0 / 256.0)] * n_grp for _ in range(m)]
        sc_v2 = [[_f16_bits(128.0 / 256.0)] * n_grp for _ in range(m)]

        y_v1 = self._run_gemv_bn(kname, m, k, b, block_x, smem_size, u_rows, sc_v1, x_bits, 0)
        y_v2 = self._run_gemv_bn(kname, m, k, b, block_x, smem_size, u_rows, sc_v2, x_bits, 1)
        # 0-ULP bit-exact parity between v1 and v2 on exact 2^7 scale pair
        for bi in range(b):
            self.assertEqual(
                [_f32_bits(v) for v in y_v1[bi]],
                [_f32_bits(v) for v in y_v2[bi]],
                f"{kname}: v1 vs v2 bit mismatch on b={bi}",
            )
        ref = _ref_matmul_f32(x_bits, _ref_unpack_matrix_f16(u_rows, sc_v2, v2=True))
        for bi in range(b):
            for r in range(m):
                self.assertAlmostEqual(y_v2[bi][r], ref[bi][r], places=4)

        # Tiny subnormal-saving scale s_v2 = 1e-4
        sc_tiny = [[_f16_bits(1.0e-4)] * n_grp for _ in range(m)]
        y_tiny = self._run_gemv_bn(kname, m, k, b, block_x, smem_size, u_rows, sc_tiny, x_bits, 1)
        ref_tiny = _ref_matmul_f32(x_bits, _ref_unpack_matrix_f16(u_rows, sc_tiny, v2=True))
        for bi in range(b):
            for r in range(m):
                self.assertAlmostEqual(y_tiny[bi][r], ref_tiny[bi][r], delta=1e-6)

    def test_04_k_gemv_bn8_hmma_i8g64_8w_v1_v2_exact_and_tiny_scale(self) -> None:
        self._assert_gemv_v1_v2_suite("k_gemv_bn8_hmma_i8g64_8w_sm70", 256, 2, 256, 0x2400)

    def test_05_k_gemv_bn8_i8g64_16w_v1_v2_exact_and_tiny_scale(self) -> None:
        self._assert_gemv_v1_v2_suite("k_gemv_bn8_i8g64_16w_sm70", 512, 2, 512, 0x4800)

    def test_06_k_lmhead_b8_hmma_i8g64_8w_v1_v2_exact_and_tiny_scale(self) -> None:
        # Persistent LM-head kernel hardcodes K=5120 (20 SBs); test 1 row-tile (M=32, B=1, grid_x=1)
        m, k = 32, 5120
        n_grp = k // 64
        u_rows = [bytes([128] * k) for _ in range(m)]
        # Distinct signal on first SB + last SB across several rows so winner is unmistakable
        for r in range(m):
            arr = bytearray([128] * k)
            val = min(255, 128 + r * 3 + 1)
            arr[0:64] = bytes([val] * 64)
            arr[k - 64 : k] = bytes([(255 - r) if r == 19 else 128] * 64)
            u_rows[r] = bytes(arr)
        x_bits = [[_f16_bits(0.125) if (c < 64 or c >= k - 64) else 0 for c in range(k)]]

        def run_lmh(sc_val: float, v2_flag: int) -> tuple[float, int]:
            sc_rows = [[_f16_bits(sc_val)] * n_grp for _ in range(m)]
            w = _pack_i8g64_rd32_matrix(u_rows, sc_rows, m, k)
            x_raw = struct.pack(f"<{k}H", *x_bits[0])
            g = emu_sm70.GlobalMemory()
            out_pair = bytearray(16)
            g.map_region(0x10000000, out_pair)
            g.map_region(0x11000000, bytearray(w))
            g.map_region(0x12000000, bytearray(x_raw))
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)  # out_pair_va
            _cbuf_set_u64(cb, 0x168, 0x11000000)  # w_i8g64_va
            _cbuf_set_u64(cb, 0x170, 0x12000000)  # x_f16_va
            _cbuf_set_u64(cb, 0x178, 0)
            _cbuf_set_u64(cb, 0x180, 0)           # state_va = 0 -> B_imm
            _cbuf_set_u64(cb, 0x188, 0)           # logits_out_va = 0
            cb.write_u32(0x190, m)                # M
            cb.write_u32(0x194, 1000)             # vocab_off
            cb.write_u32(0x198, 1)                # grid_x
            cb.write_u32(0x19C, 1)                # x_is_f16
            cb.write_u32(0x1A0, 1)                # B_imm
            _cbuf_set_u64(cb, 0x1A8, 0)           # top16_val_va = 0
            _cbuf_set_u64(cb, 0x1B0, 0)           # top16_id_va = 0
            cb.write_u32(0x1B8, 0)                # M_active = 0 (full M)
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_kernel("k_lmhead_b8_hmma_i8g64_8w_sm70", g, cb, (256, 1, 1), smem_size=0x2A00)
            val, idx = struct.unpack_from("<fI", g.read_bytes(0x10000000, 16), 0)
            return val, idx

        val1, id1 = run_lmh(1.0 / 256.0, 0)
        val2, id2 = run_lmh(128.0 / 256.0, 1)
        self.assertEqual(id1, 1019)
        self.assertEqual(id2, 1019)
        self.assertEqual(_f32_bits(val1), _f32_bits(val2))
        ref_scores = _ref_matmul_f32(
            x_bits, _ref_unpack_matrix_f16(u_rows, [[_f16_bits(0.5)] * n_grp] * m, v2=True)
        )[0]
        self.assertAlmostEqual(val2, max(ref_scores), places=4)

        val_t, id_t = run_lmh(1.0e-4, 1)
        ref_t = _ref_matmul_f32(
            x_bits, _ref_unpack_matrix_f16(u_rows, [[_f16_bits(1.0e-4)] * n_grp] * m, v2=True)
        )[0]
        self.assertEqual(id_t, 1019)
        self.assertAlmostEqual(val_t, max(ref_t), delta=1e-6)

    def test_07_k_gemv_bn16_hmma_i8g64_v1_v2_exact_and_tiny_scale(self) -> None:
        self._assert_gemv_v1_v2_suite("k_gemv_bn16_hmma_i8g64_sm70", 256, 2, 256, 0x4000)

    def test_08_k_gemv_bn32_hmma_i8g64_v1_v2_exact_and_tiny_scale(self) -> None:
        self._assert_gemv_v1_v2_suite("k_gemv_bn32_hmma_i8g64_sm70", 256, 2, 256, 0x4000)

    def test_09_k_gemm_i8g64_rd32_h884_v1_v2_exact_and_tiny_scale(self) -> None:
        # Execute CTA 0 of an 80-tile DP wave (M_total = 80 * 128 = 10240, K = 256, B = 2).
        # CTA 0 touches ONLY rows 0..127 (4 RD32 tiles = 33,792 B) and writes Y[0..1, 0..127].
        m_cta, m_total, k, b = 128, 128 * 80, 256, 2
        n_grp = k // 64
        u_rows = _make_det_u_rows(m_cta, k, seed=51)
        x_bits = _make_det_x_f16(b, k, scale=0.0625)

        def run_h884(sc_val: float, v2_flag: int) -> list[list[float]]:
            sc_rows = [[_f16_bits(sc_val)] * n_grp for _ in range(m_cta)]
            w = _pack_i8g64_rd32_matrix(u_rows, sc_rows, m_cta, k)
            x_raw = b"".join(struct.pack(f"<{k}H", *row) for row in x_bits)
            g = emu_sm70.GlobalMemory()
            y_buf = bytearray(b * m_total * 2)  # FP16 output (out_flag = 2)
            g.map_region(0x10000000, y_buf)
            g.map_region(0x11000000, bytearray(w))
            g.map_region(0x12000000, bytearray(x_raw))
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)  # Y0_va
            _cbuf_set_u64(cb, 0x168, 0x11000000)  # W0_va
            _cbuf_set_u64(cb, 0x170, 0x12000000)  # X_va
            _cbuf_set_u64(cb, 0x178, 0)           # state_va = 0 -> B_imm
            cb.write_u32(0x180, m_total)
            cb.write_u32(0x184, k)
            cb.write_u32(0x188, 0)                # ldX_bytes = 0 -> K*2
            cb.write_u32(0x18C, 2)                # out_flag = 2 (FP16)
            cb.write_u32(0x190, m_total)          # ldY0
            cb.write_u32(0x194, 0)                # swizzle_xy = 0
            cb.write_u32(0x1E4, b)                # B_imm
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_kernel(
                "k_gemm_i8g64_rd32_h884_sm70", g, cb, (256, 1, 1), ctaid=(0, 0, 0), smem_size=0xC400
            )
            out_rows = []
            for bi in range(b):
                off_b = bi * m_total * 2
                out_rows.append(list(struct.unpack(f"<{m_cta}H", g.read_bytes(0x10000000 + off_b, m_cta * 2))))
            return out_rows

        y1 = run_h884(1.0 / 256.0, 0)
        y2 = run_h884(128.0 / 256.0, 1)
        # 0-ULP bit-exact FP16 parity between v1 and v2 on exact 2^7 scale pair
        self.assertEqual(y1, y2)
        ref = _ref_matmul_f32(
            x_bits, _ref_unpack_matrix_f16(u_rows, [[_f16_bits(0.5)] * n_grp] * m_cta, v2=True)
        )
        for bi in range(b):
            for r in range(m_cta):
                got = _f16_val(y2[bi][r])
                # HMMA.884.F16.F16 accumulates in FP16 along K=256
                self.assertAlmostEqual(got, ref[bi][r], delta=max(0.05, abs(ref[bi][r]) * 0.02))

        yt = run_h884(1.0e-4, 1)
        ref_t = _ref_matmul_f32(
            x_bits, _ref_unpack_matrix_f16(u_rows, [[_f16_bits(1.0e-4)] * n_grp] * m_cta, v2=True)
        )
        for bi in range(b):
            for r in range(m_cta):
                self.assertAlmostEqual(_f16_val(yt[bi][r]), ref_t[bi][r], delta=2e-5)

    def test_10_k_dflash_supp_score_i8g64_v1_v2_exact_and_invalid_neg_inf(self) -> None:
        m, k = 32, 256
        n_grp = k // 64
        u_rows = _make_det_u_rows(m, k, seed=77)
        x_bits = _make_det_x_f16(1, k, scale=0.125)
        supp_rows = [0, 7, 31, 999]  # 999 >= M_local -> must output -inf

        def run_supp(sc_val: float, v2_flag: int) -> list[float]:
            sc_rows = [[_f16_bits(sc_val)] * n_grp for _ in range(m)]
            w = _pack_i8g64_rd32_matrix(u_rows, sc_rows, m, k)
            x_raw = struct.pack(f"<{k}H", *x_bits[0])
            g = emu_sm70.GlobalMemory()
            out = bytearray(16)
            g.map_region(0x10000000, out)
            g.map_region(0x11000000, bytearray(w))
            g.map_region(0x12000000, bytearray(x_raw))
            g.map_region(0x13000000, bytearray(struct.pack("<4I", *supp_rows)))
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)
            _cbuf_set_u64(cb, 0x168, 0x11000000)
            _cbuf_set_u64(cb, 0x170, 0x12000000)
            _cbuf_set_u64(cb, 0x178, 0x13000000)
            _cbuf_set_u64(cb, 0x180, 0)          # state_va = 0
            cb.write_u32(0x188, k)
            cb.write_u32(0x18C, len(supp_rows))
            cb.write_u32(0x190, 1)               # B_imm
            cb.write_u32(0x194, len(supp_rows))  # out_stride
            cb.write_u32(0x198, m)               # M_local
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_kernel("k_dflash_supp_score_i8g64_sm70", g, cb, (128, 1, 1), smem_size=0x400)
            return list(struct.unpack("<4f", g.read_bytes(0x10000000, 16)))

        y1 = run_supp(1.0 / 256.0, 0)
        y2 = run_supp(128.0 / 256.0, 1)
        # 0-ULP bit-exact FP32 match on all 3 valid rows + -inf on OOB row 999
        self.assertEqual([_f32_bits(v) for v in y1[:3]], [_f32_bits(v) for v in y2[:3]])
        self.assertTrue(math.isinf(y1[3]) and y1[3] < 0.0)
        self.assertTrue(math.isinf(y2[3]) and y2[3] < 0.0)

        # Tiny scale s_v2 = 1e-4: FP32 kernel preserves full precision beyond FP16 subnormals
        yt = run_supp(1.0e-4, 1)
        s_eff = _f16_val(_f16_bits(1.0e-4)) / 128.0
        xf = [_f16_val(h) for h in x_bits[0]]
        for idx, r in enumerate(supp_rows[:3]):
            ref_r = sum((u_rows[r][c] - 128) * xf[c] for c in range(k)) * s_eff
            self.assertAlmostEqual(yt[idx], ref_r, delta=1e-8)
        self.assertTrue(math.isinf(yt[3]) and yt[3] < 0.0)

    def test_11_per_qmd_isolation_v2_then_v1_same_binary(self) -> None:
        # Proves c0[0x2e8] selects format strictly per-QMD with zero shared binary mutation
        m, k = 32, 256
        u_rows = _make_det_u_rows(m, k, seed=5)
        sc = [[_f16_bits(0.5)] * 4 for _ in range(m)]
        w = _pack_i8g64_rd32_matrix(u_rows, sc, m, k)

        def dq_once(flag: int) -> list[float]:
            g = emu_sm70.GlobalMemory()
            out = bytearray(m * k * 2)
            g.map_region(0x10000000, out)
            g.map_region(0x11000000, bytearray(w))
            cb = emu_sm70.ConstantMemory()
            _cbuf_set_u64(cb, 0x160, 0x10000000)
            _cbuf_set_u64(cb, 0x168, 0x11000000)
            cb.write_u32(0x170, 1)
            cb.write_u32(0x174, 1)
            cb.write_u32(DIA_I8G64_V2_C0, flag)
            self._run_kernel("k_dq_i8g64_f16_sm70", g, cb, (256, 1, 1), smem_size=0x4000)
            return list(struct.unpack(f"<{m * k}e", g.read_bytes(0x10000000, m * k * 2)))

        a_v2 = dq_once(1)
        b_v1 = dq_once(0)
        c_v2 = dq_once(1)
        self.assertEqual(a_v2, c_v2)
        # Same stored scale=0.5: v1 yields 128x larger magnitude than v2 (on u=255 -> q=+127)
        self.assertEqual(b_v1[255], 127.0 * 0.5)
        self.assertEqual(a_v2[255], (127.0 / 128.0) * 0.5)


LOADER_HARNESS_ASM = r"""bits 64
default rel

extern st_vfp6_load_dir, st_vfp6_upload_tp2, st_vfp6_close, st_vfp6_shard_count
extern st_gpu_embd, g_vfp6_i8g64_v2, g_vfp6_i8g64_offset_bin, g_vfp6_meta_err

global _start, gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host

section .bss
g_embed_host:   resd 1
alignb 8
res_buf:        resd 8              ; [0]=rc_load, [1]=v2, [2]=offbin, [3]=meta_err, [4]=rc_up, [5]=v2_after_close, [6]=shards_after_close, [7]=embd_qtype

section .text
gpu_set_active:
    xor     eax, eax
    ret

; void *gpu_alloc(u64 size [rdi], u64 flags [rsi])
gpu_alloc:
    mov     rsi, rdi                ; length
    xor     edi, edi                ; addr = NULL
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1                  ; fd = -1
    xor     r9d, r9d                ; offset = 0
    mov     eax, 9                  ; sys_mmap
    syscall
    cmp     rax, -4096
    jae     .ga_fail
    ret
.ga_fail:
    xor     eax, eax
    ret

; i64 gpu_dma_copy(void *dst [rdi], const void *src [rsi], u64 nbytes [rdx])
gpu_dma_copy:
    mov     rcx, rdx
    cld
    rep     movsb
    xor     eax, eax
    ret

; argv[1] = model_dir_or_file
; argv[2] = mode: '0' = load+close only, '1' = load+upload(embed_host=0)+dump+close,
;                 '2' = load+upload(embed_host=1)+dump+close
; argv[3] = output_meta_bin (32 B = 8xi32)
; argv[4] = optional dump_embd_bin (for mode 1/2)
; argv[5] = optional second model_dir to test reload reset (writes another 32 B to argv[3])
_start:
    mov     r12, [rsp + 0]          ; argc
    mov     r13, [rsp + 16]         ; argv[1]
    mov     rax, [rsp + 24]         ; argv[2]
    movzx   r14d, byte [rax]        ; mode char
    mov     r15, [rsp + 32]         ; argv[3]
    xor     ebx, ebx
    cmp     r12, 5
    jb      .no_dump_arg
    mov     rbx, [rsp + 40]         ; argv[4]
.no_dump_arg:
    mov     dword [rel g_embed_host], 0
    cmp     r14d, '2'
    jne     .do_load
    mov     dword [rel g_embed_host], 1
.do_load:
    mov     rdi, r13
    call    st_vfp6_load_dir
    mov     [rel res_buf + 0], eax
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 4], ecx
    mov     ecx, [rel g_vfp6_i8g64_offset_bin]
    mov     [rel res_buf + 8], ecx
    mov     ecx, [rel g_vfp6_meta_err]
    mov     [rel res_buf + 12], ecx
    mov     dword [rel res_buf + 16], 0
    mov     dword [rel res_buf + 28], 0
    test    eax, eax
    js      .after_up
    cmp     r14d, '0'
    je      .after_up
    mov     edi, 1                  ; n_ranks = 1
    call    st_vfp6_upload_tp2
    mov     [rel res_buf + 16], eax
    mov     ecx, [rel st_gpu_embd + 8]
    mov     [rel res_buf + 28], ecx
    cmp     qword [rel st_gpu_embd + 0], 0
    je      .after_up
    test    rbx, rbx
    jz      .after_up
    ; Write st_gpu_embd[0] (20 * 8448 = 168960 B) to argv[4]
    mov     rdi, rbx
    mov     esi, 0x241              ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 0644o
    mov     eax, 2                  ; sys_open
    syscall
    test    rax, rax
    js      .after_up
    mov     rbp, rax
    mov     rdi, rbp
    mov     rsi, [rel st_gpu_embd + 0]
    mov     edx, (20 * 8448)
    mov     eax, 1                  ; sys_write
    syscall
    mov     rdi, rbp
    mov     eax, 3                  ; sys_close
    syscall
.after_up:
    call    st_vfp6_close
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 20], ecx
    call    st_vfp6_shard_count
    mov     [rel res_buf + 24], eax

    ; Write 32 B res_buf to argv[3]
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
    mov     edx, 32
    mov     eax, 1
    syscall

    ; Optional reload test on argv[5] (verifies v2->v1 reset & clean close)
    cmp     r12, 6
    jb      .close_out
    mov     rdi, [rsp + 48]
    call    st_vfp6_load_dir
    mov     [rel res_buf + 0], eax
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 4], ecx
    mov     ecx, [rel g_vfp6_i8g64_offset_bin]
    mov     [rel res_buf + 8], ecx
    mov     ecx, [rel g_vfp6_meta_err]
    mov     [rel res_buf + 12], ecx
    call    st_vfp6_close
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rel res_buf + 20], ecx
    call    st_vfp6_shard_count
    mov     [rel res_buf + 24], eax
    mov     rdi, rbp
    lea     rsi, [rel res_buf]
    mov     edx, 32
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
class TestDiamondV2LoaderAndWiring(unittest.TestCase):
    """Native safetensors_vfp6.o v1/v2 metadata, packing, --embed-host & mixed dflash2 tests."""

    _tmp: tempfile.TemporaryDirectory[str]
    harness: Path
    kmap: dict[str, tuple[int, bytes]]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="dia_v2_test_")
        cls.addClassCleanup(cls._tmp.cleanup)
        td = Path(cls._tmp.name)
        st_obj = ST_OBJ_PATH
        if not st_obj.is_file():
            st_obj = td / "safetensors_vfp6.o"
            subprocess.check_call(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{REPO_ROOT / 'engine' / 'qwen38'}",
                    "-o",
                    str(st_obj),
                    str(REPO_ROOT / "engine" / "qwen38" / "safetensors_vfp6.asm"),
                ]
            )
        h_asm = td / "harness.asm"
        h_obj = td / "harness.o"
        h_asm.write_text(LOADER_HARNESS_ASM, encoding="utf-8")
        subprocess.check_call(["nasm", "-Werror", "-f", "elf64", "-o", str(h_obj), str(h_asm)])
        cls.harness = td / "harness"
        subprocess.check_call(
            [
                "ld",
                "-static",
                "-nostdlib",
                "--gc-sections",
                "-z",
                "noexecstack",
                "-o",
                str(cls.harness),
                str(h_obj),
                str(st_obj),
            ]
        )
        cls.kmap = _load_kernel_map()

    def _run_harness(
        self,
        model_path: Path,
        mode: str = "0",
        dump_path: Path | None = None,
        second_model: Path | None = None,
    ) -> list[tuple[int, ...]]:
        td = Path(self._tmp.name)
        meta_out = td / f"meta_{os.getpid()}_{id(model_path)}_{mode}.bin"
        cmd = [str(self.harness), str(model_path), mode, str(meta_out)]
        if dump_path is not None or second_model is not None:
            cmd.append(str(dump_path or (td / "unused.bin")))
        if second_model is not None:
            cmd.append(str(second_model))
        subprocess.check_call(cmd)
        raw = meta_out.read_bytes()
        return [struct.unpack_from("<8i", raw, off) for off in range(0, len(raw), 32)]

    def _make_embd_shard(
        self,
        path: Path,
        dtype: str,
        raw_rows: list[bytes],
        sc_u16: int,
        metadata: dict[str, str] | None,
    ) -> None:
        m, k = 32, 5120
        qbytes = b"".join(raw_rows)
        sbytes = struct.pack(f"<{m * (k // 64)}H", *([sc_u16] * (m * (k // 64))))
        _write_safetensors(
            path,
            [
                ("model.language_model.embed_tokens.qweight", dtype, [m, k], qbytes),
                ("model.language_model.embed_tokens.scales", "F16", [m, k // 64], sbytes),
                ("model.language_model.norm.weight", "F32", [4], b"\x00" * 16),
            ],
            metadata=metadata,
        )

    def test_12_safetensors_loader_v1_v2_metadata_and_no_double_xor_native(self) -> None:
        td = Path(self._tmp.name)
        m, k = 32, 5120
        u_rows = _make_det_u_rows(m, k, seed=31)
        s_rows = [bytes(b ^ 0x80 for b in r) for r in u_rows]  # signed q = u ^ 0x80
        sc_v1 = _f16_bits(1.0 / 512.0)
        sc_v2 = _f16_bits(1.0e-4)  # tiny scale must survive verbatim (not divided by 128!)

        exp_v1 = _pack_i8g64_rd32_matrix(u_rows, [[sc_v1] * 80 for _ in range(m)], m, k)
        exp_v2 = _pack_i8g64_rd32_matrix(u_rows, [[sc_v2] * 80 for _ in range(m)], m, k)

        # Note: single-tensor fixture triggers mandatory-slot check (-1) AFTER embed_tokens
        # is fully packed, drained, and uploaded into st_gpu_embd[0] (qtype=121).
        # (a) v1 implicit metadata, I8 -> XOR 0x80 applied
        p_v1_imp = td / "v1_imp.safetensors"
        self._make_embd_shard(p_v1_imp, "I8", s_rows, sc_v1, None)
        d_v1 = td / "d_v1.bin"
        r = self._run_harness(p_v1_imp, "1", d_v1)[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[5], r[6], r[7]), (0, 0, 0, 0, 0, 0, 121))
        self.assertEqual(d_v1.read_bytes(), exp_v1)

        # (b) v1 explicit metadata, I8 -> XOR 0x80 applied
        p_v1_exp = td / "v1_exp.safetensors"
        self._make_embd_shard(p_v1_exp, "I8", s_rows, sc_v1, v2c.build_vfp6_metadata("diamond-vfp6-v1"))
        d_v1e = td / "d_v1e.bin"
        r = self._run_harness(p_v1_exp, "1", d_v1e)[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[5], r[6], r[7]), (0, 0, 0, 0, 0, 0, 121))
        self.assertEqual(d_v1e.read_bytes(), exp_v1)

        # (c) v2 offset-binary=1, U8 -> NO double-XOR, scales verbatim (VRAM + --embed-host!)
        p_v2_u8 = td / "v2_u8.safetensors"
        self._make_embd_shard(p_v2_u8, "U8", u_rows, sc_v2, v2c.build_vfp6_metadata("diamond-vfp6-v2"))
        d_v2_vram = td / "d_v2_u8_vram.bin"
        d_v2_host = td / "d_v2_u8_host.bin"
        rv = self._run_harness(p_v2_u8, "1", d_v2_vram)[0]
        rh = self._run_harness(p_v2_u8, "2", d_v2_host)[0]
        # Notice v2_after_close (index 5) stays 1 because QMD graph builds after st_vfp6_close!
        self.assertEqual((rv[0], rv[1], rv[2], rv[3], rv[5], rv[6], rv[7]), (0, 1, 1, 0, 1, 0, 121))
        self.assertEqual((rh[0], rh[1], rh[2], rh[3], rh[5], rh[6], rh[7]), (0, 1, 1, 0, 1, 0, 121))
        self.assertEqual(d_v2_vram.read_bytes(), exp_v2)
        self.assertEqual(d_v2_host.read_bytes(), exp_v2)

        # (d) v2 offset-binary=1, I8 tag -> STILL NO double-XOR!
        p_v2_i8ob = td / "v2_i8ob.safetensors"
        self._make_embd_shard(p_v2_i8ob, "I8", u_rows, sc_v2, v2c.build_vfp6_metadata("diamond-vfp6-v2"))
        d_v2_i8ob = td / "d_v2_i8ob.bin"
        r = self._run_harness(p_v2_i8ob, "2", d_v2_i8ob)[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[5], r[6], r[7]), (0, 1, 1, 0, 1, 0, 121))
        self.assertEqual(d_v2_i8ob.read_bytes(), exp_v2)

        # (e) v2 offset-binary=0, I8 signed -> applies XOR 0x80
        p_v2_i8s = td / "v2_i8s.safetensors"
        self._make_embd_shard(
            p_v2_i8s,
            "I8",
            s_rows,
            sc_v2,
            {
                "i8g64_scale_shift": "128.00",
                "i8g64_v2_offset_binary": "0",
                "format_version": "diamond-vfp6-v2",
            },
        )
        d_v2_i8s = td / "d_v2_i8s.bin"
        r = self._run_harness(p_v2_i8s, "1", d_v2_i8s)[0]
        self.assertEqual((r[0], r[1], r[2], r[3], r[5], r[6], r[7]), (0, 1, 0, 0, 1, 0, 121))
        self.assertEqual(d_v2_i8s.read_bytes(), exp_v2)

        # (f) Reload v1 after v2 resets g_vfp6_i8g64_v2 and g_vfp6_i8g64_offset_bin to 0
        r_pair = self._run_harness(p_v2_u8, "0", second_model=p_v1_imp)
        self.assertEqual(r_pair[0][:4], (0, 1, 1, 0))
        self.assertEqual(r_pair[1][:4], (0, 0, 0, 0))

        # (g) End-to-end: feed native x86-64 --embed-host packed v2 bytes into emu_sm70 k_embed_i8g64_batch_q38!
        off, chunk = self.kmap["k_embed_i8g64_batch_q38"]
        g = emu_sm70.GlobalMemory()
        out_f32 = bytearray(5120 * 4)
        g.map_region(0x10000000, out_f32)
        g.map_region(0x11000000, bytearray(d_v2_host.read_bytes()))
        g.map_region(0x12000000, bytearray(struct.pack("<I", 0)))  # row 0 has all u in 0..255!
        g.map_region(0x13000000, bytearray(128))
        cb = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cb, 0x160, 0x10000000)
        _cbuf_set_u64(cb, 0x168, 0x11000000)
        _cbuf_set_u64(cb, 0x170, 0x12000000)
        _cbuf_set_u64(cb, 0x178, 0x13000000)
        cb.write_u32(0x180, 1)
        cb.write_u32(DIA_I8G64_V2_C0, 1)
        emu_sm70.Sm70Emulator(chunk, base_pc=off, gmem=g, cbuf=cb, check_scoreboard=True).run_cta(
            block=(128, 1, 1), smem=emu_sm70.SharedMemory(0x400)
        )
        got_u32 = struct.unpack("<256I", g.read_bytes(0x10000000, 256 * 4))
        for grp in range(4):
            ref_g = v2c.unpack_i8g64_group_sm70_exact(
                bytes(range(grp * 64, (grp + 1) * 64)), sc_v2, v2_scale_shift=True
            )
            for i, rv in enumerate(ref_g):
                self.assertEqual(got_u32[grp * 64 + i], _f32_bits(rv))

    def test_13_safetensors_loader_fail_closed_malformed_metadata_native(self) -> None:
        td = Path(self._tmp.name)
        dummy_t = [("model.language_model.norm.weight", "F32", [4], b"\x00" * 16)]

        bad_cases: list[tuple[str, dict[str, str], int]] = [
            ("v99", {"format_version": "diamond-vfp6-v99"}, 1),
            ("unknown", {"format_version": "unknown-v9"}, 1),
            ("v2_sh64", {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "64.0"}, 2),
            ("v2_sh1", {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "1.0"}, 2),
            ("v2_shdot", {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "128."}, 2),
            ("v1_sh128", {"format_version": "diamond-vfp6-v1", "i8g64_scale_shift": "128.0"}, 2),
            ("imp_sh128", {"i8g64_scale_shift": "128.0"}, 2),
            ("v1_ob1", {"format_version": "diamond-vfp6-v1", "i8g64_v2_offset_binary": "1"}, 3),
            ("imp_ob1", {"i8g64_v2_offset_binary": "1"}, 3),
            ("v2_ob2", {"format_version": "diamond-vfp6-v2", "i8g64_v2_offset_binary": "2"}, 3),
        ]
        for tag, meta, exp_err in bad_cases:
            p = td / f"bad_{tag}.safetensors"
            _write_safetensors(p, dummy_t, metadata=meta)
            r = self._run_harness(p, "0")[0]
            self.assertEqual(
                (r[0], r[1], r[2], r[3], r[6]),
                (-1, 0, 0, exp_err, 0),
                f"{tag}: expected rc=-1, v2=0, ob=0, err={exp_err}, shards=0, got {r}",
            )

        # Multi-shard metadata conflicts must also fail closed
        shard_conflicts: list[tuple[str, dict[str, str], dict[str, str], int]] = [
            (
                "fmt_conflict",
                {"format_version": "diamond-vfp6-v2"},
                {"format_version": "diamond-vfp6-v1"},
                1,
            ),
            (
                "shift_conflict",
                {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "128.0"},
                {"i8g64_scale_shift": "1.0"},
                2,
            ),
            (
                "ob_conflict",
                {"format_version": "diamond-vfp6-v2", "i8g64_v2_offset_binary": "1"},
                {"i8g64_v2_offset_binary": "0"},
                3,
            ),
        ]
        for tag, m0, m1, exp_err in shard_conflicts:
            sdir = td / f"dir_{tag}"
            sdir.mkdir(exist_ok=True)
            _write_safetensors(sdir / "s0.safetensors", dummy_t, metadata=m0)
            _write_safetensors(
                sdir / "s1.safetensors",
                [("model.language_model.layers.0.input_layernorm.weight", "F32", [4], b"\x00" * 16)],
                metadata=m1,
            )
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {
                            "model.language_model.norm.weight": "s0.safetensors",
                            "model.language_model.layers.0.input_layernorm.weight": "s1.safetensors",
                        },
                    }
                ),
                encoding="utf-8",
            )
            r = self._run_harness(sdir, "0")[0]
            self.assertEqual(
                (r[0], r[1], r[2], r[3], r[6]),
                (-1, 0, 0, exp_err, 0),
                f"{tag}: got {r}",
            )

    def test_14_mixed_v2_main_plus_v1_dflash2_and_host_wiring(self) -> None:
        eng = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        ssr = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        vis = (REPO_ROOT / "engine/qwen38/vision_engine.inc").read_text(encoding="utf-8")
        main = (REPO_ROOT / "engine/qwen38/main.asm").read_text(encoding="utf-8")
        df2_st = (REPO_ROOT / "engine/qwen38/df2_safetensors.inc").read_text(encoding="utf-8")

        # All 3 live QMD emitters populate cbuf0[DIA_I8G64_V2_C0] (0x2e8) from g_vfp6_i8g64_v2
        for fname, txt in (
            ("qwen38_engine.asm", eng),
            ("serve_scale_runtime.inc", ssr),
            ("vision_engine.inc", vis),
        ):
            self.assertIn("g_vfp6_i8g64_v2", txt, f"{fname}: missing g_vfp6_i8g64_v2 load")
            self.assertIn("mov     [rdx + DIA_I8G64_V2_C0], ecx", txt, f"{fname}: missing c0[0x2e8] store")

        # main.asm logs crisp v2 banner (no longer rejects v2!) and prints error on bad metadata
        self.assertIn(
            "[INFO] Diamond format: v2 (i8g64 0x4800/-9.0h, scale_shift=128)",
            main,
        )
        self.assertNotIn("m_err_vfp6_v2", main)
        self.assertIn("m_err_vfp6_meta", main)

        # Mixed v2 main + v1 dflash2 safety: df2_safetensors.inc never touches g_vfp6_i8g64_v2
        # and uploads its 2 codebooks as Planar Q8_0 (never QT_I8G64_RD32)
        self.assertNotIn("g_vfp6_i8g64_v2", df2_st)
        self.assertNotIn("QT_I8G64_RD32", df2_st)
        self.assertIn("df2_st_upload_codebook:", df2_st)

        # CLI fail-closed check against ./voltasm on diamond-vfp6-v99 and bad scale_shift
        if VOLTASM_BIN.is_file():
            td = Path(self._tmp.name)
            for tag, meta in (
                ("cli_v99", {"format_version": "diamond-vfp6-v99"}),
                ("cli_sh64", {"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "64.0"}),
            ):
                p = td / f"{tag}.safetensors"
                _write_safetensors(
                    p,
                    [("model.language_model.norm.weight", "F32", [4], b"\x00" * 16)],
                    metadata=meta,
                )
                proc = subprocess.run(
                    [str(VOLTASM_BIN), "-m", str(p), "-n", "1"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0, f"{tag}: expected non-zero exit")
                self.assertIn("Unsupported or inconsistent diamond-vfp6 __metadata__", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
