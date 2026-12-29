# SPDX-License-Identifier: MIT
"""Zero-GPU tests for --single-card (TP=1) execution mode and local-only SM70 kernels:

1. Strict tail-append .rodata prefix immutability (1,752,320 B prefix SHA-256
   identical to the 201-kernel baseline) and relative include adjacency.
2. Static SM70 invariants on all 3 new local-only kernels in kernels_tp1_sm70.asm:
   - exact 128-bit codec round-trip, register & L0I$ budgets, SMEM < 0x400
   - 0 hazard errors & 0 warnings
   - zero system-scope NVLink instructions (MEMBAR.SYS, STG.E.STRONG.SYS, LDG.E.EF.SYS)
3. SM70 SASS emulator tests (check_scoreboard=True):
   - k_tp1_f16_res_rmsnorm_sm70 (block=640, 20w): 0-ULP bit-exact parity vs
     k_nvlink_ar_f16_res_rmsnorm_f16_v2_640 across B=1 and B=256 (sampled CTAs),
     part1_va=0 single-partial mode (with B_imm), negative/zero inputs,
     >4 GiB high VAs, and B=0 early exit.
   - k_tp1_f16_res_rmsnorm_b8_sm70 (block=512, 16w): 0-ULP bit-exact parity vs
     k_nvlink_ar_f16_res_rmsnorm_b8_sm70 across B=1, 3, 8, part1_va=0 mode,
     negative/zero inputs, >4 GiB high VAs, and B=0 early exit.
   - k_tp1_f32_res_rmsnorm_b8_sm70 (block=256, 8w): 0-ULP bit-exact parity vs
     k_nvlink_ar_f32_res_rmsnorm_b8_sm70 across B=1, 3, residual-only mode
     (out_f16_va=0), prefill L63 last_only mode (flags=1), part1_va=0 mode,
     >4 GiB high VAs, and B=0 early exit (flags=0 and flags=1).
4. CPU-only CLI tests on ./voltasm (exit strictly before opening /dev/nvidia*):
   - --help advertises --single-card and --gpu N without opaque internal labels.
   - --gpu rejects missing, negative, out-of-range (>15), non-numeric values,
     and requires --single-card.
   - Fail-closed validation rejects every unsupported --single-card combo and GGUF.
5. Native Linux x86-64 harness verifying st_vfp6_upload_tp1_split (0 GPU-1 calls,
   SH_FULL shared once with 0 B duplication, byte-exact sharded halves vs
   st_vfp6_upload_tp2(2), independent GDN ALPHA+BETA contiguity on both halves,
   --embed-host sharing) and st_vfp6_needs_wf16_dq (0 when fused, 1 when mixed).
6. Static host-wiring assertions for TP=1 initialization, VRAM sizing, and chunking.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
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

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
BIN_PATH = REPO_ROOT / "voltasm"
ST_OBJ_PATH = REPO_ROOT / "build" / "safetensors_vfp6.o"
DF2_OBJ_PATH = REPO_ROOT / "build" / "gguf_dflash2.o"

BASELINE_PREFIX_BYTES = 1752320
BASELINE_PREFIX_SLOTS = 109520
BASELINE_PREFIX_SHA256 = "1b2c1364709f8e4527683157a5e591ec28c580de888972aaa944c2e8c8622e46"

DIM = 5120
SMEM_BYTES = 0x400
NEW_KERNELS = (
    ("k_tp1_f16_res_rmsnorm_sm70", 43),
    ("k_tp1_f16_res_rmsnorm_b8_sm70", 43),
    ("k_tp1_f32_res_rmsnorm_b8_sm70", 51),
)
IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")


def _find_nasm() -> str:
    env_nasm = os.environ.get("NASM")
    if env_nasm and shutil.which(env_nasm):
        return env_nasm
    for cand in ("nasm", str(Path.home() / ".local" / "bin" / "nasm")):
        found = shutil.which(cand)
        if found:
            return found
    return ""


def _read_rodata(obj: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        subprocess.run(
            ["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(tmp)],
            check=True,
            capture_output=True,
        )
        return tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)


def _f32_to_f16_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _f16_bytes_to_f32(buf: bytes) -> list[float]:
    n = len(buf) // 2
    return [float(x) for x in struct.unpack(f"<{n}e", buf)]


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _unpack_f32(buf: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(buf) // 4}f", buf))


def _ref_rmsnorm_f16(x_vals: list[float], w_vals: list[float]) -> list[float]:
    ss = sum(v * v for v in x_vals)
    scale = 1.0 / math.sqrt(ss / DIM + 1e-6)
    out_f16 = struct.pack(f"<{DIM}e", *[x_vals[i] * scale * w_vals[i] for i in range(DIM)])
    return _f16_bytes_to_f32(out_f16)


def _make_cbuf(cb0: bytes) -> emu_sm70.ConstantMemory:
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    return cbuf


def _run_ctas(
    code: bytes,
    block_x: int,
    cta_xs: list[int],
    cb0: bytes,
    gmem: emu_sm70.GlobalMemory,
    *,
    check_scoreboard: bool = True,
) -> None:
    cbuf = _make_cbuf(cb0)
    sim = emu_sm70.Sm70Emulator(
        code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=SMEM_BYTES,
        check_scoreboard=check_scoreboard,
    )
    for cx in cta_xs:
        sim.run_cta((block_x, 1, 1), (cx, 0, 0))


def _gen_f16_safe(rng: random.Random, n: int, mode: str) -> list[float]:
    if mode == "zeros":
        return [0.0] * n
    if mode == "negative":
        return [-rng.uniform(0.05, 3.0) for _ in range(n)]
    return [rng.uniform(-4.0, 4.0) for _ in range(n)]


def _build_synthetic_st(path: Path, *, mixed_att_q: bool = False) -> None:
    """Write a compact valid 64-layer Diamond .safetensors checkpoint (< 300 KiB)."""
    tensors: list[tuple[str, str, list[int], bytes]] = []

    def add(name: str, dtype: str, shape: list[int], seed: int, nbytes: int) -> None:
        buf = bytearray(nbytes)
        h = hashlib.blake2b(struct.pack("<II", seed, nbytes) + name.encode(), digest_size=64).digest()
        for i in range(0, nbytes, 64):
            take = min(64, nbytes - i)
            if i == 0:
                buf[i : i + take] = h[:take]
            else:
                k = (i // 64) & 0xFF
                buf[i : i + take] = bytes((h[j] ^ ((k * 37 + j * 13) & 0xFF)) for j in range(take))
        tensors.append((name, dtype, shape, bytes(buf)))

    # Globals
    add("token_embd.weight", "F16", [4, 4], 1, 32)
    add("output_norm.weight", "F32", [4], 2, 16)
    add("output.weight.i8g64", "U8", [4, 1, 8448], 3, 4 * 8448)
    perm_bytes = struct.pack("<64I", *[1000 + i * 7 for i in range(64)])
    tensors.append(("perm_to_vocab", "U32", [64], perm_bytes))

    for lay in range(64):
        p = f"blk.{lay}."
        add(p + "attn_norm.weight", "F32", [4], 100 + lay * 16, 16)
        add(p + "post_attention_norm.weight", "F32", [4], 101 + lay * 16, 16)
        if lay == 0:
            # Test pre-packed QT_I3G128_RD32 + QT_I8G64_RD32 single on GDN layer 0
            add(p + "ffn_gate.weight.i3g128", "U8", [2, 1, 3200], 200, 2 * 3200)
            add(p + "ffn_up.weight.i3g128", "U8", [2, 1, 3200], 201, 2 * 3200)
            add(p + "ffn_down.weight.i8g64", "U8", [1, 2, 8448], 202, 2 * 8448)
            add(p + "attn_qkv.weight.i3g128", "U8", [10, 1, 3200], 203, 10 * 3200)
            add(p + "attn_gate.weight.i3g128", "U8", [6, 1, 3200], 204, 6 * 3200)
            add(p + "ssm_out.weight.i8g64", "U8", [1, 6, 8448], 205, 6 * 8448)
            add(p + "ssm_alpha.weight", "F16", [6, 128], 206, 6 * 128 * 2)
            add(p + "ssm_beta.weight", "F16", [6, 128], 207, 6 * 128 * 2)
            add(p + "ssm_conv1d.weight", "F32", [10240, 4], 208, 163840)
            add(p + "ssm_a", "F32", [48], 209, 192)
            add(p + "ssm_dt.bias", "F32", [48], 210, 192)
            add(p + "ssm_norm.weight", "F32", [8], 211, 32)
        elif lay == 3:
            # Test pre-packed QT_VFP6_RD32 (and optional mixed QT_I8G64_RD32 on attn_q)
            add(p + "ffn_gate.weight.vfp6", "U8", [2, 1, 6400], 300, 2 * 6400)
            add(p + "ffn_up.weight.vfp6", "U8", [2, 1, 6400], 301, 2 * 6400)
            add(p + "ffn_down.weight.vfp6", "U8", [1, 2, 6400], 302, 2 * 6400)
            if mixed_att_q:
                add(p + "attn_q.weight.i8g64", "U8", [2, 1, 8448], 303, 2 * 8448)
            else:
                add(p + "attn_q.weight.vfp6", "U8", [2, 1, 6400], 303, 2 * 6400)
            add(p + "attn_k.weight.vfp6", "U8", [2, 1, 6400], 304, 2 * 6400)
            add(p + "attn_v.weight.vfp6", "U8", [2, 1, 6400], 305, 2 * 6400)
            add(p + "attn_output.weight.i8g64", "U8", [1, 2, 8448], 306, 2 * 8448)
            add(p + "attn_q_norm.weight", "F32", [8], 307, 32)
            add(p + "attn_k_norm.weight", "F32", [8], 308, 32)
        else:
            add(p + "ffn_gate.weight", "F16", [2, 4], 400 + lay * 16, 16)
            add(p + "ffn_up.weight", "F16", [2, 4], 401 + lay * 16, 16)
            add(p + "ffn_down.weight", "F16", [2, 4], 402 + lay * 16, 16)
            if lay % 4 != 3:
                add(p + "attn_qkv.weight", "F16", [10, 2], 403 + lay * 16, 40)
                add(p + "attn_gate.weight", "F16", [6, 2], 404 + lay * 16, 24)
                add(p + "ssm_out.weight", "F16", [2, 6], 405 + lay * 16, 24)
                add(p + "ssm_alpha.weight", "F16", [6, 2], 406 + lay * 16, 24)
                add(p + "ssm_beta.weight", "F16", [6, 2], 407 + lay * 16, 24)
                add(p + "ssm_conv1d.weight", "F32", [4, 4], 408 + lay * 16, 64)
                add(p + "ssm_a", "F32", [6], 409 + lay * 16, 24)
                add(p + "ssm_dt.bias", "F32", [6], 410 + lay * 16, 24)
                add(p + "ssm_norm.weight", "F32", [4], 411 + lay * 16, 16)
            else:
                add(p + "attn_q.weight", "F16", [2, 4], 403 + lay * 16, 16)
                add(p + "attn_k.weight", "F16", [2, 4], 404 + lay * 16, 16)
                add(p + "attn_v.weight", "F16", [2, 4], 405 + lay * 16, 16)
                add(p + "attn_output.weight", "F16", [2, 4], 406 + lay * 16, 16)
                add(p + "attn_q_norm.weight", "F32", [4], 407 + lay * 16, 16)
                add(p + "attn_k_norm.weight", "F32", [4], 408 + lay * 16, 16)

    header: dict[str, object] = {
        "__metadata__": {
            "format_version": "diamond-vfp6-v3",
            "i8g64_scale_shift": "128.0",
            "i8g64_v2_offset_binary": "1",
        }
    }
    off = 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    pad = (8 - (len(hdr_bytes) & 7)) & 7
    hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, data in tensors:
            f.write(data)


@unittest.skipUnless(
    OBJ_PATH.is_file() and shutil.which("objcopy"),
    "requires built build/kernels_all_q38.o and objcopy",
)
class TestTp1RodataAndStaticSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rodata = _read_rodata(OBJ_PATH)
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def test_rodata_prefix_byte_identical(self) -> None:
        self.assertGreater(len(self.rodata), BASELINE_PREFIX_BYTES)
        self.assertEqual(len(self.rodata) % 256, 0)
        prefix = self.rodata[:BASELINE_PREFIX_BYTES]
        self.assertEqual(hashlib.sha256(prefix).hexdigest(), BASELINE_PREFIX_SHA256)

    def test_include_relative_adjacency(self) -> None:
        src = (REPO_ROOT / "engine" / "kernels" / "kernels_all_q38.asm").read_text(encoding="utf-8")
        includes = re.findall(r'^%include\s+"([^"]+)"', src, flags=re.MULTILINE)
        self.assertIn("kernels_diamond_v3_decode_sm70.asm", includes)
        self.assertIn("kernels_tp1_sm70.asm", includes)
        idx_prev = includes.index("kernels_diamond_v3_decode_sm70.asm")
        idx_new = includes.index("kernels_tp1_sm70.asm")
        self.assertEqual(idx_new, idx_prev + 1)

    def test_static_invariants_and_no_sys_scope(self) -> None:
        for name, max_reg_limit in NEW_KERNELS:
            with self.subTest(kernel=name):
                self.assertIn(name, self.kernels)
                entry = self.kernels[name]
                self.assertGreaterEqual(entry.offset, BASELINE_PREFIX_BYTES)
                self.assertEqual(entry.offset % 256, 0)

                raw = entry.code
                insns = list(codec.instructions(raw, base=0, arch="SM70"))
                self.assertGreater(len(insns), 32)
                self.assertLess(len(insns), 768)

                # Exact 128-bit SM70 codec round-trip
                text = "\n".join(i.text("SM70") for i in insns)
                self.assertEqual(codec.assemble(text, arch="SM70", base=0), raw)

                # Local-only guarantee: zero NVLink barriers, system-sync/bypass ops, or watchdog timers
                self.assertNotIn("MEMBAR", text)
                self.assertNotIn(".STRONG", text)
                self.assertNotIn(".EF.", text)
                self.assertNotIn("ERRBAR", text)
                self.assertNotIn("CS2R", text)

                max_reg = -1
                for ins in insns:
                    self.assertNotEqual(ins.control.wr, 6)
                    self.assertNotEqual(ins.control.rd, 6)
                    eff = hazards.operands(ins)
                    self.assertEqual(eff.malformed, [])
                    rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
                    if rmask:
                        max_reg = max(max_reg, rmask.bit_length() - 1)
                    if ins.form.name.startswith(("LDS", "STS")):
                        off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                        self.assertGreaterEqual(off, 0)
                        self.assertLess(off, SMEM_BYTES)

                self.assertLessEqual(max_reg, max_reg_limit)
                findings = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
                self.assertEqual(findings, [], f"hazard findings in {name}: {findings}")


@unittest.skipUnless(OBJ_PATH.is_file(), "requires built build/kernels_all_q38.o")
class TestTp1KernelsEmulatorSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def test_prefill_f16_res_rmsnorm_bit_exact_and_edges(self) -> None:
        k_tp1 = self.kernels["k_tp1_f16_res_rmsnorm_sm70"].code
        k_ref = self.kernels["k_nvlink_ar_f16_res_rmsnorm_f16_v2_640"].code
        rng = random.Random(5701)

        w_vals = [rng.uniform(0.25, 2.0) for _ in range(DIM)]
        w_bytes = _pack_f32(w_vals)

        # 1) Dual-partial 0-ULP parity vs k_nvlink_ar_f16_res_rmsnorm_f16_v2_640 (B=1 and B=256 sampled)
        for batch, sample_ctas, base_va, mode in (
            (1, [0], 0x1000_0000, "normal"),
            (256, [0, 13, 255], 0x1_4000_0000, "normal"),
            (1, [0], 0x2000_0000, "negative"),
            (1, [0], 0x2000_0000, "zeros"),
        ):
            with self.subTest(batch=batch, base=hex(base_va), mode=mode):
                out_va = base_va + 0x0000_0000
                x_va = base_va + 0x0040_0000
                p0_va = base_va + 0x00C0_0000
                p1_va = base_va + 0x0100_0000
                w_va = base_va + 0x0140_0000
                st_va = base_va + 0x0141_0000
                my_flag = base_va + 0x0142_0000
                peer_flag = base_va + 0x0143_0000

                g_tp1 = emu_sm70.GlobalMemory()
                g_ref = emu_sm70.GlobalMemory()
                for g in (g_tp1, g_ref):
                    g.map_region(w_va, w_bytes, readonly=True, name="w")
                    # state_va[+16] = B, [+20] = call_seq (0)
                    g.map_region(st_va, struct.pack("<8I", 0, 0, 0, 0, batch, 0, 0, 0), name="state")
                # Pre-satisfy my_flag == expected_step (0*128 + 1 = 1) for reference AR kernel
                g_ref.map_region(my_flag, struct.pack("<I", 1) + bytes(60), name="my_flag")
                g_ref.map_region(peer_flag, bytes(64), name="peer_flag")

                for cx in sample_ctas:
                    xv = _pack_f32(_gen_f16_safe(rng, DIM, mode))
                    p0 = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, mode))
                    p1 = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, mode))
                    for g in (g_tp1, g_ref):
                        g.map_region(x_va + cx * DIM * 4, xv, name=f"x_{cx}")
                        g.map_region(p0_va + cx * DIM * 2, p0, readonly=True, name=f"p0_{cx}")
                        g.map_region(p1_va + cx * DIM * 2, p1, readonly=True, name=f"p1_{cx}")
                        g.map_region(out_va + cx * DIM * 2, b"\x5a" * (DIM * 2), name=f"out_{cx}")

                cb_tp1 = struct.pack("<QQQQQQI", out_va, x_va, p0_va, p1_va, w_va, st_va, 0)
                cb_ref = struct.pack(
                    "<QQQQQQQQQI",
                    out_va, x_va, p0_va, p1_va, w_va, st_va, my_flag, peer_flag, 0, 1,
                )
                _run_ctas(k_tp1, 640, sample_ctas, cb_tp1, g_tp1, check_scoreboard=True)
                _run_ctas(k_ref, 640, sample_ctas, cb_ref, g_ref, check_scoreboard=False)

                for cx in sample_ctas:
                    self.assertEqual(
                        g_tp1.read_raw(x_va + cx * DIM * 4, DIM * 4),
                        g_ref.read_raw(x_va + cx * DIM * 4, DIM * 4),
                    )
                    self.assertEqual(
                        g_tp1.read_raw(out_va + cx * DIM * 2, DIM * 2),
                        g_ref.read_raw(out_va + cx * DIM * 2, DIM * 2),
                    )

        # 2) Single-partial (part1_va == 0) + state_va == 0 (B_imm = 1)
        g = emu_sm70.GlobalMemory()
        out_va, x_va, p0_va, w_va = 0x1_8000_0000, 0x1_8001_0000, 0x1_8002_0000, 0x1_8003_0000
        xv = _unpack_f32(_pack_f32(_gen_f16_safe(rng, DIM, "normal")))
        p0_raw = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, "normal"))
        p0_f32 = _f16_bytes_to_f32(p0_raw)
        g.map_region(out_va, DIM * 2, name="out")
        g.map_region(x_va, _pack_f32(xv), name="x")
        g.map_region(p0_va, p0_raw, readonly=True, name="p0")
        g.map_region(w_va, w_bytes, readonly=True, name="w")
        cb_sp = struct.pack("<QQQQQQI", out_va, x_va, p0_va, 0, w_va, 0, 1)
        _run_ctas(k_tp1, 640, [0], cb_sp, g, check_scoreboard=True)
        got_x = _unpack_f32(g.read_raw(x_va, DIM * 4))
        exp_x = [struct.unpack("<f", struct.pack("<f", xv[i] + p0_f32[i]))[0] for i in range(DIM)]
        self.assertEqual(got_x, exp_x)
        got_y = _f16_bytes_to_f32(g.read_raw(out_va, DIM * 2))
        exp_y = _ref_rmsnorm_f16(exp_x, w_vals)
        max_diff = max(abs(a - b) for a, b in zip(got_y, exp_y))
        self.assertLessEqual(max_diff, 4e-3)

        # 3) B == 0 early exit (zero memory touched)
        g0 = emu_sm70.GlobalMemory()
        canary = b"\xa5" * (DIM * 4)
        g0.map_region(x_va, canary, name="x")
        cb_z = struct.pack("<QQQQQQI", out_va, x_va, p0_va, 0, w_va, 0, 0)
        _run_ctas(k_tp1, 640, [0], cb_z, g0, check_scoreboard=True)
        self.assertEqual(g0.read_raw(x_va, DIM * 4), canary)

    def test_decode_b8_f16_res_rmsnorm_bit_exact_and_edges(self) -> None:
        k_tp1 = self.kernels["k_tp1_f16_res_rmsnorm_b8_sm70"].code
        k_ref = self.kernels["k_nvlink_ar_f16_res_rmsnorm_b8_sm70"].code
        rng = random.Random(5702)
        w_vals = [rng.uniform(0.3, 1.8) for _ in range(DIM)]
        w_bytes = _pack_f32(w_vals)

        for batch, ctas, base_va, mode in (
            (1, [0], 0x1000_0000, "normal"),
            (3, [0, 1, 2], 0x1_5000_0000, "normal"),
            (8, [0, 7], 0x1_6000_0000, "negative"),
            (1, [0], 0x3000_0000, "zeros"),
        ):
            with self.subTest(batch=batch, base=hex(base_va), mode=mode):
                out_va = base_va + 0x0000_0000
                x_va = base_va + 0x0008_0000
                p0_va = base_va + 0x0010_0000
                p1_va = base_va + 0x0018_0000
                w_va = base_va + 0x0020_0000
                st_va = base_va + 0x0021_0000
                g_tp1 = emu_sm70.GlobalMemory()
                g_ref = emu_sm70.GlobalMemory()
                for g in (g_tp1, g_ref):
                    g.map_region(w_va, w_bytes, readonly=True, name="w")
                    g.map_region(st_va, struct.pack("<8I", 0, 0, 0, 0, batch, 0, 0, 0), name="state")
                for cx in ctas:
                    xv = _pack_f32(_gen_f16_safe(rng, DIM, mode))
                    p0 = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, mode))
                    p1 = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, mode))
                    for g in (g_tp1, g_ref):
                        g.map_region(out_va + cx * DIM * 2, b"\x5a" * (DIM * 2), name=f"out_{cx}")
                        g.map_region(x_va + cx * DIM * 4, xv, name=f"x_{cx}")
                        g.map_region(p0_va + cx * DIM * 2, p0, readonly=True, name=f"p0_{cx}")
                        g.map_region(p1_va + cx * DIM * 2, p1, readonly=True, name=f"p1_{cx}")

                cb_tp1 = struct.pack("<QQQQQQI", out_va, x_va, p0_va, p1_va, w_va, st_va, 0)
                # Reference kernel skips barrier when my_flag_va (0x190) == 0, tap_mode (0x1b8) == 0
                cb_ref = struct.pack(
                    "<QQQQQQQQQIIQII",
                    out_va, x_va, p0_va, p1_va, w_va, st_va, 0, 0, 0, 1, 0, 0, 0, 0,
                )
                _run_ctas(k_tp1, 512, ctas, cb_tp1, g_tp1, check_scoreboard=True)
                _run_ctas(k_ref, 512, ctas, cb_ref, g_ref, check_scoreboard=False)
                for cx in ctas:
                    self.assertEqual(
                        g_tp1.read_raw(x_va + cx * DIM * 4, DIM * 4),
                        g_ref.read_raw(x_va + cx * DIM * 4, DIM * 4),
                    )
                    self.assertEqual(
                        g_tp1.read_raw(out_va + cx * DIM * 2, DIM * 2),
                        g_ref.read_raw(out_va + cx * DIM * 2, DIM * 2),
                    )

        # Single-partial (part1_va == 0) + B_imm=1 + B==0 exit
        g = emu_sm70.GlobalMemory()
        out_va, x_va, p0_va, w_va = 0x1_9000_0000, 0x1_9001_0000, 0x1_9002_0000, 0x1_9003_0000
        xv = _unpack_f32(_pack_f32(_gen_f16_safe(rng, DIM, "normal")))
        p0_raw = _f32_to_f16_bytes(_gen_f16_safe(rng, DIM, "normal"))
        p0_f32 = _f16_bytes_to_f32(p0_raw)
        g.map_region(out_va, DIM * 2, name="out")
        g.map_region(x_va, _pack_f32(xv), name="x")
        g.map_region(p0_va, p0_raw, readonly=True, name="p0")
        g.map_region(w_va, w_bytes, readonly=True, name="w")
        cb_sp = struct.pack("<QQQQQQI", out_va, x_va, p0_va, 0, w_va, 0, 1)
        _run_ctas(k_tp1, 512, [0], cb_sp, g, check_scoreboard=True)
        got_x = _unpack_f32(g.read_raw(x_va, DIM * 4))
        exp_x = [struct.unpack("<f", struct.pack("<f", xv[i] + p0_f32[i]))[0] for i in range(DIM)]
        self.assertEqual(got_x, exp_x)
        got_y = _f16_bytes_to_f32(g.read_raw(out_va, DIM * 2))
        exp_y = _ref_rmsnorm_f16(exp_x, w_vals)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(got_y, exp_y)), 4e-3)

        g0 = emu_sm70.GlobalMemory()
        canary = b"\x5c" * (DIM * 4)
        g0.map_region(x_va, canary, name="x")
        _run_ctas(k_tp1, 512, [0], struct.pack("<QQQQQQI", out_va, x_va, p0_va, 0, w_va, 0, 0), g0)
        self.assertEqual(g0.read_raw(x_va, DIM * 4), canary)

    def test_l63_f32_res_rmsnorm_bit_exact_and_modes(self) -> None:
        k_tp1 = self.kernels["k_tp1_f32_res_rmsnorm_b8_sm70"].code
        k_ref = self.kernels["k_nvlink_ar_f32_res_rmsnorm_b8_sm70"].code
        rng = random.Random(5703)
        w_vals = [rng.uniform(0.2, 2.2) for _ in range(DIM)]
        w_bytes = _pack_f32(w_vals)

        # 1) Dual-partial + RMSNorm 0-ULP parity vs k_nvlink_ar_f32_res_rmsnorm_b8_sm70
        for batch, base_va in ((1, 0x1000_0000), (3, 0x1_A000_0000)):
            with self.subTest(batch=batch, base=hex(base_va)):
                out_va = base_va + 0x0000_0000
                x_va = base_va + 0x0004_0000
                p0_va = base_va + 0x000C_0000
                p1_va = base_va + 0x0014_0000
                w_va = base_va + 0x001C_0000
                st_va = base_va + 0x001D_0000
                g_tp1 = emu_sm70.GlobalMemory()
                g_ref = emu_sm70.GlobalMemory()
                p0_all = _pack_f32([rng.gauss(0.0, 1.5) for _ in range(batch * DIM)])
                p1_all = _pack_f32([rng.gauss(0.0, 1.5) for _ in range(batch * DIM)])
                x_all = _pack_f32([rng.gauss(0.0, 2.0) for _ in range(batch * DIM)])
                for g in (g_tp1, g_ref):
                    g.map_region(out_va, b"\x5a" * (batch * DIM * 2), name="out")
                    g.map_region(w_va, w_bytes, readonly=True, name="w")
                    g.map_region(st_va, struct.pack("<8I", 0, 0, 0, 0, batch, 0, 0, 0), name="state")
                    g.map_region(x_va, x_all, name="x")
                    g.map_region(p0_va, p0_all, readonly=True, name="p0")
                    g.map_region(p1_va, p1_all, readonly=True, name="p1")
                cb_tp1 = struct.pack("<QQQQQQII", out_va, x_va, p0_va, p1_va, w_va, st_va, 0, 0)
                cb_ref = struct.pack("<QQQQQQQQI", out_va, x_va, p0_va, p1_va, w_va, st_va, 0, 0, 128)
                ctas = list(range(batch))
                _run_ctas(k_tp1, 256, ctas, cb_tp1, g_tp1, check_scoreboard=True)
                _run_ctas(k_ref, 256, ctas, cb_ref, g_ref, check_scoreboard=False)
                self.assertEqual(g_tp1.read_raw(x_va, batch * DIM * 4), g_ref.read_raw(x_va, batch * DIM * 4))
                self.assertEqual(g_tp1.read_raw(out_va, batch * DIM * 2), g_ref.read_raw(out_va, batch * DIM * 2))

        # 2) Residual-only (out_f16_va=0, norm_w_va=0, flags=0)
        g_ro = emu_sm70.GlobalMemory()
        x_va, p0_va, p1_va, st_va = 0x1_B000_0000, 0x1_B008_0000, 0x1_B010_0000, 0x1_B018_0000
        xv = _unpack_f32(_pack_f32([rng.gauss(0.0, 1.0) for _ in range(2 * DIM)]))
        p0 = _unpack_f32(_pack_f32([rng.gauss(0.0, 1.0) for _ in range(2 * DIM)]))
        p1 = _unpack_f32(_pack_f32([rng.gauss(0.0, 1.0) for _ in range(2 * DIM)]))
        g_ro.map_region(x_va, _pack_f32(xv), name="x")
        g_ro.map_region(p0_va, _pack_f32(p0), readonly=True, name="p0")
        g_ro.map_region(p1_va, _pack_f32(p1), readonly=True, name="p1")
        g_ro.map_region(st_va, struct.pack("<8I", 0, 0, 0, 0, 2, 0, 0, 0), name="state")
        cb_ro = struct.pack("<QQQQQQII", 0, x_va, p0_va, p1_va, 0, st_va, 0, 0)
        _run_ctas(k_tp1, 256, [0, 1], cb_ro, g_ro, check_scoreboard=True)
        got = _unpack_f32(g_ro.read_raw(x_va, 2 * DIM * 4))
        for i in range(2 * DIM):
            s = struct.unpack("<f", struct.pack("<f", p0[i] + p1[i]))[0]
            e = struct.unpack("<f", struct.pack("<f", xv[i] + s))[0]
            self.assertEqual(got[i], e)

        # 3) Prefill L63 last_only (out_f16_va=0, flags=1, B=5) -> updates ONLY row 4; CTA 1 exits
        g_lo = emu_sm70.GlobalMemory()
        batch = 5
        xv5 = _pack_f32([float(i % 97) * 0.25 for i in range(batch * DIM)])
        p0_5 = _pack_f32([1.5] * (batch * DIM))
        p1_5 = _pack_f32([-0.25] * (batch * DIM))
        g_lo.map_region(x_va, xv5, name="x")
        g_lo.map_region(p0_va, p0_5, readonly=True, name="p0")
        g_lo.map_region(p1_va, p1_5, readonly=True, name="p1")
        g_lo.map_region(st_va, struct.pack("<8I", 0, 0, 0, 0, batch, 0, 0, 0), name="state")
        cb_lo = struct.pack("<QQQQQQII", 0, x_va, p0_va, p1_va, 0, st_va, 1, 0)
        _run_ctas(k_tp1, 256, [0, 1], cb_lo, g_lo, check_scoreboard=True)
        self.assertEqual(g_lo.read_raw(x_va, 4 * DIM * 4), xv5[: 4 * DIM * 4])
        row4_got = _unpack_f32(g_lo.read_raw(x_va + 4 * DIM * 4, DIM * 4))
        row4_in = _unpack_f32(xv5[4 * DIM * 4 :])
        self.assertEqual(row4_got, [v + 1.25 for v in row4_in])

        # 4) Single-partial (part1_va=0) + B_imm=1 + out_f16_va!=0
        g_sp = emu_sm70.GlobalMemory()
        out_va, w_va = 0x1_B020_0000, 0x1_B024_0000
        xv1 = _unpack_f32(_pack_f32([rng.gauss(0.0, 1.2) for _ in range(DIM)]))
        p0_1 = _unpack_f32(_pack_f32([rng.gauss(0.0, 0.8) for _ in range(DIM)]))
        g_sp.map_region(out_va, DIM * 2, name="out")
        g_sp.map_region(x_va, _pack_f32(xv1), name="x")
        g_sp.map_region(p0_va, _pack_f32(p0_1), readonly=True, name="p0")
        g_sp.map_region(w_va, w_bytes, readonly=True, name="w")
        cb_sp = struct.pack("<QQQQQQII", out_va, x_va, p0_va, 0, w_va, 0, 0, 1)
        _run_ctas(k_tp1, 256, [0], cb_sp, g_sp, check_scoreboard=True)
        got_x1 = _unpack_f32(g_sp.read_raw(x_va, DIM * 4))
        exp_x1 = [struct.unpack("<f", struct.pack("<f", xv1[i] + p0_1[i]))[0] for i in range(DIM)]
        self.assertEqual(got_x1, exp_x1)
        got_y1 = _f16_bytes_to_f32(g_sp.read_raw(out_va, DIM * 2))
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(got_y1, _ref_rmsnorm_f16(exp_x1, w_vals))),
            4e-3,
        )

        # 5) B == 0 early exit (both flags=0 and flags=1)
        for flags in (0, 1):
            g0 = emu_sm70.GlobalMemory()
            canary = b"\x3c" * (DIM * 4)
            g0.map_region(x_va, canary, name="x")
            cb_z = struct.pack("<QQQQQQII", 0, x_va, p0_va, 0, 0, 0, flags, 0)
            _run_ctas(k_tp1, 256, [0], cb_z, g0, check_scoreboard=True)
            self.assertEqual(g0.read_raw(x_va, DIM * 4), canary)


@unittest.skipUnless(IS_LINUX_X64 and BIN_PATH.is_file(), "requires built Linux ./voltasm")
class TestTp1CliFailClosed(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(BIN_PATH), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_help_lists_single_card_and_gpu_cleanly(self) -> None:
        cp = self._run("--help")
        self.assertEqual(cp.returncode, 0)
        out = cp.stdout + cp.stderr
        self.assertIn("--single-card", out)
        self.assertIn("--gpu N", out)
        # No opaque internal Q## labels in --help
        self.assertIsNone(re.search(r"\bQ\d{2}\b", out))

    def test_gpu_flag_validation(self) -> None:
        for bad in (
            ("--single-card", "--gpu"),
            ("--single-card", "--gpu", "-1"),
            ("--single-card", "--gpu", "16"),
            ("--single-card", "--gpu", "99"),
            ("--single-card", "--gpu", "abc"),
            ("--single-card", "--gpu", ""),
        ):
            with self.subTest(args=bad):
                cp = self._run(*bad)
                self.assertNotEqual(cp.returncode, 0)
                self.assertIn("[ERR] --gpu:", cp.stdout + cp.stderr)

        # --gpu without --single-card must fail closed cleanly
        cp = self._run("-m", "dummy_dir", "--gpu", "0")
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("[ERR] --gpu requires --single-card", cp.stdout + cp.stderr)

    def test_single_card_fail_closed_matrix(self) -> None:
        combos = (
            ("--dflash2", "df2.gguf"),
            ("--df2-retrieve", "32k"),
            ("--dflash2", "df2_dir", "--spec-sass"),
            ("--dflash2", "df2_dir", "--spec-sass-tune", "out.spatch"),
            ("--dflash2", "df2_dir", "--bench-spec-sass"),
            ("--serve-slots", "2"),
            ("--batch-max", "2"),
            ("--loop-adapter", "adapter.dloop"),
            ("--bench-loop",),
            ("--bench-batch",),
            ("--bench-joint-spec", "2"),
            ("--hgca",),
            ("--bench-hgca",),
            ("--tp-asym", "auto"),
            ("--image", "img.ppm"),
            ("--mmproj", "mmproj.gguf"),
            ("--dump-vision-emb", "emb.bin"),
            ("--attn-dlsa",),
            ("--prefix-cache", "1024"),
        )
        for extra in combos:
            with self.subTest(extra=extra):
                cp = self._run("-m", "nonexistent_diamond_dir", "--single-card", "--gpu", "0", *extra)
                self.assertNotEqual(cp.returncode, 0)
                self.assertIn("[ERR] --single-card:", cp.stdout + cp.stderr)

        # GGUF checkpoint path must fail closed before opening any GPU
        cp = self._run("-m", "nonexistent_model.gguf", "--single-card")
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("[ERR] --single-card: GGUF", cp.stdout + cp.stderr)

        # GGUF DFlash2 drafter path must fail closed with clear GGUF drafter message
        cp = self._run("-m", "nonexistent_diamond_dir", "--single-card", "--dflash2", "draft.gguf")
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("[ERR] --single-card: GGUF DFlash2", cp.stdout + cp.stderr)

    def test_single_card_dflash2_flags_pass_early_validation(self) -> None:
        # Diamond safetensors DFlash2 + --frspec 1bit + --df2-flush-at + --sam + sampling
        # must pass the early --single-card CLI gate (failing only later when opening model file).
        cp = self._run(
            "-m", "nonexistent_diamond.safetensors",
            "--single-card", "--gpu", "0",
            "--dflash2", "nonexistent_df2_dir",
            "--frspec", "1bit",
            "--df2-flush-at", "16",
            "--sam", "--spec", "auto",
            "--temp", "0.7", "--seed", "42",
        )
        self.assertNotEqual(cp.returncode, 0)
        out = cp.stdout + cp.stderr
        self.assertNotIn("[ERR] --single-card:", out)
        self.assertNotIn("Usage: voltasm ", out)


@unittest.skipUnless(
    IS_LINUX_X64 and ST_OBJ_PATH.is_file() and bool(_find_nasm()) and bool(shutil.which("ld")),
    "requires Linux x86-64, build/safetensors_vfp6.o, nasm, and ld",
)
class TestTp1SafetensorsSplitUpload(unittest.TestCase):
    def test_split_upload_matches_tp2_with_zero_gpu1_calls(self) -> None:
        nasm = _find_nasm()
        harness_asm = r"""
bits 64
default rel

extern st_vfp6_load_dir, st_vfp6_upload_tp2, st_vfp6_upload_tp1_split
extern st_vfp6_needs_wf16_dq, st_vfp6_close
extern st_gpu_embd, st_gpu_out_norm, st_gpu_lmhead, st_gpu_perm_lut, st_gpu_layers

global _start, gpu_set_active, gpu_alloc, gpu_dma_copy, g_embed_host

%define POOL_SIZE (12 << 20)
%define GSLOT_TAB_BYTES ((4 * 2 + 2 * 64 * 16) * 16)

section .bss
alignb 64
g_embed_host:   resd 1
cur_gpu:        resd 1
gpu1_calls:     resq 1
mode_flag:      resq 1
pool_base:      resq 2
pool_off:       resq 2
out_hdr:        resq 8

section .text
gpu_set_active:
    mov     [rel cur_gpu], edi
    test    edi, edi
    jz      .gsa_ok
    inc     qword [rel gpu1_calls]
.gsa_ok:
    ret

gpu_alloc:
    ; rdi = size, rsi = flags
    push    rbx
    mov     rax, rdi
    add     rax, 4095
    and     rax, -4096
    mov     ebx, [rel cur_gpu]
    cmp     ebx, 1
    ja      .ga_fail
    lea     rcx, [rel pool_off]
    mov     rdx, [rcx + rbx*8]
    lea     r8, [rdx + rax]
    cmp     r8, POOL_SIZE
    ja      .ga_fail
    mov     [rcx + rbx*8], r8
    lea     rcx, [rel pool_base]
    mov     rax, [rcx + rbx*8]
    add     rax, rdx
    pop     rbx
    ret
.ga_fail:
    xor     eax, eax
    pop     rbx
    ret

gpu_dma_copy:
    ; rdi = dst, rsi = src, rdx = nbytes
    cld
    mov     rcx, rdx
    rep     movsb
    xor     eax, eax
    ret

_mmap_pool:
    mov     eax, 9                      ; SYS_mmap
    xor     edi, edi
    mov     rsi, POOL_SIZE
    mov     edx, 3                      ; PROT_RW
    mov     r10d, 0x22                  ; MAP_PRIVATE | MAP_ANON
    mov     r8, -1
    xor     r9d, r9d
    syscall
    ret

_write_all:
    ; rdi = fd, rsi = buf, rdx = len
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
.wa_lp:
    test    r13, r13
    jz      .wa_dn
    mov     eax, 1                      ; SYS_write
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    jle     .wa_dn
    add     r12, rax
    sub     r13, rax
    jmp     .wa_lp
.wa_dn:
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    ; argv: [1]=st_path, [2]=out_path, [3]=mode ('0'=tp2, '1'=tp1_split, '2'=tp1_split+eh)
    mov     r12, [rsp + 16]             ; st_path
    mov     r13, [rsp + 24]             ; out_path
    mov     rax, [rsp + 32]
    movzx   eax, byte [rax]
    sub     eax, '0'
    mov     [rel mode_flag], rax
    mov     dword [rel g_embed_host], 0
    cmp     eax, 2
    jne     .m_ok
    mov     dword [rel g_embed_host], 1
.m_ok:
    call    _mmap_pool
    mov     [rel pool_base + 0], rax
    call    _mmap_pool
    mov     [rel pool_base + 8], rax

    mov     rdi, r12
    call    st_vfp6_load_dir
    test    rax, rax
    js      .die
    call    st_vfp6_needs_wf16_dq
    mov     r14, rax

    cmp     qword [rel mode_flag], 0
    jne     .do_tp1
    mov     edi, 2
    call    st_vfp6_upload_tp2
    jmp     .up_dn
.do_tp1:
    call    st_vfp6_upload_tp1_split
.up_dn:
    mov     r15, rax
    call    st_vfp6_close

    mov     [rel out_hdr + 0], r15
    mov     [rel out_hdr + 8], r14
    mov     rax, [rel gpu1_calls]
    mov     [rel out_hdr + 16], rax
    mov     rax, [rel pool_base + 0]
    mov     [rel out_hdr + 24], rax
    mov     rax, [rel pool_off + 0]
    mov     [rel out_hdr + 32], rax
    mov     rax, [rel pool_base + 8]
    mov     [rel out_hdr + 40], rax
    mov     rax, [rel pool_off + 8]
    mov     [rel out_hdr + 48], rax

    mov     eax, 257                    ; SYS_openat
    mov     edi, -100
    mov     rsi, r13
    mov     edx, 0x241                  ; O_WRONLY | O_CREAT | O_TRUNC
    mov     r10d, 0644o
    syscall
    test    rax, rax
    js      .die
    mov     rbx, rax

    mov     rdi, rbx
    lea     rsi, [rel out_hdr]
    mov     edx, 64
    call    _write_all

    mov     rdi, rbx
    lea     rsi, [rel st_gpu_embd]
    mov     edx, GSLOT_TAB_BYTES
    call    _write_all

    mov     rdi, rbx
    mov     rsi, [rel pool_base + 0]
    mov     rdx, [rel pool_off + 0]
    call    _write_all

    mov     rdi, rbx
    mov     rsi, [rel pool_base + 8]
    mov     rdx, [rel pool_off + 8]
    call    _write_all

    mov     eax, 3
    mov     rdi, rbx
    syscall

    mov     eax, 231                    ; SYS_exit_group
    xor     edi, edi
    syscall
.die:
    mov     eax, 231
    mov     edi, 2
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            h_asm = tdp / "harness.asm"
            h_obj = tdp / "harness.o"
            h_bin = tdp / "harness"
            h_asm.write_text(harness_asm, encoding="utf-8")
            subprocess.run([nasm, "-Werror", "-f", "elf64", "-o", str(h_obj), str(h_asm)], check=True)
            subprocess.run(
                ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(h_bin), str(h_obj), str(ST_OBJ_PATH)],
                check=True,
            )

            st_fused = tdp / "fused.safetensors"
            st_mixed = tdp / "mixed.safetensors"
            _build_synthetic_st(st_fused, mixed_att_q=False)
            _build_synthetic_st(st_mixed, mixed_att_q=True)

            def run_mode(st_file: Path, mode: int):
                out_p = tdp / f"out_{st_file.stem}_{mode}.bin"
                subprocess.run([str(h_bin), str(st_file), str(out_p), str(mode)], check=True, timeout=15)
                blob = out_p.read_bytes()
                rc, needs_dq, g1_calls, b0, l0, b1, l1, _ = struct.unpack_from("<qqQQQQQQ", blob, 0)
                tab_sz = (4 * 2 + 2 * 64 * 16) * 16
                tab = blob[64 : 64 + tab_sz]
                p0 = blob[64 + tab_sz : 64 + tab_sz + l0]
                p1 = blob[64 + tab_sz + l0 : 64 + tab_sz + l0 + l1]
                return rc, needs_dq, g1_calls, b0, p0, b1, p1, tab

            def get_slot(tab: bytes, is_glob: bool, rank: int, lay: int, slot: int) -> tuple[int, int, int]:
                if is_glob:
                    off = (slot * 2 + rank) * 16
                else:
                    off = (8 + (rank * 64 + lay) * 16 + slot) * 16
                return struct.unpack_from("<QII", tab, off)

            def slice_bytes(va: int, nbytes: int, b0: int, p0: bytes, b1: int, p1: bytes) -> bytes:
                if b0 <= va < b0 + len(p0):
                    return p0[va - b0 : va - b0 + nbytes]
                if b1 <= va < b1 + len(p1):
                    return p1[va - b1 : va - b1 + nbytes]
                raise AssertionError(f"VA {hex(va)} outside mock GPU pools")

            r_tp2 = run_mode(st_fused, 0)
            r_tp1 = run_mode(st_fused, 1)
            r_tp1_eh = run_mode(st_fused, 2)
            r_mix = run_mode(st_mixed, 1)

            self.assertEqual(r_tp2[0], 0)
            self.assertEqual(r_tp1[0], 0)
            self.assertEqual(r_tp1_eh[0], 0)
            self.assertEqual(r_mix[0], 0)

            # st_vfp6_needs_wf16_dq accuracy
            self.assertEqual(r_tp1[1], 0)
            self.assertEqual(r_mix[1], 1)

            # Zero GPU-1 calls and zero GPU-1 allocations in single-card split mode!
            self.assertGreater(r_tp2[2], 0)
            self.assertEqual(r_tp1[2], 0)
            self.assertEqual(len(r_tp1[6]), 0)
            self.assertEqual(r_tp1_eh[2], 0)
            self.assertEqual(len(r_tp1_eh[6]), 0)

            # Replicated SH_FULL tensors MUST be aliased (0 B duplicated!)
            for gslot in (0, 1, 3):  # GL_EMBD, GL_OUT_NORM, GL_PERM_LUT
                s0 = get_slot(r_tp1[7], True, 0, 64, gslot)
                s1 = get_slot(r_tp1[7], True, 1, 64, gslot)
                self.assertEqual(s0, s1)
                self.assertNotEqual(s0[0], 0)
            # --embed-host also aliases GL_EMBD
            self.assertEqual(
                get_slot(r_tp1_eh[7], True, 0, 64, 0),
                get_slot(r_tp1_eh[7], True, 1, 64, 0),
            )

            # Byte-exact equality on globals (incl. EO-permuted GL_PERM_LUT & SH_FRSPEC_EO GL_LMHEAD!)
            for gslot, nbytes in ((0, 32), (1, 16), (2, 2 * 8448), (3, 256)):
                for rk in (0, 1):
                    v_tp2, qt_tp2, sb_tp2 = get_slot(r_tp2[7], True, rk, 64, gslot)
                    v_tp1, qt_tp1, sb_tp1 = get_slot(r_tp1[7], True, rk, 64, gslot)
                    self.assertEqual((qt_tp1, sb_tp1), (qt_tp2, sb_tp2))
                    self.assertEqual(
                        slice_bytes(v_tp1, nbytes, r_tp1[3], r_tp1[4], r_tp1[5], r_tp1[6]),
                        slice_bytes(v_tp2, nbytes, r_tp2[3], r_tp2[4], r_tp2[5], r_tp2[6]),
                    )

            # Layer 0 (GDN: I3G128 + I8G64 + transposed conv1d + alpha/beta contiguity)
            l0_checks = (
                (0, 16, True), (1, 16, True), (13, 32, True),
                (2, 3200, False), (3, 3200, False), (4, 8448, False),
                (5, 5 * 3200, False), (6, 3 * 3200, False), (7, 3 * 8448, False),
                (8, 3 * 128 * 2, False), (9, 3 * 128 * 2, False),
                (10, 81920, False), (11, 96, False), (12, 96, False),
            )
            for sl, nbytes, is_shared in l0_checks:
                s0 = get_slot(r_tp1[7], False, 0, 0, sl)
                s1 = get_slot(r_tp1[7], False, 1, 0, sl)
                if is_shared:
                    self.assertEqual(s0, s1)
                else:
                    self.assertNotEqual(s0[0], s1[0])
                for rk, st in ((0, s0), (1, s1)):
                    v_tp2, qt_tp2, sb_tp2 = get_slot(r_tp2[7], False, rk, 0, sl)
                    self.assertEqual((st[1], st[2]), (qt_tp2, sb_tp2))
                    self.assertEqual(
                        slice_bytes(st[0], nbytes, r_tp1[3], r_tp1[4], r_tp1[5], r_tp1[6]),
                        slice_bytes(v_tp2, nbytes, r_tp2[3], r_tp2[4], r_tp2[5], r_tp2[6]),
                    )

            # Layer 3 (Full-Attn: VFP6 + I8G64 + shared q/k norms)
            l3_checks = (
                (0, 16, True), (1, 16, True), (9, 32, True), (10, 32, True),
                (2, 6400, False), (3, 6400, False), (4, 6400, False),
                (5, 6400, False), (6, 6400, False), (7, 6400, False), (8, 8448, False),
            )
            for sl, nbytes, is_shared in l3_checks:
                s0 = get_slot(r_tp1[7], False, 0, 3, sl)
                s1 = get_slot(r_tp1[7], False, 1, 3, sl)
                if is_shared:
                    self.assertEqual(s0, s1)
                else:
                    self.assertNotEqual(s0[0], s1[0])
                for rk, st in ((0, s0), (1, s1)):
                    v_tp2, qt_tp2, sb_tp2 = get_slot(r_tp2[7], False, rk, 3, sl)
                    self.assertEqual((st[1], st[2]), (qt_tp2, sb_tp2))
                    self.assertEqual(
                        slice_bytes(st[0], nbytes, r_tp1[3], r_tp1[4], r_tp1[5], r_tp1[6]),
                        slice_bytes(v_tp2, nbytes, r_tp2[3], r_tp2[4], r_tp2[5], r_tp2[6]),
                    )

            # Verify independent GDN ALPHA+BETA contiguity on BOTH logical halves across all 48 GDN layers
            for lay in range(64):
                if lay % 4 == 3:
                    continue
                for rk in (0, 1):
                    va_a, _, sb_a = get_slot(r_tp1[7], False, rk, lay, 8)
                    va_b, _, _ = get_slot(r_tp1[7], False, rk, lay, 9)
                    step = ((sb_a * 2) + 255) & ~255
                    self.assertEqual(va_a + step, va_b)


@unittest.skipUnless(
    OBJ_PATH.is_file(),
    "requires built build/kernels_all_q38.o",
)
class TestTp1DFlash2TapAndGatherSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def test_contiguous_5layer_tap_and_even_odd_gather_bit_exact_vs_tp2(self) -> None:
        """TP=1 contiguous [B, 25600] tap capture (my_flag_va=0, tap_mode=1, stride=102400)
        followed by even/odd k_df2_ms_gather_f16_sm70 MUST match TP=2 split-tap + clamp 0-ULP!"""
        ar_code = self.kernels["k_nvlink_ar_f16_res_rmsnorm_b8_sm70"].code
        gather_code = self.kernels["k_df2_ms_gather_f16_sm70"].code
        clamp_code = self.kernels["k_pr7_tap_f32_to_f16_clamped_sm70"].code

        rng = random.Random(20261229)
        B = 3
        tap_offs_tp1 = (0, 20480, 40960, 61440, 81920)
        # TP=2 split tap layout: (rank0_off, rank0_mode, rank1_off, rank1_mode)
        tap_spec_tp2 = (
            (0, 1, None, 0),      # L5  -> rank 0 +0 (all 5120)
            (20480, 1, None, 0),  # L19 -> rank 0 +20480 (all 5120)
            (40960, 2, 0, 3),     # L33 -> rank 0 +40960 (lo 2560), rank 1 +0 (hi 2560)
            (None, 0, 10240, 1),  # L47 -> rank 1 +10240 (all 5120)
            (None, 0, 30720, 1),  # L61 -> rank 1 +30720 (all 5120)
        )

        # Shared input/output arenas
        OUT_F16 = 0x100000
        X_VA = 0x200000
        P0_VA = 0x300000
        P1_VA = 0x400000
        NW_VA = 0x500000
        ST_VA = 0x600000
        TAP_TP1 = 0x1000000
        TAP_TP2_R0 = 0x2000000
        TAP_TP2_R1 = 0x3000000
        MAP0_VA = 0x4000000
        MAP1_VA = 0x4001000
        DST_TP1_H0 = 0x5000000
        DST_TP1_H1 = 0x5100000
        DST_TP2_H0 = 0x5200000
        DST_TP2_H1 = 0x5300000

        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(OUT_F16, B * DIM * 2, name="out_f16")
        gmem.map_region(X_VA, B * DIM * 4, name="x")
        gmem.map_region(P0_VA, B * DIM * 2, name="p0")
        gmem.map_region(P1_VA, B * DIM * 2, name="p1")
        nw = [rng.uniform(0.5, 1.5) for _ in range(DIM)]
        gmem.map_region(NW_VA, _pack_f32(nw), readonly=True, name="nw")
        gmem.map_region(ST_VA, struct.pack("<16I", 0, 0, 0, 0, B, 0, 0, 0, 0, 0, 0, 0, B, 0, 0, 0), name="state")
        gmem.map_region(TAP_TP1, B * 102400, name="tap_tp1")
        gmem.map_region(TAP_TP2_R0, B * 51200 + 20480, name="tap_tp2_r0")
        gmem.map_region(TAP_TP2_R1, B * 51200 + 20480, name="tap_tp2_r1")
        gmem.map_region(DST_TP1_H0, 8 * 12800 * 2, name="dst_tp1_h0")
        gmem.map_region(DST_TP1_H1, 8 * 12800 * 2, name="dst_tp1_h1")
        gmem.map_region(DST_TP2_H0, 8 * 12800 * 2 + 10240, name="dst_tp2_h0")
        gmem.map_region(DST_TP2_H1, 8 * 12800 * 2 + 10240, name="dst_tp2_h1")

        # Populate static even/odd Df2CtxTokDesc[8] maps matching q38_engine_init
        map0 = bytearray(256)
        map1 = bytearray(256)
        for t in range(8):
            struct.pack_into("<I", map0, t * 32 + 0x14, 2 * t)
            struct.pack_into("<I", map1, t * 32 + 0x14, 2 * t + 1)
        gmem.map_region(MAP0_VA, bytes(map0), readonly=True, name="map0")
        gmem.map_region(MAP1_VA, bytes(map1), readonly=True, name="map1")

        def run_ar_tap(x_init: bytes, p0: bytes, p1: bytes, tap_va: int, tap_mode: int, tap_stride: int) -> None:
            gmem.write_bytes(X_VA, x_init)
            gmem.write_bytes(P0_VA, p0)
            gmem.write_bytes(P1_VA, p1)
            cb0 = struct.pack(
                "<QQQQQQQQQIIQII",
                OUT_F16, X_VA, P0_VA, P1_VA, NW_VA, ST_VA,
                0, 0, 0, 0, 0,  # my_flag=0, peer_flag=0 -> skip NVLink sync!
                tap_va, tap_mode, tap_stride,
            )
            _run_ctas(ar_code, 512, list(range(B)), cb0, gmem, check_scoreboard=True)

        # Simulate all 5 tap layers with FP16 overflow & NaN edge values across the L33 2560 split!
        for lidx in range(5):
            x_vals = [rng.uniform(-4.0, 4.0) for _ in range(B * DIM)]
            p0_vals = _gen_f16_safe(rng, B * DIM, "mixed")
            p1_vals = _gen_f16_safe(rng, B * DIM, "mixed")
            if lidx == 2:
                # Inject clamping edge cases straddling channel 2559 / 2560 (L33_lo / L33_hi split)
                x_vals[2558] = 1e6
                x_vals[2559] = -1e6
                x_vals[2560] = float("nan")
                x_vals[2561] = 70000.0
                x_vals[DIM + 2559] = -70000.0
                x_vals[DIM + 2560] = float("inf")
            x_raw = _pack_f32(x_vals)
            p0_raw = _f32_to_f16_bytes(p0_vals)
            p1_raw = _f32_to_f16_bytes(p1_vals)

            # TP=1 single call writing contiguous [B, 25600] F32 (stride=102400)
            run_ar_tap(x_raw, p0_raw, p1_raw, TAP_TP1 + tap_offs_tp1[lidx], 1, 102400)

            # TP=2 reference calls writing rank 0 & rank 1 [B, 12800] F32 (stride=51200)
            r0_off, r0_m, r1_off, r1_m = tap_spec_tp2[lidx]
            if r0_m:
                run_ar_tap(x_raw, p0_raw, p1_raw, TAP_TP2_R0 + r0_off, r0_m, 51200)
            if r1_m:
                run_ar_tap(x_raw, p0_raw, p1_raw, TAP_TP2_R1 + r1_off, r1_m, 51200)

        # TP=1 even/odd gather -> half-0 & half-1 [B, 12800] clamped FP16 (plus t=B early exit!)
        for map_va, dst_va in ((MAP0_VA, DST_TP1_H0), (MAP1_VA, DST_TP1_H1)):
            cb0 = struct.pack("<QQQQIII", dst_va, TAP_TP1, map_va, ST_VA, 12800, 0, 8)
            sim = emu_sm70.Sm70Emulator(
                gather_code, cbuf=_make_cbuf(cb0), gmem=gmem, smem_size=256, check_scoreboard=True,
            )
            for ty in range(B + 1):
                for gx in range(25):
                    sim.run_cta((128, 1, 1), (gx, ty, 0))

        # TP=2 reference clamped FP16 conversion (ceil(B * 12800 / 5120) = 8 CTAs for B=3)
        n_ctas = (B * 12800 + 5119) // 5120
        for src_va, dst_va in ((TAP_TP2_R0, DST_TP2_H0), (TAP_TP2_R1, DST_TP2_H1)):
            cb0 = struct.pack("<QQI", dst_va, src_va, 0)
            _run_ctas(clamp_code, 256, list(range(n_ctas)), cb0, gmem, check_scoreboard=True)

        nbytes = B * 12800 * 2
        self.assertEqual(gmem.read_raw(DST_TP1_H0, nbytes), gmem.read_raw(DST_TP2_H0, nbytes))
        self.assertEqual(gmem.read_raw(DST_TP1_H1, nbytes), gmem.read_raw(DST_TP2_H1, nbytes))

        # Verify df2_n_ctx == 0 early exit writes zero bytes
        SENTINEL = b"\x5A" * 64
        gmem.write_bytes(DST_TP1_H0, SENTINEL)
        gmem.write_bytes(ST_VA + 48, struct.pack("<I", 0))
        cb0 = struct.pack("<QQQQIII", DST_TP1_H0, TAP_TP1, MAP0_VA, ST_VA, 12800, 0, 8)
        sim = emu_sm70.Sm70Emulator(
            gather_code, cbuf=_make_cbuf(cb0), gmem=gmem, smem_size=256, check_scoreboard=True,
        )
        sim.run_cta((128, 1, 1), (0, 0, 0))
        self.assertEqual(gmem.read_raw(DST_TP1_H0, len(SENTINEL)), SENTINEL)


@unittest.skipUnless(
    IS_LINUX_X64 and DF2_OBJ_PATH.is_file() and bool(_find_nasm()) and bool(shutil.which("ld")),
    "requires Linux x86-64, build/gguf_dflash2.o, nasm, and ld",
)
class TestTp1DFlash2RuntimeHarnesses(unittest.TestCase):
    def test_df2_upload_weights_tp1_rejects_gguf_and_supp_sync_skips_gpu1(self) -> None:
        nasm = _find_nasm()
        # Harness 1: link build/gguf_dflash2.o directly and verify df2_upload_weights_tp1
        # fails closed (-1) when df2_mode == 0 (GGUF) with 0 GPU calls.
        h1_asm = r"""
bits 64
default rel

extern df2_upload_weights_tp1, df2_mode
global _start, gpu_set_active, gpu_alloc, gpu_dma_copy
global q38_get_stage_va, q38_get_act_va, q38_repack_q8_0_planar
global sys_openat_ro, sys_fstat, sys_fstat_size, sys_mmap_ro, sys_mmap_file
global sys_munmap, sys_fadvise64_dontneed, sys_close
global sys_write_str, sys_print_u64, str_eq, str_len, parse_u64, df2_supp_build_inv

section .bss
gpu_calls: resq 1

section .text
gpu_set_active:
gpu_alloc:
gpu_dma_copy:
q38_get_stage_va:
q38_get_act_va:
q38_repack_q8_0_planar:
sys_openat_ro:
sys_fstat:
sys_fstat_size:
sys_mmap_ro:
sys_mmap_file:
sys_munmap:
sys_fadvise64_dontneed:
sys_close:
sys_write_str:
sys_print_u64:
str_eq:
str_len:
parse_u64:
df2_supp_build_inv:
    inc     qword [rel gpu_calls]
    xor     eax, eax
    ret

_start:
    mov     dword [rel df2_mode], 0
    call    df2_upload_weights_tp1
    cmp     rax, -1
    jne     .fail
    cmp     qword [rel gpu_calls], 0
    jne     .fail
    mov     eax, 231
    xor     edi, edi
    syscall
.fail:
    mov     eax, 231
    mov     edi, 1
    syscall
"""
        # Harness 2: assemble spec_ctrl_runtime.inc directly and verify df2_supp_sync_ctrl
        # under g_tp1_mode=1 with g_dev[1].G_CTRL_VA == 0 (NULL!) writes half-1 supplement rows
        # into GPU 0 CTRL_DF2_SUPP_ROWS_TP1_OFF (0xA800) without dereferencing GPU 1.
        h2_asm = r"""
bits 64
default rel

%define G_STRIDE 256
%define G_CTRL_VA 16
%define CTRL_DF2_STATE_OFF 0x5000
%define CTRL_DF2_SUPP_ROWS_TP1_OFF 0xA800
%define VOCAB_HALF 124160

section .bss
alignb 64
global g_dev, g_tp1_mode, st_frspec_pre_sharded
g_dev:                  resb (2 * G_STRIDE)
g_tp1_mode:             resd 1
st_frspec_pre_sharded:  resd 1
alignb 4096
ctrl0_buf:              resb 0x10000
perm_lut:               resd 248320
tok_in:                 resd 4

section .text
global _start, sys_mmap_anon
sys_mmap_anon:
    xor     eax, eax
    ret

%include "frspec_special_pin.inc"
%include "spec_ctrl_runtime.inc"

_start:
    ; Identity perm_to_vocab[i] = i (pre_sharded=1) so tok 20000 -> r0 row 20000,
    ; and tok 150000 -> r1 row (150000 - 124160) = 25840!
    ; Note: df2_supp_build_inv calls df2_supp_reset which pins 33 Qwen3.8 special tokens
    ; (248044..248076 -> rank 1 rows 123884..123916) into slots 0..32 first!
    lea     rdi, [rel perm_lut]
    xor     ecx, ecx
.init_p:
    mov     [rdi + rcx*4], ecx
    inc     ecx
    cmp     ecx, 248320
    jl      .init_p
    mov     dword [rel st_frspec_pre_sharded], 1

    lea     rdi, [rel perm_lut]
    mov     esi, 248320
    mov     edx, 32768                  ; 32K base -> M_base_local = 16384
    call    df2_supp_build_inv

    ; Set up TP=1: g_dev[0].G_CTRL_VA = ctrl0_buf, g_dev[1].G_CTRL_VA = 0 (NULL!)
    lea     rax, [rel ctrl0_buf]
    mov     [rel g_dev + G_CTRL_VA], rax
    mov     qword [rel g_dev + G_STRIDE + G_CTRL_VA], 0
    mov     dword [rel g_tp1_mode], 1

    ; Note 2 supplement tokens: 20000 (rank 0, row 20000) and 150000 (rank 1, row 25840)
    mov     dword [rel tok_in + 0], 20000
    mov     dword [rel tok_in + 4], 150000
    lea     rdi, [rel tok_in]
    mov     esi, 2
    call    df2_supp_note_tokens
    call    df2_supp_sync_ctrl

    ; Verify CTRL_DF2_STATE_OFF[+64] == 35 (33 pinned specials + 2 noted tokens),
    ; slot 0 is pinned special 248044 (rank 1 row 123884), slots 33 & 34 are 20000 & 150000!
    lea     r8, [rel ctrl0_buf]
    cmp     dword [r8 + CTRL_DF2_STATE_OFF + 64], 35
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_OFF + 0], 0xffffffff
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_TP1_OFF + 0], (248044 - VOCAB_HALF)
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_IDS_OFF + 0], 248044
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_OFF + 33*4], 20000
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_OFF + 34*4], 0xffffffff
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_TP1_OFF + 33*4], 0xffffffff
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_ROWS_TP1_OFF + 34*4], 25840
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_IDS_OFF + 33*4], 20000
    jne     .fail
    cmp     dword [r8 + CTRL_DF2_SUPP_IDS_OFF + 34*4], 150000
    jne     .fail

    mov     eax, 231
    xor     edi, edi
    syscall
.fail:
    mov     eax, 231
    mov     edi, 1
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            h1_asm_p, h1_obj_p, h1_bin_p = tdp / "h1.asm", tdp / "h1.o", tdp / "h1"
            h1_asm_p.write_text(h1_asm, encoding="utf-8")
            subprocess.run([nasm, "-Werror", "-f", "elf64", "-o", str(h1_obj_p), str(h1_asm_p)], check=True)
            subprocess.run(
                ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(h1_bin_p), str(h1_obj_p), str(DF2_OBJ_PATH)],
                check=True,
            )
            subprocess.run([str(h1_bin_p)], check=True, timeout=10)

            h2_asm_p, h2_obj_p, h2_bin_p = tdp / "h2.asm", tdp / "h2.o", tdp / "h2"
            h2_asm_p.write_text(h2_asm, encoding="utf-8")
            inc_dir = REPO_ROOT / "engine" / "qwen38"
            subprocess.run(
                [nasm, "-Werror", "-f", "elf64", f"-I{inc_dir}", "-o", str(h2_obj_p), str(h2_asm_p)],
                check=True,
            )
            subprocess.run(
                ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(h2_bin_p), str(h2_obj_p)],
                check=True,
            )
            subprocess.run([str(h2_bin_p)], check=True, timeout=10)


class TestTp1StaticWiring(unittest.TestCase):
    def test_engine_skips_peer_and_caps_chunk_to_256(self) -> None:
        eng = (REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm").read_text(encoding="utf-8")
        tp1 = (REPO_ROOT / "engine" / "qwen38" / "tp1_engine.inc").read_text(encoding="utf-8")
        ssr = (REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc").read_text(encoding="utf-8")
        df2_rt = (REPO_ROOT / "engine" / "qwen38" / "dflash2_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("%define TP1_MAX_PP_CHUNK      256", eng)
        self.assertIn("TP1_SCRATCH_BYTES", eng)
        self.assertIn("TP1_DF2_AUX1_BYTES", eng)
        self.assertIn("TP1_DF2_MAP0_OFF", eng)
        self.assertIn("TP1_DF2_MAP1_OFF", eng)
        self.assertIn("CTRL_DF2_SUPP_ROWS_TP1_OFF", eng)
        self.assertIn("st_vfp6_upload_tp1_split", eng)
        self.assertIn("st_vfp6_needs_wf16_dq", eng)
        self.assertIn("df2_upload_weights_tp1", eng)
        self.assertIn("msg_tp1_hint:", eng)
        self.assertIn("k_tp1_f16_res_rmsnorm_sm70", tp1)
        self.assertIn("k_tp1_f16_res_rmsnorm_b8_sm70", tp1)
        self.assertIn("k_tp1_f32_res_rmsnorm_b8_sm70", tp1)
        self.assertIn("build_tp1_df2_graphs", tp1)
        self.assertIn("emit_tp1_df2_phase2a", tp1)
        self.assertIn("k_df2_ms_gather_f16_sm70", tp1)
        self.assertIn("g_tp1_df2_ing_g0_qmd", df2_rt)
        self.assertIn("g_tp1_df2_ing_g1_qmd", df2_rt)
        # Ensure TP=1 graph builder never uses NVLink barriers, peer slabs, or Async CE metadata
        self.assertNotIn("k_nvlink_barrier_only", tp1)
        self.assertNotIn("k_nvlink_ar_f16_res_rmsnorm_f16_v2_640", tp1)
        self.assertNotIn("k_nvlink_rs_", tp1)
        self.assertNotIn("G_PEER_VA", tp1)
        self.assertNotIn("PEER_", tp1)
        self.assertNotIn("add_sp_ar_meta", tp1)
        self.assertNotIn("add_sp_cons_meta", tp1)
        self.assertNotIn("GPU_ALLOC_PEER", tp1)
        # Auto --embed-host uses g_n_ranks, TP=1 DFlash2 VRAM budget, and avoids GPU-1 FB min in TP=1
        self.assertIn("mov     edi, [rel g_n_ranks]", ssr)
        self.assertIn("TP1_DF2_AUX1_BYTES", ssr)
        self.assertIn(".cae_fb_ok:", ssr)


if __name__ == "__main__":
    unittest.main()
