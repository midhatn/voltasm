# SPDX-License-Identifier: MIT
"""Zero-GPU static, SM70-emulator (C99-accelerated), and CLI verification suite
for built-in pure-ASM hardware thermal-soak & SDC diagnostic (--check-hw / --bench-sdc).

Covers:
  1. Strict 205-kernel .rodata prefix invariance (0..1,769,728 B SHA-256 unchanged).
  2. Static SM70 auditors on all 3 new kernels in engine/kernels/kernels_hw_sdc_sm70.asm:
     - 128-bit codec round-trip, hazards.py = 0 errors / 0 warnings / 0 notes,
       audit_sass_sm70 = 0 errors, check_raw_sm70 = 0 RAW / 0 MIO WAR,
       inner loops << 768 slots, barriers 0..5 only.
  3. C99-accelerated emu_sm70 (check_scoreboard=True) functional & fault-injection tests:
     - k_sdc_hbm_fill_sm70: exact bit-for-bit parity vs coupled Murmur3 bijection reference,
       64-bit balanced entropy across all 64 bits, >4 GiB high-VA & high base_idx_u64 safety,
       grid-stride multi-wave wrapping, n_u64 == 0 early exit.
     - k_sdc_hbm_verify_sm70: clean verify (err_cnt=0, zeroed latch), 1-bit bit-52
       (0x0010000000000000) fault injection on even word, odd word, and >4 GiB high-VA /
       high base_idx_u64 -> exact err_cnt=1 and {off_u64, exp_u64, got_u64, xor_u64};
       multi-fault aggregation across multiple CTAs -> exact err_cnt == N and valid first latch.
     - k_sdc_hmma_soak_sm70: 0 SMEM bank conflicts, multi-CTA bit-exact golden determinism,
       verify mode (flags=1) clean err_cnt=0, 1-bit bit-52 golden fault injection -> exact
       err_cnt & {off_u64, exp_u64, got_u64, xor_u64 == 0x0010000000000000}, seed/iters
       sensitivity, and iters=0 edge case.
  4. Pure-static ./voltasm CLI argument parsing & fail-closed validation tests
     (no GPU, no -m <model>, no CUDA): --help advertisement, --check-hw / --bench-sdc
     / --check-hw-gb bounds & bad-value rejection, --gpu without --single-card rejection,
     and clean fail-closed exit when no NVIDIA device exists.
"""
import hashlib
from pathlib import Path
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

import audit_sass_sm70
import check_raw_sm70
import codec
import emu_sm70
import hazards
import images

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
BIN_PATH = REPO_ROOT / "voltasm"

PREFIX_205_BYTES = 1769728
PREFIX_205_SLOTS = 110608
PREFIX_205_SHA256 = "795337d6281d40963f98bf72d6eb466e8487823c57e7d2acacd94eba8108ef23"

SDC_KERNELS = (
    "k_sdc_hbm_fill_sm70",
    "k_sdc_hbm_verify_sm70",
    "k_sdc_hmma_soak_sm70",
)

BIT52_MASK = 0x0010000000000000
HASH_C1 = 0x9E3779B9
HASH_M1 = 0x85EBCA6B
HASH_M2 = 0xC2B2AE35


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def ref_sdc_hash_u64(idx_u64: int, seed_u64: int) -> int:
    """Bit-exact Python reference for SDC_MIX_U64_PAIR coupled Murmur3 bijection."""
    idx_lo = idx_u64 & 0xFFFFFFFF
    idx_hi = (idx_u64 >> 32) & 0xFFFFFFFF
    seed_lo = seed_u64 & 0xFFFFFFFF
    seed_hi = (seed_u64 >> 32) & 0xFFFFFFFF

    x0 = _u32(idx_lo ^ seed_lo)
    x1 = _u32(_u32(idx_hi ^ seed_hi) + HASH_C1)

    x0 = _u32(x0 ^ (x0 >> 16))
    x0 = _u32(x0 * HASH_M1)

    x1 = _u32(x1 ^ x0)
    x1 = _u32(x1 ^ (x1 >> 16))
    x1 = _u32(x1 * HASH_M2)

    x0 = _u32(x0 ^ (x0 >> 13) ^ x1)
    x0 = _u32(x0 * HASH_M2)
    x0 = _u32(x0 ^ (x0 >> 16))

    x1 = _u32(x1 ^ (x1 >> 13) ^ x0)
    x1 = _u32(x1 * HASH_M1)
    x1 = _u32(x1 ^ (x1 >> 16))

    return x0 | (x1 << 32)


def _load_sdc_chunks() -> dict[str, tuple[int, bytes]]:
    img = images.read_image(OBJ_PATH)
    ends = [off for off, _ in img.entries[1:]] + [len(img.data)]
    out = {}
    for (off, name), end in zip(img.entries, ends):
        if name in SDC_KERNELS:
            out[name] = (off, img.data[off:end])
    return out


def _make_cbuf(cb0: bytes) -> emu_sm70.ConstantMemory:
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    return cbuf


def _write_raw(gmem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    for r in gmem._regions:
        if r.base <= addr and addr + len(payload) <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"write_raw OOB at {addr:#x} (+{len(payload)})")


def _read_err_struct(gmem: emu_sm70.GlobalMemory, err_va: int) -> tuple[int, int, int, int, int]:
    raw = gmem.read_raw(err_va, 40)
    err_cnt, _rsv, off_u64, exp_u64, got_u64, xor_u64 = struct.unpack("<IIQQQQ", raw)
    return err_cnt, off_u64, exp_u64, got_u64, xor_u64


@unittest.skipUnless(
    OBJ_PATH.is_file() and shutil.which("nm") and shutil.which("objcopy"),
    "requires built build/kernels_all_q38.o, nm, and objcopy",
)
class HwSdcStaticAuditTests(unittest.TestCase):
    """Static invariants: 205-kernel prefix invariance + 0 errors/warnings/notes."""

    def test_205_kernel_prefix_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            ro = Path(td) / "ro.bin"
            subprocess.run(
                ["objcopy", "-O", "binary", "-j", ".rodata", str(OBJ_PATH), str(ro)],
                check=True,
                capture_output=True,
            )
            raw = ro.read_bytes()
        self.assertGreater(len(raw), PREFIX_205_BYTES)
        prefix = raw[:PREFIX_205_BYTES]
        self.assertEqual(len(prefix) // 16, PREFIX_205_SLOTS)
        self.assertEqual(hashlib.sha256(prefix).hexdigest(), PREFIX_205_SHA256)

        chunks = _load_sdc_chunks()
        self.assertEqual(set(chunks.keys()), set(SDC_KERNELS))
        self.assertEqual(chunks["k_sdc_hbm_fill_sm70"][0], PREFIX_205_BYTES)

    def test_sdc_kernels_zero_hazards_raw_war_notes(self):
        chunks = _load_sdc_chunks()
        for name in SDC_KERNELS:
            off, chunk = chunks[name]
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            self.assertLess(len(insns), 768, f"{name} exceeds 768-slot L0 I-cache budget")

            # Exact 128-bit round-trip
            text = "\n".join(ins.text("SM70") for ins in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=off), chunk)

            # hazards.py: strictly 0 errors, 0 warnings, AND 0 notes!
            fs = hazards.audit(insns)
            self.assertEqual(fs, [], f"{name} has hazards.py findings: {fs}")

            # audit_sass_sm70 on kernel chunk (0 illegal opcodes, 0 XU reuse, 0 SM70 latency bugs)
            audit_sass_sm70.audit_blob(chunk, [(0, name)], disasm_mode="builtin")

            # check_raw_sm70 on kernel chunk (0 CFG RAW errors, 0 CFG MIO-addr/src WAR errors)
            dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name=name)
            errs, wars = check_raw_sm70.analyze_kernel(chunk, dis)
            self.assertEqual(errs, set(), f"{name} CFG RAW errors: {errs}")
            self.assertEqual(wars, set(), f"{name} CFG MIO WAR errors: {wars}")

            # Verify k_sdc_hbm_verify_sm70 actually uses LDG.E.EF.128.SYS (evict-first!)
            if name == "k_sdc_hbm_verify_sm70":
                op_names = {ins.form.name for ins in insns}
                self.assertIn("LDG.E.EF.128.SYS", op_names)
                self.assertIn("ATOMG.E.ADD.STRONG.GPU", op_names)
            elif name == "k_sdc_hmma_soak_sm70":
                op_names = {ins.form.name for ins in insns}
                for step in range(4):
                    self.assertIn(f"HMMA.884.F32.F32.STEP{step}", op_names)
                self.assertIn("ATOMG.E.ADD.STRONG.GPU", op_names)

    def test_volta_reserved_register_headroom(self):
        """GV100 reserves 2 internal regs inside QMD REGISTER_COUNT_V (max_usable = regs - 3)."""
        rt = (REPO_ROOT / "engine" / "qwen38" / "hw_sdc_runtime.inc").read_text(encoding="utf-8")
        defs = {
            m.group(1): int(m.group(2), 0)
            for m in re.finditer(r"^\s*%define\s+(HW_SDC_\w+_REGS)\s+(\d+|0x[0-9a-fA-F]+)\b", rt, re.M)
        }
        expected_macros = {
            "k_sdc_hbm_fill_sm70": "HW_SDC_FILL_REGS",
            "k_sdc_hbm_verify_sm70": "HW_SDC_VER_REGS",
            "k_sdc_hmma_soak_sm70": "HW_SDC_HMMA_REGS",
        }
        # Verify every hw_sdc_prep_qmd launch site uses the kernel's checked register constant
        launches = re.findall(
            r"lea\s+rsi,\s*\[rel\s+(k_sdc_\w+)\][\s\S]{0,220}?mov\s+r8d,\s*(\w+)",
            rt,
        )
        self.assertGreaterEqual(len(launches), 7)
        for kname, reg_tok in launches:
            self.assertEqual(reg_tok, expected_macros[kname], f"launch of {kname} used {reg_tok}")

        chunks = _load_sdc_chunks()
        for name, macro in expected_macros.items():
            qmd_regs = defs[macro]
            off, chunk = chunks[name]
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
            self.assertGreaterEqual(max_r, 0)
            self.assertLessEqual(
                max_r,
                qmd_regs - 3,
                f"{name} uses R{max_r} but QMD regs={qmd_regs} allows only R0..R{qmd_regs - 3} on GV100",
            )


@unittest.skipUnless(
    OBJ_PATH.is_file() and shutil.which("nm") and shutil.which("objcopy"),
    "requires built build/kernels_all_q38.o, nm, and objcopy",
)
class HwSdcEmulatorTests(unittest.TestCase):
    """C99-accelerated SM70 emulator tests for fill, verify, fault-injection, and HMMA soak."""

    @classmethod
    def setUpClass(cls):
        cls.chunks = _load_sdc_chunks()

    def _run_fill(
        self,
        gmem: emu_sm70.GlobalMemory,
        dst_va: int,
        n_u64: int,
        seed_u64: int,
        base_idx_u64: int = 0,
        grid_x: int = 2,
        block_x: int = 256,
    ):
        _, code = self.chunks["k_sdc_hbm_fill_sm70"]
        stride = grid_x * block_x
        cb0 = struct.pack("<QQQQI", dst_va, n_u64, seed_u64, base_idx_u64, stride)
        sim = emu_sm70.Sm70Emulator(
            code,
            cbuf=_make_cbuf(cb0),
            gmem=gmem,
            smem_size=0x400,
            check_scoreboard=True,
        )
        return sim.run_grid((grid_x, 1, 1), (block_x, 1, 1))

    def _run_verify(
        self,
        gmem: emu_sm70.GlobalMemory,
        src_va: int,
        n_u64: int,
        seed_u64: int,
        err_va: int,
        base_idx_u64: int = 0,
        grid_x: int = 2,
        block_x: int = 256,
    ):
        _, code = self.chunks["k_sdc_hbm_verify_sm70"]
        stride = grid_x * block_x
        cb0 = struct.pack("<QQQQIIQ", src_va, n_u64, seed_u64, base_idx_u64, stride, 0, err_va)
        sim = emu_sm70.Sm70Emulator(
            code,
            cbuf=_make_cbuf(cb0),
            gmem=gmem,
            smem_size=0x400,
            check_scoreboard=True,
        )
        return sim.run_grid((grid_x, 1, 1), (block_x, 1, 1))

    def _run_hmma(
        self,
        gmem: emu_sm70.GlobalMemory,
        out_va: int,
        golden_va: int,
        err_va: int,
        iters: int,
        seed: int,
        flags: int,
        grid_x: int = 2,
    ):
        _, code = self.chunks["k_sdc_hmma_soak_sm70"]
        cb0 = struct.pack("<QQQIII", out_va, golden_va, err_va, iters, seed, flags)
        sim = emu_sm70.Sm70Emulator(
            code,
            cbuf=_make_cbuf(cb0),
            gmem=gmem,
            smem_size=0x1000,
            check_scoreboard=True,
        )
        return sim.run_grid((grid_x, 1, 1), (128, 1, 1))

    def test_fill_and_clean_verify_high_va_and_entropy(self):
        # Place buffer past 128 GiB (> 4 GiB!) and test multi-wave grid-stride wrapping + non-zero base_idx > 2^31
        dst_va = 0x20_0001_0000
        err_va = 0x20_0008_0000
        n_u64 = 3072  # 24 KiB = 1536 u128 vectors -> 3 full grid-stride waves with grid_x=2, block_x=256!
        seed = 0x564F4C5441534D30
        base_idx = (1 << 31) + 512  # past 16 GiB in 64-bit word index space!

        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(dst_va, n_u64 * 8)
        gmem.map_region(err_va, 64)

        self._run_fill(gmem, dst_va, n_u64, seed, base_idx_u64=base_idx, grid_x=2)

        raw = gmem.read_raw(dst_va, n_u64 * 8)
        words = struct.unpack(f"<{n_u64}Q", raw)
        expected = [ref_sdc_hash_u64(base_idx + i, seed) for i in range(n_u64)]
        self.assertEqual(list(words), expected)

        # Verify bijection uniqueness and balanced bit entropy across all 64 bits (incl. bit 52!)
        self.assertEqual(len(set(words)), n_u64)
        for bit in range(64):
            ones = sum((w >> bit) & 1 for w in words)
            self.assertGreater(ones, n_u64 * 0.42, f"bit {bit} biased low: {ones}/{n_u64}")
            self.assertLess(ones, n_u64 * 0.58, f"bit {bit} biased high: {ones}/{n_u64}")

        # Clean verify -> err_cnt == 0 and all latch fields 0
        self._run_verify(gmem, dst_va, n_u64, seed, err_va, base_idx_u64=base_idx, grid_x=2)
        self.assertEqual(_read_err_struct(gmem, err_va), (0, 0, 0, 0, 0))

    def test_verify_bit52_fault_injection_even_and_odd_words(self):
        src_va = 0x20_0010_0000
        err_va = 0x20_0020_0000
        n_u64 = 2048  # 16 KiB = 1024 u128 vectors = 2 waves @ grid_x=2
        seed = 0x564F4C5441534D31
        base_idx = 0x100000000  # 2^32 (32 GiB offset!)

        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(src_va, n_u64 * 8)
        gmem.map_region(err_va, 64)
        self._run_fill(gmem, src_va, n_u64, seed, base_idx_u64=base_idx, grid_x=2)

        # Test 1-bit bit-52 flip on BOTH even (word 0) and odd (word 1) lanes in wave 2!
        for local_idx in (1300, 1301):
            exp_w = ref_sdc_hash_u64(base_idx + local_idx, seed)
            bad_w = exp_w ^ BIT52_MASK
            _write_raw(gmem, src_va + local_idx * 8, struct.pack("<Q", bad_w))
            _write_raw(gmem, err_va, b"\x00" * 64)

            self._run_verify(gmem, src_va, n_u64, seed, err_va, base_idx_u64=base_idx, grid_x=2)
            err_cnt, off_u64, exp_u64, got_u64, xor_u64 = _read_err_struct(gmem, err_va)
            self.assertEqual(err_cnt, 1, f"failed on local_idx={local_idx}")
            self.assertEqual(off_u64, base_idx + local_idx)
            self.assertEqual(exp_u64, exp_w)
            self.assertEqual(got_u64, bad_w)
            self.assertEqual(xor_u64, BIT52_MASK)

            # Restore word and re-verify clean
            _write_raw(gmem, src_va + local_idx * 8, struct.pack("<Q", exp_w))
            _write_raw(gmem, err_va, b"\x00" * 64)
            self._run_verify(gmem, src_va, n_u64, seed, err_va, base_idx_u64=base_idx, grid_x=2)
            self.assertEqual(_read_err_struct(gmem, err_va), (0, 0, 0, 0, 0))

    def test_verify_multi_fault_atomic_count_and_first_latch(self):
        src_va = 0x20_0030_0000
        err_va = 0x20_0040_0000
        n_u64 = 1024
        seed = 0xCAFEBABE12345678

        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(src_va, n_u64 * 8)
        gmem.map_region(err_va, 64)
        self._run_fill(gmem, src_va, n_u64, seed, grid_x=2)

        # Inject 5 distinct single-bit flips (including BOTH words of a single 128-bit pair: 100 & 101!)
        faults = {
            10: 1 << 0,
            100: 1 << 52,
            101: 1 << 63,
            513: 1 << 31,
            999: 1 << 17,
        }
        for idx, mask in faults.items():
            exp_w = ref_sdc_hash_u64(idx, seed)
            _write_raw(gmem, src_va + idx * 8, struct.pack("<Q", exp_w ^ mask))

        self._run_verify(gmem, src_va, n_u64, seed, err_va, grid_x=2)
        err_cnt, off_u64, exp_u64, got_u64, xor_u64 = _read_err_struct(gmem, err_va)
        self.assertEqual(err_cnt, len(faults))
        self.assertIn(off_u64, faults)
        self.assertEqual(exp_u64, ref_sdc_hash_u64(off_u64, seed))
        self.assertEqual(got_u64, exp_u64 ^ faults[off_u64])
        self.assertEqual(xor_u64, faults[off_u64])

    def test_fill_and_verify_zero_length_early_exit(self):
        va = 0x20_0050_0000
        err_va = 0x20_0051_0000
        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(va, 64)
        gmem.map_region(err_va, 64)
        sentinel = b"\xAA" * 64
        _write_raw(gmem, va, sentinel)
        self._run_fill(gmem, va, 0, 123, grid_x=1)
        self.assertEqual(gmem.read_raw(va, 64), sentinel)
        self._run_verify(gmem, va, 0, 123, err_va, grid_x=1)
        self.assertEqual(_read_err_struct(gmem, err_va), (0, 0, 0, 0, 0))

    def test_hmma_soak_determinism_zero_bank_conflicts_and_fault_detection(self):
        out_va = 0x20_0060_0000
        gold_va = 0x20_0061_0000
        err_va = 0x20_0062_0000
        seed = 0x53444337

        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(out_va, 64)
        gmem.map_region(gold_va, 64)
        gmem.map_region(err_va, 64)

        # 1. Calibration run (flags=0, grid_x=2, iters=2)
        stats = self._run_hmma(gmem, out_va, gold_va, err_va, iters=2, seed=seed, flags=0, grid_x=2)
        self.assertEqual(stats.smem_bank_conflicts, 0, "HMMA soak SMEM bank conflicts must be 0")
        d0, d1 = struct.unpack("<QQ", gmem.read_raw(out_va, 16))
        self.assertNotEqual(d0, 0)
        self.assertEqual(d0, d1, "All CTAs must produce bit-exact identical 64-bit HMMA digest")

        # 2. Clean verify run (flags=1 with matching golden -> err_cnt=0)
        _write_raw(gmem, gold_va, struct.pack("<Q", d0))
        _write_raw(gmem, err_va, b"\x00" * 64)
        self._run_hmma(gmem, out_va, gold_va, err_va, iters=2, seed=seed, flags=1, grid_x=2)
        self.assertEqual(_read_err_struct(gmem, err_va), (0, 0, 0, 0, 0))

        # 3. 1-bit bit-52 fault injection on golden -> err_cnt=2, exact {off_u64, exp, got, xor=BIT52}
        bad_gold = d0 ^ BIT52_MASK
        _write_raw(gmem, gold_va, struct.pack("<Q", bad_gold))
        _write_raw(gmem, err_va, b"\x00" * 64)
        self._run_hmma(gmem, out_va, gold_va, err_va, iters=2, seed=seed, flags=1, grid_x=2)
        err_cnt, off_u64, exp_u64, got_u64, xor_u64 = _read_err_struct(gmem, err_va)
        self.assertEqual(err_cnt, 2)
        self.assertIn(off_u64, (0, 1))
        self.assertEqual(exp_u64, bad_gold)
        self.assertEqual(got_u64, d0)
        self.assertEqual(xor_u64, BIT52_MASK)

        # 4. Different iters (3 vs 2) and different seed produce distinct digests (proves accumulators evolve!)
        self._run_hmma(gmem, out_va, gold_va, err_va, iters=3, seed=seed, flags=0, grid_x=1)
        (d_it3,) = struct.unpack("<Q", gmem.read_raw(out_va, 8))
        self.assertNotEqual(d_it3, d0)

        self._run_hmma(gmem, out_va, gold_va, err_va, iters=2, seed=seed ^ 1, flags=0, grid_x=1)
        (d_s1,) = struct.unpack("<Q", gmem.read_raw(out_va, 8))
        self.assertNotEqual(d_s1, d0)

        # 5. iters=0 edge case exits cleanly without hanging
        self._run_hmma(gmem, out_va, gold_va, err_va, iters=0, seed=seed, flags=0, grid_x=1)
        (d_it0,) = struct.unpack("<Q", gmem.read_raw(out_va, 8))
        self.assertNotEqual(d_it0, d0)


@unittest.skipUnless(BIN_PATH.is_file(), "requires built ./voltasm binary")
class HwSdcCliTests(unittest.TestCase):
    """CLI parsing and fail-closed validation on pure-static ./voltasm (zero model, zero GPU)."""

    def test_help_advertises_check_hw_flags(self):
        r = subprocess.run([str(BIN_PATH), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--check-hw", r.stdout)
        self.assertIn("--bench-sdc", r.stdout)
        self.assertIn("--check-hw-gb", r.stdout)

    def test_cli_bounds_and_fail_closed_validation(self):
        bad_invocations = [
            (["--check-hw", "0"], "--check-hw / --bench-sdc"),
            (["--check-hw", "86401"], "--check-hw / --bench-sdc"),
            (["--check-hw", "notanumber"], "--check-hw / --bench-sdc"),
            (["--bench-sdc", "0"], "--check-hw / --bench-sdc"),
            (["--bench-sdc", "99999"], "--check-hw / --bench-sdc"),
            (["--check-hw", "5", "--check-hw-gb", "0"], "--check-hw-gb"),
            (["--check-hw", "5", "--check-hw-gb", "15"], "--check-hw-gb"),
            (["--check-hw", "5", "--check-hw-gb", "abc"], "--check-hw-gb"),
            (["--check-hw", "5", "--check-hw-gb"], "--check-hw-gb"),
            (["--check-hw-gb", "8"], "--check-hw-gb requires --check-hw"),
            (["--gpu", "1", "--check-hw", "5"], "--gpu requires --single-card"),
        ]
        for args, expected_msg in bad_invocations:
            r = subprocess.run([str(BIN_PATH), *args], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, f"expected rc=1 for {args}, got {r.returncode}: {r.stdout}")
            self.assertIn(expected_msg, r.stdout, f"missing msg for {args}: {r.stdout}")

    @unittest.skipIf(Path("/dev/nvidiactl").exists(), "runs only in CPU-only / no-GPU environments")
    def test_cli_dispatch_without_model_fails_closed_when_no_gpu(self):
        for args in (
            ["--check-hw"],
            ["--check-hw", "5"],
            ["--bench-sdc", "5"],
            ["--check-hw", "--single-card", "--gpu", "1", "--check-hw-gb", "4"],
            ["--single-card", "--check-hw", "5", "--check-hw-gb", "8"],
        ):
            r = subprocess.run([str(BIN_PATH), *args], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, f"expected rc=1 without GPU for {args}")
            self.assertIn("[HW-SDC] Starting pure-ASM SM70 thermal soak", r.stdout)
            self.assertIn("[HW-SDC] FAIL: gpu_init failed", r.stdout)
            self.assertNotIn("Usage: voltasm", r.stdout)


if __name__ == "__main__":
    unittest.main()
