# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator, static binary, x86-64 LUT harness, and QMD
barrier-safety tests for B<=8 decode QMD trimming (-18 QMDs):

1. k_qk_norm_rope_kv_write_q8_0_64_sm70:
   0-ULP byte-for-byte differential parity against unfused
   k_qk_norm_rope_kv_256_batch_q38 (grid=(12, B, 1)) +
   k_kv_write_q8_0_64_sm70 (grid=(2, B, 1)) across B=1..3, start_pos=0 and 4097,
   normal/extreme/zero/negative/subnormal inputs, k_norm_va=0, state_va=0,
   and ctaid.y >= B early exit.
2. k_nvlink_ar_f32_res_rmsnorm_b8_sm70:
   0-ULP byte-for-byte differential parity against unfused Layer-63 FP32
   k_nvlink_allreduce_batch_add_v2 + k_rmsnorm_batch_f16_q38 across B=1..2,
   normal/extreme/zero/cancellation inputs, skip-sync (my_flag_va=0),
   live NVLink barrier protocol (peer_flag_va = call_seq*128 + 128 via
   STG.E.STRONG.SYS and my_flag_va acquire poll), and ctaid.x >= B early exit.
3. Static SM70 invariants on both kernels: 0 hazard errors AND 0 warnings,
   MaxR within budget (<= R41 for regs=48, <= R51 for regs=64), < 768 L0I$ slots,
   SMEM offsets < 0x400, and exact 128-bit codec round-trip.
4. Host QMD ordering & barrier-safety invariants: QMD_DW11_SYSMEMBAR kept
   unconditionally on embed, gdn_out (48x), att_o (16x), ffn_down (64x), AR1
   (64x), AR2 (63x), Layer-63 AR2 (fused & unfused), and k_argmax_b8_reduce_sm70
   (1x); QMD_DW5_INVALIDATE and QMD_DW11_FLAGS (L1_MEMBAR | FE_SYSMEMBAR)
   unchanged; .slt_po_clr restores QMD_DW11_FLAGS (never 0); runtime A/B flag
   --no-b1-qmd-trim wired cleanly.
5. x86-64 NASM live execution test for q38_b8_init_perm_host_lut +
   q38_b8_remap_tok_edx covering pre_sharded=0 (even/odd 32-u32 block split
   matching safetensors_vfp6.asm) and pre_sharded=1, OOB pid >= 248320 guard,
   bypass when g_b8_host_remap_active=0, and register preservation.
"""
import math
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
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import codec
import emu_sm70
import hazards

VOCAB_SIZE = 248320
VOCAB_HALF = VOCAB_SIZE // 2
SMEM_BYTES = 0x400
CANARY_U32 = 0xDEADBEEF
CANARY_BYTE = 0xA5


def _run_sm70(code: bytes, grid, block, cb0: bytes, gmem: emu_sm70.GlobalMemory, smem_size: int = SMEM_BYTES):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(code, cbuf=cbuf, gmem=gmem, smem_size=smem_size)
    return sim.run_grid(grid, block)


def _pack_f32(vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _gen_vals(rng: random.Random, n: int, mode: str) -> list[float]:
    if mode == "zeros":
        return [0.0] * n
    if mode == "negative":
        return [-rng.uniform(0.01, 4.0) for _ in range(n)]
    if mode == "extreme":
        out = []
        for i in range(n):
            if i % 37 == 0:
                out.append(rng.choice((-120.0, 120.0)))
            elif i % 19 == 0:
                out.append(0.0)
            else:
                out.append(rng.uniform(-6.0, 6.0))
        return out
    if mode == "subnormal":
        return [rng.choice((-1e-40, 0.0, 1e-40, 1e-20, -1e-20)) for _ in range(n)]
    return [rng.gauss(0.0, 1.25) for _ in range(n)]


def _make_rope_tables(max_pos_plus_1: int) -> tuple[bytes, bytes]:
    cos_vals = []
    sin_vals = []
    for pos in range(max_pos_plus_1):
        for lane in range(32):
            inv_f = 1000000.0 ** (-2.0 * lane / 64.0)
            ang = pos * inv_f
            cos_vals.append(math.cos(ang))
            sin_vals.append(math.sin(ang))
    return _pack_f32(cos_vals), _pack_f32(sin_vals)


@unittest.skipUnless(
    (REPO_ROOT / "build" / "kernels_all_q38.o").is_file(),
    "requires built build/kernels_all_q38.o",
)
class TestB1FusedKernelsSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(REPO_ROOT / "build" / "kernels_all_q38.o")

    def _assert_static_clean(self, name: str, max_reg_limit: int) -> None:
        raw = self.kernels[name].code
        insns = list(codec.instructions(raw, base=0, arch="SM70"))
        self.assertGreater(len(insns), 32)
        self.assertLess(len(insns), 768)  # 12 KiB L0I$ cliff

        # Exact 128-bit round-trip
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=0), raw)

        max_reg = -1
        for ins in insns:
            op = ins.form.name
            self.assertNotIn("IMNMX", op)
            self.assertNotEqual(ins.control.wr, 6)
            self.assertNotEqual(ins.control.rd, 6)
            eff = hazards.operands(ins)
            self.assertEqual(eff.malformed, [])
            rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
            if rmask:
                max_reg = max(max_reg, rmask.bit_length() - 1)
            if op.startswith(("LDS", "STS")):
                off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                self.assertGreaterEqual(off, 0)
                self.assertLess(off, SMEM_BYTES)

        self.assertLessEqual(max_reg, max_reg_limit)
        findings = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
        self.assertEqual(findings, [], f"unexpected findings in {name}: {findings}")

    def test_static_invariants_both_fused_kernels(self) -> None:
        """Both fused kernels must pass round-trip, register budget, L0I$ cap, 0 errs, 0 warnings."""
        self._assert_static_clean("k_qk_norm_rope_kv_write_q8_0_64_sm70", max_reg_limit=41)
        self._assert_static_clean("k_nvlink_ar_f32_res_rmsnorm_b8_sm70", max_reg_limit=51)

    def test_qk_norm_rope_kv_write_bit_exact_vs_unfused(self) -> None:
        """0-ULP byte-for-byte identity vs unfused Q-norm + Q8_0_64 KV-write across modes."""
        k_q = self.kernels["k_qk_norm_rope_kv_256_batch_q38"].code
        k_kv = self.kernels["k_kv_write_q8_0_64_sm70"].code
        k_fused = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_sm70"].code
        rng = random.Random(3901)

        cases = [
            # (b, grid_y, start_pos, mode, use_knorm, use_state)
            (1, 1, 0, "normal", True, True),
            (3, 3, 5, "normal", True, True),
            (2, 4, 17, "extreme", True, True),     # oversized grid_y checks ctaid.y >= B exit
            (1, 1, 4097, "normal", True, True),    # >4K context position offset check
            (1, 1, 3, "zeros", True, True),        # amax == 0 zero-block safe
            (1, 1, 2, "negative", True, True),
            (1, 1, 1, "subnormal", True, True),
            (2, 2, 4, "normal", False, True),      # k_norm_va == 0
            (2, 2, 6, "normal", True, False),      # state_va == 0 immediate mode
        ]

        cos_tab, sin_tab = _make_rope_tables(4104)

        for b, grid_y, start_pos, mode, use_knorm, use_state in cases:
            with self.subTest(b=b, grid_y=grid_y, start_pos=start_pos, mode=mode,
                              use_knorm=use_knorm, use_state=use_state):
                max_seq = start_pos + b + 2
                qg_bytes = _pack_f32(_gen_vals(rng, b * 6144, mode))
                k_in_bytes = _pack_f32(_gen_vals(rng, b * 512, mode))
                v_in_bytes = _pack_f32(_gen_vals(rng, b * 512, mode))
                qn_bytes = _pack_f32([rng.uniform(0.5, 1.5) for _ in range(256)])
                kn_bytes = _pack_f32([rng.uniform(0.5, 1.5) for _ in range(256)])

                st = bytearray(64)
                struct.pack_into("<I", st, 0, start_pos)
                struct.pack_into("<I", st, 16, b)

                q_out_sz = b * 3072 * 4 + 64
                kv_q8_sz = max_seq * 2 * 256 + 64
                kv_sc_sz = max_seq * 2 * 4 * 4 + 64

                def _alloc_mem():
                    m = emu_sm70.GlobalMemory()
                    vas = {
                        "qg": 0x0400000,
                        "k_in": 0x0800000,
                        "v_in": 0x0C00000,
                        "q_out": 0x1000000,
                        "kq": 0x1400000,
                        "ks": 0x1800000,
                        "vq": 0x1C00000,
                        "vs": 0x2000000,
                        "qn": 0x2400000,
                        "kn": 0x2800000,
                        "cos": 0x2C00000,
                        "sin": 0x3000000,
                        "st": 0x3400000,
                    }
                    m.map_region(vas["qg"], qg_bytes, readonly=True)
                    m.map_region(vas["k_in"], k_in_bytes, readonly=True)
                    m.map_region(vas["v_in"], v_in_bytes, readonly=True)
                    m.map_region(vas["q_out"], bytes([CANARY_BYTE]) * q_out_sz)
                    m.map_region(vas["kq"], bytes([CANARY_BYTE]) * kv_q8_sz)
                    m.map_region(vas["ks"], bytes([CANARY_BYTE]) * kv_sc_sz)
                    m.map_region(vas["vq"], bytes([CANARY_BYTE]) * kv_q8_sz)
                    m.map_region(vas["vs"], bytes([CANARY_BYTE]) * kv_sc_sz)
                    m.map_region(vas["qn"], qn_bytes, readonly=True)
                    m.map_region(vas["kn"], kn_bytes, readonly=True)
                    m.map_region(vas["cos"], cos_tab, readonly=True)
                    m.map_region(vas["sin"], sin_tab, readonly=True)
                    m.map_region(vas["st"], bytes(st), readonly=True)
                    return m, vas

                # Reference unfused pair (note k_qk_norm_rope_kv_256_batch_q38 always uses state_va)
                m_ref, vr = _alloc_mem()
                cb_q = struct.pack(
                    "<11Q",
                    vr["qg"], vr["k_in"], vr["v_in"], vr["q_out"],
                    0, 0, vr["qn"], vr["kn"], vr["cos"], vr["sin"], vr["st"],
                )
                _run_sm70(k_q, (12, grid_y, 1), (32, 1, 1), cb_q, m_ref)

                cb_kv = struct.pack(
                    "<10Q2I",
                    vr["k_in"], vr["v_in"],
                    vr["kq"], vr["ks"], vr["vq"], vr["vs"],
                    vr["kn"] if use_knorm else 0,
                    vr["cos"], vr["sin"],
                    vr["st"] if use_state else 0,
                    0 if use_state else start_pos,
                    0 if use_state else b,
                )
                _run_sm70(k_kv, (2, grid_y, 1), (128, 1, 1), cb_kv, m_ref)

                # Fused 1-QMD kernel
                m_fus, vf = _alloc_mem()
                cb_f = struct.pack(
                    "<10Q2I3Q",
                    vf["k_in"], vf["v_in"],
                    vf["kq"], vf["ks"], vf["vq"], vf["vs"],
                    vf["kn"] if use_knorm else 0,
                    vf["cos"], vf["sin"],
                    vf["st"] if use_state else 0,
                    0 if use_state else start_pos,
                    0 if use_state else b,
                    vf["qg"], vf["q_out"], vf["qn"],
                )
                _run_sm70(k_fused, (14, grid_y, 1), (128, 1, 1), cb_f, m_fus)

                for key, sz in (("q_out", q_out_sz), ("kq", kv_q8_sz), ("ks", kv_sc_sz),
                                ("vq", kv_q8_sz), ("vs", kv_sc_sz)):
                    self.assertEqual(
                        m_fus.read_raw(vf[key], sz),
                        m_ref.read_raw(vr[key], sz),
                        f"byte drift on {key}",
                    )
                # Guard tail canary untouched
                self.assertEqual(m_fus.read_raw(vf["q_out"] + b * 3072 * 4, 64), bytes([CANARY_BYTE]) * 64)
                # Unwritten prefix slots untouched
                if start_pos > 0:
                    self.assertEqual(m_fus.read_raw(vf["kq"], start_pos * 512), bytes([CANARY_BYTE]) * (start_pos * 512))

    def test_nvlink_ar_f32_res_rmsnorm_bit_exact_and_sync_protocol(self) -> None:
        """0-ULP byte-for-byte identity vs Layer-63 FP32 AR2 + out_norm, incl. NVLink flag signal/poll."""
        k_ar = self.kernels["k_nvlink_allreduce_batch_add_v2"].code
        k_rn = self.kernels["k_rmsnorm_batch_f16_q38"].code
        k_fus = self.kernels["k_nvlink_ar_f32_res_rmsnorm_b8_sm70"].code
        rng = random.Random(3902)

        cases = [
            # (b, grid_x, call_seq, mode, enable_sync)
            (1, 1, 0, "normal", False),
            (1, 1, 7, "normal", True),
            (2, 3, 42, "extreme", True),    # oversized grid_x checks ctaid.x >= B exit
            (1, 1, 1, "zeros", True),
            (1, 1, 2, "cancel", True),      # exact self == -peer cancellation
        ]

        for b, grid_x, call_seq, mode, enable_sync in cases:
            with self.subTest(b=b, grid_x=grid_x, call_seq=call_seq, mode=mode, enable_sync=enable_sync):
                n = b * 5120
                x_init = _gen_vals(rng, n, "normal" if mode == "cancel" else mode)
                if mode == "cancel":
                    self_vals = _gen_vals(rng, n, "normal")
                    peer_vals = [-v for v in self_vals]
                else:
                    self_vals = _gen_vals(rng, n, mode)
                    peer_vals = _gen_vals(rng, n, mode)
                w_vals = [rng.uniform(0.5, 1.5) for _ in range(5120)]
                expected_step = call_seq * 128 + 128

                st = bytearray(64)
                struct.pack_into("<I", st, 16, b)
                struct.pack_into("<I", st, 20, call_seq)

                x_sz = n * 4 + 64
                out_sz = n * 2 + 64
                x_buf = _pack_f32(x_init) + bytes([CANARY_BYTE]) * 64

                def _alloc_mem():
                    m = emu_sm70.GlobalMemory()
                    vas = {
                        "out": 0x100000,
                        "x": 0x200000,
                        "self": 0x300000,
                        "peer": 0x400000,
                        "w": 0x500000,
                        "st": 0x600000,
                        "my_flag": 0x700000,
                        "peer_flag": 0x800000,
                    }
                    m.map_region(vas["out"], bytes([CANARY_BYTE]) * out_sz)
                    m.map_region(vas["x"], x_buf)
                    m.map_region(vas["self"], _pack_f32(self_vals), readonly=True)
                    m.map_region(vas["peer"], _pack_f32(peer_vals), readonly=True)
                    m.map_region(vas["w"], _pack_f32(w_vals), readonly=True)
                    m.map_region(vas["st"], bytes(st), readonly=True)
                    # Pre-seed local flag to expected_step (simulates peer arrival)
                    m.map_region(vas["my_flag"], struct.pack("<I", expected_step) + bytes(60))
                    m.map_region(vas["peer_flag"], struct.pack("<I", 0) + bytes(60))
                    return m, vas

                # Reference unfused pair (use exact active CTAs for speed: ceil(n/1024) = 5*b)
                m_ref, vr = _alloc_mem()
                # Explicit offset packing for k_nvlink_allreduce_batch_add_v2:
                # 0x160=x, 0x168=self, 0x170=peer, 0x178=state, 0x180=dim(u32),
                # 0x188=my_flag(u64), 0x190=peer_flag(u64), 0x198=ar_slot_id(u32)
                cb_ar_buf = bytearray(0x40)
                struct.pack_into("<4Q", cb_ar_buf, 0x00, vr["x"], vr["self"], vr["peer"], vr["st"])
                struct.pack_into("<I", cb_ar_buf, 0x20, 5120)
                struct.pack_into("<2Q", cb_ar_buf, 0x28, vr["my_flag"], vr["peer_flag"])
                struct.pack_into("<I", cb_ar_buf, 0x38, 128)
                _run_sm70(k_ar, (5 * b, 1, 1), (256, 1, 1), bytes(cb_ar_buf), m_ref)

                cb_rn = struct.pack("<4Q", vr["out"], vr["x"], vr["w"], vr["st"])
                _run_sm70(k_rn, (b, 1, 1), (256, 1, 1), cb_rn, m_ref)

                # Fused 1-QMD kernel
                m_fus, vf = _alloc_mem()
                cb_f = struct.pack(
                    "<8QI",
                    vf["out"], vf["x"], vf["self"], vf["peer"],
                    vf["w"], vf["st"],
                    vf["my_flag"] if enable_sync else 0,
                    vf["peer_flag"] if enable_sync else 0,
                    128,
                )
                _run_sm70(k_fus, (grid_x, 1, 1), (256, 1, 1), cb_f, m_fus)

                self.assertEqual(m_fus.read_raw(vf["x"], x_sz), m_ref.read_raw(vr["x"], x_sz), "x_f32 byte drift")
                self.assertEqual(m_fus.read_raw(vf["out"], out_sz), m_ref.read_raw(vr["out"], out_sz), "out_f16 byte drift")
                self.assertEqual(m_fus.read_raw(vf["x"] + n * 4, 64), bytes([CANARY_BYTE]) * 64)
                self.assertEqual(m_fus.read_raw(vf["out"] + n * 2, 64), bytes([CANARY_BYTE]) * 64)

                got_peer_flag = struct.unpack("<I", m_fus.read_raw(vf["peer_flag"], 4))[0]
                self.assertEqual(got_peer_flag, expected_step if enable_sync else 0)


class TestB1BarrierSafetyAndWiring(unittest.TestCase):
    """Static source invariants proving every mandatory Volta SM70 barrier stays intact."""

    def test_nvrm_qmd_constants_unchanged(self) -> None:
        consts = (REPO_ROOT / "engine/driver/nvrm_consts.inc").read_text(encoding="utf-8")
        self.assertRegex(consts, r"%define\s+QMD_DW4_DEP_LINK\s+0x00006000\b")
        self.assertRegex(consts, r"%define\s+QMD_DW5_INVALIDATE\s+0x20000000\b")
        self.assertRegex(consts, r"%define\s+QMD_DW11_FLAGS\s+0x44034000\b")
        self.assertRegex(consts, r"%define\s+QMD_DW11_SYSMEMBAR\s+0x44014000\b")

    def test_mandatory_sysmembars_unconditional_in_b8_graph(self) -> None:
        src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        m_start = src.index(".b8_mode_lp:")
        m_end = src.index(".b8_modes_done:")
        b8 = src[m_start:m_end]

        # 1. Producer GEMMs writing PEER_PART0_OFF / PEER_PART1_OFF MUST unconditionally set QMD_DW11_SYSMEMBAR
        self.assertRegex(
            b8,
            r"SL_GDN_OUT\s*\*\s*GSLOT_SIZE[\s\S]{0,400}call\s+emit_bn8_gemm\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )
        self.assertRegex(
            b8,
            r"SL_ATT_O\s*\*\s*GSLOT_SIZE[\s\S]{0,400}call\s+emit_bn8_gemm\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )
        self.assertRegex(
            b8,
            r"SL_FFN_DOWN\s*\*\s*GSLOT_SIZE[\s\S]{0,400}call\s+emit_bn8_gemm\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )

        # 2. Layer-63 ffn_down MUST stay FP32 (r9d = 0)
        self.assertRegex(b8, r"cmp\s+r14d,\s*63\n\s+jne\s+\.b8_fd_go\n\s+xor\s+r9d,\s*r9d")

        # 3. Both GGUF and Diamond k_argmax_b8_reduce_sm70 (host CTRL_OUT_OFF write) MUST keep unconditional SYSMEMBAR
        argmax_hits = re.findall(
            r"EMIT_Q\s+k_argmax_b8_reduce_sm70[^\n]*\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
            b8,
        )
        self.assertEqual(len(argmax_hits), 2)

        # 4. Embed, AR1, AR2 (covers DUMP_DF2_TAPS sysmem dump), and Layer-63 AR2
        #    (both fused and unfused) keep unconditional QMD_DW11_SYSMEMBAR
        #    (L1_SYSMEMBAR trim was dropped after real-silicon profiling showed
        #    -143 us AR latency shifting into +209 us producer GEMM drains).
        self.assertRegex(
            b8,
            r"call\s+emit_embed_q38\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )
        ar_f16_hits = re.findall(
            r"EMIT_Q\s+k_nvlink_ar_f16_res_rmsnorm_b8_sm70[^\n]*\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
            b8,
        )
        self.assertEqual(len(ar_f16_hits), 2)
        self.assertRegex(
            b8,
            r"EMIT_Q\s+k_nvlink_ar_f32_res_rmsnorm_b8_sm70[^\n]*\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )
        self.assertRegex(
            b8,
            r"EMIT_Q\s+k_nvlink_allreduce_batch_add_v2[^\n]*\n\s+mov\s+dword \[rax \+ 11\*4\], QMD_DW11_SYSMEMBAR",
        )
        self.assertNotIn("g_no_sysmembar_trim", src)

        # 6. All 3 QMD trims (16x QK-norm+KV-write, 1x L63 AR2+out_norm, 1x host perm_lut remap) wired
        self.assertIn("EMIT_Q  k_qk_norm_rope_kv_write_q8_0_64_sm70, 14, 1, 128, 48, 0x400", b8)
        self.assertIn("EMIT_Q  k_nvlink_ar_f32_res_rmsnorm_b8_sm70, 1, 1, 256, 64, 0x400", b8)
        self.assertIn("g_b8_host_remap_active", b8)

        # 7. Sampling toggle-off restores QMD_DW11_FLAGS (L1_MEMBAR | FE_SYSMEMBAR), never 0
        self.assertRegex(src, r"\.slt_po_clr:\n\s+mov\s+dword \[rbx \+ 11\*4\], QMD_DW11_FLAGS")

        # 8. Both B<=8 greedy readers invoke q38_b8_remap_tok_edx
        self.assertRegex(src, r"\.b8_use_g0:\n\s+call\s+q38_b8_remap_tok_edx")
        df2 = (REPO_ROOT / "engine/qwen38/dflash2_runtime.inc").read_text(encoding="utf-8")
        self.assertRegex(df2, r"\.red_g0:\n\s+call\s+q38_b8_remap_tok_edx")

        # 9. No DEP_TYPE_QUEUE introduced anywhere
        self.assertNotIn("DEP_TYPE_QUEUE", src)

    @unittest.skipUnless(
        shutil.which("nasm") and shutil.which("ld"),
        "requires nasm and ld",
    )
    def test_host_perm_lut_x86_harness_matches_safetensors_split(self) -> None:
        """Assemble & run exact q38_b8_init_perm_host_lut / q38_b8_remap_tok_edx routines."""
        src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        fn_start = src.index("q38_b8_init_perm_host_lut:")
        fn_end = src.index("\n; q38_run_target_top20_merge", fn_start)
        fn_asm = src[fn_start:fn_end]

        harness = f"""
bits 64
default rel
%define VOCAB_SIZE {VOCAB_SIZE}
%define VOCAB_HALF {VOCAB_HALF}
extern sys_exit_group
global _start

section .bss
alignb 64
raw_lut:                resd VOCAB_SIZE
g_b8_perm_host_lut:     resd VOCAB_SIZE
g_b8_perm_lut_ready:    resd 1
g_b8_host_remap_active: resd 1

section .text
{fn_asm}

_start:
    ; Fill raw_lut[i] = (i * 2654435761) ^ 0x12345
    lea     rdi, [rel raw_lut]
    xor     ecx, ecx
.fill:
    mov     eax, ecx
    imul    eax, eax, 0x9e3779b1
    xor     eax, 0x12345
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, VOCAB_SIZE
    jb      .fill

    ; Case 1: NULL ptr -> ready == 0
    xor     edi, edi
    xor     esi, esi
    call    q38_b8_init_perm_host_lut
    cmp     dword [rel g_b8_perm_lut_ready], 0
    jne     .fail1

    ; Case 2: pre_sharded = 0 (even/odd 32-u32 blocks across 248,320 entries), check rdi preserved
    lea     rdi, [rel raw_lut]
    mov     r12, rdi
    xor     esi, esi
    call    q38_b8_init_perm_host_lut
    cmp     rdi, r12
    jne     .fail2
    cmp     dword [rel g_b8_perm_lut_ready], 1
    jne     .fail3

    mov     dword [rel g_b8_host_remap_active], 1
    lea     r13, [rel raw_lut]
    xor     ecx, ecx
.chk_eo:
    cmp     ecx, VOCAB_SIZE
    jae     .eo_ok
    ; Expected index in raw_lut for GPU perm slot ecx:
    ;   if ecx < VOCAB_HALF: blk = ecx >> 5; raw_idx = (blk << 6) | (ecx & 31)
    ;   else: loc = ecx - VOCAB_HALF; blk = loc >> 5; raw_idx = (blk << 6) | 32 | (loc & 31)
    mov     eax, ecx
    cmp     eax, VOCAB_HALF
    jae     .odd
    mov     r8d, eax
    shr     r8d, 5
    shl     r8d, 6
    and     eax, 31
    or      r8d, eax
    jmp     .cmp_eo
.odd:
    sub     eax, VOCAB_HALF
    mov     r8d, eax
    shr     r8d, 5
    shl     r8d, 6
    or      r8d, 32
    and     eax, 31
    or      r8d, eax
.cmp_eo:
    mov     edx, ecx
    mov     r9, 0x55AA55AA11223344
    mov     rax, r9
    call    q38_b8_remap_tok_edx
    cmp     rax, r9
    jne     .fail4
    cmp     edx, [r13 + r8*4]
    jne     .fail5
    inc     ecx
    jmp     .chk_eo
.eo_ok:

    ; Case 3: OOB guard (pid == VOCAB_SIZE and 0xFFFFFFFF -> identity)
    mov     edx, VOCAB_SIZE
    call    q38_b8_remap_tok_edx
    cmp     edx, VOCAB_SIZE
    jne     .fail6
    mov     edx, 0xFFFFFFFF
    call    q38_b8_remap_tok_edx
    cmp     edx, 0xFFFFFFFF
    jne     .fail7

    ; Case 4: bypass when g_b8_host_remap_active == 0
    mov     dword [rel g_b8_host_remap_active], 0
    mov     edx, 12345
    call    q38_b8_remap_tok_edx
    cmp     edx, 12345
    jne     .fail8

    ; Case 5: pre_sharded = 1 (direct identity layout across all 248,320 entries)
    lea     rdi, [rel raw_lut]
    mov     esi, 1
    call    q38_b8_init_perm_host_lut
    mov     dword [rel g_b8_host_remap_active], 1
    xor     ecx, ecx
.chk_dir:
    cmp     ecx, VOCAB_SIZE
    jae     .ok
    mov     edx, ecx
    call    q38_b8_remap_tok_edx
    cmp     edx, [r13 + rcx*4]
    jne     .fail9
    inc     ecx
    jmp     .chk_dir

.ok:
    xor     edi, edi
    call    sys_exit_group
.fail1: mov edi, 1
        call sys_exit_group
.fail2: mov edi, 2
        call sys_exit_group
.fail3: mov edi, 3
        call sys_exit_group
.fail4: mov edi, 4
        call sys_exit_group
.fail5: mov edi, 5
        call sys_exit_group
.fail6: mov edi, 6
        call sys_exit_group
.fail7: mov edi, 7
        call sys_exit_group
.fail8: mov edi, 8
        call sys_exit_group
.fail9: mov edi, 9
        call sys_exit_group
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            h_asm = tdp / "h.asm"
            h_o = tdp / "h.o"
            sys_o = tdp / "sys.o"
            exe = tdp / "h"
            h_asm.write_text(harness, encoding="utf-8")
            nasm_cmd = ["nasm", "-Werror", "-f", "elf64", f"-I{REPO_ROOT / 'engine/runtime'}"]
            subprocess.run(nasm_cmd + ["-o", str(h_o), str(h_asm)], check=True)
            subprocess.run(nasm_cmd + ["-o", str(sys_o), str(REPO_ROOT / "engine/runtime/syscalls.asm")], check=True)
            subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(h_o), str(sys_o)], check=True)
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"host perm_lut harness failed rc={res.returncode}")

    @unittest.skipUnless(
        (REPO_ROOT / "voltasm").is_file(),
        "requires built ./voltasm",
    )
    def test_cli_flags_accepted_and_documented(self) -> None:
        exe = str(REPO_ROOT / "voltasm")
        for flag in ("--no-b1-qmd-trim",):
            r = subprocess.run([exe, flag, "--help"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(flag, r.stdout)


if __name__ == "__main__":
    unittest.main()
