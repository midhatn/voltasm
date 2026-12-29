#!/usr/bin/env python3
"""Static regression guards for Gated DeltaNet (GDN) FP32 double-exp decay precision.

Verifies clean-room MIT invariants across all shipped Volta SM70 GDN kernels and host loaders:
  1. Zero packed FP16 arithmetic (HADD2 non-.F32, HMUL2, HFMA2, HSET2, HMNMX2) in any GDN kernel.
  2. Any HADD2.F32 instruction is strictly a lossless FP16 -> FP32 widen (-RZ.H0_H0).
  3. Zero F2F.F16.F32 output-pack instruction feeds any MUFU.LG2/MUFU.EX2 decay chain across the CFG.
  4. Q23_KAHAN_GATES and P3_KAHAN_GATES macros implement pure-FP32 Kahan-compensated softplus + exp.
  5. Host safetensors & GGUF loaders keep A_log (-exp in 80-bit x87) and dt_bias in FP32.
"""
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import check_raw_sm70 as cr  # noqa: E402

REQUIRED_GDN_KERNELS = (
    "k_gdn_decode_fused_b8_sm70",
    "k_gdn_decode_fused_multislot_sm70",
    "k_gdn_decode_fused_multislot_v2_sm70",
    "k_ab_gates_sk10_reduce_sm70",
    "k_gdn_wy_prep_32_f16_sm70",
    "k_gdn_wy_recur_32_v2_f16_sm70",
    "k_delta128_prefill_f16_sm70",
    "k_delta128_prefill_sm70",
    "k_delta128_flush_tail_sm70",
    "k_gdn_ab_f16_sk10_sm70",
    "k_conv4_silu_l2_fused_q38",
    "k_conv4_silu_l2_f16_q38",
    "k_conv4_silu_spec_q38",
    "k_loop_gdn_chase_decay_sm70",
    "k_loop_treewy_gdn_verify_sm70",
)

PURE_FP32_DECAY_KERNELS = (
    "k_ab_gates_sk10_reduce_sm70",
    "k_loop_gdn_chase_decay_sm70",
    "k_loop_treewy_gdn_verify_sm70",
)

DECAY_SLICE_KERNELS = (
    "k_gdn_decode_fused_b8_sm70",
    "k_gdn_decode_fused_multislot_sm70",
    "k_gdn_decode_fused_multislot_v2_sm70",
    "k_gdn_wy_prep_32_f16_sm70",
)

FORBIDDEN_FP16_BASES = {"HMUL2", "HFMA2", "HSET2", "HMNMX2"}
HADD2_WIDEN_RE = re.compile(
    r"^(?:@!?P\d+\s+)?HADD2\.F32\s+R\d+,\s*R\d+\.(?:H0_H0|H1_H1),\s*-RZ\.H0_H0$"
)


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _extract_macro(text, name):
    m = re.search(rf"^%macro\s+{re.escape(name)}\b[^\n]*\n(.*?)^%endmacro\b", text, re.M | re.S)
    if not m:
        return None
    lines = []
    for raw in m.group(1).splitlines():
        code = raw.split(";", 1)[0].strip()
        if code:
            lines.append(code)
    return lines


def _load_gdn_disasm():
    obj = REPO_ROOT / "build" / "kernels_all_q38.o"
    tmp_ctx = None
    if not obj.is_file():
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gdn_fp32_")
        obj = Path(tmp_ctx.name) / "kernels_all_q38.o"
        subprocess.check_call(
            [
                "nasm", "-Werror", "-f", "elf64",
                "-Iengine/driver", "-Iengine/runtime", "-Iengine/kernels", "-Iengine/qwen38",
                "-o", str(obj), "engine/kernels/kernels_all_q38.asm",
            ],
            cwd=str(REPO_ROOT),
        )
    try:
        nm = subprocess.check_output(["nm", "-n", str(obj)], text=True)
        syms = []
        end = None
        for line in nm.splitlines():
            p = line.split()
            if len(p) == 3 and p[1] == "R" and p[2].startswith("k_"):
                syms.append((int(p[0], 16), p[2]))
            if line.endswith(" sass_kernels_end"):
                end = int(p[0], 16)
        with tempfile.TemporaryDirectory(prefix="gdn_ro_") as td:
            ro_path = Path(td) / "ro.bin"
            subprocess.check_call(
                ["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro_path)]
            )
            blob = ro_path.read_bytes()
        if end is None:
            end = len(blob)
        out = {}
        for i, (off, name) in enumerate(syms):
            if not any(tok in name for tok in ("gdn", "delta", "ab_gates", "conv4", "treewy")):
                continue
            nxt = syms[i + 1][0] if i + 1 < len(syms) else end
            chunk = blob[off:nxt]
            out[name] = cr.disassemble_chunk(chunk, backend="builtin", name=name)
        return out
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_cfg(dis):
    insns = []
    pc_to_idx = {}
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*);", line)
        if not m:
            continue
        pc = int(m.group(1), 16)
        txt = m.group(2).strip()
        pc_to_idx[pc] = len(insns)
        insns.append((pc, txt))
    end_idx = len(insns)
    for idx, (pc, txt) in enumerate(insns):
        bm = re.match(r"^BRA\s+0x([0-9a-fA-F]+)", txt)
        if bm and int(bm.group(1), 16) == pc:
            end_idx = idx
            break
    insns = insns[:end_idx]
    parsed = [cr.parse_rw(txt) for _, txt in insns]
    preds = {i: [] for i in range(len(insns))}
    for idx, (_, txt) in enumerate(insns):
        op, *_, ops_str = parsed[idx]
        is_pred = txt.startswith("@")
        if op == "EXIT":
            if is_pred and idx + 1 < len(insns):
                preds[idx + 1].append(idx)
        elif op == "BRA":
            bm = re.search(r"0x([0-9a-fA-F]+)", ops_str)
            if bm:
                tpc = int(bm.group(1), 16)
                if tpc in pc_to_idx and pc_to_idx[tpc] < len(insns):
                    preds[pc_to_idx[tpc]].append(idx)
            if is_pred and idx + 1 < len(insns):
                preds[idx + 1].append(idx)
        elif idx + 1 < len(insns):
            preds[idx + 1].append(idx)
    return insns, parsed, preds


@unittest.skipUnless(
    shutil.which("nm") and shutil.which("objcopy")
    and ((REPO_ROOT / "build" / "kernels_all_q38.o").is_file() or shutil.which("nasm")),
    "requires build/kernels_all_q38.o (or nasm) plus GNU nm/objcopy",
)
class GdnBinaryFp32DecayTests(unittest.TestCase):
    """Binary SM70 disassembly checks across all shipped GDN/DeltaNet kernels."""

    @classmethod
    def setUpClass(cls):
        cls.dis_map = _load_gdn_disasm()

    def test_all_gdn_kernels_zero_packed_fp16_arithmetic(self):
        for req in REQUIRED_GDN_KERNELS:
            self.assertIn(req, self.dis_map, f"missing expected GDN kernel {req}")

        for name, dis in sorted(self.dis_map.items()):
            with self.subTest(kernel=name):
                for line in dis.splitlines():
                    m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*);", line)
                    if not m:
                        continue
                    txt = m.group(2).strip()
                    body = re.sub(r"^@!?P\d+\s+", "", txt)
                    op = body.split(None, 1)[0]
                    base = op.split(".", 1)[0]
                    self.assertNotIn(
                        base, FORBIDDEN_FP16_BASES,
                        f"{name} uses packed FP16 op {txt}",
                    )
                    if base == "HADD2":
                        self.assertRegex(
                            txt, HADD2_WIDEN_RE,
                            f"{name} uses non-widening HADD2: {txt}",
                        )

    def test_pure_decay_kernels_have_zero_fp16_conversions(self):
        for name in PURE_FP32_DECAY_KERNELS:
            with self.subTest(kernel=name):
                dis = self.dis_map[name]
                self.assertNotRegex(dis, r"\b(?:HADD2|HMUL2|HFMA2|HSET2|HMNMX2|F2F\.F16)\b")

    def test_f2f_f16_never_feeds_mufu_decay_ops(self):
        for name in DECAY_SLICE_KERNELS:
            with self.subTest(kernel=name):
                insns, parsed, preds = _parse_cfg(self.dis_map[name])
                # Seed backward register reachability at every MUFU.EX2 / MUFU.LG2 source reg.
                visited = set()
                wl = []
                for idx, (pc, _) in enumerate(insns):
                    op, _, r_regs, *_ = parsed[idx]
                    if op in ("MUFU.EX2", "MUFU.LG2"):
                        for r in r_regs:
                            for p in preds[idx]:
                                st = (p, r)
                                if st not in visited:
                                    visited.add(st)
                                    wl.append(st)
                while wl:
                    idx, reg = wl.pop()
                    pc, txt = insns[idx]
                    op, w_regs, r_regs, *_ = parsed[idx]
                    if reg in w_regs:
                        self.assertFalse(
                            op.startswith("F2F.F16"),
                            f"{name}: F2F.F16 at 0x{pc:04x} ({txt}) feeds MUFU decay via R{reg}",
                        )
                        # Propagate through register-to-register ALU/MUFU producers, stop at loads/constants.
                        if not op.startswith(("LDG", "LDS", "S2R", "CS2R")):
                            for sr in r_regs:
                                for p in preds[idx]:
                                    st = (p, sr)
                                    if st not in visited:
                                        visited.add(st)
                                        wl.append(st)
                        if not txt.startswith("@"):
                            continue
                    for p in preds[idx]:
                        st = (p, reg)
                        if st not in visited:
                            visited.add(st)
                            wl.append(st)


class GdnSourceAndMathPrecisionTests(unittest.TestCase):
    """Macro structure, host loader precision, and numerical accuracy guards."""

    def test_kahan_gate_macros_pure_fp32_double_exp(self):
        fused_src = (REPO_ROOT / "engine/kernels/kernels_gdn_decode_fused_sm70.asm").read_text(encoding="utf-8")
        nongemm_src = (REPO_ROOT / "engine/kernels/kernels_nongemm_fused_sm70.asm").read_text(encoding="utf-8")
        q23 = _extract_macro(fused_src, "Q23_KAHAN_GATES")
        p3 = _extract_macro(nongemm_src, "P3_KAHAN_GATES")
        self.assertIsNotNone(q23, "Q23_KAHAN_GATES macro missing")
        self.assertIsNotNone(p3, "P3_KAHAN_GATES macro missing")
        self.assertEqual(len(q23), len(p3), "Q23_KAHAN_GATES and P3_KAHAN_GATES diverged in length")

        allowed = {
            "S_FADD_R", "S_FADD_I", "S_FSUB_R", "S_FMUL_R", "S_FMUL_I",
            "S_FFMA_I", "S_FMAX_R", "S_FMAX_ABS_R", "S_MUFU", "S_NOP",
        }
        for label, lines in (("Q23_KAHAN_GATES", q23), ("P3_KAHAN_GATES", p3)):
            mnems = [ln.split()[0] for ln in lines]
            for m in mnems:
                self.assertIn(m, allowed, f"{label} contains non-FP32 op {m}")
            joined = "\n".join(lines)
            self.assertIn("MUFU_LG2", joined)
            self.assertIn("MUFU_EX2", joined)
            self.assertIn("MUFU_RCP", joined)

        # Ensure all 3 gate-producing kernels invoke the Kahan macro.
        self.assertGreaterEqual(len(re.findall(r"^\s+Q23_KAHAN_GATES\b", fused_src, re.M)), 2)
        self.assertGreaterEqual(len(re.findall(r"^\s+P3_KAHAN_GATES\b", nongemm_src, re.M)), 1)

    def test_loaders_preserve_fp32_a_log_and_dt_bias(self):
        st_src = (REPO_ROOT / "engine/qwen38/safetensors_vfp6.asm").read_text(encoding="utf-8")
        self.assertRegex(
            st_src,
            r"CL_LAY\s+s_l_ga2\s*,\s*SL_GDN_A\s*,\s*\(TFLAG_HF_VPERM\s*\|\s*TFLAG_NEG_EXP\)",
        )
        m = re.search(r"^\.uo_raw_neg_exp:\n(.*?)^\.uo_ne_dma:", st_src, re.M | re.S)
        self.assertIsNotNone(m, ".uo_raw_neg_exp x87 block missing")
        x87_blk = m.group(1)
        for ins in ("fld     dword", "fldl2e", "fmulp", "frndint", "f2xm1", "fscale", "fchs", "fstp    dword"):
            self.assertIn(ins, x87_blk, f"missing 80-bit x87 instruction '{ins}' in .uo_raw_neg_exp")

        gguf_src = (REPO_ROOT / "engine/qwen38/gguf_qwen38.asm").read_text(encoding="utf-8")
        for line in gguf_src.splitlines():
            if re.search(r"\b(?:PS_SLOT|UP_SLOT)\s+SL_GDN_(?:A|DT)\b", line):
                self.assertNotIn("SH_PREDEQ", line, f"GGUF loader down-converted {line.strip()}")
                self.assertIn("SH_ROW_VPERM", line)

    def test_kahan_double_exp_fp32_numerical_accuracy(self):
        log2e = _f32(math.log2(math.e))
        neg_log2e = _f32(-math.log2(math.e))
        ln2 = _f32(math.log(2.0))
        max_abs_err = 0.0
        for a_log in (-8.0, -4.0, -1.0, 0.0, 1.5, 3.0, 4.0):
            # 80-bit x87 precomputed -exp(A_log) rounded to FP32.
            a_coef = _f32(-math.exp(a_log))
            for x in (-30.0, -16.0, -12.0, -6.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 6.0, 15.0, 30.0):
                xf = _f32(x)
                u = _f32(2.0 ** _f32(abs(xf) * neg_log2e))
                one_p_u = _f32(u + 1.0)
                lo = _f32(u - _f32(one_p_u - 1.0))
                corr = _f32(lo * _f32(1.0 / one_p_u))
                lg2_1pu = _f32(math.log2(one_p_u))
                ln_1pu = _f32(lg2_1pu * ln2 + corr)
                sp = _f32(max(xf, 0.0) + ln_1pu)
                log2_g = _f32(_f32(sp * a_coef) * log2e)
                g_f32 = 0.0 if log2_g < -149.0 else _f32(2.0 ** log2_g)

                sp_ref = math.log1p(math.exp(-abs(x))) + max(x, 0.0)
                arg_ref = -math.exp(a_log) * sp_ref
                g_ref = 0.0 if arg_ref < -745.0 else math.exp(arg_ref)
                err = abs(g_f32 - g_ref)
                if err > max_abs_err:
                    max_abs_err = err
        self.assertLess(max_abs_err, 5e-6, f"Kahan FP32 decay max_abs_err={max_abs_err:.3e}")


if __name__ == "__main__":
    unittest.main()
