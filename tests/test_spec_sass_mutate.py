# SPDX-License-Identifier: MIT
"""Unit and real-bytecode tests for pure x86-64 NASM Volta SM70 SASS mutator."""
import collections
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
INC = ROOT / "engine" / "qwen38" / "spec_sass_mutate.inc"
RUNNER_ASM = ROOT / "tests" / "ssm_test_runner.asm"
LEGAL_INC = ROOT / "engine" / "qwen38" / "spec_sass_legal.inc"
OBJ = ROOT / "build" / "kernels_all_q38.o"
TOOLCHAIN = ROOT / "toolchain"

MASK64 = (1 << 64) - 1

SSM_OP_M1_CTRL = 0x01
SSM_OP_M2_BAR = 0x02
SSM_OP_M3_REORDER = 0x04
SSM_OP_M4_RECOLOR = 0x08
SSM_OP_M5_FAULT = 0x10
SSM_OP_DEFAULT = 0x0F

PRED_PT = 7
RZ = 255


def ctrl(stall=4, no_yield=1, wr=7, rd=7, wait=0, reuse=0):
    return (
        ((stall & 15) << 41)
        | ((no_yield & 1) << 45)
        | ((wr & 7) << 46)
        | ((rd & 7) << 49)
        | ((wait & 63) << 52)
        | ((reuse & 15) << 58)
    )


def pack_slots(slots):
    return b"".join(struct.pack("<QQ", lo, hi) for lo, hi in slots)


def unpack_slots(data):
    assert len(data) % 16 == 0
    return [struct.unpack_from("<QQ", data, i) for i in range(0, len(data), 16)]


def enc_nop(c=None):
    return (0x7918, ctrl(1, 1) if c is None else c)


def enc_exit(pred=PRED_PT, c=None):
    return (0x094D | ((pred & 15) << 12), 0x03800000 | (ctrl(5, 1) if c is None else c))


def enc_bra(src_slot, dst_slot, pred=PRED_PT, c=None):
    off = (dst_slot - (src_slot + 1)) * 16
    lo = 0x0947 | ((pred & 15) << 12) | ((off & 0xFFFFFFFF) << 32)
    hi = 0x03800000 | ((off >> 32) & 0x3FFFF) | (ctrl(5, 1) if c is None else c)
    return (lo, hi)


def enc_bar(c=None):
    return (0x7B1D, ctrl(6, 1) if c is None else c)


def enc_fadd_r(d, a, b, c=None, pred=PRED_PT):
    lo = 0x0221 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, ctrl(4, 1) if c is None else c)


def enc_fmul_r(d, a, b, c=None, pred=PRED_PT):
    lo = 0x0220 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, 0x00400000 | (ctrl(4, 1) if c is None else c))


def enc_ffma_r(d, a, b, rc, c=None, pred=PRED_PT):
    lo = 0x0223 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, (rc & 255) | (ctrl(4, 1) if c is None else c))


def enc_hadd2_f32(d, a, c=None, pred=PRED_PT):
    lo = 0xA00000FF00000230 | ((pred & 15) << 12) | (d << 16) | (a << 24)
    return (lo, 0x4800 | (ctrl(9, 1) if c is None else c))


def enc_hfma2_r(d, a, b, rc, c=None, pred=PRED_PT):
    lo = 0x0231 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, (rc & 255) | (ctrl(9, 1) if c is None else c))


def enc_iadd3_r(d, a, b, rc, c=None, pred=PRED_PT, p_out=7, q_in=7):
    lo = 0x0210 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    hi = 0x0471E000 | ((p_out & 7) << 17) | (7 << 20) | ((q_in & 7) << 23) | (rc & 255)
    if q_in < 7:
        hi |= 0x400
    return (lo, hi | (ctrl(4, 1) if c is None else c))


def enc_iadd3_i(d, a, imm, rc, c=None, pred=PRED_PT):
    lo = 0x0810 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((imm & 0xFFFFFFFF) << 32)
    return (lo, 0x07FFE000 | (rc & 255) | (ctrl(4, 1) if c is None else c))


def enc_lop3_i(d, a, imm, rc=RZ, lut=0xC0, c=None, pred=PRED_PT):
    lo = 0x0812 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((imm & 0xFFFFFFFF) << 32)
    hi = 0x078E0000 | ((lut & 255) << 8) | (rc & 255)
    return (lo, hi | (ctrl(4, 1) if c is None else c))


def enc_mov_i(d, imm, c=None, pred=PRED_PT):
    lo = 0x0424 | ((pred & 15) << 12) | (d << 16) | (RZ << 24) | ((imm & 0xFFFFFFFF) << 32)
    return (lo, 0x078E00FF | (ctrl(6, 1) if c is None else c))


def enc_imad_wide_r(d, a, b, rc, c=None, pred=PRED_PT):
    lo = 0x0225 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, 0x078E0000 | (rc & 255) | (ctrl(6, 1) if c is None else c))


def enc_isetp_r(p_dst, a, b, cmp_code=1, c=None, pred=PRED_PT):
    lo = 0x020C | ((pred & 15) << 12) | (a << 24) | (b << 32)
    hi = 0x03F00070 | ((cmp_code & 7) << 12) | ((p_dst & 7) << 17)
    return (lo, hi | (ctrl(12, 0) if c is None else c))


def enc_sel_r(d, a, b, q_src, c=None, pred=PRED_PT):
    lo = 0x0207 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, ((q_src & 7) << 23) | (ctrl(4, 1) if c is None else c))


def enc_lds(d, a, off=0, size=4, c=None, pred=PRED_PT):
    lo = 0x0984 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((off & 0xFFFFFF) << 40)
    return (lo, (size << 9) | (ctrl(4, 1, wr=0) if c is None else c))


def enc_sts(a, b, off=0, size=4, c=None, pred=PRED_PT):
    lo = 0x0388 | ((pred & 15) << 12) | (a << 24) | (b << 32) | ((off & 0xFFFFFF) << 40)
    return (lo, (size << 9) | (ctrl(4, 1, rd=1) if c is None else c))


def enc_ldg(d, a, off=0, size=4, strong=False, c=None, pred=PRED_PT):
    lo = 0x0381 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((off & 0xFFFFFF) << 40)
    scope = 0x001F6100 if strong else 0x001EE100
    return (lo, scope | (size << 9) | (ctrl(4, 1, wr=1) if c is None else c))


def enc_stg(a, b, off=0, size=4, c=None, pred=PRED_PT):
    lo = 0x0386 | ((pred & 15) << 12) | (a << 24) | (b << 32) | ((off & 0xFFFFFF) << 40)
    return (lo, 0x0010E100 | (size << 9) | (ctrl(4, 1, rd=2) if c is None else c))


def enc_hmma_f32(step, d, a, b, rc, c=None, pred=PRED_PT):
    lo = 0x0236 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    hi = 0x5400 | ((step & 3) << 15) | (rc & 255)
    return (lo, hi | (ctrl(2, 1) if c is None else c))


def enc_hmma_f16(step, d, a, b, rc, c=None, pred=PRED_PT):
    lo = 0x0236 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    hi = 0x0400 | ((step & 1) << 15) | (rc & 255)
    return (lo, hi | (ctrl(2, 1) if c is None else c))


def enc_mufu(d, b, subop=4, c=None, pred=PRED_PT):
    lo = 0x0308 | ((pred & 15) << 12) | (d << 16) | (b << 32)
    return (lo, ((subop & 15) << 10) | (ctrl(4, 1, wr=2) if c is None else c))


def enc_dmul(d, a, b, c=None, pred=PRED_PT):
    lo = 0x0228 | ((pred & 15) << 12) | (d << 16) | (a << 24) | (b << 32)
    return (lo, ctrl(9, 1, wr=3) if c is None else c)


def enc_cs2r(d, c=None, pred=PRED_PT):
    lo = 0x0805 | ((pred & 15) << 12) | (d << 16)
    return (lo, 0x00015200 | (ctrl(8, 1) if c is None else c))


def enc_shfl_bfly(d, a, lane_mask=16, c=None, pred=PRED_PT):
    lo = 0x0C001F0000000F89 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((lane_mask & 31) << 53)
    return (lo, 0x000E0000 | (ctrl(4, 1, wr=0) if c is None else c))


def enc_vote(d, p_dst, q_src=7, c=None, pred=PRED_PT):
    lo = 0x0806 | ((pred & 15) << 12) | (d << 16)
    return (lo, 0x100 | ((p_dst & 7) << 17) | ((q_src & 7) << 23) | (ctrl(4, 1) if c is None else c))


def enc_p2r(d, a, imm=0x7F, c=None, pred=PRED_PT):
    lo = 0x0803 | ((pred & 15) << 12) | (d << 16) | (a << 24) | ((imm & 0xFFFFFFFF) << 32)
    return (lo, ctrl(4, 1) if c is None else c)


def enc_r2p(a, imm=0x7F, c=None, pred=PRED_PT):
    lo = 0x0804 | ((pred & 15) << 12) | (a << 24) | ((imm & 0xFFFFFFFF) << 32)
    return (lo, ctrl(12, 0) if c is None else c)


def ref_splitmix64_seed(seed):
    x = seed & MASK64
    out = []
    for _ in range(4):
        x = (x + 0x9E3779B97F4A7C15) & MASK64
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        out.append((z ^ (z >> 31)) & MASK64)
    return out


def ref_xoshiro256ss(state, count):
    s = list(state)
    def rotl(x, k):
        return ((x << k) | (x >> (64 - k))) & MASK64
    res = []
    for _ in range(count):
        r = (rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
        res.append(r)
    return res


def slot_max_reg(slots):
    """Compute maximum non-RZ register index across a decoded SM70 stream."""
    def msz(hi):
        s = (hi >> 9) & 7
        return 4 if s == 6 else (2 if s == 5 else 1)

    mx = -1
    for lo, hi in slots:
        if lo == 0 and hi == 0:
            continue
        op = lo & 0xFFF
        dc = ac = bc = cc = 0
        if op in (0x210, 0x212, 0x216, 0x219, 0x223, 0x224, 0x226, 0x231):
            dc = ac = bc = cc = 1
        elif op in (0x810, 0x812, 0x816, 0x819, 0x823, 0x824, 0x424, 0x624):
            dc, ac, cc = 1, 1, 1
        elif op in (0x207, 0x208, 0x209, 0x220, 0x221, 0x232, 0x589):
            dc = ac = bc = 1
        elif op == 0x230:
            dc, ac, bc = 1, 1, (0 if (hi & 0x4000) else 1)
        elif op in (0x807, 0x820, 0x421, 0xF89, 0x803):
            dc, ac = 1, 1
        elif op in (0x20B, 0x20C):
            ac, bc = 1, 1
        elif op in (0x80C, 0x804):
            ac = 1
        elif op == 0x225:
            dc, ac, bc, cc = 2, 1, 1, 2
        elif op == 0x825:
            dc, ac, cc = 2, 1, 2
        elif op == 0x228:
            dc = ac = bc = 2
        elif op == 0x229:
            dc = ac = cc = 2
        elif op in (0x22B, 0x236):
            dc = ac = bc = cc = 2
        elif op in (0x304, 0x305, 0x306, 0x308, 0x309):
            dc, bc = 1, 1
        elif op == 0x310:
            dc, bc = 1, 2
        elif op == 0x312:
            dc, bc = 2, 1
        elif op == 0x313:
            dc, bc = 2, 2
        elif op == 0x381:
            dc, ac = msz(hi), 2
        elif op == 0x386:
            ac, bc = 2, msz(hi)
        elif op == 0x984:
            dc, ac = msz(hi), 1
        elif op == 0x388:
            ac, bc = 1, msz(hi)
        elif op == 0x3A8:
            dc, ac, bc = 1, 2, 1
        elif op == 0x805:
            dc = 2
        elif op in (0x806, 0x919):
            dc = 1
        for r, cnt in (
            ((lo >> 16) & 255, dc),
            ((lo >> 24) & 255, ac),
            ((lo >> 32) & 255, bc),
            (hi & 255, cc),
        ):
            if cnt and r != 255:
                mx = max(mx, min(254, r + cnt - 1))
    return mx


def assert_law1_and_ctrl(tc, slots, label=""):
    for i, (_lo, hi) in enumerate(slots):
        tc.assertEqual(hi >> 62, 0, f"{label} slot {i}: hi[63:62] nonzero")
        st = (hi >> 41) & 15
        ny = (hi >> 45) & 1
        wr = (hi >> 46) & 7
        rd = (hi >> 49) & 7
        if st >= 12:
            tc.assertEqual(ny, 0, f"{label} slot {i}: stall={st} with no_yield=1")
        tc.assertNotEqual(wr, 6, f"{label} slot {i}: reserved wr barrier 6")
        tc.assertNotEqual(rd, 6, f"{label} slot {i}: reserved rd barrier 6")


def load_elf_kernels(obj_path):
    raw = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr_off = secs[e_shstrndx][4]

    def cstr(base, idx):
        return raw[base + idx : raw.index(b"\x00", base + idx)].decode("utf-8")

    ridx, ro, sym, str_off = -1, b"", None, 0
    for i, s in enumerate(secs):
        if cstr(shstr_off, s[0]) == ".rodata":
            ridx = i
            ro = raw[s[4] : s[4] + s[5]]
        elif s[1] == 2:
            sym, str_off = s, secs[s[6]][4]
    ks = []
    for p in range(sym[4], sym[4] + sym[5], sym[9]):
        n, inf, _o, sh, v, _sz = struct.unpack_from("<IBBHQQ", raw, p)
        if sh == ridx and (inf >> 4) == 1:
            nm = cstr(str_off, n)
            if nm.startswith("k_") and not nm.endswith(("_end", "_size", "_start")):
                ks.append((v, nm))
    ks.sort()
    out = {}
    for i, (off, nm) in enumerate(ks):
        end = ks[i + 1][0] if i + 1 < len(ks) else len(ro)
        out[nm] = ro[off:end]
    return out


class TestSpecSassMutateContract(unittest.TestCase):
    def test_01_spdx_lf_guard_and_constants(self):
        for p in (INC, RUNNER_ASM, pathlib.Path(__file__).resolve()):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {p.name}")
            txt = raw.decode("utf-8")
            self.assertTrue(
                txt.splitlines()[0].endswith("SPDX-License-Identifier: MIT"),
                f"missing SPDX header in {p.name}",
            )
        inc = INC.read_text(encoding="utf-8")
        self.assertRegex(inc, r"(?m)^%ifndef\s+SPEC_SASS_MUTATE_INC\b")
        self.assertRegex(inc, r"(?m)^%define\s+SPEC_SASS_MUTATE_INC\b")
        for name, val in (
            ("SSM_OP_M1_CTRL", "0x01"),
            ("SSM_OP_M2_BAR", "0x02"),
            ("SSM_OP_M3_REORDER", "0x04"),
            ("SSM_OP_M4_RECOLOR", "0x08"),
            ("SSM_OP_M5_FAULT", "0x10"),
        ):
            self.assertRegex(inc, rf"(?m)^%define\s+{name}\s+{val}\b")
        self.assertRegex(inc, r"(?m)^%define\s+SSM_OP_DEFAULT\b")

    def test_02_exports_namespace_and_nasm_rules(self):
        inc = INC.read_text(encoding="utf-8")
        required = (
            "ssm_rng_seed",
            "ssm_rng_next",
            "ssm_rng_save",
            "ssm_rng_load",
            "ssm_mutate_m1_ctrl",
            "ssm_mutate_m2_bar",
            "ssm_mutate_m3_reorder",
            "ssm_mutate_m4_recolor",
            "ssm_mutate_candidate",
            "ssm_inject_fault_m5",
            "g_ssm_last_op",
            "g_ssm_last_slot",
        )
        globals_decl = " ".join(re.findall(r"(?m)^global\s+(.+)$", inc))
        for sym in required:
            self.assertRegex(globals_decl, rf"\b{sym}\b", f"missing global {sym}")
            self.assertRegex(inc, rf"(?m)^{sym}:", f"missing label {sym}")

        # No global label collisions with verifier/swap/mindgit prefixes
        for line in inc.splitlines():
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", line)
            if m:
                lbl = m.group(1)
                self.assertTrue(
                    lbl.startswith(("ssm_", "g_ssm_")),
                    f"non-ssm label leaks namespace: {lbl}",
                )

        # No RIP-relative indexed addressing [rel sym + reg...]
        self.assertNotRegex(
            inc,
            r"\[rel\s+[A-Za-z_]\w*\s*\+\s*(?:r[a-d]x|r[sb]p|r[sd]i|r(?:[89]|1[0-5]))\b",
        )

        # Strict alignb in .bss (never align)
        in_bss = False
        for lineno, line in enumerate(inc.splitlines(), 1):
            st = line.strip()
            if st.startswith("section "):
                in_bss = st.startswith("section .bss")
            elif in_bss:
                self.assertNotRegex(
                    st, r"^align\s+\d+", f"use alignb in .bss at line {lineno}"
                )

    def test_03_hygiene_zero_leaks_and_zero_plan_labels(self):
        banned = [
            re.compile(r"\b(?:192\.168|10\.\d+)\.\d+\.\d+\b"),
            re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b"),
            re.compile(r"(?<![A-Za-z0-9])" + "w" + "s1(?![A-Za-z0-9])", re.I),
            re.compile(r"/(?:home|mnt)/[A-Za-z0-9_.-]+"),
            re.compile(r"[A-Za-z]:[/\\]Users[/\\]"),
            re.compile(r"\bPR\s+[A-F]\b"),
            re.compile(r"\b(?:" + "sub" + "agent|" + "plan" + "_dag)\b"),
            re.compile(r"libcuda\.so"),
            re.compile(r"\b(?:call|jmp|extern)\s+(?:malloc|calloc|free|printf|fopen|dlopen)\b"),
        ]
        for p in (INC, RUNNER_ASM):
            txt = p.read_text(encoding="utf-8")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if "Zero libcuda.so" in line:
                    continue
                for rx in banned:
                    self.assertIsNone(
                        rx.search(line), f"{p.name}:{lineno} matched {rx.pattern}"
                    )


HAS_LINUX_NASM = (
    sys.platform.startswith("linux")
    and shutil.which("nasm") is not None
    and shutil.which("ld") is not None
    and RUNNER_ASM.is_file()
)


@unittest.skipUnless(HAS_LINUX_NASM, "Linux nasm + ld required for binary execution tests")
class TestSpecSassMutateBinary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="ssm_test_")
        tmp = pathlib.Path(cls._tmp.name)
        obj = tmp / "ssm_test_runner.o"
        cls.runner = tmp / "ssm_test_runner"
        subprocess.run(
            [
                "nasm",
                "-f",
                "elf64",
                "-Werror",
                "-I",
                str(INC.parent) + "/",
                str(RUNNER_ASM),
                "-o",
                str(obj),
            ],
            check=True,
        )
        subprocess.run(
            ["ld", "--oformat=elf64-x86-64", "-s", "-o", str(cls.runner), str(obj)],
            check=True,
        )

        # Also verify standalone assembly under `default abs` (zero implicit rel / externs)
        probe = tmp / "probe_abs.asm"
        probe_o = tmp / "probe_abs.o"
        probe.write_text('bits 64\ndefault abs\n%include "spec_sass_mutate.inc"\n', encoding="utf-8")
        subprocess.run(
            ["nasm", "-f", "elf64", "-Werror", "-I", str(INC.parent) + "/", str(probe), "-o", str(probe_o)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_raw(self, args, stdin_bytes=b""):
        r = subprocess.run(
            [str(self.runner)] + [str(a) for a in args],
            input=stdin_bytes,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(r.returncode, 0, f"runner failed ({r.returncode}): {r.stderr}")
        return r.stdout

    def _run_one(self, args, slots):
        raw_in = pack_slots(slots)
        out = self._run_raw(args, raw_in)
        self.assertEqual(len(out), 16 + len(raw_in))
        ret, last_op, last_slot, n_slots = struct.unpack_from("<iiii", out, 0)
        self.assertEqual(n_slots, len(slots))
        return ret, last_op, last_slot, unpack_slots(out[16:])

    def _run_cand_batch(self, seed, ls, le, op_mask, n_iters, raw_in):
        out = self._run_raw(["cand", seed, ls, le, op_mask, n_iters], raw_in)
        stride = 16 + len(raw_in)
        self.assertEqual(len(out), n_iters * stride)
        items = []
        for i in range(n_iters):
            off = i * stride
            hdr = struct.unpack_from("<iiii", out, off)
            items.append((hdr[0], hdr[1], hdr[2], out[off + 16 : off + stride]))
        return items

    def test_01_static_elf_zero_libc(self):
        raw = self.runner.read_bytes()
        self.assertEqual(raw[:4], b"\x7fELF")
        e_phoff = struct.unpack_from("<Q", raw, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
        ptypes = [
            struct.unpack_from("<I", raw, e_phoff + i * e_phentsize)[0]
            for i in range(e_phnum)
        ]
        # PT_DYNAMIC (2) and PT_INTERP (3) must be absent
        self.assertNotIn(2, ptypes)
        self.assertNotIn(3, ptypes)

    def test_02_prng_exact_reference_and_replay(self):
        for seed in (0, 1, 42, 0xDEADBEEFCAFEBABE):
            out = self._run_raw(["rng", hex(seed), 16])
            got = list(struct.unpack("<16Q", out))
            exp = ref_xoshiro256ss(ref_splitmix64_seed(seed), 16)
            self.assertEqual(got, exp, f"PRNG mismatch for seed={seed:#x}")

        rep = self._run_raw(["rng_replay", "0x123456789ABCDEF0", 17, 32])
        vals = list(struct.unpack("<64Q", rep))
        self.assertEqual(vals[:32], vals[32:])
        self.assertEqual(len(set(vals[:32])), 32)

    def test_03_abi_callee_saved_and_badargs(self):
        kernel = [
            enc_lds(10, 0, c=ctrl(4, 1, wr=0)),
            enc_mov_i(12, 1),
            enc_mov_i(13, 2),
            enc_fadd_r(12, 12, 10, c=ctrl(4, 1, wait=1)),
            enc_fmul_r(13, 13, 12, c=ctrl(4, 1)),
            enc_exit(),
        ]
        out = self._run_raw(["abi_badargs"], pack_slots(kernel))
        ret = struct.unpack_from("<i", out, 0)[0]
        self.assertEqual(ret, 0, f"abi_badargs failed bitmask: {ret:#x}")

    def test_04_m1_stall_yield_and_reuse_safety(self):
        slots = [
            enc_fadd_r(2, 3, 4, c=ctrl(1, 1)),            # 0: outside loop
            enc_fadd_r(5, 6, 7, c=ctrl(0, 0)),            # 1: stall=0
            enc_fmul_r(8, 9, 10, c=ctrl(1, 1)),           # 2: stall=1
            enc_ffma_r(11, 12, 13, 14, c=ctrl(10, 1)),    # 3: near 12 boundary
            enc_ffma_r(15, 16, 17, 18, c=ctrl(11, 1)),    # 4: stall=11
            enc_hfma2_r(19, 20, 21, 22, c=ctrl(12, 0)),   # 5: stall=12 yield=1
            enc_iadd3_i(23, 24, 0x1234, 25, c=ctrl(14, 0)),  # 6: imm B (never reuse B!)
            enc_lop3_i(26, 27, 0xFF, 28, c=ctrl(15, 0)),  # 7: imm B (never reuse B!)
            enc_hadd2_f32(29, 30, c=ctrl(9, 1)),          # 8: HADD2.F32 (never reuse B/C!)
            enc_lds(31, 0, c=ctrl(2, 1, wr=0)),           # 9: Law 3 arm-window (stall>=2!)
            enc_fadd_r(32, 31, 32, c=ctrl(4, 1, wait=1)), # 10: waits on wr=0; B==D (no set reuse B)
            enc_nop(),                                    # 11: untouched
            enc_bar(),                                    # 12: untouched
            enc_bra(13, 1),                               # 13: untouched
            enc_exit(),                                   # 14: untouched
        ]
        saw_ge12 = False
        saw_yield_toggle = False
        saw_reuse_toggle = False
        for seed in range(1, 80):
            k_req = (seed % 6)  # tests clamping 0->1 and 5->4 too
            ret, last_op, _last_slot, mut = self._run_one(["m1", seed, 1, 14, k_req], slots)
            exp_k = max(1, min(4, k_req))
            self.assertEqual(ret, exp_k)
            self.assertEqual(last_op, 1)
            assert_law1_and_ctrl(self, mut, f"m1 seed={seed}")
            # Slot 0 (outside loop) and NOP/BAR/BRA/EXIT never touched
            self.assertEqual(mut[0], slots[0])
            for pin in (11, 12, 13, 14):
                self.assertEqual(mut[pin], slots[pin])
            # Count exact changed slots and verify lo untouched
            changed = 0
            for i in range(len(slots)):
                self.assertEqual(mut[i][0], slots[i][0], f"lo mutated at slot {i}")
                if mut[i][1] != slots[i][1]:
                    changed += 1
                    st_old = (slots[i][1] >> 41) & 15
                    st_new = (mut[i][1] >> 41) & 15
                    ny_old = (slots[i][1] >> 45) & 1
                    ny_new = (mut[i][1] >> 45) & 1
                    ru_old = (slots[i][1] >> 58) & 15
                    ru_new = (mut[i][1] >> 58) & 15
                    if st_new != st_old:
                        self.assertGreaterEqual(st_new, 1)
                        self.assertLessEqual(st_new, 15)
                        self.assertLessEqual(abs(st_new - st_old), 3)
                        if st_new >= 12:
                            saw_ge12 = True
                            self.assertEqual(ny_new, 0)
                    elif ny_new != ny_old:
                        saw_yield_toggle = True
                        self.assertLessEqual(st_old, 11)
                    elif ru_new != ru_old:
                        saw_reuse_toggle = True
            self.assertEqual(changed, exp_k)
            # Immediate opcodes never get reuse_B (bit 59)
            for idx in (6, 7):
                self.assertEqual((mut[idx][1] >> 59) & 1, 0)
            # 2-src opcodes never get reuse_C (bit 60)
            for idx in (1, 2, 8, 10):
                self.assertEqual((mut[idx][1] >> 60) & 1, 0)
            # HADD2.F32 never gets reuse_B
            self.assertEqual((mut[8][1] >> 59) & 1, 0)
            # LDS never gets any reuse bit
            self.assertEqual((mut[9][1] >> 58) & 15, 0)
            # Law 3 arm-window preserved on slot 9 -> 10
            self.assertGreaterEqual((mut[9][1] >> 41) & 15, 2)
            # Self-overwritten operand B==D on slot 10 never gets reuse_B set
            self.assertEqual((mut[10][1] >> 59) & 1, 0)

        self.assertTrue(saw_ge12, "expected M1 to visit stall >= 12 with no_yield=0")
        self.assertTrue(saw_yield_toggle, "expected M1 to toggle no_yield")
        self.assertTrue(saw_reuse_toggle, "expected M1 to toggle .reuse")

        # Window with only NOP/BAR/BRA/EXIT -> returns 0
        only_ctrl = [enc_nop(), enc_bar(), enc_bra(2, 0), enc_exit()]
        ret, _, _, mut = self._run_one(["m1", 1, 0, 3, 2], only_ctrl)
        self.assertEqual(ret, 0)
        self.assertEqual(mut, only_ctrl)

    def test_05_m2_barrier_remap_and_global_swap(self):
        # Case A: free barriers B1..B5 exist -> local interval [1..3] remapped, outside slot 0 untouched
        slots_a = [
            enc_fadd_r(1, 2, 3, c=ctrl(4, 1)),                # 0: outside
            enc_lds(10, 0, c=ctrl(4, 1, wr=0)),               # 1: prod wr=0
            enc_fmul_r(4, 5, 6, c=ctrl(4, 1)),                # 2: indep
            enc_fadd_r(11, 10, 4, c=ctrl(4, 1, wait=1 << 0)), # 3: cons wait=B0
            enc_exit(),                                       # 4: outside
        ]
        seen_new = set()
        for seed in range(1, 40):
            ret, last_op, last_slot, mut = self._run_one(["m2", seed, 1, 3], slots_a)
            self.assertEqual(ret, 1)
            self.assertEqual(last_op, 2)
            self.assertEqual(last_slot, 1)
            assert_law1_and_ctrl(self, mut)
            self.assertEqual(mut[0], slots_a[0])
            self.assertEqual(mut[2], slots_a[2])
            self.assertEqual(mut[4], slots_a[4])
            new_wr = (mut[1][1] >> 46) & 7
            new_wt = (mut[3][1] >> 52) & 0x3F
            self.assertIn(new_wr, (1, 2, 3, 4, 5))
            self.assertEqual(new_wt, 1 << new_wr)
            seen_new.add(new_wr)
        self.assertGreaterEqual(len(seen_new), 4)

        # Case B: all 6 barriers B0..B5 simultaneously live across overlapping intervals -> Strategy B global swap
        slots_b = [enc_lds(20 + b, 0, c=ctrl(2, 1, wr=b)) for b in range(6)]
        slots_b.append(enc_fadd_r(30, 20, 21, c=ctrl(4, 1, wait=0x3F)))
        slots_b.append(enc_exit())
        ret, last_op, _, mut_b = self._run_one(["m2", 7, 0, 6], slots_b)
        self.assertEqual(ret, 1)
        self.assertEqual(last_op, 2)
        assert_law1_and_ctrl(self, mut_b)
        wrs = [(mut_b[i][1] >> 46) & 7 for i in range(6)]
        self.assertEqual(sorted(wrs), [0, 1, 2, 3, 4, 5])
        self.assertNotEqual(wrs, [0, 1, 2, 3, 4, 5])
        self.assertEqual((mut_b[6][1] >> 52) & 0x3F, 0x3F)

        # Case C: no barriers at all -> returns 0
        slots_c = [enc_fadd_r(1, 2, 3), enc_fmul_r(4, 5, 6), enc_exit()]
        ret, _, _, mut_c = self._run_one(["m2", 1, 0, 2], slots_c)
        self.assertEqual(ret, 0)
        self.assertEqual(mut_c, slots_c)

    def test_06_m3_reorder_deps_hmma_targets_and_window_cap(self):
        # Independent pair swaps and clears .reuse on both slots
        s_ind = [
            enc_fadd_r(1, 2, 3, c=ctrl(4, 1, reuse=0x3)),
            enc_fmul_r(4, 5, 6, c=ctrl(4, 1, reuse=0x1)),
            enc_exit(),
        ]
        ret, last_op, last_slot, mut = self._run_one(["m3", 1, 0, 1], s_ind)
        self.assertEqual((ret, last_op, last_slot), (1, 3, 0))
        self.assertEqual(mut[0][0], s_ind[1][0])
        self.assertEqual(mut[1][0], s_ind[0][0])
        self.assertEqual((mut[0][1] >> 58) & 15, 0)
        self.assertEqual((mut[1][1] >> 58) & 15, 0)

        # RZ writes/reads do NOT block reorder
        s_rz = [enc_fadd_r(RZ, 2, 3), enc_fmul_r(RZ, 5, 6), enc_exit()]
        ret, _, _, _ = self._run_one(["m3", 1, 0, 1], s_rz)
        self.assertEqual(ret, 1)

        # Blocked dependencies: RAW, WAW, WAR, multi-reg hi lane, IMAD.WIDE C+1, LDG Ra+1, preds, waits
        blocked_pairs = [
            ("RAW", [enc_fadd_r(1, 2, 3), enc_fmul_r(4, 1, 6)]),
            ("WAW", [enc_fadd_r(1, 2, 3), enc_fmul_r(1, 5, 6)]),
            ("WAR", [enc_fadd_r(1, 2, 3), enc_fmul_r(2, 5, 6)]),
            ("IMAD.WIDE_D_hi", [enc_imad_wide_r(10, 2, 3, RZ), enc_fadd_r(4, 11, 6)]),
            ("IMAD.WIDE_C_hi", [enc_imad_wide_r(10, 2, 3, 20), enc_fadd_r(21, 5, 6)]),
            ("LDG_addr_hi", [enc_ldg(10, 20, c=ctrl(4, 1, wr=0)), enc_iadd3_i(21, 21, 1, RZ)]),
            ("LDS_128_lane3", [enc_lds(16, 0, size=6, c=ctrl(4, 1, wr=0)), enc_fadd_r(4, 19, 6)]),
            ("PRED_RAW_guard", [enc_isetp_r(2, 1, 3), enc_fadd_r(4, 5, 6, pred=2)]),
            ("PRED_RAW_neg", [enc_isetp_r(2, 1, 3), enc_fadd_r(4, 5, 6, pred=2 + 8)]),
            ("PRED_RAW_sel", [enc_isetp_r(2, 1, 3), enc_sel_r(4, 5, 6, q_src=2)]),
            ("PRED_WAR", [enc_sel_r(4, 5, 6, q_src=2), enc_isetp_r(2, 1, 3)]),
            ("PRED_IADD3_carry", [enc_iadd3_r(1, 2, 3, RZ, p_out=1), enc_iadd3_r(4, 5, 6, RZ, q_in=1)]),
            ("BAR_arm_wait", [enc_lds(10, 0, c=ctrl(4, 1, wr=0)), enc_fadd_r(4, 5, 6, c=ctrl(4, 1, wait=1))]),
            ("BAR_same_wr", [enc_lds(10, 0, c=ctrl(4, 1, wr=0)), enc_lds(12, 1, c=ctrl(4, 1, wr=0))]),
            ("WAIT_on_slot_i", [enc_fadd_r(1, 2, 3, c=ctrl(4, 1, wait=1)), enc_fmul_r(4, 5, 6)]),
            ("TWO_HMMA", [enc_hmma_f32(0, 8, 16, 20, 8), enc_hmma_f32(2, 10, 18, 22, 10)]),
            ("HMMA_F32_STEP1", [enc_hmma_f32(1, 8, 16, 20, 8), enc_fadd_r(1, 2, 3)]),
            ("HMMA_F32_STEP3", [enc_hmma_f32(3, 8, 16, 20, 8), enc_fadd_r(1, 2, 3)]),
            ("HMMA_F16_STEP1", [enc_hmma_f16(1, 8, 16, 20, 8), enc_fadd_r(1, 2, 3)]),
            ("HMMA_with_LDS", [enc_hmma_f32(0, 8, 16, 20, 8), enc_lds(30, 0, c=ctrl(4, 1, wr=0))]),
            ("PIN_NOP", [enc_nop(), enc_fadd_r(1, 2, 3)]),
            ("PIN_BAR", [enc_bar(), enc_fadd_r(1, 2, 3)]),
            ("PIN_EXIT", [enc_exit(), enc_fadd_r(1, 2, 3)]),
            ("PIN_STG", [enc_stg(20, 10), enc_fadd_r(1, 2, 3)]),
            ("PIN_STS", [enc_sts(20, 10), enc_fadd_r(1, 2, 3)]),
            ("PIN_SHFL", [enc_shfl_bfly(10, 11), enc_fadd_r(1, 2, 3)]),
            ("PIN_VOTE", [enc_vote(10, 1), enc_fadd_r(1, 2, 3)]),
            ("PIN_P2R", [enc_p2r(10, 11), enc_fadd_r(1, 2, 3)]),
            ("PIN_R2P", [enc_r2p(10), enc_fadd_r(1, 2, 3)]),
            ("PIN_CS2R", [enc_cs2r(10), enc_fadd_r(1, 2, 3)]),
            ("PIN_LDG_STRONG", [enc_ldg(10, 20, strong=True), enc_fadd_r(1, 2, 3)]),
            ("PIN_WARPSYNC", [(0xFFFFFFFF00007948, 0x03800000 | ctrl(4, 1)), enc_fadd_r(1, 2, 3)]),
            ("PIN_MEMBAR", [(0x7992, 0xB000 | ctrl(4, 1)), enc_fadd_r(1, 2, 3)]),
            ("PIN_ERRBAR", [(0x79AB, ctrl(4, 1)), enc_fadd_r(1, 2, 3)]),
            ("PIN_CCTL", [(0xFF00798F, 0x02000000 | ctrl(4, 1)), enc_fadd_r(1, 2, 3)]),
            ("PIN_ATOMG", [(0x73A8 | (10 << 16) | (20 << 24) | (12 << 32), 0x1F41FF | ctrl(4, 1)), enc_fadd_r(1, 2, 3)]),
        ]
        for name, pair in blocked_pairs:
            with self.subTest(case=name):
                ret, _, _, mut = self._run_one(["m3", 1, 0, 1], pair + [enc_exit()])
                self.assertEqual(ret, 0, f"{name} should NOT swap")
                self.assertEqual(mut[:2], pair)

        # Allowed HMMA.884 STEP boundaries: F32 STEP0/STEP2 and F16 STEP0 with pure ALU
        for name, pair in (
            ("F32_STEP0", [enc_hmma_f32(0, 8, 16, 20, 8), enc_fadd_r(1, 2, 3)]),
            ("F32_STEP2", [enc_fadd_r(1, 2, 3), enc_hmma_f32(2, 8, 16, 20, 8)]),
            ("F16_STEP0", [enc_hmma_f16(0, 8, 16, 20, 8), enc_fadd_r(1, 2, 3)]),
        ):
            with self.subTest(case=name):
                ret, _, _, mut = self._run_one(["m3", 1, 0, 1], pair + [enc_exit()])
                self.assertEqual(ret, 1, f"{name} should allow pure-ALU swap")
                self.assertEqual(mut[0][0], pair[1][0])

        # Branch target at slot i+1 MUST block swapping (i, i+1)
        s_br = [
            enc_bra(0, 2, pred=0),
            enc_fadd_r(1, 2, 3),
            enc_fmul_r(4, 5, 6),  # branch target!
            enc_exit(),
        ]
        ret, _, _, mut = self._run_one(["m3", 1, 1, 2], s_br)
        self.assertEqual(ret, 0)

        # Law 3 arm-window guard: slot 0 arms B0 with stall=1, slot 1 indep, slot 2 waits B0 -> MUST NOT swap (1, 2)
        s_arm = [
            enc_lds(10, 0, c=ctrl(1, 1, wr=0)),
            enc_fadd_r(1, 2, 3),
            enc_fmul_r(4, 5, 6, c=ctrl(4, 1, wait=1)),
            enc_exit(),
        ]
        ret, _, _, _ = self._run_one(["m3", 1, 1, 2], s_arm)
        self.assertEqual(ret, 0)

        # Window cap <= 512: independent pair only at slots 600..601
        s_big = [enc_nop()] * 600 + [enc_fadd_r(1, 2, 3), enc_fmul_r(4, 5, 6), enc_exit()]
        ret, _, _, _ = self._run_one(["m3", 1, 0, 602], s_big)
        self.assertEqual(ret, 0)
        ret2, _, slot2, _ = self._run_one(["m3", 1, 500, 602], s_big)
        self.assertEqual((ret2, slot2), (1, 600))

    def test_07_m4_recolor_bijection_maxr_and_locks(self):
        # R20 (bank 0) and R21 (bank 1) are strictly loop-internal temps;
        # R24 (bank 0) is also free -> cross-bank pair (R21 with R20 or R24) MUST be chosen whenever possible!
        # Locked: R0 (outside live-in), R1 (outside live-out), R2 (read-before-write),
        # R3 (predicated-only write), R4:R5 (IMAD.WIDE D), R6:R7 (IMAD.WIDE C),
        # R8:R9 (HMMA D/C), R12:R15 (LDS.128), R16:R17 (DMUL), R18:R19 (CS2R), R26:R27 (LDG addr)
        slots = [
            enc_mov_i(0, 7),                                  # 0: outside live-in R0
            # --- loop [1..12] ---
            enc_mov_i(20, 0x15),                              # 1: free R20 (bank 0) - imm 0x15 == 21 MUST NOT mutate!
            enc_mov_i(21, 0x14),                              # 2: free R21 (bank 1) - imm 0x14 == 20 MUST NOT mutate!
            enc_mov_i(24, 99),                                # 3: free R24 (bank 0)
            enc_fadd_r(20, 20, 0, c=ctrl(4, 1, reuse=0x1)),   # 4: uses R20, R0
            enc_fmul_r(21, 21, 20),                           # 5: uses R21, R20
            enc_ffma_r(24, 21, 20, 24),                       # 6: uses R24, R21, R20
            enc_iadd3_i(2, 2, 1, RZ),                         # 7: RBW loop-carried R2
            enc_mov_i(3, 1, pred=0),                          # 8: predicated-only write R3
            enc_imad_wide_r(4, 0, 2, 6),                      # 9: bundles R4:R5, R6:R7
            enc_hmma_f32(0, 8, 8, 8, 8),                      # 10: bundle R8:R9
            enc_lds(12, 0, size=6, c=ctrl(4, 1, wr=0)),       # 11: bundle R12..R15
            enc_fadd_r(1, 24, 2, c=ctrl(4, 1, wait=1)),       # 12: writes live-out R1
            # --- epilogue ---
            enc_dmul(16, 16, 16),                             # 13: outside
            enc_cs2r(18),                                     # 14: outside
            enc_ldg(28, 26),                                  # 15: outside
            enc_stg(26, 1),                                   # 16: outside uses R1
            enc_exit(),                                       # 17
        ]
        orig_maxr = slot_max_reg(slots)
        for seed in range(1, 30):
            ret, last_op, _, mut = self._run_one(["m4", seed, 1, 12], slots)
            self.assertEqual((ret, last_op), (1, 4))
            assert_law1_and_ctrl(self, mut)
            # Exact MaxR unchanged
            self.assertEqual(slot_max_reg(mut), orig_maxr)
            # Outside slots untouched
            self.assertEqual(mut[0], slots[0])
            self.assertEqual(mut[13:], slots[13:])
            # Locked inside-loop slots 7..11 completely untouched
            self.assertEqual(mut[7:12], slots[7:12])
            # Immediate payload 0x15 / 0x14 untouched!
            self.assertEqual((mut[1][0] >> 32) & 0xFFFFFFFF, 0x15)
            self.assertEqual((mut[2][0] >> 32) & 0xFFFFFFFF, 0x14)
            # Detect swapped pair from dst regs of slots 1, 2, 3
            ds = [(mut[k][0] >> 16) & 255 for k in (1, 2, 3)]
            self.assertEqual(sorted(ds), [20, 21, 24])
            swapped = [o for o, n in zip((20, 21, 24), ds) if o != n]
            self.assertEqual(len(swapped), 2)
            # Cross-bank preference: whenever R21 is present alongside bank-0 regs, must pick cross-bank!
            self.assertNotEqual(swapped[0] & 3, swapped[1] & 3)
            # Reuse cleared on modified slot 4 if R20 participated
            if 20 in swapped:
                self.assertEqual((mut[4][1] >> 58) & 15, 0)
            # Verify applying same bijection again restores exact original lo/hi (modulo reuse)
            r1, r2 = swapped
            if mut[1][0] != slots[1][0] or mut[2][0] != slots[2][0]:
                # Exact bijective check on slot 6: ffma d, a, b, c
                mp = {r1: r2, r2: r1}
                lo6, hi6 = mut[6]
                self.assertEqual((lo6 >> 16) & 255, mp.get(24, 24))
                self.assertEqual((lo6 >> 24) & 255, mp.get(21, 21))
                self.assertEqual((lo6 >> 32) & 255, mp.get(20, 20))
                self.assertEqual(hi6 & 255, mp.get(24, 24))

        # Same-bank fallback when only R4 and R8 are free
        s_sb = [enc_mov_i(4, 1), enc_mov_i(8, 2), enc_fadd_r(4, 4, 8), enc_exit()]
        ret, _, _, mut_sb = self._run_one(["m4", 1, 0, 2], s_sb)
        self.assertEqual(ret, 1)
        self.assertEqual((mut_sb[0][0] >> 16) & 255, 8)
        self.assertEqual((mut_sb[1][0] >> 16) & 255, 4)

        # Fail-closed on unknown opcode
        s_unk = [enc_mov_i(4, 1), enc_mov_i(5, 2), (0x7FFF, ctrl(4, 1)), enc_exit()]
        ret, _, _, mut_unk = self._run_one(["m4", 1, 0, 2], s_unk)
        self.assertEqual(ret, 0)
        self.assertEqual(mut_unk, s_unk)

    def test_08_m5_isolation_and_strip_lds_wait(self):
        # Loop has LDG (slot 1, wr=1) AND LDS (slot 2, wr=3) -> M5 MUST prefer LDS (wr=3)!
        slots = [
            enc_mov_i(0, 0),
            enc_ldg(10, 0, c=ctrl(6, 1, wr=1)),
            enc_lds(12, 0, c=ctrl(8, 1, wr=3)),
            enc_fadd_r(14, 10, 12, c=ctrl(4, 1, wait=(1 << 1) | (1 << 3))),
            enc_exit(),
        ]
        raw_in = pack_slots(slots)

        # ssm_mutate_candidate with op_mask=0x10 MUST fail (-1) and leave out == golden
        items_10 = self._run_cand_batch(99, 1, 3, SSM_OP_M5_FAULT, 1, raw_in)
        self.assertEqual(items_10[0][0], -1)
        self.assertEqual(items_10[0][3], raw_in)

        # ssm_mutate_candidate with op_mask=0x1F across 128 draws MUST NEVER pick M5 (5)
        items_1f = self._run_cand_batch(12345, 1, 3, SSM_OP_DEFAULT | SSM_OP_M5_FAULT, 128, raw_in)
        for ret, last_op, _ls, buf in items_1f:
            self.assertIn(ret, (1, 2, 3, 4))
            self.assertEqual(last_op, ret)
            mut = unpack_slots(buf)
            assert_law1_and_ctrl(self, mut)
            # Wait popcount on consumer (slot 3) must remain 2 (neither load wait stripped!)
            wt_bits = sum(bin((hi >> 52) & 0x3F).count("1") for _, hi in mut)
            self.assertEqual(wt_bits, 2)

        # Explicit ssm_inject_fault_m5 prefers LDS (slot 2, wr=3), clears bit 3 on slot 3, keeps bit 1!
        ret, last_op, last_slot, mut_m5 = self._run_one(["m5", 1, 3], slots)
        self.assertEqual((ret, last_op, last_slot), (3, 5, 3))
        assert_law1_and_ctrl(self, mut_m5)
        self.assertEqual((mut_m5[2][1] >> 41) & 15, 1)           # LDS producer stall lowered to 1
        self.assertEqual((mut_m5[3][1] >> 52) & 0x3F, 1 << 1)    # bit 3 cleared, bit 1 preserved
        self.assertEqual(mut_m5[1], slots[1])                    # LDG untouched

        # Fallback to whole-kernel LDG when loop has no loads
        slots_fb = [
            enc_ldg(10, 0, c=ctrl(6, 1, wr=2)),
            enc_fadd_r(1, 2, 3),
            enc_fmul_r(4, 10, 5, c=ctrl(4, 1, wait=1 << 2)),
            enc_exit(),
        ]
        ret, last_op, _, mut_fb = self._run_one(["m5", 1, 1], slots_fb)
        self.assertEqual((ret, last_op), (2, 5))
        self.assertEqual((mut_fb[0][1] >> 41) & 15, 1)
        self.assertEqual((mut_fb[2][1] >> 52) & 0x3F, 0)

        # Returns -1 when no load producer + waiter exists
        slots_no = [enc_fadd_r(1, 2, 3), enc_exit()]
        ret, last_op, _, mut_no = self._run_one(["m5", 0, 1], slots_no)
        self.assertEqual((ret, last_op), (-1, 0))
        self.assertEqual(mut_no, slots_no)

    def test_09_candidate_determinism_weights_and_fallback(self):
        slots = [
            enc_mov_i(0, 1),
            enc_lds(10, 0, c=ctrl(4, 1, wr=0)),
            enc_mov_i(20, 2),
            enc_mov_i(21, 3),
            enc_fadd_r(20, 20, 0),
            enc_fmul_r(21, 21, 0),
            enc_fadd_r(1, 10, 20, c=ctrl(4, 1, wait=1)),
            enc_fadd_r(1, 1, 21),
            enc_stg(0, 1),
            enc_exit(),
        ]
        raw_in = pack_slots(slots)
        run_a = self._run_cand_batch(777, 1, 7, SSM_OP_DEFAULT, 200, raw_in)
        run_b = self._run_cand_batch(777, 1, 7, SSM_OP_DEFAULT, 200, raw_in)
        self.assertEqual(run_a, run_b, "candidate mutations not deterministic for same seed")

        run_c = self._run_cand_batch(778, 1, 7, SSM_OP_DEFAULT, 16, raw_in)
        self.assertNotEqual([x[3] for x in run_a[:16]], [x[3] for x in run_c])

        hist = collections.Counter(x[0] for x in run_a)
        for op_id in (1, 2, 3, 4):
            self.assertGreater(hist[op_id], 5, f"op {op_id} missing from 200 draws: {hist}")
        self.assertGreater(hist[1], hist[2])
        self.assertGreater(hist[1], hist[4])

        # Fallback to M1 when M2, M3, M4 cannot apply (single ALU slot, no barriers, no free pair)
        tiny = [enc_fadd_r(1, 1, 2), enc_exit()]
        ret, last_op, _, mut = self._run_cand_batch(5, 0, 0, SSM_OP_DEFAULT, 1, pack_slots(tiny))[0]
        self.assertEqual((ret, last_op), (1, 1))
        self.assertNotEqual(mut, pack_slots(tiny))

    @unittest.skipUnless(OBJ.is_file(), "Compiled kernels_all_q38.o required")
    def test_10_real_sm70_kernels_all_operators_and_audit(self):
        kerns = load_elf_kernels(OBJ)
        targets = [
            ("k_gdn_decode_fused_b8_sm70", 482, 631),
            ("k_gemv_bn8_hmma_vfp6_db_sm70", 124, 264),
            ("k_gemv_bn8_hmma_i8g64_8w_sm70", 124, 240),
            ("k_gemm_vfp6_rd32_h884_sm70", 705, 1088),
        ]
        found_any = False
        audit_mod = None
        if (TOOLCHAIN / "audit_sass_sm70.py").is_file():
            sys.path.insert(0, str(TOOLCHAIN))
            import audit_sass_sm70 as audit_mod  # type: ignore

        for name, ls, le in targets:
            if name not in kerns:
                continue
            found_any = True
            raw = kerns[name]
            n_slots = len(raw) // 16
            orig_slots = unpack_slots(raw)
            orig_maxr = slot_max_reg(orig_slots)

            with self.subTest(kernel=name):
                # 24 candidate draws: Law 1 + exact length + determinism
                b1 = self._run_cand_batch(2026, ls, le, SSM_OP_DEFAULT, 24, raw)
                b2 = self._run_cand_batch(2026, ls, le, SSM_OP_DEFAULT, 24, raw)
                self.assertEqual(b1, b2)
                for ret, _op, _sl, mbuf in b1:
                    self.assertIn(ret, (1, 2, 3, 4))
                    self.assertEqual(len(mbuf), len(raw))
                    assert_law1_and_ctrl(self, unpack_slots(mbuf), name)

                # Explicit M2, M3, M4 verification on real kernel
                r2, _, _, m2_slots = self._run_one(["m2", 11, ls, le], orig_slots)
                self.assertEqual(r2, 1)
                assert_law1_and_ctrl(self, m2_slots, f"{name}:m2")

                r3, _, _, m3_slots = self._run_one(["m3", 13, ls, le], orig_slots)
                if r3 == 1:
                    assert_law1_and_ctrl(self, m3_slots, f"{name}:m3")

                r4, _, _, m4_slots = self._run_one(["m4", 17, ls, le], orig_slots)
                if r4 == 1:
                    self.assertEqual(slot_max_reg(m4_slots), orig_maxr)
                    assert_law1_and_ctrl(self, m4_slots, f"{name}:m4")

                # Builtin SM70 codec disassembly & scoreboard audit on M2 and M4 outputs
                if audit_mod is not None:
                    for tag, sl in (("m2", m2_slots), ("m4", m4_slots)):
                        try:
                            audit_mod.audit_blob(
                                pack_slots(sl), [(0, name)], disasm_mode="builtin"
                            )
                        except ValueError as exc:
                            self.fail(f"{name} {tag} failed SM70 audit_blob: {exc}")

                # Explicit M5 fault injection succeeds on every hot kernel with LDS/LDG
                r5, op5, sl5, m5_slots = self._run_one(["m5", ls, le], orig_slots)
                self.assertGreaterEqual(r5, 0)
                self.assertEqual(op5, 5)
                self.assertEqual(sl5, r5)
                self.assertLess(r5, n_slots)
                assert_law1_and_ctrl(self, m5_slots, f"{name}:m5")
                wt_orig = (orig_slots[r5][1] >> 52) & 0x3F
                wt_mut = (m5_slots[r5][1] >> 52) & 0x3F
                self.assertEqual(bin(wt_orig ^ wt_mut).count("1"), 1)
                self.assertEqual(wt_mut & ~wt_orig, 0)

        self.assertTrue(found_any, "none of the target SM70 kernels found in ELF")

    @unittest.skipUnless(LEGAL_INC.is_file(), "spec_sass_legal.inc not present")
    def test_11_optional_verifier_cross_check(self):
        legal_txt = LEGAL_INC.read_text(encoding="utf-8")
        # Detect exported verifier entry points if spec_sass_legal.inc matches ABI
        if not re.search(r"(?m)^ssv_verify_kernel:", legal_txt):
            self.skipTest("ssv_verify_kernel entry not found in spec_sass_legal.inc")
        has_pair = bool(re.search(r"(?m)^ssv_verify_pair:", legal_txt))

        wrapper_src = r"""bits 64
default rel
%include "spec_sass_mutate.inc"
%include "spec_sass_legal.inc"
global _start
section .bss
alignb 64
v_buf: resb 65536
v_out: resb 65536
v_res: resd 8
section .text
_start:
    lea rbx, [rel v_buf]
    xor r12d, r12d
.rd:
    mov edx, 65536
    sub edx, r12d
    jz .go
    xor eax, eax
    xor edi, edi
    lea rsi, [rbx + r12]
    syscall
    cmp rax, 0
    jle .go
    add r12d, eax
    jmp .rd
.go:
    mov r13d, r12d
    shr r13d, 4
    mov rdi, 42
    call ssm_rng_seed
    ; [0] baseline ssv_verify_kernel
    lea rdi, [rel v_buf]
    mov esi, r13d
    call ssv_verify_kernel
    mov [rel v_res + 0], eax
    ; [1] M2 ssv_verify_kernel, [5] M2 pair CTRL_ONLY (1)
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    lea r8d, [r13d - 2]
    mov r9d, SSM_OP_M2_BAR
    call ssm_mutate_candidate
    lea rdi, [rel v_out]
    mov esi, r13d
    call ssv_verify_kernel
    mov [rel v_res + 4], eax
    ; [2] M3 ssv_verify_kernel, [6] M3 pair REORDER (2)
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    lea r8d, [r13d - 2]
    mov r9d, SSM_OP_M3_REORDER
    call ssm_mutate_candidate
    lea rdi, [rel v_out]
    mov esi, r13d
    call ssv_verify_kernel
    mov [rel v_res + 8], eax
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 2
    call ssv_verify_pair
    mov [rel v_res + 20], eax
    ; [3] M4 ssv_verify_kernel, [6] M4 pair RECOLOR (4)
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    lea r8d, [r13d - 2]
    mov r9d, SSM_OP_M4_RECOLOR
    call ssm_mutate_candidate
    lea rdi, [rel v_out]
    mov esi, r13d
    call ssv_verify_kernel
    mov [rel v_res + 12], eax
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 4
    call ssv_verify_pair
    mov [rel v_res + 24], eax
    ; [4] M5 ssv_verify_kernel (expected to be rejected != 0)
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    lea r8d, [r13d - 2]
    call ssm_inject_fault_m5
    lea rdi, [rel v_out]
    mov esi, r13d
    call ssv_verify_kernel
    mov [rel v_res + 16], eax
    ; [7] M2 pair CTRL_ONLY (1)
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    lea r8d, [r13d - 2]
    mov r9d, SSM_OP_M2_BAR
    call ssm_mutate_candidate
    lea rdi, [rel v_buf]
    lea rsi, [rel v_out]
    mov edx, r13d
    mov ecx, 1
    call ssv_verify_pair
    mov [rel v_res + 28], eax
    mov eax, 1
    mov edi, 1
    lea rsi, [rel v_res]
    mov edx, 32
    syscall
    mov eax, 60
    xor edi, edi
    syscall
"""
        if not has_pair:
            self.skipTest("ssv_verify_pair entry not found in spec_sass_legal.inc")
        with tempfile.TemporaryDirectory(prefix="ssm_legal_") as td:
            tdp = pathlib.Path(td)
            asm_p = tdp / "vwrap.asm"
            obj_p = tdp / "vwrap.o"
            bin_p = tdp / "vwrap"
            asm_p.write_text(wrapper_src, encoding="utf-8")
            inc_dirs = ["-I", str(INC.parent) + "/"]
            if LEGAL_INC.parent != INC.parent:
                inc_dirs += ["-I", str(LEGAL_INC.parent) + "/"]
            subprocess.run(
                ["nasm", "-f", "elf64", "-Werror"] + inc_dirs + [str(asm_p), "-o", str(obj_p)],
                check=True,
            )
            subprocess.run(["ld", "--oformat=elf64-x86-64", "-s", "-o", str(bin_p), str(obj_p)], check=True)
            # Build a fully legal SM70 kernel with generous Law 2 stalls (10c), M2/M3/M4 targets, and LDS->use
            legal_k = [
                enc_mov_i(0, 0, c=ctrl(10, 1)),
                enc_lds(10, 0, c=ctrl(10, 1, wr=0)),
                enc_mov_i(20, 1, c=ctrl(10, 1)),
                enc_mov_i(21, 2, c=ctrl(10, 1)),
                enc_fadd_r(20, 20, 0, c=ctrl(10, 1)),
                enc_fmul_r(21, 21, 0, c=ctrl(10, 1)),
                enc_fadd_r(1, 10, 20, c=ctrl(10, 1, wait=1)),
                enc_fadd_r(1, 1, 21, c=ctrl(10, 1)),
                enc_exit(),
            ]
            r = subprocess.run([str(bin_p)], input=pack_slots(legal_k), capture_output=True, check=True, timeout=10)
            v_base, v_m2, v_m3, v_m4, v_m5, p_m3, p_m4, p_m2 = struct.unpack("<8i", r.stdout)
            self.assertEqual(v_base, 0, f"baseline kernel rejected by verifier: {v_base}")
            self.assertEqual(v_m2, 0, f"M2 mutated kernel rejected by verifier: {v_m2}")
            self.assertEqual(v_m3, 0, f"M3 mutated kernel rejected by verifier: {v_m3}")
            self.assertEqual(v_m4, 0, f"M4 mutated kernel rejected by verifier: {v_m4}")
            self.assertEqual(p_m2, 0, f"M2 pair rejected (CTRL_ONLY): {p_m2}")
            self.assertEqual(p_m3, 0, f"M3 pair rejected (REORDER): {p_m3}")
            self.assertEqual(p_m4, 0, f"M4 pair rejected (RECOLOR): {p_m4}")
            self.assertNotEqual(v_m5, 0, "M5 stripped-LDS-wait fault was NOT caught by verifier!")


if __name__ == "__main__":
    unittest.main()
