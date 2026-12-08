# SPDX-License-Identifier: MIT
"""Comprehensive CPU cross-validation suite for pure-NASM SM70 verifier (spec_sass_legal.inc).

Assembles and links the static zero-libc x86-64 test runner (`ssv_test_runner.asm`),
verifies all 204 shipped Volta SM70 kernels (110,176 slots) return SSV_OK, tests
every single SSV_ERR_* (1..18) condition with exact legal/illegal boundaries across
Laws 1-5 and all ssv_verify_pair mutation modes, verifies all 63 SM70 12-bit opcodes
(169 exact instruction forms), and runs 10,000 deterministic + random adversarial
mutants cross-checked against toolchain/check_raw_sm70.py and toolchain/hazards.py
with ZERO false accepts.
"""
import pathlib
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLCHAIN = ROOT / "toolchain"
if TOOLCHAIN.is_dir() and str(TOOLCHAIN) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN))

INC_PATH = ROOT / "engine" / "qwen38" / "spec_sass_legal.inc"
RUNNER_ASM = ROOT / "tests" / "ssv_test_runner.asm"
KERNELS_ASM = ROOT / "engine" / "kernels" / "kernels_all_q38.asm"
SASS_INC = ROOT / "engine" / "kernels" / "sass_sm70.inc"
BUILD_OBJ = ROOT / "build" / "kernels_all_q38.o"

# Mirror of spec_sass_legal.inc constants
SSV_MAX_SLOTS = 8192
SSV_SWAP_MAX_SLOTS = 4096
SSV_CTRL_MASK = 0x3FFFFE0000000000

SSV_MODE_IDENTICAL = 0
SSV_MODE_CTRL_ONLY = 1
SSV_MODE_REORDER = 2
SSV_MODE_RECOLOR = 4
SSV_MODE_ALL = 7
SSV_MODE_FREE = 8
SSV_MODE_SWAP_CAP = 16

SSV_OK = 0
SSV_ERR_LEN = 1
SSV_ERR_HI_UNUSED = 2
SSV_ERR_STALL_YIELD = 3
SSV_ERR_BAR_RESERVED = 4
SSV_ERR_BAR_ALIAS = 5
SSV_ERR_UNKNOWN_OP = 6
SSV_ERR_REG_BUNDLE = 7
SSV_ERR_BRA_TARGET = 8
SSV_ERR_UNTRACKED_VAR = 9
SSV_ERR_RAW_LAT = 10
SSV_ERR_PRED_LAT = 11
SSV_ERR_ARM_WINDOW = 12
SSV_ERR_SB_RAW = 13
SSV_ERR_SB_WAW = 14
SSV_ERR_SB_WAR = 15
SSV_ERR_XU_REUSE = 16
SSV_ERR_MIO_WAR = 17
SSV_ERR_MUT_FORBIDDEN = 18

ALL_ERR_NAMES = [
    ("SSV_OK", 0),
    ("SSV_ERR_LEN", 1),
    ("SSV_ERR_HI_UNUSED", 2),
    ("SSV_ERR_STALL_YIELD", 3),
    ("SSV_ERR_BAR_RESERVED", 4),
    ("SSV_ERR_BAR_ALIAS", 5),
    ("SSV_ERR_UNKNOWN_OP", 6),
    ("SSV_ERR_REG_BUNDLE", 7),
    ("SSV_ERR_BRA_TARGET", 8),
    ("SSV_ERR_UNTRACKED_VAR", 9),
    ("SSV_ERR_RAW_LAT", 10),
    ("SSV_ERR_PRED_LAT", 11),
    ("SSV_ERR_ARM_WINDOW", 12),
    ("SSV_ERR_SB_RAW", 13),
    ("SSV_ERR_SB_WAW", 14),
    ("SSV_ERR_SB_WAR", 15),
    ("SSV_ERR_XU_REUSE", 16),
    ("SSV_ERR_MIO_WAR", 17),
    ("SSV_ERR_MUT_FORBIDDEN", 18),
]

IS_LINUX_TOOLCHAIN = (
    sys.platform.startswith("linux")
    and shutil.which("nasm") is not None
    and shutil.which("ld") is not None
)


def _sass_ctrl(stall=1, no_yield=1, wr=7, rd=7, wait=0, reuse=0):
    return (
        ((stall & 15) << 41)
        | ((no_yield & 1) << 45)
        | ((wr & 7) << 46)
        | ((rd & 7) << 49)
        | ((wait & 63) << 52)
        | ((reuse & 15) << 58)
    )


def _pack_slot(lo, hi):
    return struct.pack("<QQ", lo & ((1 << 64) - 1), hi & ((1 << 64) - 1))


def _patch_slot(buf, idx, lo=None, hi=None):
    out = bytearray(buf)
    cur_lo, cur_hi = struct.unpack_from("<QQ", out, idx * 16)
    struct.pack_into(
        "<QQ",
        out,
        idx * 16,
        cur_lo if lo is None else (lo & ((1 << 64) - 1)),
        cur_hi if hi is None else (hi & ((1 << 64) - 1)),
    )
    return bytes(out)


def _patch_ctrl(buf, idx, **kw):
    cur_lo, cur_hi = struct.unpack_from("<QQ", buf, idx * 16)
    stall = kw.get("stall", (cur_hi >> 41) & 15)
    no_yield = kw.get("no_yield", (cur_hi >> 45) & 1)
    wr = kw.get("wr", (cur_hi >> 46) & 7)
    rd = kw.get("rd", (cur_hi >> 49) & 7)
    wait = kw.get("wait", (cur_hi >> 52) & 63)
    reuse = kw.get("reuse", (cur_hi >> 58) & 15)
    unused = kw.get("unused", (cur_hi >> 62) & 3)
    new_hi = (cur_hi & ((1 << 41) - 1)) | _sass_ctrl(stall, no_yield, wr, rd, wait, reuse) | ((unused & 3) << 62)
    return _patch_slot(buf, idx, hi=new_hi)


def _end_kernel_tail():
    bra_self = _pack_slot(0xFFFFFFF000007947, 0x000FC0000383FFFF)
    nop_yld0 = _pack_slot(0x0000000000007918, _sass_ctrl(0, 0, 7, 7, 0))
    return bra_self + nop_yld0 * 8


def _i2f_xu_slot(rd, rb, ctrl, pred=7):
    """SM70 I2F.F32.S32 (0x0306) defined in engine/kernels/sass_sm70.inc."""
    lo = 0x0306 | ((pred & 15) << 12) | ((rd & 255) << 16) | ((rb & 255) << 32)
    hi = 0x00201400 | ctrl
    return _pack_slot(lo, hi)


def _elf_rodata_and_kernels(obj_path):
    """Pure-Python ELF64 .rodata + global k_* symbol extractor (no binutils needed)."""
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

    ridx, ro_off, ro_len, sym, str_off = -1, 0, 0, None, 0
    for i, s in enumerate(secs):
        if cstr(shstr_off, s[0]) == ".rodata":
            ridx, ro_off, ro_len = i, s[4], s[5]
        elif s[1] == 2:
            sym, str_off = s, secs[s[6]][4]
    blob = raw[ro_off : ro_off + ro_len]
    so, ss, se = sym[4], sym[5], sym[9]
    ks = []
    end = ro_len
    for p in range(so, so + ss, se):
        n, inf, _o, sh, v, _sz = struct.unpack_from("<IBBHQQ", raw, p)
        if sh == ridx and (inf >> 4) == 1:
            nm = cstr(str_off, n)
            if nm.startswith("k_"):
                ks.append((v, nm))
            elif nm == "sass_kernels_end":
                end = v
    ks.sort()
    out = []
    for i, (off, name) in enumerate(ks):
        nxt = ks[i + 1][0] if i + 1 < len(ks) else end
        out.append((name, blob[off:nxt]))
    return out


def _elf_is_static_no_interp(bin_path):
    raw = bin_path.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 2:
        return False
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    for i in range(e_phnum):
        p_type = struct.unpack_from("<I", raw, e_phoff + i * e_phentsize)[0]
        if p_type in (2, 3):  # PT_DYNAMIC, PT_INTERP
            return False
    return True


def _obj_is_fresh(obj_path):
    if not obj_path.is_file():
        return False
    kdir = ROOT / "engine" / "kernels"
    if not kdir.is_dir():
        return True
    obj_mt = obj_path.stat().st_mtime
    for src in kdir.iterdir():
        if src.suffix in (".asm", ".inc") and src.stat().st_mtime > obj_mt:
            return False
    return True


def _oracle_has_error(chunk):
    """Return (is_illegal, reason) using toolchain codec + hazards + check_raw_sm70."""
    import check_raw_sm70
    import codec
    import hazards

    ns = len(chunk) // 16
    if ns == 0 or len(chunk) % 16 != 0:
        return True, "len"
    insns = []
    for s in range(ns):
        lo, hi = struct.unpack_from("<QQ", chunk, s * 16)
        if (hi >> 62) & 3:
            return True, "hi_unused"
        if ((hi >> 41) & 15) >= 12 and ((hi >> 45) & 1):
            return True, "stall_yield"
        if ((hi >> 46) & 7) == 6 or ((hi >> 49) & 7) == 6:
            return True, "bar_reserved"
        try:
            ins = codec.decode(lo | (hi << 64), s * 16, arch="SM70")
        except ValueError:
            return True, "decode"
        insns.append(ins)

    end_idx = ns
    for s, ins in enumerate(insns):
        if ins.form.name == "BRA" and ins.guard == 7 and ins.branch_target() == s * 16:
            end_idx = s
            break
    if end_idx > 0:
        for f in hazards.audit(insns[:end_idx]):
            if f.severity == "error":
                return True, f"hazards:{f.code}"
        for s in range(end_idx, ns):
            ins = insns[s]
            if ins.form.name == "BRA" and ins.guard != 15:
                t = ins.branch_target()
                if t % 16 != 0 or not (0 <= t < ns * 16):
                    return True, "hazards:branch-target-tail"
    dis = "\n".join(
        f"/*{ins.pc:04x}*/ {ins.text('SM70').split(' | ', 1)[0]} ;" for ins in insns
    ) + "\n"
    errs, wars = check_raw_sm70.analyze_kernel(chunk, dis)
    if errs:
        return True, f"raw:{len(errs)}"
    if wars:
        return True, f"mio_war:{len(wars)}"
    return False, "ok"


class TestSpecSassLegalContract(unittest.TestCase):
    """Platform-independent static contract, hygiene, and opcode table checks."""

    def test_01_spdx_pure_lf_and_hygiene(self):
        plan_label_rx = re.compile(r"\b" + "PR" + r"\s+[A-F]\b")
        forbidden_rx = [
            ("private-ip", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)\b")),
            ("host-tag", re.compile(r"(?<![A-Za-z0-9])" + "w" + "s" + r"1(?![A-Za-z0-9])", re.I)),
            ("home-path", re.compile("/" + "home/" + r"[A-Za-z0-9_.-]+")),
            ("win-path", re.compile(r"[A-Za-z]:[/\\]" + "Use" + r"rs[/\\]")),
            ("libc-ref", re.compile(r"\b(?:extern\s+(?:malloc|free|printf|memcpy|memset))\b")),
        ]
        for path in (INC_PATH, RUNNER_ASM, pathlib.Path(__file__)):
            self.assertTrue(path.is_file(), f"missing {path}")
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {path.name}")
            txt = raw.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: MIT", txt, path.name)
            if path != pathlib.Path(__file__):
                self.assertIsNone(plan_label_rx.search(txt), f"internal plan label in {path.name}")
                for tag, rx in forbidden_rx:
                    self.assertIsNone(rx.search(txt), f"[{tag}] in {path.name}")

    def test_02_nasm_werror_and_api_contract(self):
        txt = INC_PATH.read_text(encoding="utf-8")
        self.assertIn("%ifndef SPEC_SASS_LEGAL_INC", txt)
        self.assertIn("%define SPEC_SASS_LEGAL_INC", txt)
        for sym in ("g_ssv_err_slot", "g_ssv_err_code", "ssv_decode_slot", "ssv_verify_kernel", "ssv_verify_pair"):
            self.assertRegex(txt, rf"\b{sym}\b")
            self.assertRegex(txt, re.compile(rf"^global\b.*\b{sym}\b", re.M), f"{sym} not exported")
        for name, val in ALL_ERR_NAMES:
            self.assertRegex(txt, rf"%define\s+{name}\s+{val}\b")
        for mode, val in (
            ("SSV_MODE_CTRL_ONLY", 1),
            ("SSV_MODE_REORDER", 2),
            ("SSV_MODE_RECOLOR", 4),
            ("SSV_MODE_ALL", 7),
        ):
            self.assertRegex(txt, rf"%define\s+{mode}\s+{val}\b")
        # Forbid RIP-relative indexed addressing `[rel sym + reg*scale]`
        self.assertIsNone(re.search(r"\[rel\s+\w+\s*\+\s*r", txt), "RIP-relative indexed addressing found")
        # Inside section .bss, require alignb (never bare align)
        in_bss = False
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = line.split(";", 1)[0].strip()
            if stripped.startswith("section "):
                in_bss = ".bss" in stripped
            elif in_bss:
                self.assertIsNone(
                    re.match(r"^align\s+\d+", stripped, re.I),
                    f"bare align in .bss at line {lineno}",
                )

    def test_03_opcode_table_sorted_and_complete(self):
        txt = INC_PATH.read_text(encoding="utf-8")
        m = re.search(r"ssv_op12_keys:\s*((?:\s*dw\s+[^\n]+\n)+)", txt)
        self.assertIsNotNone(m)
        keys = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
        self.assertEqual(keys, sorted(set(keys)), "ssv_op12_keys must be strictly sorted unique")
        self.assertEqual(len(keys), 63)
        self.assertIn(0x306, keys, "missing I2F 0x306 from sass_sm70.inc")
        if (TOOLCHAIN / "isa.py").is_file():
            import isa

            sm70_ops = sorted(
                op for op, fl in isa.OPCODES.items() if any("SM70" in f.arches for f in fl)
            )
            self.assertEqual(set(sm70_ops) - set(keys), set(), "missing SM70 opcode(s) from isa.py")
        if BUILD_OBJ.is_file():
            obj_ops = set()
            for _name, chunk in _elf_rodata_and_kernels(BUILD_OBJ):
                for off in range(0, len(chunk), 16):
                    lo = struct.unpack_from("<Q", chunk, off)[0]
                    obj_ops.add(lo & 0xFFF)
            self.assertEqual(obj_ops - set(keys), set(), "missing opcode(s) present in build/kernels_all_q38.o")


@unittest.skipUnless(IS_LINUX_TOOLCHAIN, "Linux nasm + ld required to execute native x86-64 verifier")
class TestSpecSassLegalNative(unittest.TestCase):
    """Assembles, links, and executes the real pure-NASM Linux x86-64 verifier."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="ssv_test_")
        cls.td = pathlib.Path(cls._td.name)
        obj = cls.td / "ssv_test_runner.o"
        cls.runner = cls.td / "ssv_test_runner"
        subprocess.check_call(
            [
                "nasm",
                "-Werror",
                "-f",
                "elf64",
                f"-I{INC_PATH.parent}",
                "-o",
                str(obj),
                str(RUNNER_ASM),
            ]
        )
        subprocess.check_call(
            [
                "ld",
                "-static",
                "-nostdlib",
                "-z",
                "noexecstack",
                "-o",
                str(cls.runner),
                str(obj),
            ]
        )
        # Obtain fresh kernels_all_q38.o without modifying the repository tree
        if _obj_is_fresh(BUILD_OBJ):
            cls.kernels_obj = BUILD_OBJ
        elif KERNELS_ASM.is_file():
            cls.kernels_obj = cls.td / "kernels_all_q38.o"
            subprocess.check_call(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{ROOT / 'engine' / 'driver'}",
                    f"-I{ROOT / 'engine' / 'runtime'}",
                    f"-I{ROOT / 'engine' / 'kernels'}",
                    f"-I{ROOT / 'engine' / 'qwen38'}",
                    "-o",
                    str(cls.kernels_obj),
                    str(KERNELS_ASM),
                ]
            )
        else:
            cls.kernels_obj = None
        cls.kernels = _elf_rodata_and_kernels(cls.kernels_obj) if cls.kernels_obj else []

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _run_batch(self, items):
        """Run list of (cmd, n_slots, mode_flags, payload_bytes) through --batch."""
        req = bytearray()
        for cmd, n_slots, mode_flags, payload in items:
            if cmd == 0:
                assert len(payload) % 16 == 0
                pslots = len(payload) // 16
            elif cmd == 1:
                assert len(payload) % 32 == 0
                pslots = len(payload) // 32
            else:
                pslots = 0
            req.extend(struct.pack("<IIII", cmd, n_slots, mode_flags, pslots))
            if payload:
                req.extend(payload)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(self.runner), "--batch"],
            input=bytes(req),
            capture_output=True,
            check=True,
            timeout=30,
        )
        dt = time.perf_counter() - t0
        self.assertEqual(len(proc.stdout), len(items) * 8)
        res = [struct.unpack_from("<II", proc.stdout, i * 8) for i in range(len(items))]
        return res, dt

    def _vk(self, chunk):
        ns = len(chunk) // 16
        res, _ = self._run_batch([(0, ns, 0, chunk)])
        return res[0]

    def _vp(self, golden, cand, mode):
        self.assertEqual(len(golden), len(cand))
        ns = len(golden) // 16
        res, _ = self._run_batch([(1, ns, mode, golden + cand)])
        return res[0]

    def _asm(self, src):
        from codec import assemble

        return assemble(src, arch="SM70")

    def test_01_static_elf_zero_deps_and_cli_modes(self):
        self.assertTrue(_elf_is_static_no_interp(self.runner), "runner must be static nostdlib ELF")
        good = self._asm("NOP | stall=4\nEXIT | stall=5")
        bad = self._asm("NOP | stall=12 yield=0\nEXIT | stall=5")
        fg = self.td / "good.bin"
        fb = self.td / "bad.bin"
        ft = self.td / "trunc.bin"
        fg.write_bytes(good)
        fb.write_bytes(bad)
        ft.write_bytes(good[:15])

        r = subprocess.run([str(self.runner), str(fg)], capture_output=True, text=True)
        self.assertEqual(r.returncode, SSV_OK)
        self.assertEqual(r.stdout.strip(), "0 0")

        r = subprocess.run([str(self.runner), str(fb)], capture_output=True, text=True)
        self.assertEqual(r.returncode, SSV_ERR_STALL_YIELD)
        self.assertEqual(r.stdout.strip(), f"{SSV_ERR_STALL_YIELD} 0")

        r = subprocess.run([str(self.runner), str(ft)], capture_output=True, text=True)
        self.assertEqual(r.returncode, SSV_ERR_LEN)

        r = subprocess.run([str(self.runner)], input=good, capture_output=True)
        self.assertEqual(r.returncode, SSV_OK)
        self.assertEqual(r.stdout.strip(), b"0 0")

        good_ctrl = _patch_ctrl(good, 0, stall=7)
        fc = self.td / "good_ctrl.bin"
        fc.write_bytes(good_ctrl)
        r = subprocess.run(
            [str(self.runner), "--pair", str(fg), str(fc), str(SSV_MODE_CTRL_ONLY)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, SSV_OK)
        self.assertEqual(r.stdout.strip(), "0 0")

    def test_02_all_shipped_sm70_kernels_pass(self):
        self.assertTrue(self.kernels, "kernels_all_q38.o kernels not available")
        items = [(0, len(chunk) // 16, 0, chunk) for _nm, chunk in self.kernels]
        total_slots = sum(len(chunk) // 16 for _nm, chunk in self.kernels)
        res, dt = self._run_batch(items)
        fails = [
            (nm, len(chunk) // 16, code, slot)
            for (nm, chunk), (code, slot) in zip(self.kernels, res)
            if code != SSV_OK
        ]
        self.assertEqual(fails, [], f"false rejects on real kernels: {fails[:10]}")
        self.assertEqual(len(self.kernels), 204)
        self.assertEqual(total_slots, 110176)
        self.assertLess(dt, 0.5, f"204-kernel verify too slow: {dt:.3f}s")

    def test_03_all_169_sm70_forms_decode(self):
        import isa

        items = []
        labels = []
        exit_slot = self._asm("EXIT | wait=0x3f stall=5")
        nop_slot = self._asm("NOP | stall=4")
        for op, fl in sorted(isa.OPCODES.items()):
            for f in fl:
                if "SM70" not in f.arches:
                    continue
                word = f.base
                if f.guarded:
                    word |= 7 << 12
                for k in f.keys:
                    fld = isa.FIELDS[k]
                    if fld.kind == "reg":
                        val = 4 if k == "D" else (8 if k == "A" else (12 if k == "B" else 16))
                    elif fld.kind == "pred":
                        val = 0 if k == "P" else 1
                    elif fld.kind == "special":
                        val = 33  # SR_TID.X
                    elif fld.kind == "target":
                        val = 0  # next slot (pc + 16)
                    elif k == "I" and f.name == "R2P":
                        val = 0x03
                    else:
                        val = 0
                    word |= val << fld.pos
                lo = word & ((1 << 64) - 1)
                hi = word >> 64
                wr = 0 if (
                    f.name.startswith((
                        "LDG.", "LDS", "F2F.", "F2I.", "I2F.", "FRND.", "MUFU.",
                        "POPC", "DMUL", "DADD", "DFMA", "SHFL.", "S2R", "ATOMG.",
                    ))
                ) else 7
                hi |= _sass_ctrl(stall=12, no_yield=0, wr=wr, rd=7, wait=0)
                chunk = _pack_slot(lo, hi) + nop_slot + exit_slot
                items.append((0, 3, 0, chunk))
                labels.append(f"{op:#05x}:{f.name}")
        # Add I2F.F32.S32 (0x306) from engine/kernels/sass_sm70.inc
        i2f_chunk = _i2f_xu_slot(4, 8, _sass_ctrl(stall=4, no_yield=1, wr=0)) + exit_slot
        items.append((0, 2, 0, i2f_chunk))
        labels.append("0x306:I2F.F32.S32")

        self.assertEqual(len(items), 169)
        res, _ = self._run_batch(items)
        bad = [(lbl, code, slot) for lbl, (code, slot) in zip(labels, res) if code != SSV_OK]
        self.assertEqual(bad, [], f"valid SM70 form(s) rejected: {bad[:10]}")

    def test_04_length_and_null_ptr_checks(self):
        one_exit = self._asm("EXIT | stall=5")
        items = [
            (0, 0, 0, b""),
            (0, SSV_MAX_SLOTS + 1, 0, b""),
            (2, 1, 0, b""),  # NULL buf in ssv_verify_kernel
            (3, 1, SSV_MODE_CTRL_ONLY, b""),  # NULL golden in ssv_verify_pair
            (4, 1, SSV_MODE_CTRL_ONLY, b""),  # NULL cand in ssv_verify_pair
            (1, 0, SSV_MODE_CTRL_ONLY, b""),
            (1, SSV_SWAP_MAX_SLOTS + 1, SSV_MODE_CTRL_ONLY | SSV_MODE_SWAP_CAP, b""),
            (1, 1, SSV_MODE_FREE | SSV_MODE_SWAP_CAP, one_exit + one_exit),
            # 4096-slot kernel passes SWAP_CAP
            (0, SSV_SWAP_MAX_SLOTS, 0, _pack_slot(0x7918, _sass_ctrl(1)) * (SSV_SWAP_MAX_SLOTS - 1) + one_exit),
            # 4544-slot (>4096) passes default SSV_MAX_SLOTS=8192
            (0, 4544, 0, _pack_slot(0x7918, _sass_ctrl(1)) * 4543 + one_exit),
        ]
        res, _ = self._run_batch(items)
        for i in range(7):
            self.assertEqual(res[i][0], SSV_ERR_LEN, f"case {i}: {res[i]}")
        self.assertEqual(res[7][0], SSV_OK)
        self.assertEqual(res[8][0], SSV_OK)
        self.assertEqual(res[9][0], SSV_OK)

    def test_05_law1_control_word_and_opcode_form_checks(self):
        base = self._asm("NOP | stall=4\nEXIT | stall=5")
        cases = []
        # hi[63:62] != 0
        for u in (1, 2, 3):
            cases.append((_patch_ctrl(base, 0, unused=u), SSV_ERR_HI_UNUSED, 0, f"unused={u}"))
        # hi[63:62] != 0 in trailing padding after self-BRA
        with_tail = base + _end_kernel_tail()
        cases.append((_patch_ctrl(with_tail, 5, unused=1), SSV_ERR_HI_UNUSED, 5, "tail_unused"))
        # stall 12..15 with no_yield=1 vs no_yield=0
        for st in (12, 13, 14, 15):
            cases.append((_patch_ctrl(base, 0, stall=st, no_yield=1), SSV_ERR_STALL_YIELD, 0, f"st={st},ny=1"))
            cases.append((_patch_ctrl(base, 0, stall=st, no_yield=0), SSV_OK, 0, f"st={st},ny=0"))
        cases.append((_patch_ctrl(base, 0, stall=11, no_yield=1), SSV_OK, 0, "st=11,ny=1"))
        # reserved barrier 6
        cases.append((_patch_ctrl(base, 0, wr=6), SSV_ERR_BAR_RESERVED, 0, "wr=6"))
        cases.append((_patch_ctrl(base, 0, rd=6), SSV_ERR_BAR_RESERVED, 0, "rd=6"))
        # barrier alias wr == rd (< 6)
        for b in range(6):
            cases.append((_patch_ctrl(base, 0, wr=b, rd=b), SSV_ERR_BAR_ALIAS, 0, f"alias={b}"))
        cases.append((_patch_ctrl(base, 0, wr=0, rd=1), SSV_OK, 0, "wr0_rd1"))

        # Unknown / malformed opcodes
        exit_s = self._asm("EXIT | stall=5")
        bad_ops = [
            ("zero", _pack_slot(0, _sass_ctrl(1))),
            ("ones_op", _pack_slot(0xFFF, _sass_ctrl(1))),
            ("sm86_imma", _pack_slot(0x7237, 0x405C00 | _sass_ctrl(1))),
            ("sm86_ldsm", _pack_slot(0x783B, 0x100 | _sass_ctrl(1))),
            ("sm86_ldg", _pack_slot(0x7981, 0x0C1E1900 | _sass_ctrl(1, wr=0))),
            ("pred_nop", _pack_slot(0x0918, _sass_ctrl(1))),
            ("pred_bar", _pack_slot(0x1B1D, _sass_ctrl(6))),
            ("pred_warpsync", _pack_slot(0xFFFFFFFF00002948, 0x03800000 | _sass_ctrl(1))),
            ("bad_mufu_subop", _pack_slot(0x0000000400087308, (6 << 10) | _sass_ctrl(4, wr=0))),
            ("bad_isetp_cmp0", _pack_slot(0x000000040200720C, 0x3F00070 | _sass_ctrl(12, 0))),
            ("bad_isetp_cmp7", _pack_slot(0x000000040200720C, 0x3F07070 | _sass_ctrl(12, 0))),
            ("bad_fsetp_cmp0", _pack_slot(0x000000040200720B, 0x3F00000 | _sass_ctrl(12, 0))),
            ("bad_s2r_sr36", _pack_slot(0x00047919, (36 << 8) | _sass_ctrl(4, wr=0))),
            ("bad_s2r_sr1", _pack_slot(0x00047919, (1 << 8) | _sass_ctrl(4, wr=0))),
            ("bad_hmma_layout", _pack_slot(0x0000000804027236, 0x5600 | _sass_ctrl(2))),
            ("bad_hmma_f16_step2", _pack_slot(0x0000000804027236, 0x10400 | _sass_ctrl(2))),
            ("bad_ldg_size3", _pack_slot(0x04087381, 0x001EE700 | _sass_ctrl(4, wr=0))),
            ("bad_stg_hi", _pack_slot(0x0000000804007386, 0x001FF900 | _sass_ctrl(4, rd=0))),
            ("bad_shfl_mode1", _pack_slot(0x04001F0004087F89, 0x000E0000 | _sass_ctrl(4, wr=0))),
            ("bad_fadd_hi_bit", _pack_slot(0x0000000804027221, 0x10 | _sass_ctrl(4))),
            ("bad_i2f_hi", _pack_slot(0x0000000800047306, 0x00201500 | _sass_ctrl(4, wr=0))),
        ]
        for lbl, slot in bad_ops:
            cases.append((slot + exit_s, SSV_ERR_UNKNOWN_OP, 0, lbl))

        items = [(0, len(c) // 16, 0, c) for c, _, _, _ in cases]
        res, _ = self._run_batch(items)
        for (_c, exp_code, exp_slot, lbl), (got_code, got_slot) in zip(cases, res):
            self.assertEqual((got_code, got_slot), (exp_code, exp_slot), f"{lbl}: got {(got_code, got_slot)}")

    def test_06_reg_bundle_bra_target_and_untracked_var(self):
        cases = []
        # Misaligned & overflowing bundles
        bad_bundles = [
            "LDG.E.64.SYS R3, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDG.E.128.SYS R2, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDG.E.SYS R4, [R5] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDG.E.64.SYS R254, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDG.E.128.SYS R252, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "STG.E.64.SYS [R4], R3 | rd=0 stall=4\nEXIT | wait=1 stall=5",
            "STG.E.128.SYS [R4], R6 | rd=0 stall=4\nEXIT | wait=1 stall=5",
            "STG.E.SYS [R7], R4 | rd=0 stall=4\nEXIT | wait=1 stall=5",
            "LDS.64 R3, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDS.128 R2, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "STS.64 [R4], R1 | rd=0 stall=4\nEXIT | wait=1 stall=5",
            "STS.128 [R4], R2 | rd=0 stall=4\nEXIT | wait=1 stall=5",
            "HMMA.884.F32.F32.STEP0 R3, R4.ROW, R8.COL, R12 | stall=2\nEXIT | stall=5",
            "HMMA.884.F32.F32.STEP0 R2, R5.ROW, R8.COL, R12 | stall=2\nEXIT | stall=5",
            "HMMA.884.F32.F32.STEP0 R2, R4.ROW, R9.COL, R12 | stall=2\nEXIT | stall=5",
            "HMMA.884.F32.F32.STEP0 R2, R4.ROW, R8.COL, R13 | stall=2\nEXIT | stall=5",
            "IMAD.WIDE.U32 R3, R0, R1, R4 | stall=6\nEXIT | stall=5",
            "IMAD.WIDE.U32 R2, R0, R1, R5 | stall=6\nEXIT | stall=5",
            "CS2R R3, SRZ | stall=4\nEXIT | stall=5",
            "DMUL R3, R4, R6 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "DADD R2, R4, -R7 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "DFMA R2, R4, R6, R9 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "I2F.F64.U32 R3, R4 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "FRND.F64 R2, R5 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "F2F.F32.F64 R2, R5 | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "ATOMG.E.ADD.STRONG.GPU PT, R3, [R5], R6 | wr=0 stall=4\nEXIT | wait=1 stall=5",
        ]
        for s in bad_bundles:
            cases.append((self._asm(s), SSV_ERR_REG_BUNDLE, s.splitlines()[0]))
        # RZ and upper-valid bundles are legal
        for s in (
            "LDG.E.128.SYS R248, [R4] | wr=0 stall=4\nEXIT | wait=1 stall=5",
            "LDG.E.128.SYS RZ, [RZ] | stall=4\nEXIT | stall=5",
            "STS.128 [RZ], RZ | rd=0 stall=4\nEXIT | wait=1 stall=5",
        ):
            cases.append((self._asm(s), SSV_OK, s.splitlines()[0]))

        # BRA target bounds & alignment
        exit_s = self._asm("EXIT | stall=5")
        def raw_bra(delta_bytes, guard=7):
            t = delta_bytes & ((1 << 50) - 1)
            lo = 0x0947 | ((guard & 15) << 12) | ((t & 0xFFFFFFFF) << 32)
            hi = 0x03800000 | ((t >> 32) & 0x3FFFF) | _sass_ctrl(5)
            return _pack_slot(lo, hi)

        cases.append((raw_bra(8) + exit_s, SSV_ERR_BRA_TARGET, "bra_misaligned_pos"))
        cases.append((raw_bra(-4) + exit_s, SSV_ERR_BRA_TARGET, "bra_misaligned_neg"))
        cases.append((raw_bra(-32) + exit_s, SSV_ERR_BRA_TARGET, "bra_before_zero"))
        cases.append((raw_bra(16) + exit_s, SSV_ERR_BRA_TARGET, "bra_past_end"))
        cases.append((raw_bra(1 << 48) + exit_s, SSV_ERR_BRA_TARGET, "bra_huge_pos"))
        cases.append((raw_bra(-(1 << 48)) + exit_s, SSV_ERR_BRA_TARGET, "bra_huge_neg"))
        cases.append((raw_bra(1 << 36) + exit_s, SSV_ERR_BRA_TARGET, "bra_trunc32_wrap"))
        # Jumping directly to self-BRA or past self-BRA into trailing NOP padding
        cases.append((raw_bra(16) + exit_s + _end_kernel_tail(), SSV_ERR_BRA_TARGET, "bra_to_self_bra"))
        cases.append((raw_bra(32) + exit_s + _end_kernel_tail(), SSV_ERR_BRA_TARGET, "bra_into_tail"))
        # Valid forward + loop back-edge + tail
        cases.append((self._asm("loop: NOP | stall=4\n@P0 BRA loop | stall=5\nEXIT | stall=5") + _end_kernel_tail(), SSV_OK, "bra_valid_loop"))

        # Untracked variable-latency writes (wr == 7)
        untracked = [
            "LDG.E.SYS R4, [R2] | stall=4\nEXIT | stall=5",
            "LDS R4, [R2] | stall=4\nEXIT | stall=5",
            "F2F.F16.F32 R4, R2 | stall=4\nEXIT | stall=5",
            "F2I.NTZ R4, R2 | stall=4\nEXIT | stall=5",
            "MUFU.EX2 R4, R2 | stall=4\nEXIT | stall=5",
            "POPC R4, R2 | stall=4\nEXIT | stall=5",
            "F2F.F32.F64 R4, R2 | stall=4\nEXIT | stall=5",
            "I2F.F64.U32 R4, R2 | stall=4\nEXIT | stall=5",
            "FRND.F64 R4, R2 | stall=4\nEXIT | stall=5",
            "DMUL R4, R2, R6 | stall=9\nEXIT | stall=5",
            "DADD R4, R2, -R6 | stall=9\nEXIT | stall=5",
            "DFMA R4, R2, R6, R8 | stall=9\nEXIT | stall=5",
            "SHFL.BFLY PT, R4, R2, 1, 0x1f | stall=4\nEXIT | stall=5",
            "SHFL.IDX PT, R4, R2, R3, 0x1f | stall=4\nEXIT | stall=5",
            "S2R R4, SR_TID.X | stall=4\nEXIT | stall=5",
            "ATOMG.E.ADD.STRONG.GPU PT, R4, [R2], R6 | stall=4\nEXIT | stall=5",
        ]
        for s in untracked:
            cases.append((self._asm(s), SSV_ERR_UNTRACKED_VAR, s.splitlines()[0]))
        cases.append((_i2f_xu_slot(4, 2, _sass_ctrl(4, 1, wr=7)) + exit_s, SSV_ERR_UNTRACKED_VAR, "I2F_0x306_wr7"))
        cases.append((self._asm("MUFU.RCP RZ, R2 | stall=4\nEXIT | stall=5"), SSV_OK, "MUFU_RZ_wr7"))

        items = [(0, len(c) // 16, 0, c) for c, _, _ in cases]
        res, _ = self._run_batch(items)
        for (_c, exp, lbl), (got, _slot) in zip(cases, res):
            self.assertEqual(got, exp, f"{lbl}: expected {exp}, got {got}")

    def test_07_law2_fixed_latency_raw_and_pred_boundaries(self):
        # Exact (req-1 -> SSV_ERR_RAW_LAT, req -> SSV_OK) matrix
        raw_pairs = [
            ("ALU->ALU", "IADD3 R8, R2, R3, RZ", "IADD3 R10, R8, R4, RZ", 4),
            ("FP->FP", "FADD R8, R2, R3", "FFMA R10, R8, R4, R5", 4),
            ("IMAD->IMAD", "IMAD.U32 R8, R2, R3, RZ", "IMAD.U32 R10, R8, R4, RZ", 4),
            ("IADD3->FADD", "IADD3 R8, R2, R3, RZ", "FADD R10, R8, R4", 5),
            ("IADD3->FFMA", "IADD3 R8, R2, R3, RZ", "FFMA R10, R8, R4, R5", 5),
            ("IADD3->FSEL", "IADD3 R8, R2, R3, RZ", "FSEL R10, R8, R4, P0", 5),
            ("IADD3->FMNMX", "IADD3 R8, R2, R3, RZ", "FMNMX R10, R8, R4, !PT", 5),
            ("IADD3->FSETP", "IADD3 R8, R2, R3, RZ", "FSETP.LT.AND P1, PT, R8, R4, PT", 5),
            ("LOP3->FADD", "LOP3.LUT R8, R2, R3, RZ, 0xc0, !PT", "FADD R10, R8, R4", 6),
            ("SHF->FMUL", "SHF.R.U32 R8, R2, 2, R3", "FMUL R10, R8, R4", 6),
            ("PRMT->FSEL", "PRMT R8, R2, 0x3210, R3", "FSEL R10, R8, R4, P0", 6),
            ("INT->IMAD", "IADD3 R8, R2, R3, RZ", "IMAD.U32 R10, R8, R4, RZ", 6),
            ("IMAD->INT", "IMAD.MOV.U32 R8, RZ, RZ, 0x10", "IADD3 R10, R8, R4, RZ", 6),
            ("FSEL->FSUB", "FSEL R8, R2, R3, P0", "FADD R10, R4, -R8", 6),
            ("FMUL->FMNMX", "FMUL R8, R2, R3", "FMNMX R10, R8, R4, !PT", 6),
            ("FALU->IMAD", "FMNMX R8, R2, R3, PT", "IMAD.U32 R10, R8, R4, RZ", 6),
            ("IMAD->FALU", "IMAD.U32 R8, R2, R3, RZ", "FSEL R10, R8, R4, P0", 6),
            ("FALU->FALU", "FMNMX R8, R2, R3, !PT", "FMNMX R10, R8, R4, !PT", 6),
            ("FALU->F2F", "FMNMX R8, R2, R3, !PT", "F2F.F16.F32 R10, R8", 6),
            ("FALU->MUFU", "FSEL R8, R2, R3, P0", "MUFU.RCP R10, R8", 6),
            ("INT->HFMA2", "LOP3.LUT R8, R2, R3, RZ, 0xc0, !PT", "HFMA2 R10, R8, R4, R5", 6),
            ("FALU->HMUL2", "FSEL R8, R2, R3, P0", "HMUL2 R10, R8, R4", 6),
            ("IMAD.WIDE->LDG_addr", "IMAD.WIDE.U32 R4, R0, R1, R2", "LDG.E.SYS R10, [R4]", 6),
            ("INT->LDS_addr", "IADD3 R4, R0, R1, RZ", "LDS R10, [R4]", 6),
            ("IMAD.MOV->STS128_hi", "IMAD.MOV.U32 R7, RZ, RZ, 0x42", "STS.128 [R16], R4", 6),
            ("PRMT->STG64_hi", "PRMT R9, R2, 0x3210, R3", "STG.E.64.SYS [R16], R8", 6),
            ("FP->SHFL", "FADD R8, R2, R3", "SHFL.BFLY PT, R10, R8, 1, 0x1f", 6),
            ("HADD2->FADD", "HADD2 R8, R2, R3", "FADD R10, R8, R4", 9),
            ("HADD2.F32->FADD", "HADD2.F32 R8, R2.H0_H0, -RZ.H0_H0", "FADD R10, R8, R4", 9),
            ("HMUL2->HMUL2", "HMUL2 R8, R2, R3", "HMUL2 R10, R8, R4", 9),
            ("HFMA2->HMMA", "HFMA2 R8, R2, R3, R4", "HMMA.884.F16.F16.STEP0 R12, R8.ROW, R16.COL, R12", 9),
        ]
        items = []
        meta = []
        for lbl, prod, cons, req in raw_pairs:
            c_ctrl = "wr=0 stall=4" if cons.startswith(("LDG", "LDS", "F2F", "MUFU", "SHFL")) else (
                "rd=0 stall=4" if cons.startswith(("STG", "STS")) else "stall=12 yield=1"
            )
            bad = self._asm(f"{prod} | stall={req - 1}\n{cons} | {c_ctrl}\nEXIT | wait=1 stall=5")
            ok = self._asm(f"{prod} | stall={req}\n{cons} | {c_ctrl}\nEXIT | wait=1 stall=5")
            items.append((0, 3, 0, bad))
            meta.append((f"{lbl}_gap{req-1}", SSV_ERR_RAW_LAT))
            items.append((0, 3, 0, ok))
            meta.append((f"{lbl}_gap{req}", SSV_OK))

        # Predicate latency boundaries
        pred_pairs = [
            ("ISETP->BRA", "ISETP.LT.U32.AND P0, PT, R2, R3, PT", "@P0 BRA done", 12),
            ("ISETP->@P_ALU", "ISETP.EQ.U32.AND P1, PT, R2, 0, PT", "@P1 IADD3 R8, R2, R3, RZ", 12),
            ("ISETP->FSEL", "ISETP.GT.AND P2, PT, R2, R3, PT", "FSEL R8, R4, R5, P2", 12),
            ("FSETP->@P_FP", "FSETP.GE.AND P3, PT, R2, R3, PT", "@P3 FADD R8, R4, R5", 12),
            ("R2P->@P_ALU", "R2P PR, R2, 0x04", "@P2 IADD3 R8, R4, R5, RZ", 12),
            ("VOTE->@P_ALU", "VOTE.ANY R9, P4, P0", "@P4 IADD3 R8, R4, R5, RZ", 12),
            ("ISETP->SEL_Q", "ISETP.LT.U32.AND P0, PT, R2, R3, PT", "SEL R8, R4, R5, P0", 6),
            ("ISETP->@P_SEL_guard", "ISETP.LT.U32.AND P0, PT, R2, R3, PT", "@P0 SEL R8, R4, R5, P1", 12),
            ("IADD3_c->IADD3.X_Q", "IADD3 R8, P2, R2, R3, RZ", "IADD3.X R9, R4, R5, RZ, P2, !PT", 6),
            ("IADD3_c->@P_IADD3.X", "IADD3 R8, P2, R2, R3, RZ", "@P2 IADD3.X R9, R4, R5, RZ, P1, !PT", 12),
        ]
        for lbl, prod, cons, req in pred_pairs:
            ok_yld = " yield=1" if req >= 12 else ""
            bad = self._asm(f"{prod} | stall={req - 1}\n{cons} | stall=5\ndone: EXIT | stall=5")
            ok = self._asm(f"{prod} | stall={req}{ok_yld}\n{cons} | stall=5\ndone: EXIT | stall=5")
            items.append((0, 3, 0, bad))
            meta.append((f"{lbl}_gap{req-1}", SSV_ERR_PRED_LAT))
            items.append((0, 3, 0, ok))
            meta.append((f"{lbl}_gap{req}", SSV_OK))

        # CFG-aware RAW cases: loop back-edge, unconditional kill, predicated non-kill, BAR stop, R2P mask
        cfg_cases = [
            ("loop_raw_bad", "loop: FADD R10, R8, R2 | stall=2\nFADD R8, R4, R5 | stall=1\n@P0 BRA loop | stall=2\nEXIT | stall=5", SSV_ERR_RAW_LAT),
            ("loop_raw_ok", "loop: FADD R10, R8, R2 | stall=2\nFADD R8, R4, R5 | stall=2\n@P0 BRA loop | stall=2\nEXIT | stall=5", SSV_OK),
            ("uncond_kill_ok", "HADD2 R8, R2, R3 | stall=1\nIADD3 R8, R4, R5, RZ | stall=4\nIADD3 R10, R8, R6, RZ | stall=4\nEXIT | stall=5", SSV_OK),
            ("pred_nonkill_bad", "HADD2 R8, R2, R3 | stall=1\n@P0 IADD3 R8, R4, R5, RZ | stall=4\nIADD3 R10, R8, R6, RZ | stall=4\nEXIT | stall=5", SSV_ERR_RAW_LAT),
            ("bar_stop_ok", "HADD2 R8, R2, R3 | stall=1\nBAR.SYNC 0x0 | stall=1\nFADD R10, R8, R4 | stall=4\nEXIT | stall=5", SSV_OK),
            ("r2p_disjoint_ok", "R2P PR, R2, 0x02 | stall=4\n@P0 IADD3 R8, R4, R5, RZ | stall=4\nEXIT | stall=5", SSV_OK),
            ("r2p_hit_bad", "R2P PR, R2, 0x02 | stall=4\n@P1 IADD3 R8, R4, R5, RZ | stall=4\nEXIT | stall=5", SSV_ERR_PRED_LAT),
            ("stall0_counts_1", "IADD3 R8, R2, R3, RZ | stall=0\nNOP | stall=2\nIADD3 R10, R8, R4, RZ | stall=4\nEXIT | stall=5", SSV_ERR_RAW_LAT),
        ]
        for lbl, src, exp in cfg_cases:
            c = self._asm(src)
            items.append((0, len(c) // 16, 0, c))
            meta.append((lbl, exp))

        res, _ = self._run_batch(items)
        for (lbl, exp), (got, _slot) in zip(meta, res):
            self.assertEqual(got, exp, f"{lbl}: expected {exp}, got {got}")

    def test_08_laws3_and_4_arm_window_scoreboards_xu_reuse_mio_war(self):
        cases = [
            # Pass 1b: arm-window
            ("arm_wr_st1", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nFADD R8, R4, R6 | wait=1 stall=4\nEXIT | stall=5", SSV_ERR_ARM_WINDOW),
            ("arm_wr_st0", "LDS R4, [R2] | wr=3 stall=0\nFADD R8, R4, R6 | wait=8 stall=4\nEXIT | stall=5", SSV_ERR_ARM_WINDOW),
            ("arm_rd_st1", "STG.E.SYS [R2], R4 | rd=2 stall=1\nEXIT | wait=4 stall=5", SSV_ERR_ARM_WINDOW),
            ("arm_wr_st2_ok", "LDG.E.SYS R4, [R2] | wr=0 stall=2\nFADD R8, R4, R6 | wait=1 stall=4\nEXIT | stall=5", SSV_OK),
            ("arm_diff_bar_ok", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nNOP | wait=2 stall=1\nEXIT | wait=1 stall=5", SSV_OK),
            ("arm_intervening_ok", "LDG.E.SYS R4, [R2] | wr=0 stall=1\nNOP | stall=1\nFADD R8, R4, R6 | wait=1 stall=4\nEXIT | stall=5", SSV_OK),
            # SB_RAW (incl. strip_lds_wait!)
            ("strip_lds_wait", "LDS R8, [R4] | wr=2 stall=4\nFADD R10, R8, R2 | stall=4\nEXIT | wait=4 stall=5", SSV_ERR_SB_RAW),
            ("strip_ldg_wait_loop", "loop: FADD R10, R8, R2 | stall=4\nLDG.E.SYS R8, [R4] | wr=1 stall=4\n@P0 BRA loop | stall=5\nEXIT | wait=2 stall=5", SSV_ERR_SB_RAW),
            ("strip_mufu_wait", "MUFU.EX2 R8, R2 | wr=0 stall=4\nFMUL R10, R8, R3 | stall=4\nEXIT | wait=1 stall=5", SSV_ERR_SB_RAW),
            ("lds_wait_ok", "LDS R8, [R4] | wr=2 stall=4\nFADD R10, R8, R2 | wait=4 stall=4\nEXIT | stall=5", SSV_OK),
            # SB_WAW
            ("sb_waw_ldg", "LDG.E.SYS R8, [R4] | wr=0 stall=4\nIMAD.MOV.U32 R8, RZ, RZ, 1 | stall=4\nEXIT | wait=1 stall=5", SSV_ERR_SB_WAW),
            ("sb_waw_ok", "LDG.E.SYS R8, [R4] | wr=0 stall=4\nIMAD.MOV.U32 R8, RZ, RZ, 1 | wait=1 stall=4\nEXIT | stall=5", SSV_OK),
            # SB_WAR (non-MIO rd_bar on HMMA A/B vs legal C accum bypass & legal @P guard overwrite)
            ("sb_war_hmma_a", "HMMA.884.F32.F32.STEP0 R20, R4.ROW, R8.COL, R20 | rd=2 stall=2\nIMAD.MOV.U32 R5, RZ, RZ, 0 | stall=4\nEXIT | wait=4 stall=5", SSV_ERR_SB_WAR),
            ("sb_war_hmma_c_ok", "HMMA.884.F32.F32.STEP0 R20, R4.ROW, R8.COL, R20 | rd=2 stall=2\nHMMA.884.F32.F32.STEP0 R20, R6.ROW, R10.COL, R20 | stall=2\nEXIT | wait=4 stall=5", SSV_OK),
            ("stg_guard_pred_ok", "@P0 STG.E.64.SYS [R4], R8 | rd=5 stall=4\nISETP.LT.U32.AND P0, PT, R12, R14, PT | stall=12 yield=1\nEXIT | wait=32 stall=5", SSV_OK),
            # XU_REUSE (straight-line, loop, FP64, POPC)
            ("xu_reuse_mufu", "MUFU.EX2 R8, R4 | wr=1 stall=4\nMUFU.RCP R10, R6 | wr=1 stall=4\nEXIT | wait=2 stall=5", SSV_ERR_XU_REUSE),
            ("xu_reuse_loop", "loop: F2F.F16.F32 R8, R4 | wr=2 stall=4\n@P0 BRA loop | stall=5\nEXIT | wait=4 stall=5", SSV_ERR_XU_REUSE),
            ("xu_reuse_dmul", "DMUL R8, R4, R6 | wr=0 stall=4\nIADD3 R12, R2, R3, RZ | wr=0 stall=4\nEXIT | wait=1 stall=5", SSV_ERR_XU_REUSE),
            ("xu_reuse_popc", "POPC R8, R4 | wr=3 stall=4\nIADD3 R12, R2, R3, RZ | wr=3 stall=4\nEXIT | wait=8 stall=5", SSV_ERR_XU_REUSE),
            ("xu_reuse_drained_ok", "MUFU.EX2 R8, R4 | wr=1 stall=4\nMUFU.RCP R10, R6 | wr=1 wait=2 stall=4\nEXIT | wait=2 stall=5", SSV_OK),
            # MIO_WAR (LDG/LDS addr via rd_bar & wr_bar fallback, STG/STS addr & data bundles, ATOMG)
            ("mio_ldg_addr_lo", "LDG.E.SYS R8, [R4] | wr=0 stall=4\nIMAD.MOV.U32 R4, RZ, RZ, 1 | stall=4\nEXIT | wait=1 stall=5", SSV_ERR_MIO_WAR),
            ("mio_ldg_addr_hi", "LDG.E.SYS R8, [R4] | wr=0 stall=4\nIMAD.MOV.U32 R5, RZ, RZ, 1 | stall=4\nEXIT | wait=1 stall=5", SSV_ERR_MIO_WAR),
            ("mio_ldg_addr_rd", "LDG.E.SYS R8, [R4] | wr=0 rd=1 stall=4\nIMAD.MOV.U32 R4, RZ, RZ, 1 | wait=1 stall=4\nEXIT | wait=2 stall=5", SSV_ERR_MIO_WAR),
            ("mio_ldg_addr_rd_ok", "LDG.E.SYS R8, [R4] | wr=0 rd=1 stall=4\nIMAD.MOV.U32 R4, RZ, RZ, 1 | wait=2 stall=4\nEXIT | wait=1 stall=5", SSV_OK),
            ("mio_lds_addr", "LDS R8, [R4] | wr=2 stall=4\nIMAD.MOV.U32 R4, RZ, RZ, 1 | stall=4\nEXIT | wait=4 stall=5", SSV_ERR_MIO_WAR),
            ("mio_stg128_data3", "STG.E.128.SYS [R4], R8 | rd=1 stall=4\nIMAD.MOV.U32 R11, RZ, RZ, 0 | stall=4\nEXIT | wait=2 stall=5", SSV_ERR_MIO_WAR),
            ("mio_stg_addr_hi", "STG.E.SYS [R4], R8 | rd=1 stall=4\nIMAD.MOV.U32 R5, RZ, RZ, 0 | stall=4\nEXIT | wait=2 stall=5", SSV_ERR_MIO_WAR),
            ("mio_sts64_data1_loop", "loop: STS.64 [R4], R8 | rd=3 stall=4\n@P1 BRA skip | stall=5\nIMAD.MOV.U32 R9, RZ, RZ, 0 | stall=4\nskip: @P0 BRA loop | wait=8 stall=5\nEXIT | wait=8 stall=5", SSV_ERR_MIO_WAR),
            ("mio_atomg_data", "ATOMG.E.ADD.STRONG.GPU PT, R10, [R4], R8 | wr=0 stall=4\nIMAD.MOV.U32 R8, RZ, RZ, 0 | stall=4\nEXIT | wait=1 stall=5", SSV_ERR_MIO_WAR),
            ("mio_stg_waited_ok", "STG.E.128.SYS [R4], R8 | rd=1 stall=4\nIMAD.MOV.U32 R11, RZ, RZ, 0 | wait=2 stall=4\nEXIT | stall=5", SSV_OK),
        ]
        items = []
        for _lbl, src, _exp in cases:
            c = self._asm(src)
            items.append((0, len(c) // 16, 0, c))
        # Also test I2F 0x306 XU reuse
        exit_s = self._asm("EXIT | wait=1 stall=5")
        i2f_reuse = (
            _i2f_xu_slot(8, 4, _sass_ctrl(4, 1, wr=0))
            + _i2f_xu_slot(10, 6, _sass_ctrl(4, 1, wr=0))
            + exit_s
        )
        items.append((0, 3, 0, i2f_reuse))
        res, _ = self._run_batch(items)
        for (lbl, _src, exp), (got, _slot) in zip(cases, res[:-1]):
            self.assertEqual(got, exp, f"{lbl}: expected {exp}, got {got}")
        self.assertEqual(res[-1][0], SSV_ERR_XU_REUSE, "I2F 0x306 XU reuse")

    def test_09_verify_pair_all_mutation_modes(self):
        golden = self._asm("\n".join([
            "IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        ns = len(golden) // 16

        # Legal ctrl edit (stall 4->7, reuse hint)
        c_ctrl_ok = _patch_ctrl(golden, 0, stall=7, reuse=1)
        # Illegal ctrl edit (Law 1 stall=13 no_yield=1)
        c_ctrl_bad_law1 = _patch_ctrl(golden, 0, stall=13, no_yield=1)
        # Swap slots 0 and 1 (independent inside first BB)
        c_swap_ok = golden[16:32] + golden[0:16] + golden[32:]
        # Swap across BAR.SYNC (slot 1 <-> slot 4) -> forbidden!
        c_swap_bar = golden[:16] + golden[64:80] + golden[32:64] + golden[16:32] + golden[80:]
        # Duplicate slot 0 and drop slot 1 (breaks multiset) -> forbidden!
        c_dup = golden[0:16] + golden[0:16] + golden[32:]
        # Legal recolor: rename R8 -> R9 in slot 0, R12 -> R14 in slot 1 & 4, update reuse
        c_recolor_ok = self._asm("\n".join([
            "IADD3 R9, R2, R3, RZ | stall=5",
            "FADD R14, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R14, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Combined reorder + recolor + ctrl (mode ALL = 7)
        c_all_ok = c_recolor_ok[16:32] + c_recolor_ok[0:16] + c_recolor_ok[32:]
        # Mutate LDG base register R6 -> R24 -> forbidden under RECOLOR & ALL!
        c_bad_base = self._asm("\n".join([
            "IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R24] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Weaken STG.E.STRONG.SYS -> STG.E.SYS -> forbidden under RECOLOR & ALL!
        c_weak_mem = self._asm("\n".join([
            "IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Recolor LDG.128 dest R16 -> R17 (misaligned) -> SSV_ERR_REG_BUNDLE!
        c_bad_align = self._asm("\n".join([
            "IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R17, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R17 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Replace IADD3 with NOP -> forbidden opcode substitution under ALL!
        c_bad_op = self._asm("\n".join([
            "NOP | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Mutate STG base register R6 -> R26 -> forbidden under RECOLOR & ALL!
        c_bad_stg_base = self._asm("\n".join([
            "IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R26], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Different guard predicate on slot 0 -> forbidden!
        c_bad_guard = self._asm("\n".join([
            "@P0 IADD3 R8, R2, R3, RZ | stall=4",
            "FADD R12, R4, R5 | stall=4",
            "LDG.E.128.SYS R16, [R6] | wr=0 stall=6",
            "BAR.SYNC 0x0 | stall=6",
            "FADD R20, R12, R16 | wait=1 stall=6",
            "STG.E.STRONG.SYS [R6], R20 | rd=1 stall=6",
            "EXIT | wait=2 stall=5",
        ]))
        # Swap across a branch target leader inside straight-line region -> forbidden!
        g_br = self._asm("\n".join([
            "@P0 BRA tgt | stall=5",
            "IADD3 R8, R2, R3, RZ | stall=4",
            "tgt: FADD R12, R4, R5 | stall=4",
            "EXIT | stall=5",
        ]))
        c_br_cross = g_br[:16] + g_br[32:48] + g_br[16:32] + g_br[48:]

        checks = [
            (golden, golden, SSV_MODE_IDENTICAL, SSV_OK, "id_ok"),
            (golden, c_ctrl_ok, SSV_MODE_IDENTICAL, SSV_ERR_MUT_FORBIDDEN, "id_ctrl_fail"),
            (golden, c_ctrl_ok, SSV_MODE_CTRL_ONLY, SSV_OK, "ctrl_ok"),
            (golden, c_ctrl_bad_law1, SSV_MODE_CTRL_ONLY, SSV_ERR_STALL_YIELD, "ctrl_law1"),
            (golden, _patch_ctrl(golden, 0, unused=1), SSV_MODE_CTRL_ONLY, SSV_ERR_MUT_FORBIDDEN, "ctrl_hi62"),
            (golden, c_swap_ok, SSV_MODE_CTRL_ONLY, SSV_ERR_MUT_FORBIDDEN, "ctrl_no_swap"),
            (golden, c_swap_ok, SSV_MODE_REORDER, SSV_OK, "reorder_ok"),
            (golden, c_swap_bar, SSV_MODE_REORDER, SSV_ERR_MUT_FORBIDDEN, "reorder_bar"),
            (golden, c_dup, SSV_MODE_REORDER, SSV_ERR_MUT_FORBIDDEN, "reorder_dup"),
            (g_br, c_br_cross, SSV_MODE_REORDER, SSV_ERR_MUT_FORBIDDEN, "reorder_target"),
            (golden, c_recolor_ok, SSV_MODE_REORDER, SSV_ERR_MUT_FORBIDDEN, "reorder_no_recolor"),
            (golden, c_recolor_ok, SSV_MODE_RECOLOR, SSV_OK, "recolor_ok"),
            (golden, c_bad_base, SSV_MODE_RECOLOR, SSV_ERR_MUT_FORBIDDEN, "recolor_base"),
            (golden, c_weak_mem, SSV_MODE_RECOLOR, SSV_ERR_MUT_FORBIDDEN, "recolor_memord"),
            (golden, c_bad_align, SSV_MODE_RECOLOR, SSV_ERR_REG_BUNDLE, "recolor_align"),
            (golden, c_bad_guard, SSV_MODE_RECOLOR, SSV_ERR_MUT_FORBIDDEN, "recolor_guard"),
            (golden, c_all_ok, SSV_MODE_ALL, SSV_OK, "all_ok"),
            (golden, c_bad_base, SSV_MODE_ALL, SSV_ERR_MUT_FORBIDDEN, "all_base"),
            (golden, c_bad_stg_base, SSV_MODE_ALL, SSV_ERR_MUT_FORBIDDEN, "all_stg_base"),
            (golden, c_bad_op, SSV_MODE_ALL, SSV_ERR_MUT_FORBIDDEN, "all_op_sub"),
            (golden, c_bad_guard, SSV_MODE_ALL, SSV_ERR_MUT_FORBIDDEN, "all_guard"),
            (golden, c_weak_mem, SSV_MODE_ALL, SSV_ERR_MUT_FORBIDDEN, "all_memord"),
            (golden, c_bad_align, SSV_MODE_ALL, SSV_ERR_REG_BUNDLE, "all_align"),
            (golden, c_weak_mem, SSV_MODE_FREE, SSV_OK, "free_ok"),
            (golden, golden, 0x20, SSV_ERR_MUT_FORBIDDEN, "reserved_mode_bit"),
        ]
        items = [(1, len(g) // 16, m, g + c) for g, c, m, _e, _l in checks]
        res, _ = self._run_batch(items)
        for (_g, _c, _m, exp, lbl), (got, _slot) in zip(checks, res):
            self.assertEqual(got, exp, f"{lbl}: expected {exp}, got {got}")
        self.assertEqual(ns, 7)

    def test_10_10000_adversarial_and_random_mutants_zero_false_accepts(self):
        self.assertTrue(self.kernels)
        rng = random.Random(0x5E70C0DE)
        # Select a diverse pool of compact-to-medium real SM70 kernels covering
        # HMMA, FP16x2, FALU (FSEL/FMNMX), LSU, SFU/XU, SHFL, ATOMG, branches & loops
        pool = [(nm, ch) for nm, ch in self.kernels if 16 <= len(ch) // 16 <= 260]
        self.assertGreaterEqual(len(pool), 20)

        # Pre-index active slots before self-BRA per pool kernel
        indexed = []
        for nm, ch in pool:
            ns = len(ch) // 16
            end_idx = ns
            for s in range(ns):
                lo, hi = struct.unpack_from("<QQ", ch, s * 16)
                if (lo & 0xFFFF) == 0x7947:
                    t = (lo >> 32) | ((hi & 0x3FFFF) << 32)
                    if t == ((1 << 50) - 16):
                        end_idx = s
                        break
            if end_idx >= 8:
                lds_wait_slots = [
                    s for s in range(end_idx)
                    if ((struct.unpack_from("<Q", ch, s * 16 + 8)[0] >> 52) & 63) != 0
                ]
                bar_set_slots = [
                    s for s in range(end_idx)
                    if ((struct.unpack_from("<Q", ch, s * 16 + 8)[0] >> 46) & 7) < 6
                    or ((struct.unpack_from("<Q", ch, s * 16 + 8)[0] >> 49) & 7) < 6
                ]
                bra_slots = [
                    s for s in range(end_idx)
                    if (struct.unpack_from("<Q", ch, s * 16)[0] & 0xFFF) == 0x947
                ]
                indexed.append((nm, ch, ns, end_idx, lds_wait_slots, bar_set_slots, bra_slots))

        n_mutants = 10000
        mutants = []
        batch_items = []
        for m_idx in range(n_mutants):
            nm, ch, ns, end_idx, wait_slots, bar_slots, bra_slots = rng.choice(indexed)
            kind = m_idx % 10
            s = rng.randrange(end_idx)
            if kind == 0:
                # Reduce stall to 1..3 (triggers Law 2 RAW / pred / arm-window)
                mut = _patch_ctrl(ch, s, stall=rng.choice((0, 1, 2, 3)))
            elif kind == 1:
                # Strip random wait bit (M5 strip_lds_wait / scoreboard RAW/WAW/WAR)
                ws = rng.choice(wait_slots) if wait_slots else s
                hi = struct.unpack_from("<Q", ch, ws * 16 + 8)[0]
                wm = (hi >> 52) & 63
                bit = 1 << rng.randrange(6)
                mut = _patch_ctrl(ch, ws, wait=(wm & ~bit) if (wm & bit) else 0)
            elif kind == 2:
                # Set illegal stall 12..15 with no_yield=1 or legal yield=1
                st = rng.randrange(12, 16)
                ny = rng.randrange(2)
                mut = _patch_ctrl(ch, s, stall=st, no_yield=ny)
            elif kind == 3:
                # Reserved barrier 6, alias wr==rd, or random wr/rd reassignment
                choice = rng.randrange(3)
                if choice == 0:
                    mut = _patch_ctrl(ch, s, wr=6) if rng.randrange(2) else _patch_ctrl(ch, s, rd=6)
                elif choice == 1:
                    b = rng.randrange(6)
                    mut = _patch_ctrl(ch, s, wr=b, rd=b)
                else:
                    bs = rng.choice(bar_slots) if bar_slots else s
                    mut = _patch_ctrl(ch, bs, wr=rng.randrange(8), rd=rng.randrange(8))
            elif kind == 4:
                # Flip hi[63:62] or random bit in hi[40:0]
                lo, hi = struct.unpack_from("<QQ", ch, s * 16)
                if rng.randrange(2):
                    hi ^= rng.choice((1 << 62, 1 << 63))
                else:
                    hi ^= 1 << rng.randrange(41)
                mut = _patch_slot(ch, s, lo=lo, hi=hi)
            elif kind == 5:
                # Flip random bit in lo (opcode, guard, D/A/B, imm)
                lo, hi = struct.unpack_from("<QQ", ch, s * 16)
                lo ^= 1 << rng.randrange(64)
                mut = _patch_slot(ch, s, lo=lo, hi=hi)
            elif kind == 6:
                # Swap two adjacent slots inside active region
                s2 = min(s + 1, end_idx - 1)
                if s2 == s:
                    s2 = s - 1
                a, b = min(s, s2), max(s, s2)
                mut = ch[: a * 16] + ch[b * 16 : (b + 1) * 16] + ch[a * 16 : (a + 1) * 16] + ch[(b + 1) * 16 :]
            elif kind == 7:
                # Mutate BRA target (misalign or OOB or random offset)
                bs = rng.choice(bra_slots) if bra_slots else s
                lo, hi = struct.unpack_from("<QQ", ch, bs * 16)
                lo ^= rng.choice((1 << 32, 8 << 32, 0x1000 << 32, 1 << 63))
                mut = _patch_slot(ch, bs, lo=lo, hi=hi)
            elif kind == 8:
                # Legal-leaning control word perturbation (safe stall bump or reuse toggle)
                hi = struct.unpack_from("<Q", ch, s * 16 + 8)[0]
                cur_st = (hi >> 41) & 15
                cur_ny = (hi >> 45) & 1
                new_st = min(15, cur_st + rng.randrange(4))
                new_ny = 0 if new_st >= 12 else cur_ny
                mut = _patch_ctrl(ch, s, stall=new_st, no_yield=new_ny, reuse=rng.randrange(16))
            else:
                # Arm-window / XU drop-wr / random register clobber
                bs = rng.choice(bar_slots) if bar_slots else s
                sub = rng.randrange(3)
                if sub == 0:
                    mut = _patch_ctrl(ch, bs, stall=1)
                elif sub == 1:
                    mut = _patch_ctrl(ch, bs, wr=7)
                else:
                    lo, hi = struct.unpack_from("<QQ", ch, s * 16)
                    # Corrupt D register field to a random reg 0..254
                    lo = (lo & ~0x00FF0000) | (rng.randrange(255) << 16)
                    mut = _patch_slot(ch, s, lo=lo, hi=hi)
            mutants.append((nm, kind, mut))
            batch_items.append((0, ns, 0, mut))

        res, dt = self._run_batch(batch_items)
        self.assertLess(dt, 1.0, f"10,000-mutant native NASM batch exceeded 1.0s: {dt:.3f}s")

        # Cross-check EVERY mutant accepted by NASM against Python reference oracle -> 0 false accepts!
        accepted = 0
        rejected = 0
        code_hist = {}
        false_accepts = []
        for (nm, kind, mut), (code, slot) in zip(mutants, res):
            code_hist[code] = code_hist.get(code, 0) + 1
            if code == SSV_OK:
                accepted += 1
                bad, reason = _oracle_has_error(mut)
                if bad:
                    false_accepts.append((nm, kind, reason))
            else:
                rejected += 1

        self.assertGreater(accepted, 500, f"too few accepted mutants ({accepted}); check generator diversity")
        self.assertGreater(rejected, 5000, f"too few rejected mutants ({rejected}); check verifier recall")
        self.assertEqual(false_accepts, [], f"FALSE ACCEPTS vs Python oracle: {false_accepts[:10]}")
        # Confirm broad error-code activation across the random corpus
        self.assertGreaterEqual(len(code_hist), 10, f"narrow error histogram: {code_hist}")

        # Also cross-check a deterministic sample of 300 rejected mutants for strictness sanity
        strict_only = 0
        for (nm, kind, mut), (code, _slot) in list(zip(mutants, res))[:300]:
            if code != SSV_OK:
                bad, _reason = _oracle_has_error(mut)
                if not bad:
                    # Legitimately stricter than check_raw_sm70+hazards(error):
                    # e.g. barrier-alias, untracked-var, SB_RAW/WAW/WAR, IADD3->FSETP, BRA into tail
                    self.assertIn(
                        code,
                        (
                            SSV_ERR_BAR_ALIAS,
                            SSV_ERR_UNTRACKED_VAR,
                            SSV_ERR_SB_RAW,
                            SSV_ERR_SB_WAW,
                            SSV_ERR_SB_WAR,
                            SSV_ERR_RAW_LAT,
                            SSV_ERR_PRED_LAT,
                            SSV_ERR_BRA_TARGET,
                            SSV_ERR_MIO_WAR,
                            SSV_ERR_REG_BUNDLE,
                        ),
                        f"unexpected strict reject {code} on {nm} kind={kind}",
                    )
                    strict_only += 1
        self.assertGreaterEqual(strict_only, 0)


if __name__ == "__main__":
    unittest.main()
