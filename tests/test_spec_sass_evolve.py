# SPDX-License-Identifier: MIT
"""CPU-only contract, math & NASM -Werror static verification for spec_sass_evolve.inc."""
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
INC = (
    HERE / "spec_sass_evolve.inc"
    if (HERE / "spec_sass_evolve.inc").is_file()
    else HERE.parent / "engine" / "qwen38" / "spec_sass_evolve.inc"
)


def _strip_comment(line: str) -> str:
    in_str = False
    quote = ""
    for i, ch in enumerate(line):
        if in_str:
            if ch == quote:
                in_str = False
        elif ch in ('"', "'"):
            in_str = True
            quote = ch
        elif ch == ";":
            return line[:i]
    return line


def _extract_fn_body(text: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}:\s*$", text, re.M)
    if not m:
        raise AssertionError(f"missing function label {name}:")
    rest = text[m.end() :]
    nxt = re.search(r"^[A-Za-z_][A-Za-z0-9_]*:\s*$", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def _parse_int_define(text: str, name: str) -> int:
    m = re.search(rf"^\s*%define\s+{re.escape(name)}\s+(0x[0-9A-Fa-f]+|-?\d+)\b", text, re.M)
    if not m:
        raise AssertionError(f"missing integer %define {name}")
    return int(m.group(1), 0)


class TestSpecSassEvolveContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = INC.read_bytes()
        cls.text = cls.raw.decode("utf-8")
        cls.lines = cls.text.splitlines()

    def test_01_spdx_lf_guard_and_hygiene(self):
        self.assertTrue(
            self.lines[0].strip() == "; SPDX-License-Identifier: MIT",
            "line 1 must carry SPDX-License-Identifier: MIT",
        )
        self.assertNotIn(b"\r\n", self.raw, "CRLF line endings forbidden; require pure LF")
        self.assertRegex(self.text, re.compile(r"^%ifndef\s+SPEC_SASS_EVOLVE_INC\b", re.M))
        self.assertIn("%ifndef SPEC_SASS_EVOLVE_INC", self.text)
        self.assertIn("%define SPEC_SASS_EVOLVE_INC", self.text)
        self.assertRegex(self.text, re.compile(r"^%endif\s*;\s*SPEC_SASS_EVOLVE_INC", re.M))

        # Zero internal plan labels (P-R A..F), zero private IPs, zero local paths
        self.assertIsNone(re.search(r"\bP" + r"R\s+[A-F]\b", self.text))
        self.assertIsNone(re.search(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b", self.text))
        self.assertIsNone(re.search(r"/(?:home|mnt)/[A-Za-z0-9_.-]+", self.text))
        self.assertIsNone(re.search(r"[A-Za-z]:[/\\]Users[/\\]", self.text))
        self.assertIsNone(re.search(r"\bR" + r"ound\s+\d+\b", self.text))

        # Zero libc / CUDA / libm externs
        for line in self.lines:
            code = _strip_comment(line).strip()
            self.assertIsNone(
                re.match(r"^extern\b.*\b(printf|malloc|free|pthread_|exp|libcuda|cuModule)", code),
                f"forbidden extern in: {line}",
            )

        # Zero double "0x" prefix before sys_print_hex64
        for idx, line in enumerate(self.lines):
            if "call" in line and "sys_print_hex64" in _strip_comment(line):
                window = "\n".join(self.lines[max(0, idx - 6) : idx])
                m = re.findall(r"\[rel\s+(msg_sse_[a-zA-Z0-9_]+)\]", window)
                if m:
                    lbl = m[-1]
                    dm = re.search(rf"^{re.escape(lbl)}:\s*db\s+\"([^\"]*)\"", self.text, re.M)
                    if dm:
                        self.assertFalse(
                            dm.group(1).endswith(("0x", "0X")),
                            f"{lbl} ends with 0x before sys_print_hex64 (double prefix bug)",
                        )

    def test_02_nasm_werror_and_symbol_hygiene(self):
        cur_sec = ""
        regs = (
            r"r(?:ax|bx|cx|dx|si|di|bp|sp|[89]|1[0-5])|"
            r"e(?:ax|bx|cx|dx|si|di|bp|sp)|"
            r"r(?:[89]|1[0-5])d"
        )
        bad_rel_rx = re.compile(rf"\[rel\s+[^\]]*[+\-]\s*(?:{regs})\b")
        nonlocal_defs = {}
        globals_decl = []

        for lineno, line in enumerate(self.lines, 1):
            code = _strip_comment(line).strip()
            if not code:
                continue
            sm = re.match(r"^section\s+(\.[A-Za-z0-9_]+)", code)
            if sm:
                cur_sec = sm.group(1)
                continue

            # Rule: NEVER [rel sym + reg*scale]
            self.assertIsNone(
                bad_rel_rx.search(code),
                f"line {lineno}: illegal RIP-relative + register indexing: {code}",
            )

            # Rule: ALWAYS alignb (never bare align) inside section .bss
            if cur_sec == ".bss":
                self.assertIsNone(
                    re.match(r"^align\s+\d+", code),
                    f"line {lineno}: bare align inside .bss (must use alignb): {code}",
                )

            # Rule: every %define SYS_* must be guarded by %ifndef SYS_*
            dm = re.match(r"^%define\s+(SYS_[A-Za-z0-9_]+)\s+", code)
            if dm:
                sym = dm.group(1)
                prev = _strip_comment(self.lines[lineno - 2]).strip() if lineno >= 2 else ""
                self.assertEqual(
                    prev,
                    f"%ifndef {sym}",
                    f"line {lineno}: unguarded syscall macro %define {sym}",
                )

            # Rule: no duplicate non-local labels
            lm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", code)
            if lm:
                lbl = lm.group(1)
                self.assertNotIn(lbl, nonlocal_defs, f"duplicate label {lbl} at line {lineno}")
                nonlocal_defs[lbl] = lineno

            # Collect global declarations
            gm = re.match(r"^global\s+(.+)$", code)
            if gm:
                for tok in gm.group(1).split(","):
                    sym = tok.strip()
                    if sym:
                        globals_decl.append(sym)

        # Every declared global must be defined and obey sse_/g_sse_/g_spec_sass_ prefix
        for sym in globals_decl:
            self.assertIn(sym, nonlocal_defs, f"global symbol {sym} never defined")
            self.assertTrue(
                sym.startswith(("sse_", "g_sse_", "g_spec_sass_")),
                f"unexpected unprefixed global symbol: {sym}",
            )

    def test_03_config_defaults_and_thermal_caps(self):
        required_globals = [
            "g_spec_sass_enabled",
            "g_spec_sass_tune_path",
            "g_spec_sass_fault_step",
            "g_spec_sass_min_gain_bps",
            "g_spec_sass_duty_pct",
            "g_spec_sass_strict_sse",
            "g_sse_temp_cap_gpu0",
            "g_sse_temp_cap_gpu1",
            "g_sse_stop",
            "g_sse_running",
            "g_sse_tid",
        ]
        for sym in required_globals:
            self.assertRegex(
                self.text, re.compile(rf"^global\b.*\b{re.escape(sym)}\b", re.M), f"missing global {sym}"
            )
            self.assertRegex(
                self.text, re.compile(rf"^{re.escape(sym)}:", re.M), f"missing definition {sym}"
            )

        # Exact defaults: fault_step=-1, min_gain=50, duty=50 (10..100), gpu0_cap=58 C, gpu1_cap=68 C
        self.assertRegex(self.text, re.compile(r"^g_spec_sass_fault_step:\s*dd\s+-1\b", re.M))
        self.assertEqual(_parse_int_define(self.text, "SSE_DEFAULT_MIN_GAIN"), 50)
        self.assertEqual(_parse_int_define(self.text, "SSE_DEFAULT_DUTY_PCT"), 50)
        self.assertEqual(_parse_int_define(self.text, "SSE_DUTY_MIN"), 10)
        self.assertEqual(_parse_int_define(self.text, "SSE_DUTY_MAX"), 100)
        self.assertEqual(_parse_int_define(self.text, "SSE_TEMP_CAP_GPU0_DEF"), 58)
        self.assertEqual(_parse_int_define(self.text, "SSE_TEMP_CAP_GPU1_DEF"), 68)
        self.assertEqual(_parse_int_define(self.text, "SSE_THERM_SLEEP_NS"), 250_000_000)
        # Non-overlapping staging slices matching spec_sass_judge.inc
        self.assertEqual(_parse_int_define(self.text, "SSE_STAGE_X_OFF"), 0x000000)
        self.assertEqual(_parse_int_define(self.text, "SSE_STAGE_YCAND_OFF"), 0x100000)
        self.assertEqual(_parse_int_define(self.text, "SSE_STAGE_YGOLD_OFF"), 0x200000)
        self.assertEqual(_parse_int_define(self.text, "SSE_STAGE_AUX_OFF"), 0x300000)

        # Clean /sys/class/hwmon reader without unverified NVRM thermal ioctl
        self.assertIn('"/sys/class/hwmon/hwmon"', self.text)
        self.assertIn('"/temp1_input"', self.text)
        self.assertIn('"nvidia"', self.text)
        self.assertNotIn("IOCTL_NV_RM_CONTROL", self.text)
        self.assertIn("g_sse_thermal_paused", _extract_fn_body(self.text, "sse_thermal_guard"))

    def test_04_spsc_ring_64b_padding_and_barriers(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_RING_CAP"), 4)
        self.assertEqual(_parse_int_define(self.text, "SSE_RING_HDR_BYTES"), 128)
        self.assertRegex(
            self.text,
            r"alignb\s+64\s*\ng_sse_ring_head:\s*resq\s+1[^\n]*\n\s*resb\s+56\b",
        )
        self.assertRegex(
            self.text,
            r"alignb\s+64\s*\ng_sse_ring_tail:\s*resq\s+1[^\n]*\n\s*resb\s+56\b",
        )
        push_body = _extract_fn_body(self.text, "sse_ring_push")
        sfence_pos = push_body.find("sfence")
        pub_pos = push_body.find("mov     [rel g_sse_ring_head]")
        self.assertGreater(sfence_pos, 0, "sse_ring_push missing sfence")
        self.assertGreater(pub_pos, sfence_pos, "sfence must precede publishing g_sse_ring_head")

        pop_body = _extract_fn_body(self.text, "sse_ring_pop")
        rd_pos = pop_body.find("[rel g_sse_ring_head]")
        lfence_pos = pop_body.find("lfence")
        self.assertGreater(rd_pos, 0, "sse_ring_pop missing g_sse_ring_head load")
        self.assertGreater(lfence_pos, rd_pos, "lfence must follow reading g_sse_ring_head")

    def test_05_ridge_16_features_and_sse2_surrogate(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_N_FEAT"), 16)
        self.assertEqual(_parse_int_define(self.text, "SSE_RIDGE_MIN_OBS"), 24)
        for fn in (
            "sse_extract_features",
            "sse_ridge_reset",
            "sse_ridge_update",
            "sse_ridge_solve",
            "sse_ridge_predict",
        ):
            self.assertRegex(self.text, re.compile(rf"^global\b.*\b{fn}\b", re.M))
            _extract_fn_body(self.text, fn)

        feat_body = _extract_fn_body(self.text, "sse_extract_features")
        self.assertIn("[rcx + 0], xmm0", feat_body)
        for k in range(1, 16):
            self.assertIn(f"[r15 + {k}*8], xmm0", feat_body, f"missing feature f[{k}] write")
        # Baseline SSE2 only: no AVX ymm/v*sd, no hardware popcnt instruction in code
        code_only = "\n".join(_strip_comment(ln) for ln in self.lines)
        self.assertIsNone(re.search(r"\b(?:ymm\d+|vaddsd|vmulsd|vdivsd|popcnt)\b", code_only))
        # 16-byte aligned absolute-value mask for andpd
        self.assertRegex(
            self.text,
            r"align\s+16\s*\nsse_abs_mask_f64:\s*dq\s+0x7FFFFFFFFFFFFFFF\s*,\s*0x7FFFFFFFFFFFFFFF",
        )
        # Ridge solver adds lambda = 1.0 and guards near-singular pivots
        solve_body = _extract_fn_body(self.text, "sse_ridge_solve")
        self.assertIn("sse_f64_one", solve_body)
        self.assertIn("sse_f64_eps_piv", solve_body)

    def test_06_parallel_tempering_lazy_mmap_and_pade_exp(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_N_REPLICAS"), 16)
        self.assertEqual(_parse_int_define(self.text, "SSE_N_PROPOSALS"), 8)
        self.assertIn("(256 * 1024)", self.text)
        self.assertIn("(SSE_N_REPLICAS * SSW_SLOT_BYTES)", self.text)

        # Ensure 1 MiB replica arena is NOT statically allocated in .bss
        bss_m = re.search(r"^section\s+\.bss\b(.*?)^section\s+\.", self.text, re.S | re.M)
        self.assertIsNotNone(bss_m)
        self.assertNotIn("SSE_REPLICA_ARENA_BYTES", bss_m.group(1))
        self.assertIn("SSE_REPLICA_ARENA_BYTES", _extract_fn_body(self.text, "sse_arena_alloc"))

        # Verify exact 16-replica geometric inverse-temperature ladder
        tbl_m = re.search(r"^sse_pt_beta_table:\s*\n((?:\s*dq\s+0x[0-9A-Fa-f]+.*\n){16})", self.text, re.M)
        self.assertIsNotNone(tbl_m, "missing 16-entry sse_pt_beta_table")
        hexes = re.findall(r"0x[0-9A-Fa-f]{16}", tbl_m.group(1))
        self.assertEqual(len(hexes), 16)
        betas = [struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0] for h in hexes]
        self.assertAlmostEqual(betas[0], 4.0, places=12)
        self.assertAlmostEqual(betas[-1], 0.02, places=12)
        ratios = [betas[i + 1] / betas[i] for i in range(15)]
        for r in ratios:
            self.assertLess(r, 1.0)
            self.assertAlmostEqual(r, ratios[0], places=10)

        # Verify [3/3] Pade rational exp(x) math model accuracy (< 1e-8 rel err)
        ln2 = math.log(2.0)
        for x in [-700.0, -50.0, -5.0, -0.34, 0.0, 0.25, 3.5, 100.0, 700.0]:
            k = int(x / ln2 + (0.5 if x >= 0 else -0.5))
            r = x - k * ln2
            even = 120.0 + 12.0 * r * r
            odd = 60.0 * r + r * r * r
            approx = ((even + odd) / (even - odd)) * math.ldexp(1.0, k)
            ref = math.exp(x)
            self.assertLess(abs(approx - ref) / ref, 1e-8, f"exp({x}) rel err too large")

        # Proposal selector wires mutator -> legality -> sha256 -> ban -> features -> ridge
        prop_body = _extract_fn_body(self.text, "sse_pt_select_proposal")
        for sym in (
            "ssm_mutate_candidate",
            "ssv_verify_pair",
            "SSV_MODE_ALL",
            "vis_sha256",
            "ssj_ban_contains",
            "sse_extract_features",
            "sse_ridge_predict",
        ):
            self.assertIn(sym, prop_body)

    def test_07_abba_6_round_hw_timestamps_and_3x_noise_gate(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_ABBA_WARMUP"), 2)
        self.assertEqual(_parse_int_define(self.text, "SSE_ABBA_ROUNDS"), 6)
        self.assertEqual(_parse_int_define(self.text, "SSE_NOISE_MULT"), 3)
        self.assertEqual(_parse_int_define(self.text, "NVC3C0_SET_REPORT_SEMAPHORE_A"), 0x1B00)
        self.assertEqual(_parse_int_define(self.text, "SSE_NVC3C0_SEM_REL4W"), 0)

        # Thread-safe direct g_gpu1 submission (never touches g_active_gpu)
        sub_body = _extract_fn_body(self.text, "sse_gpu1_submit_compute")
        self.assertIn("g_gpu1", sub_body)
        self.assertNotIn("g_active_gpu", sub_body)
        self.assertNotIn("gpu_set_active", _extract_fn_body(self.text, "sse_worker_entry"))
        # Signed 64-bit insertion index in sse_sort_u64 (avoid 32-bit zero-ext underflow)
        sort_body = _extract_fn_body(self.text, "sse_sort_u64")
        self.assertIn("dec     rdx", sort_body)
        self.assertNotIn("dec     edx", sort_body)

        # 4-word hardware timestamp read at +8 with sys_clock_ns fallback
        t_body = _extract_fn_body(self.text, "sse_launch_gpu1_timed")
        self.assertIn("SSE_CTRL_TS_START_OFF + 8", t_body)
        self.assertIn("SSE_CTRL_TS_END_OFF + 8", t_body)
        self.assertIn("NVC3C0_SET_REPORT_SEMAPHORE_A", t_body)
        self.assertIn("g_sse_ts_fallback_cnt", t_body)

        # Exact ABBA launch & per-pair compare order:
        # [gold(r14), cand(r15), cmp, cand(r15), gold(r14), cmp] x 6 rounds = 12 checks
        ev_body = _extract_fn_body(self.text, "sse_eval_abba")
        abba_m = re.search(r"\.sea_abba_lp:(.*?)jl\s+\.sea_abba_lp", ev_body, re.S)
        self.assertIsNotNone(abba_m)
        abba_body = abba_m.group(1)
        order = re.findall(r"mov\s+rdi,\s*(r1[45])\s*\n\s*call\s+sse_launch_gpu1_timed", abba_body)
        self.assertEqual(order, ["r14", "r15", "r15", "r14"])
        events = []
        for m in re.finditer(
            r"(?:mov\s+rdi,\s*(r1[45])\s*\n\s*call\s+sse_launch_gpu1_timed|call\s+(ssj_gpu1_run_cmp_sync))",
            abba_body,
        ):
            if m.group(1) == "r14":
                events.append("gold")
            elif m.group(1) == "r15":
                events.append("cand")
            else:
                events.append("cmp")
        self.assertEqual(events, ["gold", "cand", "cmp", "cand", "gold", "cmp"])
        self.assertEqual(len(re.findall(r"jnz\s+\.sea_cmp_fail\b", abba_body)), 2)
        self.assertIn(".sea_cmp_fail:", ev_body)
        self.assertIn("ssj_ban_add", ev_body)

        # Strict 3x A/A noise floor gate in sse_should_promote
        promo_body = _extract_fn_body(self.text, "sse_should_promote")
        self.assertIn("g_spec_sass_min_gain_bps", promo_body)
        self.assertIn("SSE_NOISE_MULT", promo_body)

    def test_08_clone_futex_fork_and_live_step_hook(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_CLONE_BASE_FLAGS"), 0x00010F00)
        self.assertEqual(_parse_int_define(self.text, "SSE_CLONE_PARENT_SETTID"), 0x00100000)
        self.assertEqual(_parse_int_define(self.text, "SSE_CLONE_CHILD_CLEARTID"), 0x00200000)
        self.assertIn("SYS_clone", _extract_fn_body(self.text, "sse_start"))
        stop_body = _extract_fn_body(self.text, "sse_stop")
        self.assertIn("SYS_futex", stop_body)
        self.assertIn("SSE_JOIN_MAX_ITERS", stop_body)

        fork_body = _extract_fn_body(self.text, "sse_fork_smoke_gate")
        self.assertIn("SYS_fork", fork_body)
        self.assertIn("SYS_wait4", fork_body)
        self.assertIn("SYS_exit", fork_body)

        hook_body = _extract_fn_body(self.text, "sse_live_step_hook")
        self.assertIn("ssj_poll_verdict", hook_body)
        self.assertIn("g_ssj_fault_flag", hook_body)
        self.assertIn("mg_vault_restore", hook_body)
        self.assertIn("ssm_inject_fault_m5", hook_body)
        self.assertIn("g_mg_vault_ready", hook_body)
        self.assertNotIn("g_mg_ready", self.text, "use real repo symbol g_mg_vault_ready")
        # In champion swap path, mg_vault_save MUST precede ssw_upload_and_swap
        ring_part = hook_body[hook_body.index(".slsh_chk_ring:") :]
        self.assertLess(ring_part.index("mg_vault_save"), ring_part.index("ssw_upload_and_swap"))

    def test_09_spatch_128b_header_spec(self):
        self.assertEqual(_parse_int_define(self.text, "SSE_SPATCH_MAGIC"), 0x54415053)
        self.assertEqual(struct.pack("<I", 0x54415053), b"SPAT")
        self.assertEqual(_parse_int_define(self.text, "SSE_SPATCH_VERSION"), 1)
        self.assertEqual(_parse_int_define(self.text, "SSE_SPATCH_HDR_BYTES"), 128)

        expected_offsets = {
            "SSE_SP_MAGIC": 0,
            "SSE_SP_VERSION": 4,
            "SSE_SP_KID": 8,
            "SSE_SP_N_SLOTS": 12,
            "SSE_SP_GAIN_BPS": 16,
            "SSE_SP_RESERVED": 20,
            "SSE_SP_GOLD_NS": 24,
            "SSE_SP_CAND_NS": 32,
            "SSE_SP_GOLD_SHA256": 40,
            "SSE_SP_CAND_SHA256": 72,
            "SSE_SP_PAD": 104,
        }
        for name, off in expected_offsets.items():
            self.assertEqual(_parse_int_define(self.text, name), off)
        hdr_fmt = "<IIIIiIQQ32s32s24s"
        self.assertEqual(struct.calcsize(hdr_fmt), 128)

        wr_body = _extract_fn_body(self.text, "sse_write_spatch")
        self.assertIn("[rsp + 8]", wr_body)
        self.assertIn("[rsp + 16]", wr_body)
        self.assertIn("vis_sha256", wr_body)
        ld_body = _extract_fn_body(self.text, "sse_load_spatch")
        self.assertIn("SYS_fstat", ld_body)
        self.assertIn("vis_sha256", ld_body)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("nasm") is not None,
        "Linux nasm required for standalone -Werror assembly check",
    )
    def test_10_nasm_werror_standalone_assemble(self):
        stub = f"""bits 64
default rel
%define SSW_MAX_KERNELS 14
%define SSW_SLOT_BYTES 0x10000
%define SSW_QMD_PROG_ADDR_OFF 192
%define SSW_VA49_MASK 0x0001FFFFFFFFFFFF
%define SSWK_HOST_PTR 0
%define SSWK_N_SLOTS 44
%define SSWK_N_QMDS 52
%define SSWK_LOOP_START 56
%define SSWK_LOOP_END 60
%define GPU_ALLOC_SYSMEM 1
%define GPU_ALLOC_CPU 2
%define GPU_ALLOC_LOW_VA 8
%define GPU_ALLOC_WC 16
%define GPFIFO_MASK 0x0ffff
%define USERD_GPPUT 140
%define USERMODE_DOORBELL_OFF 0x90
%define GPU_MMIO_PTR 88
%define NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))
%define NVC3C0_INV_SHADER_CACHES_NO_WFI 0x1698
%define NVC3C0_INV_ALL_CACHES_VAL 0x00001011
%define NVC3C0_INVALIDATE_SKED_CACHES 0x0298
%define NVC3C0_WAIT_FOR_IDLE 0x0110
%define NVC3C0_SEND_PCAS_A 0x02b4
%define NVC3C0_SEND_SIGNALING_PCAS_B 0x02bc
%define NVC3C0_PCAS_INVALIDATE_SCHEDULE 3
%define NVC36F_SEM_ADDR_LO 0x005c
%define NVC36F_SEM_EXEC_REL64 0x01100001
%define NVC36F_NON_STALL_INTR 0x0020
%define QMD_DW4_REL0_EN 0x400
%define QMD_DW4_DEP_LINK 0x6000
%define QMD_DW5_INVALIDATE 0x20000000
%define QMD_DW5_INV_CONST 0x80000000
%define QMD_DW33_CBUF0_INV 0x00040000
%define QMD_DEP0_PTR_OFF 60
%define QMD_REL0_ADDR_LO_OFF 92
%define QMD_REL0_ADDR_HI_OFF 96
%define QMD_REL0_PAYLOAD_OFF 100
%define QMD_REL0_STRUCT_4W 0
extern g_gpu1, g_gpu_poisoned, g_peer_enabled, sass_kernels_start
extern g_mg_vault_ready, g_nvl_vault_slots, g_nvl_vault_full
extern g_ssj_prog_va, g_ssj_stage_va, g_ssj_ctrl_va, g_ssj_fault_flag
extern g_ssj_pending, g_ssj_force_next
extern g_ssj_last_bad_cnt, g_ssj_last_nan_cnt, g_ssj_last_first_idx, g_ssj_last_xor_acc
extern g_dev, g_tp1_scratch_va
extern gpu_set_active, gpu_alloc, gpu_wait_u64, gpu_submit_compute
extern ace_pb_emit_dma_1d_bare, ace_pb_emit_flush_rel_overwrite, ace_submit
extern sys_clock_ns, sys_write_str, sys_print_u64, sys_print_hex64
extern sys_openat_wr, sys_write_all, sys_close, vis_sha256
extern ssw_get_kernel, ssw_qmd_list_ptr, ssw_upload_and_swap
extern ssw_revert_golden, ssw_revert_all_golden
extern ssw_bench_prompt, ssw_run_16_decode, ssw_inflate_stalls_legal
extern q38_engine_reset, q38_forward_batch
extern mg_vault_save, mg_vault_restore, mg_vault_get_slot
extern ssv_verify_pair, ssm_rng_seed, ssm_rng_next, ssm_mutate_candidate, ssm_inject_fault_m5
extern ssj_ban_contains, ssj_ban_add, ssj_poll_verdict, ssj_wait_verdict
extern ssj_should_sample, ssj_submit_shadow_qmd, ssj_gpu1_run_cmp_sync
%include "{INC.name}"
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "stub.asm"
            obj = pathlib.Path(td) / "stub.o"
            src.write_text(stub, encoding="utf-8")
            r = subprocess.run(
                ["nasm", "-Werror", "-f", "elf64", f"-I{INC.parent}", "-o", str(obj), str(src)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, f"nasm -Werror failed:\n{r.stderr}")
            self.assertTrue(obj.is_file() and obj.stat().st_size > 0)

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and shutil.which("nasm") is not None
        and shutil.which("ld") is not None,
        "Linux nasm + ld required for native x86-64 sse_eval_abba regression harness",
    )
    def test_11_abba_per_pair_cmp_fail_fast_regression(self):
        harness = f"""bits 64
default rel
%define SSW_MAX_KERNELS 14
%define SSW_SLOT_BYTES 0x10000
%define SSW_QMD_PROG_ADDR_OFF 192
%define SSW_VA49_MASK 0x0001FFFFFFFFFFFF
%define SSWK_HOST_PTR 0
%define SSWK_N_SLOTS 44
%define SSWK_N_QMDS 52
%define SSWK_LOOP_START 56
%define SSWK_LOOP_END 60
%define GPU_ALLOC_SYSMEM 1
%define GPU_ALLOC_CPU 2
%define GPU_ALLOC_LOW_VA 8
%define GPU_ALLOC_WC 16
%define GPFIFO_MASK 0x0ffff
%define USERD_GPPUT 140
%define USERMODE_DOORBELL_OFF 0x90
%define GPU_MMIO_PTR 88
%define NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))
%define NVC3C0_INV_SHADER_CACHES_NO_WFI 0x1698
%define NVC3C0_INV_ALL_CACHES_VAL 0x00001011
%define NVC3C0_INVALIDATE_SKED_CACHES 0x0298
%define NVC3C0_WAIT_FOR_IDLE 0x0110
%define NVC3C0_SEND_PCAS_A 0x02b4
%define NVC3C0_SEND_SIGNALING_PCAS_B 0x02bc
%define NVC3C0_PCAS_INVALIDATE_SCHEDULE 3
%define NVC36F_SEM_ADDR_LO 0x005c
%define NVC36F_SEM_EXEC_REL64 0x01100001
%define NVC36F_NON_STALL_INTR 0x0020
%define QMD_DW4_REL0_EN 0x400
%define QMD_DW4_DEP_LINK 0x6000
%define QMD_DW5_INVALIDATE 0x20000000
%define QMD_DW5_INV_CONST 0x80000000
%define QMD_DW33_CBUF0_INV 0x00040000
%define QMD_DEP0_PTR_OFF 60
%define QMD_REL0_ADDR_LO_OFF 92
%define QMD_REL0_ADDR_HI_OFF 96
%define QMD_REL0_PAYLOAD_OFF 100
%define QMD_REL0_STRUCT_4W 0

%include "{INC.name}"

section .bss
alignb 256
mock_qmd_slab:      resb 4096
alignb 256
mock_ctrl_slab:     resb 4096
alignb 256
mock_cand_slot:     resb 65536
alignb 256
mock_gpfifo:        resb 0x81000
alignb 64
mock_mmio:          resb 256
alignb 64
mock_src_qmd:       resb 1024
alignb 64
mock_cand_code:     resb 256
alignb 64
mock_sha32:         resb 32
alignb 64
mock_desc:          resb SSE_ED_SIZE
alignb 64
mock_out_res:       resb SSE_AR_SIZE
alignb 64
mock_in_cfg:        resb 8
alignb 64
mock_report:        resb 144

; Dummy external globals required by spec_sass_evolve.inc
alignb 64
g_gpu1:             resb 256
g_gpu_poisoned:     resd 1
g_peer_enabled:     resd 1
g_mg_vault_ready:   resd 1
g_nvl_vault_slots:  resd 1
g_nvl_vault_full:   resd 1
g_ssj_prog_va:      resq 1
g_ssj_stage_va:     resq 1
g_ssj_ctrl_va:      resq 1
g_ssj_fault_flag:   resd 1
g_ssj_pending:      resd 1
g_ssj_force_next:   resd 1
g_ssj_last_bad_cnt: resd 1
g_ssj_last_nan_cnt: resd 1
g_ssj_last_first_idx: resd 1
g_ssj_last_xor_acc: resd 1
g_dev:              resb 256
g_tp1_scratch_va:   resq 1
sass_kernels_start: resb 64

; Mock runtime counters
mock_fail_idx:      resd 1
mock_fail_rc:       resd 1
mock_cmp_calls:     resd 1
mock_gold_launches: resd 1
mock_cand_launches: resd 1
mock_ban_calls:     resd 1
mock_step_mismatch: resd 1
mock_clock:         resq 1
mock_cmp_steps:     resd 16

section .text
global _start
_start:
    ; Read 2-byte config from stdin: [fail_call_1based, fail_rc_i8]
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [rel mock_in_cfg]
    mov     edx, 2
    syscall
    movzx   eax, byte [rel mock_in_cfg + 0]
    mov     [rel mock_fail_idx], eax
    movsx   eax, byte [rel mock_in_cfg + 1]
    mov     [rel mock_fail_rc], eax

    ; Wire mock GPU 1 & evolver control slabs
    lea     rax, [rel mock_gpfifo]
    mov     [rel g_gpu1 + GPU_GPFIFO_VA], rax
    lea     rax, [rel mock_mmio]
    mov     [rel g_gpu1 + GPU_MMIO_PTR], rax
    mov     dword [rel g_gpu1 + GPU_TOKEN_COMP], 1

    mov     dword [rel g_sse_ready], 1
    mov     dword [rel g_gpu_poisoned], 0
    lea     rax, [rel mock_cand_slot]
    mov     [rel g_sse_cand_va], rax
    lea     rax, [rel mock_qmd_slab]
    mov     [rel g_sse_qmd_va], rax
    lea     rax, [rel mock_ctrl_slab]
    mov     [rel g_sse_ctrl_va], rax
    mov     qword [rel g_ssj_stage_va], 0
    mov     qword [rel mock_clock], 100000

    ; Populate SSE_EVAL_DESC
    lea     rbx, [rel mock_desc]
    mov     dword [rbx + SSE_ED_KID], SSW_KID_I3_SWIGLU
    mov     dword [rbx + SSE_ED_N_SLOTS], 4
    mov     qword [rbx + SSE_ED_GOLD_PROG_VA], 0x10000
    lea     rax, [rel mock_src_qmd]
    mov     [rbx + SSE_ED_SRC_QMD], rax
    mov     qword [rbx + SSE_ED_Y_GOLD_VA], 0x200000
    mov     qword [rbx + SSE_ED_Y_CAND_VA], 0x100000
    mov     dword [rbx + SSE_ED_N_U32], 5120
    mov     dword [rbx + SSE_ED_IS_FP16], 0

    ; Call real sse_eval_abba
    mov     rdi, rbx
    lea     rsi, [rel mock_cand_code]
    lea     rdx, [rel mock_sha32]
    lea     rcx, [rel mock_out_res]
    call    sse_eval_abba

    ; Pack 144-byte report to stdout
    lea     r8, [rel mock_report]
    mov     [r8 + 0], eax
    mov     ecx, [rel mock_cmp_calls]
    mov     [r8 + 4], ecx
    mov     ecx, [rel mock_gold_launches]
    mov     [r8 + 8], ecx
    mov     ecx, [rel mock_cand_launches]
    mov     [r8 + 12], ecx
    mov     ecx, [rel mock_ban_calls]
    mov     [r8 + 16], ecx
    mov     ecx, [rel mock_step_mismatch]
    mov     [r8 + 20], ecx
    mov     ecx, [rel g_sse_cur_eval_kid]
    mov     [r8 + 24], ecx
    mov     dword [r8 + 28], 0
    mov     rcx, [rel g_sse_eval_count]
    mov     [r8 + 32], rcx
    mov     rcx, [rel g_sse_reject_ulp]
    mov     [r8 + 40], rcx
    lea     rsi, [rel mock_out_res]
    lea     rdi, [r8 + 48]
    mov     ecx, (SSE_AR_SIZE >> 3)
    rep     movsq
    lea     rsi, [rel mock_cmp_steps]
    lea     rdi, [r8 + 96]
    mov     ecx, 12
    rep     movsd

    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel mock_report]
    mov     edx, 144
    syscall

    mov     eax, SYS_exit
    xor     edi, edi
    syscall

; Mock gpu_wait_u64: inspect submitted QMD slot (gold vs cand) and supply 4W hw timestamps
gpu_wait_u64:
    mov     r8, [rel g_sse_ctrl_va]
    mov     eax, [r8 + SSE_CTRL_PB_OFF + 12*4]  ; qmd_va >> 8 from SEND_PCAS_A
    lea     rcx, [rel mock_qmd_slab]
    shr     rcx, 8
    cmp     eax, ecx
    je      .mw_gold
    lea     rcx, [rel mock_qmd_slab + SSE_QMD_CAND_OFF]
    shr     rcx, 8
    cmp     eax, ecx
    je      .mw_cand
    inc     dword [rel mock_step_mismatch]
    mov     rax, -1
    ret
.mw_gold:
    inc     dword [rel mock_gold_launches]
    mov     qword [r8 + SSE_CTRL_TS_START_OFF + 8], 1000
    mov     qword [r8 + SSE_CTRL_TS_END_OFF + 8], 11000   ; 10000 ns
    xor     eax, eax
    ret
.mw_cand:
    inc     dword [rel mock_cand_launches]
    mov     qword [r8 + SSE_CTRL_TS_START_OFF + 8], 1000
    mov     qword [r8 + SSE_CTRL_TS_END_OFF + 8], 10000   ; 9000 ns (+1000 bps)
    xor     eax, eax
    ret

; Mock ssj_gpu1_run_cmp_sync: verify arguments + equal gold/cand launch counts!
ssj_gpu1_run_cmp_sync:
    cmp     rdi, 0x100000
    jne     .mc_bad
    cmp     rsi, 0x200000
    jne     .mc_bad
    cmp     edx, 5120
    jne     .mc_bad
    test    ecx, ecx
    jnz     .mc_bad
    mov     r8d, [rel mock_gold_launches]
    mov     r9d, [rel mock_cand_launches]
    cmp     r8d, r9d
    jne     .mc_bad
    jmp     .mc_rec
.mc_bad:
    inc     dword [rel mock_step_mismatch]
.mc_rec:
    mov     eax, [rel mock_cmp_calls]
    cmp     eax, 12
    jae     .mc_inc
    lea     r10, [rel mock_cmp_steps]
    mov     r8d, [rel mock_gold_launches]
    mov     [r10 + rax*4], r8d
.mc_inc:
    inc     eax
    mov     [rel mock_cmp_calls], eax
    mov     edx, [rel mock_fail_idx]
    test    edx, edx
    jz      .mc_pass
    cmp     eax, edx
    jne     .mc_pass
    mov     eax, [rel mock_fail_rc]
    ret
.mc_pass:
    xor     eax, eax
    ret

ssj_ban_add:
    inc     dword [rel mock_ban_calls]
    ret

ssj_ban_contains:
    xor     eax, eax
    ret

sys_clock_ns:
    mov     rax, [rel mock_clock]
    add     qword [rel mock_clock], 500
    ret

; Unused stubs required for static link
gpu_set_active:
gpu_alloc:
gpu_submit_compute:
ace_pb_emit_dma_1d_bare:
ace_pb_emit_flush_rel_overwrite:
ace_submit:
sys_write_str:
sys_print_u64:
sys_print_hex64:
sys_openat_wr:
sys_write_all:
sys_close:
vis_sha256:
ssw_get_kernel:
ssw_qmd_list_ptr:
ssw_upload_and_swap:
ssw_revert_golden:
ssw_revert_all_golden:
ssw_bench_prompt:
ssw_run_16_decode:
ssw_inflate_stalls_legal:
q38_engine_reset:
q38_forward_batch:
mg_vault_save:
mg_vault_restore:
mg_vault_get_slot:
ssv_verify_pair:
ssm_rng_seed:
ssm_rng_next:
ssm_mutate_candidate:
ssm_inject_fault_m5:
ssj_poll_verdict:
ssj_wait_verdict:
ssj_should_sample:
ssj_submit_shadow_qmd:
    xor     eax, eax
    ret
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "abba_harness.asm"
            obj = pathlib.Path(td) / "abba_harness.o"
            exe = pathlib.Path(td) / "abba_harness"
            src.write_text(harness, encoding="utf-8")
            r_asm = subprocess.run(
                ["nasm", "-Werror", "-f", "elf64", f"-I{INC.parent}", "-o", str(obj), str(src)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_asm.returncode, 0, f"nasm -Werror failed:\n{r_asm.stderr}")
            r_ld = subprocess.run(
                ["ld", "--oformat=elf64-x86-64", "-s", "-o", str(exe), str(obj)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_ld.returncode, 0, f"ld failed:\n{r_ld.stderr}")

            def run_scenario(fail_idx: int, fail_rc: int):
                payload = struct.pack("<Bb", fail_idx, fail_rc)
                proc = subprocess.run([str(exe)], input=payload, capture_output=True, timeout=10)
                self.assertEqual(proc.returncode, 0, f"harness crashed: {proc.stderr!r}")
                self.assertEqual(len(proc.stdout), 144)
                hdr = struct.unpack("<iIIIIiiIQQ", proc.stdout[:48])
                ar = struct.unpack("<QQiIiIQQ", proc.stdout[48:96])
                steps = struct.unpack("<12I", proc.stdout[96:144])
                return {
                    "rc": hdr[0],
                    "cmp_calls": hdr[1],
                    "gold_launches": hdr[2],
                    "cand_launches": hdr[3],
                    "ban_calls": hdr[4],
                    "step_mismatch": hdr[5],
                    "cur_eval_kid": hdr[6],
                    "eval_count": hdr[8],
                    "reject_ulp": hdr[9],
                    "gold_med_ns": ar[0],
                    "cand_med_ns": ar[1],
                    "gain_bps": ar[2],
                    "aa_noise_bps": ar[3],
                    "cmp_rc": ar[4],
                    "promoted": ar[5],
                    "total_ns": ar[6],
                    "cmp_steps": steps,
                }

            # 1. Clean run: 12 per-pair checks with equal gold/cand step counts at every check
            s_clean = run_scenario(0, 0)
            self.assertEqual(s_clean["rc"], 0)
            self.assertEqual(s_clean["cmp_calls"], 12)
            self.assertEqual(s_clean["gold_launches"], 13)
            self.assertEqual(s_clean["cand_launches"], 13)
            self.assertEqual(s_clean["step_mismatch"], 0)
            self.assertEqual(s_clean["cmp_steps"], tuple(range(2, 14)))
            self.assertEqual(s_clean["cmp_rc"], 0)
            self.assertEqual(s_clean["promoted"], 1)
            self.assertEqual(s_clean["gain_bps"], 1000)
            self.assertEqual(s_clean["aa_noise_bps"], 0)
            self.assertEqual(s_clean["ban_calls"], 0)
            self.assertEqual(s_clean["reject_ulp"], 0)
            self.assertEqual(s_clean["eval_count"], 1)
            self.assertEqual(s_clean["cur_eval_kid"], -1)

            # 2. Regression: nonfinite/mismatch fault on round 0 (A1, B1) (call #1) fails fast
            #    even though later rounds (including round 5 B2) would return clean!
            s_r0 = run_scenario(1, 2)
            self.assertEqual(s_r0["rc"], 0)
            self.assertEqual(s_r0["cmp_calls"], 1)
            self.assertEqual(s_r0["gold_launches"], 2)
            self.assertEqual(s_r0["cand_launches"], 2)
            self.assertEqual(s_r0["step_mismatch"], 0)
            self.assertEqual(s_r0["cmp_steps"][0], 2)
            self.assertEqual(s_r0["cmp_rc"], 2)
            self.assertEqual(s_r0["promoted"], 0)
            self.assertEqual(s_r0["gold_med_ns"], 0)
            self.assertEqual(s_r0["ban_calls"], 1)
            self.assertEqual(s_r0["reject_ulp"], 1)
            self.assertEqual(s_r0["eval_count"], 1)
            self.assertEqual(s_r0["cur_eval_kid"], -1)

            # 3. Mid-run fault on round 3 (B2, A2) (call #8) fails fast before round 4..5
            s_r3 = run_scenario(8, 1)
            self.assertEqual(s_r3["rc"], 0)
            self.assertEqual(s_r3["cmp_calls"], 8)
            self.assertEqual(s_r3["gold_launches"], 9)
            self.assertEqual(s_r3["cand_launches"], 9)
            self.assertEqual(s_r3["step_mismatch"], 0)
            self.assertEqual(s_r3["cmp_steps"][:8], tuple(range(2, 10)))
            self.assertEqual(s_r3["cmp_rc"], 1)
            self.assertEqual(s_r3["promoted"], 0)
            self.assertEqual(s_r3["ban_calls"], 1)
            self.assertEqual(s_r3["reject_ulp"], 1)

            # 4. Negative hardware/timeout cmp error aborts with rc=-1 without banning candidate
            s_err = run_scenario(3, -1)
            self.assertEqual(s_err["rc"], -1)
            self.assertEqual(s_err["cmp_calls"], 3)
            self.assertEqual(s_err["gold_launches"], 4)
            self.assertEqual(s_err["cand_launches"], 4)
            self.assertEqual(s_err["step_mismatch"], 0)
            self.assertEqual(s_err["ban_calls"], 0)
            self.assertEqual(s_err["cur_eval_kid"], -1)


if __name__ == "__main__":
    unittest.main()
