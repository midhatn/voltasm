#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline static-auditor, emu_sm70, and CLI verification suite for --kv-k8v4
(asymmetric K8V4 KV cache: Q8_0_64 keys + centered FP4-E2M1 g=32 values,
832 B/tok/layer/GPU = -23.53% vs Q8_0_64 1,088 B/tok/layer/GPU).

Pure Python stdlib + nasm/objcopy/nm + voltasm toolchain. Zero GPU / zero CUDA.
Covers all 4 tail-only SM70 SASS kernels in engine/kernels/kernels_kv_k8v4_sm70.asm:
  1. k_kv_write_k8v4_sm70              (bit-exact K vs Q8_0_64, bit-exact V vs FP4-NoPE)
  2. k_attn_gate_256_fa2_k8v4_32_sm70  (causal gated FA2 prefill + optional +v_mu)
  3. k_fa_verify_hmma_k8v4_sm70        (T14-Bc32 dense split-K verify + unchanged red)
  4. k_dlsa_sparse_attn_k8v4_sm70      (T14-Bc32 D-LSA sparse decode + bit-exact top_idx)
Plus ./voltasm --help and fail-closed CLI guards (0 B VRAM, rc=1).
"""

from __future__ import annotations

import hashlib
import math
import os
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
KERNELS_DIR = REPO_ROOT / "engine" / "kernels"
KERNEL_ASM = KERNELS_DIR / "kernels_kv_k8v4_sm70.asm"
ALL_KERNELS_OBJ = REPO_ROOT / "build" / "kernels_all_q38.o"
VOLTASM_EXE = REPO_ROOT / "voltasm"

if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70 as emu  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402

BASELINE_PREFIX_BYTES = 1_483_776
BASELINE_PREFIX_SHA256 = "54d1263b43b32330cc8707135a04475fee85d2b7e24ad7aea348f6ff2956557e"
K8V4_RODATA_BYTES = 64_000
K8V4_RODATA_SLOTS = 4_000
K8V4_KERNEL_NAMES = (
    "k_kv_write_k8v4_sm70",
    "k_attn_gate_256_fa2_k8v4_32_sm70",
    "k_fa_verify_hmma_k8v4_sm70",
    "k_dlsa_sparse_attn_k8v4_sm70",
)
MAXR_CAPS = {
    "k_kv_write_k8v4_sm70": 48,
    "k_attn_gate_256_fa2_k8v4_32_sm70": 124,
    "k_fa_verify_hmma_k8v4_sm70": 92,
    "k_dlsa_sparse_attn_k8v4_sm70": 92,
}
L0I_BUDGET_SLOTS = 680

N_QH = 12
N_KH = 2
GQA = 6
HD = 256
CHUNK = 16
ATTN_SCALE = 1.0 / math.sqrt(HD)
ROPE_THETA = 10_000_000.0
INV_FREQ_64 = [math.exp(j * (-2.0 / 64.0) * math.log(ROPE_THETA)) for j in range(32)]
F16_SC_MAX_BITS = 0x7154  # +10912.0h (6 * 10912 = 65472 <= 65504)
F16_INF_BITS = 0x7C00
E2M1_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
CANARY_64 = b"\xEF\xBE\xAD\xDE" * 16  # 64 B guard canary

KVW_BLOCK = (128, 1, 1)
KVW_SMEM = 0x400
FA2_BLOCK = (128, 1, 1)
FA2_SMEM = 0x8000
FAV_BLOCK = (384, 1, 1)
FAV_SMEM = 0xFB00
CU_BLOCK = (192, 1, 1)
CU_SMEM = 0x3200
CS_BLOCK = (128, 1, 1)
CS_SMEM = 0x3500
TK_BLOCK = (512, 1, 1)
TK_SMEM = 0x0A00


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    c = max(-65504.0, min(65504.0, x))
    return struct.unpack("<H", struct.pack("<e", c))[0]


def _f16_to_f32(u: int) -> float:
    return emu.u16_to_f32(u & 0xFFFF)


def _clamp_f16_sc_bits(bits: int) -> int:
    mag = bits & 0x7FFF
    sgn = bits & 0x8000
    if mag > F16_INF_BITS:
        return 0
    if mag > F16_SC_MAX_BITS:
        mag = F16_SC_MAX_BITS
    return sgn | mag


def _pack_fp4_e2m1_g32(vals: list[float]) -> tuple[bytes, int]:
    """Pack 32 floats into 16 OCP FP4-E2M1 bytes + clamped binary16 scale."""
    amax = max((abs(x) for x in vals if not math.isnan(x)), default=0.0)
    sc_f = _f32(amax * _f32(1.0 / 6.0))
    sc_f = max(-65504.0, min(65504.0, sc_f))
    sc_u16 = _f16_bits(sc_f)
    inv_sc = 0.0 if amax == 0.0 else _f32(_f32(1.0 / amax) * 6.0)
    nibbles = []
    for x in vals:
        if math.isnan(x):
            nibbles.append(0)
            continue
        sgn = 8 if (_f32_bits(x) & 0x80000000) else 0
        a = abs(_f32(x * inv_sc))
        q = 0
        if a > 0.25:
            q += 1
        if a >= 0.75:
            q += 1
        if a > 1.25:
            q += 1
        if a >= 1.75:
            q += 1
        if a > 2.5:
            q += 1
        if a >= 3.5:
            q += 1
        if a > 5.0:
            q += 1
        nibbles.append(0 if q == 0 else (q | sgn))
    out = bytes(nibbles[2 * i] | (nibbles[2 * i + 1] << 4) for i in range(16))
    return out, sc_u16


def _dequant_q8_tok(kq_bytes: bytes, ksc_bytes: bytes, n_tok: int) -> list:
    ksc = struct.unpack(f"<{n_tok * N_KH * 4}f", ksc_bytes)
    out = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    for p in range(n_tok):
        for kh in range(N_KH):
            for g in range(4):
                s = ksc[(p * N_KH + kh) * 4 + g]
                if math.isnan(s):
                    s = 0.0
                base = (p * N_KH + kh) * HD + g * 64
                for d in range(64):
                    q = kq_bytes[base + d]
                    if q >= 128:
                        q -= 256
                    out[p][kh][g * 64 + d] = float(q) * float(s)
    return out


def _dequant_v_fp4_tok(vp_bytes: bytes, vsc_bytes: bytes, n_tok: int) -> list:
    vsc = struct.unpack(f"<{n_tok * N_KH * 8}H", vsc_bytes)
    out = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    for p in range(n_tok):
        for kh in range(N_KH):
            for g32 in range(8):
                sc_c = _clamp_f16_sc_bits(vsc[(p * N_KH + kh) * 8 + g32])
                sf = float(_f16_to_f32(sc_c))
                base = (p * N_KH + kh) * 128 + g32 * 16
                for i in range(16):
                    b = vp_bytes[base + i]
                    v_lo = _f16_to_f32(_f16_bits(E2M1_VALS[b & 0xF] * sf))
                    v_hi = _f16_to_f32(_f16_bits(E2M1_VALS[(b >> 4) & 0xF] * sf))
                    out[p][kh][g32 * 32 + 2 * i] = float(v_lo)
                    out[p][kh][g32 * 32 + 2 * i + 1] = float(v_hi)
    return out


def _gen_k8v4_kv(rng: random.Random, n_tok: int, lo: float = -1.5, hi: float = 1.5):
    kq = bytearray()
    ksc: list[float] = []
    vp = bytearray()
    vsc: list[int] = []
    for _ in range(n_tok):
        for _kh in range(N_KH):
            for _g in range(4):
                kv = [_f32(rng.uniform(lo, hi)) for _ in range(64)]
                ks = _f32(max(abs(x) for x in kv) / 127.0)
                ksc.append(ks)
                ik = 0.0 if ks == 0.0 else (1.0 / ks)
                for x in kv:
                    kq.append(max(-127, min(127, int(round(x * ik)))) & 0xFF)
            for _g32 in range(8):
                vv = [_f32(rng.uniform(lo, hi)) for _ in range(32)]
                pb, sb = _pack_fp4_e2m1_g32(vv)
                vp.extend(pb)
                vsc.append(sb)
    kq_b = bytes(kq)
    ksc_b = struct.pack(f"<{len(ksc)}f", *ksc)
    vp_b = bytes(vp)
    vsc_b = struct.pack(f"<{len(vsc)}H", *vsc)
    return (
        kq_b,
        ksc_b,
        vp_b,
        vsc_b,
        _dequant_q8_tok(kq_b, ksc_b, n_tok),
        _dequant_v_fp4_tok(vp_b, vsc_b, n_tok),
    )


def _rope_tables(positions: list[int]) -> tuple[bytes, bytes]:
    cb: list[float] = []
    sb: list[float] = []
    for p in positions:
        for j in range(32):
            ang = float(p) * INV_FREQ_64[j]
            cb.append(_f32(math.cos(ang)))
            sb.append(_f32(math.sin(ang)))
    return struct.pack(f"<{len(cb)}f", *cb), struct.pack(f"<{len(sb)}f", *sb)


def _q_norm_rope(q_raw: list[float], q_norm: list[float], pos: int) -> list[float]:
    ms = sum(x * x for x in q_raw) / float(HD)
    inv_r = 1.0 / math.sqrt(ms + 1e-6)
    q = [q_raw[d] * inv_r * q_norm[d] for d in range(HD)]
    for j in range(32):
        ang = float(pos) * INV_FREQ_64[j]
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = q[j], q[j + 32]
        q[j] = x0 * c - x1 * s
        q[j + 32] = x0 * s + x1 * c
    return q


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _ref_attn_fp64(
    q_row: list[float],
    kdeq: list,
    vdeq: list,
    kh: int,
    positions: list[int],
    mu: list[float] | None = None,
    gate: list[float] | None = None,
) -> list[float]:
    scores = [
        sum(q_row[d] * kdeq[p][kh][d] for d in range(HD)) * ATTN_SCALE
        for p in positions
    ]
    m_val = max(scores)
    ws = [math.exp(s - m_val) for s in scores]
    l_val = sum(ws)
    out = [
        sum(ws[i] * vdeq[positions[i]][kh][d] for i in range(len(positions))) / l_val
        for d in range(HD)
    ]
    if mu is not None:
        out = [out[d] + mu[d] for d in range(HD)]
    if gate is not None:
        out = [out[d] * _sigmoid(gate[d]) for d in range(HD)]
    return out


def _fa2_paired_rev_ctaid(h: int, q_blk: int, batch: int) -> tuple[int, int, int]:
    """Invert paired reverse-causal CTA mapping to find (ctaid.x, ctaid.y, 0) for (h, q_blk)."""
    n_q = (batch + 31) // 32
    g_tot = n_q * N_QH
    target_lin = q_blk * N_QH + h
    rem_tail = max(0, g_tot - 160)
    for g in range(g_tot):
        rev = g_tot - 1 - g
        lin = (rem_tail + g - 80) if (80 <= g < 160) else rev
        if lin == target_lin:
            return (g % N_QH, g // N_QH, 0)
    raise ValueError(f"cannot map h={h} q_blk={q_blk} B={batch}")


def _make_cbuf(payload: bytes) -> emu.ConstantMemory:
    cb = emu.ConstantMemory()
    cb.set_bank(0, bytes(0x160) + payload + bytes(0x1000 - 0x160 - len(payload)))
    return cb


def _elf_rodata_and_syms(path: Path) -> tuple[bytes, dict[str, int]]:
    data = path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr = data[secs[e_shstrndx][4] : secs[e_shstrndx][4] + secs[e_shstrndx][5]]

    def sname(off: int) -> str:
        return shstr[off : shstr.index(0, off)].decode("utf-8")

    rodata = b""
    ro_idx = -1
    symtab = b""
    strtab = b""
    for i, sh in enumerate(secs):
        if sname(sh[0]) == ".rodata":
            rodata = data[sh[4] : sh[4] + sh[5]]
            ro_idx = i
        elif sh[1] == 2:
            symtab = data[sh[4] : sh[4] + sh[5]]
            st = secs[sh[6]]
            strtab = data[st[4] : st[4] + st[5]]
    syms: dict[str, int] = {}
    for off in range(0, len(symtab), 24):
        nm, _inf, _oth, shx, val, _sz = struct.unpack_from("<IBBHQQ", symtab, off)
        if shx == ro_idx and nm:
            syms[strtab[nm : strtab.index(0, nm)].decode("utf-8")] = val
    return rodata, syms


def _slice_sym(raw: bytes, syms: dict[str, int], name: str) -> bytes:
    ks = sorted((addr, s) for s, addr in syms.items() if s.startswith("k_") and "." not in s)
    for idx, (addr, s) in enumerate(ks):
        if s == name:
            end = ks[idx + 1][0] if idx + 1 < len(ks) else len(raw)
            return raw[addr:end]
    raise KeyError(name)


def _check_fp16x2_9c_cfg(chunk: bytes, name: str) -> list[str]:
    """Verify live-silicon law: {HADD2, HMUL2, HFMA2} -> {HADD2, HMUL2, HFMA2, STS, STG} >= 9c."""
    dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name=name)
    insns = []
    pc_to_idx: dict[int, int] = {}
    for ln in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*);", ln)
        if not m:
            continue
        pc = int(m.group(1), 16)
        txt = m.group(2).strip()
        hi = int.from_bytes(chunk[pc + 8 : pc + 16], "little")
        pc_to_idx[pc] = len(insns)
        insns.append((pc, txt, (hi >> 41) & 0xF))
    end_idx = len(insns)
    for i, (pc, txt, _) in enumerate(insns):
        bm = re.match(r"^BRA\s+0x([0-9a-fA-F]+)", txt)
        if bm and int(bm.group(1), 16) == pc:
            end_idx = i
            break
    insns = insns[:end_idx]
    parsed = [check_raw_sm70.parse_rw(t) for _, t, _ in insns]
    succs: dict[int, list[int]] = {}
    for i, (_pc, txt, _) in enumerate(insns):
        op, *_, ops_str = parsed[i]
        is_pred = txt.startswith("@")
        s: list[int] = []
        if op == "EXIT":
            if is_pred and i + 1 < len(insns):
                s.append(i + 1)
        elif op == "BRA":
            bm = re.search(r"0x([0-9a-fA-F]+)", ops_str)
            if bm:
                tpc = int(bm.group(1), 16)
                if tpc in pc_to_idx and pc_to_idx[tpc] < len(insns):
                    s.append(pc_to_idx[tpc])
            if is_pred and i + 1 < len(insns):
                s.append(i + 1)
        elif i + 1 < len(insns):
            s.append(i + 1)
        succs[i] = s

    viols: list[str] = []
    for i, (pc, _txt, st) in enumerate(insns):
        op, wr, *_ = parsed[i]
        if not op.startswith(("HADD2", "HMUL2", "HFMA2")) or not wr:
            continue
        stack = [(nxt, max(st, 1), set(wr)) for nxt in succs[i]]
        seen = set()
        while stack:
            ci, cyc, lr = stack.pop()
            if cyc >= 9 or not lr:
                continue
            key = (ci, cyc, frozenset(lr))
            if key in seen:
                continue
            seen.add(key)
            cpc, ctxt, cst = insns[ci]
            cop, cwr, crr, *_ = parsed[ci]
            if (lr & crr) and cop.startswith(("HADD2", "HMUL2", "HFMA2", "STS", "STG")):
                viols.append(f"{name}: 0x{pc:x}({op}) -> 0x{cpc:x}({cop}) gap={cyc}c < 9c")
            nlr = set(lr)
            if not ctxt.startswith("@"):
                nlr -= cwr
            if cop.startswith("BAR"):
                continue
            for nxt in succs[ci]:
                stack.append((nxt, cyc + max(cst, 1), nlr))
    return sorted(set(viols))


def _scan_bar_stall_lt2(chunk: bytes) -> tuple[list, list]:
    """Binary control-word scan for rd_bar/wr_bar (<6) with stall < 2 before WAIT(1<<bar)."""
    n = len(chunk) // 16
    words = [struct.unpack_from("<QQ", chunk, i * 16) for i in range(n)]
    adj: list[tuple[int, str, int, int]] = []
    cum: list[tuple[int, int, str, int, int]] = []
    for i, (_lo, hi) in enumerate(words):
        stall = (hi >> 41) & 0xF
        wr = (hi >> 46) & 7
        rd = (hi >> 49) & 7
        for kind, bar in (("wr", wr), ("rd", rd)):
            if bar >= 6:
                continue
            bit = 1 << bar
            total = stall
            for j in range(i + 1, min(n, i + 4)):
                _, hj = words[j]
                if ((hj >> 52) & 0x3F) & bit:
                    if j == i + 1 and stall < 2:
                        adj.append((i, kind, bar, stall))
                    if total < 2:
                        cum.append((i, j, kind, bar, total))
                    break
                total += (hj >> 41) & 0xF
                if total >= 2:
                    break
    return adj, cum


@unittest.skipUnless(shutil.which("nasm") is not None, "requires nasm")
class TestKvK8V4Sm70(unittest.TestCase):
    """Static-auditor, emu_sm70, and CLI tests for --kv-k8v4."""

    _td: tempfile.TemporaryDirectory[str]
    sa_obj: Path
    sa_raw: bytes
    sa_syms: dict[str, int]
    all_raw: bytes
    all_syms: dict[str, int]
    all_obj: Path
    _sim_cache: dict[str, bytes]

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="voltasm_k8v4_")
        td = Path(cls._td.name)
        try:
            cls.sa_obj = td / "k8v4_standalone.o"
            subprocess.run(
                [
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{KERNELS_DIR}",
                    "-o", str(cls.sa_obj),
                    str(KERNEL_ASM),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            cls.sa_raw, cls.sa_syms = _elf_rodata_and_syms(cls.sa_obj)

            if ALL_KERNELS_OBJ.is_file():
                cls.all_obj = ALL_KERNELS_OBJ
            else:
                cls.all_obj = td / "kernels_all_q38.o"
                subprocess.run(
                    [
                        "nasm", "-Werror", "-f", "elf64",
                        f"-I{KERNELS_DIR}",
                        "-o", str(cls.all_obj),
                        str(KERNELS_DIR / "kernels_all_q38.asm"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            cls.all_raw, cls.all_syms = _elf_rodata_and_syms(cls.all_obj)
        except Exception:
            cls._td.cleanup()
            raise

        cls.k_kvw_k8v4 = _slice_sym(cls.sa_raw, cls.sa_syms, "k_kv_write_k8v4_sm70")
        cls.k_fa2_k8v4 = _slice_sym(cls.sa_raw, cls.sa_syms, "k_attn_gate_256_fa2_k8v4_32_sm70")
        cls.k_fav_k8v4 = _slice_sym(cls.sa_raw, cls.sa_syms, "k_fa_verify_hmma_k8v4_sm70")
        cls.k_dls_k8v4 = _slice_sym(cls.sa_raw, cls.sa_syms, "k_dlsa_sparse_attn_k8v4_sm70")

        cls.k_kvw_q8 = _slice_sym(cls.all_raw, cls.all_syms, "k_kv_write_q8_0_64_sm70")
        cls.k_kvw_fp4 = _slice_sym(cls.all_raw, cls.all_syms, "k_pr7_kv_pack_fp4_nope_sm70")
        cls.k_red = _slice_sym(cls.all_raw, cls.all_syms, "k_flash_decode_q8_0_64_red_sm70")
        cls.k_dls_upd = _slice_sym(cls.all_raw, cls.all_syms, "k_dlsa_chunk_update_sm70")
        cls.k_dls_scr = _slice_sym(cls.all_raw, cls.all_syms, "k_dlsa_chunk_score_sm70")
        cls.k_dls_topk = _slice_sym(cls.all_raw, cls.all_syms, "k_dlsa_radix_topk_256_sm70")

        cls._sim_cache = {}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _run_ctas(
        self,
        code: bytes,
        ctas: list[tuple[int, int, int]],
        block: tuple[int, int, int],
        cb: emu.ConstantMemory,
        mem: emu.GlobalMemory,
        smem_size: int,
        *,
        max_steps: int = 3_000_000,
        check_bank_conflicts: bool = True,
    ) -> None:
        sim = emu.Sm70Emulator(
            code,
            gmem=mem,
            cbuf=cb,
            smem_size=smem_size,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        for cid in ctas:
            _, st = sim.run_cta(block=block, ctaid=cid)
            if check_bank_conflicts:
                self.assertEqual(st.smem_bank_conflicts, 0, f"SMEM bank conflict at cta={cid}: {st}")
                self.assertLessEqual(st.smem_max_way, 1, f"SMEM max_way>1 at cta={cid}: {st}")

    # ------------------------------------------------------------------
    # 1. Static invariants, bit-identical prefix, Law 5, rd_bar/wr_bar
    # ------------------------------------------------------------------
    def test_01_static_invariants_prefix_tail_and_law5(self) -> None:
        self.assertEqual(len(self.sa_raw), K8V4_RODATA_BYTES)
        self.assertEqual(len(self.sa_raw) // 16, K8V4_RODATA_SLOTS)
        self.assertGreaterEqual(len(self.all_raw), BASELINE_PREFIX_BYTES + K8V4_RODATA_BYTES)
        self.assertGreaterEqual(len(self.all_raw) // 16, 96_736)

        # Prefix 1,483,776 B must remain 100% bit-identical to d5e9b29 (tail-only rule)
        prefix_sha = hashlib.sha256(self.all_raw[:BASELINE_PREFIX_BYTES]).hexdigest()
        self.assertEqual(prefix_sha, BASELINE_PREFIX_SHA256)
        self.assertEqual(
            self.all_raw[BASELINE_PREFIX_BYTES : BASELINE_PREFIX_BYTES + K8V4_RODATA_BYTES],
            self.sa_raw,
        )

        all_k = [s for s in self.all_syms if s.startswith("k_") and "." not in s]
        self.assertGreaterEqual(len(all_k), 183)

        entries = audit_sass_sm70.kernel_entries(self.sa_obj)
        self.assertEqual([n for _, n in entries], list(K8V4_KERNEL_NAMES))
        for off, name in entries:
            self.assertEqual(off % 256, 0, f"{name} not 256B aligned")

        n_k, n_s, n_b, backend = audit_sass_sm70.audit_blob(self.sa_raw, entries, disasm_mode="builtin")
        self.assertEqual((n_k, n_s, n_b, backend), (4, K8V4_RODATA_SLOTS, K8V4_RODATA_BYTES, "builtin"))

        n_chk, hard_errs, mio_war = check_raw_sm70.audit_object(self.sa_obj, disasm_mode="builtin")
        self.assertEqual((n_chk, hard_errs, mio_war), (4, 0, 0))

        img = images.read_image(self.sa_obj)
        reg_re = re.compile(r"\bR(\d+)\b")
        for idx, (off, name) in enumerate(img.entries):
            end = img.entries[idx + 1][0] if idx + 1 < len(img.entries) else len(img.data)
            chunk = img.data[off:end]
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=off), chunk)
            self.assertNotIn("ATOMS", text, f"{name} contains forbidden ATOMS")
            findings = hazards.audit(insns)
            self.assertEqual(findings, [], f"{name} hazard findings: {findings[:5]}")

            max_r = max((int(m) for m in reg_re.findall(text) if int(m) < 255), default=0)
            self.assertLessEqual(max_r, MAXR_CAPS[name], f"{name} MaxR={max_r} > {MAXR_CAPS[name]}")

            # L0I$ Law 5: every backward BRA span <= 680 slots
            max_bwd = 0
            for slot_i in range(len(chunk) // 16):
                lo, hi = struct.unpack_from("<QQ", chunk, slot_i * 16)
                if (lo & 0xFFF) == 0x947:
                    raw_d = ((lo >> 32) & 0xFFFFFFFF) | ((hi & 0x3FFFF) << 32)
                    if raw_d & (1 << 49):
                        raw_d -= 1 << 50
                    if raw_d < 0:
                        max_bwd = max(max_bwd, (-raw_d) // 16)
            self.assertLessEqual(max_bwd, L0I_BUDGET_SLOTS, f"{name} loop span {max_bwd} > {L0I_BUDGET_SLOTS}")

            # Silicon binary rd_bar / wr_bar stall >= 2 before WAIT on same barrier
            adj, cum = _scan_bar_stall_lt2(chunk)
            self.assertEqual(adj, [], f"{name} adjacent rd/wr_bar stall<2 before WAIT: {adj}")
            self.assertEqual(cum, [], f"{name} cumulative rd/wr_bar stall<2 before WAIT: {cum}")

            # Chained FP16x2 >= 9c
            self.assertEqual(_check_fp16x2_9c_cfg(chunk, name), [])

    # ------------------------------------------------------------------
    # 2. k_kv_write_k8v4_sm70: BIT-EXACT K vs Q8_0_64 & V vs FP4-NoPE
    # ------------------------------------------------------------------
    def test_02_kv_write_bit_exact_raw_and_fused_norm_rope(self) -> None:
        rng = random.Random(20261)
        batch, sp, max_seq = 2, 5, 16
        k_in = [_f32(rng.uniform(-4.0, 4.0)) for _ in range(batch * N_KH * HD)]
        v_in = [_f32(rng.uniform(-3.5, 3.5)) for _ in range(batch * N_KH * HD)]
        k_norm = [_f32(rng.uniform(0.5, 2.0)) for _ in range(HD)]
        v_mu = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(N_KH * HD)]
        rcos, rsin = _rope_tables(list(range(max_seq)))

        for use_norm in (False, True):
            for use_mu in (False, True):
                mem = emu.GlobalMemory()
                kin_va, vin_va = 0x100000, 0x110000
                kn_va, rc_va, rs_va, mu_va = 0x120000, 0x130000, 0x140000, 0x150000
                mem.map_region(kin_va, struct.pack(f"<{len(k_in)}f", *k_in), readonly=True)
                mem.map_region(vin_va, struct.pack(f"<{len(v_in)}f", *v_in), readonly=True)
                mem.map_region(kn_va, struct.pack(f"<{HD}f", *k_norm), readonly=True)
                mem.map_region(rc_va, rcos, readonly=True)
                mem.map_region(rs_va, rsin, readonly=True)
                mem.map_region(mu_va, struct.pack(f"<{len(v_mu)}f", *v_mu), readonly=True)

                # K8V4 output buffers (+ trailing 64B canaries)
                k8_kq, k8_ksc, k8_vp, k8_vsc = 0x200000, 0x220000, 0x240000, 0x260000
                mem.map_region(k8_kq, bytes(max_seq * 512) + CANARY_64)
                mem.map_region(k8_ksc, bytes(max_seq * 32) + CANARY_64)
                mem.map_region(k8_vp, bytes(max_seq * 256) + CANARY_64)
                mem.map_region(k8_vsc, bytes(max_seq * 32) + CANARY_64)

                # Reference Q8_0_64 buffers
                q8_kq, q8_ksc, q8_vq, q8_vsc = 0x300000, 0x320000, 0x340000, 0x360000
                mem.map_region(q8_kq, bytes(max_seq * 512))
                mem.map_region(q8_ksc, bytes(max_seq * 32))
                mem.map_region(q8_vq, bytes(max_seq * 512))
                mem.map_region(q8_vsc, bytes(max_seq * 32))

                # Reference FP4-NoPE buffers
                f4_kr, f4_krs, f4_kn, f4_kns, f4_vp, f4_vsc = (
                    0x400000, 0x410000, 0x420000, 0x430000, 0x440000, 0x450000
                )
                for va, sz in (
                    (f4_kr, max_seq * 128), (f4_krs, max_seq * 8),
                    (f4_kn, max_seq * 192), (f4_kns, max_seq * 24),
                    (f4_vp, max_seq * 256), (f4_vsc, max_seq * 32),
                ):
                    mem.map_region(va, bytes(sz))

                kn_arg = kn_va if use_norm else 0
                mu_arg = mu_va if use_mu else 0
                ctas = [(kh, t, 0) for kh in range(N_KH) for t in range(batch)]

                cb_k8v4 = _make_cbuf(struct.pack(
                    "<QQQQQQQQQQIIQ",
                    kin_va, vin_va, k8_kq, k8_ksc, k8_vp, k8_vsc,
                    kn_arg, rc_va, rs_va, 0, sp, batch, mu_arg,
                ))
                self._run_ctas(self.k_kvw_k8v4, ctas, KVW_BLOCK, cb_k8v4, mem, KVW_SMEM)

                cb_q8 = _make_cbuf(struct.pack(
                    "<QQQQQQQQQQII",
                    kin_va, vin_va, q8_kq, q8_ksc, q8_vq, q8_vsc,
                    kn_arg, rc_va, rs_va, 0, sp, batch,
                ))
                self._run_ctas(self.k_kvw_q8, ctas, KVW_BLOCK, cb_q8, mem, KVW_SMEM)

                cb_fp4 = _make_cbuf(struct.pack(
                    "<QQQQQQQQQIIQQQQ",
                    kin_va, vin_va, f4_kr, f4_krs, f4_kn, f4_kns, f4_vp, f4_vsc,
                    0, sp, batch, kn_arg, rc_va, rs_va, mu_arg,
                ))
                self._run_ctas(self.k_kvw_fp4, ctas, (256, 1, 1), cb_fp4, mem, KVW_SMEM)

                self.assertEqual(
                    mem.read_raw(k8_kq, max_seq * 512),
                    mem.read_raw(q8_kq, max_seq * 512),
                    f"K_q8 mismatch norm={use_norm} mu={use_mu}",
                )
                self.assertEqual(
                    mem.read_raw(k8_ksc, max_seq * 32),
                    mem.read_raw(q8_ksc, max_seq * 32),
                    f"K_sc mismatch norm={use_norm} mu={use_mu}",
                )
                self.assertEqual(
                    mem.read_raw(k8_vp, max_seq * 256),
                    mem.read_raw(f4_vp, max_seq * 256),
                    f"V_fp4 mismatch norm={use_norm} mu={use_mu}",
                )
                self.assertEqual(
                    mem.read_raw(k8_vsc, max_seq * 32),
                    mem.read_raw(f4_vsc, max_seq * 32),
                    f"V_sc mismatch norm={use_norm} mu={use_mu}",
                )
                # Guard canaries untouched
                self.assertEqual(mem.read_raw(k8_kq + max_seq * 512, 64), CANARY_64)
                self.assertEqual(mem.read_raw(k8_ksc + max_seq * 32, 64), CANARY_64)
                self.assertEqual(mem.read_raw(k8_vp + max_seq * 256, 64), CANARY_64)
                self.assertEqual(mem.read_raw(k8_vsc + max_seq * 32, 64), CANARY_64)

    # ------------------------------------------------------------------
    # 3. k_kv_write_k8v4_sm70: zeros, neg, >1e5 sat, NaN, 1e-6, B=0/t>=B
    # ------------------------------------------------------------------
    def test_03_kv_write_edge_values_and_early_exit(self) -> None:
        nan_f = float("nan")
        # 8 distinct g32 groups covering all numerical edges on kh=0
        v_kh0 = (
            [0.0] * 32
            + [-0.25 * (i + 1) for i in range(32)]
            + [5.0e5 * (1.0 if i % 2 == 0 else -1.0) for i in range(32)]
            + [nan_f] * 32
            + [nan_f if i % 5 == 0 else _f32((i - 16) * 0.2) for i in range(32)]
            + [1.0e-6 * ((i % 7) - 3) for i in range(32)]
            + [-0.0] * 32
            + [_f32((-1.0) ** i * (i * 0.5)) for i in range(32)]
        )
        k_in = [0.0] * (N_KH * HD)
        v_in = v_kh0 + list(reversed(v_kh0))

        mem = emu.GlobalMemory()
        kin_va, vin_va, st_va = 0x100000, 0x110000, 0x120000
        mem.map_region(kin_va, struct.pack(f"<{len(k_in)}f", *k_in), readonly=True)
        mem.map_region(vin_va, struct.pack(f"<{len(v_in)}f", *v_in), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", 3, 0, 0, 0, 1), readonly=True)

        k8_kq, k8_ksc, k8_vp, k8_vsc = 0x200000, 0x210000, 0x220000, 0x230000
        for va, sz in ((k8_kq, 8 * 512), (k8_ksc, 8 * 32), (k8_vp, 8 * 256), (k8_vsc, 8 * 32)):
            mem.map_region(va, bytes(sz) + CANARY_64)

        f4_kr, f4_krs, f4_kn, f4_kns, f4_vp, f4_vsc = (
            0x300000, 0x310000, 0x320000, 0x330000, 0x340000, 0x350000
        )
        for va, sz in (
            (f4_kr, 8 * 128), (f4_krs, 8 * 8), (f4_kn, 8 * 192),
            (f4_kns, 8 * 24), (f4_vp, 8 * 256), (f4_vsc, 8 * 32),
        ):
            mem.map_region(va, bytes(sz))

        # Use state_va != 0 (start_pos=3, B=1) + run OOB CTA t=1 (must early-exit!)
        cb = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            kin_va, vin_va, k8_kq, k8_ksc, k8_vp, k8_vsc,
            0, 0, 0, st_va, 99, 99, 0,
        ))
        self._run_ctas(self.k_kvw_k8v4, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], KVW_BLOCK, cb, mem, KVW_SMEM)

        cb_fp4 = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQQQQ",
            kin_va, vin_va, f4_kr, f4_krs, f4_kn, f4_kns, f4_vp, f4_vsc,
            st_va, 0, 0, 0, 0, 0, 0,
        ))
        self._run_ctas(self.k_kvw_fp4, [(0, 0, 0), (1, 0, 0)], (256, 1, 1), cb_fp4, mem, KVW_SMEM)

        self.assertEqual(mem.read_raw(k8_vp, 8 * 256), mem.read_raw(f4_vp, 8 * 256))
        self.assertEqual(mem.read_raw(k8_vsc, 8 * 32), mem.read_raw(f4_vsc, 8 * 32))
        # All scales finite binary16 (no NaN / no Inf) and group 0/3/6 all-zero
        scs = struct.unpack("<16H", mem.read_raw(k8_vsc + 3 * 32, 32))
        for s in scs:
            self.assertLess(s & 0x7FFF, F16_INF_BITS, f"non-finite f16 scale {s:#06x}")
        self.assertEqual(scs[0], 0)
        self.assertEqual(scs[2], 0x7BFF)  # saturated to +65504.0h
        self.assertEqual(scs[3], 0)       # all-NaN -> 0
        self.assertEqual(scs[6], 0)       # -0.0 -> 0

        # B=0 early exit leaves destination untouched
        mem2 = emu.GlobalMemory()
        mem2.map_region(k8_vp, b"\xA5" * 256)
        cb_b0 = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            0, 0, 0, 0, k8_vp, 0, 0, 0, 0, 0, 0, 0, 0,
        ))
        self._run_ctas(self.k_kvw_k8v4, [(0, 0, 0)], KVW_BLOCK, cb_b0, mem2, KVW_SMEM)
        self.assertEqual(mem2.read_raw(k8_vp, 256), b"\xA5" * 256)

    # ------------------------------------------------------------------
    # 4. k_kv_write_k8v4_sm70: 64-bit IMAD.WIDE.U32 >4 GiB VA wrap @ 256K
    # ------------------------------------------------------------------
    def test_04_kv_write_64bit_va_wrap_256k(self) -> None:
        rng = random.Random(20262)
        pos = 262_143
        k_in = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(N_KH * HD)]
        v_in = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(N_KH * HD)]
        k_norm = [_f32(rng.uniform(0.8, 1.4)) for _ in range(HD)]
        rc_row, rs_row = _rope_tables([pos])

        # Base VAs deliberately placed so base + pos*stride crosses 0x1_0000_0000!
        kq_base = 0x1_0000_0000 - pos * 512 + 0x100
        ksc_base = 0x1_0000_0000 - pos * 32 + 0x2000
        vp_base = 0x1_0000_0000 - pos * 256 + 0x4000
        vsc_base = 0x1_0000_0000 - pos * 32 + 0x6000
        rc_base = 0x1_0000_0000 - pos * 128 + 0x8000
        rs_base = 0x1_0000_0000 - pos * 128 + 0xA000

        mem = emu.GlobalMemory()
        mem.map_region(0x100000, struct.pack(f"<{len(k_in)}f", *k_in), readonly=True)
        mem.map_region(0x110000, struct.pack(f"<{len(v_in)}f", *v_in), readonly=True)
        mem.map_region(0x120000, struct.pack(f"<{HD}f", *k_norm), readonly=True)
        mem.map_region(rc_base + pos * 128, rc_row, readonly=True)
        mem.map_region(rs_base + pos * 128, rs_row, readonly=True)
        mem.map_region(kq_base + pos * 512, bytes(512) + CANARY_64)
        mem.map_region(ksc_base + pos * 32, bytes(32) + CANARY_64)
        mem.map_region(vp_base + pos * 256, bytes(256) + CANARY_64)
        mem.map_region(vsc_base + pos * 32, bytes(32) + CANARY_64)

        cb = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            0x100000, 0x110000, kq_base, ksc_base, vp_base, vsc_base,
            0x120000, rc_base, rs_base, 0, pos, 1, 0,
        ))
        self._run_ctas(self.k_kvw_k8v4, [(0, 0, 0), (1, 0, 0)], KVW_BLOCK, cb, mem, KVW_SMEM)

        vp_got = mem.read_raw(vp_base + pos * 256, 256)
        vsc_got = mem.read_raw(vsc_base + pos * 32, 32)
        for kh in range(N_KH):
            for g32 in range(8):
                exp_b, exp_s = _pack_fp4_e2m1_g32(v_in[kh * HD + g32 * 32 : kh * HD + (g32 + 1) * 32])
                got_b = vp_got[kh * 128 + g32 * 16 : kh * 128 + (g32 + 1) * 16]
                got_s, = struct.unpack_from("<H", vsc_got, (kh * 8 + g32) * 2)
                self.assertEqual(got_s, exp_s)
                self.assertEqual(got_b, exp_b)
        self.assertEqual(mem.read_raw(vp_base + pos * 256 + 256, 64), CANARY_64)
        self.assertEqual(mem.read_raw(kq_base + pos * 512 + 512, 64), CANARY_64)

    # ------------------------------------------------------------------
    # 5. k_attn_gate_256_fa2_k8v4_32_sm70: unaligned seq + centered/raw
    # ------------------------------------------------------------------
    def test_05_fa2_prefill_unaligned_centered_and_uncentered(self) -> None:
        rng = random.Random(20263)
        sp, batch = 19, 17  # total KV = 36 (2 Bc=32 tiles, unaligned half-1 skip + odd tail)
        total_kv = sp + batch
        kq, ksc, vp, vsc, kdeq, vdeq = _gen_k8v4_kv(rng, total_kv, -1.2, 1.2)
        qg = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(batch * N_QH * 512)]
        q_norm = [_f32(rng.uniform(0.6, 1.6)) for _ in range(HD)]
        v_mu = [[_f32(rng.uniform(-3.0, 3.0)) for _ in range(HD)] for _ in range(N_KH)]
        rcos, rsin = _rope_tables(list(range(total_kv)))

        for use_mu in (False, True):
            mem = emu.GlobalMemory()
            out_va, qg_va, qn_va = 0x100000, 0x140000, 0x200000
            kq_va, ksc_va, vp_va, vsc_va = 0x220000, 0x240000, 0x260000, 0x280000
            st_va, rc_va, rs_va, mu_va = 0x2A0000, 0x2B0000, 0x2C0000, 0x2D0000
            out_sz = batch * N_QH * HD * 2
            mem.map_region(out_va, bytes(out_sz) + CANARY_64)
            mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
            mem.map_region(qn_va, struct.pack(f"<{HD}f", *q_norm), readonly=True)
            mem.map_region(kq_va, kq, readonly=True)
            mem.map_region(ksc_va, ksc, readonly=True)
            mem.map_region(vp_va, vp, readonly=True)
            mem.map_region(vsc_va, vsc, readonly=True)
            mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
            mem.map_region(rc_va, rcos, readonly=True)
            mem.map_region(rs_va, rsin, readonly=True)
            mem.map_region(mu_va, struct.pack(f"<{N_KH * HD}f", *[x for r in v_mu for x in r]), readonly=True)

            cb = _make_cbuf(struct.pack(
                "<QQQQQQQQQQIIQ",
                out_va, qg_va, qn_va, kq_va, ksc_va, vp_va, vsc_va,
                st_va, rc_va, rs_va, 0, 0, mu_va if use_mu else 0,
            ))
            test_heads = (0, 6)  # kh=0 and kh=1
            ctas = [_fa2_paired_rev_ctaid(h, 0, batch) for h in test_heads]
            self._run_ctas(self.k_fa2_k8v4, ctas, FA2_BLOCK, cb, mem, FA2_SMEM)

            for h in test_heads:
                kh = h // GQA
                for t in range(batch):
                    q_off = (t * N_QH + h) * 512
                    qr = _q_norm_rope(qg[q_off : q_off + HD], q_norm, sp + t)
                    gt = qg[q_off + HD : q_off + 512]
                    ref = _ref_attn_fp64(
                        qr, kdeq, vdeq, kh, list(range(sp + t + 1)),
                        mu=v_mu[kh] if use_mu else None, gate=gt,
                    )
                    got = [
                        _f16_to_f32(u)
                        for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + h) * HD * 2, HD * 2))
                    ]
                    err = max(abs(got[d] - ref[d]) for d in range(HD))
                    self.assertLess(err, 6e-3, f"FA2 use_mu={use_mu} h={h} t={t} max_err={err}")
            self.assertEqual(mem.read_raw(out_va + out_sz, 64), CANARY_64)

    # ------------------------------------------------------------------
    # 6. k_attn_gate_256_fa2_k8v4_32_sm70: empty range, B=0, extreme scales
    # ------------------------------------------------------------------
    def test_06_fa2_prefill_empty_range_b0_and_extreme_scales(self) -> None:
        batch = 4
        mem = emu.GlobalMemory()
        out_va, qg_va, qn_va = 0x100000, 0x120000, 0x180000
        kq_va, ksc_va, vp_va, vsc_va = 0x1A0000, 0x1C0000, 0x1E0000, 0x200000
        st_va, rc_va, rs_va, mu_va = 0x220000, 0x230000, 0x240000, 0x250000
        out_sz = batch * N_QH * HD * 2
        rcos, rsin = _rope_tables(list(range(8)))
        qg = [0.5] * (batch * N_QH * 512)
        v_mu = [12.5] * (N_KH * HD)  # huge non-zero mu MUST be suppressed on empty range!

        mem.map_region(out_va, b"\x5A" * out_sz + CANARY_64)
        mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
        mem.map_region(qn_va, struct.pack(f"<{HD}f", *([1.0] * HD)), readonly=True)
        mem.map_region(kq_va, bytes(8 * 512), readonly=True)
        # Include NaN in K scale (token 0) and extreme V scales (0, subnormal, 65504, +Inf, -Inf, NaN)
        ksc_vals = [float("nan"), 0.01, 0.01, 0.01] * (8 * N_KH)
        mem.map_region(ksc_va, struct.pack(f"<{len(ksc_vals)}f", *ksc_vals), readonly=True)
        mem.map_region(vp_va, bytes([0x7F] * (8 * 256)), readonly=True)  # max magnitude nibbles
        vsc_edge = [0x0000, 0x0001, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x3C00, 0xBC00]
        mem.map_region(vsc_va, struct.pack(f"<{8 * N_KH * 8}H", *(vsc_edge * (8 * N_KH))), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", 0, 0, 0, 0, batch), readonly=True)
        mem.map_region(rc_va, rcos, readonly=True)
        mem.map_region(rs_va, rsin, readonly=True)
        mem.map_region(mu_va, struct.pack(f"<{len(v_mu)}f", *v_mu), readonly=True)

        # (a) Empty range: kv_start_imm = 10 > max_kv_cta = 3 -> exact 0x0000, zero +mu leak!
        cb_empty = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            out_va, qg_va, qn_va, kq_va, ksc_va, vp_va, vsc_va,
            st_va, rc_va, rs_va, 10, 0, mu_va,
        ))
        cid0 = _fa2_paired_rev_ctaid(0, 0, batch)
        self._run_ctas(self.k_fa2_k8v4, [cid0], FA2_BLOCK, cb_empty, mem, FA2_SMEM)
        for t in range(batch):
            raw = mem.read_raw(out_va + (t * N_QH + 0) * HD * 2, HD * 2)
            self.assertEqual(raw, bytes(HD * 2), f"empty-range row {t} leaked non-zero (e.g. +mu)")

        # (b) Extreme scales + NaN K scale -> zero NaN/Inf in output!
        cb_ext = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            out_va, qg_va, qn_va, kq_va, ksc_va, vp_va, vsc_va,
            st_va, rc_va, rs_va, 0, 0, 0,
        ))
        self._run_ctas(self.k_fa2_k8v4, [cid0], FA2_BLOCK, cb_ext, mem, FA2_SMEM)
        vals = struct.unpack(f"<{HD}H", mem.read_raw(out_va, HD * 2))
        for d, u in enumerate(vals):
            self.assertLess(u & 0x7FFF, F16_INF_BITS, f"FA2 extreme scale produced NaN/Inf at d={d}: {u:#06x}")
        # g32=5 had NaN V scale (0x7E00) -> clamped to 0 -> exact 0.0h
        self.assertEqual(vals[5 * 32 : 6 * 32], (0,) * 32)
        # g32=0 had 0.0h V scale -> exact 0.0h
        self.assertEqual(vals[0:32], (0,) * 32)

        # (c) B=0 early exit leaves out_va untouched
        mem_b0 = emu.GlobalMemory()
        mem_b0.map_region(out_va, b"\xC3" * 256)
        mem_b0.map_region(st_va, struct.pack("<5I", 0, 0, 0, 0, 0), readonly=True)
        cb_b0 = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            out_va, 0, 0, 0, 0, 0, 0, st_va, 0, 0, 0, 0, 0,
        ))
        self._run_ctas(self.k_fa2_k8v4, [(0, 0, 0)], FA2_BLOCK, cb_b0, mem_b0, FA2_SMEM)
        self.assertEqual(mem_b0.read_raw(out_va, 256), b"\xC3" * 256)

    # ------------------------------------------------------------------
    # 7. k_attn_gate_256_fa2_k8v4_32_sm70: >4 GiB VA wrap @ 256K
    # ------------------------------------------------------------------
    def test_07_fa2_prefill_64bit_va_wrap_256k(self) -> None:
        rng = random.Random(20264)
        kv_start, sp, batch = 262_136, 262_140, 4
        n_win = (sp + batch) - kv_start  # 8 rows
        kq, ksc, vp, vsc, kdeq, vdeq = _gen_k8v4_kv(rng, n_win, -1.0, 1.0)
        qg = [_f32(rng.uniform(-1.2, 1.2)) for _ in range(batch * N_QH * 512)]
        q_norm = [_f32(rng.uniform(0.7, 1.4)) for _ in range(HD)]
        v_mu = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(N_KH * HD)]
        rc_w, rs_w = _rope_tables(list(range(sp, sp + batch)))

        kq_base = 0x1_0000_0000 - kv_start * 512 + 0x100
        ksc_base = 0x1_0000_0000 - kv_start * 32 + 0x4000
        vp_base = 0x1_0000_0000 - kv_start * 256 + 0x8000
        vsc_base = 0x1_0000_0000 - kv_start * 32 + 0xC000
        rc_base = 0x1_0000_0000 - sp * 128 + 0x10000
        rs_base = 0x1_0000_0000 - sp * 128 + 0x14000

        mem = emu.GlobalMemory()
        out_va, qg_va, qn_va, st_va, mu_va = 0x100000, 0x120000, 0x180000, 0x190000, 0x1A0000
        mem.map_region(out_va, bytes(batch * N_QH * HD * 2) + CANARY_64)
        mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
        mem.map_region(qn_va, struct.pack(f"<{HD}f", *q_norm), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
        mem.map_region(mu_va, struct.pack(f"<{len(v_mu)}f", *v_mu), readonly=True)
        mem.map_region(kq_base + kv_start * 512, kq, readonly=True)
        mem.map_region(ksc_base + kv_start * 32, ksc, readonly=True)
        mem.map_region(vp_base + kv_start * 256, vp, readonly=True)
        mem.map_region(vsc_base + kv_start * 32, vsc, readonly=True)
        mem.map_region(rc_base + sp * 128, rc_w, readonly=True)
        mem.map_region(rs_base + sp * 128, rs_w, readonly=True)

        cb = _make_cbuf(struct.pack(
            "<QQQQQQQQQQIIQ",
            out_va, qg_va, qn_va, kq_base, ksc_base, vp_base, vsc_base,
            st_va, rc_base, rs_base, kv_start, 0, mu_va,
        ))
        cid = _fa2_paired_rev_ctaid(6, 0, batch)  # kh=1
        self._run_ctas(self.k_fa2_k8v4, [cid], FA2_BLOCK, cb, mem, FA2_SMEM)

        for t in range(batch):
            q_off = (t * N_QH + 6) * 512
            qr = _q_norm_rope(qg[q_off : q_off + HD], q_norm, sp + t)
            gt = qg[q_off + HD : q_off + 512]
            ref = _ref_attn_fp64(
                qr, kdeq, vdeq, 1, list(range((sp + t) - kv_start + 1)),
                mu=v_mu[HD:], gate=gt,
            )
            got = [
                _f16_to_f32(u)
                for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + 6) * HD * 2, HD * 2))
            ]
            self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 5e-3)

    # ------------------------------------------------------------------
    # 8. k_fa_verify_hmma_k8v4_sm70 + unchanged red: B=1 & B=8, sk=2
    # ------------------------------------------------------------------
    def test_08_fa_verify_b1_and_b8_centered_red_merge(self) -> None:
        rng = random.Random(20265)
        for batch, sp in ((1, 37), (8, 35)):
            sk = 2
            total_kv = sp + batch
            kq, ksc, vp, vsc, kdeq, vdeq = _gen_k8v4_kv(rng, total_kv, -1.2, 1.2)
            q_f32 = [[[_f32(rng.uniform(-1.2, 1.2)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
            qg = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(batch * N_QH * 512)]
            v_mu = [[_f32(rng.uniform(-2.5, 2.5)) for _ in range(HD)] for _ in range(N_KH)]

            mem = emu.GlobalMemory()
            sk_va, q_va, qg_va, mu_va, st_va, out_va = (
                0x100000, 0x200000, 0x240000, 0x300000, 0x310000, 0x320000
            )
            kq_va, ksc_va, vp_va, vsc_va = 0x400000, 0x440000, 0x480000, 0x4C0000
            sk_sz = sk * 98304 + sk * 96 * 8
            out_sz = batch * N_QH * HD * 2
            mem.map_region(sk_va, bytes(sk_sz) + CANARY_64)
            mem.map_region(out_va, bytes(out_sz) + CANARY_64)
            mem.map_region(q_va, struct.pack(f"<{batch * N_QH * HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
            mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
            mem.map_region(mu_va, struct.pack(f"<{N_KH * HD}f", *[x for r in v_mu for x in r]), readonly=True)
            mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
            mem.map_region(kq_va, kq, readonly=True)
            mem.map_region(ksc_va, ksc, readonly=True)
            mem.map_region(vp_va, vp, readonly=True)
            mem.map_region(vsc_va, vsc, readonly=True)

            cb_fav = _make_cbuf(struct.pack(
                "<QQQQQQQIII",
                sk_va, q_va, kq_va, ksc_va, vp_va, vsc_va, st_va, sk, 0, 0,
            ))
            test_khs = (0, 1) if batch == 1 else (0,)
            self._run_ctas(
                self.k_fav_k8v4,
                [(kh, sid, 0) for kh in test_khs for sid in range(sk)],
                FAV_BLOCK, cb_fav, mem, FAV_SMEM,
            )
            cb_red = _make_cbuf(struct.pack(
                "<QQQQIIIIQ", out_va, sk_va, qg_va, st_va, sk, 0, 0, 0, mu_va,
            ))
            check_hs = [kh * GQA + q for kh in test_khs for q in (0, 5)]
            self._run_ctas(
                self.k_red,
                [(h, t, 0) for h in check_hs for t in range(batch)],
                (32, 1, 1), cb_red, mem, 0x400,
            )

            for h in check_hs:
                kh = h // GQA
                for t in range(batch):
                    g_off = (t * N_QH + h) * 512 + HD
                    ref = _ref_attn_fp64(
                        q_f32[t][h], kdeq, vdeq, kh, list(range(sp + t + 1)),
                        mu=v_mu[kh], gate=qg[g_off : g_off + HD],
                    )
                    got = [
                        _f16_to_f32(u)
                        for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + h) * HD * 2, HD * 2))
                    ]
                    err = max(abs(got[d] - ref[d]) for d in range(HD))
                    self.assertLess(err, 4e-3, f"FAV B={batch} sp={sp} h={h} t={t} err={err}")
            self.assertEqual(mem.read_raw(sk_va + sk_sz, 64), CANARY_64)
            self.assertEqual(mem.read_raw(out_va + out_sz, 64), CANARY_64)

    # ------------------------------------------------------------------
    # 9. k_fa_verify_hmma_k8v4_sm70: edge V scales & >4 GiB VA @ 256K
    # ------------------------------------------------------------------
    def test_09_fa_verify_edge_scales_and_64bit_va_256k(self) -> None:
        # (a) Edge binary16 V scales: 0, subnormal, 65504->10912, +Inf->10912, -Inf->-10912, NaN->0
        n_tok, sk = 4, 1
        vsc_edge = [0x0000, 0x0001, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x3800, 0xB800]
        kq = bytes(n_tok * 512)
        ksc = struct.pack(f"<{n_tok * N_KH * 4}f", *([0.0] * (n_tok * N_KH * 4)))
        vp = bytes([0x27] * (n_tok * 256))  # even=6.0 (7), odd=1.0 (2)
        vsc = struct.pack(f"<{n_tok * N_KH * 8}H", *(vsc_edge * (n_tok * N_KH)))
        vdeq = _dequant_v_fp4_tok(vp, vsc, n_tok)

        mem = emu.GlobalMemory()
        sk_va, q_va, qg_va, out_va = 0x100000, 0x200000, 0x220000, 0x260000
        kq_va, ksc_va, vp_va, vsc_va = 0x300000, 0x310000, 0x320000, 0x330000
        mem.map_region(sk_va, bytes(sk * 98304 + sk * 96 * 8))
        mem.map_region(out_va, bytes(N_QH * HD * 2))
        mem.map_region(q_va, struct.pack(f"<{N_QH * HD}f", *([0.1] * (N_QH * HD))), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{N_QH * 512}f", *([20.0] * (N_QH * 512))), readonly=True)
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vp_va, vp, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)

        cb = _make_cbuf(struct.pack(
            "<QQQQQQQIII", sk_va, q_va, kq_va, ksc_va, vp_va, vsc_va, 0, sk, n_tok - 1, 1,
        ))
        self._run_ctas(self.k_fav_k8v4, [(0, 0, 0)], FAV_BLOCK, cb, mem, FAV_SMEM)
        cb_red = _make_cbuf(struct.pack("<QQQQIIIIQ", out_va, sk_va, qg_va, 0, sk, 0, 1, 0, 0))
        self._run_ctas(self.k_red, [(0, 0, 0)], (32, 1, 1), cb_red, mem, 0x400)
        got_u = struct.unpack(f"<{HD}H", mem.read_raw(out_va, HD * 2))
        for d, u in enumerate(got_u):
            self.assertLess(u & 0x7FFF, F16_INF_BITS, f"FAV NaN/Inf at d={d}: {u:#06x}")
            exp = vdeq[0][0][d]
            got = _f16_to_f32(u)
            tol = max(1e-3, abs(exp) * 2e-3)
            self.assertLess(abs(got - exp), tol, f"d={d} got={got} exp={exp}")

        # (b) >4 GiB VA wrap at 256K (start_pos = 262143, last active split only!)
        rng = random.Random(20266)
        sp = 262_143
        sk_big = 262_144 // 16  # 16384 splits -> split 16383 owns [262128..262143] = 16 toks!
        p0 = sp - 15
        kq2, ksc2, vp2, vsc2, kd2, vd2 = _gen_k8v4_kv(rng, 16, -1.0, 1.0)
        q2 = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(N_QH * HD)]
        kq_b = 0x1_0000_0000 - p0 * 512 + 0x100
        ksc_b = 0x1_0000_0000 - p0 * 32 + 0x4000
        vp_b = 0x1_0000_0000 - p0 * 256 + 0x8000
        vsc_b = 0x1_0000_0000 - p0 * 32 + 0xC000
        sid = sk_big - 1
        mem2 = emu.GlobalMemory()
        mem2.map_region(q_va, struct.pack(f"<{len(q2)}f", *q2), readonly=True)
        mem2.map_region(kq_b + p0 * 512, kq2, readonly=True)
        mem2.map_region(ksc_b + p0 * 32, ksc2, readonly=True)
        mem2.map_region(vp_b + p0 * 256, vp2, readonly=True)
        mem2.map_region(vsc_b + p0 * 32, vsc2, readonly=True)
        # Map only the touched O/ml slices for sid = sk_big - 1 (kh=0 -> h=0..5)
        for h in range(GQA):
            slot = h * sk_big + sid
            mem2.map_region(sk_va + slot * 1024, bytes(1024))
            mem2.map_region(sk_va + 96 * sk_big * 1024 + slot * 8, bytes(8))
        cb2 = _make_cbuf(struct.pack(
            "<QQQQQQQIII", sk_va, q_va, kq_b, ksc_b, vp_b, vsc_b, 0, sk_big, sp, 1,
        ))
        self._run_ctas(self.k_fav_k8v4, [(0, sid, 0)], FAV_BLOCK, cb2, mem2, FAV_SMEM)
        o_part = struct.unpack(f"<{HD}f", mem2.read_raw(sk_va + sid * 1024, 1024))
        _m_p, l_p = struct.unpack("<2f", mem2.read_raw(sk_va + 96 * sk_big * 1024 + sid * 8, 8))
        ref2 = _ref_attn_fp64(q2[:HD], kd2, vd2, 0, list(range(16)))
        got2 = [o_part[d] / l_p for d in range(HD)]
        self.assertLess(max(abs(got2[d] - ref2[d]) for d in range(HD)), 2e-3)

    # ------------------------------------------------------------------
    # 10. k_dlsa_sparse_attn_k8v4_sm70: dense equivalence + centering
    # ------------------------------------------------------------------
    def test_10_dlsa_sparse_dense_equivalence_and_centering(self) -> None:
        rng = random.Random(20267)
        sp, batch, lw, sk = 53, 3, 16, 2
        total_kv = sp + batch
        local_start = (sp - lw) >> 4  # chunk 2 (pos 32..55); far chunks = [0, 1]
        kq, ksc, vp, vsc, kdeq, vdeq = _gen_k8v4_kv(rng, total_kv, -1.2, 1.2)
        q_f32 = [[[_f32(rng.uniform(-1.2, 1.2)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        qg = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(batch * N_QH * 512)]
        v_mu = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(HD)] for _ in range(N_KH)]

        mem = emu.GlobalMemory()
        sk_sp, sk_dn = 0x100000, 0x200000
        out_sp, out_dn = 0x300000, 0x320000
        q_va, qg_va, mu_va, st_va = 0x400000, 0x440000, 0x500000, 0x510000
        ti_va, nf_va = 0x520000, 0x530000
        kq_va, ksc_va, vp_va, vsc_va = 0x600000, 0x640000, 0x680000, 0x6C0000
        sk_sz = sk * 98304 + sk * 96 * 8
        out_sz = batch * N_QH * HD * 2
        for va in (sk_sp, sk_dn):
            mem.map_region(va, bytes(sk_sz) + CANARY_64)
        for va in (out_sp, out_dn):
            mem.map_region(va, bytes(out_sz) + CANARY_64)
        mem.map_region(q_va, struct.pack(f"<{batch * N_QH * HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
        mem.map_region(mu_va, struct.pack(f"<{N_KH * HD}f", *[x for r in v_mu for x in r]), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
        top_row = list(range(local_start)) + [-1] * (256 - local_start)
        mem.map_region(ti_va, struct.pack("<512i", *(top_row * N_KH)), readonly=True)
        mem.map_region(nf_va, struct.pack("<2I", local_start, local_start), readonly=True)
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vp_va, vp, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)

        cb_sp = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_sp, q_va, kq_va, ksc_va, vp_va, vsc_va, ti_va, nf_va, st_va,
            sk, 0, 0, 0, 0, lw, 0, 256,
        ))
        cb_dn = _make_cbuf(struct.pack(
            "<QQQQQQQIII", sk_dn, q_va, kq_va, ksc_va, vp_va, vsc_va, st_va, sk, 0, 0,
        ))
        self._run_ctas(self.k_dls_k8v4, [(1, s, 0) for s in range(sk)], FAV_BLOCK, cb_sp, mem, FAV_SMEM)
        self._run_ctas(self.k_fav_k8v4, [(1, s, 0) for s in range(sk)], FAV_BLOCK, cb_dn, mem, FAV_SMEM)

        for sk_b, o_b in ((sk_sp, out_sp), (sk_dn, out_dn)):
            cb_r = _make_cbuf(struct.pack("<QQQQIIIIQ", o_b, sk_b, qg_va, st_va, sk, 0, 0, 0, mu_va))
            self._run_ctas(self.k_red, [(6, t, 0) for t in range(batch)], (32, 1, 1), cb_r, mem, 0x400)

        for t in range(batch):
            g_off = (t * N_QH + 6) * 512 + HD
            ref = _ref_attn_fp64(
                q_f32[t][6], kdeq, vdeq, 1, list(range(sp + t + 1)),
                mu=v_mu[1], gate=qg[g_off : g_off + HD],
            )
            sp_v = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_sp + (t * N_QH + 6) * HD * 2, HD * 2))]
            dn_v = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_dn + (t * N_QH + 6) * HD * 2, HD * 2))]
            self.assertLess(max(abs(sp_v[d] - dn_v[d]) for d in range(HD)), 2e-3)
            self.assertLess(max(abs(sp_v[d] - ref[d]) for d in range(HD)), 4e-3)

    # ------------------------------------------------------------------
    # 11. k_dlsa_sparse_attn_k8v4_sm70: unsorted, -1/OOB, flags=1 & flags=2
    # ------------------------------------------------------------------
    def test_11_dlsa_sparse_unsorted_sentinels_oob_and_flags(self) -> None:
        rng = random.Random(20268)
        sp, batch, lw, sk = 82, 2, 16, 1  # local_start = (82-16)>>4 = 4 (pos 64..83); far in 0..3
        total_kv = sp + batch
        kq, ksc, vp, vsc, kdeq, vdeq = _gen_k8v4_kv(rng, total_kv, -1.1, 1.1)
        q_f32 = [[[_f32(rng.uniform(-1.1, 1.1)) for _ in range(HD)] for _ in range(N_QH)] for _ in range(batch)]
        qg = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(batch * N_QH * 512)]
        v_mu = [[_f32(rng.uniform(-1.5, 1.5)) for _ in range(HD)] for _ in range(N_KH)]

        mem = emu.GlobalMemory()
        sk_va, out_va, q_va, qg_va, mu_va, st_va = (
            0x100000, 0x200000, 0x300000, 0x340000, 0x400000, 0x410000
        )
        ti_va, nf_va, um_va = 0x420000, 0x430000, 0x440000
        kq_va, ksc_va, vp_va, vsc_va = 0x500000, 0x540000, 0x580000, 0x5C0000
        sk_sz = sk * 98304 + sk * 96 * 8
        mem.map_region(sk_va, bytes(sk_sz) + CANARY_64)
        mem.map_region(out_va, bytes(batch * N_QH * HD * 2) + CANARY_64)
        mem.map_region(q_va, struct.pack(f"<{batch * N_QH * HD}f", *[x for r in q_f32 for h in r for x in h]), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
        mem.map_region(mu_va, struct.pack(f"<{N_KH * HD}f", *[x for r in v_mu for x in r]), readonly=True)
        mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
        mem.map_region(kq_va, kq, readonly=True)
        mem.map_region(ksc_va, ksc, readonly=True)
        mem.map_region(vp_va, vp, readonly=True)
        mem.map_region(vsc_va, vsc, readonly=True)

        # (a) flags=2 (union_mask): unsorted [3, -1, 0, 99999, 2] w/ masks [0x01, 0xFF, 0x02, 0xFF, 0x00]
        top_u = [3, -1, 0, 99999, 2] + [-1] * 251
        mask_u = [0x01, 0xFF, 0x02, 0xFF, 0x00] + [0] * 251
        mem.map_region(ti_va, struct.pack("<1024i", *(top_u * 4)))
        mem.map_region(nf_va, struct.pack("<4I", 5, 5, 5, 5))
        mem.map_region(um_va, bytes(mask_u * 2))

        cb_um = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kq_va, ksc_va, vp_va, vsc_va, ti_va, nf_va, st_va,
            sk, 2, um_va, 0, 0, lw, 0, 256,
        ))
        self._run_ctas(self.k_dls_k8v4, [(0, 0, 0)], FAV_BLOCK, cb_um, mem, FAV_SMEM)
        cb_r = _make_cbuf(struct.pack("<QQQQIIIIQ", out_va, sk_va, qg_va, st_va, sk, 0, 0, 0, mu_va))
        self._run_ctas(self.k_red, [(0, 0, 0), (0, 1, 0)], (32, 1, 1), cb_r, mem, 0x400)

        for t, exp_far in ((0, [3]), (1, [0])):
            pos_list = [c * CHUNK + i for c in exp_far for i in range(CHUNK)] + list(range(64, sp + t + 1))
            g_off = (t * N_QH + 0) * 512 + HD
            ref = _ref_attn_fp64(q_f32[t][0], kdeq, vdeq, 0, pos_list, mu=v_mu[0], gate=qg[g_off : g_off + HD])
            got = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + 0) * HD * 2, HD * 2))]
            self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 4e-3, f"union_mask t={t}")

        # (b) flags=1 (exact_per_tok): route 0 -> [2, 0], route 1 -> [3, -1, 1]
        r0 = [2, 0] + [-1] * 254
        r1 = [3, -1, 1] + [-1] * 253
        ti_va2, nf_va2 = 0x450000, 0x460000
        mem.map_region(ti_va2, struct.pack("<1024i", *(r0 + r1 + r0 + r1)), readonly=True)
        mem.map_region(nf_va2, struct.pack("<4I", 2, 3, 2, 3), readonly=True)
        cb_pt = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kq_va, ksc_va, vp_va, vsc_va, ti_va2, nf_va2, st_va,
            sk, 1, 0, 0, 0, lw, 0, 256,
        ))
        self._run_ctas(self.k_dls_k8v4, [(0, 0, 0), (0, 0, 1)], FAV_BLOCK, cb_pt, mem, FAV_SMEM)
        self._run_ctas(self.k_red, [(0, 0, 0), (0, 1, 0)], (32, 1, 1), cb_r, mem, 0x400)
        for t, exp_far in ((0, [2, 0]), (1, [3, 1])):
            pos_list = [c * CHUNK + i for c in exp_far for i in range(CHUNK)] + list(range(64, sp + t + 1))
            g_off = (t * N_QH + 0) * 512 + HD
            ref = _ref_attn_fp64(q_f32[t][0], kdeq, vdeq, 0, pos_list, mu=v_mu[0], gate=qg[g_off : g_off + HD])
            got = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va + (t * N_QH + 0) * HD * 2, HD * 2))]
            self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 4e-3, f"exact_per_tok t={t}")

    # ------------------------------------------------------------------
    # 12. k_dlsa_sparse_attn_k8v4_sm70: >4 GiB VA wrap @ 256K
    # ------------------------------------------------------------------
    def test_12_dlsa_sparse_64bit_va_wrap_256k(self) -> None:
        rng = random.Random(20269)
        sp, lw, sk = 262_143, 15, 1  # local_start = (262143-15)>>4 = 16383 (last 16 toks)
        c_far, c_loc = 16300, 16383
        p_far, p_loc = c_far * 16, c_loc * 16
        kqf, kscf, vpf, vscf, kdf, vdf = _gen_k8v4_kv(rng, 16, -1.0, 1.0)
        kql, kscl, vpl, vscl, kdl, vdl = _gen_k8v4_kv(rng, 16, -1.0, 1.0)
        q_v = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(N_QH * HD)]
        qg_v = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(N_QH * 512)]
        mu_v = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(N_KH * HD)]

        # Place base VAs so c_far < 4 GiB and c_loc > 4 GiB (or both cross 0x1_0000_0000)
        kq_b = 0x1_0000_0000 - p_loc * 512 + 0x100
        ksc_b = 0x1_0000_0000 - p_loc * 32 + 0x10000
        vp_b = 0x1_0000_0000 - p_loc * 256 + 0x20000
        vsc_b = 0x1_0000_0000 - p_loc * 32 + 0x30000

        mem = emu.GlobalMemory()
        sk_va, out_va, q_va, qg_va, mu_va, ti_va, nf_va = (
            0x100000, 0x200000, 0x220000, 0x240000, 0x280000, 0x290000, 0x2A0000
        )
        mem.map_region(sk_va, bytes(sk * 98304 + sk * 96 * 8))
        mem.map_region(out_va, bytes(N_QH * HD * 2))
        mem.map_region(q_va, struct.pack(f"<{len(q_v)}f", *q_v), readonly=True)
        mem.map_region(qg_va, struct.pack(f"<{len(qg_v)}f", *qg_v), readonly=True)
        mem.map_region(mu_va, struct.pack(f"<{len(mu_v)}f", *mu_v), readonly=True)
        mem.map_region(ti_va, struct.pack("<512i", *(([c_far] + [-1] * 255) * 2)), readonly=True)
        mem.map_region(nf_va, struct.pack("<2I", 1, 1), readonly=True)
        for p, a, b, c, d in (
            (p_far, kqf, kscf, vpf, vscf),
            (p_loc, kql, kscl, vpl, vscl),
        ):
            mem.map_region(kq_b + p * 512, a, readonly=True)
            mem.map_region(ksc_b + p * 32, b, readonly=True)
            mem.map_region(vp_b + p * 256, c, readonly=True)
            mem.map_region(vsc_b + p * 32, d, readonly=True)

        cb = _make_cbuf(struct.pack(
            "<QQQQQQQQQIIQIIIII",
            sk_va, q_va, kq_b, ksc_b, vp_b, vsc_b, ti_va, nf_va, 0,
            sk, 0, 0, sp, 1, lw, 0, 256,
        ))
        self._run_ctas(self.k_dls_k8v4, [(0, 0, 0)], FAV_BLOCK, cb, mem, FAV_SMEM)
        cb_r = _make_cbuf(struct.pack("<QQQQIIIIQ", out_va, sk_va, qg_va, 0, sk, 0, 1, 0, mu_va))
        self._run_ctas(self.k_red, [(0, 0, 0)], (32, 1, 1), cb_r, mem, 0x400)

        ref = _ref_attn_fp64(
            q_v[:HD], kdf + kdl, vdf + vdl, 0, list(range(32)),
            mu=mu_v[:HD], gate=qg_v[HD:512],
        )
        got = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va, HD * 2))]
        self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 4e-3)

    # ------------------------------------------------------------------
    # 13. Full 4-kernel --attn-dlsa E2E: bit-identical top_idx vs Q8_0_64
    # ------------------------------------------------------------------
    def test_13_dlsa_full_4kernel_e2e_bit_identical_topk_vs_q8(self) -> None:
        rng = random.Random(20270)
        n_tok = 48  # 3 full chunks: 2 far (0, 1) + 1 local (2, lw=15 -> (47-15)>>4 = 2)
        sp, batch, lw, d_r, k_top, sk = 47, 1, 15, 64, 1, 1
        n_closed, n_far, stride_c = 3, 2, 4

        k_in = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(n_tok * N_KH * HD)]
        v_in = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(n_tok * N_KH * HD)]
        v_mu = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(HD)] for _ in range(N_KH)]
        q_f32 = [_f32(rng.uniform(-1.2, 1.2)) for _ in range(N_QH * HD)]
        qg = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(N_QH * 512)]
        wk_h = [_f16_bits(rng.uniform(-0.2, 0.2)) for _ in range(N_KH * d_r * 192)]
        wq_h = [_f16_bits(rng.uniform(-0.2, 0.2)) for _ in range(N_QH * d_r * 192)]
        bias = [_f32(rng.uniform(-0.3, 0.3)) for _ in range(N_QH)]

        # Write identical (K, V) via live k_kv_write_q8_0_64_sm70 and k_kv_write_k8v4_sm70 (kh=0)
        def _run_route(use_k8v4: bool):
            mem = emu.GlobalMemory()
            kin_va, vin_va, mu_va = 0x100000, 0x180000, 0x200000
            kq_va, ksc_va, v_va, vsc_va = 0x300000, 0x340000, 0x380000, 0x3C0000
            q_va, qg_va, wk_va, wq_va, b_va, st_va = (
                0x500000, 0x520000, 0x600000, 0x680000, 0x700000, 0x710000
            )
            ck_va, csc_va, sc_va, ti_va, nf_va = 0x800000, 0x820000, 0x840000, 0x860000, 0x870000
            sk_va, out_va = 0x900000, 0xA00000

            mem.map_region(kin_va, struct.pack(f"<{len(k_in)}f", *k_in), readonly=True)
            mem.map_region(vin_va, struct.pack(f"<{len(v_in)}f", *v_in), readonly=True)
            mem.map_region(mu_va, struct.pack(f"<{N_KH * HD}f", *[x for r in v_mu for x in r]), readonly=True)
            mem.map_region(kq_va, bytes(n_tok * 512))
            mem.map_region(ksc_va, bytes(n_tok * 32))
            mem.map_region(v_va, bytes(n_tok * (256 if use_k8v4 else 512)))
            mem.map_region(vsc_va, bytes(n_tok * 32))
            mem.map_region(q_va, struct.pack(f"<{len(q_f32)}f", *q_f32), readonly=True)
            mem.map_region(qg_va, struct.pack(f"<{len(qg)}f", *qg), readonly=True)
            mem.map_region(wk_va, struct.pack(f"<{len(wk_h)}H", *wk_h), readonly=True)
            mem.map_region(wq_va, struct.pack(f"<{len(wq_h)}H", *wq_h), readonly=True)
            mem.map_region(b_va, struct.pack(f"<{N_QH}f", *bias), readonly=True)
            mem.map_region(st_va, struct.pack("<5I", sp, 0, 0, 0, batch), readonly=True)
            mem.map_region(ck_va, bytes(n_closed * N_KH * d_r))
            mem.map_region(csc_va, bytes(n_closed * N_KH * 4))
            mem.map_region(sc_va, bytes(N_KH * stride_c * 4))
            mem.map_region(ti_va, bytes(N_KH * 256 * 4))
            mem.map_region(nf_va, bytes(N_KH * 4))
            mem.map_region(sk_va, bytes(sk * 98304 + sk * 96 * 8))
            mem.map_region(out_va, bytes(N_QH * HD * 2))

            if use_k8v4:
                cb_w = _make_cbuf(struct.pack(
                    "<QQQQQQQQQQIIQ",
                    kin_va, vin_va, kq_va, ksc_va, v_va, vsc_va, 0, 0, 0, 0, 0, n_tok, mu_va,
                ))
                self._run_ctas(self.k_kvw_k8v4, [(0, t, 0) for t in range(n_tok)], KVW_BLOCK, cb_w, mem, KVW_SMEM)
            else:
                cb_w = _make_cbuf(struct.pack(
                    "<QQQQQQQQQQII",
                    kin_va, vin_va, kq_va, ksc_va, v_va, vsc_va, 0, 0, 0, 0, 0, n_tok,
                ))
                self._run_ctas(self.k_kvw_q8, [(0, t, 0) for t in range(n_tok)], KVW_BLOCK, cb_w, mem, KVW_SMEM)

            cb1 = _make_cbuf(struct.pack(
                "<QQQQQQIIII", ck_va, csc_va, kq_va, ksc_va, wk_va, 0, d_r, (2 << 3) | 0x20, 0, n_closed,
            ))
            self._run_ctas(self.k_dls_upd, [(0, c, 0) for c in range(n_closed)], CU_BLOCK, cb1, mem, CU_SMEM)

            cb2 = _make_cbuf(struct.pack(
                "<QQQQQQIIIIIIIIQ",
                sc_va, q_va, wq_va, ck_va, csc_va, st_va,
                d_r, (1 << 1) | (2 << 3), 0, stride_c, 0, 0, lw, _f32_bits(1.0 / math.sqrt(d_r)), b_va,
            ))
            self._run_ctas(self.k_dls_scr, [(0, 0, 0)], CS_BLOCK, cb2, mem, CS_SMEM)

            cb3 = _make_cbuf(struct.pack(
                "<QQQQIIIIIIIIII",
                ti_va, nf_va, sc_va, st_va, 0, stride_c, k_top, 0, 0, 0, lw, 0, 0, 0,
            ))
            self._run_ctas(self.k_dls_topk, [(0, 0, 0)], TK_BLOCK, cb3, mem, TK_SMEM)

            ck_raw = mem.read_raw(ck_va, n_closed * N_KH * d_r)
            sc_raw = mem.read_raw(sc_va, n_far * 4)
            ti_raw = mem.read_raw(ti_va, 1024)
            nf_val, = struct.unpack("<I", mem.read_raw(nf_va, 4))

            if use_k8v4:
                cb4 = _make_cbuf(struct.pack(
                    "<QQQQQQQQQIIQIIIII",
                    sk_va, q_va, kq_va, ksc_va, v_va, vsc_va, ti_va, nf_va, st_va,
                    sk, 0, 0, 0, 0, lw, 0, 256,
                ))
                self._run_ctas(self.k_dls_k8v4, [(0, 0, 0)], FAV_BLOCK, cb4, mem, FAV_SMEM)
                cb5 = _make_cbuf(struct.pack("<QQQQIIIIQ", out_va, sk_va, qg_va, st_va, sk, 0, 0, 0, mu_va))
                self._run_ctas(self.k_red, [(0, 0, 0)], (32, 1, 1), cb5, mem, 0x400)
                kdeq = _dequant_q8_tok(mem.read_raw(kq_va, n_tok * 512), mem.read_raw(ksc_va, n_tok * 32), n_tok)
                vdeq = _dequant_v_fp4_tok(mem.read_raw(v_va, n_tok * 256), mem.read_raw(vsc_va, n_tok * 32), n_tok)
                sel = list(struct.unpack(f"<{nf_val}i", ti_raw[: nf_val * 4]))
                pos_list = [c * CHUNK + i for c in sel for i in range(CHUNK)] + list(range(32, sp + 1))
                ref = _ref_attn_fp64(q_f32[:HD], kdeq, vdeq, 0, pos_list, mu=v_mu[0], gate=qg[HD:512])
                got = [_f16_to_f32(u) for u in struct.unpack(f"<{HD}H", mem.read_raw(out_va, HD * 2))]
                self.assertLess(max(abs(got[d] - ref[d]) for d in range(HD)), 4e-3)
            return ck_raw, sc_raw, nf_val, ti_raw

        r_q8 = _run_route(False)
        r_k8 = _run_route(True)
        self.assertEqual(r_k8, r_q8, "D-LSA chunk keys / scores / top_idx must be 100% bit-identical to Q8_0_64")

    # ------------------------------------------------------------------
    # 14. CLI --help, exact 832 B/tok/L/GPU math, and fail-closed guards
    # ------------------------------------------------------------------
    def test_14_cli_help_and_fail_closed_guards(self) -> None:
        # Layout & multi-slot / URC kv_mode=3 wiring invariants
        self.assertEqual(512 + 32 + 256 + 32, 832)
        self.assertEqual(64 * 832, 53248)
        self.assertEqual(16 * 53248, 851968)
        self.assertAlmostEqual((1.0 - 832.0 / 1088.0) * 100.0, 23.5294117, places=4)
        ssr = (REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc").read_text(encoding="utf-8")
        for sym in (
            "g_kv_k8v4",
            "k_kv_write_k8v4_sm70",
            "k_fa_verify_hmma_k8v4_sm70",
            "get_kv_v_center_layer_va",
            "PFX_KV_MODE_K8V4",
            ".pkb_k8v4_lp",
            "m_pfx_k8v4",
        ):
            self.assertIn(sym, ssr)

        if not VOLTASM_EXE.is_file():
            self.skipTest("requires built ./voltasm")

        rh = subprocess.run([str(VOLTASM_EXE), "--help"], capture_output=True, text=True)
        self.assertEqual(rh.returncode, 0, rh.stderr)
        self.assertIn("--kv-k8v4", rh.stdout)

        bad_combos = [
            ["--kv-k8v4", "--kv-fp4-nope"],
            ["--kv-fp4-nope", "--kv-k8v4"],
            ["--kv-k8v4", "--kv-fp16"],
            ["--kv-fp16", "--kv-k8v4"],
            ["--kv-k8v4", "--kv-fp16q"],
            ["--kv-fp16q", "--kv-k8v4"],
            ["--kv-k8v4", "--kv-q8"],
            ["--kv-q8", "--kv-k8v4"],
            ["--kv-k8v4", "--loop-adapter", "nonexistent.dloop"],
            ["--kv-k8v4", "--bench-hgca"],
            ["--kv-k8v4", "--hgca"],
            ["--kv-k8v4", "--df2-retrieve", "16k"],
        ]
        for args in bad_combos:
            r = subprocess.run([str(VOLTASM_EXE), "-m", "nonexistent_model_dir", *args], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, f"expected rc=1 for {args}, got {r.returncode}: {r.stdout}")
            self.assertIn("[ERR] --kv-k8v4", r.stdout, f"missing [ERR] --kv-k8v4 for {args}: {r.stdout}")

        # >256K still requires --kv-fp4-nope
        r_over = subprocess.run(
            [str(VOLTASM_EXE), "-m", "nonexistent_model_dir", "--kv-k8v4", "--max-seq", "262145"],
            capture_output=True, text=True,
        )
        self.assertEqual(r_over.returncode, 1)
        self.assertTrue(r_over.stdout.startswith("Usage: voltasm "))

        # Valid combinations pass CLI guard validation (only fail later on missing model file)
        for ok_args in (
            ["--kv-k8v4", "--max-seq", "262144"],
            ["--kv-k8v4", "--attn-dlsa"],
            ["--kv-k8v4", "--no-kv-v-center"],
            ["--kv-k8v4", "--serve", "--dflash2", "/nonexistent_df2_path", "--serve-slots", "4"],
            ["--kv-k8v4", "--batch-max", "4"],
            ["--kv-k8v4", "--bench-joint-spec", "4"],
            ["--kv-k8v4", "--bench-batch"],
            ["--kv-k8v4", "--prefix-cache", "4096"],
            ["--kv-k8v4", "--serve", "--dflash2", "/nonexistent_df2_path", "--serve-slots", "4", "--prefix-cache", "4096"],
        ):
            r_ok = subprocess.run(
                [str(VOLTASM_EXE), "-m", "/nonexistent_k8v4_test_model_path", *ok_args],
                capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 1)
            self.assertNotIn("[ERR] --kv-k8v4", r_ok.stdout, f"unexpected guard error for {ok_args}: {r_ok.stdout}")
            self.assertFalse(r_ok.stdout.startswith("Usage: voltasm "), f"unexpected Usage for {ok_args}: {r_ok.stdout}")


if __name__ == "__main__":
    unittest.main()
