; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_fa_verify_hmma_fp4_sm70.asm - Clean-Room Volta SM70 (GV100) SASS
;   Cooperative GQA-6 Single-Pass HMMA.884.F32.F32 Asymmetric FP4-NoPE Verify
;   FlashDecode (D=256, 6:1 GQA, 512K Mode)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> native SM70 SASS.
; Derived strictly from first principles & Volta GV100 hardware laws
; (docs/VOLTA_SM70_HARDWARE_LAWS.md). Assembles both standalone and via
; %include after sass_sm70.inc (100% FAVFP4_-prefixed local macros/constants,
; zero symbol/macro collisions alongside all other engine kernel modules).
;
; Kernel: k_fa_verify_hmma_fp4_nope_sm70
;   Topology T14-Bc32 (Single-Pass Br=48, Bc=32, D=256, 0 B O_f32 SMEM):
;     - Grid:   (2, split_k, 1)  [ctaid.x = kh in 0..1, ctaid.y = split_id]
;     - Block:  384 threads (12 warps = 6 GQA Q-heads x 2 D-halves of 128)
;               qh_loc = warp_id >> 1 (0..5), dh = warp_id & 1 (0..1)
;     - Regs:   96  (MaxR = R91 <= 92 Volta ITS safe floor)
;     - SMEM:   0xFA00 (64,000 B = 62.50 KiB <= 64.00 KiB uniform 0x11 carveout)
;               1 CTA/SM (12 warps/SM), ZERO 96/32 repartitioning!
;     - L0I$:   Inner KV tile loop strictly < 768 slots (12 KiB, Law 5)
;     - VRAM:   0 B extra VRAM (fits inside existing ACT_SK_OFF)
;
; Asymmetric FP4-NoPE KV Layout (100% match with k_pr7_kv_pack_fp4_nope_sm70):
;   - K RoPE dims [0..63]:    Q8_0_64  ([max_seq, 2, 64]  s8  + [max_seq, 2]    f32)
;   - K NoPE dims [64..255]:  FP4-E2M1 ([max_seq, 2, 96]  u8  + [max_seq, 2, 6] f16, g=32)
;   - V all  dims [0..255]:   FP4-E2M1 ([max_seq, 2, 128] u8  + [max_seq, 2, 8] f16, g=32)
;   - --kv-v-center: compatible analytically via k_flash_decode_q8_0_64_red_sm70
;     (adds +mu[kh, d] once after 1/l merge and strictly before sigmoid(gate)).
;
; Key Features:
;   1. 1x HBM2 KV read (10.0 KiB/tile/kh) across all 6 GQA heads x B=1..8 verify
;      tokens (flat latency across B=1..8; eliminates 48x redundant KV loads).
;   2. Zero-divergence 12-warp SMSP-balanced cooperative KV loader/unpacker:
;        - Warps  0..3  (4w): V FP4-E2M1    (4 tok/thr, LDG.E.64.EF + L1 u16 sc)
;        - Warps  4..9  (6w): K NoPE FP4    (2 tok/thr, LDG.E.64.EF + L1 u16 sc)
;        - Warps 10..11 (2w): K RoPE Q8_0   (2 tok/thr, LDG.E.128.EF; w10 f32 sc)
;      Every SMSP (w % 4) receives exactly 1 V warp + 2 K warps; 0 idle warps!
;   3. Software-pipelined next-tile KV prefetch overlapped behind PV HMMA.884
;      (barriers B0/B1 in-flight; PV uses strictly B2/B3), reusing dead S regs.
;   4. 23-op byte-parallel SWAR FP4-E2M1 -> FP16 unpack (ZERO SHFL!) with exact
;      binary16 scale clamp |sc| <= 10912.0h (6*10912 = 65472 <= 65504, NaN->0)
;      and non-FTZ HMUL2 (preserves FP16 subnormal scales bit-identically).
;   5. Exact zero-rounding Q8_0_64 -> FP16 unpack (XOR 0x80 + PRMT +8.0h +
;      HADD2 -9.0h = q_s8/128.0 for all 256 s8 values incl. -128); K_rope_sc
;      applied strictly in FP32 post-HMMA.884 with NaN->0 guard (no FP16 clamp).
;   6. Full 64-bit IMAD.WIDE.U32 addressing on pos=0..524,287+ (>4 GiB VA safe).
;   7. 100% 1-way (0-bank-conflict) XOR swizzles on all 5 SMEM arrays.
;   8. 32-lane split softmax (4 EX2/lane), deferred l_row warp reduction ONCE in
;      epilogue, and VOTE.ANY skip of O-rescale when corr == 1.0f.
;
; SMEM Layout (0xFA00 = 64,000 B = 62.50 KiB, 256B-aligned):
;   0x0000 .. 0x5FFF : Q_f16[6][8][256]   f16  (24,576 B, col16 ^ (row & 7))
;   0x6000 .. 0x9FFF : K_f16[32][256]     f16  (16,384 B, col16^((c16>>3)&1)^s_k)
;                      aliased post-S_red BAR by:
;   0x6000 .. 0x6BFF : P_f16[6][8][32]    f16  ( 3,072 B, col8 ^ sw_p)
;   0xA000 .. 0xDFFF : V_f16[32][256]     f16  (16,384 B, col16^(c16>>4)^(p&3), sb^(c16>>3))
;   0xE000 .. 0xF7FF : S_red[6][8][32]    f32  ( 6,144 B, col2 ^ ((row & 1)<<1))
;   0xF800 .. 0xF87F : K_rope_sc[32]      f32  (   128 B, 1-way broadcast LDS.64)
;   0xF880 .. 0xF93F : corr[6][8]         f32  (   192 B, linear)
;   0xF940 .. 0xF94F : meta[4]            u32  (    16 B: {B, split_k, split_id, p_start})
;   0xF950 .. 0xF9FF : pad                u8   (   176 B)
;
; cbuf0 Parameter ABI (100% drop-in compatible with fill_kv_fp4_ptrs @ 0x170,
; k_pr7_flash_decode_q8rope_fp4nope_sm70, and k_flash_decode_q8_0_64_red_sm70):
;   Offset | Type | Name             | Description
;   -------+------+------------------+------------------------------------------
;   0x160  | u64  | sk_buf_va        | O_part[slot,256] f32; ml_part +sk*98304
;   0x168  | u64  | q_f32_va         | [B, 12, 256] f32 (post-RMSNorm + RoPE64)
;   0x170  | u64  | kv_k_rope_q8_va  | [MAX_SEQ, 2, 64]  s8  (128 B/pos)
;   0x178  | u64  | kv_k_rope_sc_va  | [MAX_SEQ, 2]      f32 (  8 B/pos)
;   0x180  | u64  | kv_k_nope_fp4_va | [MAX_SEQ, 2, 96]  u8  (192 B/pos)
;   0x188  | u64  | kv_k_nope_sc_va  | [MAX_SEQ, 2, 6]   f16 ( 24 B/pos)
;   0x190  | u64  | kv_v_fp4_va      | [MAX_SEQ, 2, 128] u8  (256 B/pos)
;   0x198  | u64  | kv_v_sc_va       | [MAX_SEQ, 2, 8]   f16 ( 32 B/pos)
;   0x1a0  | u64  | state_va         | [+0]=start_pos, [+16]=B (0 -> use imm)
;   0x1a8  | u32  | split_k          | 0 -> 32; chunk = max(16, ceil((sp+B)/sk))
;   0x1ac  | u32  | start_pos_imm    | ignored when state_va != 0
;   0x1b0  | u32  | B_imm            | ignored when state_va != 0 (0->exit, <=8)
; ============================================================================

%ifndef SASS_SM70_INC
%define FAVFP4_STANDALONE 1
bits 64
default rel
%include "sass_sm70.inc"
section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:
%endif

; --- Local FAVFP4_ Constants (100% isolated namespace, zero collisions) ---
%ifndef FAVFP4_CONSTS_DEFINED
%define FAVFP4_CONSTS_DEFINED       1
%define FAVFP4_F32_ZERO             0x00000000
%define FAVFP4_F32_ONE              0x3f800000
%define FAVFP4_F32_8                0x41000000  ; +8.0f = 128.0 / sqrt(256.0)
%define FAVFP4_F32_INV_128          0x3c000000  ; +1/128.0f (8.0 * 1/128 == 0.0625 exact)
%define FAVFP4_F32_INV_SQRT256      0x3d800000  ; +0.0625f = 1.0 / sqrt(256.0)
%define FAVFP4_F32_LOG2E            0x3fb8aa3b  ; +1.44269504f
%define FAVFP4_F32_NEG_150          0xc3160000  ; -150.0f (ex2(-150) == +0.0f exact)
%define FAVFP4_F32_NEG_INF          0xff800000  ; -inf
%define FAVFP4_F32_NEG_BIG          0xf1800000  ; -1.267e30f (safe sentinel for red)
%define FAVFP4_F32_F16_MAX          0x477fe000  ; +65504.0f
%define FAVFP4_F32_F16_MIN          0xc77fe000  ; -65504.0f
%define FAVFP4_F16X2_8              0x48004800  ; {+8.0h, +8.0h}
%define FAVFP4_F16X2_NEG_9          0xc880c880  ; {-9.0h, -9.0h}
%define FAVFP4_F16X2_16384          0x74007400  ; {+16384.0h, +16384.0h} (E2M1 bias restore)
%define FAVFP4_F16_SC_MAX           0x00007154  ; +10912.0h (6 * 10912 = 65472 <= 65504)
%define FAVFP4_F16_INF              0x00007c00  ; +Inf.h (mag > 0x7c00 <=> NaN)
%define FAVFP4_REUSE_C              (1 << 60)

%define FAVFP4_SMEM_Q               0x0000
%define FAVFP4_SMEM_K               0x6000
%define FAVFP4_SMEM_P               0x6000      ; aliased over K after S_red BAR
%define FAVFP4_SMEM_V               0xA000
%define FAVFP4_SMEM_S               0xE000
%define FAVFP4_SMEM_KSC             0xF800      ; K_rope_sc[32] f32 (128 B)
%define FAVFP4_SMEM_CORR            0xF880      ; corr[6][8] f32 (192 B)
%define FAVFP4_SMEM_META            0xF940      ; meta[4] u32 (16 B)
%define FAVFP4_SMEM_BYTES           0xFA00      ; 64,000 B = 62.50 KiB <= 64 KiB
%endif

global k_fa_verify_hmma_fp4_nope_sm70

; Pad to 256-byte alignment relative to kernel entry (safe standalone & included)
%macro FAVFP4_PAD_256 0
    %rep 16
        %if (($ - k_fa_verify_hmma_fp4_nope_sm70) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL (A.reuse & B.reuse on steps 0..2)
%macro FAVFP4_HMMA_RC4 5
    ; args: C_base8, A2, B2, ctrl_step0, ctrl_step3
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.ROW (A.reuse & B.reuse on steps 0..2)
%macro FAVFP4_HMMA_RR4 5
    ; args: C_base8, A2, B2, ctrl_step0, ctrl_step3
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Clamp 4 FP32 regs to [-65504, +65504] with NaN->0 guard, convert & pack to 2 half2 regs.
; Uses XU barriers B0..B3 (all drained before returning). Scratch preds: P1..P4.
; Args: f0, f1, f2, f3, dst_h01, dst_h23, r_max, r_min
%macro FAVFP4_CLAMP_PACK4_F16 8
    S_FSETP_R           CMP_EQ, P1, %1, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %2, %2, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %3, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P4, %4, %4, CTRL_ALU(1)
    S_FMIN_R            %1, %1, %7, CTRL_ALU(1)
    S_FMIN_R            %2, %2, %7, CTRL_ALU(1)
    S_FMIN_R            %3, %3, %7, CTRL_ALU(1)
    S_FMIN_R            %4, %4, %7, CTRL_ALU(3)         ; FMNMX->FMNMX >= 6c
    S_FMAX_R            %1, %1, %8, CTRL_ALU(1)
    S_FMAX_R            %2, %2, %8, CTRL_ALU(1)
    S_FMAX_R            %3, %3, %8, CTRL_ALU(1)
    S_FMAX_R            %4, %4, %8, CTRL_ALU(4)
    S_NOP               CTRL_ALU(1)                     ; P1..P4 all >= 12c, %1..%4 >= 5c
    S_FSEL_R            %1, %1, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            %2, %2, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            %3, %3, RZ, P3, CTRL_ALU(1)
    S_FSEL_R            %4, %4, RZ, P4, CTRL_ALU(6)     ; FSEL->F2F >= 9c (matches PR #30)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 4)
%endmacro

; Clamp binary16 scale (low 16 bits of src_u16) to |sc| <= 10912.0h (NaN -> +0.0h)
; and broadcast to FP16x2 {sc_h, sc_h}. Bit-exact for every finite |sc| <= 10912.0h
; (including all subnormals and +-0.0h). Uses scratch R84, R85, P1, P2.
; Args: src_u16, dst_h2
%macro FAVFP4_CLAMP_F16_SC_H2 2
    S_LOP3_I            R84, %1, 0x00007fff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R85, %1, 0x00008000, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P1, R84, FAVFP4_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R84, FAVFP4_F16_INF,    CTRL_YLD(12)
    S_SEL_I             R84, R84, FAVFP4_F16_SC_MAX, P1, CTRL_ALU(6)
    S_LOP3_R            R84, R85, R84, LOP3_OR, CTRL_ALU(6)
    S_SEL_R             %2,  RZ,  R84, P2, CTRL_ALU(6)  ; SEL->PRMT >= 6c (hidden behind B5)
    S_PRMT_I            %2,  %2,  0x1010, RZ, CTRL_ALU(1) ; {sc_h, sc_h}
%endmacro

; 23-op byte-parallel SWAR unpack of 1 packed u32 (8 OCP FP4-E2M1 nibbles) ->
; 4 scaled FP16x2 regs (dst_base4..dst_base4+3). ZERO SHFL! Non-FTZ HMUL2!
; Overlaps SWAR nibble shift/mask behind wait_mask (drains before writing dst).
; Clobbers: R74, R84, R85, dst_base4..dst_base4+3.
; Args: src_u32, dst_base4, r_16384h2, r_sch2, wait_mask_on_prmt0, stall_last
%macro FAVFP4_UNPACK_8_E2M1 6
    S_SHL_I             R84, %1, 1, CTRL_ALU(1)
    S_SHL_I             R74, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R85, %1, 3, CTRL_ALU(6)
    S_LOP3_I            R84, R84, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R85, R85, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R84, R74, 0x80808080, R84, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R85, %1,  0x80808080, R85, LOP3_AB_OR_C, CTRL_ALU(6)
    S_PRMT_I            (%2+0), R84, 0x4400, R85, CTRL_WAIT(%5, 1)
    S_PRMT_I            (%2+1), R84, 0x5511, R85, CTRL_ALU(1)
    S_PRMT_I            (%2+2), R84, 0x6622, R85, CTRL_ALU(1)
    S_PRMT_I            (%2+3), R84, 0x7733, R85, CTRL_ALU(6)
    S_LOP3_I            (%2+0), (%2+0), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+1), (%2+1), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+2), (%2+2), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+3), (%2+3), 0xff00ff00, LOP3_AND, CTRL_ALU(6)
    S_HMUL2_R           (%2+0), (%2+0), %3, (CTRL_ALU(1) | CTRL_REUSE_B) ; exact [-6, +6]
    S_HMUL2_R           (%2+1), (%2+1), %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+2), (%2+2), %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+3), (%2+3), %3, CTRL_ALU(9)
    S_HMUL2_R           (%2+0), (%2+0), %4, (CTRL_ALU(1) | CTRL_REUSE_B) ; * sc_h2 (non-FTZ)
    S_HMUL2_R           (%2+1), (%2+1), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+2), (%2+2), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+3), (%2+3), %4, CTRL_ALU(%6)
%endmacro

; Unpack 16 signed int8 bytes (4 u32 regs src0..src3) -> 8 exact FP16x2 regs (dst0..dst7)
; representing q_s8 / 128.0 in [-1.0, +127/128]. Uses R58=+8.0h, R59=-9.0h.
; Zero SHFL, zero rounding error for all 256 s8 values including -128!
; Args: src_base4, dst_base8, wait_mask_on_first, stall_on_last_hadd2
%macro FAVFP4_UNPACK16_S8_TO_H2 4
    S_LOP3_I            (%1+0), (%1+0), 0x80808080, LOP3_XOR, CTRL_WAIT(%3, 1)
    S_LOP3_I            (%1+1), (%1+1), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+2), (%1+2), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+3), (%1+3), 0x80808080, LOP3_XOR, CTRL_ALU(2)
    S_PRMT_I            (%2+0), (%1+0), 0x5150, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+1), (%1+0), 0x5352, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+2), (%1+1), 0x5150, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+3), (%1+1), 0x5352, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+4), (%1+2), 0x5150, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+5), (%1+2), 0x5352, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+6), (%1+3), 0x5150, R58, (CTRL_ALU(1) | FAVFP4_REUSE_C)
    S_PRMT_I            (%2+7), (%1+3), 0x5352, R58, CTRL_ALU(1)
    S_HADD2_R           (%2+0), (%2+0), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+1), (%2+1), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+2), (%2+2), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+3), (%2+3), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+4), (%2+4), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+5), (%2+5), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+6), (%2+6), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+7), (%2+7), R59, CTRL_ALU(%4)
%endmacro

; Issue zero-divergence 12-warp cooperative 32-token FP4-NoPE KV prefetch for tile
; starting at p_base_reg (< R51=p_end_cta). Leaves B0 (K) and B1 (V) in-flight!
;   - Warps  0..3  (4w): V_fp4 (4x8B .EF) + V_sc (4x2B L1)      -> B1, R32..R43
;   - Warps  4..9  (6w): K_nope_fp4 (2x8B .EF) + sc (2x2B L1)   -> B0, R32..R35, R40..R41
;   - Warps 10..11 (2w): K_rope_q8 (2x16B .EF) + w10 f32 sc     -> B0, R32..R40
; Clobbers: R32..R43, R84..R88, P1..P4. Preserves R76..R81 pointers & tile strides.
; Args: p_base_reg, unique_label_suffix
%macro FAVFP4_ISSUE_KV_PREFETCH 2
    S_ISUB_R            R84, R51, %1, CTRL_ALU(6)       ; rem = p_end_cta - p_base (>= 1)
    S_ISETP_U32_I       CMP_LT, P1, R55, 4, CTRL_YLD(13) ; warps 0..3? (warp-uniform!)
    S_BRA               .favfp4_pf_kn_%2, PRED_NP1, CTRL_ALU(5)

    ; Warps 0..3 (tid 0..127): 4 tokens/thr of V_fp4 (128B/row coalesced) + V_sc
    S_SHF_R_U32_I       R85, R53, 4, CTRL_ALU(4)        ; p_loc = tid >> 4 (0..7)
    S_IADD3_I           R86, R85, 8,  RZ, CTRL_ALU(1)
    S_IADD3_I           R87, R85, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R85, 24, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R85, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R86, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R87, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R88, R84, CTRL_ALU(1)
    ; Zero targets before predicated LDGs (hides P1..P4 latency >= 14c!)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(1)
    S_MOV_I             R42, 0, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(2)
    S_LDG_E_64_EF       R32, R76, 0,    CTRL_WR(1, 1), PRED_P1
    S_LDG_E_64_EF       R34, R76, 2048, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_64_EF       R36, R76, 4096, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_64_EF       R38, R76, 6144, CTRL_WR(1, 1), PRED_P4
    S_LDG_E_U16         R40, R78, 0,    CTRL_WR(1, 1), PRED_P1
    S_LDG_E_U16         R41, R78, 256,  CTRL_WR(1, 1), PRED_P2
    S_LDG_E_U16         R42, R78, 512,  CTRL_WR(1, 1), PRED_P3
    S_LDG_E_U16         R43, R78, 768,  CTRL_WR(1, 2), PRED_P4
    S_BRA               .favfp4_pf_done_%2, PRED_PT, CTRL_ALU(5)

.favfp4_pf_kn_%2:
    S_ISETP_U32_I       CMP_LT, P1, R55, 10, CTRL_YLD(13) ; warps 4..9? (warp-uniform!)
    S_BRA               .favfp4_pf_kr_%2, PRED_NP1, CTRL_ALU(5)

    ; Warps 4..9 (6w): 2 tokens/thr of K_nope_fp4 (32B sector coalesced) + K_nope_sc
    S_IADD3_I           R85, R55, -4, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(3)        ; lane >> 2 (0..7)
    S_LOP3_I            R85, R85, 1, LOP3_AND, CTRL_ALU(6) ; w_sub (0 or 1)
    S_IMAD_I            R85, R85, 8, R86, CTRL_ALU(6)   ; p_loc (0..15)
    S_IADD3_I           R86, R85, 16, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R85, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R86, R84, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_YLD(8)             ; P1, P2 >= 14c!
    S_LDG_E_64_EF       R32, R76, 0,    CTRL_WR(0, 1), PRED_P1
    S_LDG_E_64_EF       R34, R76, 3072, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_U16         R40, R78, 0,    CTRL_WR(0, 1), PRED_P1
    S_LDG_E_U16         R41, R78, 384,  CTRL_WR(0, 2), PRED_P2
    S_BRA               .favfp4_pf_done_%2, PRED_PT, CTRL_ALU(5)

.favfp4_pf_kr_%2:
    ; Warps 10..11 (2w): 2 tokens/thr of K_rope_q8 (64B/row coalesced) + w10 K_rope_sc
    S_IADD3_I           R85, R55, -10, RZ, CTRL_ALU(1)  ; w_sub (0 or 1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(6)        ; lane >> 2 (0..7)
    S_IMAD_I            R85, R85, 8, R86, CTRL_ALU(6)   ; p_loc (0..15)
    S_IADD3_I           R86, R85, 16, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R85, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R86, R84, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R54, R84, CTRL_ALU(1) ; lane < rem (w10 K_rope_sc)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(5)             ; P1..P3 >= 14c!
    S_LDG_E_128_EF      R32, R76, 0,    CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_EF      R36, R76, 2048, CTRL_WR(0, 1), PRED_P2
    S_ISETP_U32_I       CMP_EQ, P4, R55, 10, CTRL_YLD(13) ; warp-uniform!
    S_BRA               .favfp4_pf_done_%2, PRED_NP4, CTRL_ALU(5)
    S_LDG_E             R40, R78, 0, CTRL_WR(0, 2), PRED_P3

.favfp4_pf_done_%2:
%endmacro

; Exact 64-dim (8x k8) QK^T group accumulate using double-buffered LDS.128 ping-pong
; Args: acc_base8, q_imm_off, k_imm_off, sk_reg, loop_lbl
; Expects: R84 = q_row_dh_base, R85 = k_row_dh_base, R86 = t_qp (0..7)
; Uses: R60..R67 (buf 0), R68..R75 (buf 1), R88 = k8, R89..R91 = addr/tmp, B0 & B1
%macro FAVFP4_QK_GROUP_64 5
    S_MOV_I             (%1+0), 0, CTRL_ALU(1)
    S_MOV_I             (%1+1), 0, CTRL_ALU(1)
    S_MOV_I             (%1+2), 0, CTRL_ALU(1)
    S_MOV_I             (%1+3), 0, CTRL_ALU(1)
    S_MOV_I             (%1+4), 0, CTRL_ALU(1)
    S_MOV_I             (%1+5), 0, CTRL_ALU(1)
    S_MOV_I             (%1+6), 0, CTRL_ALU(1)
    S_MOV_I             (%1+7), 0, CTRL_ALU(1)
    S_MOV_I             R88, 0, CTRL_ALU(6)             ; k8 = 0, 2, 4, 6

    ; Issue first prefetch k8=0 into buf0 (R60..R63 = Q, R64..R67 = K) on B0
    S_SHF_R_U32_2R      R89, RZ, 28, R86, CTRL_ALU(1)   ; (0 ^ t_qp) << 4
    S_SHF_R_U32_2R      R90, RZ, 28, %4,  CTRL_ALU(4)   ; (0 ^ sk) << 4
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1)
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2)

.%5_lp:
    S_IADD3_I           R91, R88, 1, RZ, CTRL_WAIT(1, 4) ; wait B0 (buf0 ready, R89/R90 free)
    S_LOP3_R            R89, R91, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R91, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R68, R89, %2, CTRL_WR(1, 1)     ; k8+1 Q -> buf1 (B1)
    S_LDS_128           R72, R90, %3, CTRL_WR(1, 2)     ; k8+1 K -> buf1 (B1)

    FAVFP4_HMMA_RC4     %1, R60, R64, CTRL_ALU(2), CTRL_ALU(2)
    FAVFP4_HMMA_RC4     %1, R62, R66, CTRL_ALU(2), CTRL_ALU(2)

    S_IADD3_I           R88, R88, 2, RZ, CTRL_ALU(4)    ; k8 += 2
    S_ISETP_U32_I       CMP_LT, P0, R88, 8, CTRL_WAIT(2, 4) ; wait B1 (buf1 ready, R89/R90 free)
    S_LOP3_R            R89, R88, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R88, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)  ; P0 >= 21c!
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1), PRED_P0
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2), PRED_P0

    FAVFP4_HMMA_RC4     %1, R68, R72, CTRL_ALU(2), CTRL_ALU(2)
    FAVFP4_HMMA_RC4     %1, R70, R74, CTRL_ALU(2), CTRL_ALU(2)

    S_BRA               .%5_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)                 ; 0-cyc no-op at exit (clears static B0)
%endmacro

; ============================================================================
; k_fa_verify_hmma_fp4_nope_sm70
; ============================================================================
align 256
k_fa_verify_hmma_fp4_nope_sm70:
    ; --- Phase 0: Thread/CTA IDs, Parameters & Split-K Slice ---
    S_S2R               R53, SR_TID_X,   CTRL_WR(0, 1)  ; tid (0..383)
    S_S2R               R56, SR_CTAID_X, CTRL_WR(1, 1)  ; kh  (0..1)
    S_S2R               R84, SR_CTAID_Y, CTRL_WR(2, 1)  ; split_id
    S_S2R               R54, SR_LANEID,  CTRL_WR(3, 1)  ; lane (0..31)

    S_MOV_C0            R86, 0x1a0, CTRL_ALU(1)         ; state_va lo
    S_MOV_C0            R87, 0x1a4, CTRL_ALU(1)         ; state_va hi
    S_MOV_C0            R52, 0x1ac, CTRL_ALU(1)         ; start_pos_imm
    S_MOV_C0            R85, 0x1b0, CTRL_ALU(1)         ; B_imm
    S_MOV_C0            R88, 0x1a8, CTRL_ALU(6)         ; split_k

    S_LOP3_R            R89, R86, R87, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R88, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R89, 0, CTRL_YLD(12)
    S_LDG_E             R52, R86, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (B4)
    S_LDG_E             R85, R86, 16, CTRL_WR(4, 2), PRED_P0 ; B (B4)
    S_SEL_I             R88, R88, 32, P1, CTRL_WAIT(15, 6)   ; split_k (0->32), wait B0..B3

    S_SHF_R_U32_I       R55, R53, 5, CTRL_ALU(1)        ; warp_id (0..11)
    S_ISETP_U32_I       CMP_EQ, P0, R85, 0, CTRL_WAIT_YLD(16, 13) ; wait B4!
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R85, 8, CTRL_YLD(13)
    S_SEL_I             R85, R85, 8, P0, CTRL_ALU(6)    ; clamp B <= 8

    ; max_end (R89) = start_pos + B; chunk (R90) = max(16, ceil(max_end / split_k))
    ; Exact for all pos=0..524,287+ and matches k_flash_decode_q8_0_64_red_sm70 bit-for-bit!
    S_IADD3_R           R89, R52, R85, RZ, CTRL_ALU(4)  ; max_end
    S_IADD3_R           R60, R89, R88, RZ, CTRL_ALU(4)  ; max_end + split_k
    S_IADD3_I           R60, R60, -1,  RZ, CTRL_ALU(4)  ; n_adj = max_end + split_k - 1
    S_IADD3_I           R61, R60, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R88, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R61, R61, 0xcb400000, CTRL_ALU(1) ; float(n_adj)
    S_FADD_I            R62, R62, 0xcb400000, CTRL_ALU(6) ; float(split_k)
    S_MUFU              MUFU_RCP, R62, R62, CTRL_WR(0, 4) ; rcp(split_k) (B0)
    S_FMUL_R            R61, R61, R62, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        R90, R61, CTRL_WR(1, 4)           ; q = round(n_adj/sk) (B1)
    S_IMAD_R            R63, R90, R88, RZ, CTRL_WAIT(2, 6) ; q * sk
    S_ISETP_U32_R       CMP_GT, P0, R63, R60, CTRL_YLD(13)
    S_IADD3_I           R90, R90, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IADD3_I           R61, R90, 1,  RZ, CTRL_ALU(6)     ; q + 1
    S_IMAD_R            R63, R61, R88, RZ, CTRL_ALU(6)    ; (q+1) * sk
    S_ISETP_U32_R       CMP_LE, P0, R63, R60, CTRL_YLD(13)
    S_SEL_R             R90, R61, R90, P0, CTRL_ALU(6)    ; exact ceil(max_end/sk)
    S_ISETP_U32_I       CMP_GE, P0, R90, 16, CTRL_YLD(13)
    S_SEL_I             R90, R90, 16, P0, CTRL_ALU(6)     ; chunk >= 16

    S_IMAD_R            R50, R84, R90, RZ, CTRL_ALU(6)    ; p_start = split_id * chunk
    S_ISETP_U32_R       CMP_GE, P0, R50, R89, CTRL_YLD(13) ; CTA-wide early exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R51, R50, R90, RZ, CTRL_ALU(4)    ; p_start + chunk
    S_ISETP_U32_R       CMP_LT, P0, R51, R89, CTRL_YLD(13)
    S_SEL_R             R51, R51, R89, P0, CTRL_ALU(6)    ; p_end_cta = min(p_start+chunk, max_end)

    ; Save {B, split_k, split_id, p_start} in SMEM 0xF940 (tid == 0)
    S_MOV_R             R60, R85, CTRL_ALU(1)
    S_MOV_R             R61, R88, CTRL_ALU(1)
    S_MOV_R             R62, R84, CTRL_ALU(1)
    S_MOV_R             R63, R50, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(12)
    S_STS_128           RZ, FAVFP4_SMEM_META, R60, CTRL_RD(5, 2), PRED_P0

    ; --- Cooperative Q_f32 -> clamped Q_f16 Load into SMEM 0x0000..0x5FFF ---
    ; 12 warps x 4 rows = 48 rows (qh_loc = warp_id>>1, t = (warp_id&1)*4 + k)
    ; Swizzle: col16_swiz = lane ^ t (100% 1-way on both STS.128 & QK LDS.128!)
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)        ; qh_loc (0..5)
    S_LOP3_I            R87, R55, 1, LOP3_AND, CTRL_ALU(6) ; dh (0..1)
    S_IMAD_I            R88, R56, 6, R86, CTRL_ALU(1)   ; qh = kh*6 + qh_loc (0..11)
    S_IMAD_I            R87, R87, 4, RZ,  CTRL_ALU(1)   ; t_base = dh * 4 (0 or 4)
    S_MOV_I             R72, FAVFP4_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R73, FAVFP4_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R84, 0, CTRL_WAIT(32, 6)        ; k = 0..3, drain meta STS B5

.favfp4_qlp:
    S_ISETP_U32_I       CMP_GE, P0, R84, 4, CTRL_YLD(13)
    S_BRA               .favfp4_qdone, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R89, R87, R84, RZ, CTRL_ALU(6)  ; t = t_base + k (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R89, R85, CTRL_ALU(1) ; t < B? (warp-uniform!)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_YLD(10)            ; P0 >= 14c
    S_BRA               .favfp4_qst, PRED_NP0, CTRL_ALU(5)

    ; 64-bit Q pointer: q_f32_va + (t*3072 + qh*256 + lane*8) * 4
    S_IMAD_I            R90, R89, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R88, 256, R90, CTRL_ALU(4)
    S_IMAD_I            R90, R54, 8,   R90, CTRL_ALU(1)
    S_MOV_C0            R76, 0x168, CTRL_ALU(1)
    S_MOV_C0            R77, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R90, 4, R76, CTRL_ALU(6)
    S_LDG_E_128         R60, R76, 0,  CTRL_WR(0, 1)     ; q[0..3] (B0)
    S_LDG_E_128         R64, R76, 16, CTRL_WR(4, 2)     ; q[4..7] (B4; distinct from F2F B0..B3)
    S_NOP               CTRL_WAIT(1, 1)
    FAVFP4_CLAMP_PACK4_F16 R60, R61, R62, R63, R68, R69, R72, R73
    S_NOP               CTRL_WAIT(16, 1)
    FAVFP4_CLAMP_PACK4_F16 R64, R65, R66, R67, R70, R71, R72, R73

.favfp4_qst:
    S_IMAD_I            R90, R86, 8, R89, CTRL_ALU(1)
    S_LOP3_R            R91, R54, R89, LOP3_XOR, CTRL_ALU(6) ; col16_swiz = lane ^ t
    S_SHF_R_U32_2R      R90, RZ, 23, R90, CTRL_ALU(1)        ; row * 512
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(4)        ; col16_swiz * 16
    S_IADD3_R           R90, R90, R91, RZ, CTRL_ALU(6)
    S_STS_128           R90, FAVFP4_SMEM_Q, R68, CTRL_RD(5, 2)
    S_IADD3_I           R84, R84, 1, RZ, CTRL_WAIT(32, 6)    ; wait B5 before next k
    S_BRA               .favfp4_qlp, PRED_PT, CTRL_ALU(5)

.favfp4_qdone:
    ; Initialize FP32 O[0..31] = 0, softmax state, and Q8 unpack constants
    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, FAVFP4_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R48, FAVFP4_F32_NEG_INF, CTRL_ALU(1) ; m_row = -inf
    S_MOV_I             R49, FAVFP4_F32_ZERO,    CTRL_ALU(1) ; l_part = 0.0f
    S_MOV_I             R58, FAVFP4_F16X2_8,     CTRL_ALU(1) ; +8.0h
    S_MOV_I             R59, FAVFP4_F16X2_NEG_9, CTRL_ALU(1) ; -9.0h
    S_MOV_I             R76, 0, CTRL_ALU(1)
    S_MOV_I             R77, 0, CTRL_ALU(1)
    S_MOV_I             R78, 0, CTRL_ALU(1)
    S_MOV_I             R79, 0, CTRL_ALU(1)
    S_MOV_I             R80, 0, CTRL_ALU(1)                  ; tile_stride_0
    S_MOV_I             R81, 0, CTRL_ALU(1)                  ; tile_stride_1

    ; Initialize persistent 64-bit KV pointers (R76:R77, R78:R79) + tile strides (R80, R81)
    ; 100% IMAD.WIDE.U32 directly on p_glob0 (safe across >4 GiB VA wrap & pos=524,287+!)
    S_ISETP_U32_I       CMP_LT, P0, R55, 4, CTRL_YLD(13)     ; warps 0..3 (V)?
    S_BRA               .favfp4_ptr_kn, PRED_NP0, CTRL_ALU(5)

    ; Warps 0..3: V_fp4 (256 B/pos, tile +8192) & V_sc (32 B/pos, tile +1024)
    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)             ; p_loc = tid >> 4 (0..7)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4)  ; vec16 = tid & 15 (0..15)
    S_IADD3_R           R84, R50, R84, RZ, CTRL_ALU(1)       ; p_glob0 = p_start + p_loc
    S_SHF_R_U32_I       R86, R85, 1, CTRL_ALU(6)             ; g32 = vec16 >> 1 (0..7)
    S_IMAD_I            R87, R56, 128, RZ, CTRL_ALU(1)       ; kh * 128
    S_IMAD_I            R88, R56, 16,  RZ, CTRL_ALU(4)       ; kh * 16
    S_IMAD_I            R87, R85, 8, R87, CTRL_ALU(1)        ; loc_v   = kh*128 + vec16*8
    S_IMAD_I            R88, R86, 2, R88, CTRL_ALU(1)        ; loc_vsc = kh*16 + g32*2
    S_MOV_C0            R76, 0x190, CTRL_ALU(1)              ; kv_v_fp4_va
    S_MOV_C0            R77, 0x194, CTRL_ALU(1)
    S_MOV_C0            R78, 0x198, CTRL_ALU(1)              ; kv_v_sc_va
    S_MOV_C0            R79, 0x19c, CTRL_ALU(1)
    S_MOV_I             R80, 8192,  CTRL_ALU(1)              ; 32 * 256 B
    S_MOV_I             R81, 1024,  CTRL_ALU(6)              ; 32 * 32 B
    S_IMAD_WIDE_U32_I   R76, R84, 256, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R84, 32,  R78, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R87, 1,   R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R88, 1,   R78, CTRL_ALU(6)
    S_BRA               .favfp4_ptr_done, PRED_PT, CTRL_ALU(5)

.favfp4_ptr_kn:
    S_ISETP_U32_I       CMP_LT, P0, R55, 10, CTRL_YLD(13)    ; warps 4..9 (K_nope)?
    S_BRA               .favfp4_ptr_kr, PRED_NP0, CTRL_ALU(5)

    ; Warps 4..9: K_nope_fp4 (192 B/pos, tile +6144) & K_nope_sc (24 B/pos, tile +768)
    S_IADD3_I           R84, R55, -4, RZ, CTRL_ALU(4)        ; w_kn (0..5)
    S_SHF_R_U32_I       R85, R84, 1, CTRL_ALU(1)             ; kn_grp = w_kn >> 1 (0..2)
    S_LOP3_I            R84, R84, 1, LOP3_AND, CTRL_ALU(1)   ; w_sub  = w_kn & 1 (0..1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)             ; lane >> 2 (0..7)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(5)   ; v4 = lane & 3 (0..3)
    S_IMAD_I            R84, R84, 8, R86, CTRL_ALU(1)        ; p_loc (0..15)
    S_SHF_R_U32_I       R88, R87, 1, CTRL_ALU(5)             ; v4 >> 1 (0..1)
    S_IADD3_R           R84, R50, R84, RZ, CTRL_ALU(1)       ; p_glob0
    S_IMAD_I            R89, R56, 96, RZ, CTRL_ALU(1)        ; kh * 96
    S_IMAD_I            R90, R56, 12, RZ, CTRL_ALU(4)        ; kh * 12
    S_IMAD_I            R89, R85, 32, R89, CTRL_ALU(1)       ; + kn_grp * 32
    S_IMAD_I            R90, R85, 4,  R90, CTRL_ALU(4)       ; + kn_grp * 4
    S_IMAD_I            R89, R87, 8,  R89, CTRL_ALU(1)       ; loc_kn = + v4 * 8
    S_IMAD_I            R90, R88, 2,  R90, CTRL_ALU(1)       ; loc_knsc = + (v4>>1) * 2
    S_MOV_C0            R76, 0x180, CTRL_ALU(1)              ; kv_k_nope_fp4_va
    S_MOV_C0            R77, 0x184, CTRL_ALU(1)
    S_MOV_C0            R78, 0x188, CTRL_ALU(1)              ; kv_k_nope_sc_va
    S_MOV_C0            R79, 0x18c, CTRL_ALU(1)
    S_MOV_I             R80, 6144,  CTRL_ALU(1)              ; 32 * 192 B
    S_MOV_I             R81, 768,   CTRL_ALU(6)              ; 32 * 24 B
    S_IMAD_WIDE_U32_I   R76, R84, 192, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R84, 24,  R78, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R89, 1,   R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R90, 1,   R78, CTRL_ALU(6)
    S_BRA               .favfp4_ptr_done, PRED_PT, CTRL_ALU(5)

.favfp4_ptr_kr:
    ; Warps 10..11: K_rope_q8 (128 B/pos, tile +4096) & w10 K_rope_sc (8 B/pos, tile +256)
    S_IADD3_I           R84, R55, -10, RZ, CTRL_ALU(1)       ; w_sub (0 or 1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)             ; lane >> 2 (0..7)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(5)   ; v4 = lane & 3 (0..3)
    S_IMAD_I            R84, R84, 8, R86, CTRL_ALU(1)        ; p_loc (0..15)
    S_IMAD_I            R89, R56, 64, RZ, CTRL_ALU(5)        ; kh * 64
    S_IADD3_R           R84, R50, R84, RZ, CTRL_ALU(1)       ; p_glob0 (q8)
    S_IADD3_R           R85, R50, R54, RZ, CTRL_ALU(1)       ; p_glob_sc (lane)
    S_IMAD_I            R89, R87, 16, R89, CTRL_ALU(1)       ; loc_kr = kh*64 + v4*16
    S_IMAD_I            R90, R56, 4,  RZ,  CTRL_ALU(1)       ; loc_krsc = kh*4
    S_MOV_C0            R76, 0x170, CTRL_ALU(1)              ; kv_k_rope_q8_va
    S_MOV_C0            R77, 0x174, CTRL_ALU(1)
    S_MOV_C0            R78, 0x178, CTRL_ALU(1)              ; kv_k_rope_sc_va
    S_MOV_C0            R79, 0x17c, CTRL_ALU(1)
    S_MOV_I             R80, 4096,  CTRL_ALU(1)              ; 32 * 128 B
    S_MOV_I             R81, 256,   CTRL_ALU(6)              ; 32 * 8 B
    S_IMAD_WIDE_U32_I   R76, R84, 128, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R85, 8,   R78, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R89, 1,   R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R90, 1,   R78, CTRL_ALU(6)

.favfp4_ptr_done:
    ; Issue Tile-0 KV prefetch BEFORE Q_f16 BAR.SYNC to overlap DRAM latency early!
    FAVFP4_ISSUE_KV_PREFETCH R50, t0
    S_BAR_SYNC          CTRL_ALU(6)                          ; Q_f16 & meta visible to CTA

    ; ========================================================================
    ; MAIN INNER KV TILE LOOP (Bc = 32; strictly < 768 slots / 12 KiB L0I$!)
    ; Invariant on entry: p_tile (R50) < p_end_cta (R51); B0 (K) & B1 (V) hold
    ; the current tile's prefetched asymmetric FP4-NoPE KV data & scales.
    ; ========================================================================
.favfp4_tilelp:
    ; --- Phase 1: Zero-Divergence 12-Warp Cooperative KV Unpack (0 SHFL!) ---
    S_ISETP_U32_I       CMP_LT, P5, R55, 4, CTRL_ALU(1)      ; P5 = is_v (warps 0..3)
    S_ISETP_U32_I       CMP_GE, P0, R55, 10, CTRL_YLD(12)    ; P0 = is_kr (warps 10..11)
    S_BRA               .favfp4_upk_kr, PRED_P0, CTRL_ALU(5)
    S_BRA               .favfp4_upk_kn_setup, PRED_NP5, CTRL_ALU(5)

    ; Warps 0..3 (V_fp4): precompute 1-way swizzled V_f16 STS.64 addrs (-0x1000 pre-bias)
    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)             ; p_loc = tid >> 4 (0..7)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4)  ; vec16 = tid & 15
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)        ; p_loc * 512
    S_SHF_R_U32_2R      R87, RZ, 31, R85, CTRL_ALU(1)        ; c16_0 = vec16 * 2 (0..30)
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(4)   ; p_loc & 3
    S_SHF_R_U32_I       R90, R87, 3, CTRL_ALU(1)             ; c16_0 >> 3
    S_SHF_R_U32_I       R91, R87, 4, CTRL_ALU(4)             ; c16_0 >> 4 (0 or 1)
    S_LOP3_I            R90, R90, 1, LOP3_AND, CTRL_ALU(1)   ; sb_v0 = (c16_0 >> 3) & 1
    S_LOP3_R            R91, R87, R91, LOP3_XOR, CTRL_ALU(4) ; c16_0 ^ (c16_0 >> 4)
    S_LOP3_R            R91, R91, R88, LOP3_XOR, CTRL_ALU(4) ; cp_v0
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(1)        ; cp_v0 << 4
    S_SHF_R_U32_2R      R90, RZ, 29, R90, CTRL_ALU(4)        ; sb_v0 << 3
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R86, R86, (FAVFP4_SMEM_V - 0x1000), RZ, CTRL_ALU(4) ; v_st0 - 4096
    S_LOP3_I            R87, R86, 8,  LOP3_XOR, CTRL_ALU(1)  ; v_st1 - 4096
    S_LOP3_I            R88, R86, 16, LOP3_XOR, CTRL_ALU(1)  ; v_st2 - 4096
    S_LOP3_I            R89, R86, 24, LOP3_XOR, CTRL_ALU(1)  ; v_st3 - 4096
    S_MOV_I             R90, 4, CTRL_ALU(1)                  ; 4 tokens/thr
    S_MOV_I             R91, 0x1000, CTRL_ALU(1)             ; +8 rows * 512 B
    S_MOV_I             R82, FAVFP4_F16X2_16384, CTRL_WAIT(3, 4) ; wait B0|B1 (0-cyc for B0; clears CFG!)
    S_BRA               .favfp4_fp4_lp, PRED_PT, CTRL_ALU(5)

.favfp4_upk_kn_setup:
    ; Warps 4..9 (K_nope_fp4): precompute 1-way swizzled K_f16 STS.128 addrs (-0x2000 pre-bias)
    S_IADD3_I           R84, R55, -4, RZ, CTRL_ALU(4)        ; w_kn (0..5)
    S_SHF_R_U32_I       R85, R84, 1, CTRL_ALU(1)             ; kn_grp (0..2)
    S_LOP3_I            R84, R84, 1, LOP3_AND, CTRL_ALU(1)   ; w_sub (0..1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)             ; lane >> 2 (0..7)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(5)   ; v4 (0..3)
    S_IMAD_I            R84, R84, 8, R86, CTRL_ALU(1)        ; p_loc (0..15)
    S_IADD3_I           R85, R85, 1, RZ,  CTRL_ALU(1)        ; kn_grp + 1 (1..3)
    S_SHF_R_U32_2R      R87, RZ, 31, R87, CTRL_ALU(6)        ; 2 * v4 (R85 gap=7c, R87 gap=6c)
    S_IMAD_I            R87, R85, 8, R87, CTRL_ALU(1)        ; c16_0 = 8*(kn_grp+1) + 2*v4
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)        ; p_loc * 512
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(1)   ; p_loc & 3
    S_SHF_R_U32_I       R89, R84, 1, CTRL_ALU(4)             ; p_loc >> 1
    S_LOP3_I            R89, R89, 4, LOP3_AND, CTRL_ALU(1)   ; (p_loc >> 1) & 4
    S_LOP3_I            R85, R85, 1, LOP3_AND, CTRL_ALU(4)   ; (c16_0 >> 3) & 1
    S_LOP3_R            R89, R88, R89, LOP3_OR, CTRL_ALU(1)  ; s_k
    S_LOP3_R            R87, R87, R85, LOP3_XOR, CTRL_ALU(4) ; c16_0 ^ ((c16_0>>3)&1)
    S_LOP3_R            R87, R87, R89, LOP3_XOR, CTRL_ALU(4) ; cp_k0
    S_SHF_R_U32_2R      R87, RZ, 28, R87, CTRL_ALU(4)        ; cp_k0 << 4
    S_IADD3_R           R86, R86, R87, RZ, CTRL_ALU(4)
    S_IADD3_I           R86, R86, (FAVFP4_SMEM_K - 0x2000), RZ, CTRL_ALU(4) ; k_st0 - 8192
    S_LOP3_I            R87, R86, 16, LOP3_XOR, CTRL_ALU(1)  ; k_st1 - 8192
    S_MOV_I             R88, 0, CTRL_ALU(1)                  ; init unused regs
    S_MOV_I             R89, 0, CTRL_ALU(1)
    S_MOV_I             R90, 2, CTRL_ALU(1)                  ; 2 tokens/thr
    S_MOV_I             R91, 0x2000, CTRL_ALU(1)             ; +16 rows * 512 B
    S_MOV_I             R82, FAVFP4_F16X2_16384, CTRL_WAIT(3, 4) ; wait B0|B1 (0-cyc for B1; clears CFG!)

.favfp4_fp4_lp:
    ; Shared zero-divergence 23-op SWAR E2M1 unpack loop (P5=1: V 4w, P5=0: K_nope 6w)
    FAVFP4_CLAMP_F16_SC_H2 R40, R83                          ; clamp |sc| <= 10912.0h, NaN->0
    FAVFP4_UNPACK_8_E2M1   R32, R60, R82, R83, 32, 1         ; drains B5 on PRMT0!
    ; B5 drained -> safe to advance STS address registers in-place (0 MIO addr WAR!)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(1)
    S_IADD3_R           R87, R87, R91, RZ, CTRL_ALU(1)
    S_IADD3_R           R88, R88, R91, RZ, CTRL_ALU(1), PRED_P5
    S_IADD3_R           R89, R89, R91, RZ, CTRL_ALU(1), PRED_P5
    FAVFP4_UNPACK_8_E2M1   R33, R64, R82, R83, 0, 9          ; stall=9c -> R64..67 >= 9c!
    S_STS_64            R86, 0, R60, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R87, 0, R62, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R88, 0, R64, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R89, 0, R66, CTRL_RD(5, 1), PRED_P5
    S_STS_128           R86, 0, R60, CTRL_RD(5, 1), PRED_NP5
    S_STS_128           R87, 0, R64, CTRL_RD(5, 2), PRED_NP5
    ; Shift register FIFO (overlaps behind STS rd_bar 5!)
    S_MOV_R             R32, R34, CTRL_ALU(1)
    S_MOV_R             R33, R35, CTRL_ALU(1)
    S_MOV_R             R40, R41, CTRL_ALU(1)
    S_MOV_R             R34, R36, CTRL_ALU(1), PRED_P5
    S_MOV_R             R35, R37, CTRL_ALU(1), PRED_P5
    S_MOV_R             R36, R38, CTRL_ALU(1), PRED_P5
    S_MOV_R             R37, R39, CTRL_ALU(1), PRED_P5
    S_MOV_R             R41, R42, CTRL_ALU(1), PRED_P5
    S_MOV_R             R42, R43, CTRL_ALU(1), PRED_P5
    S_IADD3_I           R90, R90, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R90, 0, CTRL_YLD(13)
    S_BRA               .favfp4_fp4_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .favfp4_kv_ready, PRED_PT, CTRL_ALU(5)

.favfp4_upk_kr:
    ; Warps 10..11 (K_rope Q8_0_64): exact zero-rounding unpack + w10 FP32 K_rope_sc
    S_IADD3_I           R84, R55, -10, RZ, CTRL_ALU(1)       ; w_sub (0..1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)             ; lane >> 2 (0..7)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(5)   ; v4 (0..3)
    S_IMAD_I            R84, R84, 8, R86, CTRL_ALU(1)        ; p_loc (0..15)
    S_SHF_R_U32_2R      R87, RZ, 31, R87, CTRL_ALU(5)        ; c16_0 = 2*v4 (0,2,4,6)
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)        ; p_loc * 512
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(1)   ; p_loc & 3
    S_SHF_R_U32_I       R89, R84, 1, CTRL_ALU(4)             ; p_loc >> 1
    S_LOP3_I            R89, R89, 4, LOP3_AND, CTRL_ALU(4)   ; (p_loc >> 1) & 4
    S_LOP3_R            R89, R88, R89, LOP3_OR, CTRL_ALU(4)  ; s_k
    S_LOP3_R            R87, R87, R89, LOP3_XOR, CTRL_ALU(4) ; cp_k0 ((c16_0>>3)&1 == 0!)
    S_SHF_R_U32_2R      R87, RZ, 28, R87, CTRL_ALU(4)        ; cp_k0 << 4
    S_IADD3_R           R84, R86, R87, RZ, CTRL_ALU(4)       ; k_st0
    S_LOP3_I            R85, R84, 16, LOP3_XOR, CTRL_ALU(1)  ; k_st1

    ; Unpack chunk 0 (R32..R35 -> R60..R67, wait B0|B1) & chunk 1 (R36..R39 -> R68..R75)
    FAVFP4_UNPACK16_S8_TO_H2 R32, R60, 3, 5
    S_STS_128           R84, (FAVFP4_SMEM_K + 0x0000), R60, CTRL_RD(5, 4)
    S_STS_128           R85, (FAVFP4_SMEM_K + 0x0000), R64, CTRL_RD(5, 1)

    ; Warp 10 stores NaN-guarded FP32 K_rope_sc[0..31] (B0 already drained!)
    S_ISETP_U32_I       CMP_EQ, P1, R55, 10, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, R40, R40, CTRL_ALU(1)
    S_SHF_R_U32_2R      R88, RZ, 30, R54, CTRL_YLD(11)       ; lane * 4 (P1, P2 >= 12c!)
    S_FSEL_R            R40, R40, RZ, P2, CTRL_ALU(8)        ; NaN -> +0.0f (FSEL->STS >= 8c!)
    S_STS               R88, FAVFP4_SMEM_KSC, R40, CTRL_RD(5, 1), PRED_P1

    FAVFP4_UNPACK16_S8_TO_H2 R36, R68, 0, 5
    S_STS_128           R84, (FAVFP4_SMEM_K + 0x2000), R68, CTRL_RD(5, 4)
    S_STS_128           R85, (FAVFP4_SMEM_K + 0x2000), R72, CTRL_RD(5, 2)

.favfp4_kv_ready:
    S_NOP               CTRL_WAIT(35, 1)                     ; drain B0|B1|B5 on all CFG paths
    S_BAR_SYNC          CTRL_ALU(6)                          ; BAR #1: K_f16, V_f16, K_rope_sc ready!

    ; --- Phase 2: QK^T via HMMA.884.F32.F32.RC (ZERO SHFL, exact FP32 K_rope_sc!) ---
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)             ; lane >> 2
    S_LOP3_I            R86, R54, 3, LOP3_AND, CTRL_ALU(1)   ; lane & 3
    S_SHF_R_U32_I       R89, R54, 4, CTRL_ALU(1)             ; lane >> 4
    S_SHF_R_U32_I       R90, R55, 1, CTRL_ALU(1)             ; qh_loc = warp_id >> 1
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(3)   ; dh = warp_id & 1
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1)   ; qp = (lane >> 2) & 3
    S_IMAD_I            R86, R89, 4, R86, CTRL_ALU(6)        ; t_qp = (lane&3)|((lane>>4)<<2)
    S_IMAD_I            R84, R90, 8, R86, CTRL_ALU(1)        ; qh_loc*8 + t_qp
    S_IMAD_I            R85, R88, 8, R86, CTRL_ALU(6)        ; p_k = qp*8 + t_qp
    S_SHF_R_U32_2R      R84, RZ, 23, R84, CTRL_ALU(1)        ; * 512
    S_SHF_R_U32_2R      R89, RZ, 24, R91, CTRL_ALU(1)        ; dh * 256 (16*16B)
    S_LOP3_I            R87, R85, 3, LOP3_AND, CTRL_ALU(1)   ; p_k & 3
    S_SHF_R_U32_I       R90, R85, 1, CTRL_ALU(1)             ; p_k >> 1
    S_SHF_R_U32_2R      R85, RZ, 23, R85, CTRL_ALU(3)        ; p_k * 512
    S_LOP3_I            R90, R90, 4, LOP3_AND, CTRL_ALU(1)   ; (p_k >> 1) & 4
    S_IADD3_R           R84, R84, R89, RZ, CTRL_ALU(1)       ; q_row_dh_base
    S_IADD3_R           R85, R85, R89, RZ, CTRL_ALU(2)       ; k_row_dh_base
    S_LOP3_R            R87, R87, R90, LOP3_OR, CTRL_ALU(4)  ; s_k0

    ; Group g0 = dh*2 + 0 (dh=0: K_rope unscaled q_s8/128; dh=1: K_nope scaled) -> R32..R39
    FAVFP4_QK_GROUP_64  R32, (FAVFP4_SMEM_Q + 0), (FAVFP4_SMEM_K + 0), R87, favfp4_g0

    ; Group g1 = dh*2 + 1 (K_nope scaled for both dh=0 and dh=1) -> R40..R47
    S_LOP3_I            R87, R87, 1, LOP3_XOR, CTRL_ALU(4)
    FAVFP4_QK_GROUP_64  R40, (FAVFP4_SMEM_Q + 128), (FAVFP4_SMEM_K + 128), R87, favfp4_g1

    ; Load FP32 K_rope_sc for dh==0 via 1-way broadcast 2x LDS.64 (dh==1 uses 1/128.0f!)
    ; Since 8.0f * (1/128.0f) == 0.0625f are exact powers of 2 and max |R32| <= 2.74e11,
    ; (R32 * 8.0f) * R60 is bit-exact for dh==1 AND avoids k_rope_sc*8 overflow for dh==0!
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(4)   ; dh (0 or 1)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1)   ; qp (0..3)
    S_ISETP_U32_I       CMP_EQ, P1, R91, 0, CTRL_ALU(5)      ; P1 = (dh == 0), warp-uniform
    S_IMAD_I            R88, R88, 8, R89, CTRL_ALU(6)        ; qp*8 + (lane&2)
    S_SHF_R_U32_2R      R88, RZ, 30, R88, CTRL_ALU(2)        ; * 4 (8B-aligned; P1 >= 13c!)
    S_MOV_I             R60, FAVFP4_F32_INV_128, CTRL_ALU(1)
    S_MOV_I             R61, FAVFP4_F32_INV_128, CTRL_ALU(1)
    S_MOV_I             R62, FAVFP4_F32_INV_128, CTRL_ALU(1)
    S_MOV_I             R63, FAVFP4_F32_INV_128, CTRL_ALU(1)
    S_LDS_64            R60, R88, (FAVFP4_SMEM_KSC + 0x00), CTRL_WR(0, 1), PRED_P1
    S_LDS_64            R62, R88, (FAVFP4_SMEM_KSC + 0x10), CTRL_WR(0, 2), PRED_P1

    S_FMUL_I            R32, R32, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R33, R33, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R34, R34, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R35, R35, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R36, R36, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R37, R37, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R38, R38, FAVFP4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R39, R39, FAVFP4_F32_8, CTRL_ALU(1)
    S_MOV_I             R68, FAVFP4_F32_INV_SQRT256, CTRL_ALU(1) ; 0.0625f (EVEN)
    S_MOV_I             R69, FAVFP4_F32_INV_SQRT256, CTRL_ALU(1) ; 0.0625f (ODD)

    S_FMUL_R            R32, R32, R60, CTRL_WAIT(1, 1)       ; wait B0 (0-cyc for dh==1)
    S_FMUL_R            R33, R33, R61, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R60, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R61, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R62, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R63, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R62, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R63, CTRL_ALU(1)

    ; Swapped-parity FFMA: R40(E)*R69(O)+R32(E), R41(O)*R68(E)+R33(O) -> 0 RF bank conflicts!
    ; Total gap from g1 HMMA to R40..R47 read is 45c >> 24c!
    S_FFMA_R            R32, R40, R69, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R41, R68, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R42, R69, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R43, R68, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R44, R69, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R45, R68, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R46, R69, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R47, R68, R39, CTRL_ALU(4)

    ; --- Phase 3: Cross-dh Reduction (S_red 6 KiB) + 32-Lane Split Softmax ---
    S_SHF_R_U32_I       R84, R54, 4, CTRL_ALU(1)             ; is_hi = lane >> 4 (0 or 1)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)   ; dh (0 or 1)
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)             ; qh_loc (0..5)
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)   ; lane & 1 (= m0 & 1)
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)   ; lane & 2
    S_ISETP_U32_R       CMP_NE, P1, R84, R85, CTRL_ALU(1)    ; P1 = is_partner
    S_ISETP_U32_R       CMP_EQ, P2, R84, R85, CTRL_ALU(1)    ; P2 = is_owner
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1)   ; qp (0..3)
    S_SHF_R_U32_I       R89, R89, 1, CTRL_ALU(5)             ; (lane & 2) >> 1
    S_IMAD_I            R90, R84, 4, R87, CTRL_ALU(1)        ; m0 = is_hi*4 + (lane&1)
    S_IMAD_I            R88, R88, 4, R89, CTRL_ALU(4)        ; col2 = qp*4 + ((lane&2)>>1)
    S_IMAD_I            R90, R86, 8, R90, CTRL_ALU(1)        ; qh_loc*8 + m0
    S_SHF_R_U32_2R      R87, RZ, 31, R87, CTRL_ALU(4)        ; (m0 & 1) << 1
    S_LOP3_R            R88, R88, R87, LOP3_XOR, CTRL_ALU(1) ; col2_swiz
    S_SHF_R_U32_2R      R90, RZ, 25, R90, CTRL_ALU(4)        ; * 128
    S_SHF_R_U32_2R      R88, RZ, 29, R88, CTRL_ALU(4)        ; * 8
    S_IADD3_R           R90, R90, R88, RZ, CTRL_ALU(4)       ; s_off0
    S_LOP3_I            R91, R90, 16, LOP3_XOR, CTRL_ALU(6)  ; s_off1 (P1, P2 >= 30c!)

    ; Partner half-warp stores its partial S to S_red (1-way, 0 bank conflicts!)
    S_STS_64            R90, (FAVFP4_SMEM_S + 0x000), R32, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R90, (FAVFP4_SMEM_S + 0x100), R34, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (FAVFP4_SMEM_S + 0x000), R36, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (FAVFP4_SMEM_S + 0x100), R38, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)                     ; BAR #2: S_red ready & K_f16 FREE!

    ; Owner half-warp loads partner's partial S & accumulates full 256-dim scores
    S_LDS_64            R40, R90, (FAVFP4_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R42, R90, (FAVFP4_SMEM_S + 0x100), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R44, R91, (FAVFP4_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R46, R91, (FAVFP4_SMEM_S + 0x100), CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R32, R32, R40, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R33, R33, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R34, R34, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R35, R35, R43, CTRL_ALU(1), PRED_P2
    S_FADD_R            R36, R36, R44, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R45, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R46, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R47, CTRL_ALU(6), PRED_P2

    ; Split m1 to partner half-warp via SHFL.BFLY ^16 -> all 32 lanes active (4 EX2/lane)
    S_SHFL_BFLY         R40, R34, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R41, R35, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R42, R38, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R43, R39, 16, CTRL_WR(3, 2)
    S_FSEL_R            R60, R32, R40, P2, CTRL_WAIT(1, 1)
    S_FSEL_R            R61, R33, R41, P2, CTRL_WAIT(2, 1)
    S_FSEL_R            R62, R36, R42, P2, CTRL_WAIT(4, 1)
    S_FSEL_R            R63, R37, R43, P2, CTRL_WAIT(8, 1)

    ; my_row (R87) = dh*4 + (is_owner ? 0 : 2) + (lane & 1)
    S_SEL_I             R87, RZ, 2, P2, CTRL_ALU(1)
    S_LOP3_I            R88, R54, 1, LOP3_AND, CTRL_ALU(4)
    S_IADD3_R           R87, R87, R88, RZ, CTRL_ALU(6)
    S_IMAD_I            R87, R85, 4, R87, CTRL_ALU(6)        ; my_row (0..7)

    ; Exact causal + CTA-end mask: end_pos (R88) = min(p_end_cta, start_pos + my_row + 1)
    S_IADD3_R           R88, R52, R87, RZ, CTRL_ALU(4)
    S_IADD3_I           R88, R88, 1,   RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R88, R51, CTRL_YLD(13)
    S_SEL_R             R88, R88, R51, P0, CTRL_ALU(6)

    ; Lane's 4 global KV positions: p0 = p_tile + qp*8 + (lane&2), p0+1, p0+4, p0+5
    S_SHF_R_U32_I       R89, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R90, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R89, R89, 3, LOP3_AND, CTRL_ALU(6)   ; qp (0..3)
    S_IMAD_I            R90, R89, 8, R90, CTRL_ALU(6)        ; c0 (0..30)
    S_IADD3_R           R64, R50, R90, RZ, CTRL_ALU(4)       ; p0
    S_IADD3_I           R65, R64, 1, RZ, CTRL_ALU(1)         ; p1
    S_IADD3_I           R66, R64, 4, RZ, CTRL_ALU(1)         ; p2
    S_IADD3_I           R67, R64, 5, RZ, CTRL_ALU(4)         ; p3
    S_ISETP_U32_R       CMP_LT, P1, R64, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R65, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R66, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R67, R88, CTRL_ALU(1)
    S_MOV_I             R68, FAVFP4_F32_NEG_INF, CTRL_YLD(11)
    S_FSEL_R            R60, R60, R68, P1, CTRL_ALU(1)
    S_FSEL_R            R61, R61, R68, P2, CTRL_ALU(1)
    S_FSEL_R            R62, R62, R68, P3, CTRL_ALU(1)
    S_FSEL_R            R63, R63, R68, P4, CTRL_ALU(6)       ; FSEL->FMNMX >= 6c (R60..63 >= 7c)

    ; Row max across 8 lanes sharing my_row (SHFL.BFLY ^2, ^4, ^8)
    S_FMAX_R            R64, R60, R61, CTRL_ALU(1)
    S_FMAX_R            R65, R62, R63, CTRL_ALU(6)           ; FMNMX->FMNMX >= 6c
    S_FMAX_R            R64, R64, R65, CTRL_ALU(6)
    S_SHFL_BFLY         R65, R64, 2, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 4, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 8, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 8)       ; m_tile (FMNMX->FSETP/FSUB >= 8c!)

    ; Branchless online max update & corr = (m_tile > m_row) ? ex2(max((m_row-m_tile)*LOG2E,-150)) : 1.0f
    S_FSETP_R           CMP_GT, P0, R64, R48, CTRL_ALU(1)
    S_FSUB_R            R65, R48, R64, CTRL_ALU(1)
    S_MOV_I             R66, FAVFP4_F32_NEG_150, CTRL_ALU(1)
    S_MOV_I             R67, FAVFP4_F32_ONE, CTRL_ALU(2)
    S_FMUL_I            R65, R65, FAVFP4_F32_LOG2E, CTRL_ALU(8) ; FMUL->FMNMX >= 8c!
    S_FMAX_R            R65, R65, R66, CTRL_ALU(8)              ; FMNMX->MUFU.EX2 >= 8c!
    S_MUFU              MUFU_EX2, R65, R65, CTRL_WR(4, 2)       ; corr_exp (B4)
    S_FSEL_R            R48, R64, R48, P0, CTRL_ALU(8)          ; m_row (FSEL->FSUB >= 8c!)

    ; p0..p3 = ex2(fmax((s_i - m_row) * LOG2E, -150.0f)) on distinct SFU barriers B0..B3
    S_FSUB_R            R60, R60, R48, CTRL_ALU(1)
    S_FSUB_R            R61, R61, R48, CTRL_ALU(1)
    S_FSUB_R            R62, R62, R48, CTRL_ALU(1)
    S_FSUB_R            R63, R63, R48, CTRL_ALU(4)
    S_FMUL_I            R60, R60, FAVFP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R61, R61, FAVFP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R62, R62, FAVFP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R63, R63, FAVFP4_F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R60, R60, R66, CTRL_ALU(1)
    S_FMAX_R            R61, R61, R66, CTRL_ALU(1)
    S_FMAX_R            R62, R62, R66, CTRL_ALU(1)
    S_FMAX_R            R63, R63, R66, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R60, R60, CTRL_WR(0, 1)    ; p0 (B0)
    S_MUFU              MUFU_EX2, R61, R61, CTRL_WR(1, 1)    ; p1 (B1)
    S_MUFU              MUFU_EX2, R62, R62, CTRL_WR(2, 1)    ; p2 (B2)
    S_MUFU              MUFU_EX2, R63, R63, CTRL_WR(3, 1)    ; p3 (B3)

    ; Wait corr_exp (B4), finalize corr in R68 (EVEN), store corr[qh_loc, my_row] (1 lane/row)
    S_FSEL_R            R68, R65, R67, P0, CTRL_WAIT(16, 1)
    S_LOP3_I            R91, R54, 14, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R88, R86, 8, R87, CTRL_ALU(5)        ; qh_loc*8 + my_row
    S_ISETP_U32_I       CMP_EQ, P1, R91, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R84, RZ, 30, R88, CTRL_ALU(1)        ; * 4
    S_SHF_R_U32_I       R64, R87, 1, CTRL_ALU(1)
    S_LOP3_I            R65, R87, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R66, R90, 2, CTRL_ALU(1)             ; col8_0 = c0 >> 2
    S_SHF_R_U32_I       R67, R90, 1, CTRL_ALU(1)             ; c0 >> 1
    S_LOP3_I            R64, R64, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R65, RZ, 30, R65, CTRL_ALU(2)        ; (my_row & 1) << 2
    S_LOP3_I            R67, R67, 1, LOP3_AND, CTRL_ALU(1)   ; sub4
    S_SHF_R_U32_2R      R88, RZ, 26, R88, CTRL_ALU(2)        ; row * 64
    S_LOP3_R            R64, R64, R65, LOP3_XOR, CTRL_ALU(4) ; sw_p (P1 >= 15c!)
    S_STS               R84, FAVFP4_SMEM_CORR, R68, CTRL_RD(5, 1), PRED_P1

    S_LOP3_R            R66, R66, R64, LOP3_XOR, CTRL_ALU(4) ; col8_0 ^ sw_p
    S_SHF_R_U32_2R      R66, RZ, 29, R66, CTRL_ALU(1)        ; * 8
    S_SHF_R_U32_2R      R67, RZ, 30, R67, CTRL_ALU(4)        ; sub4 * 4
    S_IADD3_R           R88, R88, R66, RZ, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R67, RZ, CTRL_ALU(4)       ; p_st0
    S_LOP3_I            R89, R88, 8, LOP3_XOR, CTRL_ALU(1)   ; p_st1

    ; Deferred l_part update (ZERO SHFL inside tile loop! Reduced ONCE in epilogue!)
    S_FADD_R            R64, R60, R61, CTRL_WAIT(3, 1)
    S_FADD_R            R65, R62, R63, CTRL_WAIT(12, 4)
    S_FADD_R            R69, R64, R65, CTRL_ALU(4)           ; ODD R69 -> 0 RF bank conflict!
    S_FFMA_R            R49, R49, R68, R69, CTRL_ALU(1)      ; l_part = l_part*corr + sum_p

    ; Pack p0..p3 in [0, 1] -> FP16x2 & store to P_f16 (0x6000, aliased over dead K_f16!)
    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)
    S_PRMT_I            R60, R60, 0x5410, R61, CTRL_WAIT(3, 1)
    S_PRMT_I            R62, R62, 0x5410, R63, CTRL_WAIT(12, 6) ; PRMT->STS data >= 6c!
    S_STS               R88, FAVFP4_SMEM_P, R60, CTRL_RD(5, 1)
    S_STS               R89, FAVFP4_SMEM_P, R62, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                     ; BAR #3: P_f16 & corr ready!

    ; --- Phase 4: Software-Pipelined NEXT-Tile KV Prefetch behind PV! ---
    ; Reuses dead S regs (R32..R43) + B0 & B1 while PV uses STRICTLY B2 & B3!
    S_IADD3_I           R57, R50, 32, RZ, CTRL_ALU(4)        ; p_next = p_tile + 32
    S_ISETP_U32_R       CMP_LT, P0, R57, R51, CTRL_YLD(13)   ; warp-uniform!
    S_BRA               .favfp4_pv_start, PRED_NP0, CTRL_ALU(5)

    ; Branchless 64-bit pointer advance across all 12 warps via per-warp strides (R80, R81)!
    ; ODD R85=1 ensures {R85(O), R80(E), R76(E)} & {R85(O), R81(O), R78(E)} -> 0 RF conflicts!
    S_MOV_I             R85, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R76, R85, R80, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R78, R85, R81, R78, CTRL_ALU(6)
    FAVFP4_ISSUE_KV_PREFETCH R57, nxt

.favfp4_pv_start:
    ; --- Phase 5: O-Rescale (VOTE.ANY skip when corr == 1.0f!) + PV HMMA.884 ---
    ; STRICTLY uses B2 & B3 only (B0 & B1 remain in-flight for next tile!).
    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)             ; qh_loc (0..5)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)   ; dh (0..1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(1)   ; lane & 3
    S_SHF_R_U32_I       R88, R54, 4, CTRL_ALU(1)             ; lane >> 4
    S_LOP3_I            R89, R54, 1, LOP3_AND, CTRL_ALU(1)   ; lane & 1
    S_LOP3_I            R86, R86, 3, LOP3_AND, CTRL_ALU(5)   ; qp (0..3)
    S_IMAD_I            R89, R88, 4, R89, CTRL_ALU(4)        ; m0 = (lane>>4)*4 + (lane&1)
    S_IMAD_I            R90, R84, 8, R89, CTRL_ALU(6)        ; qh_loc*8 + m0
    S_SHF_R_U32_2R      R90, RZ, 30, R90, CTRL_ALU(6)        ; * 4
    S_LDS               R60, R90, (FAVFP4_SMEM_CORR + 0), CTRL_WR(2, 1) ; corr_m0 (B2)
    S_LDS               R61, R90, (FAVFP4_SMEM_CORR + 8), CTRL_WR(2, 2) ; corr_m1 (B2)

    S_MOV_I             R91, FAVFP4_F32_ONE, CTRL_WAIT(4, 6) ; wait B2
    S_FSETP_R           CMP_NE, P1, R60, R91, CTRL_ALU(1)    ; corr_m0 != 1.0f?
    S_FSETP_R           CMP_NE, P2, R61, R91, CTRL_YLD(12)
    S_VOTE_ANY          R90, P3, P1, CTRL_YLD(13)
    S_BRA               .favfp4_skip_m0, PRED_NP3, CTRL_ALU(5)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_FMUL_R        (_ob+0), (_ob+0), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+1), (_ob+1), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+4), (_ob+4), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        %if _dt < 3
            S_FMUL_R    (_ob+5), (_ob+5), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        %else
            S_FMUL_R    (_ob+5), (_ob+5), R60, CTRL_ALU(1)
        %endif
        %assign _dt (_dt + 1)
    %endrep
.favfp4_skip_m0:
    S_VOTE_ANY          R90, P3, P2, CTRL_YLD(13)
    S_BRA               .favfp4_skip_m1, PRED_NP3, CTRL_ALU(5)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_FMUL_R        (_ob+2), (_ob+2), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+3), (_ob+3), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+6), (_ob+6), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        %if _dt < 3
            S_FMUL_R    (_ob+7), (_ob+7), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        %else
            S_FMUL_R    (_ob+7), (_ob+7), R61, CTRL_ALU(4)
        %endif
        %assign _dt (_dt + 1)
    %endrep
.favfp4_skip_m1:
    ; Precompute PV SMEM base addrs (0 XORs needed for V inside PV loop!)
    S_IMAD_I            R89, R88, 4, R87, CTRL_ALU(4)        ; t_qp (0..7)
    S_IMAD_I            R84, R84, 8, R89, CTRL_ALU(1)        ; qh_loc*8 + t_qp
    S_IMAD_I            R90, R85, 16, RZ, CTRL_ALU(4)        ; dh * 16
    S_IMAD_I            R90, R86, 4, R90, CTRL_ALU(4)        ; c16_v = dh*16 + qp*4
    S_SHF_R_U32_2R      R84, RZ, 26, R84, CTRL_ALU(1)        ; p_row_base
    S_SHF_R_U32_I       R62, R89, 1, CTRL_ALU(1)
    S_LOP3_I            R63, R89, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R85, LOP3_XOR, CTRL_ALU(1) ; c16_v ^ dh
    S_SHF_R_U32_I       R91, R86, 1, CTRL_ALU(2)             ; qp >> 1
    S_LOP3_I            R62, R62, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R63, RZ, 30, R63, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R87, LOP3_XOR, CTRL_ALU(1) ; cp_v
    S_LOP3_I            R91, R91, 1, LOP3_AND, CTRL_ALU(1)   ; (qp >> 1) & 1
    S_SHF_R_U32_2R      R87, RZ, 23, R87, CTRL_ALU(1)        ; (t_qp & 3) * 512
    S_LOP3_R            R85, R62, R63, LOP3_XOR, CTRL_ALU(2) ; sw_p
    S_LOP3_R            R91, R88, R91, LOP3_XOR, CTRL_ALU(1) ; sb_v
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(3)        ; cp_v << 4
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)        ; sb_v << 3
    S_IADD3_R           R86, R87, R90, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)       ; v_ld0
    S_LOP3_I            R87, R86, 16, LOP3_XOR, CTRL_ALU(1)  ; v_ld1
    S_LOP3_I            R88, R86, 32, LOP3_XOR, CTRL_ALU(1)  ; v_ld2
    S_LOP3_I            R89, R86, 48, LOP3_XOR, CTRL_ALU(1)  ; v_ld3
    S_MOV_I             R90, 0, CTRL_ALU(6)                  ; k4 = 0..7

.favfp4_pvlp:
    S_LOP3_R            R91, R90, R85, LOP3_XOR, CTRL_ALU(4) ; k4 ^ sw_p
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)        ; * 8
    S_IADD3_R           R91, R84, R91, RZ, CTRL_ALU(6)       ; p_off
    S_LDS_64            R60, R91, FAVFP4_SMEM_P, CTRL_WR(2, 1) ; P_frag (B2, reused 4x!)
    S_LDS_64            R64, R86, FAVFP4_SMEM_V, CTRL_WR(2, 1) ; V dt=0 (B2)
    S_LDS_64            R66, R87, FAVFP4_SMEM_V, CTRL_WR(2, 1) ; V dt=1 (B2)
    S_LDS_64            R68, R88, FAVFP4_SMEM_V, CTRL_WR(3, 1) ; V dt=2 (B3)
    S_LDS_64            R70, R89, FAVFP4_SMEM_V, CTRL_WR(3, 2) ; V dt=3 (B3)

    FAVFP4_HMMA_RR4     R0,  R60, R64, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    FAVFP4_HMMA_RR4     R8,  R60, R66, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    FAVFP4_HMMA_RR4     R16, R60, R68, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    FAVFP4_HMMA_RR4     R24, R60, R70, CTRL_ALU(2),     CTRL_ALU(2)

    S_IADD3_I           R86, R86, 2048, RZ, CTRL_ALU(1)      ; +4 rows * 512 B
    S_IADD3_I           R87, R87, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R90, R90, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R90, 8, CTRL_YLD(13)
    S_BRA               .favfp4_pvlp, PRED_P0, CTRL_ALU(5)

    ; Tile loop step (when p_next >= p_end_cta, Phase 4 skipped LDG -> B0/B1 idle!)
    S_MOV_R             R50, R57, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .favfp4_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)                          ; BAR #4: protect K_f16/V_f16
    S_BRA               .favfp4_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 6: Epilogue — Deferred l_row Reduction (ONCE!) + Split-K Stores
    ; ========================================================================
.favfp4_ep:
    ; Deferred l_row butterfly reduction across 8 lanes sharing my_row (covers >=24c HMMA lat!)
    ; CTRL_WAIT(3) is a 0-cycle no-op at exit (clears static CFG B0|B1).
    S_SHFL_BFLY         R60, R49, 2, CTRL_WR_WAIT(2, 3, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 4, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 8, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 4)       ; full l_row!

    ; Map -inf m_row (all-masked / all -inf split) to safe F32_NEG_BIG for red kernel
    S_MOV_I             R61, FAVFP4_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R62, FAVFP4_F32_NEG_BIG, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P0, R48, R61, CTRL_YLD(12)
    S_FSEL_R            R48, R62, R48, P0, CTRL_ALU(6)

    ; Load {B=R64, split_k=R65, split_id=R66, p_start=R67} from SMEM 0xF940
    S_LDS_128           R64, RZ, FAVFP4_SMEM_META, CTRL_WR(2, 2)

    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)             ; qh_loc (0..5)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)   ; dh (0..1)
    S_SHF_R_U32_I       R86, R54, 4, CTRL_ALU(1)             ; is_hi = lane >> 4
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)   ; lane & 1
    S_LOP3_I            R88, R54, 14, LOP3_AND, CTRL_ALU(4)  ; lane & 14
    S_ISETP_U32_R       CMP_EQ, P1, R86, R85, CTRL_ALU(1)    ; is_owner
    S_ISETP_U32_I       CMP_EQ, P2, R88, 0,   CTRL_ALU(1)    ; 1 lane per my_row
    S_IMAD_I            R89, R56, 6, R84, CTRL_ALU(6)        ; qh = kh*6 + qh_loc (0..11)
    S_SEL_I             R90, RZ, 2, P1, CTRL_ALU(6)          ; 0 or 2
    S_IADD3_R           R90, R90, R87, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R85, 4, R90, CTRL_WAIT(4, 6)    ; my_row (0..7), wait B2!

    ; Store ml_part[slot] = {m_row, l_row} if (lane&14)==0 && my_row < B && p_start < sp+my_row+1
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P3, R90, R64, CTRL_ALU(1)    ; my_row < B
    S_ISETP_U32_R       CMP_LT, P4, R67, R91, CTRL_YLD(12)   ; p_start < end_pos
    S_SEL_I             R72, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R74, RZ, 1, P4, CTRL_ALU(6)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R74, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R72, 0, CTRL_ALU(1)      ; P5 = all 3 true

    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)      ; slot = (row*12+qh)*sk + split_id
    S_MOV_C0            R76, 0x160, CTRL_ALU(1)              ; sk_buf_va
    S_MOV_C0            R77, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R65, 98304, R76, CTRL_ALU(4)    ; + uint64(sk) * 98304
    S_IMAD_WIDE_U32_I   R76, R73, 8,     R76, CTRL_ALU(6)    ; + uint64(slot) * 8 (P5 >= 22c!)
    S_STG_E_64          R76, 0, R48, CTRL_RD(5, 2), PRED_P5

    ; Prepare d0 = dh*128 + qp*32 + (lane&2) for O_part STG.E.64 (8 stores m0, 8 stores m1)
    S_SHF_R_U32_I       R74, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R75, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R74, R74, 3, LOP3_AND, CTRL_ALU(6)   ; qp (0..3)
    S_IMAD_I            R75, R74, 32, R75, CTRL_ALU(4)
    S_IMAD_I            R75, R85, 128, R75, CTRL_ALU(1)      ; d0 (0..254)
    S_IMAD_I            R90, R86, 4, R87, CTRL_ALU(6)        ; m0 = (lane>>4)*4 + (lane&1)

    ; Store row m0 (distinct ptr R78:R79 + guard P3 -> 0 MIO addr/pred WAR!)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)
    S_MOV_C0            R78, 0x160, CTRL_ALU(1)
    S_MOV_C0            R79, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R78, R73, 1024, R78, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R78, R75, 4,    R78, CTRL_ALU(6)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R78, (_dt*32 + 0),  (_ob+0), CTRL_RD(5, 1), PRED_P3
        S_STG_E_64      R78, (_dt*32 + 16), (_ob+4), CTRL_RD(5, 1), PRED_P3
        %assign _dt (_dt + 1)
    %endrep

    ; Store row m1 = m0 + 2 (distinct ptr R80:R81 + guard P4 -> 0 MIO addr/pred WAR!)
    S_IADD3_I           R90, R90, 2, RZ, CTRL_ALU(4)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)
    S_MOV_C0            R80, 0x160, CTRL_ALU(1)
    S_MOV_C0            R81, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R73, 1024, R80, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R80, R75, 4,    R80, CTRL_ALU(6)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R80, (_dt*32 + 0),  (_ob+2), CTRL_RD(5, 1), PRED_P4
        %if _dt == 3
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 2), PRED_P4
        %else
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 1), PRED_P4
        %endif
        %assign _dt (_dt + 1)
    %endrep

    S_NOP               CTRL_WAIT(32, 1)                     ; drain all STG B5
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    FAVFP4_PAD_256

%ifdef FAVFP4_STANDALONE
sass_kernels_end:
%endif
