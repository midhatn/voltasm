; SPDX-License-Identifier: MIT
; ============================================================================
; loop_runtime.inc - PR #5 (Q28) Pure x86-64 NASM Adaptive-Depth Loop Adapter
;   Runtime Controller, Virtual GDN/KV Slot Router, EchoLock/Riccati Guards &
;   .dloop/Safetensors + Sibling ckpt_*.json Loader for Looped-Qwen3.8-27B
;   (--loop-passes {1..8,auto}).
;
;   Zero libc. Zero libm. Zero heap. Raw Linux x86-64 syscalls only.
;   Calling Convention: Linux x86-64 System V AMD64 ABI.
;
; Key Subsystems:
;   1. AdaptiveDepthController (`--loop-passes auto`, T = 1..8):
;      - Rolling 16-char `<think>` / `</think>` boundary-safe streaming scanner.
;      - Live DFlash2 acceptance-length `tau` drop + Pass-1 logit entropy spike
;        (pure-SSE2 FP64 numerically stable Shannon entropy) + severe escalation.
;      - Anti-oscillation hysteresis, LoopCD-Hidden `omega` resolver (unlocked
;        for T >= 2 inside `<think>` ONLY), and full 8-depth telemetry.
;   2. Virtual `visit_index` GDN & Q8_0_64 KV Slot Routing Table (`T = 1..8`):
;      - Exact `virtual_slot_id` isolating `(layer_idx, visit_index)` across
;        48 GDN + 16 Full-Attn base slots and 12 GDN (+18 MiB/GPU/pass SSM +
;        720 KiB/GPU/pass 4-tap conv1d) + 4 Full-Attn core slots per extra pass.
;      - CHASE decay + 4-tap conv1d ring-buffer mirroring plan builder.
;   3. `.dloop` v1 (68B) / v2 (96B) & `.safetensors` (682-key v3.1/v4.1 schema
;      classifier) mmap loader + zero-libc sibling `ckpt_*.json` metadata parser
;      (`delta_rms_match`, `t_max`, `lora_alpha`, `control_t1`, `loop_cd_*`).
;   4. Zero-logit-pass EchoLock adaptive halting (EMA + burst-lock hysteresis)
;      and Riccati contraction damper (rho <= 0.58) matching `loop_guards.py`.
; ============================================================================
%ifndef LOOP_RUNTIME_INC
%define LOOP_RUNTIME_INC

; --- Return / Error Codes ---
%define LOOP_OK                         0
%define LOOP_ERR_INVALID                -1
%define LOOP_ERR_NONFINITE              -2
%define LOOP_ERR_IO                     -3
%define LOOP_ERR_FORMAT                 -4
%define LOOP_ERR_BOUNDS                 -5

; --- Reason Codes (1:1 with AdaptiveDepthController.decide().reason) ---
%define LOOP_REASON_STEADY              0
%define LOOP_REASON_DIRECT_T1           1
%define LOOP_REASON_NON_THINK_EMERGENCY 2
%define LOOP_REASON_SEVERE_T4           3
%define LOOP_REASON_ENTROPY_T3          4
%define LOOP_REASON_TAU_DROP_T2         5
%define LOOP_REASON_HYSTERESIS_HOLD_T2  6
%define LOOP_REASON_HYSTERESIS_HOLD_T3  7
%define LOOP_REASON_HYSTERESIS_HOLD_T4  8
%define LOOP_REASON_ESCALATE_WAIT       9
%define LOOP_REASON_DEESCALATE_T1       10
%define LOOP_REASON_CALM_WAIT           11
%define LOOP_REASON_HYSTERESIS_HOLD     12
%define LOOP_REASON_THINK_EASY_T1       13

; --- LoopDecideIn Flags ---
%define LOOP_IN_HAS_THINK_OVERRIDE      (1 << 0)
%define LOOP_IN_HAS_TAU                 (1 << 1)
%define LOOP_IN_HAS_ENTROPY             (1 << 2)
%define LOOP_IN_HAS_TOKEN_TEXT          (1 << 3)
%define LOOP_IN_HAS_LOGITS              (1 << 4)

; --- Architecture & Virtual Slot Constants (Qwen3.8-27B TP=2 Defaults) ---
%define LOOP_MAX_LAYERS                 64
%define LOOP_MAX_VISITS                 8
%define LOOP_MAX_PASSES_LIMIT           8
%define LOOP_GDN_SSM_LAYER_BYTES        1572864     ; 24 * 128 * 128 * 4 (1.50 MiB)
%define LOOP_GDN_CORE_PASS_BYTES        18874368    ; 12 * 1.50 MiB (18.00 MiB/GPU/pass)
%define LOOP_GDN_CONV_LAYER_BYTES       61440       ; 3 * 5120 * 4 FP32 (ST_CONV_LAYER TP=2)
%define LOOP_GDN_CONV_CORE_PASS_BYTES   737280      ; 12 * 61440 (720 KiB/GPU/pass)
%define LOOP_GDN_CONV_CORE_BASE_OFF     1105920     ; 18 * 61440 (Pass-0 GDN slots 18..29)
%define LOOP_SLOT_FLG_CORE              (1 << 0)
%define LOOP_SLOT_FLG_FA                (1 << 1)
%define LOOP_SLOT_FLG_CODA              (1 << 2)
%define LOOP_SLOT_FLG_VALID             (1 << 3)

; --- .dloop Binary Format Constants (v1 68B + v2/v3 96B, 1:1 with loop_adapter_vfp6.py) ---
%define DLOOP_MAGIC_QWORD               0x003037504f4f4c44  ; "DLOOP70\0" LE
%define DLOOP_BINARY_VERSION            1
%define DLOOP_BINARY_VERSION_V2         2
%define DLOOP_BINARY_VERSION_V3         3
%define DLOOP_DATA_ALIGN                128
%define DLOOP_HEADER_BYTES              68
%define DLOOP_HEADER_V2_BYTES           96
%define DLOOP_HEADER_V3_BYTES           96
%define DLOOP_FLAG_LORA_FP16            (1 << 0)
%define DLOOP_FLAG_LORA_ON_PASS0        (1 << 1)
%define DLOOP_FLAG_GATE_PER_CHANNEL     (1 << 2)
%define DLOOP_FLAG_DELTA_RMS_MATCH      (1 << 3)
%define DLOOP_FLAG_CONTROL_T1           (1 << 4)
%define DLOOP_FLAG_LOOPCD_REF_FIRST     (1 << 5)
%define DLOOP_FLAG_MATRICES_FP16        (1 << 6)
%define DLOOP_FLAG_PREFOLDED_GATES      (1 << 7)

; --- Tier-0 / Tier-1 Cooperative Scratch, TreeWY & DeepConf Constants ---
%define LOOP_COOP_MAX_CTAS              80
%define LOOP_COOP_SCRATCH_BYTES         16384       ; 16 KiB (< 64 KiB budget!)
%define LOOP_COOP_SCRATCH_MAX_BYTES     65536       ; 64 KiB hard cap
%define LOOP_COOP_BAR_HDR_OFF           0x0000      ; 64 B [arr_cnt, epoch, 0, 0]
%define LOOP_COOP_PART0_OFF             0x0040      ; 2560 B [80][8] f32
%define LOOP_COOP_PART1_OFF             0x0a40      ; 2560 B [80][8] f32
%define LOOP_COOP_PART2_OFF             0x1440      ; 2560 B [80][8] f32
%define LOOP_COOP_Z_GLOBAL_OFF          0x2840      ; 4096 B [8][128] f32
%define LOOP_K1V2_SMEM_BYTES            0x3c00      ; 15 KiB (<= 16 KiB)
%define LOOP_K2V2_SMEM_BYTES            0x3c00      ; 15 KiB (<= 16 KiB)
%define LOOP_K3V2_SMEM_BYTES            0x3000      ; 12 KiB (<= 16 KiB)
%define LOOP_TREEWY_SMEM_BYTES          0x4c00      ; 19 KiB
%define LOOP_TREEWY_MAX_NODES           16
%define LOOP_DEEPCONF_MAX_WIN           32
%define LOOP_DEEPCONF_DEF_WIN           16
%define LOOP_TOK_NONE                   0xffffffff

%define LOOPCD_REF_PREV                 0
%define LOOPCD_REF_FIRST                1

; --- EchoLock Halting Reason Codes ---
%define LOOP_ECHO_CONTINUE              0
%define LOOP_ECHO_HALT                  1
%define LOOP_ECHO_T_MAX_REACHED         2
%define LOOP_ECHO_MIN_PASSES            3
%define LOOP_ECHO_BURST_LOCK            4

%define LOOP_FMT_NONE                   0
%define LOOP_FMT_DLOOP                  1
%define LOOP_FMT_SAFETENSORS            2

; --- Linux x86-64 Raw Syscall Constants (guarded for co-include safety) ---
%ifndef SYS_close
%define SYS_close                       3
%endif
%ifndef SYS_fstat
%define SYS_fstat                       5
%endif
%ifndef SYS_mmap
%define SYS_mmap                        9
%endif
%ifndef SYS_munmap
%define SYS_munmap                      11
%endif
%ifndef SYS_openat
%define SYS_openat                      257
%endif
%ifndef AT_FDCWD
%define AT_FDCWD                        -100
%endif
%ifndef O_RDONLY
%define O_RDONLY                        0
%endif
%ifndef PROT_READ
%define PROT_READ                       1
%endif
%ifndef MAP_PRIVATE
%define MAP_PRIVATE                     2
%endif
%ifndef STAT_SIZE
%define STAT_SIZE                       144
%endif
%ifndef STAT_ST_SIZE
%define STAT_ST_SIZE                    48
%endif

; --- Struct: LoopAutoCfg (64 bytes) ---
%define LCFG_MAX_PASSES                 0       ; u32 (1..8, default 4)
%define LCFG_NUM_LAYERS                 4       ; u32 (default 64)
%define LCFG_CORE_LAYERS                8       ; u32 (default 16)
%define LCFG_TAU_LOW                    12      ; f32 (default 2.0f)
%define LCFG_TAU_HIGH                   16      ; f32 (default 3.5f)
%define LCFG_TAU_SEVERE                 20      ; f32 (default 1.2f)
%define LCFG_ENTROPY_HIGH               24      ; f32 (default 1.6f)
%define LCFG_ENTROPY_LOW                28      ; f32 (default 0.9f)
%define LCFG_ENTROPY_SEVERE             32      ; f32 (default 2.6f)
%define LCFG_ESCALATE_PATIENCE          36      ; u32 (default 1)
%define LCFG_MIN_HOLD_STEPS             40      ; u32 (default 3)
%define LCFG_DEESCALATE_PATIENCE        44      ; u32 (default 2)
%define LCFG_ALLOW_NON_THINK_EMERG      48      ; u32 (default 0)
%define LCFG_LOOPCD_OMEGA               52      ; f32 (default 0.15f)
%define LCFG_FLAGS                      56      ; u32 (reserved 0)
%define LCFG_RESERVED                   60      ; u32 (pad)
%define LCFG_SIZE                       64

; --- Struct: LoopCtrlCtx (192 bytes) ---
%define LCTX_CFG                        0       ; LoopAutoCfg (64 B: +0..+63)
%define LCTX_IN_THINK                   64      ; u32 (0 or 1)
%define LCTX_CUR_PASSES                 68      ; u32 (1..8)
%define LCTX_STEPS_ELEV                 72      ; u32
%define LCTX_ESC_STREAK                 76      ; u32
%define LCTX_CALM_STREAK                80      ; u32
%define LCTX_TAIL_LEN                   84      ; u32 (0..16)
%define LCTX_TOTAL_STEPS                88      ; u64
%define LCTX_ESCALATIONS                96      ; u64
%define LCTX_DEESCALATIONS              104     ; u64
%define LCTX_COUNTS                     112     ; u64[8] (+112..+175 for T=1..8)
%define LCTX_TAG_TAIL                   176     ; u8[16] (+176..+191)
%define LCTX_SIZE                       192

; --- Struct: LoopDecideIn (48 bytes) ---
%define LIN_FLAGS                       0       ; u32
%define LIN_IN_THINK_OVR                4       ; u32
%define LIN_TAU                         8       ; f32
%define LIN_ENTROPY                     12      ; f32
%define LIN_TEXT_PTR                    16      ; u64
%define LIN_TEXT_LEN                    24      ; u32
%define LIN_LOGITS_LEN                  28      ; u32
%define LIN_LOGITS_PTR                  32      ; u64
%define LIN_RESERVED                    40      ; u64
%define LIN_SIZE                        48

; --- Struct: LoopDecideOut (32 bytes) ---
%define LOUT_NUM_PASSES                 0       ; u32
%define LOUT_OMEGA                      4       ; f32
%define LOUT_IN_THINK                   8       ; u32
%define LOUT_REASON                     12      ; u32
%define LOUT_ENTROPY                    16      ; f32
%define LOUT_TAU                        20      ; f32
%define LOUT_HAS_ENTROPY                24      ; u32
%define LOUT_HAS_TAU                    28      ; u32
%define LOUT_SIZE                       32

; --- Struct: LoopTelemetry (120 bytes) ---
%define LTEL_TOTAL_STEPS                0       ; u64
%define LTEL_COUNTS                     8       ; u64[8] (+8..+71 for T=1..8)
%define LTEL_ESCALATIONS                72      ; u64
%define LTEL_DEESCALATIONS              80      ; u64
%define LTEL_AVG_PASSES                 88      ; f64
%define LTEL_REL_COST                   96      ; f64
%define LTEL_SAVINGS_T3                 104     ; f64
%define LTEL_SAVINGS_T4                 112     ; f64
%define LTEL_SIZE                       120

; --- Struct: LoopSlotEntry (32 bytes) ---
%define LSL_VIRT_ID                     0       ; i32 (-1 if invalid)
%define LSL_GDN_SLOT                    4       ; i32 (-1 if FA or invalid)
%define LSL_KV_SLOT                     8       ; i32 (-1 if GDN or invalid)
%define LSL_FLAGS                       12      ; u32 (LOOP_SLOT_FLG_*)
%define LSL_GDN_SSM_OFF                 16      ; u64 byte offset in G_ST_VA + ST_SSM_OFF
%define LSL_KV_LAYER_OFF                24      ; u64 byte offset in G_KV_VA
%define LSL_SIZE                        32

; --- Struct: LoopSlotTable (64 B header + 64*8*32 B entries = 16,448 B) ---
%define LTBL_NUM_LAYERS                 0       ; u32
%define LTBL_CORE_START                 4       ; u32
%define LTBL_CORE_END                   8       ; u32
%define LTBL_MAX_PASSES                 12      ; u32
%define LTBL_N_GDN_BASE                 16      ; u32
%define LTBL_N_GDN_CORE                 20      ; u32
%define LTBL_N_FA_BASE                  24      ; u32
%define LTBL_N_FA_CORE                  28      ; u32
%define LTBL_KV_LAYER_BYTES             32      ; u64
%define LTBL_EXTRA_GDN_PER_PASS         40      ; u64
%define LTBL_EXTRA_KV_PER_PASS          48      ; u64
%define LTBL_EXTRA_CONV_PER_PASS        56      ; u64 (12 * 61440 = 737280 B)
%define LTBL_ENTRIES_OFF                64      ; LoopSlotEntry[64][8]
%define LTBL_SIZE                       (64 + LOOP_MAX_LAYERS * LOOP_MAX_VISITS * LSL_SIZE)

; --- Struct: LoopChasePlan (64 bytes, SSM decay + 4-tap conv1d mirror) ---
%define LCHP_FIRST_SKIP                 0       ; u32
%define LCHP_N_SKIP                     4       ; u32
%define LCHP_ACTIVE_MASK                8       ; u32
%define LCHP_N_CORE_GDN                 12      ; u32
%define LCHP_SSM_FIRST_OFF              16      ; u64
%define LCHP_SSM_PASS_STRIDE            24      ; u32
%define LCHP_SSM_LAYER_STRIDE           28      ; u32
%define LCHP_CONV_SRC_OFF               32      ; u64 (Pass-0 core GDN conv1d base: 18*61440)
%define LCHP_CONV_DST_FIRST_OFF         40      ; u64 (first skipped pass conv1d base)
%define LCHP_CONV_BYTES                 48      ; u32 (61440 B/layer FP32 TP=2)
%define LCHP_CONV_PASS_STRIDE           52      ; u32 (12*61440 = 737280 B)
%define LCHP_CONV_LAYER_STRIDE          56      ; u32 (61440 B)
%define LCHP_RESERVED                   60      ; u32 (0)
%define LCHP_SIZE                       64

; --- Struct: LoopAdapterFile (192 bytes, v1/v2 .dloop + .safetensors + sibling JSON) ---
%define LAF_MMAP_BASE                   0       ; u64
%define LAF_FILE_SIZE                   8       ; u64
%define LAF_FORMAT                      16      ; u32 (LOOP_FMT_*)
%define LAF_FLAGS                       20      ; u32
%define LAF_NUM_LAYERS                  24      ; u32
%define LAF_CORE_START                  28      ; u32
%define LAF_CORE_END                    32      ; u32
%define LAF_HIDDEN_SIZE                 36      ; u32
%define LAF_MAX_PASSES                  40      ; u32
%define LAF_ENTRY_RANK                  44      ; u32
%define LAF_MIXER_RANK                  48      ; u32
%define LAF_LORA_RANK                   52      ; u32
%define LAF_NUM_TENSORS                 56      ; u32
%define LAF_MANIFEST_LEN                60      ; u32
%define LAF_LORA_ALPHA                  64      ; f32
%define LAF_RMS_EPS                     68      ; f32 (1e-5f RMSNorm)
%define LAF_LOOPCD_OMEGA                72      ; f32
%define LAF_N_ENTRY_KEYS                76      ; u32
%define LAF_N_CORE_KEYS                 80      ; u32
%define LAF_N_CODA_KEYS                 84      ; u32
%define LAF_MANIFEST_PTR                88      ; u64
%define LAF_DATA_START_OFF              96      ; u64
%define LAF_DATA_PTR                    104     ; u64
%define LAF_PAYLOAD_BYTES               112     ; u64
%define LAF_OWNS_MMAP                   120     ; u32
%define LAF_RESERVED                    124     ; u32
%define LAF_T_MAX                       128     ; u32 (effective trained depth cap: 4 v3.1, 3 v4.1)
%define LAF_DELTA_RMS_MATCH             132     ; u32 (0=v3.1, 1=v4/v4.1 wide-open-channel)
%define LAF_CONTROL_T1                  136     ; u32 (0 or 1)
%define LAF_LOOPCD_REF                  140     ; u32 (0=prev, 1=first)
%define LAF_CODA_LORA_LAYERS            144     ; u32 (default 12)
%define LAF_CODA_LORA_RANK              148     ; u32 (default 16)
%define LAF_META_VERSION                152     ; u32 (3=v3.1, 4=v4/v4.1, 0=unspecified)
%define LAF_HAS_SIBLING_META            156     ; u32 (0 or 1)
%define LAF_RMS_MATCH_EPS               160     ; f32 (1e-6f _rms_match)
%define LAF_N_MIXER_KEYS                164     ; u32 (core_steps.*.mixer.* -> 144)
%define LAF_N_LAYER_KEYS                168     ; u32 (core_steps.*.layer.* -> 384)
%define LAF_DLOOP_VERSION               172     ; u32 (1, 2, or 3 for .dloop; 0 for .safetensors)
%define LAF_MATRICES_FP16               176     ; u32 (1=entry/mix/lora matrices FP16; norms/gates FP32)
%define LAF_COOP_CTAS                   180     ; u32 (persistent cooperative CTA count, default 80)
%define LAF_SCRATCH_BYTES               184     ; u32 (L2 barrier/reduction scratch, default 16384)
%define LAF_PREFOLDED_GATES             188     ; u32 (1=gates pre-folded in payload)
%define LAF_SIZE                        192

; --- Struct: LoopCoopScratchLayout (64 bytes, < 64 KiB L2 barrier scratch) ---
%define LCSL_TOTAL_BYTES                0       ; u32 (16384)
%define LCSL_N_CTAS                     4       ; u32 (1..80)
%define LCSL_BAR_HDR_OFF                8       ; u32 (0x0000)
%define LCSL_PART0_OFF                  12      ; u32 (0x0040)
%define LCSL_PART1_OFF                  16      ; u32 (0x0A40)
%define LCSL_PART2_OFF                  20      ; u32 (0x1440)
%define LCSL_Z_GLOBAL_OFF               24      ; u32 (0x2840)
%define LCSL_K1V2_SMEM                  28      ; u32 (0x3C00)
%define LCSL_K2V2_SMEM                  32      ; u32 (0x3C00)
%define LCSL_K3V2_SMEM                  36      ; u32 (0x3000)
%define LCSL_TREEWY_SMEM                40      ; u32 (0x4C00)
%define LCSL_BALLOT_SMEM                44      ; u32 (0)
%define LCSL_BAR_HDR_VA                 48      ; u64 (base_va + 0x0000)
%define LCSL_Z_GLOBAL_VA                56      ; u64 (base_va + 0x2840)
%define LCSL_SIZE                       64

; --- Struct: LoopTreeWYPlan (160 bytes, <= 16-node speculative verify tree) ---
%define LTWP_N_NODES                    0       ; u32 (1..16)
%define LTWP_WIN_NODE                   4       ; i32 (-1 or 0..n_nodes-1)
%define LTWP_WIN_ANC_MASK               8       ; u32 (bitmask of winning path)
%define LTWP_MAX_DEPTH                  12      ; u32 (1..16)
%define LTWP_N_ROOTS                    16      ; u32
%define LTWP_IS_LINEAR                  20      ; u32 (1 iff parent[i] == i - 1)
%define LTWP_RES0                       24      ; u32
%define LTWP_RES1                       28      ; u32
%define LTWP_PARENT                     32      ; i32[16] (+32..+95)
%define LTWP_ANC_MASK                   96      ; u32[16] (+96..+159)
%define LTWP_SIZE                       160

; --- Struct: LoopDeepConfState (160 bytes, rolling online confidence pruning) ---
%define LDC_WIN_CAP                     0       ; u32 (1..32, default 16)
%define LDC_COUNT                       4       ; u32 (total tokens observed)
%define LDC_HEAD                        8       ; u32 (ring write cursor)
%define LDC_PRUNED                      12      ; u32 (0 or 1)
%define LDC_PRUNE_THRESH                16      ; f32 (default 1.5f)
%define LDC_LAST_CONF                   20      ; f32 (latest C_t)
%define LDC_WIN_MEAN                    24      ; f32 (current rolling window mean)
%define LDC_MIN_WIN_MEAN                28      ; f32 (min observed rolling window mean)
%define LDC_RING                        32      ; f32[32] (+32..+159)
%define LDC_SIZE                        160

; --- Struct: LoopEchoCfg (32 bytes, 1:1 with EchoLockHaltingConfig) ---
%define LECHO_T_MIN                     0       ; u32 (default 2)
%define LECHO_T_MAX                     4       ; u32 (default 4)
%define LECHO_SR_HALT                   8       ; f32 (default 0.25f)
%define LECHO_COS_HALT                  12      ; f32 (default 0.85f)
%define LECHO_BURST_SR                  16      ; f32 (default 0.35f)
%define LECHO_EMA_ALPHA                 20      ; f32 (default 0.45f)
%define LECHO_BURST_LOCK_STEPS          24      ; u32 (default 2)
%define LECHO_FLAGS                     28      ; u32 (0)
%define LECHO_SIZE                      32

; --- Struct: LoopEchoState (16 bytes, 1:1 with EchoLockHaltingState) ---
%define LEST_EMA_SR                     0       ; f32 (0.0f init, exact loop_guards.py)
%define LEST_BURST_LOCK                 4       ; u32 (0)
%define LEST_PASSES_RUN                 8       ; u32 (0)
%define LEST_RESERVED                   12      ; u32 (0)
%define LEST_SIZE                       16

; --- Struct: LoopEchoDecision (16 bytes) ---
%define LEDEC_SHOULD_HALT               0       ; u32 (0 or 1)
%define LEDEC_REASON                    4       ; u32 (LOOP_ECHO_*)
%define LEDEC_EMA_SR                    8       ; f32
%define LEDEC_BURST_LOCK                12      ; u32
%define LEDEC_SIZE                      16

section .rodata
align 16
_lr_f32_tau_low:        dd 0x40000000           ; 2.0f
_lr_f32_tau_high:       dd 0x40600000           ; 3.5f
_lr_f32_tau_severe:     dd 0x3f99999a           ; 1.2f
_lr_f32_ent_high:       dd 0x3fcccccd           ; 1.6f
_lr_f32_ent_low:        dd 0x3f666666           ; 0.9f
_lr_f32_ent_severe:     dd 0x40266666           ; 2.6f
_lr_f32_omega_def:      dd 0x3e19999a           ; 0.15f
_lr_f32_zero:           dd 0x00000000
_lr_f32_qnan:           dd 0x7fc00000

align 8
_lr_f64_zero:           dq 0.0
_lr_f64_half:           dq 0.5
_lr_f64_one:            dq 1.0
_lr_f64_two:            dq 2.0
_lr_f64_three:          dq 3.0
_lr_f64_neg708:         dq -708.0
_lr_f64_log2e:          dq 1.44269504088896340736
_lr_f64_ln2:            dq 0.69314718055994530942
_lr_f64_sqrt2:          dq 1.41421356237309504880
_lr_f64_c2:             dq 0.5
_lr_f64_c3:             dq 0.16666666666666666667
_lr_f64_c4:             dq 0.04166666666666666667
_lr_f64_c5:             dq 0.00833333333333333333
_lr_f64_c6:             dq 0.00138888888888888889
_lr_f64_c7:             dq 0.00019841269841269841
_lr_f64_l3:             dq 0.33333333333333333333
_lr_f64_l5:             dq 0.2
_lr_f64_l7:             dq 0.14285714285714285714
_lr_f64_l9:             dq 0.11111111111111111111

_lr_str_open_think:     db "<think>"            ; 7 bytes
_lr_str_close_think:    db "</think>"           ; 8 bytes
_lr_str_ws_entry:       db "workspace_entry."   ; 16 bytes
_lr_str_core_steps:     db "core_steps."        ; 11 bytes
_lr_f32_eps_1e5:        dd 0x3727c5ac           ; 1e-5f (RMSNorm)
_lr_f32_eps_1e6:        dd 0x358637bd           ; 1e-6f (_rms_match)
_lr_f32_alpha_def:      dd 0x42000000           ; 32.0f
_lr_f32_one:            dd 0x3f800000           ; 1.0f
_lr_f32_neg_one:        dd 0xbf800000           ; -1.0f
_lr_f32_sr_halt:        dd 0x3e800000           ; 0.25f
_lr_f32_cos_halt:       dd 0x3f59999a           ; 0.85f
_lr_f32_burst_sr:       dd 0x3eb33333           ; 0.35f
_lr_f32_ema_alpha:      dd 0x3ee66666           ; 0.45f
_lr_f32_rho_def:        dd 0x3f147ae1           ; 0.58f
_lr_f32_rho_max:        dd 0x3f1e377b           ; 0.618034f (RICCATI_RHO_MAX)
_lr_f64_1e12:           dq 1.0e-12
_lr_f64_ten:            dq 10.0
_lr_f32_dc_thresh_def:  dd 0x3fc00000           ; 1.5f (default DeepConf prune threshold)
_lr_f32_pos_inf:        dd 0x7f800000           ; +inf (min_win_mean sentinel)

_lr_str_coda:           db "coda."              ; 5 bytes
_lr_str_meta:           db "__metadata__"       ; 12 bytes
_lr_str_dot_mixer:      db ".mixer."            ; 7 bytes
_lr_str_dot_layer:      db ".layer."            ; 7 bytes
_lr_str_ext_st:         db ".safetensors"       ; 12 bytes
_lr_str_ext_json:       db ".json", 0           ; 6 bytes
_lr_str_k_drm:          db "delta_rms_match"    ; 15
_lr_str_k_ct1:          db "control_t1"         ; 10
_lr_str_k_tmax_lo:      db "t_max"              ; 5
_lr_str_k_tmax_hi:      db "T_max"              ; 5
_lr_str_k_maxp:         db "max_passes"         ; 10
_lr_str_k_nump:         db "num_passes"         ; 10
_lr_str_k_cstart:       db "core_start"         ; 10
_lr_str_k_cend:         db "core_end"           ; 8
_lr_str_k_erank:        db "entry_rank"         ; 10
_lr_str_k_mrank:        db "mixer_rank"         ; 10
_lr_str_k_lrank:        db "lora_rank"          ; 9
_lr_str_k_crank:        db "coda_lora_rank"     ; 14
_lr_str_k_clayers:      db "coda_lora_layers"   ; 16
_lr_str_k_lalpha:       db "lora_alpha"         ; 10
_lr_str_k_omega1:       db "loop_cd_omega"      ; 13
_lr_str_k_omega2:       db "loopcd_omega"       ; 12
_lr_str_k_ref1:         db "loop_cd_ref"        ; 11
_lr_str_k_ref2:         db "loopcd_ref"         ; 10
_lr_str_k_ver:          db "version"            ; 7
_lr_str_first:          db "first"              ; 5
_lr_str_prev:           db "prev"               ; 4
_lr_str_true:           db "true"               ; 4
_lr_str_false:          db "false"              ; 5
_lr_str_null:           db "null"               ; 4
_lr_str_k_lcfg:         db "loop_config"        ; 11
_lr_str_k_cfg:          db "config"             ; 6
_lr_str_k_acfg:         db "adapter_config"     ; 14

section .text

global loop_ctrl_default_cfg
global loop_ctrl_init
global loop_ctrl_reset
global loop_ctrl_update_think_text
global loop_resolve_omega
global loop_compute_logit_entropy_f32
global loop_ctrl_decide
global loop_ctrl_telemetry
global loop_virtual_slot_id
global loop_slot_table_init
global loop_slot_table_lookup
global loop_chase_build_plan
global loop_dloop_parse_header
global loop_st_parse_header
global loop_meta_parse_json
global loop_effective_max_slot
global loop_adapter_open_mmap
global loop_adapter_close
global loop_echolock_default_cfg
global loop_echolock_reset
global loop_echolock_eval
global loop_riccati_damp_f32
global loop_ctrl_update_think_tok
global loop_ctrl_reset_seq
global loop_coop_scratch_layout
global loop_treewy_build_plan
global loop_deepconf_init
global loop_deepconf_update
global loop_self_certainty_f32
global loop_tensor_is_zero

; ============================================================================
; 1. AdaptiveDepthController Configuration, Reset & Think-Tag Streaming Parser
; ============================================================================

; void loop_ctrl_default_cfg(LoopAutoCfg *cfg [rdi])
loop_ctrl_default_cfg:
    test    rdi, rdi
    jz      .dc_ret
    mov     dword [rdi + LCFG_MAX_PASSES], 4
    mov     dword [rdi + LCFG_NUM_LAYERS], 64
    mov     dword [rdi + LCFG_CORE_LAYERS], 16
    mov     eax, [rel _lr_f32_tau_low]
    mov     [rdi + LCFG_TAU_LOW], eax
    mov     eax, [rel _lr_f32_tau_high]
    mov     [rdi + LCFG_TAU_HIGH], eax
    mov     eax, [rel _lr_f32_tau_severe]
    mov     [rdi + LCFG_TAU_SEVERE], eax
    mov     eax, [rel _lr_f32_ent_high]
    mov     [rdi + LCFG_ENTROPY_HIGH], eax
    mov     eax, [rel _lr_f32_ent_low]
    mov     [rdi + LCFG_ENTROPY_LOW], eax
    mov     eax, [rel _lr_f32_ent_severe]
    mov     [rdi + LCFG_ENTROPY_SEVERE], eax
    mov     dword [rdi + LCFG_ESCALATE_PATIENCE], 1
    mov     dword [rdi + LCFG_MIN_HOLD_STEPS], 3
    mov     dword [rdi + LCFG_DEESCALATE_PATIENCE], 2
    mov     dword [rdi + LCFG_ALLOW_NON_THINK_EMERG], 0
    mov     eax, [rel _lr_f32_omega_def]
    mov     [rdi + LCFG_LOOPCD_OMEGA], eax
    mov     dword [rdi + LCFG_FLAGS], 0
    mov     dword [rdi + LCFG_RESERVED], 0
.dc_ret:
    ret

; void loop_ctrl_reset(LoopCtrlCtx *ctx [rdi])
loop_ctrl_reset:
    test    rdi, rdi
    jz      .rs_ret
    xor     eax, eax
    mov     [rdi + LCTX_IN_THINK], eax
    mov     dword [rdi + LCTX_CUR_PASSES], 1
    mov     [rdi + LCTX_STEPS_ELEV], eax
    mov     [rdi + LCTX_ESC_STREAK], eax
    mov     [rdi + LCTX_CALM_STREAK], eax
    mov     [rdi + LCTX_TAIL_LEN], eax
    mov     [rdi + LCTX_TOTAL_STEPS], rax
    mov     [rdi + LCTX_ESCALATIONS], rax
    mov     [rdi + LCTX_DEESCALATIONS], rax
    mov     [rdi + LCTX_COUNTS + 0], rax
    mov     [rdi + LCTX_COUNTS + 8], rax
    mov     [rdi + LCTX_COUNTS + 16], rax
    mov     [rdi + LCTX_COUNTS + 24], rax
    mov     [rdi + LCTX_COUNTS + 32], rax
    mov     [rdi + LCTX_COUNTS + 40], rax
    mov     [rdi + LCTX_COUNTS + 48], rax
    mov     [rdi + LCTX_COUNTS + 56], rax
    mov     [rdi + LCTX_TAG_TAIL + 0], rax
    mov     [rdi + LCTX_TAG_TAIL + 8], rax
.rs_ret:
    ret

; int loop_ctrl_init(LoopCtrlCtx *ctx [rdi], const LoopAutoCfg *cfg [rsi]) -> eax
loop_ctrl_init:
    test    rdi, rdi
    jz      .ci_err
    test    rsi, rsi
    jnz     .ci_copy_cfg
    ; cfg == NULL -> populate defaults directly into ctx->cfg
    push    rdi
    call    loop_ctrl_default_cfg
    pop     rdi
    jmp     .ci_validate
.ci_copy_cfg:
    ; Copy 64 B cfg -> ctx->cfg
    mov     rcx, 8
    xor     edx, edx
.ci_cp_lp:
    mov     rax, [rsi + rdx]
    mov     [rdi + rdx], rax
    add     rdx, 8
    dec     rcx
    jnz     .ci_cp_lp
.ci_validate:
    ; Validate max_passes in [1, 4]
    mov     eax, [rdi + LCFG_MAX_PASSES]
    cmp     eax, 1
    jb      .ci_err
    cmp     eax, LOOP_MAX_PASSES_LIMIT
    ja      .ci_err
    ; Validate num_layers > 0 and core_layers <= num_layers
    mov     eax, [rdi + LCFG_NUM_LAYERS]
    test    eax, eax
    jz      .ci_err
    cmp     [rdi + LCFG_CORE_LAYERS], eax
    ja      .ci_err
    ; Validate all 7 float thresholds/weights are finite (reject NaN & +-Inf!)
    mov     eax, [rdi + LCFG_TAU_LOW]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_TAU_HIGH]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_TAU_SEVERE]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_ENTROPY_HIGH]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_ENTROPY_LOW]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_ENTROPY_SEVERE]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    mov     eax, [rdi + LCFG_LOOPCD_OMEGA]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ci_err
    ; Validate hysteresis ordering: tau_high > tau_low & entropy_high > entropy_low
    movss   xmm0, [rdi + LCFG_TAU_HIGH]
    movss   xmm1, [rdi + LCFG_TAU_LOW]
    ucomiss xmm0, xmm1
    jp      .ci_err
    jbe     .ci_err
    movss   xmm0, [rdi + LCFG_ENTROPY_HIGH]
    movss   xmm1, [rdi + LCFG_ENTROPY_LOW]
    ucomiss xmm0, xmm1
    jp      .ci_err
    jbe     .ci_err
    sub     rsp, 8                              ; maintain 16B System V stack alignment
    call    loop_ctrl_reset
    add     rsp, 8
    xor     eax, eax
    ret
.ci_err:
    mov     eax, LOOP_ERR_INVALID
    ret

; Internal helper: read virtual byte window[rcx] where window = tail[0..r8-1] + text[0..r9-1]
;   Inputs: rdi=ctx, rsi=text_ptr, r8=tail_len, rcx=index -> al = byte
;   Clobbers: rax
_lr_win_byte:
    cmp     rcx, r8
    jb      .wb_tail
    mov     rax, rcx
    sub     rax, r8
    movzx   eax, byte [rsi + rax]
    ret
.wb_tail:
    movzx   eax, byte [rdi + LCTX_TAG_TAIL + rcx]
    ret

; u32 loop_ctrl_update_think_text(LoopCtrlCtx *ctx [rdi], const char *text [rsi], u64 len [rdx]) -> eax
; Exact streaming equivalence to:
;   window = self._tag_tail + token_text
;   last_open = window.rfind("<think>")
;   last_close = window.rfind("</think>")
;   if last_open > last_close: in_think=1; tail = window[last_open+7:][-16:]
;   elif last_close > last_open: in_think=0; tail = window[last_close+8:][-16:]
;   else: tail = window[-16:]
loop_ctrl_update_think_text:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                             ; [rsp+0..15] tmp_tail[16]

    test    rdi, rdi
    jz      .ut_zero
    test    rsi, rsi
    jnz     .ut_have_ptr
    xor     edx, edx
.ut_have_ptr:
    mov     r8d, [rdi + LCTX_TAIL_LEN]
    cmp     r8d, 16
    jbe     .ut_tlen_ok
    mov     r8d, 16
.ut_tlen_ok:
    mov     r9, rdx                             ; text_len
    lea     r10, [r8 + r9]                      ; total window len L

    ; r12 = last_open (-1), r13 = last_close (-1)
    mov     r12, -1
    mov     r13, -1

    ; Search backward for "<think>" (7 bytes)
    cmp     r10, 7
    jb      .ut_chk_close
    lea     rbx, [r10 - 7]                      ; i = L - 7 down to 0
    lea     r14, [rel _lr_str_open_think]
.ut_open_lp:
    xor     ebp, ebp
.ut_open_cmp:
    lea     rcx, [rbx + rbp]
    call    _lr_win_byte
    cmp     al, [r14 + rbp]
    jne     .ut_open_next
    inc     ebp
    cmp     ebp, 7
    jb      .ut_open_cmp
    mov     r12, rbx                            ; found last_open!
    jmp     .ut_chk_close
.ut_open_next:
    test    rbx, rbx
    jz      .ut_chk_close
    dec     rbx
    jmp     .ut_open_lp

.ut_chk_close:
    ; Search backward for "</think>" (8 bytes)
    cmp     r10, 8
    jb      .ut_resolve
    lea     rbx, [r10 - 8]                      ; i = L - 8 down to 0
    lea     r14, [rel _lr_str_close_think]
.ut_close_lp:
    xor     ebp, ebp
.ut_close_cmp:
    lea     rcx, [rbx + rbp]
    call    _lr_win_byte
    cmp     al, [r14 + rbp]
    jne     .ut_close_next
    inc     ebp
    cmp     ebp, 8
    jb      .ut_close_cmp
    mov     r13, rbx                            ; found last_close!
    jmp     .ut_resolve
.ut_close_next:
    test    rbx, rbx
    jz      .ut_resolve
    dec     rbx
    jmp     .ut_close_lp

.ut_resolve:
    ; Determine slice start (r15) and update in_think_mode
    xor     r15d, r15d                          ; default slice_start = 0
    cmp     r12, r13
    jg      .ut_set_open
    jl      .ut_set_close
    jmp     .ut_copy_tail
.ut_set_open:
    mov     dword [rdi + LCTX_IN_THINK], 1
    lea     r15, [r12 + 7]
    jmp     .ut_copy_tail
.ut_set_close:
    mov     dword [rdi + LCTX_IN_THINK], 0
    lea     r15, [r13 + 8]

.ut_copy_tail:
    ; Copy last min(L - r15, 16) bytes of window[r15..L) into stack tmp, then ctx->tag_tail
    mov     rbx, r10
    sub     rbx, r15                            ; rem_len = L - slice_start
    cmp     rbx, 16
    jbe     .ut_rem_ok
    lea     r15, [r10 - 16]                     ; start = L - 16
    mov     ebx, 16
.ut_rem_ok:
    xor     ebp, ebp
.ut_cp_tmp:
    cmp     rbp, rbx
    jae     .ut_cp_done
    lea     rcx, [r15 + rbp]
    call    _lr_win_byte
    mov     [rsp + rbp], al
    inc     rbp
    jmp     .ut_cp_tmp
.ut_cp_done:
    mov     [rdi + LCTX_TAIL_LEN], ebx
    xor     ebp, ebp
.ut_wr_tail:
    cmp     ebp, 16
    jae     .ut_ret_state
    xor     eax, eax
    cmp     rbp, rbx
    jae     .ut_wr_z
    movzx   eax, byte [rsp + rbp]
.ut_wr_z:
    mov     [rdi + LCTX_TAG_TAIL + rbp], al
    inc     ebp
    jmp     .ut_wr_tail

.ut_ret_state:
    mov     eax, [rdi + LCTX_IN_THINK]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ut_zero:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; float loop_resolve_omega(u32 num_passes [edi], u32 in_think_mode [esi], float cfg_omega [xmm0]) -> xmm0
; Unlocked for T >= 2 (P1 upgrade) while strictly enforcing <think>-only (Direct/post-think -> 0.0f)!
loop_resolve_omega:
    cmp     edi, 2
    jb      .ro_zero
    test    esi, esi
    jz      .ro_zero
    ret
.ro_zero:
    xorps   xmm0, xmm0
    ret

; ============================================================================
; 2. Pure-SSE2 FP64 Numerically Stable Shannon Entropy (Zero libm!)
; ============================================================================

; Internal helper: xmm0 = exp(xmm0) for xmm0 <= 0.0 (FP64, rel err < 1e-8)
; Clobbers: rax, xmm0..xmm3
_lr_exp_neg_f64:
    ucomisd xmm0, [rel _lr_f64_neg708]
    jb      .en_zero
    ; k = round(x * log2e)
    movsd   xmm1, xmm0
    mulsd   xmm1, [rel _lr_f64_log2e]
    cvtsd2si rax, xmm1                          ; signed int64 k in [-1022, 0]
    cvtsi2sd xmm2, rax
    mulsd   xmm2, [rel _lr_f64_ln2]
    subsd   xmm0, xmm2                          ; r = x - k*ln2, |r| <= 0.3466
    ; Horner degree-7 Taylor polynomial
    movsd   xmm1, [rel _lr_f64_c7]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_c6]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_c5]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_c4]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_c3]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_c2]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_one]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _lr_f64_one]
    ; Scale by 2^k via IEEE FP64 exponent
    add     rax, 1023
    cmp     rax, 1
    jl      .en_zero
    shl     rax, 52
    movq    xmm3, rax
    mulsd   xmm1, xmm3
    movsd   xmm0, xmm1
    ret
.en_zero:
    xorpd   xmm0, xmm0
    ret

; Internal helper: xmm0 = ln(xmm0) for xmm0 >= 1.0 (FP64, err < 1e-9)
; Clobbers: rax, rdx, xmm0..xmm4
_lr_ln_ge1_f64:
    movq    rax, xmm0
    mov     rdx, rax
    shr     rdx, 52
    and     edx, 0x7ff
    sub     rdx, 1023                           ; signed exponent e
    mov     rcx, 0x000fffffffffffff
    and     rax, rcx
    mov     rcx, 0x3ff0000000000000
    or      rax, rcx
    movq    xmm0, rax                           ; mantissa m in [1.0, 2.0)
    ucomisd xmm0, [rel _lr_f64_sqrt2]
    jb      .ln_range_ok
    mulsd   xmm0, [rel _lr_f64_half]            ; m in [0.7071, 1.4142]
    inc     rdx
.ln_range_ok:
    ; t = (m - 1) / (m + 1)
    movsd   xmm1, xmm0
    subsd   xmm1, [rel _lr_f64_one]             ; m - 1
    addsd   xmm0, [rel _lr_f64_one]             ; m + 1
    divsd   xmm1, xmm0                          ; t
    movsd   xmm2, xmm1
    mulsd   xmm2, xmm2                          ; t^2
    ; poly = 1 + t^2*(1/3 + t^2*(1/5 + t^2*(1/7 + t^2*(1/9))))
    movsd   xmm3, [rel _lr_f64_l9]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _lr_f64_l7]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _lr_f64_l5]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _lr_f64_l3]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _lr_f64_one]
    mulsd   xmm1, xmm3
    addsd   xmm1, xmm1                          ; 2 * t * poly = ln(m)
    cvtsi2sd xmm4, rdx
    mulsd   xmm4, [rel _lr_f64_ln2]
    addsd   xmm1, xmm4
    movsd   xmm0, xmm1
    ret

; int loop_compute_logit_entropy_f32(const float *logits [rdi], u32 n [esi], float *out_ent [rdx]) -> eax
; Computes H(p) = ln(Z) - (sum_i exp(x_i - m) * (x_i - m)) / Z clamped >= 0.0f.
; Returns LOOP_ERR_INVALID if null/empty, LOOP_ERR_NONFINITE if any NaN/Inf.
loop_compute_logit_entropy_f32:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32                             ; stack-aligned + save Z/ES/m

    test    rdi, rdi
    jz      .ent_inv
    test    rdx, rdx
    jz      .ent_inv
    test    esi, esi
    jz      .ent_inv

    mov     r12, rdi                            ; logits
    mov     r13d, esi                           ; n
    mov     rbx, rdx                            ; out_ent

    ; Pass 1: validate finite & find max m (FP64 in xmm6)
    mov     eax, [r12]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ent_nonfin
    cvtss2sd xmm6, [r12]                        ; m = double(logits[0])
    mov     ecx, 1
.ent_max_lp:
    cmp     ecx, r13d
    jae     .ent_max_dn
    mov     eax, [r12 + rcx*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ent_nonfin
    cvtss2sd xmm0, [r12 + rcx*4]
    maxsd   xmm6, xmm0
    inc     ecx
    jmp     .ent_max_lp
.ent_max_dn:
    movsd   [rsp + 0], xmm6                     ; save m
    xorpd   xmm0, xmm0
    movsd   [rsp + 8], xmm0                     ; Z = 0.0
    movsd   [rsp + 16], xmm0                    ; sum_es = 0.0

    ; Pass 2: sum Z = sum exp(x - m), sum_es = sum exp(x - m) * (x - m)
    xor     r8d, r8d
.ent_sum_lp:
    cmp     r8d, r13d
    jae     .ent_sum_dn
    cvtss2sd xmm0, [r12 + r8*4]
    subsd   xmm0, [rsp + 0]                     ; s = x - m <= 0
    movsd   [rsp + 24], xmm0                    ; save s
    call    _lr_exp_neg_f64                     ; xmm0 = e = exp(s)
    movsd   xmm1, [rsp + 8]
    addsd   xmm1, xmm0
    movsd   [rsp + 8], xmm1                     ; Z += e
    mulsd   xmm0, [rsp + 24]                    ; e * s
    addsd   xmm0, [rsp + 16]
    movsd   [rsp + 16], xmm0                    ; sum_es += e * s
    inc     r8d
    jmp     .ent_sum_lp
.ent_sum_dn:
    movsd   xmm0, [rsp + 8]                     ; Z >= 1.0
    call    _lr_ln_ge1_f64                      ; xmm0 = ln(Z)
    movsd   xmm1, [rsp + 16]                    ; sum_es
    divsd   xmm1, [rsp + 8]                     ; sum_es / Z
    subsd   xmm0, xmm1                          ; H = ln(Z) - sum_es / Z
    maxsd   xmm0, [rel _lr_f64_zero]            ; clamp >= 0.0
    cvtsd2ss xmm0, xmm0
    movss   [rbx], xmm0
    xor     eax, eax
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.ent_inv:
    mov     eax, LOOP_ERR_INVALID
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.ent_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 3. AdaptiveDepthController.decide() — Exact Hysteresis State Machine
; ============================================================================

; int loop_ctrl_decide(LoopCtrlCtx *ctx [rdi], const LoopDecideIn *in [rsi], LoopDecideOut *out [rdx]) -> eax
loop_ctrl_decide:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                             ; [rsp+0]=tau, [rsp+4]=ent, [rsp+8]=flags, [rsp+12]=prev_p

    test    rdi, rdi
    jz      .dec_inv
    test    rsi, rsi
    jz      .dec_inv
    test    rdx, rdx
    jz      .dec_inv

    mov     r12, rdi                            ; ctx
    mov     r13, rsi                            ; in
    mov     r14, rdx                            ; out
    mov     r15d, [r13 + LIN_FLAGS]
    mov     [rsp + 8], r15d

    ; 1. Optional token_text think-state update
    test    r15d, LOOP_IN_HAS_TOKEN_TEXT
    jz      .dec_chk_ovr
    mov     rdi, r12
    mov     rsi, [r13 + LIN_TEXT_PTR]
    mov     edx, [r13 + LIN_TEXT_LEN]
    call    loop_ctrl_update_think_text

.dec_chk_ovr:
    ; 2. Optional explicit in_think_mode override
    test    r15d, LOOP_IN_HAS_THINK_OVERRIDE
    jz      .dec_chk_tau
    xor     eax, eax
    cmp     dword [r13 + LIN_IN_THINK_OVR], 0
    setne   al
    mov     [r12 + LCTX_IN_THINK], eax

.dec_chk_tau:
    ; 3. Validate tau if provided
    mov     eax, [rel _lr_f32_qnan]
    mov     [rsp + 0], eax                      ; tau = NaN if absent
    mov     [rsp + 4], eax                      ; ent = NaN if absent
    xor     ebx, ebx                            ; bit0=has_tau, bit1=has_ent
    test    r15d, LOOP_IN_HAS_TAU
    jz      .dec_chk_ent
    mov     eax, [r13 + LIN_TAU]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .dec_nonfin
    mov     [rsp + 0], eax
    or      ebx, 1

.dec_chk_ent:
    ; 4. Validate pass1_entropy or compute from pass1_logits
    test    r15d, LOOP_IN_HAS_ENTROPY
    jz      .dec_chk_logits
    mov     eax, [r13 + LIN_ENTROPY]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .dec_nonfin
    mov     [rsp + 4], eax
    or      ebx, 2
    jmp     .dec_triggers

.dec_chk_logits:
    test    r15d, LOOP_IN_HAS_LOGITS
    jz      .dec_triggers
    mov     rdi, [r13 + LIN_LOGITS_PTR]
    mov     esi, [r13 + LIN_LOGITS_LEN]
    lea     rdx, [rsp + 4]
    call    loop_compute_logit_entropy_f32
    test    eax, eax
    jnz     .dec_ret_err
    or      ebx, 2

.dec_triggers:
    ; Compute exact triggers (using ebx: bit0=has_tau, bit1=has_ent):
    ;   r8d  = tau_trigger    : has_tau && (tau <= cfg.tau_low)
    ;   r9d  = ent_trigger    : has_ent && (ent >  cfg.entropy_high)
    ;   r10d = severe_trigger
    ;   r11d = is_calm        : (!has_tau || tau >= tau_high) && (!has_ent || ent <= ent_low)
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    mov     ecx, 1                              ; tau_calm = 1
    mov     edx, 1                              ; ent_calm = 1

    test    ebx, 1
    jz      .dec_tr_ent
    movss   xmm0, [rsp + 0]                     ; tau
    ucomiss xmm0, [r12 + LCFG_TAU_LOW]
    setbe   r8b
    ucomiss xmm0, [r12 + LCFG_TAU_HIGH]
    setae   cl
.dec_tr_ent:
    test    ebx, 2
    jz      .dec_tr_sev
    movss   xmm1, [rsp + 4]                     ; ent
    ucomiss xmm1, [r12 + LCFG_ENTROPY_HIGH]
    seta    r9b
    ucomiss xmm1, [r12 + LCFG_ENTROPY_LOW]
    setbe   dl

.dec_tr_sev:
    mov     r11d, ecx
    and     r11d, edx                           ; is_calm = tau_calm && ent_calm

    ; severe_trigger:
    ;   (has_tau && tau <= tau_severe && ent_trigger)
    ;   || (has_ent && ent >= ent_severe && tau_trigger)
    ;   || (!has_tau && has_ent && ent >= ent_severe)
    ;   || (!has_ent && has_tau && tau <= tau_severe)
    xor     eax, eax                            ; tau_sev_cond = has_tau && tau <= tau_severe
    test    ebx, 1
    jz      .dec_sv_e
    movss   xmm0, [rsp + 0]
    ucomiss xmm0, [r12 + LCFG_TAU_SEVERE]
    setbe   al
.dec_sv_e:
    xor     ebp, ebp                            ; ent_sev_cond = has_ent && ent >= ent_severe
    test    ebx, 2
    jz      .dec_sv_comb
    movss   xmm1, [rsp + 4]
    ucomiss xmm1, [r12 + LCFG_ENTROPY_SEVERE]
    setae   bpl
.dec_sv_comb:
    ; term 1: tau_sev_cond && ent_trigger
    mov     ecx, eax
    and     ecx, r9d
    or      r10d, ecx
    ; term 2: ent_sev_cond && tau_trigger
    mov     ecx, ebp
    and     ecx, r8d
    or      r10d, ecx
    ; term 3: !has_tau && ent_sev_cond
    test    ebx, 1
    jnz     .dec_sv_t4
    or      r10d, ebp
.dec_sv_t4:
    ; term 4: !has_ent && tau_sev_cond
    test    ebx, 2
    jnz     .dec_state_mach
    or      r10d, eax

.dec_state_mach:
    mov     eax, [r12 + LCTX_CUR_PASSES]
    mov     [rsp + 12], eax                     ; prev_passes
    mov     ebp, LOOP_REASON_STEADY             ; reason

    cmp     dword [r12 + LCTX_IN_THINK], 0
    jne     .dec_in_think

    ; --- NOT in_think_mode ---
    cmp     dword [r12 + LCFG_ALLOW_NON_THINK_EMERG], 0
    je      .dec_direct_t1
    test    r10d, r10d
    jz      .dec_direct_t1
    ; non_think_emergency: current_passes = min(2, max_passes)
    mov     eax, [r12 + LCFG_MAX_PASSES]
    cmp     eax, 2
    jbe     .dec_nte_ok
    mov     eax, 2
.dec_nte_ok:
    mov     [r12 + LCTX_CUR_PASSES], eax
    inc     dword [r12 + LCTX_STEPS_ELEV]
    mov     ebp, LOOP_REASON_NON_THINK_EMERGENCY
    cmp     dword [rsp + 12], 1
    jne     .dec_finalize
    cmp     eax, 1
    jbe     .dec_finalize
    inc     qword [r12 + LCTX_ESCALATIONS]
    jmp     .dec_finalize

.dec_direct_t1:
    cmp     dword [r12 + LCTX_CUR_PASSES], 1
    jbe     .dec_dt1_clr
    inc     qword [r12 + LCTX_DEESCALATIONS]
.dec_dt1_clr:
    mov     dword [r12 + LCTX_CUR_PASSES], 1
    mov     dword [r12 + LCTX_STEPS_ELEV], 0
    mov     dword [r12 + LCTX_ESC_STREAK], 0
    mov     dword [r12 + LCTX_CALM_STREAK], 0
    mov     ebp, LOOP_REASON_DIRECT_T1
    jmp     .dec_finalize

    ; --- IN think mode ---
.dec_in_think:
    mov     eax, r8d
    or      eax, r9d
    jz      .dec_no_trigger

    ; tau_trigger || ent_trigger
    inc     dword [r12 + LCTX_ESC_STREAK]
    mov     dword [r12 + LCTX_CALM_STREAK], 0
    mov     eax, [r12 + LCTX_ESC_STREAK]
    cmp     eax, [r12 + LCFG_ESCALATE_PATIENCE]
    jb      .dec_esc_wait

    ; Choose target_t (eax) & reason (ebp)
    mov     ecx, [r12 + LCFG_MAX_PASSES]
    test    r10d, r10d
    jz      .dec_chk_ent_t3
    cmp     ecx, 4
    jb      .dec_chk_ent_t3
    mov     eax, 4
    mov     ebp, LOOP_REASON_SEVERE_T4
    jmp     .dec_apply_target
.dec_chk_ent_t3:
    test    r9d, r9d
    jz      .dec_tau_t2
    mov     eax, 3
    cmp     eax, ecx
    jbe     .dec_t3_ok
    mov     eax, ecx
.dec_t3_ok:
    mov     ebp, LOOP_REASON_ENTROPY_T3
    jmp     .dec_apply_target
.dec_tau_t2:
    mov     eax, 2
    cmp     eax, ecx
    jbe     .dec_t2_ok
    mov     eax, ecx
.dec_t2_ok:
    mov     ebp, LOOP_REASON_TAU_DROP_T2

.dec_apply_target:
    mov     edx, [r12 + LCTX_CUR_PASSES]
    cmp     eax, edx
    ja      .dec_do_esc
    jb      .dec_hold_elev
    inc     dword [r12 + LCTX_STEPS_ELEV]
    jmp     .dec_finalize
.dec_do_esc:
    inc     qword [r12 + LCTX_ESCALATIONS]
    mov     [r12 + LCTX_CUR_PASSES], eax
    mov     dword [r12 + LCTX_STEPS_ELEV], 1
    jmp     .dec_finalize
.dec_hold_elev:
    ; reason = hysteresis_hold_t{2,3,4} or generic hysteresis_hold for T>4
    mov     ebp, LOOP_REASON_HYSTERESIS_HOLD
    cmp     edx, 4
    ja      .dec_he_done
    lea     ebp, [edx + (LOOP_REASON_HYSTERESIS_HOLD_T2 - 2)]
.dec_he_done:
    inc     dword [r12 + LCTX_STEPS_ELEV]
    jmp     .dec_finalize
.dec_esc_wait:
    mov     ebp, LOOP_REASON_ESCALATE_WAIT
    jmp     .dec_finalize

.dec_no_trigger:
    mov     dword [r12 + LCTX_ESC_STREAK], 0
    cmp     dword [r12 + LCTX_CUR_PASSES], 1
    jbe     .dec_think_easy
    inc     dword [r12 + LCTX_STEPS_ELEV]
    test    r11d, r11d                          ; is_calm?
    jz      .dec_not_calm
    mov     eax, [r12 + LCTX_STEPS_ELEV]
    cmp     eax, [r12 + LCFG_MIN_HOLD_STEPS]
    jbe     .dec_hyst_hold
    inc     dword [r12 + LCTX_CALM_STREAK]
    mov     eax, [r12 + LCTX_CALM_STREAK]
    cmp     eax, [r12 + LCFG_DEESCALATE_PATIENCE]
    jb      .dec_calm_wait
    mov     dword [r12 + LCTX_CUR_PASSES], 1
    mov     dword [r12 + LCTX_STEPS_ELEV], 0
    mov     dword [r12 + LCTX_CALM_STREAK], 0
    inc     qword [r12 + LCTX_DEESCALATIONS]
    mov     ebp, LOOP_REASON_DEESCALATE_T1
    jmp     .dec_finalize
.dec_calm_wait:
    mov     ebp, LOOP_REASON_CALM_WAIT
    jmp     .dec_finalize
.dec_not_calm:
    mov     dword [r12 + LCTX_CALM_STREAK], 0
.dec_hyst_hold:
    mov     ebp, LOOP_REASON_HYSTERESIS_HOLD
    jmp     .dec_finalize
.dec_think_easy:
    mov     ebp, LOOP_REASON_THINK_EASY_T1

.dec_finalize:
    ; Resolve LoopCD-Hidden omega & update telemetry counts
    mov     edi, [r12 + LCTX_CUR_PASSES]
    mov     esi, [r12 + LCTX_IN_THINK]
    movss   xmm0, [r12 + LCFG_LOOPCD_OMEGA]
    call    loop_resolve_omega

    mov     eax, [r12 + LCTX_CUR_PASSES]
    lea     ecx, [eax - 1]
    inc     qword [r12 + LCTX_COUNTS + rcx*8]
    inc     qword [r12 + LCTX_TOTAL_STEPS]

    ; Fill LoopDecideOut
    mov     [r14 + LOUT_NUM_PASSES], eax
    movss   [r14 + LOUT_OMEGA], xmm0
    mov     ecx, [r12 + LCTX_IN_THINK]
    mov     [r14 + LOUT_IN_THINK], ecx
    mov     [r14 + LOUT_REASON], ebp
    mov     ecx, [rsp + 4]
    mov     [r14 + LOUT_ENTROPY], ecx
    mov     ecx, [rsp + 0]
    mov     [r14 + LOUT_TAU], ecx
    mov     ecx, ebx
    shr     ecx, 1
    and     ecx, 1
    mov     [r14 + LOUT_HAS_ENTROPY], ecx
    mov     ecx, ebx
    and     ecx, 1
    mov     [r14 + LOUT_HAS_TAU], ecx

    xor     eax, eax
.dec_ret_err:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.dec_inv:
    mov     eax, LOOP_ERR_INVALID
    jmp     .dec_ret_err
.dec_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    jmp     .dec_ret_err

; void loop_ctrl_telemetry(const LoopCtrlCtx *ctx [rdi], LoopTelemetry *out [rsi])
loop_ctrl_telemetry:
    test    rdi, rdi
    jz      .tel_ret
    test    rsi, rsi
    jz      .tel_ret
    mov     rax, [rdi + LCTX_TOTAL_STEPS]
    mov     [rsi + LTEL_TOTAL_STEPS], rax
    xor     r10d, r10d                          ; sum_t = sum_{k=1..8} k * counts[k-1]
    xor     ecx, ecx                            ; k_idx = 0..7
.tel_cp_lp:
    cmp     ecx, LOOP_MAX_PASSES_LIMIT
    jae     .tel_cp_dn
    mov     rdx, [rdi + LCTX_COUNTS + rcx*8]
    mov     [rsi + LTEL_COUNTS + rcx*8], rdx
    lea     r8d, [ecx + 1]
    imul    rdx, r8
    add     r10, rdx
    inc     ecx
    jmp     .tel_cp_lp
.tel_cp_dn:
    mov     r8, [rdi + LCTX_ESCALATIONS]
    mov     [rsi + LTEL_ESCALATIONS], r8
    mov     r9, [rdi + LCTX_DEESCALATIONS]
    mov     [rsi + LTEL_DEESCALATIONS], r9

    test    rax, rax
    jnz     .tel_calc
    xorpd   xmm0, xmm0
    movsd   [rsi + LTEL_AVG_PASSES], xmm0
    movsd   xmm1, [rel _lr_f64_one]
    movsd   [rsi + LTEL_REL_COST], xmm1
    movsd   [rsi + LTEL_SAVINGS_T3], xmm0
    movsd   [rsi + LTEL_SAVINGS_T4], xmm0
    ret

.tel_calc:
    cvtsi2sd xmm0, r10
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1                          ; avg_t
    movsd   [rsi + LTEL_AVG_PASSES], xmm0

    ; core_frac = core_layers / num_layers
    mov     ecx, [rdi + LCFG_CORE_LAYERS]
    mov     edx, [rdi + LCFG_NUM_LAYERS]
    cvtsi2sd xmm2, rcx
    cvtsi2sd xmm3, rdx
    divsd   xmm2, xmm3                          ; core_frac

    ; avg_cost = 1.0 + (avg_t - 1.0) * core_frac
    movsd   xmm4, xmm0
    subsd   xmm4, [rel _lr_f64_one]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel _lr_f64_one]
    movsd   [rsi + LTEL_REL_COST], xmm4

    ; cost_t3 = 1.0 + 2.0 * core_frac; savings_T3 = max(0.0, 1.0 - avg_cost / cost_t3)
    movsd   xmm5, xmm2
    mulsd   xmm5, [rel _lr_f64_two]
    addsd   xmm5, [rel _lr_f64_one]
    movsd   xmm6, xmm4
    divsd   xmm6, xmm5
    movsd   xmm7, [rel _lr_f64_one]
    subsd   xmm7, xmm6
    maxsd   xmm7, [rel _lr_f64_zero]
    movsd   [rsi + LTEL_SAVINGS_T3], xmm7

    ; cost_t4 = 1.0 + 3.0 * core_frac; savings_T4 = max(0.0, 1.0 - avg_cost / cost_t4)
    movsd   xmm5, xmm2
    mulsd   xmm5, [rel _lr_f64_three]
    addsd   xmm5, [rel _lr_f64_one]
    movsd   xmm6, xmm4
    divsd   xmm6, xmm5
    movsd   xmm7, [rel _lr_f64_one]
    subsd   xmm7, xmm6
    maxsd   xmm7, [rel _lr_f64_zero]
    movsd   [rsi + LTEL_SAVINGS_T4], xmm7
.tel_ret:
    ret

; ============================================================================
; 4. Virtual `visit_index` GDN / KV Slot Routing Table & CHASE Bridge Planner
; ============================================================================

; int loop_virtual_slot_id(u32 num_layers [edi], u32 core_start [esi], u32 core_end [edx],
;                          u32 max_passes [ecx], u32 layer_idx [r8d], u32 visit_index [r9d]) -> eax
; Exact match to VirtualLoopStateCache.virtual_slot_id (returns -1 if illegal!).
loop_virtual_slot_id:
    cmp     r8d, edi
    jae     .vs_err
    cmp     r9d, ecx
    jae     .vs_err
    test    r9d, r9d
    jnz     .vs_rec
    mov     eax, r8d
    ret
.vs_rec:
    cmp     r8d, esi
    jb      .vs_err
    cmp     r8d, edx
    jae     .vs_err
    mov     eax, edx
    sub     eax, esi                            ; num_core = core_end - core_start
    lea     r10d, [r9d - 1]                     ; visit_index - 1
    imul    eax, r10d
    add     eax, edi                            ; + num_layers
    mov     r11d, r8d
    sub     r11d, esi                           ; + (layer_idx - core_start)
    add     eax, r11d
    ret
.vs_err:
    mov     eax, -1
    ret

; int loop_slot_table_init(LoopSlotTable *tbl [rdi], u32 num_layers [esi], u32 core_start [edx],
;                          u32 core_end [ecx], u32 max_passes [r8d], u64 kv_layer_bytes [r9]) -> eax
; Populates all [num_layers][4] O(1) virtual GDN & KV slot descriptors.
loop_slot_table_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                              ; maintain 16B alignment before internal calls

    test    rdi, rdi
    jz      .st_err
    test    esi, esi
    jz      .st_err
    cmp     esi, LOOP_MAX_LAYERS
    ja      .st_err
    cmp     edx, ecx
    jae     .st_err
    cmp     ecx, esi
    ja      .st_err
    cmp     r8d, 1
    jb      .st_err
    cmp     r8d, LOOP_MAX_VISITS
    ja      .st_err

    mov     r12, rdi                            ; tbl
    mov     [r12 + LTBL_NUM_LAYERS], esi
    mov     [r12 + LTBL_CORE_START], edx
    mov     [r12 + LTBL_CORE_END], ecx
    mov     [r12 + LTBL_MAX_PASSES], r8d
    mov     [r12 + LTBL_KV_LAYER_BYTES], r9

    ; Count base/core GDN & FA layers (3:1 hybrid schedule: ((l+1) & 3) == 0 => Full Attn)
    xor     r13d, r13d                          ; n_gdn_base
    xor     r14d, r14d                          ; n_fa_base
    xor     r15d, r15d                          ; n_gdn_core
    xor     ebp, ebp                            ; n_fa_core
    xor     ebx, ebx                            ; l = 0
.st_cnt_lp:
    cmp     ebx, esi
    jae     .st_cnt_dn
    lea     eax, [ebx + 1]
    and     eax, 3
    jnz     .st_cnt_gdn
    inc     r14d
    cmp     ebx, edx
    jb      .st_cnt_nxt
    cmp     ebx, ecx
    jae     .st_cnt_nxt
    inc     ebp
    jmp     .st_cnt_nxt
.st_cnt_gdn:
    inc     r13d
    cmp     ebx, edx
    jb      .st_cnt_nxt
    cmp     ebx, ecx
    jae     .st_cnt_nxt
    inc     r15d
.st_cnt_nxt:
    inc     ebx
    jmp     .st_cnt_lp
.st_cnt_dn:
    mov     [r12 + LTBL_N_GDN_BASE], r13d
    mov     [r12 + LTBL_N_GDN_CORE], r15d
    mov     [r12 + LTBL_N_FA_BASE], r14d
    mov     [r12 + LTBL_N_FA_CORE], ebp
    mov     eax, r15d
    imul    rax, LOOP_GDN_SSM_LAYER_BYTES
    mov     [r12 + LTBL_EXTRA_GDN_PER_PASS], rax
    mov     eax, ebp
    imul    rax, r9
    mov     [r12 + LTBL_EXTRA_KV_PER_PASS], rax
    mov     eax, r15d
    imul    rax, LOOP_GDN_CONV_LAYER_BYTES
    mov     [r12 + LTBL_EXTRA_CONV_PER_PASS], rax

    ; Fill entries [l][v] for l in 0..num_layers-1, v in 0..LOOP_MAX_VISITS-1
    xor     ebx, ebx                            ; l = 0
    xor     r10d, r10d                          ; running base_gdn_idx
    xor     r11d, r11d                          ; running base_fa_idx
    xor     r14d, r14d                          ; running core_gdn_off
    xor     r15d, r15d                          ; running core_fa_off
.st_l_lp:
    cmp     ebx, [r12 + LTBL_NUM_LAYERS]
    jae     .st_ok
    ; Layer flags: bit0=is_core, bit1=is_fa, bit2=is_coda (40..51)
    xor     ebp, ebp
    cmp     ebx, [r12 + LTBL_CORE_START]
    jb      .st_l_fa
    cmp     ebx, [r12 + LTBL_CORE_END]
    jae     .st_l_coda
    or      ebp, LOOP_SLOT_FLG_CORE
    jmp     .st_l_fa
.st_l_coda:
    ; Coda layers: [core_end, core_end + 12) (40..51 for Qwen3.8-27B)
    mov     eax, [r12 + LTBL_CORE_END]
    add     eax, 12
    cmp     ebx, eax
    jae     .st_l_fa
    or      ebp, LOOP_SLOT_FLG_CODA
.st_l_fa:
    lea     eax, [ebx + 1]
    and     eax, 3
    jnz     .st_l_vloop
    or      ebp, LOOP_SLOT_FLG_FA

.st_l_vloop:
    xor     ecx, ecx                            ; v = 0..3
.st_v_lp:
    cmp     ecx, LOOP_MAX_VISITS
    jae     .st_l_adv
    ; entry ptr = tbl + 64 + (l*8 + v) * 32
    lea     rax, [rbx*8 + rcx]
    shl     rax, 5
    lea     r8, [r12 + LTBL_ENTRIES_OFF + rax]

    ; Compute virtual_slot_id
    push    rcx
    push    r8
    push    r10
    push    r11
    mov     edi, [r12 + LTBL_NUM_LAYERS]
    mov     esi, [r12 + LTBL_CORE_START]
    mov     edx, [r12 + LTBL_CORE_END]
    mov     r9d, ecx                            ; visit_index
    mov     ecx, [r12 + LTBL_MAX_PASSES]
    mov     r8d, ebx                            ; layer_idx
    call    loop_virtual_slot_id
    pop     r11
    pop     r10
    pop     r8
    pop     rcx

    mov     [r8 + LSL_VIRT_ID], eax
    mov     dword [r8 + LSL_GDN_SLOT], -1
    mov     dword [r8 + LSL_KV_SLOT], -1
    mov     [r8 + LSL_FLAGS], ebp
    mov     qword [r8 + LSL_GDN_SSM_OFF], 0
    mov     qword [r8 + LSL_KV_LAYER_OFF], 0

    test    eax, eax
    js      .st_v_nxt                           ; invalid slot -> leave -1

    or      dword [r8 + LSL_FLAGS], LOOP_SLOT_FLG_VALID
    test    ebp, LOOP_SLOT_FLG_FA
    jnz     .st_v_fa

    ; GDN slot index
    test    ecx, ecx
    jnz     .st_v_gdn_rec
    mov     eax, r10d                           ; base GDN slot 0..47
    jmp     .st_v_gdn_set
.st_v_gdn_rec:
    ; n_gdn_base + (v - 1) * n_gdn_core + core_gdn_off
    mov     eax, [r12 + LTBL_N_GDN_CORE]
    lea     edx, [ecx - 1]
    imul    eax, edx
    add     eax, [r12 + LTBL_N_GDN_BASE]
    add     eax, r14d
.st_v_gdn_set:
    mov     [r8 + LSL_GDN_SLOT], eax
    mov     edx, eax
    imul    rdx, LOOP_GDN_SSM_LAYER_BYTES
    mov     [r8 + LSL_GDN_SSM_OFF], rdx
    jmp     .st_v_nxt

.st_v_fa:
    test    ecx, ecx
    jnz     .st_v_fa_rec
    mov     eax, r11d                           ; base FA slot 0..15
    jmp     .st_v_fa_set
.st_v_fa_rec:
    ; n_fa_base + (v - 1) * n_fa_core + core_fa_off
    mov     eax, [r12 + LTBL_N_FA_CORE]
    lea     edx, [ecx - 1]
    imul    eax, edx
    add     eax, [r12 + LTBL_N_FA_BASE]
    add     eax, r15d
.st_v_fa_set:
    mov     [r8 + LSL_KV_SLOT], eax
    mov     edx, eax
    imul    rdx, [r12 + LTBL_KV_LAYER_BYTES]
    mov     [r8 + LSL_KV_LAYER_OFF], rdx

.st_v_nxt:
    inc     ecx
    jmp     .st_v_lp

.st_l_adv:
    test    ebp, LOOP_SLOT_FLG_FA
    jnz     .st_adv_fa
    inc     r10d
    test    ebp, LOOP_SLOT_FLG_CORE
    jz      .st_adv_l
    inc     r14d
    jmp     .st_adv_l
.st_adv_fa:
    inc     r11d
    test    ebp, LOOP_SLOT_FLG_CORE
    jz      .st_adv_l
    inc     r15d
.st_adv_l:
    inc     ebx
    jmp     .st_l_lp

.st_ok:
    xor     eax, eax
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.st_err:
    mov     eax, LOOP_ERR_INVALID
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; const LoopSlotEntry *loop_slot_table_lookup(const LoopSlotTable *tbl [rdi], u32 layer_idx [esi], u32 visit_index [edx]) -> rax
loop_slot_table_lookup:
    test    rdi, rdi
    jz      .sl_null
    cmp     esi, [rdi + LTBL_NUM_LAYERS]
    jae     .sl_null
    cmp     edx, [rdi + LTBL_MAX_PASSES]
    jae     .sl_null
    lea     rax, [rsi*8 + rdx]
    shl     rax, 5
    lea     rax, [rdi + LTBL_ENTRIES_OFF + rax]
    ret
.sl_null:
    xor     eax, eax
    ret

; int loop_chase_build_plan(u32 passes_executed [edi], u32 max_passes [esi],
;                           u32 init_pass_mask [edx], LoopChasePlan *out [rcx]) -> eax
; Computes exact skipped-pass parameters for k_loop_gdn_chase_decay_sm70.
; `init_pass_mask` bit p is 1 iff pass p (p >= 1) has already been initialized.
loop_chase_build_plan:
    test    rcx, rcx
    jz      .ch_err
    cmp     edi, 1
    jb      .ch_err
    cmp     esi, 1
    jb      .ch_err
    cmp     esi, 8
    ja      .ch_err
    mov     dword [rcx + LCHP_N_CORE_GDN], 12
    mov     dword [rcx + LCHP_SSM_PASS_STRIDE], LOOP_GDN_CORE_PASS_BYTES
    mov     dword [rcx + LCHP_SSM_LAYER_STRIDE], LOOP_GDN_SSM_LAYER_BYTES
    mov     qword [rcx + LCHP_CONV_SRC_OFF], LOOP_GDN_CONV_CORE_BASE_OFF
    mov     dword [rcx + LCHP_CONV_BYTES], LOOP_GDN_CONV_LAYER_BYTES
    mov     dword [rcx + LCHP_CONV_PASS_STRIDE], LOOP_GDN_CONV_CORE_PASS_BYTES
    mov     dword [rcx + LCHP_CONV_LAYER_STRIDE], LOOP_GDN_CONV_LAYER_BYTES
    mov     dword [rcx + LCHP_RESERVED], 0
    cmp     edi, esi
    ja      .ch_err
    je      .ch_none
    mov     [rcx + LCHP_FIRST_SKIP], edi
    mov     eax, esi
    sub     eax, edi
    mov     [rcx + LCHP_N_SKIP], eax
    ; active_mask = (init_pass_mask >> passes_executed) & ((1 << n_skip) - 1)
    mov     r9, rcx
    mov     ecx, edi
    mov     r8d, edx
    shr     r8d, cl
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    dec     eax
    and     r8d, eax
    mov     [r9 + LCHP_ACTIVE_MASK], r8d
    ; Unified virtual-slot offsets (slots 0..47 = Pass 0; slots 48+ = extra passes):
    ;   Caller with separate extra-pass pools computes:
    ;     ssm_base_va      = G_LOOP_SSM_VA  + (plan.ssm_first_pass_off - 48*1572864)
    ;     conv_src_base_va = G_ST_VA + ST_CONV_OFF + plan.conv_src_off
    ;     conv_dst_base_va = G_LOOP_CONV_VA + (plan.conv_dst_first_off - 48*61440)
    lea     eax, [edi - 1]
    imul    rax, LOOP_GDN_CORE_PASS_BYTES
    add     rax, (48 * LOOP_GDN_SSM_LAYER_BYTES)
    mov     [r9 + LCHP_SSM_FIRST_OFF], rax
    lea     eax, [edi - 1]
    imul    rax, LOOP_GDN_CONV_CORE_PASS_BYTES
    add     rax, (48 * LOOP_GDN_CONV_LAYER_BYTES)
    mov     [r9 + LCHP_CONV_DST_FIRST_OFF], rax
    xor     eax, eax
    ret
.ch_none:
    mov     [rcx + LCHP_FIRST_SKIP], edi
    mov     dword [rcx + LCHP_N_SKIP], 0
    mov     dword [rcx + LCHP_ACTIVE_MASK], 0
    mov     qword [rcx + LCHP_SSM_FIRST_OFF], 0
    mov     qword [rcx + LCHP_CONV_DST_FIRST_OFF], 0
    xor     eax, eax
    ret
.ch_err:
    mov     eax, LOOP_ERR_INVALID
    ret

; ============================================================================
; 5. `.dloop` (68B Header + 128B-Aligned) & `.safetensors` Loader Stub
; ============================================================================

; int loop_dloop_parse_header(const void *buf [rdi], u64 len [rsi], LoopAdapterFile *out [rdx]) -> eax
; Parses & validates BOTH `.dloop` v1 (68B) and v2 (96B) headers cleanly.
loop_dloop_parse_header:
    push    rbx
    push    r12
    test    rdi, rdi
    jz      .dp_inv
    test    rdx, rdx
    jz      .dp_inv
    cmp     rsi, DLOOP_HEADER_BYTES
    jb      .dp_bounds

    ; Verify 8-byte magic "DLOOP70\0"
    mov     rax, DLOOP_MAGIC_QWORD
    cmp     [rdi + 0], rax
    jne     .dp_fmt
    ; Verify version in {1, 2, 3} -> rbx = hdr_bytes (68 or 96), r12d = version
    mov     r12d, [rdi + 8]
    cmp     r12d, DLOOP_BINARY_VERSION
    je      .dp_v1_sz
    cmp     r12d, DLOOP_BINARY_VERSION_V2
    je      .dp_v23_sz
    cmp     r12d, DLOOP_BINARY_VERSION_V3
    jne     .dp_fmt
.dp_v23_sz:
    cmp     rsi, DLOOP_HEADER_V2_BYTES
    jb      .dp_bounds
    mov     ebx, DLOOP_HEADER_V2_BYTES
    ; v2/v3 rms_match_eps (+84) must be finite
    mov     eax, [rdi + 84]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .dp_fmt
    cmp     r12d, DLOOP_BINARY_VERSION_V3
    jne     .dp_chk_no_v3_flags
    ; v3 n_ctas_coop (+88) <= 80, scratch_bytes (+92) == 0 or in [16384, 65536]
    mov     eax, [rdi + 88]
    cmp     eax, LOOP_COOP_MAX_CTAS
    ja      .dp_fmt
    mov     eax, [rdi + 92]
    test    eax, eax
    jz      .dp_val_common
    cmp     eax, LOOP_COOP_SCRATCH_BYTES
    jb      .dp_fmt
    cmp     eax, LOOP_COOP_SCRATCH_MAX_BYTES
    ja      .dp_fmt
    jmp     .dp_val_common
.dp_v1_sz:
    mov     ebx, DLOOP_HEADER_BYTES
.dp_chk_no_v3_flags:
    ; Reject v3-only DLOOP_FLAG_MATRICES_FP16 on v1/v2 headers!
    test    dword [rdi + 12], DLOOP_FLAG_MATRICES_FP16
    jnz     .dp_fmt

.dp_val_common:
    ; Validate core_start < core_end <= num_layers, max_passes in [1..8]
    mov     r8d,  [rdi + 16]                    ; num_layers
    mov     r9d,  [rdi + 20]                    ; core_start
    mov     r10d, [rdi + 24]                    ; core_end
    mov     r11d, [rdi + 32]                    ; max_passes
    test    r8d, r8d
    jz      .dp_fmt
    cmp     r9d, r10d
    jae     .dp_fmt
    cmp     r10d, r8d
    ja      .dp_fmt
    cmp     r11d, 1
    jb      .dp_fmt
    cmp     r11d, 8
    ja      .dp_fmt
    cmp     dword [rdi + 28], 0                 ; hidden_size > 0
    je      .dp_fmt
    cmp     dword [rdi + 36], 0                 ; entry_rank > 0
    je      .dp_fmt
    cmp     dword [rdi + 40], 0                 ; mixer_rank > 0
    je      .dp_fmt
    cmp     dword [rdi + 44], 0                 ; lora_rank > 0
    je      .dp_fmt
    mov     eax, [rdi + 56]                     ; lora_alpha finite
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .dp_fmt
    mov     eax, [rdi + 60]                     ; rms_eps finite
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .dp_fmt
    mov     eax, [rdi + 64]                     ; loopcd_omega finite
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .dp_fmt

    ; Validate manifest_len >= 2, JSON '{' start, & 128B-aligned data_start_off <= file len
    mov     ecx, [rdi + 52]                     ; manifest_len
    cmp     ecx, 2
    jb      .dp_fmt
    lea     rax, [rcx + rbx]
    cmp     rax, rsi
    ja      .dp_bounds
    cmp     byte [rdi + rbx], '{'
    jne     .dp_fmt
    add     rax, (DLOOP_DATA_ALIGN - 1)
    and     rax, ~(DLOOP_DATA_ALIGN - 1)        ; data_start_off
    cmp     rax, rsi
    ja      .dp_bounds

    ; Zero entire LoopAdapterFile (192 B) first
    push    rax
    push    rcx
    xor     eax, eax
    mov     ecx, (LAF_SIZE / 8)
.dp_z_lp:
    mov     [rdx + rcx*8 - 8], rax
    dec     ecx
    jnz     .dp_z_lp
    pop     rcx
    pop     rax

    ; Populate common LoopAdapterFile fields
    mov     [rdx + LAF_MMAP_BASE], rdi
    mov     [rdx + LAF_FILE_SIZE], rsi
    mov     dword [rdx + LAF_FORMAT], LOOP_FMT_DLOOP
    mov     r8d,  [rdi + 12]
    mov     [rdx + LAF_FLAGS], r8d
    mov     [rdx + LAF_DLOOP_VERSION], r12d
    mov     r8d,  [rdi + 16]
    mov     [rdx + LAF_NUM_LAYERS], r8d
    mov     [rdx + LAF_CORE_START], r9d
    mov     [rdx + LAF_CORE_END], r10d
    mov     r8d,  [rdi + 28]
    mov     [rdx + LAF_HIDDEN_SIZE], r8d
    mov     [rdx + LAF_MAX_PASSES], r11d
    mov     r8d,  [rdi + 36]
    mov     [rdx + LAF_ENTRY_RANK], r8d
    mov     r8d,  [rdi + 40]
    mov     [rdx + LAF_MIXER_RANK], r8d
    mov     r8d,  [rdi + 44]
    mov     [rdx + LAF_LORA_RANK], r8d
    mov     r8d,  [rdi + 48]
    mov     [rdx + LAF_NUM_TENSORS], r8d
    mov     [rdx + LAF_MANIFEST_LEN], ecx
    mov     r8d,  [rdi + 56]
    mov     [rdx + LAF_LORA_ALPHA], r8d
    mov     r8d,  [rdi + 60]
    mov     [rdx + LAF_RMS_EPS], r8d
    mov     r8d,  [rdi + 64]
    mov     [rdx + LAF_LOOPCD_OMEGA], r8d
    lea     r8, [rdi + rbx]
    mov     [rdx + LAF_MANIFEST_PTR], r8
    mov     [rdx + LAF_DATA_START_OFF], rax
    lea     r8, [rdi + rax]
    mov     [rdx + LAF_DATA_PTR], r8
    mov     r9, rsi
    sub     r9, rax
    mov     [rdx + LAF_PAYLOAD_BYTES], r9

    ; Decode flags bits into structured metadata (both v1 & v2)
    mov     r8d, [rdi + 12]
    mov     r9d, r8d
    shr     r9d, 3
    and     r9d, 1
    mov     [rdx + LAF_DELTA_RMS_MATCH], r9d
    mov     r9d, r8d
    shr     r9d, 4
    and     r9d, 1
    mov     [rdx + LAF_CONTROL_T1], r9d
    mov     r9d, r8d
    shr     r9d, 5
    and     r9d, 1
    mov     [rdx + LAF_LOOPCD_REF], r9d
    mov     r8d, [rel _lr_f32_eps_1e6]
    mov     [rdx + LAF_RMS_MATCH_EPS], r8d
    mov     [rdx + LAF_T_MAX], r11d
    mov     dword [rdx + LAF_CODA_LORA_LAYERS], 12
    mov     dword [rdx + LAF_CODA_LORA_RANK], 16
    ; Decode v3 matrix/gate flags + cooperative defaults for all versions
    mov     r8d, [rdi + 12]
    mov     r9d, r8d
    shr     r9d, 6
    and     r9d, 1
    mov     [rdx + LAF_MATRICES_FP16], r9d
    mov     r9d, r8d
    shr     r9d, 7
    and     r9d, 1
    mov     [rdx + LAF_PREFOLDED_GATES], r9d
    mov     dword [rdx + LAF_COOP_CTAS], LOOP_COOP_MAX_CTAS
    mov     dword [rdx + LAF_SCRATCH_BYTES], LOOP_COOP_SCRATCH_BYTES

    cmp     r12d, DLOOP_BINARY_VERSION_V2
    jb      .dp_ok
    ; Populate v2/v3 extended fields (+68..+87)
    mov     r8d, [rdi + 68]
    test    r8d, r8d
    jz      .dp_v2_coda
    mov     [rdx + LAF_T_MAX], r8d
.dp_v2_coda:
    mov     r8d, [rdi + 72]
    mov     [rdx + LAF_CODA_LORA_LAYERS], r8d
    mov     r8d, [rdi + 76]
    mov     [rdx + LAF_CODA_LORA_RANK], r8d
    mov     r8d, [rdi + 80]
    and     r8d, 1
    mov     [rdx + LAF_LOOPCD_REF], r8d
    mov     r8d, [rdi + 84]
    test    r8d, r8d
    jz      .dp_v3_chk
    mov     [rdx + LAF_RMS_MATCH_EPS], r8d
.dp_v3_chk:
    cmp     r12d, DLOOP_BINARY_VERSION_V3
    jne     .dp_ok
    mov     r8d, [rdi + 88]
    test    r8d, r8d
    jz      .dp_v3_sc
    mov     [rdx + LAF_COOP_CTAS], r8d
.dp_v3_sc:
    mov     r8d, [rdi + 92]
    test    r8d, r8d
    jz      .dp_ok
    mov     [rdx + LAF_SCRATCH_BYTES], r8d
.dp_ok:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret
.dp_inv:
    mov     eax, LOOP_ERR_INVALID
    pop     r12
    pop     rbx
    ret
.dp_fmt:
    mov     eax, LOOP_ERR_FORMAT
    pop     r12
    pop     rbx
    ret
.dp_bounds:
    mov     eax, LOOP_ERR_BOUNDS
    pop     r12
    pop     rbx
    ret

; Internal prefix compare: returns al=1 if mem[rdi..rdi+rcx-1] == mem[rsi..rsi+rcx-1]
_lr_memeq:
    xor     r10d, r10d
.me_lp:
    cmp     r10, rcx
    jae     .me_yes
    mov     al, [rdi + r10]
    cmp     al, [rsi + r10]
    jne     .me_no
    inc     r10
    jmp     .me_lp
.me_yes:
    mov     eax, 1
    ret
.me_no:
    xor     eax, eax
    ret

; int loop_st_parse_header(const void *buf [rdi], u64 len [rsi], LoopAdapterFile *out [rdx]) -> eax
; Validates `.safetensors` 8-byte header_len + top-level JSON key structure and
; counts `workspace_entry.*`, `core_steps.*`, and `coda.*` keys (682 for v3.1/ckpt_200!).
loop_st_parse_header:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                             ; [rsp+0]=arr_depth, [rsp+4]=root_closed, [rsp+8]=saved_rcx

    test    rdi, rdi
    jz      .sp_inv
    test    rdx, rdx
    jz      .sp_inv
    cmp     rsi, 10                             ; 8B len + at least "{}"
    jb      .sp_bounds

    mov     r12, rdi                            ; buf
    mov     r13, rsi                            ; file_len
    mov     r14, rdx                            ; out
    mov     r15, [r12 + 0]                      ; header_len
    cmp     r15, 2
    jb      .sp_fmt
    ; Guard 64-bit overflow on 8 + header_len and 64 MiB header cap
    cmp     r15, 0x4000000
    ja      .sp_bounds
    lea     rax, [r15 + 8]
    cmp     rax, r13
    ja      .sp_bounds

    ; Header JSON starts at r12 + 8 and must begin with '{'
    lea     rbx, [r12 + 8]
    cmp     byte [rbx], '{'
    jne     .sp_fmt

    ; Zero output struct first
    xor     eax, eax
    mov     ecx, (LAF_SIZE / 8)
.sp_z:
    mov     [r14 + rcx*8 - 8], rax
    dec     ecx
    jnz     .sp_z

    ; Scan top-level JSON keys (brace depth == 1, array depth == 0, single root object)
    xor     ebp, ebp                            ; pos = 0
    xor     r8d, r8d                            ; brace_depth = 0
    xor     r9d, r9d                            ; expect_key = 0
    mov     dword [rsp + 0], 0                  ; arr_depth = 0
    mov     dword [rsp + 4], 0                  ; root_closed = 0
.sp_scan:
    cmp     rbp, r15
    jae     .sp_scan_dn
    movzx   eax, byte [rbx + rbp]
    cmp     dword [rsp + 4], 0
    jne     .sp_after_root
    cmp     al, '{'
    je      .sp_open_brace
    cmp     al, '}'
    je      .sp_close_brace
    cmp     al, '['
    je      .sp_open_brack
    cmp     al, ']'
    je      .sp_close_brack
    cmp     al, ','
    je      .sp_comma
    cmp     al, '"'
    je      .sp_quote
    inc     rbp
    jmp     .sp_scan

.sp_after_root:
    ; Only JSON whitespace allowed after closing root '}' (reject {}{...} & {}GARBAGE!)
    cmp     al, ' '
    je      .sp_ar_ok
    cmp     al, 9
    je      .sp_ar_ok
    cmp     al, 10
    je      .sp_ar_ok
    cmp     al, 13
    jne     .sp_fmt
.sp_ar_ok:
    inc     rbp
    jmp     .sp_scan

.sp_open_brace:
    inc     r8d
    cmp     r8d, 1
    jne     .sp_ob_nxt
    cmp     dword [rsp + 0], 0
    jne     .sp_ob_nxt
    mov     r9d, 1                              ; depth 1, arr_depth 0 -> next string is top-level key
.sp_ob_nxt:
    inc     rbp
    jmp     .sp_scan

.sp_close_brace:
    test    r8d, r8d
    jz      .sp_fmt
    dec     r8d
    xor     r9d, r9d
    test    r8d, r8d
    jnz     .sp_cb_nxt
    cmp     dword [rsp + 0], 0
    jne     .sp_fmt                             ; unclosed '[' when closing root '}'!
    mov     dword [rsp + 4], 1                  ; root_closed = 1
.sp_cb_nxt:
    inc     rbp
    jmp     .sp_scan

.sp_open_brack:
    inc     dword [rsp + 0]
    xor     r9d, r9d
    inc     rbp
    jmp     .sp_scan

.sp_close_brack:
    cmp     dword [rsp + 0], 0
    je      .sp_fmt                             ; unmatched ']'!
    dec     dword [rsp + 0]
    inc     rbp
    jmp     .sp_scan

.sp_comma:
    cmp     r8d, 1
    jne     .sp_cm_nxt
    cmp     dword [rsp + 0], 0
    jne     .sp_cm_nxt                          ; ignore commas inside top-level arrays!
    mov     r9d, 1
.sp_cm_nxt:
    inc     rbp
    jmp     .sp_scan

.sp_quote:
    ; String starts at rbp + 1; find closing unescaped '"'
    inc     rbp
    mov     r11, rbp                            ; str_start
.sp_q_lp:
    cmp     rbp, r15
    jae     .sp_fmt                             ; unterminated string -> format error!
    movzx   eax, byte [rbx + rbp]
    cmp     al, '\'
    je      .sp_q_esc
    cmp     al, '"'
    je      .sp_q_end
    inc     rbp
    jmp     .sp_q_lp
.sp_q_esc:
    add     rbp, 2
    jmp     .sp_q_lp
.sp_q_end:
    mov     rcx, rbp
    sub     rcx, r11                            ; key_len
    inc     rbp                                 ; past closing '"'
    cmp     r8d, 1
    jne     .sp_scan
    cmp     dword [rsp + 0], 0
    jne     .sp_scan
    test    r9d, r9d
    jz      .sp_scan
    xor     r9d, r9d                            ; consumed top-level key
    mov     [rsp + 8], rcx                      ; save key_len (stack stays 16B aligned!)

    ; Skip "__metadata__" (not a tensor!)
    cmp     rcx, 12
    jne     .sp_cnt_t
    lea     rdi, [rbx + r11]
    lea     rsi, [rel _lr_str_meta]
    call    _lr_memeq
    mov     rcx, [rsp + 8]
    test    eax, eax
    jnz     .sp_scan

.sp_cnt_t:
    inc     dword [r14 + LAF_NUM_TENSORS]
    ; Classify prefix: workspace_entry. (16), core_steps. (11), coda. (5)
    cmp     rcx, 16
    jb      .sp_chk_core
    lea     rdi, [rbx + r11]
    lea     rsi, [rel _lr_str_ws_entry]
    mov     ecx, 16
    call    _lr_memeq
    mov     rcx, [rsp + 8]
    test    eax, eax
    jz      .sp_chk_core
    inc     dword [r14 + LAF_N_ENTRY_KEYS]
    jmp     .sp_scan

.sp_chk_core:
    cmp     rcx, 11
    jb      .sp_chk_coda
    lea     rdi, [rbx + r11]
    lea     rsi, [rel _lr_str_core_steps]
    mov     ecx, 11
    call    _lr_memeq
    mov     rcx, [rsp + 8]
    test    eax, eax
    jz      .sp_chk_coda
    inc     dword [r14 + LAF_N_CORE_KEYS]
    ; Sub-classify core_steps.{j}.mixer.* vs core_steps.{j}.layer.*
    ; Skip digits after "core_steps." (offset 11) to locate ".mixer." or ".layer."
    lea     rdi, [rbx + r11]
    mov     r10, 11
.sp_cs_dig:
    cmp     r10, rcx
    jae     .sp_scan
    movzx   eax, byte [rdi + r10]
    cmp     al, '0'
    jb      .sp_cs_dot
    cmp     al, '9'
    ja      .sp_cs_dot
    inc     r10
    jmp     .sp_cs_dig
.sp_cs_dot:
    mov     rax, rcx
    sub     rax, r10
    cmp     rax, 7
    jb      .sp_scan
    add     rdi, r10                            ; rdi = &key[r10]
    push    rdi
    lea     rsi, [rel _lr_str_dot_mixer]
    mov     ecx, 7
    call    _lr_memeq
    pop     rdi
    mov     rcx, [rsp + 8]
    test    eax, eax
    jz      .sp_cs_chk_layer
    inc     dword [r14 + LAF_N_MIXER_KEYS]
    jmp     .sp_scan
.sp_cs_chk_layer:
    lea     rsi, [rel _lr_str_dot_layer]
    mov     ecx, 7
    call    _lr_memeq
    mov     rcx, [rsp + 8]
    test    eax, eax
    jz      .sp_scan
    inc     dword [r14 + LAF_N_LAYER_KEYS]
    jmp     .sp_scan

.sp_chk_coda:
    cmp     rcx, 5
    jb      .sp_scan
    lea     rdi, [rbx + r11]
    lea     rsi, [rel _lr_str_coda]
    mov     ecx, 5
    call    _lr_memeq
    test    eax, eax
    jz      .sp_scan
    inc     dword [r14 + LAF_N_CODA_KEYS]
    jmp     .sp_scan

.sp_scan_dn:
    test    r8d, r8d
    jnz     .sp_fmt                             ; unbalanced JSON braces!
    cmp     dword [rsp + 0], 0
    jne     .sp_fmt                             ; unbalanced JSON brackets!
    cmp     dword [rsp + 4], 1
    jne     .sp_fmt                             ; root object never closed!
    mov     [r14 + LAF_MMAP_BASE], r12
    mov     [r14 + LAF_FILE_SIZE], r13
    mov     dword [r14 + LAF_FORMAT], LOOP_FMT_SAFETENSORS
    mov     dword [r14 + LAF_NUM_LAYERS], 64
    mov     dword [r14 + LAF_CORE_START], 24
    mov     dword [r14 + LAF_CORE_END], 40
    mov     dword [r14 + LAF_HIDDEN_SIZE], 5120
    mov     dword [r14 + LAF_MAX_PASSES], 8
    mov     dword [r14 + LAF_ENTRY_RANK], 128
    mov     dword [r14 + LAF_MIXER_RANK], 128
    mov     dword [r14 + LAF_LORA_RANK], 16
    mov     dword [r14 + LAF_CODA_LORA_LAYERS], 12
    mov     dword [r14 + LAF_CODA_LORA_RANK], 16
    mov     eax, [rel _lr_f32_alpha_def]
    mov     [r14 + LAF_LORA_ALPHA], eax
    mov     eax, [rel _lr_f32_eps_1e5]
    mov     [r14 + LAF_RMS_EPS], eax
    mov     eax, [rel _lr_f32_eps_1e6]
    mov     [r14 + LAF_RMS_MATCH_EPS], eax
    mov     eax, [rel _lr_f32_omega_def]
    mov     [r14 + LAF_LOOPCD_OMEGA], eax
    mov     dword [r14 + LAF_COOP_CTAS], LOOP_COOP_MAX_CTAS
    mov     dword [r14 + LAF_SCRATCH_BYTES], LOOP_COOP_SCRATCH_BYTES
    mov     [r14 + LAF_MANIFEST_LEN], r15d
    mov     [r14 + LAF_MANIFEST_PTR], rbx
    lea     rax, [r15 + 8]
    mov     [r14 + LAF_DATA_START_OFF], rax
    lea     rcx, [r12 + rax]
    mov     [r14 + LAF_DATA_PTR], rcx
    mov     rdx, r13
    sub     rdx, rax
    mov     [r14 + LAF_PAYLOAD_BYTES], rdx
    xor     eax, eax
    jmp     .sp_ret
.sp_inv:
    mov     eax, LOOP_ERR_INVALID
    jmp     .sp_ret
.sp_fmt:
    mov     eax, LOOP_ERR_FORMAT
    jmp     .sp_ret
.sp_bounds:
    mov     eax, LOOP_ERR_BOUNDS
.sp_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; u32 loop_effective_max_slot(const LoopAdapterFile *f [rdi]) -> eax
; Computes max_trained_slot = eff_t_max - 2 (2 for v3.1 t_max=4; 1 for v4/v4.1 t_max=3).
loop_effective_max_slot:
    test    rdi, rdi
    jz      .ems_zero
    mov     eax, [rdi + LAF_T_MAX]
    mov     ecx, [rdi + LAF_MAX_PASSES]
    test    eax, eax
    jnz     .ems_have_tmax
    mov     eax, ecx
    jmp     .ems_chk
.ems_have_tmax:
    test    ecx, ecx
    jz      .ems_chk
    cmp     eax, ecx
    jbe     .ems_chk
    mov     eax, ecx
.ems_chk:
    cmp     eax, 2
    jb      .ems_zero
    sub     eax, 2
    ret
.ems_zero:
    xor     eax, eax
    ret

; ============================================================================
; 5b. Pure x86-64 Zero-Libc Sibling `ckpt_*.json` Metadata Parser
; ============================================================================

; Internal helper: skip JSON whitespace starting at pos rbp (< r13)
; Inputs: r12=buf, r13=len, rbp=pos -> updates rbp
_lr_json_skip_ws:
.jws_lp:
    cmp     rbp, r13
    jae     .jws_dn
    movzx   eax, byte [r12 + rbp]
    cmp     al, ' '
    je      .jws_inc
    cmp     al, 9
    je      .jws_inc
    cmp     al, 10
    je      .jws_inc
    cmp     al, 13
    je      .jws_inc
    ret
.jws_inc:
    inc     rbp
    jmp     .jws_lp
.jws_dn:
    ret

; Internal helper: parse JSON number at [r12 + rbp .. r13) into xmm0 (f64) and rax (u64 int)
; Returns edx=1 on success (updates rbp), edx=0 on failure.
_lr_json_parse_num:
    xor     edx, edx
    cmp     rbp, r13
    jae     .jpn_fail
    xor     r8d, r8d                            ; neg_sign
    movzx   eax, byte [r12 + rbp]
    cmp     al, '-'
    jne     .jpn_chk_dig
    mov     r8d, 1
    inc     rbp
    cmp     rbp, r13
    jae     .jpn_fail
    movzx   eax, byte [r12 + rbp]
.jpn_chk_dig:
    cmp     al, '0'
    jb      .jpn_fail
    cmp     al, '9'
    ja      .jpn_fail
    xor     r9d, r9d                            ; int_part (u64)
    xorpd   xmm0, xmm0                          ; val_f64
    movsd   xmm2, [rel _lr_f64_ten]
.jpn_int_lp:
    cmp     rbp, r13
    jae     .jpn_after_int
    movzx   eax, byte [r12 + rbp]
    cmp     al, '0'
    jb      .jpn_after_int
    cmp     al, '9'
    ja      .jpn_after_int
    sub     eax, '0'
    cmp     r9, 0x0ccccccc
    ja      .jpn_int_sat
    imul    r9, 10
    add     r9, rax
    jmp     .jpn_int_fp
.jpn_int_sat:
    mov     r9, 0x80000000
.jpn_int_fp:
    mulsd   xmm0, xmm2
    cvtsi2sd xmm1, eax
    addsd   xmm0, xmm1
    inc     rbp
    jmp     .jpn_int_lp
.jpn_after_int:
    ; Optional fractional part ".dddd" (at least one digit required)
    cmp     rbp, r13
    jae     .jpn_exp
    cmp     byte [r12 + rbp], '.'
    jne     .jpn_exp
    inc     rbp
    movsd   xmm3, [rel _lr_f64_one]             ; scale = 1.0
    xor     ecx, ecx
.jpn_frac_lp:
    cmp     rbp, r13
    jae     .jpn_frac_chk
    movzx   eax, byte [r12 + rbp]
    cmp     al, '0'
    jb      .jpn_frac_chk
    cmp     al, '9'
    ja      .jpn_frac_chk
    sub     eax, '0'
    divsd   xmm3, xmm2                          ; scale /= 10
    cvtsi2sd xmm1, eax
    mulsd   xmm1, xmm3
    addsd   xmm0, xmm1
    inc     ecx
    inc     rbp
    jmp     .jpn_frac_lp
.jpn_frac_chk:
    test    ecx, ecx
    jz      .jpn_fail
.jpn_exp:
    ; Optional exponent "e[+-]dd" or "E[+-]dd"
    cmp     rbp, r13
    jae     .jpn_sign
    movzx   eax, byte [r12 + rbp]
    cmp     al, 'e'
    je      .jpn_do_exp
    cmp     al, 'E'
    jne     .jpn_sign
.jpn_do_exp:
    inc     rbp
    cmp     rbp, r13
    jae     .jpn_fail
    xor     r10d, r10d                          ; exp_neg
    movzx   eax, byte [r12 + rbp]
    cmp     al, '-'
    jne     .jpn_epos
    mov     r10d, 1
    inc     rbp
    jmp     .jpn_edig
.jpn_epos:
    cmp     al, '+'
    jne     .jpn_edig
    inc     rbp
.jpn_edig:
    xor     r11d, r11d                          ; exp_val
    xor     ecx, ecx                            ; got_digit
.jpn_e_lp:
    cmp     rbp, r13
    jae     .jpn_e_apply
    movzx   eax, byte [r12 + rbp]
    cmp     al, '0'
    jb      .jpn_e_apply
    cmp     al, '9'
    ja      .jpn_e_apply
    sub     eax, '0'
    imul    r11d, 10
    add     r11d, eax
    cmp     r11d, 300
    ja      .jpn_fail
    inc     ecx
    inc     rbp
    jmp     .jpn_e_lp
.jpn_e_apply:
    test    ecx, ecx
    jz      .jpn_fail
.jpn_epow_lp:
    test    r11d, r11d
    jz      .jpn_sign
    test    r10d, r10d
    jnz     .jpn_ediv
    mulsd   xmm0, xmm2
    jmp     .jpn_enxt
.jpn_ediv:
    divsd   xmm0, xmm2
.jpn_enxt:
    dec     r11d
    jmp     .jpn_epow_lp
.jpn_sign:
    test    r8d, r8d
    jz      .jpn_ok
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0
    movsd   xmm0, xmm1
    neg     r9
.jpn_ok:
    ; Verify valid JSON delimiter after number (EOF, ws, ',', '}', ']')
    cmp     rbp, r13
    jae     .jpn_ok_ret
    movzx   ecx, byte [r12 + rbp]
    cmp     cl, ','
    je      .jpn_ok_ret
    cmp     cl, '}'
    je      .jpn_ok_ret
    cmp     cl, ']'
    je      .jpn_ok_ret
    cmp     cl, ' '
    je      .jpn_ok_ret
    cmp     cl, 9
    je      .jpn_ok_ret
    cmp     cl, 10
    je      .jpn_ok_ret
    cmp     cl, 13
    je      .jpn_ok_ret
    jmp     .jpn_fail
.jpn_ok_ret:
    mov     rax, r9
    mov     edx, 1
    ret
.jpn_fail:
    xor     edx, edx
    ret

; int loop_meta_parse_json(const char *json [rdi], u64 len [rsi], LoopAdapterFile *out [rdx]) -> eax
; Parses sibling `ckpt_*.json` metadata (flat or nested) into LoopAdapterFile.
; Sets LAF_HAS_SIBLING_META = 1 on success.
loop_meta_parse_json:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                             ; [rsp+0]=key_off, [rsp+8]=key_len, [rsp+16]=brace_depth, [rsp+20]=arr_depth, [rsp+24]=root_seen, [rsp+28]=root_closed, [rsp+32]=ignore_depth, [rsp+36]=pending_ignore

    test    rdi, rdi
    jz      .mp_inv
    test    rdx, rdx
    jz      .mp_inv
    cmp     rsi, 2
    jb      .mp_fmt

    mov     r12, rdi                            ; buf
    mov     r13, rsi                            ; len
    mov     r14, rdx                            ; out
    xor     ebp, ebp                            ; pos = 0
    mov     dword [rsp + 16], 0                 ; brace_depth
    mov     dword [rsp + 20], 0                 ; arr_depth
    mov     dword [rsp + 24], 0                 ; root_seen
    mov     dword [rsp + 28], 0                 ; root_closed
    mov     dword [rsp + 32], 0                 ; ignore_depth
    mov     dword [rsp + 36], 0                 ; pending_ignore

    call    _lr_json_skip_ws
    cmp     rbp, r13
    jae     .mp_fmt
    cmp     byte [r12 + rbp], '{'
    jne     .mp_fmt

.mp_scan:
    call    _lr_json_skip_ws
    cmp     rbp, r13
    jae     .mp_done
    ; Reject ANY non-whitespace trailing tokens or concatenated root objects
    cmp     dword [rsp + 28], 0
    jne     .mp_fmt
    movzx   eax, byte [r12 + rbp]
    cmp     al, '{'
    jne     .mp_chk_rbrace
    inc     dword [rsp + 16]
    mov     dword [rsp + 24], 1
    cmp     dword [rsp + 36], 0
    je      .mp_lbrace_ok
    cmp     dword [rsp + 32], 0
    jne     .mp_lbrace_clr
    mov     eax, [rsp + 16]
    mov     [rsp + 32], eax                     ; ignore_depth = brace_depth
.mp_lbrace_clr:
    mov     dword [rsp + 36], 0
.mp_lbrace_ok:
    inc     rbp
    jmp     .mp_scan
.mp_chk_rbrace:
    cmp     al, '}'
    jne     .mp_chk_lbrk
    cmp     dword [rsp + 16], 0
    je      .mp_fmt
    dec     dword [rsp + 16]
    mov     eax, [rsp + 32]
    test    eax, eax
    jz      .mp_rbrace_chk0
    cmp     dword [rsp + 16], eax
    jae     .mp_rbrace_chk0
    mov     dword [rsp + 32], 0                 ; left ignored subtree
.mp_rbrace_chk0:
    cmp     dword [rsp + 16], 0
    jne     .mp_rbrace_inc
    cmp     dword [rsp + 20], 0
    jne     .mp_fmt
    mov     dword [rsp + 28], 1                 ; root_closed = 1
.mp_rbrace_inc:
    inc     rbp
    jmp     .mp_scan
.mp_chk_lbrk:
    cmp     al, '['
    jne     .mp_chk_rbrk
    inc     dword [rsp + 20]
    inc     rbp
    jmp     .mp_scan
.mp_chk_rbrk:
    cmp     al, ']'
    jne     .mp_chk_comma
    cmp     dword [rsp + 20], 0
    je      .mp_fmt
    dec     dword [rsp + 20]
    inc     rbp
    jmp     .mp_scan
.mp_chk_comma:
    cmp     al, ','
    jne     .mp_chk_quote
    inc     rbp
    jmp     .mp_scan
.mp_chk_quote:
    cmp     al, '"'
    je      .mp_scan_str
    cmp     dword [rsp + 20], 0
    je      .mp_fmt
    jmp     .mp_skip_atom
.mp_scan_str:
    ; Scan string token [key_off .. key_off+key_len)
    inc     rbp
    mov     [rsp + 0], rbp
.mp_q_lp:
    cmp     rbp, r13
    jae     .mp_fmt
    movzx   eax, byte [r12 + rbp]
    cmp     al, '\'
    je      .mp_q_esc
    cmp     al, '"'
    je      .mp_q_end
    inc     rbp
    jmp     .mp_q_lp
.mp_q_esc:
    add     rbp, 2
    jmp     .mp_q_lp
.mp_q_end:
    mov     rax, rbp
    sub     rax, [rsp + 0]
    mov     [rsp + 8], rax                      ; key_len
    inc     rbp                                 ; past '"'
    ; Inside array -> ignore strings
    cmp     dword [rsp + 20], 0
    jne     .mp_scan
    call    _lr_json_skip_ws
    cmp     rbp, r13
    jae     .mp_done
    cmp     byte [r12 + rbp], ':'
    jne     .mp_scan
    inc     rbp                                 ; consume ':'
    call    _lr_json_skip_ws
    cmp     rbp, r13
    jae     .mp_fmt
    ; If value is '{' or '[', let main loop descend into it
    mov     r15, [rsp + 0]                      ; key_off
    mov     rbx, [rsp + 8]                      ; key_len
    movzx   eax, byte [r12 + rbp]
    cmp     al, '{'
    jne     .mp_chk_val_arr
    ; Scope nested sub-objects: allow "loop_config"/"config"/"adapter_config",
    ; ignore non-config sub-objects like "val"/"metrics"/"train" so they cannot clobber config.
    cmp     dword [rsp + 32], 0
    jne     .mp_scan
    cmp     dword [rsp + 16], 1
    jne     .mp_scan
    cmp     rbx, 11
    jne     .mp_obj_chk6
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_lcfg]
    mov     ecx, 11
    call    _lr_memeq
    test    eax, eax
    jnz     .mp_scan
.mp_obj_chk6:
    cmp     rbx, 6
    jne     .mp_obj_chk14
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_cfg]
    mov     ecx, 6
    call    _lr_memeq
    test    eax, eax
    jnz     .mp_scan
.mp_obj_chk14:
    cmp     rbx, 14
    jne     .mp_obj_ignore
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_acfg]
    mov     ecx, 14
    call    _lr_memeq
    test    eax, eax
    jnz     .mp_scan
.mp_obj_ignore:
    mov     dword [rsp + 36], 1
    jmp     .mp_scan
.mp_chk_val_arr:
    cmp     al, '['
    je      .mp_scan
    cmp     dword [rsp + 32], 0
    jne     .mp_skip_val

    ; --- Boolean keys ---
    ; "delta_rms_match" (15)
    cmp     rbx, 15
    jne     .mp_k_ct1
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_drm]
    mov     ecx, 15
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_ct1
    call    .mp_parse_bool
    test    edx, edx
    jz      .mp_fmt
    mov     [r14 + LAF_DELTA_RMS_MATCH], eax
    and     dword [r14 + LAF_FLAGS], ~DLOOP_FLAG_DELTA_RMS_MATCH
    test    eax, eax
    jz      .mp_scan
    or      dword [r14 + LAF_FLAGS], DLOOP_FLAG_DELTA_RMS_MATCH
    jmp     .mp_scan

.mp_k_ct1:
    ; "control_t1" (10)
    cmp     rbx, 10
    jne     .mp_k_tmax
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_ct1]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_tmax
    call    .mp_parse_bool
    test    edx, edx
    jz      .mp_fmt
    mov     [r14 + LAF_CONTROL_T1], eax
    and     dword [r14 + LAF_FLAGS], ~DLOOP_FLAG_CONTROL_T1
    test    eax, eax
    jz      .mp_scan
    or      dword [r14 + LAF_FLAGS], DLOOP_FLAG_CONTROL_T1
    jmp     .mp_scan

.mp_k_tmax:
    ; "t_max" or "T_max" (5)
    cmp     rbx, 5
    jne     .mp_k_maxp
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_tmax_lo]
    mov     ecx, 5
    call    _lr_memeq
    test    eax, eax
    jnz     .mp_set_tmax
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_tmax_hi]
    mov     ecx, 5
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_maxp
.mp_set_tmax:
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_T_MAX], eax
    jmp     .mp_scan

.mp_k_maxp:
    cmp     rbx, 10
    jne     .mp_k_cend
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_maxp]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_cstart
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_MAX_PASSES], eax
    jmp     .mp_scan
.mp_k_cstart:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_cstart]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_erank
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_CORE_START], eax
    jmp     .mp_scan
.mp_k_erank:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_erank]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_nump
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_ENTRY_RANK], eax
    jmp     .mp_scan
.mp_k_nump:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_nump]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_mrank
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    cmp     dword [r14 + LAF_T_MAX], 0
    je      .mp_set_nump
    cmp     dword [r14 + LAF_T_MAX], 8
    jne     .mp_scan
.mp_set_nump:
    mov     [r14 + LAF_T_MAX], eax
    jmp     .mp_scan
.mp_k_mrank:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_mrank]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_lalpha
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_MIXER_RANK], eax
    jmp     .mp_scan
.mp_k_lalpha:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_lalpha]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jz      .mp_k_ref2
    call    .mp_parse_nonneg_f32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    movss   [r14 + LAF_LORA_ALPHA], xmm0
    jmp     .mp_scan
.mp_k_ref2:
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_ref2]
    mov     ecx, 10
    call    _lr_memeq
    test    eax, eax
    jnz     .mp_parse_ref
    jmp     .mp_skip_val

.mp_k_cend:
    cmp     rbx, 8
    jne     .mp_k_lrank
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_cend]
    mov     ecx, 8
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_CORE_END], eax
    jmp     .mp_scan

.mp_k_lrank:
    cmp     rbx, 9
    jne     .mp_k_ref1
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_lrank]
    mov     ecx, 9
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_LORA_RANK], eax
    jmp     .mp_scan

.mp_k_ref1:
    cmp     rbx, 11
    jne     .mp_k_omega2
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_ref1]
    mov     ecx, 11
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
.mp_parse_ref:
    cmp     byte [r12 + rbp], '"'
    jne     .mp_skip_val
    inc     rbp
    mov     r11, rbp
.mp_ref_qlp:
    cmp     rbp, r13
    jae     .mp_fmt
    movzx   eax, byte [r12 + rbp]
    cmp     al, 92
    je      .mp_ref_esc
    cmp     al, '"'
    je      .mp_ref_qdn
    inc     rbp
    jmp     .mp_ref_qlp
.mp_ref_esc:
    add     rbp, 2
    jmp     .mp_ref_qlp
.mp_ref_qdn:
    mov     rcx, rbp
    sub     rcx, r11
    inc     rbp
    cmp     rcx, 5
    jne     .mp_ref_chk_prev
    lea     rdi, [r12 + r11]
    lea     rsi, [rel _lr_str_first]
    mov     ecx, 5
    call    _lr_memeq
    test    eax, eax
    jz      .mp_scan
    mov     dword [r14 + LAF_LOOPCD_REF], LOOPCD_REF_FIRST
    or      dword [r14 + LAF_FLAGS], DLOOP_FLAG_LOOPCD_REF_FIRST
    jmp     .mp_scan
.mp_ref_chk_prev:
    cmp     rcx, 4
    jne     .mp_scan
    lea     rdi, [r12 + r11]
    lea     rsi, [rel _lr_str_prev]
    mov     ecx, 4
    call    _lr_memeq
    test    eax, eax
    jz      .mp_scan
    mov     dword [r14 + LAF_LOOPCD_REF], LOOPCD_REF_PREV
    and     dword [r14 + LAF_FLAGS], ~DLOOP_FLAG_LOOPCD_REF_FIRST
    jmp     .mp_scan

.mp_k_omega2:
    cmp     rbx, 12
    jne     .mp_k_omega1
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_omega2]
    mov     ecx, 12
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    jmp     .mp_parse_omega
.mp_k_omega1:
    cmp     rbx, 13
    jne     .mp_k_crank
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_omega1]
    mov     ecx, 13
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
.mp_parse_omega:
    call    .mp_parse_nonneg_f32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    movss   [r14 + LAF_LOOPCD_OMEGA], xmm0
    jmp     .mp_scan

.mp_k_crank:
    cmp     rbx, 14
    jne     .mp_k_clayers
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_crank]
    mov     ecx, 14
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_CODA_LORA_RANK], eax
    jmp     .mp_scan

.mp_k_clayers:
    cmp     rbx, 16
    jne     .mp_k_ver
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_clayers]
    mov     ecx, 16
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_CODA_LORA_LAYERS], eax
    jmp     .mp_scan

.mp_k_ver:
    cmp     rbx, 7
    jne     .mp_skip_val
    lea     rdi, [r12 + r15]
    lea     rsi, [rel _lr_str_k_ver]
    mov     ecx, 7
    call    _lr_memeq
    test    eax, eax
    jz      .mp_skip_val
    cmp     byte [r12 + rbp], '"'
    je      .mp_ver_str
    call    .mp_parse_u32
    test    edx, edx
    js      .mp_fmt
    jz      .mp_scan
    mov     [r14 + LAF_META_VERSION], eax
    jmp     .mp_scan
.mp_ver_str:
    inc     rbp
    mov     r11, rbp
.mp_v_qlp:
    cmp     rbp, r13
    jae     .mp_fmt
    movzx   eax, byte [r12 + rbp]
    cmp     al, 92
    je      .mp_v_esc
    cmp     al, '"'
    je      .mp_v_qdn
    inc     rbp
    jmp     .mp_v_qlp
.mp_v_esc:
    add     rbp, 2
    jmp     .mp_v_qlp
.mp_v_qdn:
    ; Extract first digit in version string (e.g. "v4.1" -> 4, "v3.1" -> 3)
    mov     r10, r11
.mp_v_dlp:
    cmp     r10, rbp
    jae     .mp_v_end
    movzx   eax, byte [r12 + r10]
    cmp     al, '0'
    jb      .mp_v_dnxt
    cmp     al, '9'
    ja      .mp_v_dnxt
    sub     eax, '0'
    mov     [r14 + LAF_META_VERSION], eax
    jmp     .mp_v_end
.mp_v_dnxt:
    inc     r10
    jmp     .mp_v_dlp
.mp_v_end:
    inc     rbp
    jmp     .mp_scan

.mp_skip_val:
    cmp     rbp, r13
    jae     .mp_done
    movzx   eax, byte [r12 + rbp]
    cmp     al, '"'
    jne     .mp_skip_atom
    inc     rbp
.mp_sv_q:
    cmp     rbp, r13
    jae     .mp_fmt
    movzx   eax, byte [r12 + rbp]
    cmp     al, '\'
    je      .mp_sv_esc
    cmp     al, '"'
    je      .mp_sv_qdn
    inc     rbp
    jmp     .mp_sv_q
.mp_sv_esc:
    add     rbp, 2
    jmp     .mp_sv_q
.mp_sv_qdn:
    inc     rbp
    jmp     .mp_scan

.mp_skip_atom:
    cmp     rbp, r13
    jae     .mp_done
    movzx   eax, byte [r12 + rbp]
    cmp     al, ','
    je      .mp_scan
    cmp     al, '}'
    je      .mp_scan
    cmp     al, ']'
    je      .mp_scan
    cmp     al, ' '
    je      .mp_scan
    cmp     al, 9
    je      .mp_scan
    cmp     al, 10
    je      .mp_scan
    cmp     al, 13
    je      .mp_scan
    inc     rbp
    jmp     .mp_skip_atom

; Local helper: verify [r12 + rbp] is EOF or JSON delimiter -> eax=1 valid, 0 invalid
.mp_is_delim:
    cmp     rbp, r13
    jae     .mpd_ok
    movzx   ecx, byte [r12 + rbp]
    cmp     cl, ','
    je      .mpd_ok
    cmp     cl, '}'
    je      .mpd_ok
    cmp     cl, ']'
    je      .mpd_ok
    cmp     cl, ' '
    je      .mpd_ok
    cmp     cl, 9
    je      .mpd_ok
    cmp     cl, 10
    je      .mpd_ok
    cmp     cl, 13
    je      .mpd_ok
    xor     eax, eax
    ret
.mpd_ok:
    mov     eax, 1
    ret

; Local helper: consume JSON "null" if present -> eax=1 consumed, 0 otherwise
.mp_try_null:
    mov     rax, r13
    sub     rax, rbp
    cmp     rax, 4
    jb      .mpn_no
    lea     rdi, [r12 + rbp]
    lea     rsi, [rel _lr_str_null]
    mov     ecx, 4
    call    _lr_memeq
    test    eax, eax
    jz      .mpn_no
    add     rbp, 4
    call    .mp_is_delim
    test    eax, eax
    jnz     .mpn_yes
    sub     rbp, 4
.mpn_no:
    xor     eax, eax
    ret
.mpn_yes:
    mov     eax, 1
    ret

; Local helper: parse non-negative u32 (or null -> edx=0); returns edx=1 ok, 0 null, -1 err
.mp_parse_u32:
    call    .mp_try_null
    test    eax, eax
    jz      .mpu_num
    xor     edx, edx
    ret
.mpu_num:
    call    _lr_json_parse_num
    test    edx, edx
    jz      .mpu_err
    test    r8d, r8d
    jnz     .mpu_err
    cmp     rax, 0x7fffffff
    ja      .mpu_err
    mov     edx, 1
    ret
.mpu_err:
    mov     edx, -1
    ret

; Local helper: parse non-negative f32 (or null -> edx=0); returns edx=1 ok, 0 null, -1 err
.mp_parse_nonneg_f32:
    call    .mp_try_null
    test    eax, eax
    jz      .mpf_num
    xor     edx, edx
    ret
.mpf_num:
    call    _lr_json_parse_num
    test    edx, edx
    jz      .mpf_err
    test    r8d, r8d
    jnz     .mpf_err
    cvtsd2ss xmm0, xmm0
    movd    eax, xmm0
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .mpf_err
    mov     edx, 1
    ret
.mpf_err:
    mov     edx, -1
    ret

; Local helper: parse JSON boolean ("true"/"false" or non-neg 0/1) -> eax=0/1, edx=1 on success
.mp_parse_bool:
    xor     edx, edx
    mov     rax, r13
    sub     rax, rbp
    cmp     rax, 4
    jb      .mpb_chk_num
    lea     rdi, [r12 + rbp]
    lea     rsi, [rel _lr_str_true]
    mov     ecx, 4
    call    _lr_memeq
    test    eax, eax
    jz      .mpb_chk_false
    add     rbp, 4
    call    .mp_is_delim
    test    eax, eax
    jz      .mpb_fail
    mov     eax, 1
    mov     edx, 1
    ret
.mpb_chk_false:
    mov     rax, r13
    sub     rax, rbp
    cmp     rax, 5
    jb      .mpb_chk_num
    lea     rdi, [r12 + rbp]
    lea     rsi, [rel _lr_str_false]
    mov     ecx, 5
    call    _lr_memeq
    test    eax, eax
    jz      .mpb_chk_num
    add     rbp, 5
    call    .mp_is_delim
    test    eax, eax
    jz      .mpb_fail
    xor     eax, eax
    mov     edx, 1
    ret
.mpb_chk_num:
    call    _lr_json_parse_num
    test    edx, edx
    jz      .mpb_fail
    test    r8d, r8d
    jnz     .mpb_fail
    test    rax, rax
    setnz   al
    movzx   eax, al
    ret
.mpb_fail:
    xor     edx, edx
    ret

.mp_done:
    cmp     dword [rsp + 24], 1
    jne     .mp_fmt
    cmp     dword [rsp + 28], 1
    jne     .mp_fmt
    cmp     dword [rsp + 16], 0
    jne     .mp_fmt
    cmp     dword [rsp + 20], 0
    jne     .mp_fmt
    mov     dword [r14 + LAF_HAS_SIBLING_META], 1
    xor     eax, eax
    jmp     .mp_ret
.mp_inv:
    mov     eax, LOOP_ERR_INVALID
    jmp     .mp_ret
.mp_fmt:
    mov     eax, LOOP_ERR_FORMAT
.mp_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int loop_adapter_open_mmap(const char *path [rdi], LoopAdapterFile *out [rsi]) -> eax
; Opens path read-only via raw Linux syscalls, mmaps full file, auto-detects
; `.dloop` (v1/v2) vs `.safetensors`, parses header, and for `.safetensors`
; automatically loads sibling `<stem>.json` metadata (`ckpt_*.json`) if present!
loop_adapter_open_mmap:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, (STAT_SIZE + 4120)             ; [rsp+0]=stat(144B), [rsp+144]=sibling_path(4096B)

    test    rdi, rdi
    jz      .om_inv
    test    rsi, rsi
    jz      .om_inv
    mov     r15, rdi                            ; path
    mov     r12, rsi                            ; out

    ; fd = openat(AT_FDCWD, path, O_RDONLY, 0)
    mov     eax, SYS_openat
    mov     rsi, r15
    mov     edi, AT_FDCWD
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .om_io
    mov     r13, rax                            ; fd

    ; fstat(fd, &st)
    mov     eax, SYS_fstat
    mov     rdi, r13
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .om_close_io
    mov     r14, [rsp + STAT_ST_SIZE]           ; file_size
    cmp     r14, 10
    jl      .om_close_bnd

    ; mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r14
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r13
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .om_close_io
    mov     rbx, rax                            ; mmap_base

    ; Close fd immediately (mapping stays alive!)
    mov     eax, SYS_close
    mov     rdi, r13
    syscall

    ; Auto-detect `.dloop` magic vs `.safetensors`
    mov     rax, DLOOP_MAGIC_QWORD
    cmp     [rbx], rax
    jne     .om_try_st
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r12
    call    loop_dloop_parse_header
    test    eax, eax
    jnz     .om_unmap_err
    mov     dword [r12 + LAF_OWNS_MMAP], 1
    xor     eax, eax
    jmp     .om_ret

.om_try_st:
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r12
    call    loop_st_parse_header
    test    eax, eax
    jnz     .om_unmap_err
    mov     dword [r12 + LAF_OWNS_MMAP], 1

    ; Try sibling `<stem>.json` if path ends with ".safetensors" (len <= 4080)
    xor     ecx, ecx
.om_plen:
    cmp     ecx, 4080
    jae     .om_ok_st
    cmp     byte [r15 + rcx], 0
    je      .om_plen_dn
    inc     ecx
    jmp     .om_plen
.om_plen_dn:
    cmp     ecx, 13
    jb      .om_ok_st
    lea     eax, [ecx - 12]                     ; stem_len
    push    rax
    lea     rdi, [r15 + rax]
    lea     rsi, [rel _lr_str_ext_st]
    mov     ecx, 12
    call    _lr_memeq
    pop     rcx                                 ; stem_len
    test    eax, eax
    jz      .om_ok_st

    ; Build sibling path = stem + ".json\0" at [rsp + STAT_SIZE]
    lea     rdi, [rsp + STAT_SIZE]
    xor     edx, edx
.om_cp_stem:
    cmp     rdx, rcx
    jae     .om_cp_ext
    mov     al, [r15 + rdx]
    mov     [rdi + rdx], al
    inc     rdx
    jmp     .om_cp_stem
.om_cp_ext:
    lea     r10, [rdi + rcx]
    lea     rsi, [rel _lr_str_ext_json]
    mov     r8d, 6
    xor     r9d, r9d
.om_cp_j:
    mov     al, [rsi + r9]
    mov     [r10 + r9], al
    inc     r9d
    cmp     r9d, r8d
    jb      .om_cp_j

    ; Try openat(AT_FDCWD, sibling_path, O_RDONLY, 0); ignore if missing!
    mov     eax, SYS_openat
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .om_ok_st
    mov     r13, rax                            ; json_fd

    mov     eax, SYS_fstat
    mov     rdi, r13
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .om_j_close_ok
    mov     rbp, [rsp + STAT_ST_SIZE]           ; json_size
    cmp     rbp, 2
    jl      .om_j_close_fmt
    cmp     rbp, 16777216
    ja      .om_j_close_bnd

    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, rbp
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r13
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .om_j_close_ok
    push    rax                                 ; save json_base (rsp -= 8; keep 16B aligned!)
    sub     rsp, 8

    mov     eax, SYS_close
    mov     rdi, r13
    syscall

    mov     rdi, [rsp + 8]                      ; json_base
    mov     rsi, rbp                            ; json_size
    mov     rdx, r12                            ; out
    call    loop_meta_parse_json
    mov     r13d, eax                           ; save parse rc

    mov     eax, SYS_munmap
    mov     rdi, [rsp + 8]
    mov     rsi, rbp
    syscall
    add     rsp, 16

    test    r13d, r13d
    jz      .om_ok_st
    mov     eax, r13d
    jmp     .om_unmap_err

.om_j_close_fmt:
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
    mov     eax, LOOP_ERR_FORMAT
    jmp     .om_unmap_err
.om_j_close_bnd:
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
    mov     eax, LOOP_ERR_BOUNDS
    jmp     .om_unmap_err
.om_j_close_ok:
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
.om_ok_st:
    xor     eax, eax
    jmp     .om_ret

.om_unmap_err:
    mov     ebp, eax
    mov     eax, SYS_munmap
    mov     rdi, rbx
    mov     rsi, r14
    syscall
    mov     dword [r12 + LAF_OWNS_MMAP], 0
    mov     eax, ebp
    jmp     .om_ret
.om_close_bnd:
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
    mov     eax, LOOP_ERR_BOUNDS
    jmp     .om_ret
.om_close_io:
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
.om_io:
    mov     eax, LOOP_ERR_IO
    jmp     .om_ret
.om_inv:
    mov     eax, LOOP_ERR_INVALID
.om_ret:
    add     rsp, (STAT_SIZE + 4120)
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 6. Zero-Logit-Pass EchoLock Halting & Riccati Contraction Damper
;    (1:1 with vllm_looped_qwen38/loop_guards.py)
; ============================================================================

; void loop_echolock_default_cfg(LoopEchoCfg *cfg [rdi])
loop_echolock_default_cfg:
    test    rdi, rdi
    jz      .ec_ret
    mov     dword [rdi + LECHO_T_MIN], 2
    mov     dword [rdi + LECHO_T_MAX], 4
    mov     eax, [rel _lr_f32_sr_halt]
    mov     [rdi + LECHO_SR_HALT], eax
    mov     eax, [rel _lr_f32_cos_halt]
    mov     [rdi + LECHO_COS_HALT], eax
    mov     eax, [rel _lr_f32_burst_sr]
    mov     [rdi + LECHO_BURST_SR], eax
    mov     eax, [rel _lr_f32_ema_alpha]
    mov     [rdi + LECHO_EMA_ALPHA], eax
    mov     dword [rdi + LECHO_BURST_LOCK_STEPS], 2
    mov     dword [rdi + LECHO_FLAGS], 0
.ec_ret:
    ret

; void loop_echolock_reset(LoopEchoState *st [rdi])
loop_echolock_reset:
    test    rdi, rdi
    jz      .er_ret
    xor     eax, eax                            ; innov_ema = 0.0f (exact loop_guards.py L489!)
    mov     [rdi + LEST_EMA_SR], eax
    mov     [rdi + LEST_BURST_LOCK], eax
    mov     [rdi + LEST_PASSES_RUN], eax
    mov     [rdi + LEST_RESERVED], eax
.er_ret:
    ret

; int loop_echolock_eval(const LoopEchoCfg *cfg [rdi], LoopEchoState *st [rsi],
;                        u32 passes_run [edx], float sr_clean [xmm0],
;                        float exit_cos [xmm1], LoopEchoDecision *out [rcx]) -> eax
loop_echolock_eval:
    test    rdi, rdi
    jz      .ee_inv
    test    rsi, rsi
    jz      .ee_inv
    test    rcx, rcx
    jz      .ee_inv
    ; Reject NaN / Inf in sr_clean, exit_cos, and cfg float thresholds
    movd    eax, xmm0
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin
    movd    eax, xmm1
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin
    mov     eax, [rdi + LECHO_EMA_ALPHA]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin
    mov     eax, [rdi + LECHO_SR_HALT]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin
    mov     eax, [rdi + LECHO_COS_HALT]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin
    mov     eax, [rdi + LECHO_BURST_SR]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .ee_nonfin

    ; Validate 0.0f <= ema_alpha < 1.0f (exact loop_guards.py L482)
    movss   xmm4, [rdi + LECHO_EMA_ALPHA]       ; alpha (ema_decay)
    xorps   xmm3, xmm3
    ucomiss xmm4, xmm3
    jb      .ee_inv
    movss   xmm5, [rel _lr_f32_one]
    ucomiss xmm4, xmm5
    jae     .ee_inv

    ; Exact loop_guards.py L563 EMA: ema = (1 - alpha) * sr_clean + alpha * prev_ema
    movss   xmm2, [rsi + LEST_EMA_SR]
    subss   xmm5, xmm4                          ; 1 - alpha
    mulss   xmm5, xmm0                          ; (1 - alpha) * sr_clean
    mulss   xmm2, xmm4                          ; alpha * prev_ema
    addss   xmm2, xmm5
    movss   [rsi + LEST_EMA_SR], xmm2
    mov     [rsi + LEST_PASSES_RUN], edx

    ; Burst-lock hysteresis: if sr_clean > burst_sr || ema > burst_sr -> lock = max(lock, steps)
    ; else if lock > 0 -> lock -= 1
    movss   xmm3, [rdi + LECHO_BURST_SR]
    ucomiss xmm0, xmm3
    ja      .ee_burst_on
    ucomiss xmm2, xmm3
    ja      .ee_burst_on
    mov     eax, [rsi + LEST_BURST_LOCK]
    test    eax, eax
    jz      .ee_decide
    dec     eax
    mov     [rsi + LEST_BURST_LOCK], eax
    jmp     .ee_decide
.ee_burst_on:
    mov     eax, [rsi + LEST_BURST_LOCK]
    mov     r8d, [rdi + LECHO_BURST_LOCK_STEPS]
    cmp     eax, r8d
    jae     .ee_decide
    mov     [rsi + LEST_BURST_LOCK], r8d

.ee_decide:
    mov     r8d, [rsi + LEST_BURST_LOCK]
    movss   [rcx + LEDEC_EMA_SR], xmm2
    mov     [rcx + LEDEC_BURST_LOCK], r8d

    ; 1. Hard cap: passes_run >= t_max -> HALT
    cmp     edx, [rdi + LECHO_T_MAX]
    jb      .ee_chk_min
    mov     dword [rcx + LEDEC_SHOULD_HALT], 1
    mov     dword [rcx + LEDEC_REASON], LOOP_ECHO_T_MAX_REACHED
    xor     eax, eax
    ret
.ee_chk_min:
    ; 2. Minimum passes: passes_run < t_min -> CONTINUE
    cmp     edx, [rdi + LECHO_T_MIN]
    jae     .ee_chk_lock
    mov     dword [rcx + LEDEC_SHOULD_HALT], 0
    mov     dword [rcx + LEDEC_REASON], LOOP_ECHO_MIN_PASSES
    xor     eax, eax
    ret
.ee_chk_lock:
    ; 3. Burst lock active -> CONTINUE
    test    r8d, r8d
    jz      .ee_chk_thresh
    mov     dword [rcx + LEDEC_SHOULD_HALT], 0
    mov     dword [rcx + LEDEC_REASON], LOOP_ECHO_BURST_LOCK
    xor     eax, eax
    ret
.ee_chk_thresh:
    ; 4. Halt iff sr_clean < sr_halt && exit_cos >= cos_halt
    ucomiss xmm0, [rdi + LECHO_SR_HALT]
    jae     .ee_cont
    ucomiss xmm1, [rdi + LECHO_COS_HALT]
    jb      .ee_cont
    mov     dword [rcx + LEDEC_SHOULD_HALT], 1
    mov     dword [rcx + LEDEC_REASON], LOOP_ECHO_HALT
    xor     eax, eax
    ret
.ee_cont:
    mov     dword [rcx + LEDEC_SHOULD_HALT], 0
    mov     dword [rcx + LEDEC_REASON], LOOP_ECHO_CONTINUE
    xor     eax, eax
    ret
.ee_inv:
    mov     eax, LOOP_ERR_INVALID
    ret
.ee_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    ret

; int loop_riccati_damp_f32(float *cur [rdi], const float *prev [rsi],
;                           const float *prev_delta [rdx], u32 dim [ecx],
;                           u32 pass_idx [r8d], u32 min_pass [r9d],
;                           float rho_guard [xmm0], float *out_rho_hat [rsp+8]) -> eax
; Returns 1 if cur was damped in-place, 0 if untouched, <0 on invalid args.
loop_riccati_damp_f32:
    mov     r10, [rsp + 8]                      ; out_rho_hat (optional, may be NULL)
    test    rdi, rdi
    jz      .rd_inv
    test    rsi, rsi
    jz      .rd_inv
    test    ecx, ecx
    jz      .rd_inv
    ; Default min_pass = 3 if 0
    test    r9d, r9d
    jnz     .rd_chk_rho
    mov     r9d, 3
.rd_chk_rho:
    ; Reject NaN / ±Inf rho_guard before defaulting <= 0.0f -> 0.58f; enforce < RICCATI_RHO_MAX
    movd    eax, xmm0
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .rd_nonfin
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    ja      .rd_chk_rhomax
    movss   xmm0, [rel _lr_f32_rho_def]
    jmp     .rd_chk_pd
.rd_chk_rhomax:
    ucomiss xmm0, [rel _lr_f32_rho_max]
    jae     .rd_inv
.rd_chk_pd:
    test    rdx, rdx
    jz      .rd_noop_zero

    ; Validate all elements of cur, prev, prev_delta are finite & compute FP64 norms
    xorpd   xmm2, xmm2                          ; sum_d2
    xorpd   xmm3, xmm3                          ; sum_p2
    xor     r11d, r11d
.rd_n_lp:
    cmp     r11d, ecx
    jae     .rd_n_dn
    mov     eax, [rdi + r11*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .rd_nonfin
    mov     eax, [rsi + r11*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .rd_nonfin
    mov     eax, [rdx + r11*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .rd_nonfin
    movss   xmm4, [rdi + r11*4]
    subss   xmm4, [rsi + r11*4]
    cvtss2sd xmm4, xmm4
    mulsd   xmm4, xmm4
    addsd   xmm2, xmm4
    movss   xmm5, [rdx + r11*4]
    cvtss2sd xmm5, xmm5
    mulsd   xmm5, xmm5
    addsd   xmm3, xmm5
    inc     r11d
    jmp     .rd_n_lp
.rd_n_dn:
    sqrtsd  xmm2, xmm2                          ; n_step
    sqrtsd  xmm3, xmm3                          ; n_prev
    cvtss2sd xmm6, xmm0                         ; rho_guard (f64)

    ; rho_hat = (n_prev > 1e-12) ? (n_step / n_prev) : 0.0
    xorpd   xmm7, xmm7
    ucomisd xmm3, [rel _lr_f64_1e12]
    jbe     .rd_chk_trig
    movsd   xmm7, xmm2
    divsd   xmm7, xmm3                          ; rho_hat
.rd_chk_trig:
    cmp     r8d, r9d
    jb      .rd_untouched
    ; Trigger iff n_step > rho_guard * n_prev
    movsd   xmm4, xmm6
    mulsd   xmm4, xmm3                          ; max_step = rho_guard * n_prev
    ucomisd xmm2, xmm4
    jbe     .rd_untouched

    ; scale = (n_prev > 1e-12 && n_step > 1e-12) ? (max_step / n_step) : 0.0
    xorpd   xmm5, xmm5
    xorpd   xmm7, xmm7
    ucomisd xmm3, [rel _lr_f64_1e12]
    jbe     .rd_apply
    ucomisd xmm2, [rel _lr_f64_1e12]
    jbe     .rd_apply
    movsd   xmm5, xmm4
    divsd   xmm5, xmm2                          ; scale (f64)
    movsd   xmm7, xmm6                          ; updated rho_hat = rho_guard
.rd_apply:
    cvtsd2ss xmm5, xmm5                         ; scale (f32)
    xor     r11d, r11d
.rd_ap_lp:
    cmp     r11d, ecx
    jae     .rd_damped_done
    movss   xmm1, [rsi + r11*4]                 ; prev[i]
    movss   xmm4, [rdi + r11*4]                 ; cur[i]
    subss   xmm4, xmm1                          ; diff
    mulss   xmm4, xmm5                          ; scale * diff
    addss   xmm4, xmm1                          ; prev + scale * diff
    movss   [rdi + r11*4], xmm4
    inc     r11d
    jmp     .rd_ap_lp
.rd_damped_done:
    test    r10, r10
    jz      .rd_ret1
    cvtsd2ss xmm7, xmm7
    movss   [r10], xmm7
.rd_ret1:
    mov     eax, 1
    ret
.rd_untouched:
    test    r10, r10
    jz      .rd_ret0
    cvtsd2ss xmm7, xmm7
    movss   [r10], xmm7
.rd_ret0:
    xor     eax, eax
    ret
.rd_noop_zero:
    test    r10, r10
    jz      .rd_ret0
    mov     dword [r10], 0
    xor     eax, eax
    ret
.rd_inv:
    mov     eax, LOOP_ERR_INVALID
    ret
.rd_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    ret

; void loop_adapter_close(LoopAdapterFile *f [rdi])
; Idempotent close: unmaps if owns_mmap == 1, zeroes struct cleanly.
loop_adapter_close:
    push    rbx
    test    rdi, rdi
    jz      .cl_ret
    mov     rbx, rdi
    cmp     dword [rbx + LAF_OWNS_MMAP], 0
    je      .cl_zero
    mov     rdi, [rbx + LAF_MMAP_BASE]
    mov     rsi, [rbx + LAF_FILE_SIZE]
    test    rdi, rdi
    jz      .cl_zero
    test    rsi, rsi
    jz      .cl_zero
    mov     eax, SYS_munmap
    syscall
.cl_zero:
    xor     eax, eax
    mov     ecx, (LAF_SIZE / 8)
.cl_z_lp:
    mov     [rbx + rcx*8 - 8], rax
    dec     ecx
    jnz     .cl_z_lp
.cl_ret:
    pop     rbx
    ret

; ============================================================================
; 5. Token-ID <think> Fast Path & Packed-Batch Sequence Isolation (P0 Fixes:
;    llama.cpp #29307, #31380 & loopedqwen #1)
; ============================================================================

; u32 loop_ctrl_update_think_tok(LoopCtrlCtx *ctx [rdi], u32 tok_id [esi],
;                                u32 think_open_id [edx], u32 think_close_id [ecx]) -> eax
; Deterministic special-token-ID <think> state machine: immune to prose/code
; quoting "</think>" or "<think>"! Pass 0xFFFFFFFF for unused sentinel IDs.
loop_ctrl_update_think_tok:
    test    rdi, rdi
    jz      .utt_zero
    cmp     esi, LOOP_TOK_NONE
    je      .utt_ret
    cmp     edx, LOOP_TOK_NONE
    je      .utt_chk_close
    cmp     esi, edx
    jne     .utt_chk_close
    mov     dword [rdi + LCTX_IN_THINK], 1
    jmp     .utt_clear_tail
.utt_chk_close:
    cmp     ecx, LOOP_TOK_NONE
    je      .utt_ret
    cmp     esi, ecx
    jne     .utt_ret
    mov     dword [rdi + LCTX_IN_THINK], 0
.utt_clear_tail:
    xor     eax, eax
    mov     [rdi + LCTX_TAIL_LEN], eax
    mov     [rdi + LCTX_TAG_TAIL], rax
    mov     [rdi + LCTX_TAG_TAIL + 8], rax
.utt_ret:
    mov     eax, [rdi + LCTX_IN_THINK]
    ret
.utt_zero:
    xor     eax, eax
    ret

; int loop_ctrl_reset_seq(LoopCtrlCtx *ctx [rdi], u32 prefilled_think [esi]) -> eax
; Resets per-sequence transient state at packed-batch sequence boundaries
; (positions[i] == 0 or discontinuity) WITHOUT wiping cumulative telemetry.
; Set prefilled_think=1 when the chat template prefills "<think>\n" in prompt!
loop_ctrl_reset_seq:
    test    rdi, rdi
    jz      .rsq_inv
    xor     eax, eax
    test    esi, esi
    setnz   al
    mov     [rdi + LCTX_IN_THINK], eax
    mov     dword [rdi + LCTX_CUR_PASSES], 1
    xor     eax, eax
    mov     [rdi + LCTX_STEPS_ELEV], eax
    mov     [rdi + LCTX_ESC_STREAK], eax
    mov     [rdi + LCTX_CALM_STREAK], eax
    mov     [rdi + LCTX_TAIL_LEN], eax
    mov     [rdi + LCTX_TAG_TAIL], rax
    mov     [rdi + LCTX_TAG_TAIL + 8], rax
    xor     eax, eax
    ret
.rsq_inv:
    mov     eax, LOOP_ERR_INVALID
    ret

; ============================================================================
; 6. Tier-0 Cooperative Grid Barrier Scratch Layout & Tier-1 TreeWY Builder
; ============================================================================

; int loop_coop_scratch_layout(u64 base_va [rdi], u32 n_ctas [esi],
;                              LoopCoopScratchLayout *out [rdx]) -> eax
; Computes 16 KiB (< 64 KiB) L2 sense-reversing barrier + reduction layout.
loop_coop_scratch_layout:
    test    rdx, rdx
    jz      .csl_inv
    test    esi, esi
    jnz     .csl_chk_ctas
    mov     esi, LOOP_COOP_MAX_CTAS
.csl_chk_ctas:
    cmp     esi, LOOP_COOP_MAX_CTAS
    ja      .csl_bounds
    ; If base_va != 0, require 64-byte alignment (cache-line / LDG.E.128 safety)
    test    rdi, rdi
    jz      .csl_fill
    test    rdi, 63
    jnz     .csl_inv
.csl_fill:
    mov     dword [rdx + LCSL_TOTAL_BYTES], LOOP_COOP_SCRATCH_BYTES
    mov     [rdx + LCSL_N_CTAS], esi
    mov     dword [rdx + LCSL_BAR_HDR_OFF], LOOP_COOP_BAR_HDR_OFF
    mov     dword [rdx + LCSL_PART0_OFF], LOOP_COOP_PART0_OFF
    mov     dword [rdx + LCSL_PART1_OFF], LOOP_COOP_PART1_OFF
    mov     dword [rdx + LCSL_PART2_OFF], LOOP_COOP_PART2_OFF
    mov     dword [rdx + LCSL_Z_GLOBAL_OFF], LOOP_COOP_Z_GLOBAL_OFF
    mov     dword [rdx + LCSL_K1V2_SMEM], LOOP_K1V2_SMEM_BYTES
    mov     dword [rdx + LCSL_K2V2_SMEM], LOOP_K2V2_SMEM_BYTES
    mov     dword [rdx + LCSL_K3V2_SMEM], LOOP_K3V2_SMEM_BYTES
    mov     dword [rdx + LCSL_TREEWY_SMEM], LOOP_TREEWY_SMEM_BYTES
    mov     dword [rdx + LCSL_BALLOT_SMEM], 0
    mov     [rdx + LCSL_BAR_HDR_VA], rdi
    test    rdi, rdi
    jz      .csl_z0
    lea     rax, [rdi + LOOP_COOP_Z_GLOBAL_OFF]
    mov     [rdx + LCSL_Z_GLOBAL_VA], rax
    xor     eax, eax
    ret
.csl_z0:
    mov     qword [rdx + LCSL_Z_GLOBAL_VA], 0
    xor     eax, eax
    ret
.csl_inv:
    mov     eax, LOOP_ERR_INVALID
    ret
.csl_bounds:
    mov     eax, LOOP_ERR_BOUNDS
    ret

; int loop_treewy_build_plan(const i32 *parent_in [rdi], u32 n_nodes [esi],
;                            i32 win_node [edx], LoopTreeWYPlan *out [rcx]) -> eax
; Validates topological parent table (or builds linear chain if parent_in == NULL)
; for k_loop_treewy_gdn_verify_sm70 (N <= 16), computing anc_mask[16], depth,
; win_anc_mask, and linear-chain fast-path detection.
loop_treewy_build_plan:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 72                             ; [rsp+0..63] u32 depth[16] + alignment

    test    rcx, rcx
    jz      .twp_inv
    test    esi, esi
    jz      .twp_bounds
    cmp     esi, LOOP_TREEWY_MAX_NODES
    ja      .twp_bounds
    ; Validate win_node == -1 || (0 <= win_node < n_nodes)
    cmp     edx, -1
    je      .twp_win_ok
    test    edx, edx
    jl      .twp_bounds
    cmp     edx, esi
    jge     .twp_bounds
.twp_win_ok:
    ; Zero entire LoopTreeWYPlan (160 B = 20 qwords)
    xor     eax, eax
    mov     r8d, (LTWP_SIZE / 8)
.twp_z_lp:
    mov     [rcx + r8*8 - 8], rax
    dec     r8d
    jnz     .twp_z_lp

    mov     [rcx + LTWP_N_NODES], esi
    mov     [rcx + LTWP_WIN_NODE], edx
    mov     r9d, 1                              ; is_linear = 1
    xor     r10d, r10d                          ; n_roots = 0
    xor     r11d, r11d                          ; max_depth = 0
    xor     ebx, ebx                            ; i = 0
.twp_lp:
    cmp     ebx, esi
    jae     .twp_done
    test    rdi, rdi
    jz      .twp_lin_p
    mov     r12d, [rdi + rbx*4]                 ; p = parent_in[i]
    jmp     .twp_chk_p
.twp_lin_p:
    lea     r12d, [ebx - 1]                     ; linear: p = i - 1
.twp_chk_p:
    ; Strict topological order: p == -1 || (0 <= p < i)
    cmp     r12d, -1
    jl      .twp_inv
    cmp     r12d, ebx
    jge     .twp_inv
    mov     [rcx + LTWP_PARENT + rbx*4], r12d
    lea     eax, [ebx - 1]
    cmp     r12d, eax
    je      .twp_bit
    xor     r9d, r9d                            ; not a linear chain
.twp_bit:
    mov     r13d, 1
    push    rcx
    mov     ecx, ebx
    shl     r13d, cl                            ; 1 << i
    pop     rcx
    cmp     r12d, -1
    jne     .twp_has_p
    inc     r10d                                ; n_roots++
    mov     r14d, 1                             ; depth[i] = 1
    jmp     .twp_st_node
.twp_has_p:
    movsxd  rax, r12d
    or      r13d, [rcx + LTWP_ANC_MASK + rax*4]
    mov     r14d, [rsp + rax*4]
    inc     r14d                                ; depth[i] = depth[p] + 1
.twp_st_node:
    mov     [rcx + LTWP_ANC_MASK + rbx*4], r13d
    mov     [rsp + rbx*4], r14d
    cmp     r14d, r11d
    jbe     .twp_nxt
    mov     r11d, r14d                          ; max_depth
.twp_nxt:
    inc     ebx
    jmp     .twp_lp

.twp_done:
    mov     [rcx + LTWP_MAX_DEPTH], r11d
    mov     [rcx + LTWP_N_ROOTS], r10d
    mov     [rcx + LTWP_IS_LINEAR], r9d
    cmp     edx, -1
    je      .twp_ok
    movsxd  rax, edx
    mov     eax, [rcx + LTWP_ANC_MASK + rax*4]
    mov     [rcx + LTWP_WIN_ANC_MASK], eax
.twp_ok:
    xor     eax, eax
    add     rsp, 72
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.twp_inv:
    mov     eax, LOOP_ERR_INVALID
    add     rsp, 72
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.twp_bounds:
    mov     eax, LOOP_ERR_BOUNDS
    add     rsp, 72
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 7. DeepConf & Self-Certainty Online Pruning Hooks (Pure SSE2 FP64, 0 libc!)
;    - DeepConf token confidence: C_t = ln(Z) - mean(x_j - m) >= ln(k)
;    - Self-Certainty: D_KL(U || p) = ln(Z) - mean(x_j - m) - ln(n) >= 0
; ============================================================================

; Internal helper: compute FP64 C_raw = ln(Z) - mean(x_j - m) over logits[0..n-1]
;   Inputs: rdi = const float *logits, esi = n (>= 1)
;   Outputs: eax = 0 (OK) or LOOP_ERR_NONFINITE; xmm0 = FP64 C_raw
;   Clobbers: rax, rcx, rdx, r8..r11, xmm0..xmm7
_lr_conf_raw_f64:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32                             ; [rsp+0]=m, [rsp+8]=Z, [rsp+16]=sum_diff

    mov     r12, rdi
    mov     r13d, esi

    ; Pass 1: validate all finite & find max m
    mov     eax, [r12]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .cr_nonfin
    cvtss2sd xmm6, [r12]                        ; m
    mov     ebx, 1
.cr_p1_lp:
    cmp     ebx, r13d
    jae     .cr_p2
    mov     eax, [r12 + rbx*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .cr_nonfin
    cvtss2sd xmm0, [r12 + rbx*4]
    maxsd   xmm6, xmm0
    inc     ebx
    jmp     .cr_p1_lp

.cr_p2:
    movsd   [rsp + 0], xmm6                     ; save m
    xorpd   xmm0, xmm0
    movsd   [rsp + 8], xmm0                     ; Z = 0.0
    movsd   [rsp + 16], xmm0                    ; sum_diff = 0.0
    xor     ebx, ebx
.cr_p2_lp:
    cmp     ebx, r13d
    jae     .cr_fin
    cvtss2sd xmm0, [r12 + rbx*4]
    subsd   xmm0, [rsp + 0]                     ; d = x_j - m <= 0
    movsd   xmm5, [rsp + 16]
    addsd   xmm5, xmm0
    movsd   [rsp + 16], xmm5
    call    _lr_exp_neg_f64                     ; xmm0 = exp(d)
    addsd   xmm0, [rsp + 8]
    movsd   [rsp + 8], xmm0
    inc     ebx
    jmp     .cr_p2_lp

.cr_fin:
    movsd   xmm0, [rsp + 8]                     ; Z >= 1.0
    maxsd   xmm0, [rel _lr_f64_one]
    call    _lr_ln_ge1_f64                      ; xmm0 = ln(Z)
    movsd   xmm1, [rsp + 16]                    ; sum_diff <= 0
    cvtsi2sd xmm2, r13d                         ; double(n)
    divsd   xmm1, xmm2                          ; mean_diff <= 0
    subsd   xmm0, xmm1                          ; C_raw = ln(Z) - mean_diff >= 0
    xor     eax, eax
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.cr_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; int loop_deepconf_init(LoopDeepConfState *st [rdi], u32 win_cap [esi],
;                        float prune_thresh [xmm0]) -> eax
loop_deepconf_init:
    test    rdi, rdi
    jz      .dci_inv
    test    esi, esi
    jnz     .dci_chk_win
    mov     esi, LOOP_DEEPCONF_DEF_WIN
.dci_chk_win:
    cmp     esi, LOOP_DEEPCONF_MAX_WIN
    ja      .dci_bounds
    movd    eax, xmm0
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .dci_nonfin
    ; If prune_thresh <= 0.0f, use default 1.5f
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    ja      .dci_th_ok
    movss   xmm0, [rel _lr_f32_dc_thresh_def]
.dci_th_ok:
    ; Zero entire LoopDeepConfState (160 B)
    xor     eax, eax
    mov     ecx, (LDC_SIZE / 8)
.dci_z_lp:
    mov     [rdi + rcx*8 - 8], rax
    dec     ecx
    jnz     .dci_z_lp
    mov     [rdi + LDC_WIN_CAP], esi
    movss   [rdi + LDC_PRUNE_THRESH], xmm0
    mov     eax, [rel _lr_f32_pos_inf]
    mov     [rdi + LDC_MIN_WIN_MEAN], eax
    xor     eax, eax
    ret
.dci_inv:
    mov     eax, LOOP_ERR_INVALID
    ret
.dci_nonfin:
    mov     eax, LOOP_ERR_NONFINITE
    ret
.dci_bounds:
    mov     eax, LOOP_ERR_BOUNDS
    ret

; int loop_deepconf_update(LoopDeepConfState *st [rdi], const float *topk_logits [rsi],
;                          u32 k [edx], float *out_win_mean [rcx]) -> eax
; Returns 0 (active), 1 (prune triggered: window full && win_mean < prune_thresh),
; or negative LOOP_ERR_*.
loop_deepconf_update:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                             ; stack 16B aligned

    test    rdi, rdi
    jz      .dcu_inv
    test    rsi, rsi
    jz      .dcu_inv
    test    edx, edx
    jz      .dcu_inv
    mov     r8d, [rdi + LDC_WIN_CAP]
    test    r8d, r8d
    jz      .dcu_inv
    cmp     r8d, LOOP_DEEPCONF_MAX_WIN
    ja      .dcu_inv

    mov     rbx, rdi                            ; st
    mov     r12, rcx                            ; out_win_mean (optional)
    mov     rdi, rsi
    mov     esi, edx
    call    _lr_conf_raw_f64                    ; xmm0 = C_t (FP64)
    test    eax, eax
    jnz     .dcu_ret

    cvtsd2ss xmm1, xmm0
    movss   [rbx + LDC_LAST_CONF], xmm1

    ; Push C_t into ring[head], advance head = (head + 1) % win_cap, count++
    mov     r8d, [rbx + LDC_WIN_CAP]
    mov     eax, [rbx + LDC_HEAD]
    cmp     eax, r8d
    jb      .dcu_h_ok
    xor     eax, eax
.dcu_h_ok:
    movss   [rbx + LDC_RING + rax*4], xmm1
    inc     eax
    cmp     eax, r8d
    jb      .dcu_h_st
    xor     eax, eax
.dcu_h_st:
    mov     [rbx + LDC_HEAD], eax
    mov     r9d, [rbx + LDC_COUNT]
    inc     r9d
    mov     [rbx + LDC_COUNT], r9d

    ; Compute rolling mean over active = min(count, win_cap) in FP64
    mov     r10d, r9d
    cmp     r10d, r8d
    jbe     .dcu_act_ok
    mov     r10d, r8d
.dcu_act_ok:
    xorpd   xmm0, xmm0
    xor     ecx, ecx
.dcu_sum_lp:
    cmp     ecx, r10d
    jae     .dcu_mean
    cvtss2sd xmm2, [rbx + LDC_RING + rcx*4]
    addsd   xmm0, xmm2
    inc     ecx
    jmp     .dcu_sum_lp
.dcu_mean:
    cvtsi2sd xmm2, r10d
    divsd   xmm0, xmm2
    cvtsd2ss xmm1, xmm0                         ; win_mean (f32)
    movss   [rbx + LDC_WIN_MEAN], xmm1
    movss   xmm2, [rbx + LDC_MIN_WIN_MEAN]
    ucomiss xmm1, xmm2
    jae     .dcu_min_ok
    movss   [rbx + LDC_MIN_WIN_MEAN], xmm1
.dcu_min_ok:
    test    r12, r12
    jz      .dcu_chk_prune
    movss   [r12], xmm1
.dcu_chk_prune:
    ; Trigger prune once window is full (count >= win_cap) && win_mean < prune_thresh
    xor     eax, eax
    cmp     r9d, r8d
    jb      .dcu_ret
    movss   xmm2, [rbx + LDC_PRUNE_THRESH]
    ucomiss xmm1, xmm2
    jae     .dcu_ret
    mov     dword [rbx + LDC_PRUNED], 1
    mov     eax, 1
.dcu_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.dcu_inv:
    mov     eax, LOOP_ERR_INVALID
    jmp     .dcu_ret

; int loop_self_certainty_f32(const float *logits [rdi], u32 n [esi], float *out_sc [rdx]) -> eax
; Computes exact D_KL(U || p) = ln(Z) - mean(x_j - m) - ln(n) clamped >= 0.0f.
loop_self_certainty_f32:
    push    rbx
    push    r12
    sub     rsp, 24                             ; [rsp+0] = C_raw, stack aligned!

    test    rdi, rdi
    jz      .sc_inv
    test    rdx, rdx
    jz      .sc_inv
    test    esi, esi
    jz      .sc_inv

    mov     rbx, rdx                            ; out_sc
    mov     r12d, esi                           ; n
    call    _lr_conf_raw_f64                    ; xmm0 = ln(Z) - mean(x_j - m)
    test    eax, eax
    jnz     .sc_ret
    movsd   [rsp + 0], xmm0

    ; Subtract ln(n) (for n == 1, ln(1) = 0 -> SC = 0)
    cvtsi2sd xmm0, r12d
    call    _lr_ln_ge1_f64                      ; xmm0 = ln(n)
    movsd   xmm1, [rsp + 0]
    subsd   xmm1, xmm0                          ; C_raw - ln(n)
    xorpd   xmm2, xmm2
    maxsd   xmm1, xmm2                          ; clamp >= 0.0
    cvtsd2ss xmm1, xmm1
    movss   [rbx], xmm1
    xor     eax, eax
.sc_ret:
    add     rsp, 24
    pop     r12
    pop     rbx
    ret
.sc_inv:
    mov     eax, LOOP_ERR_INVALID
    jmp     .sc_ret

; int loop_tensor_is_zero(const void *ptr [rdi], u64 nbytes [rsi], u32 dtype [edx]) -> eax
; Returns 1 if every element in [ptr, ptr+nbytes) has zero magnitude (treating both
; +0.0 and -0.0 as zero for dtype 0=F32, 1=F16, 2=BF16; raw zero bytes otherwise),
; or 0 on the first non-zero element. Returns 1 for NULL or nbytes == 0.
loop_tensor_is_zero:
    test    rdi, rdi
    jz      .tz_yes
    test    rsi, rsi
    jz      .tz_yes
    test    edx, edx
    jz      .tz_f32
    cmp     edx, 1
    je      .tz_f16
    cmp     edx, 2
    je      .tz_f16
.tz_raw8:
    cmp     rsi, 8
    jb      .tz_tail
    cmp     qword [rdi], 0
    jne     .tz_no
    add     rdi, 8
    sub     rsi, 8
    jmp     .tz_raw8
.tz_f32:
    mov     r8, 0x7fffffff7fffffff
.tz_f32_8:
    cmp     rsi, 8
    jb      .tz_f32_4
    mov     rax, [rdi]
    test    rax, r8
    jnz     .tz_no
    add     rdi, 8
    sub     rsi, 8
    jmp     .tz_f32_8
.tz_f32_4:
    cmp     rsi, 4
    jb      .tz_tail
    mov     eax, [rdi]
    test    eax, 0x7fffffff
    jnz     .tz_no
    add     rdi, 4
    sub     rsi, 4
    jmp     .tz_tail
.tz_f16:
    mov     r8, 0x7fff7fff7fff7fff
.tz_f16_8:
    cmp     rsi, 8
    jb      .tz_f16_2
    mov     rax, [rdi]
    test    rax, r8
    jnz     .tz_no
    add     rdi, 8
    sub     rsi, 8
    jmp     .tz_f16_8
.tz_f16_2:
    cmp     rsi, 2
    jb      .tz_tail
    movzx   eax, word [rdi]
    test    eax, 0x7fff
    jnz     .tz_no
    add     rdi, 2
    sub     rsi, 2
    jmp     .tz_f16_2
.tz_tail:
    test    rsi, rsi
    jz      .tz_yes
    cmp     byte [rdi], 0
    jne     .tz_no
    inc     rdi
    dec     rsi
    jmp     .tz_tail
.tz_yes:
    mov     eax, 1
    ret
.tz_no:
    xor     eax, eax
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
section .text

%endif ; LOOP_RUNTIME_INC
