; ============================================================================
; qwen38_engine.asm - Pure x86-64 NASM Dual-V100 (SM70) Tensor-Parallel (TP=2)
;                     Static Volta DEPENDENT_QMD Graph Engine for Qwen3.8-27B
;
; Zero libc. Zero libcuda.so. Zero cuBLAS. Zero NCCL. Zero C/C++.
;
; Architecture:
;   - 64 active layers (48 GDN + 16 Full Gated Attention), dim=5120, ffn=17408
;   - Compiles the ENTIRE 64-layer forward pass (~1,669 QMDs/GPU) into ONE
;     hardware-chained Volta DEPENDENT_QMD graph on GPU 0 and GPU 1!
;   - Dynamic batch size B (1 <= B <= 512) and start_pos via HBM2 state mirror
;     + fast <3 us QMD grid patching -> ZERO host involvement across all 64 layers!
;   - Ping-pong NVLink 2.0 peer buffers (part_0 / part_1) -> 1 barrier per AllReduce!
;   - Optional -DPROFILE_QMD emits Volta QMDv02_02 4W hardware GPU nanosecond
;     timestamps on layer 0 (GDN), layer 3 (Full Attn), and LM-head!
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"
%include "async_ce_nvrm.inc"

extern gpu_init, gpu_init_peer, gpu_set_active, gpu_get_fb_size, gpu_alloc, gpu_free
extern gpu_submit_compute, gpu_wait_u64, gpu_fill_qmd_base, gpu_dma_copy, g_gpu_poisoned, g_nvl_abort_ptrs, g_peer_enabled
extern sys_write_str, sys_print_u64, sys_print_hex64, sys_clock_ns, sys_mmap_anon, sys_openat_wr, sys_write_all, sys_close
extern log_f64, exp_f64
extern df2_enabled, df2_mask_tok, df2_mode, df2_fp8_scale_is_f16, df2_upload_weights, df2_upload_weights_tp1
extern df2_gpu_enc_norm, df2_gpu_out_norm, df2_gpu_fc, df2_gpu_5l_kv, df2_gpu_knorm_5l
extern df2_gpu_sel_hid, df2_gpu_sel_pred, df2_gpu_sel_succ, df2_gpu_layers
extern df2_gpu_fc_sc, df2_gpu_5l_kv_sc, df2_gpu_sel_hid_sc, df2_gpu_layers_sc

extern q38_upload_weights, q38_gguf_estimate_vram_tp2
extern q38_gpu_layers, q38_gpu_embd, q38_gpu_out_norm, q38_gpu_lmhead
extern st_vfp6_upload_tp2, st_vfp6_upload_tp1_split, st_vfp6_needs_wf16_dq, st_vfp6_close, st_vfp6_estimate_vram_tp2, st_gpu_embd, st_gpu_out_norm, st_gpu_lmhead, st_gpu_perm_lut, st_gpu_layers, st_perm_host_ptr, st_parse_kv_v_center_file, g_vfp6_i8g64_v2
extern st_parse_dlsa_router_file, dlsa_compute_vram_layout, dlsa_plan_step
extern k_dq_vfp6_f16_sm70

extern k_dq_i8g64_f16_sm70
extern k_dq_i3g128_f16_sm70, k_gemv_bn8_hmma_i3g128_sm70
extern k_gemv_bn16_hmma_i3g128_sm70, k_gemv_bn32_hmma_i3g128_sm70
extern k_embed_i4g64_batch_q38

extern k_gemm_vfp6_rd32_h884_sm70
extern k_gemm_i8g64_rd32_h884_sm70
extern k_gemm_vfp6_rd32_swiglu_h884_sm70
extern k_gemm_i3g128_rd32_h884_sm70
extern k_gemm_i3g128_rd32_swiglu_h884_sm70
extern k_gemv_bn8_ffn_swiglu_vfp6_sm70
extern k_gemv_bn8_hmma_vfp6_db_sm70
extern k_gemv_bn8_hmma_i8g64_8w_sm70
extern k_lmhead_b8_hmma_i8g64_8w_sm70
extern k_gemv_bn8_vfp6_bm32_multi_sm70
extern k_gemv_bn8_i8g64_16w_sm70
extern k_gemv_bn8_i8g64_16w_v2_sm70
extern k_gemv_bn8_ffn_swiglu_i3g128_sm70
extern k_gemv_bn8_i3g128_bm32_multi_sm70
extern k_gemv_bn8_i3g128_16w_sm70
extern k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70
extern k_gemv_bn8_i3g128_bm32_multi_v2_sm70
extern k_gemv_bn8_i3g128_16w_v2_sm70
extern k_gemv_bn8_i8g64_16w_dual_sm70
extern k_gemv_bn8_i3g128_16w_dual_sm70
extern k_gemv_bn8_i3g128_bm32_multi_dual_sm70
extern k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70
extern k_gemv_bn8_vfp6_db_dual_sm70
extern k_gemv_bn8_vfp6_bm32_multi_dual_sm70
extern k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70
extern k_gdn_decode_fused_b8_dual_sm70
extern k_tp1_f16_res_rmsnorm_sm70, k_tp1_f16_res_rmsnorm_b8_sm70, k_tp1_f32_res_rmsnorm_b8_sm70
extern k_frspec_remap_top16_sm70
extern k_kv_write_q8_0_64_sm70, k_flash_decode_q8_0_64_idp4a_sm70, k_flash_decode_q8_0_64_red_sm70
extern k_fa_verify_hmma_q8_0_64_sm70
extern k_fa_verify_hmma_fp4_nope_sm70
extern k_dlsa_chunk_update_sm70, k_dlsa_chunk_score_sm70
extern k_dlsa_radix_topk_256_sm70, k_dlsa_sparse_attn_q8_sm70
extern k_kv_write_k8v4_sm70, k_attn_gate_256_fa2_k8v4_32_sm70
extern k_fa_verify_hmma_k8v4_sm70, k_dlsa_sparse_attn_k8v4_sm70
extern k_qk_norm_rope_kv_write_q8_0_64_sm70, k_nvlink_ar_f32_res_rmsnorm_b8_sm70
extern k_qk_norm_rope_kv_write_q8_0_64_ms_sm70, k_fa_verify_hmma_q8_0_64_ms_sm70, k_flash_decode_q8_0_64_red_ms_sm70
extern k_qk_norm_rope_kv_write_k8v4_ms_sm70, k_fa_verify_hmma_k8v4_ms_sm70
extern k_df2_ms_gather_f16_sm70, k_df2_qk_norm_rope_ring_ms_sm70
extern k_df2_swa_attn_b8_hmma_ms_sm70, k_df2_swa_attn_b8_splitk_red_ms_sm70
extern k_df2_selector_walk_ms_sm70
extern k_pr7_tap_f32_to_f16_clamped_sm70, k_pr7_fast_divmod_u32_sm70
extern k_pr7_i8g64_v2_unpack_test_sm70, k_pr7_top20_merge_sm70
extern k_pr7_flash_decode_fp16q_q8kv_sm70
extern k_pr7_kv_pack_fp4_nope_sm70, k_pr7_flash_decode_q8rope_fp4nope_sm70
extern g_gpu_wait_poll_fn
global q38_run_bench_pr7, q38_sync_lmh_t20_mode, q38_run_target_top20_merge
global g_no_b1_qmd_trim
extern k_embed_i8g64_batch_q38, k_embed_f16_batch_q38, k_argmax_p1_b8_sm70
extern k_dflash_supp_score_i8g64_sm70, k_warp_bitonic_top16_merge_sm70
extern k_gemv_bn8_hmma_fp8e4m3_sm70, k_rope64_mod_fp64_sm70

extern sass_kernels_start, sass_kernels_end
extern k_dq_q5_k_f16, k_dq_q4_k_f16, k_dq_q6_k_f16
extern k_dq_q8_0_f16, k_dq_iq4_xs_f16, k_dq_iq4_nl_f16
extern k_gemm_f16_64x64_sm70, k_gemm_f16_128x128_4w_sm70

extern k_embed_q4_k_batch_q38
extern k_rmsnorm_batch_f16_q38, k_rmsnorm_last_f32_q38
extern k_swiglu_batch_f16_q38
extern k_delta128_prefill_sm70

extern k_rmsnorm_swiglu_heads_f16_q38
extern k_qk_norm_rope_kv_256_batch_q38

extern k_argmax_p2_q38

extern k_nvlink_barrier_only

extern k_conv4_silu_l2_fused_q38
extern k_nvlink_ar_f16_res_rmsnorm_f16_v2_640, k_nvlink_allreduce_batch_add_v2

extern k_nvlink_ar_f16_res_rmsnorm_b8_sm70
extern k_gemv_bn8_hmma_f16_sm70
extern k_bn8_splitk_reduce_sm70
extern k_argmax_b8_reduce_sm70

extern k_attn_gate_256_splitk_b8_sm70, k_attn_gate_256_splitk_red_sm70

extern k_conv4_silu_spec_q38, k_l2_norm_qk_spec_q38
extern k_delta128_flush_tail_sm70
extern k_repack_q8_0_planar_sm70, k_df2_gemm_q8_0_q8_1_b8_sm70
extern k_df2_ar_conv_res_norm_f32_sm70, k_df2_conv_prepare_q8_sm70
extern k_df2_qk_norm_rope_ring_sm70
extern k_df2_far_store_int8_sm70, k_df2_far_update_ksum_sm70
extern k_df2_far_score_chunks_sm70, k_df2_far_topk_chunks_sm70, k_df2_far_gather_rope_sm70

extern k_df2_swiglu_q8_1_sm70, k_df2_quant_f32_to_q8_1_sm70
extern k_gdn_ab_f16_sk10_sm70, k_ab_gates_sk10_reduce_sm70
extern k_kv_norm_rope_256_sm70, k_attn_gate_256_fa2_v2_32_sm70, k_attn_gate_256_fa2_q8_32_sm70
extern k_attn_gate_256_fa2_fp4_nope_32_sm70
extern k_nvlink_ar_last_tok_f32_sm70, k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70, k_df2_l33_sp_tap_copy_sm70

extern k_repack_q5k_soa16_sm70, k_repack_q6k_soa16_sm70, k_repack_q5k_q6fmt_soa16_sm70
extern k_gemm_f16_256x128_8w_dp_sm70
extern k_gemv_bn8_hmma_q5k_soa16_sm70, k_gemv_bn8_hmma_q6k_soa16_sm70, k_gemv_bn8_hmma_q5k_q6fmt_soa16_sm70
extern k_df2_swa_attn_b8_splitk_sm70, k_df2_swa_attn_b8_splitk_red_sm70
extern k_df2_swa_attn_b8_hmma_sm70, k_df2_swa_attn_b8_hmma_red_sm70
extern k_q19_repack_q6k_planar_sm70, k_lmhead_b8_hmma_planar_q6k_sm70, k_q19_f32_to_f16_5120_sm70
extern k_rmsnorm_lmhead_argmax_planar_sm70
extern g_decode_raw
extern k_df2_top16_merge_sm70, k_df2_sel_gather_succ_sm70, k_df2_selector_walk_fast_sm70
extern k_gemv_bn8_hmma_q5k_raw_v2_sm70, k_gemv_bn8_hmma_q6k_raw_v2_sm70
extern k_gemv_bn8_hmma_q4k_raw_sm70, k_gemv_bn8_hmma_q8_0_raw_sm70
extern k_gemv_bn8_hmma_iq4_xs_raw_sm70, k_gemv_bn8_hmma_iq4_nl_raw_sm70
extern g_decode_compact
extern k_repack_iq4_xs_rd32_sm70, k_repack_iq4_nl_rd32_sm70
extern k_gemv_bn8_hmma_iq4_rd32_sm70, k_dq_iq4_rd32_f16_sm70
extern k_repack_q5k_rd32_sm70, k_repack_q6k_rd32_sm70, k_repack_q4k_rd32_sm70
extern k_gemv_bn8_hmma_q5k_rd32_sm70, k_gemv_bn8_hmma_q6k_rd32_sm70, k_gemv_bn8_hmma_q4k_rd32_sm70
extern k_dq_q5k_rd32_f16_sm70, k_dq_q6k_rd32_f16_sm70, k_dq_q4k_rd32_f16_sm70
extern k_lmhead_b8_hmma_q6k_rd32_sm70
extern k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70, k_gemv_bn8_hmma_ffn_swiglu_q6k_rd32_sm70, k_gemv_bn8_hmma_ffn_swiglu_iq4_rd32_sm70
extern k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70, k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70
extern k_repack_q8_0_rd32_sm70, k_gemv_bn8_hmma_q8_0_rd32_sm70, k_dq_q8_0_rd32_f16_sm70
; Q23 (M6-Lite): 1-QMD Fused 24-V-Head Gated DeltaNet Decode Micro-Megakernels (single + batched multi-slot)
extern k_gdn_decode_fused_b8_sm70, k_gdn_decode_fused_multislot_sm70, k_gdn_decode_fused_multislot_v2_sm70
; Q20 Part A: Native Volta HMMA.884.F16.F16 (h884) 256x128 8w HSK kernels (128 RMSNorm'd projections)
extern k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70
extern k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70
extern k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70
extern k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70
extern k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70
; Q20 Part B: Tier-2 P3-4 + P3-5 FP16 GDN Intermediate Kernels (48 GDN layers, prefill B >= 9)
extern k_conv4_silu_l2_f16_q38, k_gdn_wy_prep_32_f16_sm70, k_gdn_wy_recur_32_v2_f16_sm70
extern k_delta128_prefill_f16_sm70, k_rmsnorm_swiglu_heads_4w_f16in_q38
extern k_vit_resize_patchify_sm70, k_vit_pos_interp_add_sm70, k_vit_layernorm_f16_sm70
extern k_vit_rope2d_qkv_sm70, k_vit_fa2_d72_varlen_sm70, k_vit_bias_gelu_tanh_sm70
extern k_vit_bias_res_add_sm70, k_vit_merger_gelu_erf_sm70, k_mrope_3d_interleaved_sm70
extern k_gemv_bn16_hmma_vfp6_sm70, k_gemv_bn16_hmma_i8g64_sm70
extern k_gemv_bn16_hmma_vfp6_pipe_sm70, k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70
extern k_gemv_bn16_vfp6_bm32_multi_sm70, k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70
extern k_gemv_bn32_hmma_vfp6_sm70, k_gemv_bn32_hmma_i8g64_sm70
extern k_gemv_bn32_hmma_vfp6_v2_sm70, k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, k_gemv_bn32_vfp6_bm32_multi_sm70
extern k_top20_batch_sm70
extern k_lmh_1bit_build_mu_sm70, k_lmh_1bit_build_index_sm70
extern k_lmh_1bit_quant_q_sm70, k_lmh_1bit_scan_q2_sm70
extern k_lmh_1bit_part_topk_sm70, k_lmh_1bit_bsearch_sel_sm70
extern k_lmh_1bit_rerank_i8g64_sm70, k_lmh_1bit_top16_sm70

global q38_engine_init
global q38_engine_reset
global q38_forward_batch
global g_pf_skip_tail
global g_tp1_mode, g_n_ranks, g_gpu_index
global q38_get_act_va
global q38_get_stage_va
global q38_predeq_tensor
global q38_repack_tensor
global q38_repack_lmhead_planar
global q38_repack_q8_0_planar
global q38_df2_ingest_tap_slice
global q38_df2_begin_decode
global q38_df2_step
global q38_df2_commit_meta
global q38_df2_flush
global q38_df2_far_reset, g_df2_ret_cap
global g_df2_steps, g_df2_acc_total, g_df2_draft_ns, g_df2_verify_ns
%ifdef DUMP_DF2_TAPS
global g_tap_dump_va
%endif
%ifdef DUMP_GDN_STATE
global q38_dump_gdn_state
%endif
%ifdef PROFILE_QMD
global q38_print_profile
%endif

; GPU alloc flags
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32
%define GPU_ALLOC_PEER      64

; Model constants
%define MAX_BATCH           512
%define MAX_SEQ             4096
%define DIM                 5120
%define FFN_LOCAL           8704
%define GDN_LAYERS          48
%define ATT_LAYERS          16
%define VOCAB_HALF          124160
%define VOCAB_SIZE          248320

; Quant type IDs & layer slots (must match gguf_qwen38.asm)
%define QT_F16              1
%define QT_Q8_0             8
%define QT_Q4_K             12
%define QT_Q5_K             13
%define QT_Q6_K             14
%define QT_IQ4_NL           20
%define QT_IQ4_XS           23
%ifndef TRACKAB_STAGE
%define TRACKAB_STAGE       4
%endif
%define QT_IQ4XS_CP         102                 ; Q22a CP4 repack tag: raw IQ4_XS -> IQ4_CP4
%define QT_IQ4_CP           103                 ; Q22a Unified Compact-Planar IQ4_CP4 (144 B/SB = 576 B/4-row SB)
%define QT_Q4K_CP           104                 ; Q21 Compact-Planar Q4_K (160 B/SB = 0.625 B/wt)
%define QT_Q5K_CP           105                 ; Q21 Compact-Planar Q5_K (192 B/SB = 0.750 B/wt)
%define QT_Q6K_CP           106                 ; Q21 Compact-Planar Q6_K (224 B/SB = 0.875 B/wt)
%define QT_Q8_0_CP          107                 ; Q22d+ RD32 Q8_0 (272 B/SB = 1088 B/sub)
%define QT_Q5K_SOA16        116                 ; P1-1 SOA16 repacked Q5_K (2048 B/64x32 sub-tile)
%define QT_Q6K_SOA16        117                 ; P1-1 SOA16 repacked Q6_K (2048 B/64x32 sub-tile)
%define QT_Q5K_Q6FMT_SOA16  118                 ; P1-1 SOA16 Q5_K in Q6 layout (2048 B/64x32 sub-tile)
%define QT_VFP6_RD32        120                 ; DIAMOND V100-FP6 (E2M3 g=64, 6400 B/tile)
%define QT_I8G64_RD32       121                 ; DIAMOND INT8 (g=64, 8448 B/tile)
%define QT_U32_LUT          122                 ; FR-Spec perm_to_vocab u32 LUT
%define QT_FP8E4M3_RD32     123                 ; Top-7 FP8-E4M3 RD32 (8192 B/tile)
%define QT_I3G128_RD32      124                 ; DIAMOND v3 INT3 (g=128, 3200 B/tile, 3.125 bpw)
%define QT_I4G64_RD32       125                 ; DIAMOND v3 INT4 (g=64, 4352 B/tile, 4.250 bpw)

%define SL_ATTN_NORM        0
%define SL_POST_NORM        1
%define SL_FFN_GATE         2
%define SL_FFN_UP           3
%define SL_FFN_DOWN         4
%define SL_GDN_QKV          5
%define SL_GDN_GATE         6
%define SL_GDN_OUT          7
%define SL_GDN_ALPHA        8
%define SL_GDN_BETA         9
%define SL_GDN_CONV         10
%define SL_GDN_A            11
%define SL_GDN_DT           12
%define SL_GDN_NORM         13
%define SL_ATT_Q            5
%define SL_ATT_K            6
%define SL_ATT_V            7
%define SL_ATT_O            8
%define SL_ATT_QNORM        9
%define SL_ATT_KNORM        10

%define GSLOT_VA            0
%define GSLOT_QTYPE         8
%define GSLOT_SB            12
%define GSLOT_SIZE          16
%define GLAYER_STRIDE       256

; QMD slot stride: 256B QMD + 768B cbuf0 = 1024B (0x400)
%define QSLOT_STRIDE        0x400
%define QSLOT_CBUF_OFF      0x100
%define MAX_QMDS            6144                        ; 6.0 MiB BAR1 (safe for --decode-raw --dflash2 + split_k!)
%define QMD_ARENA_BYTES     (MAX_QMDS * QSLOT_STRIDE)   ; 4.0 MiB (prefill + B=1..8 decode + future DFlash2!)
%ifndef BN8_SK_MODE
%define BN8_SK_MODE         10                           ; 1=sk1, 2=sk2, 3=adaptive(512->8,<=6144->4,8704->2), 4=sk4, 5=aggr
%endif
%ifndef BN8_LM_GRID
%define BN8_LM_GRID         640                        ; LM-head CTAs (multiple of 80 SMs, partials in 10 MiB ACT_SK_OFF!)
%endif
%define PROG_ARENA_BYTES    0x300000                    ; 3 MiB SASS program buffer (Q18+Q19+Q20 headroom)

; Patch kinds
%define PT_GRID_X_B         1
%define PT_GRID_Y_B         2
%define PT_GRID_Y_CEIL64    3
%define PT_GRID_X_CEIL4     4
%define PT_GRID_Y_CEIL4     5
%define PT_GRID_X_SWIGLU    6
%define PT_GRID_X_CEIL128   7
%define PT_GRID_Y_CEIL16    8
%define PT_GRID_Y_FL32_MIN1 9
%define PT_GRID_Y_CEIL128   10
%define PT_GRID_Y_CEIL8     11
%define PT_GDN_BYPASS_TAIL  12
%define PT_GDN_BYPASS_WY    13
%define PT_GRID_Y_CEIL32     16 ; C3: grid_y = ceil(B / 32)
%define PT_FD_Q8_IDP4A       17 ; Q8_0_64 IDP4A 3-CTA/SM: gx=ceil(B/2), gz=sk, c0[0x198]=sk ({80,60,40,30})
%define PT_FD_Q8_RED         18 ; Q8_0_64 LSE reduce partner: gy=B, c0[0x180]=sk ({80,60,40,30})

; Per-GPU engine state struct (256 bytes per rank)
%define G_PROG_VA           0
%define G_QMD_VA            8       ; low-VA VRAM BAR1 WC (4.0 MiB, 4096 slots) for QMDs + cbuf0s
%define G_CTRL_VA           16      ; low-VA sysmem (64 KiB): pushbuf(+0), sem(+0x1000), tok_ids(+0x2000), out_pair(+0x3000), prof(+0x4000)
%define G_WF16_VA           24      ; 176 MiB VRAM reusable FP16 weight scratch (W_gate 85MiB + W_up 85MiB)
%define G_ACT_VA            32      ; 77 MiB VRAM activations slab (also Q11 raw staging)
%define G_ST_VA             40      ; 80 MiB VRAM conv_states + ssm_states (zeroed on reset!)
%define G_KV_VA             48      ; 144 MiB VRAM kv_k_cache + kv_v_cache
%define G_PEER_VA           56      ; 24 MiB PEER VRAM: sync(+0), step(+0x1000), part_0(+0x2000), part_1(+0xA02000)
%define G_ROPE_VA           64      ; 1 MiB VRAM: rope_cos(+0), rope_sin(+0x80000)
%define G_NQMD              72      ; u32 number of QMDs emitted
%define G_NPATCH            76      ; u32 number of dynamic batch patches
%define G_SEM_SEQ           80      ; u64 monotonic host semaphore counter
%define G_FIRST_QMD         88      ; u64 ptr to Prefill QMD 0 (k_embed)
%define G_LAST_QMD          96      ; u64 ptr to Prefill last QMD (k_argmax_p2)
%define G_B8_FIRST_QMD      104     ; u64 ptr to B=1..8 Decode QMD 0 (k_embed)
%define G_B8_LAST_QMD       112     ; u64 ptr to B=1..8 Decode last QMD (k_argmax_b8_reduce)
%define G_B8_NPATCH         120     ; u32 number of dynamic patches in B=1..8 graph
%define G_B8_NQMD           124     ; u32 number of QMDs in B=1..8 graph
%define G_CUR_GSTART        128     ; u32 starting QMD index of current graph being built
%define G_DF2_AUX_VA        136
%define G_SPEC_FIRST_QMD    144
%define G_SPEC_LAST_QMD     152
%define G_SPEC_NPATCH       160
%define G_SPEC_NQMD         164
%define G_DF2_ING_FIRST     168
%define G_DF2_ING_LAST      176
%define G_DF2_DRF_FIRST     184
%define G_DF2_DRF_LAST      192
%define G_DF2_FLS_FIRST     200
%define G_DF2_FLS_LAST      208
%define G_KV_Q8_VA          216     ; Q8_0_64 SoA KV cache slab (16 * max_seq * 1088 B)
%define G_L0_NORM_QMD       224     ; u64 ptr to Prefill L0 attn_norm QMD (post-embed splice entry)
%define G_B8_L0_NORM_QMD    232     ; u64 ptr to B<=8 L0 attn_norm QMD (post-embed splice entry)
%define G_STRIDE            256

%define DF2_RING_K_OFF      0x0000000
%define DF2_RING_V_OFF      0x0A00000
%define DF2_TAP_OFF         0x1400000
%define DF2_MECHD_OFF       0x2D00000
%define MECHD_LAYER_STRIDE  0x78000
%define MECHD_CONVH_OFF     0x00000
%define MECHD_KVPOST_OFF    0x37000
%define MECHD_GBLOG_OFF     0x77000
%define DF2_AUX_TOTAL_BYTES 0x4400000

%define DF2_ACT_BASE        0x1300000
%define DF2_TAP_QS_OFF      (DF2_ACT_BASE + 0x000000)
%define DF2_TAP_D_OFF       (DF2_ACT_BASE + 0x020000)
%define DF2_CTX_QS_OFF      (DF2_ACT_BASE + 0x030000)
%define DF2_CTX_D_OFF       (DF2_ACT_BASE + 0x040000)
%define DF2_CTX_5LKV_OFF    (DF2_ACT_BASE + 0x050000)
%define DF2_RES_F32_OFF     (DF2_ACT_BASE + 0x080000)
%define DF2_NORM_F32_OFF    (DF2_ACT_BASE + 0x0B0000)
%define DF2_NORM_QS_OFF     (DF2_ACT_BASE + 0x0E0000)
%define DF2_NORM_D_OFF      (DF2_ACT_BASE + 0x0F0000)
%define DF2_DYN_RAW_OFF     (DF2_ACT_BASE + 0x100000)
%define DF2_DYN_FIN_OFF     (DF2_ACT_BASE + 0x110000)
%define DF2_XPREP_QS_OFF    (DF2_ACT_BASE + 0x120000)
%define DF2_XPREP_D_OFF     (DF2_ACT_BASE + 0x130000)
%define DF2_QKV_F32_OFF     (DF2_ACT_BASE + 0x140000)
%define DF2_Q_BLK_F32_OFF   (DF2_ACT_BASE + 0x160000)
%define DF2_K_BLK_F16_OFF   (DF2_ACT_BASE + 0x170000)
%define DF2_V_BLK_F16_OFF   (DF2_ACT_BASE + 0x174000)
%define DF2_ATTN_QS_OFF     (DF2_ACT_BASE + 0x180000)
%define DF2_ATTN_D_OFF      (DF2_ACT_BASE + 0x188000)
%define DF2_GATE_F32_OFF    (DF2_ACT_BASE + 0x190000)
%define DF2_UP_F32_OFF      (DF2_ACT_BASE + 0x1E0000)
%define DF2_MLP_QS_OFF      (DF2_ACT_BASE + 0x230000)
%define DF2_MLP_D_OFF       (DF2_ACT_BASE + 0x250000)
%define DF2_H_PROJ_OFF      (DF2_ACT_BASE + 0x260000)
%define DF2_LOGITS_OFF      (DF2_ACT_BASE + 0x270000)

%define DF2_G_ATTN_NORM     0
%define DF2_G_FFN_NORM      1
%define DF2_G_QNORM         2
%define DF2_G_KNORM         3
%define DF2_G_ATTN_CBASE    4
%define DF2_G_FFN_CBASE     5
%define DF2_G_ATTN_CPROJ    6
%define DF2_G_FFN_CPROJ     7
%define DF2_G_QKV           8
%define DF2_G_O             9
%define DF2_G_GATE          10
%define DF2_G_UP            11
%define DF2_G_DOWN          12

; Offsets inside G_ACT_VA (80 MiB VRAM):
%define ACT_X_OFF           0x0000000   ; [512, 5120] f32 = 10,485,760 (0xA00000)
%define ACT_XF16_OFF        0x0A00000   ; [512, 8704] f16 =  8,912,896 (0x880000)
%define ACT_BUFA_OFF        0x1300000   ; [512, 8704] f32 = 17,825,792 (0x1100000)
%define ACT_BUFB_OFF        0x2400000   ; [512, 8704] f32 = 17,825,792 (0x1100000)
%define ACT_BUFC_OFF        0x3500000   ; [512, 3072] f32 =  6,291,456 (0x600000)
%define ACT_BUFY_OFF        0x3B00000   ; [512, 3072] f32 =  6,291,456 (0x600000)
%define ACT_SA_OFF          0x4100000   ; [512, 64]   f32 =    131,072 (0x20000)
%define ACT_SB_OFF          0x4120000   ; [512, 64]   f32 =    131,072 (0x20000)
%define ACT_XLAST_OFF       0x4140000   ; [5120]      f32 =     20,480 (0x5000)
%define ACT_LOGITS_OFF      0x4150000   ; [124160]    f32 =    496,640 (0x7A000)
%define ACT_AM_VAL_OFF      0x41D0000   ; [256]       f32 =      1,024
%define ACT_AM_IDX_OFF      0x41D1000   ; [256]       u32 =      1,024
%define ACT_STATE_OFF       0x41E0000   ; [64]        u32 =        256 (+0=start_pos, +16=B)
%define ACT_SK_OFF          0x4200000   ; [80, 256, 128] f32 = 10,485,760 (0xA00000)
%define ACT_TOTAL_BYTES     0x4D00000   ; 77 MiB (0 extra activation VRAM!)

; Offsets inside G_ST_VA (80 MiB VRAM, zeroed on reset!):
;   conv_states: 48 * 3 * 5120 * 4 = 2,949,120 (0x2D0000 -> pad to 0x300000)
;   ssm_states:  48 * 24 * 128 * 128 * 4 = 75,497,472 (0x4800000)
%define ST_CONV_OFF         0x0000000
%define ST_CONV_LAYER       (3 * 5120 * 4)          ; 61,440 bytes/GDN-layer
%define ST_SSM_OFF          0x0300000
%define ST_SSM_LAYER        (24 * 128 * 128 * 4)    ; 1,572,864 bytes/GDN-layer (0x180000)
%define ST_CONV1_OFF        0x4B00000               ; C3: free 5 MiB tail inside G_ST_VA (needs 0x2D0000, auto-zeroed!)
%define ST_TOTAL_BYTES      0x5000000               ; 80 MiB (5 * 16 MiB!)

; Offsets inside G_KV_VA (144 MiB VRAM):
;   kv_k_cache: 16 * 4096 * 2 * 256 * 2 = 67,108,864 (0x4000000)
;   kv_v_cache: 16 * 4096 * 2 * 256 * 2 = 67,108,864 (0x4000000)
%define KV_K_OFF            0x0000000
%define KV_V_OFF            0x4000000
%define KV_LAYER_BYTES      (MAX_SEQ * 2 * 256 * 2) ; 4,194,304 (0x400000)
%define KV_TOTAL_BYTES      0x8000000               ; 128 MiB

; Offsets inside G_PEER_VA (24 MiB PEER VRAM):
%define PEER_SYNC_OFF       0x0000000   ; 4 KB (u32 monotonic sync flag)
%define PEER_STEP_OFF       0x0001000   ; 4 KB (u32 local step counter)
%define PEER_PART0_OFF      0x0002000   ; [512, 5120] f32 = 0xA00000
%define PEER_PART1_OFF      0x0A02000   ; [512, 5120] f32 = 0xA00000
%define PEER_DF2_SYNC_OFF     0x1402000
%define PEER_DF2_SEL_SYNC_OFF 0x1403000
%define PEER_DF2_SEL_STEP_OFF 0x1404000
%define PEER_DF2_PART0_OFF    0x1410000
%define PEER_DF2_PART1_OFF    0x1440000
%define PEER_DF2_T16_VAL_OFF  0x1470000
%define PEER_DF2_T16_ID_OFF   0x1474000
%define Q19_LM_GRID                 240         ; MUST be <= 256 (2*256*16=8192 SMEM cap in top16_merge); 240 = exact 3.0 CTAs/SM balanced!
%define Q19_LM_VER_GRID             320         ; 4 CTAs/SM x 80 SMs = 1.0 wave @ 96KB SMEM for Verify!
%define PEER_DF2_Q19_T16_VAL_OFF    0x1480000   ; [7, 240*16] f32 = 107,520 B (0x20000 slot; < 0x1600000 PEER_XF16_0_OFF!)
%define PEER_DF2_Q19_T16_ID_OFF     0x14A0000   ; [7, 240*16] u32 = 107,520 B (0x20000 slot)
%define PEER_DF2_Q19_SUCC_EMB_OFF   0x14C0000   ; [7, 16, 256] f32 = 114,688 B (0x20000 slot; ends 0x14E0000 < 0x1600000!)
; Q18 Pillar P2 Stage 2 (Design E-Hybrid Option B): +11 MiB symmetric NVLink slab!
%define PEER_XF16_0_OFF       0x1600000 ; [512, 5120] f16 = 5,242,880 B (0x500000) AR #2 ping-pong buf 0
%define PEER_XF16_1_OFF       0x1B00000 ; [512, 5120] f16 = 5,242,880 B (0x500000) AR #1 ping-pong buf 1
%define PEER_XLAST_F32_OFF    0x2000000 ; [5120] f32      =    20,480 B (0x005000) L63 authoritative X[B-1]
%define PEER_CETRIG_OFF       0x2008000 ; 4 KiB: u32 monotonic local QMD RELEASE1 RED_ADD 1 trigger
%define PEER_AGFLAG_OFF       0x2009000 ; 4 KiB: u32 monotonic peer NVC3B5 IADD 1 AllGather-done flag
%define PEER_TOTAL_BYTES      0x2100000 ; 33 MiB (+11 MiB/GPU)

; Local-only scratch slab for --single-card (TP=1, B<=256, NO GPU_ALLOC_PEER): 14 MiB total!
%define TP1_MAX_PP_CHUNK      256
%define TP1_XNORM_OFF         0x0000000 ; [256, 5120] f16 = 0x280000 (2.5 MiB read-only X_norm)
%define TP1_PART0_OFF         0x0300000 ; [256, 5120] f32 = 0x500000 (5.0 MiB half-0 partial / top16_a)
%define TP1_PART1_OFF         0x0800000 ; [256, 5120] f32 = 0x500000 (5.0 MiB half-1 partial / top16_b)
%define TP1_GDN_SYNC1_OFF     0x0D00000 ; 16 KiB half-1 monotonic GDN decode sync flags
%define TP1_DF2_MAP0_OFF      0x0D04000 ; 256 B static Df2CtxTokDesc[8] (src_tap_row = 2*t)
%define TP1_DF2_MAP1_OFF      0x0D05000 ; 256 B static Df2CtxTokDesc[8] (src_tap_row = 2*t + 1)
%define TP1_DF2_SUCC_EMB_OFF  0x0D10000 ; 112 KiB [7, 16, 256] f32 gathered successor embeddings
%define TP1_DF2_T16A_VAL_OFF  0x0D30000 ; 128 KiB [7, 3840] f32 half-0 draft top-16 values
%define TP1_DF2_T16A_ID_OFF   0x0D50000 ; 128 KiB [7, 3840] u32 half-0 draft top-16 IDs
%define TP1_DF2_T16B_VAL_OFF  0x0D70000 ; 128 KiB [7, 3840] f32 half-1 draft top-16 values
%define TP1_DF2_T16B_ID_OFF   0x0D90000 ; 128 KiB [7, 3840] u32 half-1 draft top-16 IDs (ends 0xDB0000)
%define TP1_GDN_DESC_B8_OFF   0x0DB0000 ; 12 KiB [48, 2, 16] u64 dual GDN descriptors (B<=8 normal)
%define TP1_GDN_DESC_SPEC_OFF 0x0DB4000 ; 12 KiB [48, 2, 16] u64 dual GDN descriptors (Mech-D verify)
%define TP1_SCRATCH_BYTES     0x0E00000 ; 14 MiB pure local VRAM (vs 33 MiB peer slab; +0 B delta!)
%define TP1_DUAL_ACT_STRIDE   0x0100000 ; 1 MiB disjoint half-1 offset in B<=8 ACT_BUF{A,B,C,Y,XF16}
%define TP1_DF2_MECHD1_OFF    0x1400000 ; Half-1 48L Mech-D rollback after 20 MiB 5L KV ring (0..0x1400000)
%define TP1_DF2_AUX1_BYTES    0x2C00000 ; 44 MiB (20 MiB 5L KV ring + 22.5 MiB Mech-D, 2 MiB aligned; -24 MiB!)

; Offsets inside G_CTRL_VA (64 KiB low-VA sysmem):
%define CTRL_PB_OFF           0x0000
%define CTRL_PB_B8_OFF        0x0080
%define CTRL_PB_SPEC_OFF      0x0100
%define CTRL_PB_DF2_ING_OFF   0x0180
%define CTRL_PB_DF2_DRF_OFF   0x0200
%define CTRL_PB_DF2_FLS_OFF   0x0280
%define CTRL_PB_VIS_PF_OFF    0x0380
%define CTRL_PB_VIS_B8_OFF    0x0400
%define CTRL_PB_DF2_MS_OFF    0x0600    ; 32 B static compute PB for batched multi-slot DFlash2 draft
%define CTRL_PB_T20_OFF       0x0880
%define CTRL_PB_PR7_BENCH_OFF 0x0900
%define CTRL_PB_DLSA_REBUILD_OFF 0x0980
%define CTRL_PB_SSW_OFF       0x0A00    ; 48 B compute PB for shader I$/SKED cache inv (spec_sass_swap)
%define CTRL_PB_MG_OFF        0x0A80    ; 40 B compute PB for GPU 0/1 L1D inv (spec_sass_mindgit)
%define CTRL_SEM_OFF          0x1000
%define CTRL_TOKS_OFF         0x2000
%define CTRL_OUT_OFF          0x3000
%define CTRL_OUT_TP1_OFF      0x3100    ; [8] {f32 val, u32 id} = 64 B half-1 argmax output (TP=1)
%define CTRL_PROF_OFF         0x4000
%define CTRL_DF2_STATE_OFF    0x5000    ; 256 B contiguous host mirror of ACT_STATE_OFF
%define CTRL_DF2_RCOS_CTX_OFF 0x5100    ; 2 KB [8, 64] cos (ctx)
%define CTRL_DF2_RSIN_CTX_OFF 0x5900    ; 2 KB [8, 64] sin (ctx)
%define CTRL_DF2_RCOS_BLK_OFF 0x6100    ; 2 KB [8, 64] cos (blk)
%define CTRL_DF2_RSIN_BLK_OFF 0x6900    ; 2 KB [8, 64] sin (blk)  (0x5000..0x7100 = 0x2100 B!)
%define CTRL_DF2_VERIFY_OFF   0x7200    ; 64 B verify_ids[0..7] from selector walk
%define CTRL_DF2_TOKS_OFF     0x7300    ; 64 B [anchor, 248070 x 7] for QMD 5 k_embed
%define CTRL_T20_VAL_OFF      0x9000    ; [8, 20] f32 = 640 B merged target Top-20 logits
%define CTRL_T20_ID_OFF       0x9400    ; [8, 20] u32 = 640 B merged target Top-20 canonical IDs
%define CTRL_DF2_T16_VAL_OFF  0x9800    ; [7, 16] f32 = 448 B DFlash2 draft Top-16 logits
%define CTRL_DF2_T16_ID_OFF   0x9C00    ; [7, 16] u32 = 448 B DFlash2 draft Top-16 canonical IDs
%define CTRL_DF2_FAR_ROPE_OFF 0xA000    ; [2, 64] f32 = 512 B Far-KV base RoPE cos/sin(p0-2048)
%define CTRL_NVL_ABORT_OFF    0xA400    ; u32 host-mapped NVLink spin-wait watchdog abort word (0=ok, 1=host, 2=timeout)
%define CTRL_DF2_SUPP_ROWS_TP1_OFF 0xA800 ; [512] u32 half-1 FR-Spec supplement local rows on GPU 0 (TP=1, 2 KiB)
%define DIA_I8G64_V2_C0       0x2e8     ; uniform cbuf0 u32 diamond-vfp6-v2 flag (0=v1 0x6400, 1=v2 0x4800)
%define NVL_WD_ABORT_C0       0x2f0     ; uniform cbuf0 u64 abort_va trailer slot
%define NVL_WD_TIMEOUT_C0     0x2f8     ; uniform cbuf0 u32 timeout_us override slot (0=default ~2.5s)

; VRAM mirrors inside G_ACT_VA free gap (0x41E0000..0x4200000 = 128 KiB -> 900 GB/s HBM2 + L2!)
%define ACT_DF2_RCOS_CTX_OFF  0x41E0100
%define ACT_DF2_RSIN_CTX_OFF  0x41E0900
%define ACT_DF2_RCOS_BLK_OFF  0x41E1100
%define ACT_DF2_RSIN_BLK_OFF  0x41E1900
%define ACT_DF2_DUMMY_ST_OFF  0x41E4000
%define ACT_SK_CTR_OFF        0x41F0000         ; [80] u32 = 320 B P1-4 self-resetting HSK counters
%define ACT_Q23_GDN_SYNC_OFF  0x41F1000         ; 10 KiB Q23 monotonic L2 sync flags + ab/rms partials (+0 MiB VRAM)
%define ACT_BSLOT_OFF         0x41F4000         ; 1 KiB BSlotTable[16] (disjoint from ACT_Q23_GDN_SYNC_OFF!)

section .rodata
align 8
d_rope_theta:   dq 10000000.0           ; 1e7
d_neg_2_64:     dq -0.03125             ; -2.0 / 64.0
d_neg_2_128:    dq -0.015625            ; -2.0 / 128.0

msg_eng_ok:     db "[OK] Dual-V100 TP=2 Qwen3.8-27B engine initialized (QMDs/GPU=", 0
msg_eng_tp1_ok1: db "[OK] Single-V100 TP=1 (GPU ", 0
msg_eng_tp1_ok2: db ") Qwen3.8-27B engine initialized (QMDs=", 0
msg_tp1_hint:   db "[INFO] Only 1 GPU detected; pass --single-card [--gpu 0] for single-GPU TP=1 mode.", 10, 0
msg_eng_b8:     db ", B8=", 0
msg_eng_df2:    db ", DF2=", 0
msg_eng_end:    db ")", 10, 0
msg_tout0:      db "[ERR] GPU 0 semaphore timeout!", 10, 0
msg_tout1:      db "[ERR] GPU 1 semaphore timeout!", 10, 0
msg_tout_ce0:   db "[ERR] GPU 0 Async CE semaphore timeout!", 10, 0
msg_tout_ce1:   db "[ERR] GPU 1 Async CE semaphore timeout!", 10, 0
msg_prog_ovf:   db "[ERR] SASS program buffer overflow (>3 MiB PROG_ARENA_BYTES)!", 10, 0

%ifdef PROFILE_QMD
msg_prof_hdr:   db "=== GPU 0 Hardware QMD Profile (us, scaled to 64 layers) ===", 10, 0
msg_prof_us:    db " us", 10, 0
msg_p_01:       db "    1x L0_rmsnorm:    ", 0
msg_p_sp4:      db "    ", 0
msg_p_sp3:      db "   ", 0
msg_p_sp2:      db "  ", 0
msg_p_sp1:      db " ", 0
msg_p_02:       db "x gdn_qkv_dq:    ", 0
msg_p_03:       db "   48x gdn_qkv_gemm:  ", 0
msg_p_03_f:     db "   48x gdn_qkv_gate:  ", 0
msg_p_04:       db "x gdn_gate_dq:   ", 0
msg_p_05:       db "   48x gdn_gate_gemm: ", 0
msg_p_06:       db "   48x gdn_ab_fused:  ", 0
msg_p_07:       db "   48x gdn_conv+l2:   ", 0
msg_p_08:       db "   48x gdn_wy_prep:   ", 0
msg_p_09:       db "   48x gdn_wy_recur:  ", 0
msg_p_10:       db "   48x gdn_wy_tail:   ", 0
msg_p_11:       db "   48x gdn_norm_gate: ", 0
msg_p_12:       db "x gdn_out_dq:    ", 0
msg_p_13:       db "   48x gdn_out_gemm:  ", 0
msg_p_14:       db "  128x nvlink_ar:     ", 0
msg_p_15:       db "x ffn_gu_dq:     ", 0
msg_p_16:       db "   64x ffn_gu_dual:   ", 0
msg_p_17:       db "   64x ffn_swiglu:    ", 0
msg_p_18:       db "x ffn_down_dq:   ", 0
msg_p_19:       db "   64x ffn_down_gemm: ", 0
msg_p_20:       db "x att_q_dq:      ", 0
msg_p_21:       db "   16x att_q_gemm:    ", 0
msg_p_21_f:     db "   16x att_qkv_fuse:  ", 0
msg_p_22:       db "   16x att_kv_dq+gm:  ", 0
msg_p_22_dq:    db "x att_kv_dq:     ", 0
msg_p_23:       db "   16x att_qkr_kv:    ", 0
msg_p_24:       db "   16x att_core_256:  ", 0
msg_p_25:       db "x att_o_dq:      ", 0
msg_p_26:       db "   16x att_o_gemm:    ", 0
msg_p_27:       db "    1x total_64L:     ", 0
msg_p_28:       db "    1x lm_head+am:    ", 0
msg_prof_b8hdr: db "=== GPU 0 Hardware QMD Profile [B<=8 BN=8 HMMA] (us, scaled to 64L) ===", 10, 0
msg_pb8_ab:     db "   48x gdn_ab_b8:     ", 0
msg_pb8_d128:   db "   48x gdn_delta128:  ", 0
msg_pb8_ar:     db "  128x nvlink_ar_b8:  ", 0
msg_pb8_fg:     db "   64x ffn_gate_bn8:  ", 0
msg_pb8_fu:     db "   64x ffn_up_bn8:    ", 0
msg_prof_sphdr: db "=== GPU 0 Hardware QMD Profile [DFlash2 Verify B<=8] (us, scaled to 64L) ===", 10, 0
msg_prof_dfhdr: db "=== GPU 0 Hardware QMD Profile [DFlash2 Draft 5L B=8] (us, last draft) ===", 10, 0
msg_pdf_p2a:    db "    1x phase2a_ing:   ", 0
msg_pdf_emb:    db "    1x embed+L0_nrm:  ", 0
msg_pdf_acv:    db "    5x attn_conv:     ", 0
msg_pdf_qkv:    db "    5x qkv+qk_rope:   ", 0
msg_pdf_swa:    db "    5x swa_attn_b8:   ", 0
msg_pdf_op:     db "    5x o_proj+AR1:    ", 0
msg_pdf_fcv:    db "    5x ffn_conv:      ", 0
msg_pdf_fgu:    db "    5x ffn_gu+swiglu: ", 0
msg_pdf_fdn:    db "    5x ffn_down+AR2:  ", 0
msg_pdf_5l:     db "    1x total_5L:      ", 0
msg_pdf_sh:     db "    1x sel_hidden:    ", 0
msg_pdf_lm:     db "    1x lm_head_B7:    ", 0
msg_pdf_t16:    db "    1x top16_ext:     ", 0
msg_pdf_bar:    db "    1x nv_barrier:    ", 0
msg_pdf_swk:    db "    1x sel_walk:      ", 0
msg_pdf_tot:    db "    1x total_draft:   ", 0
%endif

section .bss
alignb 64
g_dev:          resb (2 * G_STRIDE)
g_zero_stage:   resq 1                  ; 16 MiB zeroed sysmem for fast state reset & rope upload
g_patch_arr:    resb (2 * 2048 * 16)    ; 2 ranks x 2048 patches x {u64 qmd_ptr, u32 kind, u32 pad}
g_inv_freq:     resq 32                 ; double inv_freq[32]
g_last_patched_B: resd 1                ; Q10c: cached B for BAR1 QMD grid/bypass patch skip
g_b8_patch_arr: resb (2 * 2048 * 16)    ; B=1..8 decode graph dynamic patches
g_last_b8_patched_B: resd 1             ; cached B for B=1..8 BAR1 grid patch skip
g_building_b8:  resd 1                  ; 0=building prefill graph, 1=building B=1..8 decode graph
g_lmh_t20_patched: resd 1
g_t20_last_B:   resd 1
g_no_b1_qmd_trim:    resd 1             ; 1 = --no-b1-qmd-trim (keep unfused QK-norm/KV-write, L63 AR2+norm, GPU remap)
g_b8_perm_lut_ready: resd 1             ; 1 = g_b8_perm_host_lut populated from st_perm_host_ptr
g_b8_host_remap_active: resd 1          ; 1 = B<=8/SPEC graphs skip k_frspec_remap_top16_sm70 (CPU remaps via LUT)
g_t20_host_remap_active: resd 1         ; 1 = t20_graph skips k_frspec_remap_top16_sm70 (CPU remaps [B*20] via LUT)
alignb 64
g_b8_perm_host_lut: resd VOCAB_SIZE     ; resident host mirror of GPU-layout st_gpu_perm_lut (993,280 B)
alignb 8
g_pf_lmh_qmd:   resq 2
g_b8_lmh_qmd:   resq 2
g_spec_lmh_qmd: resq 2
g_kv_fp4_va:    resq 2
g_kv_v_center_va: resq 2                ; separate from g_dev (preserves G_STRIDE = 256!)
g_tp1_mode:       resd 1                ; 0 = Dual-V100 TP=2 (default), 1 = Single-GPU TP=1
g_n_ranks:        resd 1                ; 2 (default) or 1 (--single-card)
g_gpu_index:      resd 1                ; 0-based device index for --single-card --gpu N (0..15)
g_tp1_needs_wf16_dq: resd 1             ; 0 = all layers fused HMMA.884 (1 MiB WF16), 1 = 176 MiB
g_tp1_scratch_va: resq 1                ; 14 MiB pure-local TP=1 scratch slab (no peer mapping)
g_tp1_st_va:      resq 1                ; 80 MiB half-1 GDN conv+ssm recurrent state on GPU 0
g_tp1_kv_va:      resq 1                ; 128 MiB half-1 FP16 KV on GPU 0 (0 if Q8/FP4 active)
g_tp1_kv_q8_va:   resq 1                ; half-1 Q8/K8V4 KV on GPU 0 (0 if FP16/FP4 active)
g_tp1_df2_aux_va: resq 1                ; 44 MiB half-1 DFlash2 5L KV ring + Mech-D on GPU 0
g_tp1_df2_ing_g0_qmd: resq 1            ; Graph 3 half-0 tap gather QMD (patched in ingest)
g_tp1_df2_ing_g1_qmd: resq 1            ; Graph 3 half-1 tap gather QMD (patched in ingest)
g_t20_first_qmd: resq 1
g_t20_remap_qmd: resq 1
g_t20_last_qmd:  resq 1
g_rope_fp64_qmds: resq 6                ; [rank*3 + mode(0=pf,1=b8,2=spec)] k_rope64_mod_fp64 QMD ptrs
g_conv_parity:  resd 1                  ; C3: 0/1 ping-pong conv_st parity (reset to 0 in q38_engine_reset!)
g_call_seq:     resd 1                  ; C6: monotonic forward call index (NEVER reset in q38_engine_reset!)
; Q18 Pillar P2 Stage 2 (Design E-Hybrid Option B: SP-TP + Dedicated Async CE)
%define SP_AR_META_SIZE     48          ; {u64 qmd(+0), u64 peer_xf16(+8), u64 sp_tap_va(+16), u64 nonsp_tap_va(+24), u32 sp_tap_mode(+32), u32 nonsp_tap_mode(+36), u32 base_dw4(+40), u32 nonsp_is_b8(+44)}
%define SP_CONS_META_SIZE   24          ; {u64 qmd(+0), u64 peer_xf16(+8), u32 ag_off(+16), u32 pad(+20)}
alignb 64
g_sp_ar_meta:   resb (2 * 128 * SP_AR_META_SIZE)
g_sp_ar_cnt:    resd 2
alignb 64
g_sp_cons_meta: resb (2 * 192 * SP_CONS_META_SIZE)
g_sp_cons_cnt:  resd 2
g_l63_ar2_qmd:  resq 2
g_pf_skip_tail: resd 1                  ; 1 = skip prefill tail lm_head on next B>8 call (auto-cleared!)
g_pf_tail_skipped: resd 1               ; 0 = tail linked in VRAM, 1 = detached (g_l63_ar2_qmd fires REL0)
g_pf_l63_snap_ok: resd 1                ; 2 = both ranks' g_l63_ar2_qmd orig DW4/REL0 snapshotted
g_pf_l63_orig_dw4: resd 2               ; saved DW4 (incl. DEP_LINK & optional mark_prof(27) REL0_EN)
g_pf_l63_orig_rel0_lo: resd 2           ; saved DW23 RELEASE0_ADDRESS_LOWER
g_pf_l63_orig_rel0_hi: resd 2           ; saved DW24 RELEASE0_ADDRESS_UPPER | STRUCT_SIZE
g_pf_l63_orig_rel0_pay: resd 2          ; saved DW25 RELEASE0_PAYLOAD
g_l33_ar2_qmd:  resq 2
g_ce_call_seq:  resd 1                  ; monotonic SP-TP call counter (NEVER reset in q38_engine_reset!)
g_last_ce_B:    resd 1                  ; last B patched into rank-1 Async CE LINE_LENGTH_IN
g_last_sp_active: resd 1                ; cached SP-TP state (-1=uninit, 0=off, 1=on)
g_ce_pb_dwords: resd 2                  ; static Async CE pushbuffer dword count per rank
alignb 64
g_ce_acq_ptrs:  resq (2 * 128)          ; sysmem ptrs to SEM_PAYLOAD_LO for slots 0..126
g_ce_len_ptrs:  resq (2 * 128)          ; sysmem ptrs to LINE_LENGTH_IN for slots 0..126
g_ce_rel64_ptr: resq 2                  ; sysmem ptr to final rel64_host payload lo32 (+4 = hi32)
g_cur_state_va: resq 1
g_df2_inv_freq: resq 64
g_spec_patch_arr: resb (2 * 2048 * 16)
g_last_spec_patched_B: resd 1
g_df2_call_seq: resd 1
g_df2_prev_a:   resd 1
g_df2_log_slot: resd 1
g_df2_n_ctx:    resd 1
g_df2_ctx_pos0: resd 1
g_df2_ctx_len:  resd 1
g_df2_anchor_tok: resd 1
g_df2_steps:    resq 1
g_df2_acc_total: resq 1
g_df2_draft_ns: resq 1
g_df2_verify_ns: resq 1
%ifdef DUMP_DF2_TAPS
g_tap_dump_va:  resq 1                  ; 160 MiB sysmem [512, 15, 5120] f32 tap dump buffer
%endif
%ifdef PROFILE_QMD
g_prof_idx:     resd 1                  ; next timestamp slot on GPU 0
g_prof_marks:   resd 64                 ; recorded timestamp slot indices
g_prof_orig_8:  resd 1                  ; saved L0 delta128 mark slot
g_prof_orig_28: resd 1                  ; saved L0 wy_prep mark slot
g_prof_orig_29: resd 1                  ; saved L0 wy_recur mark slot
g_prof_dq_cnt:  resd 8                  ; exact runtime dequant QMD counts per bucket 0..7
g_prof_dq_s:    resd 8                  ; start ts slot index for first runtime dequant in bucket
g_prof_dq_e:    resd 8                  ; end ts slot index for first runtime dequant in bucket
g_prof_tmp_dq:  resq 1                  ; last runtime DQ QMD ptr for fused GDN/ATT QKV
g_last_run_was_b8: resd 1               ; 1 if last q38_forward_batch used B=1..8 graph
g_prof_b8_marks: resd 64                ; timestamp slot indices for B=1..8 graph
g_prof_spec_marks: resd 64              ; timestamp slot indices for DFlash2 spec verify graph
g_prof_df2_marks: resd 32               ; timestamp slot indices for DFlash2 draft graph
g_prof_df2_valid: resd 1                ; 1 if df2_draft_graph executed at least once
alignb 8
g_prof_spec_end_ts: resq 1
g_prof_df2_end_ts: resq 1
%endif

section .text

; ----------------------------------------------------------------------------
; Helper: get_dq_koff(edi = qtype) -> rax = byte offset of k_dq_* from sass_kernels_start
; ----------------------------------------------------------------------------
get_dq_koff:
    lea     rcx, [rel sass_kernels_start]
    cmp     edi, QT_Q5_K
    je      .q5k
    cmp     edi, QT_Q4_K
    je      .q4k
    cmp     edi, QT_Q6_K
    je      .q6k
    cmp     edi, QT_Q8_0
    je      .q80
    cmp     edi, QT_IQ4_XS
    je      .iq4xs
    cmp     edi, QT_Q5K_CP
    je      .q5k_cp
    cmp     edi, QT_Q6K_CP
    je      .q6k_cp
    cmp     edi, QT_Q4K_CP
    je      .q4k_cp
    cmp     edi, QT_IQ4_CP
    je      .iq4_cp
    cmp     edi, QT_Q8_0_CP
    je      .q80_cp
    cmp     edi, QT_VFP6_RD32
    je      .vfp6_rd32
    cmp     edi, QT_I8G64_RD32
    je      .i8g64_rd32
    cmp     edi, QT_I3G128_RD32
    je      .i3g128_rd32
    ; QT_IQ4_NL
    lea     rax, [rel k_dq_iq4_nl_f16]
    sub     rax, rcx
    ret
.iq4_cp: lea rax, [rel k_dq_iq4_rd32_f16_sm70]
        sub rax, rcx
        ret
.q5k:   lea rax, [rel k_dq_q5_k_f16]
        sub rax, rcx
        ret
.q4k:   lea rax, [rel k_dq_q4_k_f16]
        sub rax, rcx
        ret
.q6k:   lea rax, [rel k_dq_q6_k_f16]
        sub rax, rcx
        ret
.q80:   lea rax, [rel k_dq_q8_0_f16]
        sub rax, rcx
        ret
.iq4xs: lea rax, [rel k_dq_iq4_xs_f16]
        sub rax, rcx
        ret
.q5k_cp: lea rax, [rel k_dq_q5k_rd32_f16_sm70]
        sub rax, rcx
        ret
.q6k_cp: lea rax, [rel k_dq_q6k_rd32_f16_sm70]
        sub rax, rcx
        ret
.q4k_cp: lea rax, [rel k_dq_q4k_rd32_f16_sm70]
        sub rax, rcx
        ret
.q80_cp: lea rax, [rel k_dq_q8_0_rd32_f16_sm70]
        sub rax, rcx
        ret
.vfp6_rd32: lea rax, [rel k_dq_vfp6_f16_sm70]
        sub rax, rcx
        ret
.i8g64_rd32: lea rax, [rel k_dq_i8g64_f16_sm70]
        sub rax, rcx
        ret
.i3g128_rd32: lea rax, [rel k_dq_i3g128_f16_sm70]
        sub rax, rcx
        ret

; Helper: emit_dq_slot_qmd(rbx=slot_ptr, rdi=dst_f16_va, esi=M_loc, edx=K_loc) -> rax=qmd, rdx=cbuf0
; Handles BOTH 1D legacy/Q21 DQ AND 2D CP4 DQ (QT_IQ4_CP; extensible to all CP4)!
emit_dq_slot_qmd:
    push    r13
    push    r14
    push    r15
    mov     r13, rdi                            ; dst_f16_va
    mov     r14d, esi                           ; M_loc
    mov     r15d, edx                           ; K_loc
    mov     edi, [rbx + GSLOT_QTYPE]
    call    get_dq_koff
    lea     rsi, [rel sass_kernels_start]
    add     rsi, rax
    mov     eax, [rbx + GSLOT_QTYPE]
    cmp     eax, QT_IQ4_CP
    jb      .edq_1d
    cmp     eax, QT_Q8_0_CP
    jbe     .edq_cp4
    cmp     eax, QT_VFP6_RD32
    je      .edq_dia
    cmp     eax, QT_I8G64_RD32
    je      .edq_dia
    cmp     eax, QT_I3G128_RD32
    je      .edq_dia
.edq_1d:
    mov     edx, [rbx + GSLOT_SB]
    add     edx, 3
    shr     edx, 2
    mov     ecx, 1
    push    qword 0x400
    mov     r8d, 128
    mov     r9d, 48
    call    emit_qmd
    add     rsp, 8
    mov     [rdx + 0x160], r13
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     ecx, [rbx + GSLOT_SB]
    mov     [rdx + 0x170], ecx
    jmp     .edq_ret
.edq_cp4:
    mov     edx, r15d
    shr     edx, 8                              ; grid_x = n_sb = K_loc / 256 (contiguous HBM2!)
    mov     ecx, r14d
    shr     ecx, 5                              ; grid_y = M_loc / 32
    push    qword 0x4000
    mov     r8d, 256
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    mov     [rdx + 0x160], r13
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     ecx, r15d
    shr     ecx, 8                              ; n_sb
    mov     [rdx + 0x170], ecx
    mov     ecx, r14d
    shr     ecx, 5                              ; M_loc / 32
    mov     [rdx + 0x174], ecx
    jmp     .edq_ret
.edq_dia:
    ; DIAMOND k_dq_vfp6_f16_sm70 / k_dq_i8g64_f16_sm70: grid = (M_loc/32, n_sb, 1)!
    mov     edx, r14d
    shr     edx, 5                              ; grid_x = bm = M_loc / 32
    mov     ecx, r15d
    shr     ecx, 8                              ; grid_y = sb = n_sb = K_loc / 256
    push    qword 0x4000
    mov     r8d, 256
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    mov     [rdx + 0x160], r13
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     ecx, r15d
    shr     ecx, 8                              ; n_sb
    mov     [rdx + 0x170], ecx
    mov     ecx, r14d
    shr     ecx, 5                              ; M_tiles
    mov     [rdx + 0x174], ecx
.edq_ret:
    pop     r15
    pop     r14
    pop     r13
    ret

; ----------------------------------------------------------------------------
; Helper: emit_qmd(r12 = dev_ptr, rsi = kern_sym, edx = grid_x, ecx = grid_y,
;                  r8d = block_x, r9d = regs, [rsp+8] = smem)
; Returns rax = qmd_ptr, rdx = cbuf0_ptr! Automatically chains prev QMD -> this QMD!
; ----------------------------------------------------------------------------
emit_qmd:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    ; Stack now: [rsp+40]=retaddr, [rsp+48]=smem
    mov     r13d, edx                           ; grid_x
    mov     r14d, ecx                           ; grid_y
    mov     r15d, r8d                           ; block_x
    mov     ebp, r9d                            ; regs

    ; Allocate QMD slot (g_building_b8 >= 6 uses isolated g_loop_qmd_va!)
    mov     ecx, [rel g_building_b8]
    cmp     ecx, 6
    jae     .eq_loop_alloc
    mov     eax, [r12 + G_NQMD]
    mov     ebx, eax
    inc     dword [r12 + G_NQMD]
    shl     rbx, 10                             ; * 0x400
    add     rbx, [r12 + G_QMD_VA]               ; rbx = qmd_ptr
    cmp     eax, [r12 + G_CUR_GSTART]
    je      .eq_is_first
    push    rcx
    lea     rcx, [rbx - QSLOT_STRIDE]
    mov     rax, rbx
    shr     rax, 8
    mov     [rcx + QMD_DEP0_PTR_OFF], eax
    or      dword [rcx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
    pop     rcx
    jmp     .eq_upd_last
.eq_loop_alloc:
    lea     rax, [rel g_dev]
    cmp     r12, rax
    sete    al
    xor     al, 1
    movzx   r10d, al                            ; r10 = rank (0 or 1)
    mov     eax, [g_loop_nqmd + r10*4]
    mov     ebx, eax
    inc     dword [g_loop_nqmd + r10*4]
    shl     rbx, 10
    add     rbx, [g_loop_qmd_va + r10*8]
    cmp     eax, [g_loop_cur_gstart + r10*4]
    je      .eq_lp_first
    push    rcx
    lea     rcx, [rbx - QSLOT_STRIDE]
    mov     rax, rbx
    shr     rax, 8
    mov     [rcx + QMD_DEP0_PTR_OFF], eax
    or      dword [rcx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
    pop     rcx
    jmp     .eq_lp_last
.eq_lp_first:
    cmp     ecx, 6
    je      .eq_f6
    cmp     ecx, 7
    je      .eq_f7
    cmp     ecx, 8
    je      .eq_f8
    mov     [g_loop_bench_first + r10*8], rbx
    jmp     .eq_lp_last
.eq_f6: mov [g_loop_main_first + r10*8], rbx
    jmp .eq_lp_last
.eq_f7: mov [g_loop_spec_first + r10*8], rbx
    jmp .eq_lp_last
.eq_f8: mov [g_loop_commit_first + r10*8], rbx
.eq_lp_last:
    cmp     ecx, 6
    je      .eq_l6
    cmp     ecx, 7
    je      .eq_l7
    cmp     ecx, 8
    je      .eq_l8
    mov     [g_loop_bench_last + r10*8], rbx
    jmp     .eq_chained
.eq_l6: mov [g_loop_main_last + r10*8], rbx
    jmp .eq_chained
.eq_l7: mov [g_loop_spec_last + r10*8], rbx
    jmp .eq_chained
.eq_l8: mov [g_loop_commit_last + r10*8], rbx
    jmp .eq_chained
.eq_is_first:
    cmp     ecx, 0
    je      .eq_f0
    cmp     ecx, 1
    je      .eq_f1
    cmp     ecx, 2
    je      .eq_f2
    cmp     ecx, 3
    je      .eq_f3
    cmp     ecx, 4
    je      .eq_f4
    mov     [r12 + G_DF2_FLS_FIRST], rbx
    jmp     .eq_upd_last
.eq_f0: mov [r12 + G_FIRST_QMD], rbx
    jmp .eq_upd_last
.eq_f1: mov [r12 + G_B8_FIRST_QMD], rbx
    jmp .eq_upd_last
.eq_f2: mov [r12 + G_SPEC_FIRST_QMD], rbx
    jmp .eq_upd_last
.eq_f3: mov [r12 + G_DF2_ING_FIRST], rbx
    jmp .eq_upd_last
.eq_f4: mov [r12 + G_DF2_DRF_FIRST], rbx
.eq_upd_last:
    cmp     ecx, 0
    je      .eq_l0
    cmp     ecx, 1
    je      .eq_l1
    cmp     ecx, 2
    je      .eq_l2
    cmp     ecx, 3
    je      .eq_l3
    cmp     ecx, 4
    je      .eq_l4
    mov     [r12 + G_DF2_FLS_LAST], rbx
    jmp     .eq_chained
.eq_l0: mov [r12 + G_LAST_QMD], rbx
    jmp .eq_chained
.eq_l1: inc dword [r12 + G_B8_NQMD]
    mov [r12 + G_B8_LAST_QMD], rbx
    jmp .eq_chained
.eq_l2: inc dword [r12 + G_SPEC_NQMD]
    mov [r12 + G_SPEC_LAST_QMD], rbx
    jmp .eq_chained
.eq_l3: mov [r12 + G_DF2_ING_LAST], rbx
    jmp .eq_chained
.eq_l4: mov [r12 + G_DF2_DRF_LAST], rbx
.eq_chained:

    ; Compute prog_va = dev.prog_va + (kern_sym - sass_kernels_start)
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]

    mov     rdi, rbx                            ; qmd_ptr
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]         ; cbuf0_ptr
    mov     r8d, ebp                            ; regs
    mov     r9d, [rsp + 48]                     ; smem
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)                   ; 64KB SMEM / 64KB L1 on Volta!
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     [rbx + 12*4], r13d                  ; grid_x
    mov     [rbx + 13*4], r14d                  ; grid_y
    mov     dword [rbx + 14*4], 1               ; grid_z
    mov     eax, r15d
    shl     eax, 16
    or      eax, QMD_VERSION_V02_02
    mov     [rbx + 18*4], eax                   ; block_x | QMDv02_02

    mov     rax, rbx
    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     rcx, [r12 + G_CTRL_VA]
    test    rcx, rcx
    jz      .eq_no_nvl_ab
    add     rcx, CTRL_NVL_ABORT_OFF
.eq_no_nvl_ab:
    mov     [rdx + NVL_WD_ABORT_C0], rcx
    mov     qword [rdx + NVL_WD_TIMEOUT_C0], 0
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], ecx
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret

; Macro wrapper for emit_qmd(kern_sym, gx, gy, bx, regs, smem) -> rax=qmd, rdx=cbuf0
%macro EMIT_Q 6
    push    qword %6
    lea     rsi, [rel %1]
    mov     edx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    emit_qmd
    add     rsp, 8
%endmacro

; Helper: add_patch(r12 = dev_ptr, r13 = rank, rdi = qmd_ptr, esi = kind)
add_patch:
    cmp     dword [rel g_building_b8], 0
    jne     .ap_b8
    mov     eax, [r12 + G_NPATCH]
    inc     dword [r12 + G_NPATCH]
    mov     rcx, r13
    shl     rcx, 11                             ; rank * 2048
    add     rcx, rax
    shl     rcx, 4                              ; * 16B
    lea     rdx, [rel g_patch_arr]
    add     rdx, rcx
    mov     [rdx], rdi
    mov     [rdx + 8], esi
    ret
.ap_b8:
    cmp     dword [rel g_building_b8], 6
    je      .ap_lp_main
    cmp     dword [rel g_building_b8], 7
    je      .ap_lp_spec
    cmp     dword [rel g_building_b8], 2
    je      .ap_spec
    mov     eax, [r12 + G_B8_NPATCH]
    inc     dword [r12 + G_B8_NPATCH]
    mov     rcx, r13
    shl     rcx, 11
    add     rcx, rax
    shl     rcx, 4
    lea     rdx, [rel g_b8_patch_arr]
    add     rdx, rcx
    mov     [rdx], rdi
    mov     [rdx + 8], esi
    ret
.ap_spec:
    mov     eax, [r12 + G_SPEC_NPATCH]
    inc     dword [r12 + G_SPEC_NPATCH]
    mov     rcx, r13
    shl     rcx, 11
    add     rcx, rax
    shl     rcx, 4
    lea     rdx, [rel g_spec_patch_arr]
    add     rdx, rcx
    mov     [rdx], rdi
    mov     [rdx + 8], esi
    ret
.ap_lp_main:
    mov     eax, [g_loop_main_npatch + r13*4]
    inc     dword [g_loop_main_npatch + r13*4]
    mov     rcx, r13
    shl     rcx, 11
    add     rcx, rax
    shl     rcx, 4
    lea     rdx, [rel g_loop_main_patch_arr]
    add     rdx, rcx
    mov     [rdx], rdi
    mov     [rdx + 8], esi
    ret
.ap_lp_spec:
    mov     eax, [g_loop_spec_npatch + r13*4]
    inc     dword [g_loop_spec_npatch + r13*4]
    mov     rcx, r13
    shl     rcx, 11
    add     rcx, rax
    shl     rcx, 4
    lea     rdx, [rel g_loop_spec_patch_arr]
    add     rdx, rcx
    mov     [rdx], rdi
    mov     [rdx + 8], esi
    ret

%ifdef PROFILE_QMD
; Helper: ensure_prof_ts(rax = qmd_ptr, r12 = dev_ptr) -> eax = ts_slot_idx
; Reuses existing 4W RELEASE0 timestamp slot on qmd_ptr if already enabled!
ensure_prof_ts:
    test    dword [rax + 4*4], QMD_DW4_REL0_EN
    jz      .ept_new
    mov     ecx, [rax + QMD_REL0_ADDR_LO_OFF]
    mov     rdx, [r12 + G_CTRL_VA]
    add     rdx, CTRL_PROF_OFF
    sub     ecx, edx
    shr     ecx, 4
    mov     eax, ecx
    ret
.ept_new:
    mov     ecx, [rel g_prof_idx]
    inc     dword [rel g_prof_idx]
    mov     r8d, ecx
    shl     rcx, 4                              ; * 16 bytes (4W record)
    add     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_PROF_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_4W
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx
    mov     dword [rax + QMD_REL0_PAYLOAD_OFF], 1
    mov     eax, r8d
    ret

; Helper: record_prof_dq(rax = dq_qmd_or_0, r12 = dev_ptr, r13 = rank, edi = bucket)
; Counts ALL runtime dequants per GEMM bucket across 64 layers & timestamps first non-QT_F16 instance!
record_prof_dq:
    test    r13d, r13d
    jnz     .rpd_ret
    test    rax, rax
    jz      .rpd_ret
    push    rbx
    push    rdi
    mov     rbx, rax
    lea     rcx, [rel g_prof_dq_cnt]
    mov     edx, [rcx + rdi*4]
    inc     edx
    mov     [rcx + rdi*4], edx
    cmp     edx, 1
    jne     .rpd_done
    lea     rax, [rbx - QSLOT_STRIDE]
    call    ensure_prof_ts
    mov     rdi, [rsp]
    lea     rcx, [rel g_prof_dq_s]
    mov     [rcx + rdi*4], eax
    mov     rax, rbx
    call    ensure_prof_ts
    mov     rdi, [rsp]
    lea     rcx, [rel g_prof_dq_e]
    mov     [rcx + rdi*4], eax
.rpd_done:
    pop     rdi
    pop     rbx
.rpd_ret:
    ret

; Helper: mark_prof_dq(rax = dq_qmd_or_0, r12 = dev_ptr, r13 = rank, edi = mark_id, esi = prev_mark_id)
mark_prof_dq:
    test    r13d, r13d
    jnz     .mpdq_ret
    test    rax, rax
    jnz     mark_prof_ptr
    lea     rdx, [rel g_prof_marks]
    mov     ecx, [rdx + rsi*4]
    mov     [rdx + rdi*4], ecx
.mpdq_ret:
    ret

; Helper: mark_prof(rax = qmd_ptr, r12 = dev_ptr, r13 = rank, edi = mark_id)
; Enables 4W hardware GPU nanosecond timestamp RELEASE0 on GPU 0 for this QMD!
mark_prof:
    mov     ecx, [rel g_building_b8]
    cmp     ecx, 0
    je      .mp_g0
    cmp     ecx, 1
    je      .mp_g1
    cmp     ecx, 2
    je      .mp_g2
    cmp     ecx, 4
    je      .mp_g4
    ret
.mp_g0:
    mov     rax, [r12 + G_LAST_QMD]
    jmp     mark_prof_ptr
.mp_g1:
    mov     rax, [r12 + G_B8_LAST_QMD]
    jmp     mark_prof_ptr
.mp_g2:
    mov     rax, [r12 + G_SPEC_LAST_QMD]
    jmp     mark_prof_ptr
.mp_g4:
    mov     rax, [r12 + G_DF2_DRF_LAST]
mark_prof_ptr:
    test    r13d, r13d
    jnz     .mp_ret
    push    rdi
    call    ensure_prof_ts
    pop     rdi
    mov     ecx, [rel g_building_b8]
    cmp     ecx, 0
    je      .mp_s0
    cmp     ecx, 1
    je      .mp_s1
    cmp     ecx, 2
    je      .mp_s2
    lea     rdx, [rel g_prof_df2_marks]
    mov     [rdx + rdi*4], eax
    ret
.mp_s0:
    lea     rdx, [rel g_prof_marks]
    mov     [rdx + rdi*4], eax
    ret
.mp_s1:
    lea     rdx, [rel g_prof_b8_marks]
    mov     [rdx + rdi*4], eax
    ret
.mp_s2:
    lea     rdx, [rel g_prof_spec_marks]
    mov     [rdx + rdi*4], eax
.mp_ret:
    ret
%endif


; ----------------------------------------------------------------------------
; Q11 Helper: q38_get_act_va(edi = rank) -> rax = g_dev[rank].G_ACT_VA (77 MiB VRAM)
; ----------------------------------------------------------------------------
q38_get_act_va:
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + rax + G_ACT_VA]
    ret

; ----------------------------------------------------------------------------
; Q11 Helper: q38_predeq_tensor(edi = rank, esi = raw_qtype, rdx = dst_f16_va,
;                               rcx = src_raw_va, r8d = total_sb) -> rax = 0 / -1
; ----------------------------------------------------------------------------
q38_predeq_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0], edi                      ; rank
    mov     [rsp + 4], esi                      ; raw_qtype
    mov     [rsp + 8], rdx                      ; dst_f16_va
    mov     [rsp + 16], rcx                     ; src_raw_va
    mov     [rsp + 24], r8d                     ; total_sb

    call    gpu_set_active

    mov     eax, [rsp + 0]
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax                            ; r12 = &g_dev[rank]

    mov     rbx, [r12 + G_QMD_VA]               ; slot 0 QMD ptr (BAR1 WC VRAM)

    mov     edi, [rsp + 4]
    call    get_dq_koff
    add     rax, [r12 + G_PROG_VA]
    mov     rsi, rax

    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    mov     eax, [rsp + 24]
    add     eax, 3
    shr     eax, 2
    mov     [rbx + 12*4], eax
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((128 << 16) | QMD_VERSION_V02_02)

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x168], rcx
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x170], ecx

    inc     qword [r12 + G_SEM_SEQ]
    mov     r14, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], r14d

    ; Flush WC QMD/cbuf0 writes via mfence + uncached BAR1 readback + lfence before doorbell!
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; Full L1/L2/SKED cache invalidation before each staging dequant launch!
    mov     r8, [r12 + G_CTRL_VA]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, r14
    call    gpu_wait_u64

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Track AxB Helper: q38_repack_tensor(edi = rank, esi = target_qt, rdx = dst_va,
;                                     rcx = src_raw_va, r8d = M_local, r9d = K) -> rax = 0 / -1
; Repack kernels read K (NOT M_local) at cbuf0[0x170]!
; Propagates gpu_wait_u64 return code (0 / -1 timeout) identically to q38_predeq_tensor.
; Launches with regs=64 (max_R = R59/R55), grid=(M_local/128, K/32, 1), block=128.
; ----------------------------------------------------------------------------
q38_repack_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0], edi
    mov     [rsp + 4], esi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     [rsp + 24], r8d
    mov     [rsp + 28], r9d

    ; Defensive alignment guard: repack requires M_local % 128 == 0, K % 256 == 0, both > 0!
    test    r8d, r8d
    jz      .rp_fail
    test    r8d, 127
    jnz     .rp_fail
    test    r9d, r9d
    jz      .rp_fail
    test    r9d, 255
    jnz     .rp_fail

    call    gpu_set_active

    mov     eax, [rsp + 0]
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    mov     rbx, [r12 + G_QMD_VA]

    mov     eax, [rsp + 4]
    cmp     eax, QT_Q5K_SOA16
    jne     .rp_chk_s6
    lea     rsi, [rel k_repack_q5k_soa16_sm70]
    jmp     .rp_got_k
.rp_chk_s6:
    cmp     eax, QT_Q6K_SOA16
    jne     .rp_chk_s56
    lea     rsi, [rel k_repack_q6k_soa16_sm70]
    jmp     .rp_got_k
.rp_chk_s56:
    cmp     eax, QT_Q5K_Q6FMT_SOA16
    jne     .rp_chk_cp5
    lea     rsi, [rel k_repack_q5k_q6fmt_soa16_sm70]
    jmp     .rp_got_k
.rp_chk_cp5:
    cmp     eax, QT_Q5K_CP
    jne     .rp_chk_cp6
    lea     rsi, [rel k_repack_q5k_rd32_sm70]
    jmp     .rp_got_k
.rp_chk_cp6:
    cmp     eax, QT_Q6K_CP
    jne     .rp_chk_cp4
    lea     rsi, [rel k_repack_q6k_rd32_sm70]
    jmp     .rp_got_k
.rp_chk_cp4:
    cmp     eax, QT_Q4K_CP
    jne     .rp_chk_cpiq4xs
    lea     rsi, [rel k_repack_q4k_rd32_sm70]
    jmp     .rp_got_k
.rp_chk_cpiq4xs:
    cmp     eax, QT_IQ4XS_CP
    jne     .rp_chk_cpiq4nl
    lea     rsi, [rel k_repack_iq4_xs_rd32_sm70]
    jmp     .rp_got_k
.rp_chk_cpiq4nl:
    cmp     eax, QT_IQ4_CP
    jne     .rp_chk_cp8
    lea     rsi, [rel k_repack_iq4_nl_rd32_sm70]
    jmp     .rp_got_k
.rp_chk_cp8:
    cmp     eax, QT_Q8_0_CP
    jne     .rp_fail
    lea     rsi, [rel k_repack_q8_0_rd32_sm70]
.rp_got_k:
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]

    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 64
    mov     r9d, 0x400
    cmp     dword [rsp + 4], QT_Q8_0_CP
    ja      .rp_smem_ok
    mov     r9d, 0x2400
.rp_smem_ok:
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    cmp     dword [rsp + 4], QT_Q5K_SOA16
    jb      .rp_cp_grid
    mov     eax, [rsp + 24]
    shr     eax, 6
    mov     [rbx + 12*4], eax
    mov     eax, [rsp + 28]
    shr     eax, 5
    mov     [rbx + 13*4], eax
    mov     ecx, [rsp + 28]                     ; cbuf0[0x170] = K (SOA16)
    jmp     .rp_grid_done
.rp_cp_grid:
    cmp     dword [rsp + 4], QT_Q8_0_CP
    jbe     .rp_cp4_grid
    mov     eax, [rsp + 24]                     ; M_local (zero-extended to rax)
    mov     ecx, [rsp + 28]                     ; K (zero-extended to rcx)
    imul    rax, rcx                            ; M_local * K (64-bit safe!)
    shr     rax, 8                              ; total_sb = (M_local * K) / 256
    mov     ecx, eax                            ; cbuf0[0x170] = total_sb!
    add     eax, 3
    shr     eax, 2                              ; grid_x = (total_sb + 3) / 4
    mov     [rbx + 12*4], eax
    mov     dword [rbx + 13*4], 1               ; grid_y = 1
    xor     r8d, r8d
    jmp     .rp_grid_done
.rp_cp4_grid:
    mov     eax, [rsp + 24]
    shr     eax, 5                              ; M_local / 32 -> grid_x & c0[0x174]
    mov     r8d, eax
    mov     [rbx + 12*4], eax
    mov     ecx, [rsp + 28]
    shr     ecx, 8                              ; n_sb = K / 256 -> grid_y & c0[0x170]
    mov     [rbx + 13*4], ecx
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((256 << 16) | QMD_VERSION_V02_02)
    jmp     .rp_cbuf_fill
.rp_grid_done:
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((128 << 16) | QMD_VERSION_V02_02)
.rp_cbuf_fill:

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     rax, [rsp + 8]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 16]
    mov     [rdx + 0x168], rax
    mov     [rdx + 0x170], ecx
    mov     [rdx + 0x174], r8d

    inc     qword [r12 + G_SEM_SEQ]
    mov     r14, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], r14d

    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    mov     r8, [r12 + G_CTRL_VA]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, r14
    call    gpu_wait_u64
    jmp     .rp_done

.rp_fail:
    mov     rax, -1
.rp_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Q19a-2 Helper: q38_repack_lmhead_planar(edi=rank, rsi=dst_base_va, rdx=src_raw_va,
;                                         ecx=row_offset, r8d=n_rows, r9d=M_total) -> rax=0/-1
; ----------------------------------------------------------------------------
q38_repack_lmhead_planar:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0],  edi
    mov     [rsp + 8],  rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], ecx
    mov     [rsp + 28], r8d
    mov     [rsp + 32], r9d

    test    r8d, r8d
    jz      .rpl_fail
    call    gpu_set_active

    mov     eax, [rsp + 0]
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rbx, [r12 + G_QMD_VA]

    lea     rsi, [rel k_q19_repack_q6k_planar_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]

    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    mov     eax, [rsp + 28]
    mov     [rbx + 12*4], eax
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((320 << 16) | QMD_VERSION_V02_02)

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x160], rcx              ; src_raw_va
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x168], rcx              ; dst_base_va
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x170], ecx              ; row_offset
    mov     ecx, [rsp + 28]
    mov     [rdx + 0x174], ecx              ; n_rows
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x178], ecx              ; M_total (124160)

    inc     qword [r12 + G_SEM_SEQ]
    mov     r14, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], r14d

    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    mov     r8, [r12 + G_CTRL_VA]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, r14
    call    gpu_wait_u64
    jmp     .rpl_ret
.rpl_fail:
    mov     rax, -1
.rpl_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Helper: emit_dq_and_gemm(r12 = dev_ptr, r13 = rank, rdi = gslot_ptr,
;                          rsi = Y_va, rdx = X_f16_va, ecx = M, r8d = K, r9d = ldY)
; Emits:
;   1. k_dq_<qtype>_f16(w_f16_va, slot.va, slot.sb)
;   2. k_gemm_f16_64x64_sm70(Y_va, w_f16_va, X_f16_va, state_va, M, K, K*2, 0, ldY, 0)
; ----------------------------------------------------------------------------
emit_dq_and_gemm:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp + 0], rdi                      ; gslot_ptr
    mov     [rsp + 8], rsi                      ; Y_va
    mov     [rsp + 16], rdx                     ; X_f16_va
    mov     [rsp + 24], ecx                     ; M
    mov     [rsp + 28], r8d                     ; K
    mov     [rsp + 32], r9d                     ; ldY

    ; Q11 / Track AxB: Skip dequant QMD for permanent QT_F16 or 4K-repacked Q5K/Q6K slabs!
    mov     eax, [rdi + GSLOT_QTYPE]
    mov     [rsp + 36], eax                     ; save slot qtype for fused kernel dispatch
    cmp     eax, QT_F16
    je      .skip_dq
    cmp     eax, QT_VFP6_RD32
    je      .chk_rd32_skip
    cmp     eax, QT_I8G64_RD32
    je      .chk_rd32_skip
    cmp     eax, QT_I3G128_RD32
    je      .chk_rd32_skip
    cmp     eax, QT_Q5K_SOA16
    jb      .do_dequant
    cmp     eax, QT_Q5K_Q6FMT_SOA16
    jbe     .skip_dq
    jmp     .do_dequant
.chk_rd32_skip:
    cmp     dword [rsp + 24], 128               ; M >= 128? (guards M == 0!)
    jb      .do_dequant
    test    dword [rsp + 24], 127               ; M % 128 == 0?
    jnz     .do_dequant
    cmp     dword [rsp + 28], 256               ; K >= 256?
    jb      .do_dequant
    test    dword [rsp + 28], 255               ; K % 256 == 0?
    jnz     .do_dequant
    jmp     .skip_dq
.skip_dq:
    mov     rcx, [rdi + GSLOT_VA]
    mov     [rsp + 40], rcx                     ; W_va = permanent FP16 or 4K-repacked slab VA!
    xor     r14d, r14d                          ; dq_qmd = 0
    jmp     .after_dq

.do_dequant:
    mov     rbx, [rsp + 0]
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 40], rdi                     ; W_va = G_WF16_VA
    mov     dword [rsp + 36], QT_F16            ; dequantized scratch is pure FP16!
    mov     esi, [rsp + 24]                     ; M_loc
    mov     edx, [rsp + 28]                     ; K_loc
    call    emit_dq_slot_qmd
    mov     r14, rax                            ; save dq_qmd (optional prof)

.after_dq:
    ; 2. Emit 80-CTA HSK HMMA.884.F16.F16 GEMM (all callers pass M=5120, K in {3072, 8704}) or 64x64 fallback
    cmp     dword [rsp + 24], 128
    jb      .use_gemm_64
.use_gemm_128:
.use_gemm_128_rd32:
    mov     eax, [rsp + 36]
    cmp     eax, QT_VFP6_RD32
    je      .emit_h884_vfp6
    cmp     eax, QT_I3G128_RD32
    je      .emit_h884_i3g128
    cmp     eax, QT_I8G64_RD32
    jne     .use_gemm_128_std
    lea     rsi, [rel k_gemm_i8g64_rd32_h884_sm70]
    jmp     .emit_h884_common
.emit_h884_i3g128:
    lea     rsi, [rel k_gemm_i3g128_rd32_h884_sm70]
    jmp     .emit_h884_common
.emit_h884_vfp6:
    lea     rsi, [rel k_gemm_vfp6_rd32_h884_sm70]
.emit_h884_common:
    push    qword 0xc400
    mov     edx, 80
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 192
    call    emit_qmd
    add     rsp, 8
    jmp     .h884_fill_cbuf
.use_gemm_128_std:
    ; Dispatch k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70 (80-CTA HSK, 1.0 wave @ B=512, 2-way SK @ B<=256!)
    EMIT_Q  k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70, 80, 1, 256, 192, 0xc400
.h884_fill_cbuf:
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx                  ; Y0_va
    mov     rcx, [rsp + 40]
    mov     [rdx + 0x168], rcx                  ; W0_va
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x170], rcx                  ; X_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     r8d, [rsp + 24]
    mov     [rdx + 0x180], r8d                  ; M_total (5120)
    mov     r8d, [rsp + 28]
    mov     [rdx + 0x184], r8d                  ; K (3072 or 8704)
    mov     dword [rdx + 0x188], 0              ; ldX_bytes = 0 -> K * 2
    mov     dword [rdx + 0x18c], 0              ; out_flag (caller overwrites -> 2 for FP16!)
    mov     r8d, [rsp + 32]
    mov     [rdx + 0x190], r8d                  ; ldY0 (0 -> M_total)
    mov     dword [rdx + 0x194], 0              ; swizzle_xy = 0
    lea     r8,  [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r8                   ; sk_part_va (10 MiB)
    lea     r8,  [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1a0], r8                   ; sk_head_va (ACT_BUFA_OFF 17 MiB, dead during gdn_out/att_o/ffn_down!)
    lea     r8,  [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r8                   ; sk_ctr_va (320 B self-resetting!)
    mov     dword [rdx + 0x1b0], 0              ; bm_split1 = 0
    mov     dword [rdx + 0x1b4], 0              ; bm_split2 = 0
    mov     qword [rdx + 0x1b8], 0              ; W1_va = 0
    mov     qword [rdx + 0x1c0], 0              ; Y1_va = 0
    mov     dword [rdx + 0x1c8], 0              ; ldY1 = 0
    xor     r8d, r8d                            ; qt0 = 0 (QT_F16 or runtime-DQ F16)
    mov     ecx, [rsp + 36]
    cmp     ecx, QT_Q5K_SOA16
    jne     .q20_out_chk6
    mov     r8d, 1
    jmp     .q20_out_qt_ok
.q20_out_chk6:
    cmp     ecx, QT_Q6K_SOA16
    jne     .q20_out_qt_ok
    mov     r8d, 2
.q20_out_qt_ok:
    mov     [rdx + 0x1cc], r8d                  ; qt_packed
    mov     qword [rdx + 0x1d0], 0              ; W2_va = 0
    mov     qword [rdx + 0x1d8], 0              ; Y2_va = 0
    mov     dword [rdx + 0x1e0], 0              ; ldY2 = 0
    mov     dword [rdx + 0x1e4], 0              ; B_imm = 0
    mov     qword [rdx + 0x1e8], 0              ; ag_flag_va = 0
    mov     dword [rdx + 0x1f0], 0              ; ag_slot_k = 0
    mov     dword [rdx + 0x1f4], 0              ; my_rank = 0
    mov     r15, rax
    jmp     .gemm_done

.use_gemm_64:
    mov     edx, [rsp + 24]                     ; M
    add     edx, 63
    shr     edx, 6
    push    qword 0x4000
    lea     rsi, [rel k_gemm_f16_64x64_sm70]
    mov     ecx, 8
    mov     r8d, 128
    mov     r9d, 128
    call    emit_qmd
    add     rsp, 8
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx
    mov     rcx, [rsp + 40]
    mov     [rdx + 0x168], rcx
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x170], rcx
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x180], ecx
    mov     ecx, [rsp + 28]
    mov     [rdx + 0x184], ecx
    shl     ecx, 1
    mov     [rdx + 0x188], ecx
    mov     dword [rdx + 0x18c], 0
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x190], ecx
    mov     dword [rdx + 0x194], 0
    mov     r15, rax
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL64
    call    add_patch
.gemm_done:

    mov     rax, r15                            ; return gemm_qmd in rax, dq_qmd in rdx
    mov     rdx, r14
    add     rsp, 56
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------

; ----------------------------------------------------------------------------
; Q15b Helper: emit_bn8_gemm(r12 = dev_ptr, r13 = rank, rdi = gslot_ptr,
;                            rsi = out_va, rdx = x_f16_va, ecx = M, r8d = K,
;                            r9d = out_flag [0=F32, 2=F16])
; Emits native BN=8 Volta HMMA.884 GEMM (4K Q5K/Q6K/Q5K_Q6FMT, Raw Q5K/Q6K, or F16)
; + optional k_bn8_splitk_reduce_sm70 when split_k > 1!
; Returns rax = final QMD ptr (the one that writes out_va -> attach SYSMEMBAR here!).
; ----------------------------------------------------------------------------
emit_bn8_gemm:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp + 0], rdi                      ; gslot_ptr
    mov     [rsp + 8], rsi                      ; final out_va
    mov     [rsp + 16], rdx                     ; x_f16_va
    mov     [rsp + 24], ecx                     ; M
    mov     [rsp + 28], r8d                     ; K
    mov     [rsp + 32], r9d                     ; out_flag (0=F32, 2=F16)

    mov     eax, [rdi + GSLOT_QTYPE]
    mov     [rsp + 36], eax                     ; qtype
    mov     dword [rsp + 40], 128               ; default block_threads = 128

    cmp     eax, QT_F16
    je      .bn8_f16
    cmp     eax, QT_Q5K_SOA16
    je      .bn8_q5_soa16
    cmp     eax, QT_Q6K_SOA16
    je      .bn8_q6_soa16
    cmp     eax, QT_Q5K_Q6FMT_SOA16
    je      .bn8_q56_soa16
    cmp     eax, QT_Q5_K
    je      .bn8_q5_raw
    cmp     eax, QT_Q6_K
    je      .bn8_q6_raw
    cmp     eax, QT_Q4_K
    je      .bn8_q4_raw
    cmp     eax, QT_Q8_0
    je      .bn8_q8_raw
    cmp     eax, QT_IQ4_XS
    je      .bn8_iq4xs_raw
    cmp     eax, QT_Q5K_CP
    je      .bn8_q5_cp
    cmp     eax, QT_Q6K_CP
    je      .bn8_q6_cp
    cmp     eax, QT_Q4K_CP
    je      .bn8_q4_cp
    cmp     eax, QT_IQ4_CP
    je      .bn8_iq4_cp
    cmp     eax, QT_Q8_0_CP
    je      .bn8_q8_cp
    cmp     eax, QT_VFP6_RD32
    je      .bn8_vfp6
    cmp     eax, QT_I8G64_RD32
    je      .bn8_i8g64
    cmp     eax, QT_FP8E4M3_RD32
    je      .bn8_fp8
    cmp     eax, QT_I3G128_RD32
    je      .bn8_i3g128
    ; Fallback: QT_IQ4_NL raw
    lea     rbx, [rel k_gemv_bn8_hmma_iq4_nl_raw_sm70]
    mov     r15d, 0x5100
    jmp     .bn8_raw_cfg
.bn8_q5_cp:
    lea     rbx, [rel k_gemv_bn8_hmma_q5k_rd32_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_q6_cp:
    lea     rbx, [rel k_gemv_bn8_hmma_q6k_rd32_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_iq4_cp:
    lea     rbx, [rel k_gemv_bn8_hmma_iq4_rd32_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_q4_cp:
    lea     rbx, [rel k_gemv_bn8_hmma_q4k_rd32_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_q8_cp:
    lea     rbx, [rel k_gemv_bn8_hmma_q8_0_rd32_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_vfp6:
    lea     rbx, [rel k_gemv_bn8_hmma_vfp6_db_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_i8g64:
    cmp     ecx, 5120
    jne     .bn8_i8g64_8w
    test    r8d, 511
    jnz     .bn8_i8g64_8w
%ifdef I8G64_16W_LEGACY
    lea     rbx, [rel k_gemv_bn8_i8g64_16w_sm70]
%else
    lea     rbx, [rel k_gemv_bn8_i8g64_16w_v2_sm70]
%endif
    mov     dword [rsp + 40], 512               ; 16 warps x 160 CTAs = 2 CTAs/SM = 32 warps/SM EXACT!
    mov     ebp, ecx
    shr     ebp, 5                              ; grid_x = 160
    mov     r14d, 1                             ; split_k = 1
    mov     r15d, 0x4800
    jmp     .bn8_emit
.bn8_i8g64_8w:
    lea     rbx, [rel k_gemv_bn8_hmma_i8g64_8w_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_fp8:
    lea     rbx, [rel k_gemv_bn8_hmma_fp8e4m3_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
.bn8_i3g128:
    cmp     ecx, 5120
    jne     .bn8_i3g128_8w
    test    r8d, 511
    jnz     .bn8_i3g128_8w
%ifdef I3G128_V2_LEGACY
    lea     rbx, [rel k_gemv_bn8_i3g128_16w_sm70]
%else
    lea     rbx, [rel k_gemv_bn8_i3g128_16w_v2_sm70]
%endif
    mov     dword [rsp + 40], 512               ; 16 warps x 160 CTAs = 2 CTAs/SM = 32 warps/SM
    mov     ebp, ecx
    shr     ebp, 5                              ; grid_x = 160
    mov     r14d, 1                             ; split_k = 1
    mov     r15d, 0x4800
    jmp     .bn8_emit
.bn8_i3g128_8w:
    lea     rbx, [rel k_gemv_bn8_hmma_i3g128_sm70]
    mov     r15d, 0x2400
    jmp     .bn8_rd32_cfg
%ifndef Q21_SK_8K
%define Q21_SK_8K 1
%endif
%ifndef Q21_SK_6K
%define Q21_SK_6K 1
%endif
%ifndef Q21_SK_5K
%define Q21_SK_5K 1
%endif
%ifndef Q21_SK_3K
%define Q21_SK_3K 1
%endif
%ifndef Q21_SK_512
%define Q21_SK_512 10
%endif
.bn8_cp_cfg:
    mov     r15d, 0x5000
.bn8_rd32_cfg:
    mov     dword [rsp + 40], 256
    mov     ebp, ecx
    shr     ebp, 5
%ifdef Q21_CP_SK1
    mov     r14d, 1
    jmp     .bn8_emit
%else
    mov     r14d, Q21_SK_8K
    cmp     ecx, 512
    jne     .bn8_cp_3k
    mov     r14d, Q21_SK_512
    jmp     .bn8_emit
.bn8_cp_3k:
    cmp     ecx, 3072
    jne     .bn8_cp_5k
    mov     r14d, Q21_SK_3K
    jmp     .bn8_emit
.bn8_cp_5k:
    cmp     ecx, 5120
    jne     .bn8_cp_6k
    mov     r14d, Q21_SK_5K
    jmp     .bn8_emit
.bn8_cp_6k:
    cmp     ecx, 6144
    jne     .bn8_emit
    mov     r14d, Q21_SK_6K
    jmp     .bn8_emit
%endif
.bn8_q5_raw:
    lea     rbx, [rel k_gemv_bn8_hmma_q5k_raw_v2_sm70]
    mov     r15d, 0x5000
    jmp     .bn8_raw_cfg
.bn8_q6_raw:
    lea     rbx, [rel k_gemv_bn8_hmma_q6k_raw_v2_sm70]
    mov     r15d, 0x5000
    jmp     .bn8_raw_cfg
.bn8_q4_raw:
    lea     rbx, [rel k_gemv_bn8_hmma_q4k_raw_sm70]
    mov     r15d, 0x5000
    jmp     .bn8_raw_cfg
.bn8_q8_raw:
    lea     rbx, [rel k_gemv_bn8_hmma_q8_0_raw_sm70]
    mov     r15d, 0x5000
    jmp     .bn8_raw_cfg
.bn8_iq4xs_raw:
    lea     rbx, [rel k_gemv_bn8_hmma_iq4_xs_raw_sm70]
    mov     r15d, 0x5100
.bn8_raw_cfg:
    mov     dword [rsp + 40], 256               ; Q19b: all 6 raw kernels use 8-warp (256-thread -> 32 warps/SM!)
    ; Q19b empirically optimal 8-warp (block=256, 96 KB SMEM -> 4 CTAs/SM = 32 warps/SM) split_k:
    ;   M=512  -> sk=20 (320 CTAs = 1.0 wave, 1 SB/split exact)
    ;   M=3072 -> sk=10 (960 CTAs = 3.0 waves, 2 SBs/split exact)
    ;   M=5120 -> sk=2  (320 CTAs = 1.0 wave, 10/6/17 SBs/split exact)
    ;   M=6144 -> sk=5  (960 CTAs = 3.0 waves, 4 SBs/split exact)
    ;   M=8704 -> sk=4  (1088 CTAs = 3.4 waves, 5 SBs/split exact -> -721 us vs sk=1!)
    mov     ebp, ecx
    shr     ebp, 5                              ; M / 32
    mov     r14d, 4                             ; default M=8704 (empirically fastest: 23.44 ms verify!)
    cmp     ecx, 512
    jne     .bn8_rc3k
    mov     r14d, 20
    jmp     .bn8_emit
.bn8_rc3k:
    cmp     ecx, 3072
    jne     .bn8_rc5k
    mov     r14d, 10
    jmp     .bn8_emit
.bn8_rc5k:
    cmp     ecx, 5120
    jne     .bn8_rc6k
    mov     r14d, 2
    jmp     .bn8_emit
.bn8_rc6k:
    cmp     ecx, 6144
    jne     .bn8_emit
    mov     r14d, 5
    jmp     .bn8_emit

.bn8_f16:
    lea     rbx, [rel k_gemv_bn8_hmma_f16_sm70]
    mov     ebp, ecx
    shr     ebp, 5                              ; M / 32
    mov     r15d, 0x2800
    mov     r14d, 1
%if BN8_SK_MODE == 7
    mov     r14d, 2
    cmp     ecx, 512
    jne     .bn8_f16_m7a
    mov     r14d, 8
    jmp     .bn8_f16_skok
.bn8_f16_m7a:
    cmp     ecx, 3072
    jne     .bn8_f16_m7b
    mov     r14d, 4
    jmp     .bn8_f16_skok
.bn8_f16_m7b:
    cmp     ecx, 5120
    jne     .bn8_f16_skok
    mov     r14d, 3
.bn8_f16_skok:
%elif BN8_SK_MODE >= 2
    cmp     ecx, 512
    jne     .bn8_f16_skok
    mov     r14d, 8
.bn8_f16_skok:
%endif
    jmp     .bn8_emit

.bn8_q5_soa16:
    lea     rbx, [rel k_gemv_bn8_hmma_q5k_soa16_sm70]
    jmp     .bn8_4k_cfg
.bn8_q6_soa16:
    lea     rbx, [rel k_gemv_bn8_hmma_q6k_soa16_sm70]
    jmp     .bn8_4k_cfg
.bn8_q56_soa16:
    lea     rbx, [rel k_gemv_bn8_hmma_q5k_q6fmt_soa16_sm70]
.bn8_4k_cfg:
    mov     ebp, ecx
    shr     ebp, 7                              ; M / 128
    mov     r15d, 0x2200
%if BN8_SK_MODE == 1
    mov     r14d, 1
%elif BN8_SK_MODE == 2
    mov     r14d, 2
%elif BN8_SK_MODE == 4
    mov     r14d, 4
    cmp     ecx, 512
    jne     .bn8_emit
    mov     r14d, 8
%elif BN8_SK_MODE == 5
    mov     r14d, 4
    cmp     ecx, 512
    jne     .bn8_m5_c3k
    mov     r14d, 16
    jmp     .bn8_emit
.bn8_m5_c3k:
    cmp     ecx, 3072
    jne     .bn8_emit
    mov     r14d, 8
%elif BN8_SK_MODE == 6
    mov     r14d, 8
    cmp     ecx, 512
    jne     .bn8_m6_c8k
    mov     r14d, 16
    jmp     .bn8_emit
.bn8_m6_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 4
%elif BN8_SK_MODE == 9
    ; Exact <=560 CTA (7 CTAs/SM x 80 SMs) 1-wave aligned!
    mov     r14d, 14                            ; M=5120 -> 40*14 = 560 CTAs!
    cmp     ecx, 512
    jne     .bn8_m9_c3k
    mov     r14d, 32
    jmp     .bn8_emit
.bn8_m9_c3k:
    cmp     ecx, 3072
    jne     .bn8_m9_c6k
    mov     r14d, 20                            ; 24*20 = 480 CTAs!
    jmp     .bn8_emit
.bn8_m9_c6k:
    cmp     ecx, 6144
    jne     .bn8_m9_c8k
    mov     r14d, 11                            ; 48*11 = 528 CTAs!
    jmp     .bn8_emit
.bn8_m9_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 8                             ; 68*8 = 544 CTAs!
%elif BN8_SK_MODE == 10
    mov     r14d, 12                            ; M=5120 -> 40*12 = 480 CTAs!
    cmp     ecx, 512
    jne     .bn8_m10_c3k
    mov     r14d, 32
    jmp     .bn8_emit
.bn8_m10_c3k:
    cmp     ecx, 3072
    jne     .bn8_m10_c6k
    mov     r14d, 16                            ; 24*16 = 384 CTAs!
    jmp     .bn8_emit
.bn8_m10_c6k:
    cmp     ecx, 6144
    jne     .bn8_m10_c8k
    mov     r14d, 10                            ; 48*10 = 480 CTAs!
    jmp     .bn8_emit
.bn8_m10_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 8                             ; 68*8 = 544 CTAs!
%elif BN8_SK_MODE == 11
    mov     r14d, 8                             ; M=5120 -> 40*8 = 320 CTAs!
    cmp     ecx, 512
    jne     .bn8_m11_c3k
    mov     r14d, 32
    jmp     .bn8_emit
.bn8_m11_c3k:
    cmp     ecx, 3072
    jne     .bn8_m11_c6k
    mov     r14d, 16                            ; 24*16 = 384 CTAs!
    jmp     .bn8_emit
.bn8_m11_c6k:
    cmp     ecx, 6144
    jne     .bn8_m11_c8k
    mov     r14d, 10                            ; 48*10 = 480 CTAs!
    jmp     .bn8_emit
.bn8_m11_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 8                             ; 68*8 = 544 CTAs!
%elif BN8_SK_MODE >= 7
    ; Full 544-640 CTA (7 CTAs/SM) saturation on ALL 4K shapes!
    mov     r14d, 16
    cmp     ecx, 512
    jne     .bn8_m7_c6k
    mov     r14d, 32
    jmp     .bn8_emit
.bn8_m7_c6k:
    cmp     ecx, 6144
    jne     .bn8_m7_c8k
    mov     r14d, 12
    jmp     .bn8_emit
.bn8_m7_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 8
%else
    ; BN8_SK_MODE == 3 (adaptive): M=512->8, M<=6144->4, M=8704->2
    mov     r14d, 4
    cmp     ecx, 512
    jne     .bn8_m3_c8k
    mov     r14d, 8
    jmp     .bn8_emit
.bn8_m3_c8k:
    cmp     ecx, 8704
    jne     .bn8_emit
    mov     r14d, 2
%endif

.bn8_emit:
    mov     r8d, [rsp + 40]                     ; block_threads (256 for 8w raw, 128 otherwise)
    push    r15
    mov     rsi, rbx
    mov     edx, ebp
    mov     ecx, r14d
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    ; Q19b: 20-20.25 KiB SMEM raw kernels get 4 CTAs/SM (320 CTAs/wave) under 96 KB SMEM carveout (0x19) vs 3 CTAs/SM under 64 KB!
    cmp     r15d, 0x5000
    jb      .bn8_smem_ok
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
.bn8_smem_ok:

    cmp     r14d, 1
    ja      .bn8_use_skbuf
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x18c], ecx
    jmp     .bn8_fill_common
.bn8_use_skbuf:
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_SK_OFF
    mov     [rdx + 0x160], rcx
    mov     dword [rdx + 0x18c], 0
.bn8_fill_common:
    mov     rdi, [rsp + 0]
    mov     rcx, [rdi + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x170], rcx
    mov     rcx, [rel g_cur_state_va]
    mov     [rdx + 0x178], rcx
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x180], ecx
    mov     ecx, [rsp + 28]
    mov     [rdx + 0x184], ecx
    mov     dword [rdx + 0x188], 0
    mov     [rdx + 0x190], r14d
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1

    cmp     r14d, 1
    jbe     .bn8_done

    mov     edx, [rsp + 24]
    add     edx, 127
    shr     edx, 7
    push    qword 0x400
    lea     rsi, [rel k_bn8_splitk_reduce_sm70]
    mov     ecx, 1
    mov     r8d, 128
    mov     r9d, 32
    call    emit_qmd
    add     rsp, 8
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_SK_OFF
    mov     [rdx + 0x168], rcx
    mov     rcx, [rel g_cur_state_va]
    mov     [rdx + 0x170], rcx
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x178], ecx
    mov     dword [rdx + 0x17c], 0
    mov     [rdx + 0x180], r14d
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x184], ecx
    mov     dword [rdx + 0x190], 1
    push    rax
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    pop     rax

.bn8_done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret


; Helper: emit_embed_q38(r12=dev_ptr) -> rax=qmd, rdx=cbuf0
; Dispatches QT_Q4_K / QT_I8G64_RD32 / QT_I4G64_RD32 / QT_F16 with identical ABI (grid=(5,1,1), blk=128, regs=48, smem=0x400)
emit_embed_q38:
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    cmp     eax, QT_I8G64_RD32
    je      .ee_i8
    cmp     eax, QT_I4G64_RD32
    je      .ee_i4
    cmp     eax, QT_F16
    je      .ee_f16
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    jmp     .ee_go
.ee_i8:
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .ee_go
.ee_i4:
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .ee_go
.ee_f16:
    lea     rsi, [rel k_embed_f16_batch_q38]
.ee_go:
    mov     edx, 5
    mov     ecx, 1
    mov     r8d, 128
    mov     r9d, 48
    push    qword 0x400
    call    emit_qmd
    add     rsp, 8
    ret

; Helper: emit_rope_fp64_if_enabled(r12=dev_ptr, rdi=state_va)
; When g_rope_fp64 != 0, emits k_rope64_mod_fp64_sm70 Mode B (flags=1) to populate
; G_ROPE_VA cos/sin[start_pos..start_pos+B-1] on GPU with <3.1e-7 rad accuracy up to 262,144!
emit_rope_fp64_if_enabled:
    cmp     dword [rel g_rope_fp64], 0
    je      .erf_done
    push    r14
    mov     r14, rdi
    EMIT_Q  k_rope64_mod_fp64_sm70, 1, 1, 32, 32, 0
    ; Record QMD ptr so Vision mRoPE can cleanly bypass 1D FP64 overwrite on pf/b8/spec!
    mov     ecx, [rel g_building_b8]
    cmp     ecx, 3
    jae     .erf_no_rec
    imul    r8, r13, 3
    add     r8, rcx
    lea     r9, [rel g_rope_fp64_qmds]
    mov     [r9 + r8*8], rax
.erf_no_rec:
    mov     qword [rdx + 0x160], 0              ; qk_out_va = 0 (table-only Mode B)
    mov     qword [rdx + 0x168], 0              ; qk_in_va = 0
    mov     r8, [r12 + G_ROPE_VA]
    mov     r9, r8
    add     r9, [rel g_rope_invf_off]
    mov     [rdx + 0x170], r9                   ; inv_freq_f64_va [32] f64
    mov     [rdx + 0x178], r8                   ; cos_out_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x180], r8                   ; sin_out_va
    mov     [rdx + 0x188], r14                  ; state_va ([+0]=start_pos, [+16]=B)
    mov     dword [rdx + 0x190], 0              ; start_pos_imm
    mov     dword [rdx + 0x194], 0              ; B_imm
    mov     dword [rdx + 0x198], 1              ; n_heads = 1
    mov     dword [rdx + 0x19c], 256            ; head_dim
    mov     dword [rdx + 0x1a0], 0              ; row_stride
    mov     dword [rdx + 0x1a4], 1              ; flags = 1 (absolute pos*32+j in G_ROPE_VA!)
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    pop     r14
.erf_done:
    ret

; Helper: fill_kv_q8_ptrs(r12=dev_ptr, rbp=att_layer_idx, rdx=cbuf0_ptr, esi=base_off)
; Writes 4 consecutive u64 pointers: kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc at [rdx + esi .. +24]
fill_kv_q8_ptrs:
    mov     r8, rbp
    imul    r8, [rel g_kv_q8_layer_bytes]
    add     r8, [r12 + G_KV_Q8_VA]              ; K_q8 base (preserves rax & rdx!)
    mov     r11d, [rel g_max_seq]               ; max_seq
    mov     r9, r11
    shl     r9, 9                               ; max_seq * 512 (K_q8 / V_q8 bytes)
    mov     r10, r11
    shl     r10, 5                              ; max_seq * 32  (K_sc / V_sc bytes)
    mov     [rdx + rsi + 0],  r8                ; kv_k_q8_va
    add     r8, r9
    mov     [rdx + rsi + 8],  r8                ; kv_k_sc_va
    add     r8, r10
    mov     [rdx + rsi + 16], r8                ; kv_v_q8_va (or kv_v_fp4_va under --kv-k8v4)
    cmp     dword [rel g_kv_k8v4], 0
    je      .fkq_v_q8
    shr     r9, 1                               ; max_seq * 256 (V FP4-E2M1 packed bytes)
.fkq_v_q8:
    add     r8, r9
    mov     [rdx + rsi + 24], r8                ; kv_v_sc_va (f32 g=64 or f16 g=32: max_seq*32)
    ret

; Precompute exact FP32 rope_cos[4096, 32] & rope_sin[4096, 32] into [g_zero_stage]
; (rope_theta = 1e7, rope_dim = 64 -> 32 pairs) using shared/math.asm + x87 fsincos!
; ----------------------------------------------------------------------------
build_rope_tables:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 24

    ; ln_theta = log_f64(1e7) -> [rsp + 0]
    movsd   xmm0, [rel d_rope_theta]
    call    log_f64
    movsd   [rsp + 0], xmm0

    ; inv_freq[i] = exp_f64(i * (-2.0/64.0) * ln_theta) for i = 0..31
    xor     ebx, ebx
.if_lp:
    cvtsi2sd xmm0, ebx
    mulsd   xmm0, [rel d_neg_2_64]
    mulsd   xmm0, [rsp + 0]
    call    exp_f64
    lea     rax, [rel g_inv_freq]
    movsd   [rax + rbx*8], xmm0
    inc     ebx
    cmp     ebx, 32
    jl      .if_lp

    xor     ebx, ebx
.df2_if_lp:
    cvtsi2sd xmm0, ebx
    mulsd   xmm0, [rel d_neg_2_128]
    mulsd   xmm0, [rsp + 0]
    call    exp_f64
    lea     rax, [rel g_df2_inv_freq]
    movsd   [rax + rbx*8], xmm0
    inc     ebx
    cmp     ebx, 64
    jl      .df2_if_lp

    ; Fill cos at stage+0 (512 KB) and sin at stage+0x80000 (512 KB)
    mov     r12, [rel g_zero_stage]
    xor     ebx, ebx                            ; pos = 0..4095
.pos_lp:
    xor     ebp, ebp                            ; i = 0..31
.dim_lp:
    cvtsi2sd xmm0, ebx
    lea     rax, [rel g_inv_freq]
    mulsd   xmm0, [rax + rbp*8]                 ; angle = pos * inv_freq[i]
    movsd   [rsp + 8], xmm0
    fld     qword [rsp + 8]
    fsincos                                     ; st0 = cos, st1 = sin
    mov     rax, rbx
    shl     rax, 5
    add     rax, rbp                            ; pos*32 + i
    fstp    dword [r12 + rax*4]                 ; cos
    fstp    dword [r12 + rax*4 + 0x80000]       ; sin
    inc     ebp
    cmp     ebp, 32
    jl      .dim_lp
    inc     ebx
    cmp     ebx, MAX_SEQ
    jl      .pos_lp

    add     rsp, 24
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_engine_reset() - Zero conv_states + ssm_states (80 MiB) on BOTH GPUs!
; ----------------------------------------------------------------------------
q38_engine_reset:
    push    rbx
    push    rbp
    push    r12
    push    r13

    ; Zero 16 MiB staging buffer on CPU
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (16 << 20) / 8
    rep     stosq
    sfence

    xor     r12d, r12d                          ; rank = 0, 1
.r_lp:
    mov     edi, r12d
    call    gpu_set_active
    mov     rax, r12
    imul    rax, G_STRIDE
    lea     rbx, [rel g_dev]
    add     rbx, rax
    mov     r13, [rbx + G_ST_VA]
    mov     ebp, 5                              ; 5 x 16 MiB = 80 MiB!
.z_lp:
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    add     r13, (16 << 20)
    dec     ebp
    jnz     .z_lp

    cmp     dword [rel g_tp1_mode], 0
    je      .z_chk_df2
    mov     r13, [rel g_tp1_st_va]
    test    r13, r13
    jz      .z_chk_df2
    mov     ebp, 5                              ; 5 x 16 MiB = 80 MiB half-1 GDN state on GPU 0!
.z_tp1_lp:
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    add     r13, (16 << 20)
    dec     ebp
    jnz     .z_tp1_lp
.z_chk_df2:
    cmp     dword [rel df2_enabled], 0
    je      .z_nodf2
    mov     rdi, [rbx + G_DF2_AUX_VA]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    mov     rdi, [rbx + G_DF2_AUX_VA]
    add     rdi, (16 << 20)
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (4 << 20)
    call    gpu_dma_copy
    cmp     dword [rel g_tp1_mode], 0
    je      .z_nodf2
    mov     r13, [rel g_tp1_df2_aux_va]
    test    r13, r13
    jz      .z_nodf2
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    lea     rdi, [r13 + (16 << 20)]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (4 << 20)
    call    gpu_dma_copy
.z_nodf2:

    inc     r12d
    cmp     r12d, [rel g_n_ranks]
    jl      .r_lp
    mov     dword [rel g_conv_parity], 0        ; both conv_st0 & conv_st1 zeroed in G_ST_VA -> safe to reset!
    mov     dword [rel g_kv_fp16_valid_end], 0
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_log_slot], 0
    mov     dword [rel g_df2_n_ctx], 0
    mov     dword [rel g_df2_ctx_pos0], 0
    mov     dword [rel g_df2_ctx_len], 0
    mov     dword [rel g_df2_anchor_tok], 0
    mov     qword [rel g_df2_steps], 0
    mov     qword [rel g_df2_acc_total], 0
    mov     qword [rel g_df2_draft_ns], 0
    mov     qword [rel g_df2_verify_ns], 0
    call    df2_reset_spec_patch_cache
    mov     dword [rel g_t20_last_B], 0
    call    q38_vision_restore_rope1d
    call    q38_loop_reset
    call    q38_df2_far_reset
    call    q38_dlsa_invalidate

    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
%ifdef DUMP_DF2_TAPS
; tap_slot_for_layer(edi = layer 0..63) -> eax = 0..14 for {4,5,6, 18,19,20, 32,33,34, 46,47,48, 60,61,62}, else -1
tap_slot_for_layer:
    cmp     edi, 4
    je      .ts0
    cmp     edi, 5
    je      .ts1
    cmp     edi, 6
    je      .ts2
    cmp     edi, 18
    je      .ts3
    cmp     edi, 19
    je      .ts4
    cmp     edi, 20
    je      .ts5
    cmp     edi, 32
    je      .ts6
    cmp     edi, 33
    je      .ts7
    cmp     edi, 34
    je      .ts8
    cmp     edi, 46
    je      .ts9
    cmp     edi, 47
    je      .ts10
    cmp     edi, 48
    je      .ts11
    cmp     edi, 60
    je      .ts12
    cmp     edi, 61
    je      .ts13
    cmp     edi, 62
    je      .ts14
    mov     eax, -1
    ret
.ts0:  xor eax, eax
       ret
.ts1:  mov eax, 1
       ret
.ts2:  mov eax, 2
       ret
.ts3:  mov eax, 3
       ret
.ts4:  mov eax, 4
       ret
.ts5:  mov eax, 5
       ret
.ts6:  mov eax, 6
       ret
.ts7:  mov eax, 7
       ret
.ts8:  mov eax, 8
       ret
.ts9:  mov eax, 9
       ret
.ts10: mov eax, 10
       ret
.ts11: mov eax, 11
       ret
.ts12: mov eax, 12
       ret
.ts13: mov eax, 13
       ret
.ts14: mov eax, 14
       ret
%endif

; ----------------------------------------------------------------------------
; Q18 SP-TP Helper Routines:
;   add_sp_ar_meta, add_sp_cons_meta, build_async_ce_pb, patch_sp_mode
; ----------------------------------------------------------------------------
; add_sp_ar_meta(r13 = rank, rdi = qmd_ptr, rsi = peer_xf16_va,
;                rdx = sp_tap_va, rcx = nonsp_tap_va,
;                r8d = sp_tap_mode, r9d = nonsp_tap_mode, [rsp+8] = nonsp_is_b8)
add_sp_ar_meta:
    push    rax
    push    rbx
    lea     r10, [rel g_sp_ar_cnt]
    mov     eax, [r10 + r13*4]
    mov     ebx, eax
    inc     dword [r10 + r13*4]
    mov     r10, r13
    shl     r10, 7                              ; rank * 128
    add     r10, rbx
    imul    r10, SP_AR_META_SIZE
    lea     r11, [rel g_sp_ar_meta]
    add     r11, r10
    mov     [r11 + 0],  rdi                     ; qmd_ptr
    mov     [r11 + 8],  rsi                     ; peer_xf16_va
    mov     [r11 + 16], rdx                     ; sp_tap_va
    mov     [r11 + 24], rcx                     ; nonsp_tap_va
    mov     [r11 + 32], r8d                     ; sp_tap_mode
    mov     [r11 + 36], r9d                     ; nonsp_tap_mode
    mov     dword [r11 + 40], 0                 ; base_dw4 (snapshotted after full graph build!)
    mov     eax, [rsp + 24]                     ; nonsp_is_b8 (after push rax + push rbx + retaddr)
    mov     [r11 + 44], eax
    pop     rbx
    pop     rax
    ret

; add_sp_cons_meta(r13 = rank, rdi = qmd_ptr, rsi = peer_xf16_va, edx = ag_off)
add_sp_cons_meta:
    push    rax
    push    rbx
    lea     r10, [rel g_sp_cons_cnt]
    mov     eax, [r10 + r13*4]
    mov     ebx, eax
    inc     dword [r10 + r13*4]
    mov     r10, r13
    imul    r10, 192
    add     r10, rbx
    imul    r10, SP_CONS_META_SIZE
    lea     r11, [rel g_sp_cons_meta]
    add     r11, r10
    mov     [r11 + 0],  rdi                     ; qmd_ptr
    mov     [r11 + 8],  rsi                     ; peer_xf16_va
    mov     [r11 + 16], edx                     ; ag_off (0x1e8 single, 0x1c0 dual, 0 gdn_ab)
    mov     dword [r11 + 20], 0
    pop     rbx
    pop     rax
    ret

; finalize_sp_ar_release1(r13 = rank, r12 = &g_dev[rank]):
;   Called ONCE at end of Prefill graph build (after ALL DEP0 links + mark_prof!).
;   Snapshots exact base_dw4 (incl. DEP_LINK & optional PROFILE_QMD REL0_EN) and
;   pre-wires QMD RELEASE1 RED_ADD 1 -> local.G_PEER_VA + PEER_CETRIG_OFF (REL1_EN left OFF!).
finalize_sp_ar_release1:
    push    rbx
    push    rbp
    push    r14
    push    r15
    lea     rax, [rel g_sp_ar_cnt]
    mov     r14d, [rax + r13*4]
    test    r14d, r14d
    jz      .done
    mov     rax, r13
    shl     rax, 7
    imul    rax, SP_AR_META_SIZE
    lea     rbx, [rel g_sp_ar_meta]
    add     rbx, rax
    mov     r15, [r12 + G_PEER_VA]
    add     r15, PEER_CETRIG_OFF
    xor     ebp, ebp
.lp:
    cmp     ebp, r14d
    jae     .done
    mov     rdi, [rbx + 0]                      ; qmd_ptr
    mov     eax, [rdi + 4*4]                    ; exact DW4 incl. DEP_LINK & mark_prof REL0_EN!
    and     eax, ~QMD_DW4_REL1_EN
    mov     [rbx + 40], eax                     ; save base_dw4 in host RAM!
    mov     rsi, r15
    call    ace_qmd_wire_rel1_red_add1          ; pre-wire DW26/27/28 + DW11_SYSMEMBAR
    mov     eax, [rbx + 40]
    mov     [rdi + 4*4], eax                    ; leave REL1_EN OFF until patch_sp_mode enables!
    add     rbx, SP_AR_META_SIZE
    inc     ebp
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; build_async_ce_pb(edi = rank):
;   Builds static 127-slot Async CE pushbuffer in g_async_ce[rank].ACE_PB_VA:
;     For k = 0..126 (slot = k+1, buf = slot & 1):
;       - ace_pb_emit_acq_exec (Path A, 0x00001003, verified 0 Xids on GV100!)
;       - ace_pb_emit_dma_1d_iadd1 (Fused 0x000D418E, verified 0/10,000 stale L2!)
;     Plus final ace_pb_emit_rel64_host! Total = 127*(6+13)+8 = 2,421 dwords = 9,684 B!
build_async_ce_pb:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                             ; [rsp+0]=rank, [rsp+8]=my_peer, [rsp+16]=oth_peer

    mov     [rsp + 0], edi
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rcx, [rcx + rax + G_PEER_VA]
    mov     [rsp + 8], rcx                      ; local G_PEER_VA

    mov     eax, edi
    xor     eax, 1
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rcx, [rcx + rax + G_PEER_VA]
    mov     [rsp + 16], rcx                     ; peer G_PEER_VA

    call    ace_ctx_ptr
    mov     r12, rax                            ; &g_async_ce[rank]
    mov     rbx, [r12 + ACE_PB_VA]              ; pb_cur
    mov     r13, rbx                            ; pb_start

    mov     eax, [rsp + 0]
    shl     rax, 7                              ; rank * 128
    lea     r14, [rel g_ce_acq_ptrs]
    lea     r14, [r14 + rax*8]
    lea     r15, [rel g_ce_len_ptrs]
    lea     r15, [r15 + rax*8]

    xor     ebp, ebp                            ; k = 0..126
.slot_lp:
    cmp     ebp, 127
    jae     .slots_done

    ; 1. Hardware NVC36F_SEM_EXECUTE acquire (local.PEER_CETRIG_OFF >= expected)
    lea     rax, [rbx + 12]                     ; exact offset of SEM_PAYLOAD_LO!
    mov     [r14 + rbp*8], rax
    mov     rdi, rbx
    mov     rsi, [rsp + 8]
    add     rsi, PEER_CETRIG_OFF
    lea     edx, [ebp + 1]
    call    ace_pb_emit_acq_exec
    mov     rbx, rax

    ; 2. 1D Contiguous 2.50 MiB DMA + FLUSH_SYS + Atomic IADD 1 -> peer.PEER_AGFLAG_OFF!
    lea     rax, [rbx + 24]                     ; exact offset of LINE_LENGTH_IN!
    mov     [r15 + rbp*8], rax
    ; buf = (k + 1) & 1: even k -> slot odd (AR #1) -> PEER_XF16_1_OFF; odd k -> slot even (AR #2) -> PEER_XF16_0_OFF!
    mov     rcx, PEER_XF16_1_OFF
    test    ebp, 1
    jz      .buf_ok
    mov     rcx, PEER_XF16_0_OFF
.buf_ok:
    ; rank 0 copies [0..255] (+0); rank 1 copies [256..B-1] (+0x280000)!
    cmp     dword [rsp + 0], 0
    je      .r0_off
    add     rcx, 0x280000
.r0_off:
    mov     rdi, rbx
    mov     rsi, [rsp + 8]
    add     rsi, rcx                            ; src_va
    mov     rdx, [rsp + 16]
    add     rdx, rcx                            ; dst_va
    mov     ecx, 0x280000                       ; default 2.50 MiB (rank 1 patched if B != 512)
    mov     r8, [rsp + 16]
    add     r8, PEER_AGFLAG_OFF                 ; peer_sem_va
    call    ace_pb_emit_dma_1d_iadd1
    mov     rbx, rax

    inc     ebp
    jmp     .slot_lp

.slots_done:
    ; 3. Final 64-bit host completion semaphore release + NON_STALL_INTR!
    mov     eax, [rsp + 0]
    lea     rcx, [rbx + 12]                     ; payload lo32 (+4 = hi32)
    lea     rdx, [rel g_ce_rel64_ptr]
    mov     [rdx + rax*8], rcx
    mov     rdi, rbx
    mov     rsi, [r12 + ACE_PB_VA]
    add     rsi, ACE_HOST_SEM_OFF
    xor     edx, edx
    call    ace_pb_emit_rel64_host
    sub     rax, r13
    shr     rax, 2                              ; dword count (2421)
    mov     ecx, [rsp + 0]
    lea     rdx, [rel g_ce_pb_dwords]
    mov     [rdx + rcx*4], eax

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; patch_sp_mode(r13 = rank, r12 = &g_dev[rank], r15d = B, edi = want_sp [0 or 1]):
;   Called ONLY when B != g_last_patched_B (0 BAR1 writes during steady-state pp512!).
;   Cleanly switches all 127 AR QMDs, 174 consumer GEMMs, L63 AR #2, and optional L33 DF2 copy
;   between SP-TP (B >= 257) and non-SP (B <= 256). 100% write-only BAR1 WC!
patch_sp_mode:
    push    rbx
    push    rbp
    push    r8
    push    r9
    push    r10
    push    r11
    push    r14
    sub     rsp, 32                             ; [rsp+0]=want_sp, [rsp+4]=mode_changed, [rsp+8]=prog_sp256, [rsp+16]=prog_v2, [rsp+24]=prog_b8

    mov     [rsp + 0], edi
    xor     eax, eax
    cmp     edi, [rel g_last_sp_active]
    setne   al
    mov     [rsp + 4], eax                      ; mode_changed (0 or 1)
    test    eax, eax
    jz      .psm_no_inv
    mov     dword [rel g_dec_inv_all], 1        ; llm.asm 1948c13a: invalidate C$ after QMD rebake!
.psm_no_inv:

    ; Precompute GPU prog_va for sp256, v2_640, and b8_sm70
    lea     rcx, [rel sass_kernels_start]
    mov     rdx, [r12 + G_PROG_VA]
    lea     rax, [rel k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70]
    sub     rax, rcx
    add     rax, rdx
    mov     [rsp + 8], rax
    lea     rax, [rel k_nvlink_ar_f16_res_rmsnorm_f16_v2_640]
    sub     rax, rcx
    add     rax, rdx
    mov     [rsp + 16], rax
    lea     rax, [rel k_nvlink_ar_f16_res_rmsnorm_b8_sm70]
    sub     rax, rcx
    add     rax, rdx
    mov     [rsp + 24], rax

    ; 1. Patch 127 FP16 AR QMDs (g_sp_ar_meta[rank])
    lea     rax, [rel g_sp_ar_cnt]
    mov     r14d, [rax + r13*4]
    test    r14d, r14d
    jz      .ar_done
    mov     rax, r13
    shl     rax, 7
    imul    rax, SP_AR_META_SIZE
    lea     rbx, [rel g_sp_ar_meta]
    add     rbx, rax
    xor     ebp, ebp
.ar_lp:
    cmp     ebp, r14d
    jae     .ar_done
    mov     rdi, [rbx + 0]                      ; qmd_ptr
    cmp     dword [rsp + 0], 0
    je      .ar_nonsp

    ; --- want_sp == 1 (B >= 257): only rewrite on mode_changed! ---
    cmp     dword [rsp + 4], 0
    je      .ar_nxt
    mov     rax, [rsp + 8]                      ; prog_sp256
    mov     [rdi + 48*4], eax
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax
    mov     dword [rdi + 12*4], 256             ; grid_x = 256 (1 token/CTA!)
    mov     dword [rdi + 18*4], ((640 << 16) | QMD_VERSION_V02_02)
    mov     eax, [rbx + 40]                     ; base_dw4
    or      eax, QMD_DW4_REL1_EN                ; enable RELEASE1 RED_ADD 1!
    mov     [rdi + 4*4], eax
    mov     rax, [rbx + 8]                      ; peer_xf16_va
    mov     [rdi + QSLOT_CBUF_OFF + 0x160], rax
    mov     rax, [rbx + 16]                     ; sp_tap_va
    mov     [rdi + QSLOT_CBUF_OFF + 0x1b0], rax
    mov     eax, [rbx + 32]                     ; sp_tap_mode
    mov     [rdi + QSLOT_CBUF_OFF + 0x1b8], eax
    xor     ecx, ecx
    cmp     eax, 1
    jb      .ar_sp_st0
    cmp     eax, 3
    ja      .ar_sp_st0
    mov     ecx, 51200
.ar_sp_st0:
    mov     [rdi + QSLOT_CBUF_OFF + 0x1bc], ecx
    jmp     .ar_nxt

.ar_nonsp:
    ; --- want_sp == 0 (B <= 256): always update grid_x = B; rewrite mode fields on mode_changed! ---
    mov     [rdi + 12*4], r15d                  ; grid_x = B
    cmp     dword [rsp + 4], 0
    je      .ar_nxt
    cmp     dword [rbx + 44], 0                 ; nonsp_is_b8?
    jne     .ar_use_b8
    mov     rax, [rsp + 16]                     ; prog_v2_640
    mov     dword [rdi + 18*4], ((640 << 16) | QMD_VERSION_V02_02)
    jmp     .ar_set_np
.ar_use_b8:
    mov     rax, [rsp + 24]                     ; prog_b8_sm70
    mov     dword [rdi + 18*4], ((512 << 16) | QMD_VERSION_V02_02)
.ar_set_np:
    mov     [rdi + 48*4], eax
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax
    mov     eax, [rbx + 40]                     ; base_dw4 (REL1_EN OFF!)
    mov     [rdi + 4*4], eax
    mov     rax, [r12 + G_ACT_VA]
    add     rax, ACT_XF16_OFF
    mov     [rdi + QSLOT_CBUF_OFF + 0x160], rax
    mov     rax, [rbx + 24]                     ; nonsp_tap_va
    mov     [rdi + QSLOT_CBUF_OFF + 0x1b0], rax
    mov     eax, [rbx + 36]                     ; nonsp_tap_mode
    mov     [rdi + QSLOT_CBUF_OFF + 0x1b8], eax
    xor     ecx, ecx
    test    eax, eax
    jz      .ar_np_st0
    mov     ecx, 51200
.ar_np_st0:
    mov     [rdi + QSLOT_CBUF_OFF + 0x1bc], ecx

.ar_nxt:
    add     rbx, SP_AR_META_SIZE
    inc     ebp
    jmp     .ar_lp
.ar_done:

    ; Remaining patches ONLY needed when SP-TP mode actually toggled!
    cmp     dword [rsp + 4], 0
    je      .done

    ; 2. Patch 174 consumer GEMMs (g_sp_cons_meta[rank]: 64 ffn_gu, 47 gdn_qkv_gate, 16 att_qkv, 47 gdn_ab)
    lea     rax, [rel g_sp_cons_cnt]
    mov     r14d, [rax + r13*4]
    test    r14d, r14d
    jz      .cons_done
    mov     rax, r13
    imul    rax, 192
    imul    rax, SP_CONS_META_SIZE
    lea     rbx, [rel g_sp_cons_meta]
    add     rbx, rax
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_XF16_OFF                    ; non-SP X_va
    mov     r9, [r12 + G_PEER_VA]
    add     r9, PEER_AGFLAG_OFF                 ; SP ag_flag_va
    xor     ebp, ebp
.cons_lp:
    cmp     ebp, r14d
    jae     .cons_done
    mov     rdi, [rbx + 0]                      ; qmd_ptr
    mov     edx, [rbx + 16]                     ; ag_off (0x1e8 / 0x1c0 / 0)
    cmp     dword [rsp + 0], 0
    je      .cons_off
    mov     rax, [rbx + 8]                      ; peer_xf16_va
    mov     [rdi + QSLOT_CBUF_OFF + 0x170], rax
    test    edx, edx
    jz      .cons_nxt
    mov     [rdi + QSLOT_CBUF_OFF + rdx], r9    ; ag_flag_va = local.PEER_AGFLAG_OFF
    jmp     .cons_nxt
.cons_off:
    mov     [rdi + QSLOT_CBUF_OFF + 0x170], r8  ; X_va = local.ACT_XF16_OFF
    test    edx, edx
    jz      .cons_nxt
    mov     qword [rdi + QSLOT_CBUF_OFF + rdx], 0 ; ag_flag_va = 0
.cons_nxt:
    add     rbx, SP_CONS_META_SIZE
    inc     ebp
    jmp     .cons_lp
.cons_done:

    ; 3. Patch Layer-63 AR #2 on GPU 0 (sp_mode=2 reading gpu1.PEER_XLAST_F32_OFF vs sp_mode=0)
    test    r13d, r13d
    jnz     .l63_done
    mov     rdi, [rel g_l63_ar2_qmd]
    test    rdi, rdi
    jz      .l63_done
    cmp     dword [rsp + 0], 0
    je      .l63_off
    mov     rax, [rel g_dev + G_STRIDE + G_PEER_VA]
    add     rax, PEER_XLAST_F32_OFF
    mov     [rdi + QSLOT_CBUF_OFF + 0x1a0], rax ; peer_x_va = gpu1.PEER_XLAST_F32_OFF
    mov     dword [rdi + QSLOT_CBUF_OFF + 0x1a8], 2 ; sp_mode = 2!
    jmp     .l63_done
.l63_off:
    mov     qword [rdi + QSLOT_CBUF_OFF + 0x1a0], 0
    mov     dword [rdi + QSLOT_CBUF_OFF + 0x1a8], 0
.l63_done:

    ; 4. Patch optional --dflash2 Layer-33 SP-TP cross-copy bypass (DEP0 pointer)
    lea     rax, [rel g_l33_ar2_qmd]
    mov     rdi, [rax + r13*8]
    test    rdi, rdi
    jz      .done
    lea     rax, [rdi + 2*QSLOT_STRIDE]         ; bypass (B <= 256)
    cmp     dword [rsp + 0], 0
    je      .l33_set
    lea     rax, [rdi + QSLOT_STRIDE]           ; execute k_df2_l33_sp_tap_copy_sm70 (B >= 257)
.l33_set:
    shr     rax, 8
    mov     [rdi + QMD_DEP0_PTR_OFF], eax

.done:
    add     rsp, 32
    pop     r14
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rbp
    pop     rbx
    ret

; q38_engine_init() -> rax = 0 on success
; Initializes GPU 0 + GPU 1 (NVLink 2.0 peer), uploads weights, builds full
; 64-layer Volta DEPENDENT_QMD graph on BOTH GPUs, zeros states!
; ----------------------------------------------------------------------------
q38_engine_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48

    ; Ensure g_n_ranks defaults cleanly to 2 if caller didn't initialize it
    cmp     dword [rel g_n_ranks], 0
    jne     .nr_inited
    mov     dword [rel g_n_ranks], 2
.nr_inited:
    mov     qword [rel g_tp1_scratch_va], 0
    mov     qword [rel g_tp1_st_va], 0
    mov     qword [rel g_tp1_kv_va], 0
    mov     qword [rel g_tp1_kv_q8_va], 0
    mov     qword [rel g_tp1_df2_aux_va], 0
    mov     qword [rel g_tp1_df2_ing_g0_qmd], 0
    mov     qword [rel g_tp1_df2_ing_g1_qmd], 0
    mov     dword [rel g_tp1_needs_wf16_dq], 1

    ; 1. Init GPU 0 (or --gpu N in --single-card mode); skip GPU 1 & NVLink peer in plain TP=1!
    ;    When --single-card --nvlink-vault is active, initialize peer GPU (gpu_index ^ 1) + Async CEs.
    xor     edi, edi
    cmp     dword [rel g_tp1_mode], 0
    je      .init_g0
    mov     edi, [rel g_gpu_index]
.init_g0:
    call    gpu_init
    test    rax, rax
    js      .init_fail
    cmp     dword [rel g_tp1_mode], 0
    je      .init_peer_tp2
    cmp     dword [rel g_nvl_vault_slots], 0
    jne     .init_tp1_peer
    cmp     dword [rel g_bench_nvl_vault], 0
    jne     .init_tp1_peer
    cmp     dword [rel g_ssj_enabled], 0
    jne     .init_tp1_peer
    cmp     dword [rel g_spec_sass_enabled], 0
    jne     .init_tp1_peer
    cmp     qword [rel g_spec_sass_tune_path], 0
    jne     .init_tp1_peer
    cmp     dword [rel g_spec_sass_bench], 0
    je      .skip_peer_init
.init_tp1_peer:
    mov     edi, [rel g_gpu_index]
    xor     edi, 1
    jmp     .do_peer_init
.init_peer_tp2:
    mov     edi, 1
.do_peer_init:
    call    gpu_init_peer
    test    rax, rax
    jns     .peer_init_ok
    cmp     rax, -7
    jne     .init_fail
    lea     rdi, [rel msg_tp1_hint]
    call    sys_write_str
    jmp     .init_fail
.peer_init_ok:

%ifndef DUMP_DF2_TAPS
    ; 1b. Q18: Initialize Dedicated Async NVLink Copy Engine (COPY4, 5 PCEs, 0 edits to dense/nvrm.asm!)
    xor     edi, edi
    call    ace_init_rank
    test    eax, eax
    jnz     .init_fail
    mov     edi, 1
    call    ace_init_rank
    test    eax, eax
    jnz     .init_fail
%endif
.skip_peer_init:
    mov     dword [rel g_ce_call_seq], 0
    mov     dword [rel g_last_ce_B], 0
    mov     dword [rel g_last_sp_active], -1
    mov     dword [rel g_sp_ar_cnt], 0
    mov     dword [rel g_sp_ar_cnt + 4], 0
    mov     dword [rel g_sp_cons_cnt], 0
    mov     dword [rel g_sp_cons_cnt + 4], 0
    mov     qword [rel g_l63_ar2_qmd], 0
    mov     qword [rel g_l63_ar2_qmd + 8], 0
    mov     dword [rel g_pf_skip_tail], 0
    mov     dword [rel g_pf_tail_skipped], 0
    mov     dword [rel g_pf_l63_snap_ok], 0
    mov     qword [rel g_l33_ar2_qmd], 0
    mov     qword [rel g_l33_ar2_qmd + 8], 0
    mov     qword [rel g_pf_lmh_qmd], 0
    mov     qword [rel g_pf_lmh_qmd + 8], 0
    mov     qword [rel g_b8_lmh_qmd], 0
    mov     qword [rel g_b8_lmh_qmd + 8], 0
    mov     qword [rel g_spec_lmh_qmd], 0
    mov     qword [rel g_spec_lmh_qmd + 8], 0
    mov     qword [rel g_kv_fp4_va], 0
    mov     qword [rel g_kv_fp4_va + 8], 0
    mov     qword [rel g_kv_v_center_va], 0
    mov     qword [rel g_kv_v_center_va + 8], 0
    mov     qword [rel g_kv_v_center_hash], 0
    mov     qword [rel g_t20_first_qmd], 0
    mov     qword [rel g_t20_remap_qmd], 0
    mov     qword [rel g_t20_last_qmd], 0
    mov     dword [rel g_b8_perm_lut_ready], 0
    mov     dword [rel g_b8_host_remap_active], 0
    mov     dword [rel g_t20_host_remap_active], 0
    mov     dword [rel g_lmh_t20_patched], 0
    mov     dword [rel g_t20_last_B], 0

    ; 2. Allocate 16 MiB cached sysmem staging for RoPE & state zeroing (BEFORE weight upload for Q11!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, (16 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_zero_stage], rax
%ifdef DUMP_DF2_TAPS
    mov     rdi, (160 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tap_dump_va], rax
%endif

    ; Zero saved k_rope64_mod_fp64 QMD ptr table
    xor     eax, eax
    lea     rdi, [rel g_rope_fp64_qmds]
    mov     ecx, 6
    rep     stosq

    ; Initialize PR #3 dynamic max_seq, RoPE FP64 offsets, and Q8_0_64 KV stride
    mov     eax, [rel g_max_seq]
    test    eax, eax
    jnz     .ms_set
    mov     eax, MAX_SEQ
    mov     [rel g_max_seq], eax
.ms_set:
    cmp     eax, MAX_SEQ
    jbe     .ms_4k_ok
    mov     dword [rel g_rope_fp64], 1          ; >4K requires FP64 modular RoPE!
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .ms_4k_ok                           ; --kv-fp4-nope replaces Q8_0_64 KV!
    mov     dword [rel g_kv_q8], 1              ; >4K requires Q8_0_64 KV!
.ms_4k_ok:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .ms_no_fp4_clr
    mov     dword [rel g_kv_q8], 0              ; never double-allocate Q8 + FP4 KV!
.ms_no_fp4_clr:
    mov     ecx, eax
    shl     rcx, 7                              ; max_seq * 32 * 4 = g_rope_sin_off
    mov     [rel g_rope_sin_off], rcx
    shl     rcx, 1
    mov     [rel g_rope_invf_off], rcx
    mov     r8, rax
    cmp     dword [rel g_kv_k8v4], 0
    jne     .ms_kv_k8v4
    imul    rax, 1088                           ; 2*(2*256 + 2*4*4) = 1088 B/tok/layer
    jmp     .ms_kv_lb_st
.ms_kv_k8v4:
    imul    rax, 832                            ; (512+32) K_q8 + (256+32) V_fp4_g32 = 832 B/tok/L
.ms_kv_lb_st:
    mov     [rel g_kv_q8_layer_bytes], rax
    ; Compute 256B-aligned asymmetric FP4-NoPE KV layer sub-offsets (640 B/tok/layer = -41.18% vs Q8!)
    xor     rdx, rdx
    mov     [rel g_kv_fp4_sub_off + 0], rdx
    mov     rcx, r8
    shl     rcx, 7
    add     rcx, 255
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_sub_off + 8], rdx
    lea     rcx, [r8*8 + 255]
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_sub_off + 16], rdx
    imul    rcx, r8, 192
    add     rcx, 255
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_sub_off + 24], rdx
    imul    rcx, r8, 24
    add     rcx, 255
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_sub_off + 32], rdx
    mov     rcx, r8
    shl     rcx, 8
    add     rcx, 255
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_sub_off + 40], rdx
    mov     rcx, r8
    shl     rcx, 5
    add     rcx, 255
    and     rcx, ~255
    add     rdx, rcx
    mov     [rel g_kv_fp4_layer_bytes], rdx
    mov     dword [rel g_kv_fp16_valid_end], 0

    cmp     dword [rel g_kv_k8v4], 0
    je      .ms_no_k8v4_log
    lea     rdi, [rel m_kv_k8v4_ok]
    call    sys_write_str
.ms_no_k8v4_log:

    ; In single-card TP=1 Diamond mode, shrink G_WF16_VA 176 MiB -> 1 MiB when zero layers need DQ!
    cmp     dword [rel g_tp1_mode], 0
    je      .cae_call
    cmp     qword [rel g_vfp6_dir], 0
    je      .cae_call
    call    st_vfp6_needs_wf16_dq
    mov     [rel g_tp1_needs_wf16_dq], eax
.cae_call:
    ; Host-RAM admission for explicit --embed-host + VRAM-overflow auto --embed-host check
    call    q38_check_host_ram_and_auto_embed
    test    eax, eax
    js      .init_fail

    ; Precompute exact RoPE tables once into [g_zero_stage]
    call    build_rope_tables
    sfence
    ; Backup clean 1D base RoPE table (1 MiB host anon) when --image, --mmproj, or --serve (Diamond/mmproj) active
    mov     qword [rel g_vis_rope1d_host], 0
    cmp     dword [rel g_tp1_mode], 0
    jne     .no_vis_rope_bak
    cmp     dword [rel g_vis_n_images], 0
    jne     .do_vis_rope_bak
    cmp     qword [rel g_vis_mmproj_path], 0
    jne     .do_vis_rope_bak
    cmp     dword [rel g_serve_mode], 0
    je      .no_vis_rope_bak
    cmp     qword [rel g_vfp6_dir], 0
    je      .no_vis_rope_bak
.do_vis_rope_bak:
    mov     rdi, (1 << 20)
    call    sys_mmap_anon
    test    rax, rax
    js      .init_fail
    mov     [rel g_vis_rope1d_host], rax
    cld
    mov     rdi, rax
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (1 << 20) / 8
    rep     movsq
.no_vis_rope_bak:

    ; 4. Allocate per-GPU runtime buffers on GPU 0 and GPU 1
    xor     r13d, r13d                          ; rank = 0, 1
.alloc_lp:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    ; Startup bounds check on SASS program image size (<= PROG_ARENA_BYTES = 3 MiB)
    lea     rsi, [rel sass_kernels_start]
    lea     rcx, [rel sass_kernels_end]
    sub     rcx, rsi
    cmp     rcx, PROG_ARENA_BYTES
    jbe     .prog_sz_ok
    lea     rdi, [rel msg_prog_ovf]
    call    sys_write_str
    jmp     .init_fail
.prog_sz_ok:
    ; SASS program buffer (3 MiB VRAM CPU WC)
    mov     rdi, PROG_ARENA_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_PROG_VA], rax
    mov     rdi, rax
    lea     rsi, [rel sass_kernels_start]
    lea     rcx, [rel sass_kernels_end]
    sub     rcx, rsi
    rep     movsb
    mfence
    mov     rax, [r12 + G_PROG_VA]
    mov     eax, [rax]                          ; uncached BAR1 readback flushes WC SASS upload!
    lfence

    ; Q10c: QMD arena (2.5 MiB VRAM-resident BAR1 WC, low-VA <40-bit for 32-bit DEP0_PTR)
    mov     rdi, QMD_ARENA_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_QMD_VA], rax

    ; Control block (64 KiB low-VA sysmem CPU cached)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_CTRL_VA], rax
    mov     qword [rax + CTRL_SEM_OFF], 0
    mov     qword [rax + CTRL_NVL_ABORT_OFF], 0
    lea     rcx, [rax + CTRL_NVL_ABORT_OFF]
    lea     rdx, [rel g_nvl_abort_ptrs]
    mov     [rdx + r13*8], rcx
    mov     qword [r12 + G_SEM_SEQ], 0

    ; Volta GV100 >48 KiB SMEM/CTA opt-in (NVC3C0_SET_RESERVED_SW_METHOD07 = 1, once per GPU channel).
    ; Prevents SKEDCHECK18_L1_CONFIG_TOO_SMALL on 0xC400 Track B 128x256/Dual-GEMM kernels (0 runtime cost!).
    mov     r8, rax                             ; pushbuf = G_CTRL_VA
    lea     r9, [rax + CTRL_SEM_OFF]
    inc     qword [r12 + G_SEM_SEQ]
    mov     r10, [r12 + G_SEM_SEQ]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, 0x023c, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 1
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC36F_SEM_EXEC_REL64
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    sfence
    mov     rdi, r8
    mov     esi, ecx
    call    gpu_submit_compute
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .init_fail

    ; Reusable FP16 weight scratch:
    ;   Full Track AxB (Stage 4, Q5+Q6, Homog+Mixed): 0 runtime main-GEMM dequants -> 1 MiB (for Q9a 480 KiB pair DQ!)
    ;   Intermediate stages (<4 or Q5_ONLY or HOMOG_ONLY): 176 MiB (holds un-repacked W_gate 85 MiB + W_up 85 MiB)
%if TRACKAB_STAGE == 4
  %ifndef TRACKAB_Q5_ONLY
    %ifndef TRACKAB_DUAL_HOMOG_ONLY
      mov     rdi, (1 << 20)
      mov     eax, [rel g_decode_raw]
      or      eax, [rel g_decode_compact]
      or      eax, [rel g_vis_n_images]
      cmp     qword [rel g_vis_mmproj_path], 0
      je      .wf16_chk_dia
      or      eax, 1                            ; Vision mmproj uses G_WF16_VA scratch in --serve / --image!
.wf16_chk_dia:
      cmp     qword [rel g_vfp6_dir], 0
      je      .wf16_chk_zero
      cmp     dword [rel g_tp1_mode], 0
      je      .wf16_dia_need
      cmp     dword [rel g_tp1_needs_wf16_dq], 0
      je      .wf16_tp1_slim                    ; TP=1 fused Diamond: 1 MiB (or 6 MiB w/ DFlash2 FR-Spec/1-bit!)
.wf16_dia_need:
      or      eax, 1                            ; Diamond uses G_WF16_VA for prefill DQ & lm_head logits!
      jmp     .wf16_chk_zero
.wf16_tp1_slim:
      cmp     dword [rel df2_enabled], 0
      je      .wf16_chk_zero
      mov     rdi, (6 << 20)                    ; 6 MiB covers FR-Spec 32k/64k+512 & 1-bit shortlist (saves 170 MiB!)
.wf16_chk_zero:
      test    eax, eax
      jz      .wf16_sz_ok
      mov     rdi, (176 << 20)                  ; Q19b/Q21: 176 MiB scratch for prefill runtime DQ!
.wf16_sz_ok:
    %else
      mov     rdi, (176 << 20)
    %endif
  %else
    mov     rdi, (176 << 20)
  %endif
%else
    mov     rdi, (176 << 20)
%endif
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_WF16_VA], rax

    ; Activations slab (77 MiB VRAM)
    mov     rdi, ACT_TOTAL_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_ACT_VA], rax

    ; Recurrent states slab (80 MiB VRAM; TP=1 allocates second 80 MiB slab for head-half 1 on GPU 0)
    mov     rdi, ST_TOTAL_BYTES
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_ST_VA], rax
    cmp     dword [rel g_tp1_mode], 0
    je      .no_tp1_st_alloc
    mov     rdi, ST_TOTAL_BYTES
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tp1_st_va], rax
.no_tp1_st_alloc:

    ; KV cache slab (128 MiB FP16 VRAM; skipped completely in TP=1 when Q8/K8V4/FP4 active -> saves 256 MiB!)
    mov     qword [r12 + G_KV_VA], 0
    cmp     dword [rel g_tp1_mode], 0
    je      .alloc_kv_f16
    mov     eax, [rel g_kv_q8]
    or      eax, [rel g_kv_fp4_nope]
    jnz     .skip_kv_f16
.alloc_kv_f16:
    mov     rdi, KV_TOTAL_BYTES
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_KV_VA], rax
    cmp     dword [rel g_tp1_mode], 0
    je      .skip_kv_f16
    mov     rdi, KV_TOTAL_BYTES
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tp1_kv_va], rax
.skip_kv_f16:

    ; Optional Q8_0_64 / K8V4 KV cache slab (TP=1 allocates both halves on GPU 0)
    mov     qword [r12 + G_KV_Q8_VA], 0
    cmp     dword [rel g_kv_q8], 0
    je      .no_kv_q8_alloc
    mov     rdi, [rel g_kv_q8_layer_bytes]
    shl     rdi, 4                              ; * 16 full-attn layers
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_KV_Q8_VA], rax
    cmp     dword [rel g_tp1_mode], 0
    je      .no_kv_q8_alloc
    mov     rdi, [rel g_kv_q8_layer_bytes]
    shl     rdi, 4
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tp1_kv_q8_va], rax
.no_kv_q8_alloc:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .no_kv_fp4_alloc
    mov     rdi, [rel g_kv_fp4_layer_bytes]
    shl     rdi, 4                              ; * 16 full-attn layers
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    lea     rcx, [rel g_kv_fp4_va]
    mov     [rcx + r13*8], rax
    cmp     dword [rel g_tp1_mode], 0
    je      .no_kv_fp4_alloc
    mov     rdi, [rel g_kv_fp4_layer_bytes]
    shl     rdi, 4
    call    mg_state_alloc_flags
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_kv_fp4_va + 8], rax
.no_kv_fp4_alloc:

    ; Peer-mapped NVLink slab (TP=2: 33 MiB GPU_ALLOC_PEER; TP=1: 14 MiB local scratch, G_PEER_VA=0!)
    mov     qword [r12 + G_PEER_VA], 0
    cmp     dword [rel g_tp1_mode], 0
    je      .alloc_peer_tp2
    mov     rdi, TP1_SCRATCH_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tp1_scratch_va], rax
    jmp     .peer_alloc_done
.alloc_peer_tp2:
    mov     rdi, PEER_TOTAL_BYTES
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_PEER_VA], rax
.peer_alloc_done:

    ; RoPE tables (2 * g_rope_sin_off + 4 KiB for inv_freq_f64[32])
    mov     rdi, [rel g_rope_invf_off]
    add     rdi, 0x1000
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_ROPE_VA], rax
    ; Upload min(4096, g_max_seq) cos & sin from [g_zero_stage] (never overflow G_ROPE_VA when max_seq < 4096!)
    mov     rdx, [rel g_rope_sin_off]
    cmp     rdx, 0x80000
    jbe     .rope_cpy_ok
    mov     rdx, 0x80000
.rope_cpy_ok:
    push    rdx
    mov     rdi, rax
    mov     rsi, [rel g_zero_stage]
    call    gpu_dma_copy
    pop     rdx
    mov     rdi, [r12 + G_ROPE_VA]
    add     rdi, [rel g_rope_sin_off]
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x80000
    call    gpu_dma_copy
    ; Upload inv_freq_f64[32] (256 B) at G_ROPE_VA + g_rope_invf_off for k_rope64_mod_fp64_sm70!
    cld
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x100000
    lea     rsi, [rel g_inv_freq]
    mov     ecx, 32
    rep     movsq
    sfence
    mov     rdi, [r12 + G_ROPE_VA]
    add     rdi, [rel g_rope_invf_off]
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x100000
    mov     rdx, 256
    call    gpu_dma_copy

    cmp     dword [rel df2_enabled], 0
    je      .no_df2_aux
    mov     rdi, DF2_AUX_TOTAL_BYTES
    mov     rsi, GPU_ALLOC_PEER                 ; Q18: peer-mapped DF2_TAP_OFF for native SP-TP taps!
    cmp     dword [rel g_tp1_mode], 0
    je      .df2_aux_alloc
    xor     esi, esi                            ; TP=1: pure local VRAM, zero peer mapping!
.df2_aux_alloc:
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [r12 + G_DF2_AUX_VA], rax
    cmp     dword [rel g_tp1_mode], 0
    je      .no_df2_aux
    ; TP=1: allocate 44 MiB half-1 5L KV ring + Mech-D on GPU 0 (no duplicate 25 MiB tap buffer!)
    mov     rdi, TP1_DF2_AUX1_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .init_fail
    mov     [rel g_tp1_df2_aux_va], rax
    ; Upload static 256 B even/odd Df2CtxTokDesc[8] tap-gather maps to g_tp1_scratch_va
    ; (src_tap_row at +0x14 = 2*t for half 0 [L5,L19,L33_lo], 2*t+1 for half 1 [L33_hi,L47,L61])
    cld
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x100000
    xor     eax, eax
    mov     ecx, (512 / 8)
    rep     stosq
    mov     r8, [rel g_zero_stage]
    add     r8, 0x100000
    xor     ecx, ecx
.tp1_map_lp:
    mov     eax, ecx
    shl     eax, 5                              ; t * 32
    lea     edx, [ecx*2]
    mov     [r8 + rax + 0x14], edx              ; map0[t].src_tap_row = 2*t
    inc     edx
    mov     [r8 + rax + 256 + 0x14], edx        ; map1[t].src_tap_row = 2*t + 1
    inc     ecx
    cmp     ecx, 8
    jl      .tp1_map_lp
    sfence
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_DF2_MAP0_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x100000
    mov     edx, 256
    call    gpu_dma_copy
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_DF2_MAP1_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, (0x100000 + 256)
    mov     edx, 256
    call    gpu_dma_copy
    cld
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x100000
    xor     eax, eax
    mov     ecx, (512 / 8)
    rep     stosq
    sfence
.no_df2_aux:

    inc     r13d
    cmp     r13d, [rel g_n_ranks]
    jl      .alloc_lp

    ; 3b. Optional FP4-NoPE per-channel V-mean centering sidecar (32 KiB/GPU VRAM, 0 when off/absent)
    call    q38_kv_v_center_init
    test    rax, rax
    js      .init_fail

    ; 3c. Optional --attn-dlsa sparse-attention router & chunk-key slab (0 B when off; fail-closed)
    call    q38_dlsa_init
    test    rax, rax
    js      .init_fail

    ; 4. Upload TP=2 weights: Diamond safetensors (.vfp6 / .i8g64) OR GGUF (zero regression!)
    cmp     qword [rel g_vfp6_dir], 0
    je      .up_gguf_path
    cmp     dword [rel g_tp1_mode], 0
    je      .up_st_tp2
    call    st_vfp6_upload_tp1_split
    jmp     .up_st_chk
.up_st_tp2:
    mov     edi, 2
    call    st_vfp6_upload_tp2
.up_st_chk:
    test    rax, rax
    js      .init_fail
    ; Copy st_gpu_* GSLOT descriptors directly into q38_gpu_* so all 64-layer builders are unified!
    cld
    lea     rsi, [rel st_gpu_embd]
    lea     rdi, [rel q38_gpu_embd]
    mov     ecx, (2 * GSLOT_SIZE) / 8
    rep     movsq
    lea     rsi, [rel st_gpu_out_norm]
    lea     rdi, [rel q38_gpu_out_norm]
    mov     ecx, (2 * GSLOT_SIZE) / 8
    rep     movsq
    lea     rsi, [rel st_gpu_lmhead]
    lea     rdi, [rel q38_gpu_lmhead]
    mov     ecx, (2 * GSLOT_SIZE) / 8
    rep     movsq
    lea     rsi, [rel st_gpu_layers]
    lea     rdi, [rel q38_gpu_layers]
    mov     ecx, (2 * 64 * GLAYER_STRIDE) / 8
    rep     movsq
    ; If FR-Spec perm_to_vocab LUT is present, mirror GPU-layout table into host .bss
    ; (eliminates 1 GPU k_frspec_remap_top16_sm70 QMD on B<=8 decode & spec verify)
    ; and build inverse table for dflash_supp_ids[512]!
    mov     rdi, [rel st_perm_host_ptr]
    test    rdi, rdi
    jz      .up_st_close
    mov     esi, [rel st_frspec_pre_sharded]
    call    q38_b8_init_perm_host_lut
    mov     eax, [rel g_frspec_m]
    cmp     eax, -1
    je      .up_st_close                        ; explicitly disabled via --frspec off
    test    eax, eax
    jnz     .up_fr_set
    mov     eax, 16384                          ; default 32K+512 draft head (16384/GPU)!
    mov     [rel g_frspec_m], eax
.up_fr_set:
    mov     esi, VOCAB_SIZE
    mov     edx, eax
    shl     edx, 1                              ; base_v = 2 * g_frspec_m (32768 or 65536)
    call    df2_supp_build_inv
.up_st_close:
    call    st_vfp6_close                       ; munmap + fadvise64(DONTNEED) + close all shards
    jmp     .up_weights_done
.up_gguf_path:
    call    q38_upload_weights
    test    rax, rax
    js      .init_fail
.up_weights_done:

    cmp     dword [rel df2_enabled], 0
    je      .no_df2_up
    cmp     dword [rel g_tp1_mode], 0
    jne     .df2_up_tp1
    call    df2_upload_weights
    jmp     .df2_up_chk
.df2_up_tp1:
    call    df2_upload_weights_tp1
.df2_up_chk:
    test    rax, rax
    js      .init_fail
.no_df2_up:

    ; Optional DFlash2 Pre-RoPE int8 Far-KV archive allocation (0 B when off; fail-closed on OOM)
    call    q38_df2_far_init
    test    rax, rax
    js      .init_fail

    ; Optional --frspec 1bit / 1bit-1k on-GPU 1-bit lm_head shortlist index (0 B when off)
    call    q38_df2_lmh_1bit_init
    test    rax, rax
    js      .init_fail

    ; Zero PEER sync_flag & step_ctr (first 8 KiB) on both GPUs + all conv/ssm states!
    call    q38_engine_reset                    ; also leaves [g_zero_stage] zeroed!
    xor     r13d, r13d
.zpeer_lp:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rdi, [r12 + G_PEER_VA]
    test    rdi, rdi
    jz      .zp_skip_peer
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 8192
    call    gpu_dma_copy
%ifndef DUMP_DF2_TAPS
    ; Q18: Zero PEER_CETRIG_OFF + PEER_AGFLAG_OFF (8 KiB) ONCE at init (monotonic, never reset!)
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_CETRIG_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 8192
    call    gpu_dma_copy
%endif
.zp_skip_peer:
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_SK_CTR_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 16384                          ; zeroes ACT_SK_CTR_OFF (4 KiB) + ACT_Q23_GDN_SYNC_OFF (10 KiB) in 1 DMA!
    call    gpu_dma_copy
    cmp     dword [rel g_tp1_mode], 0
    je      .zp_no_tp1s
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_GDN_SYNC1_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 16384                          ; zero half-1 monotonic GDN decode sync flags ONCE!
    call    gpu_dma_copy
.zp_no_tp1s:
    cmp     dword [rel df2_enabled], 0
    je      .zp_nodf2
    mov     rdi, [r12 + G_PEER_VA]
    test    rdi, rdi
    jz      .zp_nodf2
    add     rdi, PEER_DF2_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 16384
    call    gpu_dma_copy
.zp_nodf2:
    inc     r13d
    cmp     r13d, [rel g_n_ranks]
    jl      .zpeer_lp

    ; 5. Compile the FULL 64-layer Volta DEPENDENT_QMD graph (TP=1 local or TP=2 dual-V100)!
    cmp     dword [rel g_tp1_mode], 0
    je      .graph_tp2_start
    call    q38_tp1_build_graphs
    test    rax, rax
    js      .init_fail
    jmp     .graphs_built
.graph_tp2_start:
    xor     r13d, r13d                          ; rank = 0, 1
.graph_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    ; Peer dev ptr -> [rsp + 0]
    mov     rax, r13
    xor     rax, 1
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    add     rcx, rax
    mov     [rsp + 0], rcx                      ; peer_dev_ptr

    mov     dword [r12 + G_NQMD], 0
    mov     dword [r12 + G_NPATCH], 0
    mov     dword [r12 + G_CUR_GSTART], 0
    mov     dword [rel g_building_b8], 0

    ; --- QMD 0: k_embed_*_batch_q38 (Q4_K / I8G64 / F16) ---
    call    emit_embed_q38
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                  ; out_f32_va = x_buf
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel q38_gpu_embd]
    mov     rcx, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], rcx                  ; embd_va
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx                  ; tok_ids_va (sysmem!)
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx                  ; state_va
    mov     dword [rdx + 0x180], 1              ; B (patched per call)
    mov     dword [rdx + 0x184], 0              ; start_pos (patched per call)
    mov     dword [rdx + 0x188], 0              ; call_seq (patched per call, C6)
    mov     dword [rdx + 0x18c], 0              ; conv_parity (patched per call, C3)
    mov     dword [rdx + 0x190], 0              ; ce_call_seq (patched per call, Q18 SP-TP!)
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_STATE_OFF
    call    emit_rope_fp64_if_enabled
%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof                           ; mark 0: after embed
%endif

    ; --- 64 Transformer Layers (r14 = 0..63, r15 = gdn_idx, ebp = att_idx) ---
    xor     r14d, r14d                          ; layer 0..63
    xor     r15d, r15d                          ; gdn_idx 0..47
    xor     ebp, ebp                            ; att_idx 0..15

.l_lp:
    ; Compute gbase -> [rsp + 8] = &q38_gpu_layers[(rank*64 + layer) * 16]
    mov     rax, r13
    shl     rax, 6
    add     rax, r14
    shl     rax, 8
    lea     rcx, [rel q38_gpu_layers]
    add     rcx, rax
    mov     [rsp + 8], rcx                      ; layer_slots_ptr

    ; Common step A: attn_norm -> x_f16 [B, 5120] (ONLY Layer 0; L1..L63 fused into prev AR #2!)
    test    r14d, r14d
    jnz     .skip_attn_norm
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     [r12 + G_L0_NORM_QMD], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16
    mov     [rdx + 0x168], rcx                  ; x_f32 (ACT_X_OFF=0)
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; attn_norm_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof                           ; mark 1: after L0 attn_norm
%endif
.skip_attn_norm:

    ; Dispatch GDN (layer % 4 != 3) vs Full Attention (layer % 4 == 3)
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .emit_full_attn

    ; ===================== GDN LAYER (r15 = 0..47) =====================
    ; 1+2 (P1-3 + P1-4 + Q19b raw fallback): Fused gdn_qkv (5120 -> buf_a) + gdn_gate (3072 -> buf_c), M_total=8192, K=5120!
    ;   When --decode-raw keeps weights raw, runtime-DQ into G_WF16_VA+0 (50 MiB) & +0x3200000 (30 MiB); 0 QMDs when OFF!
    mov     dword [rsp + 40], 0                     ; qt_packed
%ifdef PROFILE_QMD
    mov     qword [rel g_prof_tmp_dq], 0
%endif
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .gq_std_path
    cmp     ecx, QT_VFP6_RD32
    je      .gq_rd32_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .gq_std_path
    mov     rcx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .gq_fill_cbuf
.gq_rd32_vfp6:
    mov     rcx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    EMIT_Q  k_gemm_vfp6_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .gq_fill_cbuf
.gq_std_path:
    mov     rbx, [rsp + 8]
    add     rbx, SL_GDN_QKV * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .gq0_perm
    cmp     edi, QT_Q5K_SOA16
    je      .gq0_q5
    cmp     edi, QT_Q6K_SOA16
    je      .gq0_q6
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi                         ; W0_va = G_WF16_VA + 0
    mov     esi, 5120
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 0
    call    record_prof_dq                          ; bucket 0: gdn_qkv_dq
%endif
    jmp     .gq0_done
.gq0_q5:
    or      dword [rsp + 40], 1
    jmp     .gq0_perm
.gq0_q6:
    or      dword [rsp + 40], 2
.gq0_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx                         ; W0_va = permanent slab
.gq0_done:
    mov     rbx, [rsp + 8]
    add     rbx, SL_GDN_GATE * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .gq1_perm
    cmp     edi, QT_Q5K_SOA16
    je      .gq1_q5
    cmp     edi, QT_Q6K_SOA16
    je      .gq1_q6
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x3200000                          ; +50 MiB (5120 * 5120 * 2)
    mov     [rsp + 24], rdi                         ; W1_va = G_WF16_VA + 50 MiB
    mov     esi, 3072
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 1
    call    record_prof_dq                          ; bucket 1: gdn_gate_dq
%endif
    jmp     .gq1_done
.gq1_q5:
    or      dword [rsp + 40], (1 << 8)
    jmp     .gq1_perm
.gq1_q6:
    or      dword [rsp + 40], (2 << 8)
.gq1_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx                         ; W1_va = permanent slab
.gq1_done:

    EMIT_Q  k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70, 80, 1, 256, 192, 0xc400
.gq_fill_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                       ; Y0_va = ACT_BUFA_OFF (gdn_qkv [B, 5120])
    mov     r8,  [rsp + 16]
    mov     [rdx + 0x168], r8                       ; W0_va
    lea     r8,  [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                       ; X_va  = ACT_XF16_OFF
    lea     r8,  [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                       ; state_va
    mov     dword [rdx + 0x180], 8192               ; M_total = 5120 + 3072
    mov     dword [rdx + 0x184], 5120               ; K = 5120
    mov     dword [rdx + 0x188], 0                  ; ldX_bytes = 0 -> K * 2
    mov     dword [rdx + 0x18c], 2                  ; out_flag = 2 (FP16 direct -> buf_a & buf_c!)
    mov     dword [rdx + 0x190], 5120               ; ldY0 = 5120
    mov     dword [rdx + 0x194], 0                  ; swizzle_xy = 0
    lea     r8,  [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r8                       ; sk_part_va (10 MiB)
    lea     r8,  [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1a0], r8                       ; sk_head_va = ACT_BUFB_OFF (17 MiB >= 10 MiB max, dead here!)
    lea     r8,  [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r8                       ; sk_ctr_va (320 B self-resetting!)
    mov     dword [rdx + 0x1b0], 40                 ; bm_split1 = 5120 / 128
    mov     dword [rdx + 0x1b4], 0                  ; bm_split2 = 0 (2-way fusion)
    mov     r8,  [rsp + 24]
    mov     [rdx + 0x1b8], r8                       ; W1_va
    lea     r8,  [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1c0], r8                       ; Y1_va = ACT_BUFC_OFF (gdn_gate [B, 3072])
    mov     dword [rdx + 0x1c8], 3072               ; ldY1 = 3072
    mov     r8d, [rsp + 40]
    mov     [rdx + 0x1cc], r8d                      ; qt_packed
    mov     qword [rdx + 0x1d0], 0                  ; W2_va = 0
    mov     qword [rdx + 0x1d8], 0                  ; Y2_va = 0
    mov     dword [rdx + 0x1e0], 0                  ; ldY2 = 0
    mov     dword [rdx + 0x1e4], 0                  ; B_imm = 0 (reads state_va)
    mov     qword [rdx + 0x1e8], 0                  ; ag_flag_va = 0 (explicitly zeroed!)
    lea     ecx, [r14d*2]                           ; ag_slot_k = 2*L (prev layer AR #2!)
    mov     [rdx + 0x1f0], ecx                      ; ag_slot_k
    mov     [rdx + 0x1f4], r13d                     ; my_rank
%ifndef DUMP_DF2_TAPS
    test    r14d, r14d                              ; Layer 0 reads local L0 attn_norm (not AR #2!)
    jz      .gq_no_sp
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_0_OFF
    mov     edx, 0x1e8
    call    add_sp_cons_meta
.gq_no_sp:
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np3
    mov     rax, [rel g_prof_tmp_dq]
    mov     edi, 2
    mov     esi, 1
    call    mark_prof_dq                            ; mark 2: after L0 gdn_qkv+gate dq (or == mark 1)
    mov     edi, 3
    call    mark_prof                               ; mark 3: after L0 fused gdn_qkv_gate
    mov     ecx, [rel g_prof_marks + 3*4]
    mov     [rel g_prof_marks + 4*4], ecx           ; mark 4 == mark 3 (0 us dq!)
    mov     [rel g_prof_marks + 5*4], ecx           ; mark 5 == mark 3 (0 separate gate!)
.np3:
%endif

    ; 3+4 (P3-2): Permanent FP16 W_ab + 80-CTA SK=10 (tile_M=64) -> ACT_SK_OFF (960 KiB <= 10 MiB!)
    EMIT_Q  k_gdn_ab_f16_sk10_sm70, 10, 1, 256, 96, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8                   ; partials_va ([10, 512, 48] f32)
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_ab_f16_va (contiguous [48, 5120] FP16!)
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                   ; state_va
%ifndef DUMP_DF2_TAPS
    test    r14d, r14d
    jz      .gab_no_sp
    push    rax
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_0_OFF
    xor     edx, edx                            ; ag_off = 0 (runs strictly after gdn_qkv_gate!)
    call    add_sp_cons_meta
    pop     rax
.gab_no_sp:
%endif
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL64
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np4
    mov     edi, 6
    call    mark_prof                           ; mark 6 on non-bypassed SK=10 QMD (survives PT_GDN_BYPASS_AB_RED!)
.np4:
%endif

    ; 4b (P3-2): SK=10 Reduce + Kahan gates (bypassed when B >= 64 && B % 64 == 0 once P3-1 is active!)
    EMIT_Q  k_ab_gates_sk10_reduce_sm70, 1, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x160], r8                   ; sa_va (+0=g, +128B=log2_g)
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x168], r8                   ; sb_va (+0=beta)
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x170], r8                   ; partials_va
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8                   ; acoef_va
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; dt_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GRID_X_CEIL4
    call    add_patch

    ; 5+6 (C3 / Q20b): 3-in-1 Fused Conv4 + SiLU + L2-norm(Q/K) + 2-buf conv_st save!
    EMIT_Q  k_conv4_silu_l2_f16_q38, 40, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8                   ; qkv_out = buf_b (bit-exact FP32)
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8                   ; qkv_in  = buf_a
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; conv_w_t ([4, 5120] f32)
    mov     r8, r15
    imul    r8, ST_CONV_LAYER
    add     r8, [r12 + G_ST_VA]
    mov     [rdx + 0x178], r8                   ; conv_st0[gdn_idx]
    add     r8, ST_CONV1_OFF
    mov     [rdx + 0x180], r8                   ; conv_st1[gdn_idx] (free tail of G_ST_VA!)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va ([+16]=B, [+24]=conv_parity)
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL32
    call    add_patch
    ; NOTE: add_patch clobbers rax and preserves rdi (= qmd_ptr)!
    mov     esi, PT_GDN_BYPASS_WY
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np5
    mov     edi, 7
    call    mark_prof                           ; mark 7: after L0 conv4+l2+gates
.np5:
%endif

    ; 8a (Q4 / Q20b): Chunkwise WY Stage 1 (384 CTAs @ B=512!)
    EMIT_Q  k_gdn_wy_prep_32_f16_sm70, 24, 1, 128, 112, 0x5300
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8                   ; qkv_va = buf_b
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x168], r8                   ; sa_va (+128 = log2_g)
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x170], r8                   ; sb_va (beta)
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x178], r8                   ; wy_va (free buf_a scratch!)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GRID_Y_FL32_MIN1
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np_wyp
    mov     edi, 28
    call    mark_prof                           ; mark 28: after L0 wy_prep
.np_wyp:
%endif

    ; 8b (C4-v2 / Q20b): 48-CTA 8-warp HMMA.COL.ROW WY recurrence (S in regs, 34KB SMEM, <8.5KB loop!)
    EMIT_Q  k_gdn_wy_recur_32_v2_f16_sm70, 24, 2, 256, 128, 0x8800
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; wy_va
    mov     r8, r15
    imul    r8, ST_SSM_LAYER
    add     r8, [r12 + G_ST_VA]
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x168], r8                   ; ssm_state_va[gdn_idx]
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8                   ; y_out_va = buf_y
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GDN_BYPASS_TAIL
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np_wyr
    mov     edi, 29
    call    mark_prof                           ; mark 29: after L0 wy_recur
.np_wyr:
%endif

    ; 8c (Q20b). Tail/Decode fallback (exits in <1us if B%32==0!)
    EMIT_Q  k_delta128_prefill_f16_sm70, 192, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8                   ; qkv_va
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x168], r8                   ; g_va
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x170], r8                   ; beta_va
    mov     r8, r15
    imul    r8, ST_SSM_LAYER
    add     r8, [r12 + G_ST_VA]
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x178], r8                   ; ssm_state_va[gdn_idx]
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x180], r8                   ; y_out_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np6
    mov     edi, 8
    call    mark_prof                           ; mark 8: after L0 delta128
.np6:
%endif

    ; 9 (C7 / Q20b). 4-warp rmsnorm_swiglu_heads (3,072 CTAs @ B=512, regs=32 [maxR=R27] = 100% occ!)
    EMIT_Q  k_rmsnorm_swiglu_heads_4w_f16in_q38, 6, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8                   ; y_f32
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x170], r8                   ; z_f32
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8                   ; ssm_norm
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np7
    mov     edi, 9
    call    mark_prof                           ; mark 9: after L0 rmsnorm_swiglu_heads
.np7:
%endif

    ; 10. ssm_out (5120 x 3072) -> PEER part_0!
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    xor     r9d, r9d
    call    emit_dq_and_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR  ; C6: L1_SYSMEMBAR on AR GEMM retirement!
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2  ; Q7b: write FP16 partial to PEER_PART0!
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 2
    call    record_prof_dq                          ; bucket 2: gdn_out_dq
    pop     rdx
    pop     rax
    test    r14d, r14d
    jnz     .np8
    push    rax
    mov     rax, rdx
    mov     edi, 10
    mov     esi, 9
    call    mark_prof_dq
    pop     rax
    mov     edi, 11
    call    mark_prof
.np8:
%endif

    inc     r15d                                ; gdn_idx++
    jmp     .after_seq_mix

    ; ===================== FULL ATTENTION LAYER (ebp = 0..15) =====================
.emit_full_attn:
    ; 1+2+3 (P1-3 + P1-4 + Q19b raw fallback): 3-Way Fused att_q (6144) + att_k (512) + att_v (512)!
    ;   When --decode-raw keeps weights raw, runtime-DQ into G_WF16_VA+0 (60M), +0x3C00000 (5M), +0x4100000 (5M); 0 QMDs when OFF!
    mov     dword [rsp + 40], 0                     ; qt_packed
%ifdef PROFILE_QMD
    mov     qword [rel g_prof_tmp_dq], 0
%endif
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .aq_std_path
    cmp     ecx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .aq_std_path
    cmp     ecx, QT_VFP6_RD32
    je      .aq_rd32_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .aq_std_path
    mov     rcx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     rcx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 32], rcx
    EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .aq_fill_cbuf
.aq_rd32_vfp6:
    mov     rcx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     rcx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 32], rcx
    EMIT_Q  k_gemm_vfp6_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .aq_fill_cbuf
.aq_std_path:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_Q * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .aq0_perm
    cmp     edi, QT_Q5K_SOA16
    je      .aq0_q5
    cmp     edi, QT_Q6K_SOA16
    je      .aq0_q6
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi                         ; W0_va = G_WF16_VA + 0
    mov     esi, 6144
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 5
    call    record_prof_dq                          ; bucket 5: att_q_dq
%endif
    jmp     .aq0_done
.aq0_q5:
    or      dword [rsp + 40], 1
    jmp     .aq0_perm
.aq0_q6:
    or      dword [rsp + 40], 2
.aq0_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx
.aq0_done:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_K * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .aq1_perm
    cmp     edi, QT_Q5K_SOA16
    je      .aq1_q5
    cmp     edi, QT_Q6K_SOA16
    je      .aq1_q6
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x3C00000                          ; +60 MiB (6144 * 5120 * 2)
    mov     [rsp + 24], rdi                         ; W1_va
    mov     esi, 512
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 7
    call    record_prof_dq                          ; bucket 7: att_kv_dq (32x 512x5120)
%endif
    jmp     .aq1_done
.aq1_q5:
    or      dword [rsp + 40], (1 << 8)
    jmp     .aq1_perm
.aq1_q6:
    or      dword [rsp + 40], (2 << 8)
.aq1_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx
.aq1_done:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_V * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .aq2_perm
    cmp     edi, QT_Q5K_SOA16
    je      .aq2_q5
    cmp     edi, QT_Q6K_SOA16
    je      .aq2_q6
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x4100000                          ; +65 MiB (60M + 5M)
    mov     [rsp + 32], rdi                         ; W2_va
    mov     esi, 512
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 7
    call    record_prof_dq                          ; bucket 7: att_kv_dq (32x 512x5120)
%endif
    jmp     .aq2_done
.aq2_q5:
    or      dword [rsp + 40], (1 << 16)
    jmp     .aq2_perm
.aq2_q6:
    or      dword [rsp + 40], (2 << 16)
.aq2_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 32], rcx
.aq2_done:

    EMIT_Q  k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70, 80, 1, 256, 192, 0xc400
.aq_fill_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                       ; Y0_va = ACT_BUFA_OFF (att_q [B, 6144])
    mov     r8,  [rsp + 16]
    mov     [rdx + 0x168], r8                       ; W0_va
    lea     r8,  [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                       ; X_va  = ACT_XF16_OFF
    lea     r8,  [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                       ; state_va
    mov     dword [rdx + 0x180], 7168               ; M_total = 6144 + 512 + 512
    mov     dword [rdx + 0x184], 5120               ; K = 5120
    mov     dword [rdx + 0x188], 0                  ; ldX_bytes = 0 -> K * 2
    mov     dword [rdx + 0x18c], 0                  ; out_flag = 0 (FP32 write -> direct-head sk_head_va=0 SAFE!)
    mov     dword [rdx + 0x190], 6144               ; ldY0 = 6144
    mov     dword [rdx + 0x194], 0                  ; swizzle_xy = 0
    lea     r8,  [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r8                       ; sk_part_va (10 MiB)
    mov     qword [rdx + 0x1a0], 0                  ; sk_head_va = 0 (direct-head, SAFE since out_flag==0!)
    lea     r8,  [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r8                       ; sk_ctr_va (320 B self-resetting!)
    mov     dword [rdx + 0x1b0], 48                 ; bm_split1 = 6144 / 128
    mov     dword [rdx + 0x1b4], 52                 ; bm_split2 = 6656 / 128
    mov     r8,  [rsp + 24]
    mov     [rdx + 0x1b8], r8                       ; W1_va
    lea     r8,  [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1c0], r8                       ; Y1_va = ACT_BUFC_OFF (att_k [B, 512])
    mov     dword [rdx + 0x1c8], 512                ; ldY1 = 512
    mov     r8d, [rsp + 40]
    mov     [rdx + 0x1cc], r8d                      ; qt_packed
    mov     r8,  [rsp + 32]
    mov     [rdx + 0x1d0], r8                       ; W2_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1d8], r8                       ; Y2_va = ACT_BUFY_OFF (att_v [B, 512])
    mov     dword [rdx + 0x1e0], 512                ; ldY2 = 512
    mov     dword [rdx + 0x1e4], 0                  ; B_imm = 0
    mov     qword [rdx + 0x1e8], 0                  ; ag_flag_va = 0 (explicitly zeroed!)
    lea     ecx, [r14d*2]                           ; ag_slot_k = 2*L (prev layer AR #2!)
    mov     [rdx + 0x1f0], ecx
    mov     [rdx + 0x1f4], r13d
%ifndef DUMP_DF2_TAPS
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_0_OFF
    mov     edx, 0x1e8
    call    add_sp_cons_meta
%endif
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .npa2
    mov     rax, [rel g_prof_tmp_dq]
    mov     edi, 20
    mov     esi, 31
    call    mark_prof_dq                            ; mark 20: after L3 att_q+k+v dq (or == mark 31)
    mov     edi, 21
    call    mark_prof                               ; mark 21: after L3 fused att_qkv
    mov     ecx, [rel g_prof_marks + 21*4]
    mov     [rel g_prof_marks + 22*4], ecx          ; mark 22 == mark 21 (0 separate k+v!)
.npa2:
%endif

    ; 4: KV cache write (when --kv-fp4-nope or --kv-q8 active, skip 4K-bounded FP16 G_KV_VA!)
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pf_do_kvfp4
    cmp     dword [rel g_kv_q8], 0
    jne     .pf_do_kvq8
    EMIT_Q  k_kv_norm_rope_256_sm70, 2, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8                   ; k_f32_va ([B, 512])
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8                   ; v_f32_va ([B, 512])
    mov     r8, rbp
    imul    r8, KV_LAYER_BYTES
    add     r8, [r12 + G_KV_VA]
    mov     [rdx + 0x170], r8                   ; kv_k_f16_va
    add     r8, KV_V_OFF
    mov     [rdx + 0x178], r8                   ; kv_v_f16_va
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x188], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x190], r8                   ; rope_sin_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x198], r8                   ; state_va
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL4
    call    add_patch
    jmp     .pf_kv_wr_done
.pf_do_kvq8:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pf_do_kvk8v4_emit
    EMIT_Q  k_kv_write_q8_0_64_sm70, 2, 1, 128, 48, 0x400
    jmp     .pf_do_kvq8_args
.pf_do_kvk8v4_emit:
    EMIT_Q  k_kv_write_k8v4_sm70, 2, 1, 128, 48, 0x400
.pf_do_kvq8_args:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8                   ; k_in_f32_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8                   ; v_in_f32_va
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8                   ; k_norm_va (fused K-norm + RoPE64!)
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8                   ; rope_sin_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a8], r8                   ; state_va
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .pf_do_kvq8_patch
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1b8], r8                   ; v_center_va ([2, 256] f32; 0 -> uncentered)
.pf_do_kvq8_patch:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .pf_kv_wr_done
.pf_do_kvfp4:
    EMIT_Q  k_pr7_kv_pack_fp4_nope_sm70, 2, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8                   ; k_in_f32_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8                   ; v_in_f32_va
    mov     esi, 0x170
    call    fill_kv_fp4_ptrs                    ; 0x170..0x198: k_rope/sc, k_nope/sc, v/sc
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8                   ; state_va
    mov     dword [rdx + 0x1a8], 0
    mov     dword [rdx + 0x1ac], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b0], r8                   ; k_norm_va (fused K-norm + RoPE64!)
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b8], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1c0], r8                   ; rope_sin_va
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1c8], r8                   ; v_center_va ([2, 256] f32; 0 -> uncentered)
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
.pf_kv_wr_done:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .npa3
    mov     edi, 23
    call    mark_prof                           ; mark 23: after L3 KV write
.npa3:
%endif

    ; 5: Br=32 2-CTA/SM D=256 Gated FA2 + Fused Q-Norm/RoPE64 (native FP4-NoPE <=512K, Q8 <=256K, or FP16 <=4K)
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pf_fa2_fp4
    cmp     dword [rel g_kv_q8], 0
    jne     .pf_fa2_q8
    EMIT_Q  k_attn_gate_256_fa2_v2_32_sm70, 12, 1, 128, 128, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va ([B, 12, 256] f16)
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8                   ; qg_f32_va ([B, 6144]: raw Q + gate!)
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; q_norm_va ([256] f32)
    mov     r8, rbp
    imul    r8, KV_LAYER_BYTES
    add     r8, [r12 + G_KV_VA]
    mov     [rdx + 0x178], r8                   ; kv_k_f16_va
    add     r8, KV_V_OFF
    mov     [rdx + 0x180], r8                   ; kv_v_f16_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x190], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x198], r8                   ; rope_sin_va
    jmp     .pf_fa2_patch
.pf_fa2_q8:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pf_fa2_k8v4_emit
    EMIT_Q  k_attn_gate_256_fa2_q8_32_sm70, 12, 1, 128, 128, 0x8000
    jmp     .pf_fa2_q8_args
.pf_fa2_k8v4_emit:
    EMIT_Q  k_attn_gate_256_fa2_k8v4_32_sm70, 12, 1, 128, 128, 0x8000
.pf_fa2_q8_args:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va ([B, 12, 256] f16)
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8                   ; qg_f32_va ([B, 6144]: raw Q + gate!)
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; q_norm_va ([256] f32)
    mov     esi, 0x178
    call    fill_kv_q8_ptrs                     ; 0x178..0x190: k_q8, k_sc, v_q8/fp4, v_sc
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x198], r8                   ; state_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8                   ; rope_sin_va
    mov     dword [rdx + 0x1b0], 0              ; kv_start_imm = 0 (full causal attention)
    cmp     dword [rel g_kv_k8v4], 0
    je      .pf_fa2_patch
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1b8], r8                   ; v_mu_va ([2, 256] f32; 0 -> uncentered)
    jmp     .pf_fa2_patch
.pf_fa2_fp4:
    EMIT_Q  k_attn_gate_256_fa2_fp4_nope_32_sm70, 12, 1, 128, 128, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va ([B, 12, 256] f16)
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8                   ; qg_f32_va ([B, 6144]: raw Q + gate!)
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; q_norm_va ([256] f32)
    mov     esi, 0x178
    call    fill_kv_fp4_ptrs                    ; 0x178..0x1a0: k_rope/sc, k_nope/sc, v/sc
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a8], r8                   ; state_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b0], r8                   ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1b8], r8                   ; rope_sin_va
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1c0], r8                   ; v_mu_va ([2, 256] f32; 0 -> uncentered)
    mov     dword [rdx + 0x1c8], 0              ; kv_start_imm = 0 (full causal attention)
.pf_fa2_patch:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL32
    call    add_patch
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .npa4
    mov     edi, 24
    call    mark_prof                           ; mark 24: after L3 attn_gate_256_fa2_v2_32
.npa4:
%endif

    ; 6. attn_output (5120 x 3072) -> PEER part_0!
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    xor     r9d, r9d
    call    emit_dq_and_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR  ; C6: L1_SYSMEMBAR on AR GEMM retirement!
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2  ; Q7b: write FP16 partial to PEER_PART0!
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 6
    call    record_prof_dq                          ; bucket 6: att_o_dq
    pop     rdx
    pop     rax
    cmp     r14d, 3
    jne     .npa5
    push    rax
    mov     rax, rdx
    mov     edi, 25
    mov     esi, 24
    call    mark_prof_dq
    pop     rax
    mov     edi, 26
    call    mark_prof
.npa5:
%endif

    inc     ebp                                 ; att_idx++

    ; ===================== NVLink AllReduce #1 (part_0 -> X) =====================
.after_seq_mix:
    ; C6: Fused Barrier + 1-pass NVLink AR #1 + Residual + post_attention_norm -> x_f16!
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_f16_v2_640, 1, 1, 640, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va
    mov     [rdx + 0x168], rcx                  ; x_va
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x170], r8                   ; self_part_0
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART0_OFF
    mov     [rdx + 0x178], r9                   ; peer_part_0
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; post_attention_norm w_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va ([+16]=B, [+20]=call_seq)
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8                   ; my_flag_va   (local PEER_SYNC_OFF)
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9                   ; peer_flag_va (remote PEER_SYNC_OFF)
    mov     qword [rdx + 0x1a0], 0              ; reserved
    lea     ecx, [r14d*2 + 1]                   ; ar_slot_id = 2*L + 1 (1, 3, ..., 127)
    mov     [rdx + 0x1a8], ecx
    ; Explicitly zero tap slots & set rank (QMD safety: gpu_fill_qmd_base does NOT zero cbuf0!)
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     [rdx + 0x1c0], r13d                 ; rank (0 or 1, used by sp256!)
%ifdef DUMP_DF2_TAPS
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%else
    ; Record AR #1 in g_sp_ar_meta (L==63 rank==1 gets sp_tap_mode=4 -> PEER_XLAST_F32_OFF!)
    xor     r8d, r8d                            ; sp_tap_mode = 0
    xor     edx, edx                            ; sp_tap_va = 0
    cmp     r14d, 63
    jne     .ar1_not_l63
    test    r13d, r13d
    jz      .ar1_not_l63
    mov     rdx, [r12 + G_PEER_VA]
    add     rdx, PEER_XLAST_F32_OFF             ; GPU 1 authoritative X_f32[B-1] mirror!
    mov     r8d, 4                              ; tap_mode = 4
.ar1_not_l63:
    push    qword 0                             ; nonsp_is_b8 = 0
    mov     rdi, rax                            ; qmd_ptr
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_1_OFF                ; peer_xf16_va (odd slots -> buf 1!)
    xor     ecx, ecx                            ; nonsp_tap_va = 0
    xor     r9d, r9d                            ; nonsp_tap_mode = 0
    call    add_sp_ar_meta
    add     rsp, 8
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np9
    mov     edi, 12
    call    mark_prof                           ; mark 12: after L0 fused AR #1 + post_norm
    mov     eax, [rel g_prof_marks + 12*4]
    mov     [rel g_prof_marks + 13*4], eax      ; mark 13 == mark 12 (0 separate post_norm!)
.np9:
%endif

    ; ===================== DENSE SWIGLU FFN (all 64 layers) =====================
    ; (post_attention_norm fused into AR #1 above!)

    ; 2a. ffn_gate (8704 x 5120): native QT_VFP6_RD32 / QT_I3G128_RD32 fused Dual-SwiGLU OR QT_F16 / SOA16 / fallback DQ
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    jne     .ffn_std_path
    cmp     ecx, QT_VFP6_RD32
    je      .ffn_rd32_ok
    cmp     ecx, QT_I3G128_RD32
    jne     .ffn_std_path
.ffn_rd32_ok:
    mov     rcx, [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_FFN_UP*GSLOT_SIZE   + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np11_vfp6
    xor     eax, eax                            ; dq_qmd = 0 -> mark 14 == mark 13 (0 us DQ!)
    mov     edi, 14
    mov     esi, 13
    call    mark_prof_dq
.np11_vfp6:
%endif
    mov     rax, [rsp + 8]
    cmp     dword [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE], QT_I3G128_RD32
    je      .ffn_rd32_i3
    EMIT_Q  k_gemm_vfp6_rd32_swiglu_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .dual_fill_cbuf
.ffn_rd32_i3:
    EMIT_Q  k_gemm_i3g128_rd32_swiglu_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .dual_fill_cbuf
.ffn_std_path:
    mov     qword [rsp + 32], 0                 ; last_dq_qmd = 0 (for Q11 mark_prof_dq!)
    mov     rbx, [rsp + 8]
    add     rbx, SL_FFN_GATE * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .fg_f16
    cmp     edi, QT_Q5K_SOA16
    je      .fg_q5
    cmp     edi, QT_Q5K_Q6FMT_SOA16
    je      .fg_q5
    cmp     edi, QT_Q6K_SOA16
    je      .fg_q6
    jmp     .fg_do_dq
.fg_f16:
    mov     dword [rsp + 40], 0                 ; qt_gate = 0 (F16)
    jmp     .fg_perm
.fg_q5:
    mov     dword [rsp + 40], 1                 ; qt_gate = 1 (Q5K_4K_F32)
    jmp     .fg_perm
.fg_q6:
    mov     dword [rsp + 40], 2                 ; qt_gate = 2 (Q6K_4K_F32)
.fg_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx                     ; W_gate_va = permanent slab!
    jmp     .fg_dq_done
.fg_do_dq:
    mov     dword [rsp + 40], 0                 ; qt_gate = 0 (runtime-dequanted F16 in G_WF16_VA+0)
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi
    mov     esi, FFN_LOCAL
    mov     edx, DIM
    call    emit_dq_slot_qmd
    mov     [rsp + 32], rax                     ; last_dq_qmd
%ifdef PROFILE_QMD
    mov     edi, 3
    call    record_prof_dq                      ; bucket 3: ffn_gu_dq (gate)
%endif
.fg_dq_done:

    ; 2b. ffn_up (8704 x 5120): native QT_F16 / 4K-repacked Q5K|Q6K passthrough OR fallback DQ -> G_WF16_VA+0x5500000
    mov     rbx, [rsp + 8]
    add     rbx, SL_FFN_UP * GSLOT_SIZE
    mov     edi, [rbx + GSLOT_QTYPE]
    cmp     edi, QT_F16
    je      .fu_f16
    cmp     edi, QT_Q5K_SOA16
    je      .fu_q5
    cmp     edi, QT_Q5K_Q6FMT_SOA16
    je      .fu_q5
    cmp     edi, QT_Q6K_SOA16
    je      .fu_q6
    jmp     .fu_do_dq
.fu_f16:
    mov     dword [rsp + 44], 0                 ; qt_up = 0 (F16)
    jmp     .fu_perm
.fu_q5:
    mov     dword [rsp + 44], 1                 ; qt_up = 1 (Q5K_4K_F32)
    jmp     .fu_perm
.fu_q6:
    mov     dword [rsp + 44], 2                 ; qt_up = 2 (Q6K_4K_F32)
.fu_perm:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx                     ; W_up_va = permanent slab!
    jmp     .fu_dq_done
.fu_do_dq:
    mov     dword [rsp + 44], 0                 ; qt_up = 0 (runtime-dequanted F16 in G_WF16_VA+0x5500000)
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x5500000                      ; exact 8704 * 5120 * 2 = 85 MiB!
    mov     [rsp + 24], rdi
    mov     esi, FFN_LOCAL
    mov     edx, DIM
    call    emit_dq_slot_qmd
    mov     [rsp + 32], rax                     ; last_dq_qmd
%ifdef PROFILE_QMD
    mov     edi, 3
    call    record_prof_dq                      ; bucket 3: ffn_gu_dq (up)
%endif
.fu_dq_done:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np11
    mov     rax, [rsp + 32]
    mov     edi, 14
    mov     esi, 13
    call    mark_prof_dq                        ; mark 14: after L0 ffn_gate+up dq (0 us if both QT_F16!)
.np11:
%endif

    ; 3. P1-4 + P1-5 Dual-GEMM 256(N)x(64+64) HSK + In-Kernel atomicAdd Reduction + SwiGLU -> FP16 (0 fixup QMDs!)
    ;    Dispatches homogeneous (F16,F16) / (Q5K,Q5K) / (Q6K,Q6K) OR unified 10.39 KiB MXU kernel!
    mov     eax, [rsp + 40]                     ; qt_gate (0/1/2)
    cmp     eax, [rsp + 44]                     ; == qt_up?
    jne     .dual_mixed
    test    eax, eax
    jz      .dual_f16
    cmp     eax, 1
    je      .dual_q5q5
    lea     rsi, [rel k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70]
    jmp     .dual_emit
.dual_f16:
    lea     rsi, [rel k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70]
    jmp     .dual_emit
.dual_q5q5:
    lea     rsi, [rel k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70]
    jmp     .dual_emit
.dual_mixed:
    lea     rsi, [rel k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70]
.dual_emit:
    push    qword 0xc400
    mov     edx, 80
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 192
    call    emit_qmd
    add     rsp, 8
.dual_fill_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va (disjoint from X_va!)
    mov     r8, [rsp + 16]
    mov     [rdx + 0x168], r8                   ; W_gate_va
    lea     r9, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r9                   ; X_va (read-only!)
    lea     r9, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r9                   ; state_va
    mov     dword [rdx + 0x180], FFN_LOCAL      ; M = 8704
    mov     dword [rdx + 0x184], DIM            ; K = 5120
    mov     dword [rdx + 0x188], (DIM * 2)      ; ldX_bytes = 10240
    mov     dword [rdx + 0x18c], 0              ; ldY = 0 -> M
    mov     r8, [rsp + 24]
    mov     [rdx + 0x190], r8                   ; W_up_va
    lea     r9, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r9                   ; sk_part_va (10 MiB)
    lea     r9, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1a0], r9                   ; sk_head_va (<10 MiB inside 17 MiB)
    lea     r9, [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r9                   ; sk_ctr_va (320 B, self-resetting!)
    mov     ecx, [rsp + 40]
    mov     [rdx + 0x1b0], ecx                  ; qt_gate (0=F16, 1=Q5K_Q6FMT_SOA16, 2=Q6K_SOA16)
    mov     ecx, [rsp + 44]
    mov     [rdx + 0x1b4], ecx                  ; qt_up   (0=F16, 1=Q5K_Q6FMT_SOA16, 2=Q6K_SOA16)
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0              ; B_imm = 0
    mov     qword [rdx + 0x1c0], 0              ; ag_flag_va = 0 (explicitly zeroed!)
    lea     ecx, [r14d*2 + 1]                   ; ag_slot_k = 2*L + 1 (this layer AR #1!)
    mov     [rdx + 0x1c8], ecx
    mov     [rdx + 0x1cc], r13d                 ; my_rank
%ifndef DUMP_DF2_TAPS
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_1_OFF
    mov     edx, 0x1c0
    call    add_sp_cons_meta
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np12
    mov     edi, 15
    call    mark_prof                           ; mark 15: after L0 dual_gemm + fixup
    mov     eax, [rel g_prof_marks + 15*4]
    mov     [rel g_prof_marks + 30*4], eax      ; mark 30 == mark 15
    mov     [rel g_prof_marks + 16*4], eax      ; mark 16 == mark 15 (0 separate swiglu!)
.np12:
%endif

    ; 5. ffn_down (5120 x 8704) reading SwiGLU FP16 from ACT_BUFB_OFF -> PEER part_1!
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART1_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFB_OFF
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    xor     r9d, r9d
    call    emit_dq_and_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR  ; C6: L1_SYSMEMBAR on ffn_down retirement (64x)
    cmp     r14d, 63
    je      .ffn_down_f32
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2  ; Q7b: write FP16 partial to PEER_PART1!
.ffn_down_f32:
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 4
    call    record_prof_dq                          ; bucket 4: ffn_down_dq
    pop     rdx
    pop     rax
    test    r14d, r14d
    jnz     .np13
    push    rax
    mov     rax, rdx
    mov     edi, 17
    mov     esi, 16
    call    mark_prof_dq                            ; mark 17: after L0 ffn_down dq
    pop     rax
    mov     edi, 18
    call    mark_prof                           ; mark 18: after L0 ffn_down gemm
.np13:
%endif

    ; 6. NVLink AllReduce #2 (part_1 -> X)
    cmp     r14d, 63
    je      .ar2_last_layer
%ifdef DUMP_DF2_TAPS
    mov     edi, r14d
    call    tap_slot_for_layer
    test    eax, eax
    js      .ar2_notap
    push    rax
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 8]                       ; shifted +8 due to push rax!
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 16]                      ; shifted +8 due to push rax!
    add     r8, 256
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 8]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1a8], ecx
    pop     rcx                                 ; slot_idx 0..14
    test    r13d, r13d
    jnz     .ar2_tap_r1
    imul    rcx, 20480
    add     rcx, [rel g_tap_dump_va]
    mov     [rdx + 0x1b0], rcx
    mov     dword [rdx + 0x1b8], 1
    mov     dword [rdx + 0x1bc], 307200
    jmp     .ar2_tap_p
.ar2_tap_r1:
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
.ar2_tap_p:
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .ar2_done
.ar2_notap:
%endif
    cmp     dword [rel df2_enabled], 0
    je      .ar2_fast640
    mov     edi, r14d
    call    df2_is_tap_layer
    test    eax, eax
    jz      .ar2_fast640
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 8]
    add     r8, 256
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1a8], ecx
    push    rax
    push    rdx
    mov     edi, r14d
    mov     esi, r13d
    call    df2_tap_info
    mov     r8, rax
    mov     r9d, edx
    pop     rdx
    pop     rax
    mov     [rdx + 0x1b0], r8
    mov     [rdx + 0x1b8], r9d
    xor     ecx, ecx
    test    r9d, r9d
    jz      .ar2_df2_st0
    mov     ecx, 51200
.ar2_df2_st0:
    mov     [rdx + 0x1bc], ecx
    mov     [rdx + 0x1c0], r13d                 ; rank (0 or 1, used by sp256!)
%ifdef DUMP_DF2_TAPS
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%else
    ; Compute SP-TP native peer-mapped DF2 tap destination & mode:
    ;   L=5  -> gpu0.DF2_TAP+0     (mode 1 on BOTH ranks!)
    ;   L=19 -> gpu0.DF2_TAP+20480 (mode 1 on BOTH ranks!)
    ;   L=33 -> rank0: gpu0.DF2_TAP+40960 (mode 2), rank1: gpu1.DF2_TAP+0 (mode 3) + cross-copy QMD!
    ;   L=47 -> gpu1.DF2_TAP+10240 (mode 1 on BOTH ranks!)
    ;   L=61 -> gpu1.DF2_TAP+30720 (mode 1 on BOTH ranks!)
    mov     rcx, r8                             ; nonsp_tap_va = r8
    ; r9d already = nonsp_tap_mode
    mov     rdx, r8                             ; default sp_tap_va = nonsp_tap_va (exact for L=33!)
    mov     r8d, r9d                            ; default sp_tap_mode = nonsp_tap_mode (exact for L=33!)
    cmp     r14d, 5
    je      .sp_df2_l5
    cmp     r14d, 19
    je      .sp_df2_l19
    cmp     r14d, 47
    je      .sp_df2_l47
    cmp     r14d, 61
    je      .sp_df2_l61
    jmp     .sp_df2_rec                         ; L == 33
.sp_df2_l5:
    mov     rdx, [rel g_dev + G_DF2_AUX_VA]
    add     rdx, DF2_TAP_OFF
    mov     r8d, 1
    jmp     .sp_df2_rec
.sp_df2_l19:
    mov     rdx, [rel g_dev + G_DF2_AUX_VA]
    add     rdx, (DF2_TAP_OFF + 20480)
    mov     r8d, 1
    jmp     .sp_df2_rec
.sp_df2_l47:
    mov     rdx, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    add     rdx, (DF2_TAP_OFF + 10240)
    mov     r8d, 1
    jmp     .sp_df2_rec
.sp_df2_l61:
    mov     rdx, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    add     rdx, (DF2_TAP_OFF + 30720)
    mov     r8d, 1
.sp_df2_rec:
    push    rax                                 ; preserve AR #2 qmd_ptr for L33 check!
    push    qword 1                             ; nonsp_is_b8 = 1 (tap layer uses b8_sm70 when B<=256!)
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_0_OFF                ; even slot -> buf 0!
    call    add_sp_ar_meta
    add     rsp, 8
    pop     rax                                 ; AR #2 qmd_ptr

    ; Layer 33 ONLY: emit k_df2_l33_sp_tap_copy_sm70 (bypassed via DEP0 when B<=256!)
    cmp     r14d, 33
    jne     .ar2_done
    lea     rcx, [rel g_l33_ar2_qmd]
    mov     [rcx + r13*8], rax                  ; save L33 AR #2 QMD ptr for DEP0 bypass!
    EMIT_Q  k_df2_l33_sp_tap_copy_sm70, 160, 1, 320, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                  ; src_x_va = local ACT_X_OFF
    test    r13d, r13d
    jnz     .l33_dst_r1
    mov     r8, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF                     ; rank 0 copies hi-2560 -> gpu1.DF2_TAP + 0
    jmp     .l33_dst_ok
.l33_dst_r1:
    mov     r8, [rel g_dev + G_DF2_AUX_VA]
    add     r8, (DF2_TAP_OFF + 40960)           ; rank 1 copies lo-2560 -> gpu0.DF2_TAP + 40960
.l33_dst_ok:
    mov     [rdx + 0x168], r8                   ; dst_peer_tap_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x170], r8                   ; state_va
    mov     [rdx + 0x178], r13d                 ; rank
%endif
    jmp     .ar2_done
.ar2_fast640:
    ; C6: Fused Barrier + 1-pass NVLink AR #2 + Residual + Layer(L+1) attn_norm -> x_f16!
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_f16_v2_640, 1, 1, 640, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va (for Layer L+1!)
    mov     [rdx + 0x168], rcx                  ; x_va
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8                   ; self_part_1
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9                   ; peer_part_1
    mov     r8, [rsp + 8]
    add     r8, 256                             ; next layer (L+1) slots!
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; next layer attn_norm w_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va ([+16]=B, [+20]=call_seq)
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8                   ; my_flag_va   (local PEER_SYNC_OFF)
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9                   ; peer_flag_va (remote PEER_SYNC_OFF)
    mov     qword [rdx + 0x1a0], 0              ; reserved
    lea     ecx, [r14d*2 + 2]                   ; ar_slot_id = 2*L + 2 (2, 4, ..., 126)
    mov     [rdx + 0x1a8], ecx
    ; Explicitly zero tap slots & set rank (QMD safety: gpu_fill_qmd_base does NOT zero cbuf0!)
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     [rdx + 0x1c0], r13d                 ; rank (0 or 1, used by sp256!)
%ifdef DUMP_DF2_TAPS
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%else
    push    qword 0                             ; nonsp_is_b8 = 0
    mov     rdi, rax
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_XF16_0_OFF                ; even slot -> buf 0!
    xor     edx, edx                            ; sp_tap_va = 0
    xor     ecx, ecx                            ; nonsp_tap_va = 0
    xor     r8d, r8d                            ; sp_tap_mode = 0
    xor     r9d, r9d                            ; nonsp_tap_mode = 0
    call    add_sp_ar_meta
    add     rsp, 8
%endif
    jmp     .ar2_done
.ar2_last_layer:
    ; P2 Stage 1: Layer 63 Final 1-Token FP32 AllReduce (20 KiB instead of 10 MiB, slot 128!)
    EMIT_Q  k_nvlink_ar_last_tok_f32_sm70, 5, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x170], r9
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x188], r8                   ; my_flag_va   (local PEER_SYNC_OFF)
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x190], r9                   ; peer_flag_va (remote PEER_SYNC_OFF)
    mov     dword [rdx + 0x198], 128            ; ar_slot_id = 128
    mov     qword [rdx + 0x1a0], 0              ; peer_x_va = 0 (patched to gpu1.PEER_XLAST when SP-TP!)
    mov     dword [rdx + 0x1a8], 0              ; sp_mode = 0   (patched to 2 on GPU 0 when SP-TP!)
    lea     rcx, [rel g_l63_ar2_qmd]
    mov     [rcx + r13*8], rax
.ar2_done:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .np14
    mov     edi, 19
    call    mark_prof                           ; mark 19: after L0 fused AR #2 + L1 attn_norm
.np14:
    cmp     r14d, 2
    jne     .np14_l2
    mov     edi, 31
    call    mark_prof                           ; mark 31: after L2 AR #2 + L3 attn_norm (start of L3!)
.np14_l2:
    cmp     r14d, 63
    jne     .np15
    mov     edi, 27
    call    mark_prof                           ; mark 27: end of all 64 layers!
.np15:
%endif

    inc     r14d
    cmp     r14d, 64
    jl      .l_lp

    ; ===================== TAIL: output_norm + LM-head + 2-stage Argmax =====================
    ; 1+2+3 (P3-6 + Q19a-2): Fused RMSNorm(5120) + 96-bit Planar Q6_K B=1 LM-Head + Stage-1 Argmax (781 us vs 919 us!)
    ;   Consumes exact same Planar Q6_K q38_gpu_lmhead buffer (+0 MiB VRAM), -2 QMDs, 100% FP32 exact!
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .pf_tail_diamond
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I3G128_RD32
    je      .init_fail
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I4G64_RD32
    je      .init_fail
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_VFP6_RD32
    je      .init_fail
    cmp     dword [rel g_decode_compact], 0
    jne     .pf_tail_q22b
    EMIT_Q  k_rmsnorm_lmhead_argmax_planar_sm70, 240, 1, 128, 64, 0x5100
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_AM_VAL_OFF]
    mov     [rdx + 0x160], r8                   ; part_val_va ([256] f32)
    lea     r8, [rcx + ACT_AM_IDX_OFF]
    mov     [rdx + 0x168], r8                   ; part_idx_va ([256] u32)
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; w_planar_va
    mov     [rdx + 0x178], rcx                  ; x_f32_va = ACT_X_OFF ([B, 5120] f32 -> reads row B-1!)
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; norm_w_va ([5120] f32)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va ([+16] = B)
    mov     dword [rdx + 0x190], VOCAB_HALF     ; M = 124160
    mov     dword [rdx + 0x194], 240            ; grid_x = 240

    ; 4. k_argmax_p2_q38 (writes {f32 max_val, u32 global_tok_id} to CTRL_OUT_OFF; preserves rax!)
    EMIT_Q  k_argmax_p2_q38, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_AM_VAL_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_AM_IDX_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x170], r8
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF                     ; vocab_off = 0 (GPU 0) or 124160 (GPU 1)
    mov     [rdx + 0x178], r8d
    jmp     .pf_tail_done
.pf_tail_q22b:
    ; Q22b: --decode-compact prefill tail uses Q6K_RD32 lm_head (~550 us vs 781 us!)
    EMIT_Q  k_rmsnorm_last_f32_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8

    EMIT_Q  k_q19_f32_to_f16_5120_sm70, 1, 1, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8

    EMIT_Q  k_lmhead_b8_hmma_q6k_rd32_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    lea     rcx, [rel g_pf_lmh_qmd]
    mov     [rcx + r13*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    jmp     .pf_tail_done
.pf_tail_diamond:
    ; DIAMOND QT_I8G64_RD32 Prefill tail: RMSNorm -> F16 -> k_gemv_bn8_hmma_i8g64 -> k_warp_bitonic_top16_merge!
    EMIT_Q  k_rmsnorm_last_f32_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8

    EMIT_Q  k_q19_f32_to_f16_5120_sm70, 1, 1, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8

    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    lea     rcx, [rel g_pf_lmh_qmd]
    mov     [rcx + r13*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8                   ; out_pair_va [1, 320] {f32, u32}
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_i8g64_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    mov     qword [rdx + 0x178], 0
    mov     qword [rdx + 0x180], 0              ; state_va = 0 -> B_imm = 1
    mov     qword [rdx + 0x188], 0              ; logits_out_va = 0 (ZERO logits traffic!)
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d                  ; vocab_off
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1              ; x_is_f16 (ignored safely)
    mov     dword [rdx + 0x1a0], 1              ; B_imm = 1
    mov     qword [rdx + 0x1a8], 0              ; top16_val_va = 0
    mov     qword [rdx + 0x1b0], 0              ; top16_id_va  = 0
    mov     dword [rdx + 0x1b8], 0              ; M_active = 0 (full 124,160!)

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8                   ; standard {f32 val, u32 id} in CTRL_OUT_OFF!
    mov     qword [rdx + 0x170], 0
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    cmp     qword [r8 + rcx + GSLOT_VA], 0
    je      .pf_tail_done
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 1
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE
.pf_tail_done:

    ; Wire final QMD RELEASE0 -> CTRL_SEM_OFF (4W when profiling so we get end ts too!)
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    ; Pre-build static Compute Pushbuffer at CTRL_PB_OFF (8 dwords)
    mov     r8, [r12 + G_CTRL_VA]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, [r12 + G_FIRST_QMD]
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

%ifndef DUMP_DF2_TAPS
    ; Q18: Snapshot exact base_dw4 (incl. DEP_LINK & mark_prof REL0_EN) & pre-wire RELEASE1 RED_ADD 1!
    call    finalize_sp_ar_release1
    mov     edi, r13d
    call    build_async_ce_pb
%endif

    ; Flush initial BAR1 WC QMD Prefill graph writes to THIS GPU's VRAM and snapshot
    ; Layer-63 AR #2 QMD DW4/RELEASE0 once (zero WC readbacks during steady-state skip/restore).
    mfence
    lea     rcx, [rel g_l63_ar2_qmd]
    mov     rdx, [rcx + r13*8]
    test    rdx, rdx
    jz      .l63_snap_done
    mov     eax, [rdx + 4*4]
    lea     rcx, [rel g_pf_l63_orig_dw4]
    mov     [rcx + r13*4], eax
    mov     eax, [rdx + QMD_REL0_ADDR_LO_OFF]
    lea     rcx, [rel g_pf_l63_orig_rel0_lo]
    mov     [rcx + r13*4], eax
    mov     eax, [rdx + QMD_REL0_ADDR_HI_OFF]
    lea     rcx, [rel g_pf_l63_orig_rel0_hi]
    mov     [rcx + r13*4], eax
    mov     eax, [rdx + QMD_REL0_PAYLOAD_OFF]
    lea     rcx, [rel g_pf_l63_orig_rel0_pay]
    mov     [rcx + r13*4], eax
    inc     dword [rel g_pf_l63_snap_ok]
.l63_snap_done:
    mov     rax, [r12 + G_LAST_QMD]
    mov     eax, [rax + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; Symmetric B<=8/SPEC host perm_lut remap gate (both ranks & LM-head qtype checked)
    mov     dword [rel g_b8_host_remap_active], 0
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .b8_remap_cfg_done
    cmp     dword [rel g_b8_perm_lut_ready], 0
    je      .b8_remap_cfg_done
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .b8_remap_cfg_done
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .b8_remap_cfg_done
    cmp     qword [rel st_gpu_perm_lut + GSLOT_SIZE + GSLOT_VA], 0
    je      .b8_remap_cfg_done
    mov     dword [rel g_b8_host_remap_active], 1
.b8_remap_cfg_done:
    mov     dword [rel g_building_b8], 1
.b8_mode_lp:
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    cmp     dword [rel g_building_b8], 1
    jne     .b8_init_spec
    mov     dword [r12 + G_B8_NQMD], 0
    mov     dword [r12 + G_B8_NPATCH], 0
    mov     rax, [r12 + G_ACT_VA]
    add     rax, ACT_STATE_OFF
    mov     [rel g_cur_state_va], rax
    jmp     .b8_init_done
.b8_init_spec:
    mov     dword [r12 + G_SPEC_NQMD], 0
    mov     dword [r12 + G_SPEC_NPATCH], 0
    mov     rax, [r12 + G_ACT_VA]
    add     rax, ACT_STATE_OFF
    mov     [rel g_cur_state_va], rax
.b8_init_done:

    call    emit_embed_q38
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel q38_gpu_embd]
    mov     rcx, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx
    mov     rcx, [rel g_cur_state_va]
    mov     [rdx + 0x178], rcx
    mov     dword [rdx + 0x180], 1
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    mov     rdi, [rel g_cur_state_va]
    call    emit_rope_fp64_if_enabled
%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof
%endif

    xor     r14d, r14d
    xor     r15d, r15d
    xor     ebp, ebp

.b8_l_lp:
    mov     rax, r13
    shl     rax, 6
    add     rax, r14
    shl     rax, 8
    lea     rcx, [rel q38_gpu_layers]
    add     rcx, rax
    mov     [rsp + 8], rcx

    test    r14d, r14d
    jnz     .b8_skip_l0norm
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    cmp     dword [rel g_building_b8], 1
    jne     .b8_skip_save_l0
    mov     [r12 + G_B8_L0_NORM_QMD], rax
.b8_skip_save_l0:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif
.b8_skip_l0norm:

    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .b8_full_attn

    ; ===================== B<=8 GDN LAYER (r15 = 0..47) =====================
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .b8_gdn_qkv_unfused
    cmp     ecx, QT_VFP6_RD32
    je      .b8_gdn_qkv_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .b8_gdn_qkv_unfused
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 256, 1, 256, 64, 0x2400
%endif
    jmp     .b8_gdn_qkv_cbuf
.b8_gdn_qkv_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
.b8_gdn_qkv_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; Y0_va = gdn_qkv [B, 5120]
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_QKV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; W0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], 8192           ; M_total = 5120 + 3072
    mov     dword [rdx + 0x184], 5120           ; K = 5120
    mov     dword [rdx + 0x188], 5120           ; ldY0 = 5120
    mov     dword [rdx + 0x18c], 0              ; out_flag = FP32
    mov     dword [rdx + 0x190], 160            ; bm_split1 = 5120 / 32
    mov     dword [rdx + 0x194], 0              ; bm_split2 = 0 (2-way)
    mov     dword [rdx + 0x198], 1              ; B_imm
    mov     r8, [r9 + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8                   ; W1_va
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8                   ; Y1_va = gdn_gate [B, 3072]
    mov     dword [rdx + 0x1b0], 3072           ; ldY1 = 3072
    mov     dword [rdx + 0x1b4], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_gdn_qkv_done
    mov     edi, 3
    call    mark_prof
    mov     edi, 5
    call    mark_prof
%endif
    jmp     .b8_gdn_qkv_done
.b8_gdn_qkv_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_QKV * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p1
    mov     edi, 3
    call    mark_prof
.b8_p1:
%endif

    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 3072
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p2
    mov     edi, 5
    call    mark_prof
.b8_p2:
%endif
.b8_gdn_qkv_done:

    ; 1-QMD Fused 24-V-Head Gated DeltaNet Micro-Megakernel (96 CTAs x 256 thr, 64 regs, 11 KiB SMEM)
    EMIT_Q  k_gdn_decode_fused_b8_sm70, 96, 1, 256, 64, 0x2C00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFY_OFF]            ; 0x160 out_f16_va (disjoint from ACT_XF16_OFF!)
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_XF16_OFF]            ; 0x168 x_f16_va
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]            ; 0x170 qkv_in_va
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFC_OFF]            ; 0x178 z_f32_va
    mov     [rdx + 0x178], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r9 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     r8, [r9 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r9 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8
    mov     r8, r15
    imul    r8, ST_CONV_LAYER
    add     r8, [r12 + G_ST_VA]
    mov     [rdx + 0x1b0], r8                   ; conv_st0_va
    mov     r9, r8
    add     r9, ST_CONV1_OFF                    ; normal: conv_st1_va
    xor     r10d, r10d                          ; normal: kv_post_va = 0
    xor     r11d, r11d                          ; normal: gb_log_va  = 0
    cmp     dword [rel g_building_b8], 2
    jne     .b8_q23gdn_norm
    mov     r9, r15
    imul    r9, MECHD_LAYER_STRIDE
    add     r9, [r12 + G_DF2_AUX_VA]
    add     r9, DF2_MECHD_OFF
    lea     r10, [r9 + MECHD_KVPOST_OFF]        ; Mech-D: kv_post_va
    lea     r11, [r9 + MECHD_GBLOG_OFF]         ; Mech-D: gb_log_va
    add     r9, MECHD_CONVH_OFF                 ; Mech-D: conv_hist_va
.b8_q23gdn_norm:
    mov     [rdx + 0x1b8], r9
    mov     r8, r15
    imul    r8, ST_SSM_LAYER
    add     r8, [r12 + G_ST_VA]
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x1c0], r8                   ; ssm_state_va
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c8], r8                   ; qk_buf_va (64 KiB L2 scratch)
    lea     r8, [rcx + ACT_Q23_GDN_SYNC_OFF]
    mov     [rdx + 0x1d0], r8                   ; sync_va (10 KiB L2 sync scratch)
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1d8], r8                   ; state_va
    mov     [rdx + 0x1e0], r10
    mov     [rdx + 0x1e8], r11
    mov     [rdx + 0x1f0], r15d                 ; gdn_layer_id (0..47)
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_q23p6
    ; Idempotently bind marks 6..9 to the single fused GDN QMD (ensure_prof_ts reuses same slot!):
    ; -> msg_pb8_ab (6-5) reports full 48x fused GDN time; 7-6, 8-7, 9-8 cleanly report 0 us (no underflow!)
    mov     edi, 6
    call    mark_prof
    mov     edi, 7
    call    mark_prof
    mov     edi, 8
    call    mark_prof
    mov     edi, 9
    call    mark_prof
.b8_q23p6:
%endif

    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFY_OFF                   ; read disjoint fused GDN output!
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p7
    mov     edi, 11
    call    mark_prof
.b8_p7:
%endif
    inc     r15d
    jmp     .b8_after_seq

    ; ===================== B<=8 FULL ATTENTION LAYER (ebp = 0..15) =====================
.b8_full_attn:
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .b8_att_qkv_unfused
    cmp     ecx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .b8_att_qkv_unfused
    cmp     ecx, QT_VFP6_RD32
    je      .b8_att_qkv_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .b8_att_qkv_unfused
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 224, 1, 256, 64, 0x2400
%endif
    jmp     .b8_att_qkv_cbuf
.b8_att_qkv_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
.b8_att_qkv_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; Y0_va = att_q [B, 6144]
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; W0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], 7168           ; M_total = 6144 + 512 + 512
    mov     dword [rdx + 0x184], 5120           ; K = 5120
    mov     dword [rdx + 0x188], 6144           ; ldY0 = 6144
    mov     dword [rdx + 0x18c], 0              ; out_flag = FP32
    mov     dword [rdx + 0x190], 192            ; bm_split1 = 6144 / 32
    mov     dword [rdx + 0x194], 208            ; bm_split2 = (6144 + 512) / 32
    mov     dword [rdx + 0x198], 1              ; B_imm
    mov     r8, [r9 + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8                   ; W1_va = att_k
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8                   ; Y1_va = att_k [B, 512]
    mov     dword [rdx + 0x1b0], 512            ; ldY1 = 512
    mov     dword [rdx + 0x1b4], 512            ; ldY2 = 512
    mov     r8, [r9 + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8                   ; W2_va = att_v
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1c0], r8                   ; Y2_va = att_v [B, 512]
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_att_qkv_done
    mov     edi, 21
    call    mark_prof
    mov     edi, 22
    call    mark_prof
%endif
    jmp     .b8_att_qkv_done
.b8_att_qkv_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_Q * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 6144
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa1
    mov     edi, 21
    call    mark_prof
.b8_pa1:
%endif

    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_K * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm

    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_V * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFY_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa2
    mov     edi, 22
    call    mark_prof
.b8_pa2:
%endif
.b8_att_qkv_done:

    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .b8_attn_kvfp4
    cmp     dword [rel g_kv_q8], 0
    jne     .b8_attn_kvq8

    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 14, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, rbp
    imul    r8, KV_LAYER_BYTES
    add     r8, [r12 + G_KV_VA]
    mov     [rdx + 0x180], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa3
    mov     edi, 23
    call    mark_prof
.b8_pa3:
%endif

    ; Q15b-hardened: Split-K=32 FlashDecoding (384 CTAs 1-wave -> zero long-context regression!)
    EMIT_Q  k_attn_gate_256_splitk_b8_sm70, 12, 32, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, rbp
    imul    r8, KV_LAYER_BYTES
    add     r8, [r12 + G_KV_VA]
    mov     [rdx + 0x170], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x178], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8

    EMIT_Q  k_attn_gate_256_splitk_red_sm70, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .b8_attn_kv_done

.b8_attn_kvq8:
    ; DIAMOND Q8_0_64 KV: default 1-QMD fused Q-RMSNorm+RoPE64 (ctaid.x=0..11) +
    ; K-RMSNorm+RoPE64+Q8_0_64 KV write (ctaid.x=12..13) [-16 QMDs, 0 ULP drift].
    ; --no-b1-qmd-trim restores legacy 2-QMD unfused path for single-binary A/B.
    cmp     dword [rel g_kv_k8v4], 0
    jne     .b8_attn_kvq8_unfused
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .b8_attn_kvq8_unfused
    EMIT_Q  k_qk_norm_rope_kv_write_q8_0_64_sm70, 14, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1b8], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c0], r8
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1c8], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .b8_pa3_q8_prof
.b8_attn_kvq8_unfused:
    ; 1. Q-only RMSNorm + RoPE64 (grid_x = 12 -> NEVER touches G_KV_VA!)
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    ; 2. Fused K-RMSNorm + RoPE64 + Q8_0_64 (or K8V4) KV Write (grid=(2, B, 1))
    cmp     dword [rel g_kv_k8v4], 0
    jne     .b8_kvk8v4_emit
    EMIT_Q  k_kv_write_q8_0_64_sm70, 2, 1, 128, 48, 0x400
    jmp     .b8_kvq8_wr_args
.b8_kvk8v4_emit:
    EMIT_Q  k_kv_write_k8v4_sm70, 2, 1, 128, 48, 0x400
.b8_kvq8_wr_args:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .b8_kvq8_wr_patch
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1b8], r8                   ; v_center_va ([2, 256] f32; 0 -> uncentered)
.b8_kvq8_wr_patch:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
.b8_pa3_q8_prof:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa3_q8
    mov     edi, 23
    call    mark_prof
.b8_pa3_q8:
%endif

    ; 3. Split-K FlashDecoding: optional --attn-dlsa (dense bypass + sparse path), legacy --kv-fp16q,
    ;    or single-pass T14-Bc32 HMMA.884 default (62.75 KiB SMEM, 96r, sk=40)
    cmp     dword [rel g_dlsa_enabled], 0
    je      .b8_fd_nodlsa
    call    q38_dlsa_emit_b8_attn
    jmp     .b8_fd_red
.b8_fd_nodlsa:
    cmp     dword [rel g_kv_fp16q], 0
    jne     .b8_fd_fp16q
    cmp     dword [rel g_kv_k8v4], 0
    jne     .b8_fd_k8v4
    EMIT_Q  k_fa_verify_hmma_q8_0_64_sm70, 2, 40, 384, 96, 0xFB00
    mov     dword [rdx + 0x198], 40             ; split_k = 40 (static T14-Bc32, uniform 0x11 carveout)
    jmp     .b8_fd_args
.b8_fd_k8v4:
    EMIT_Q  k_fa_verify_hmma_k8v4_sm70, 2, 40, 384, 96, 0xFB00
    mov     dword [rdx + 0x198], 40             ; split_k = 40 (K8V4 T14-Bc32, uniform 0x11 carveout)
    jmp     .b8_fd_args
.b8_fd_fp16q:
    EMIT_Q  k_pr7_flash_decode_fp16q_q8kv_sm70, 4, 40, 128, 64, 0x9F00
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
    mov     dword [rdx + 0x198], 40             ; split_k = 40 (fp16q static)
.b8_fd_args:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

.b8_fd_red:
    ; 4. Split-K Online LSE Reduce + Attention Gate -> ACT_XF16_OFF
    EMIT_Q  k_flash_decode_q8_0_64_red_sm70, 12, 1, 32, 48, 0
    cmp     dword [rel g_dlsa_enabled], 0
    je      .b8_fd_red_nodlsa
    call    q38_dlsa_link_dense_to_red
.b8_fd_red_nodlsa:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40             ; split_k = 40 (static T14-Bc32 HMMA / fp16q)
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    xor     r8d, r8d
    cmp     dword [rel g_kv_k8v4], 0
    je      .b8_fd_red_nomu
    call    get_kv_v_center_layer_va
.b8_fd_red_nomu:
    mov     [rdx + 0x190], r8                   ; v_mu_va ([2, 256] f32 when --kv-k8v4; else 0)
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .b8_attn_kv_done

.b8_attn_kvfp4:
    ; Item #6d: Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 KV Cache (-41.18% KV VRAM, 512K context, full B=1..8!)
    ; 1. Q-only RMSNorm + RoPE64 (grid = (12, B, 1) -> NEVER touches G_KV_VA!)
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    ; 2. Fused K-RMSNorm + RoPE64 + Asymmetric RoPE-Q8/NoPE-FP4 KV Pack (grid = (2, B, 1))
    EMIT_Q  k_pr7_kv_pack_fp4_nope_sm70, 2, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_fp4_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 0
    mov     dword [rdx + 0x1ac], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b8], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1c0], r8
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x1c8], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    ; 3. Split-K=40 Single-Pass T14-Bc32 HMMA.884 Asymmetric FP4-NoPE FlashDecode (62.50 KiB SMEM, 96r, uniform 0x11)
    EMIT_Q  k_fa_verify_hmma_fp4_nope_sm70, 2, 40, 384, 96, 0xFA00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_fp4_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 40
    mov     dword [rdx + 0x1ac], 0
    mov     dword [rdx + 0x1b0], 0

    ; 4. Split-K Online LSE Reduce + Attention Gate -> ACT_XF16_OFF (grid = (12, B, 1))
    EMIT_Q  k_flash_decode_q8_0_64_red_sm70, 12, 1, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    call    get_kv_v_center_layer_va
    mov     [rdx + 0x190], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
.b8_attn_kv_done:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa4
    mov     edi, 24
    call    mark_prof
.b8_pa4:
%endif

    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .b8_pa5
    mov     edi, 26
    call    mark_prof
.b8_pa5:
%endif
    inc     ebp

.b8_after_seq:
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART0_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 1]
    mov     [rdx + 0x1a8], ecx
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p8
    mov     edi, 12
    call    mark_prof
.b8_p8:
%endif

    ; ===================== B<=8 DENSE SWIGLU FFN (all 64 layers) =====================
    ; Q22c: Zero-Hole Split-Lane BM=16 RD32 Fused SwiGLU (44 homogeneous layers -> 544 CTAs = 97.1% wave!)
    ; Covers (Q5K,Q5K)=33, (Q6K,Q6K)=7, (IQ4,IQ4)=4 -> 0 divergence, 100% 256B contiguous, -88 QMDs!
    mov     rdi, [rsp + 8]
    mov     eax, [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    mov     ecx, [rdi + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    mov     r8,  [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     r9,  [rdi + SL_FFN_UP*GSLOT_SIZE   + GSLOT_VA]
    xor     r10d, r10d                          ; swap_gu = 0
    mov     edx, (FFN_LOCAL / 16)               ; 544 CTAs (homog Split-Lane BM=16)
    cmp     eax, QT_VFP6_RD32
    jne     .b8_fc_chk_i3g128
    cmp     ecx, QT_VFP6_RD32
    jne     .b8_fc_chk_compact
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_vfp6_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fc_chk_i3g128:
    cmp     eax, QT_I3G128_RD32
    jne     .b8_fc_chk_compact
    cmp     ecx, QT_I3G128_RD32
    jne     .b8_fc_chk_compact
%ifdef I3G128_V2_LEGACY
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_sm70]
%else
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70]
%endif
    jmp     .b8_ffn_fused_emit
.b8_fc_chk_compact:
    cmp     dword [rel g_decode_compact], 0
    je      .b8_ffn_unfused
    cmp     eax, ecx
    jne     .b8_fc_mixed
    cmp     eax, QT_Q5K_CP
    jne     .b8_fc_chk_q6
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fc_chk_q6:
    cmp     eax, QT_Q6K_CP
    jne     .b8_fc_chk_iq4
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_q6k_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fc_chk_iq4:
    cmp     eax, QT_IQ4_CP
    jne     .b8_ffn_unfused
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_iq4_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fc_mixed:
    mov     edx, (FFN_LOCAL / 32)               ; 272 CTAs (mixed Split-Warp BM=32!)
    cmp     eax, QT_Q5K_CP
    jne     .b8_fcm_chk65
    cmp     ecx, QT_Q6K_CP
    je      .b8_fcm_56
    cmp     ecx, QT_IQ4_CP
    jne     .b8_ffn_unfused
    xchg    r8, r9                              ; w0=IQ4(up), w1=Q5K(gate), swap_gu=1
    mov     r10d, 1
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fcm_56:
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fcm_chk65:
    cmp     eax, QT_Q6K_CP
    jne     .b8_fcm_chki5
    cmp     ecx, QT_Q5K_CP
    jne     .b8_ffn_unfused
    xchg    r8, r9                              ; w0=Q5K(up), w1=Q6K(gate), swap_gu=1
    mov     r10d, 1
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70]
    jmp     .b8_ffn_fused_emit
.b8_fcm_chki5:
    cmp     eax, QT_IQ4_CP
    jne     .b8_ffn_unfused
    cmp     ecx, QT_Q5K_CP
    jne     .b8_ffn_unfused
    lea     rsi, [rel k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70]
.b8_ffn_fused_emit:
    push    r8
    push    r9
    push    r10
    push    qword 0x2400
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    pop     r10
    pop     r9
    pop     r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     rax, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], rax                  ; out_f16_va = ACT_BUFA_OFF (race-free!)
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     rax, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], rax                  ; x_f16_va = ACT_XF16_OFF
    mov     rax, [rel g_cur_state_va]
    mov     [rdx + 0x178], rax                  ; state_va
    mov     dword [rdx + 0x180], FFN_LOCAL      ; M = 8704
    mov     dword [rdx + 0x184], DIM            ; K = 5120
    mov     [rdx + 0x188], r10d                 ; swap_gu (0 or 1)
    mov     dword [rdx + 0x198], 1              ; B_imm
    mov     [rdx + 0x1a0], r9                   ; w1_va
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_pf_fok
    mov     edi, 15
    call    mark_prof
    mov     edi, 30
    call    mark_prof
    mov     edi, 16
    call    mark_prof
.b8_pf_fok:
%endif
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFA_OFF                   ; ffn_down reads fused FP16 from ACT_BUFA_OFF!
    jmp     .b8_ffn_down_go

.b8_ffn_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p9
    mov     edi, 15
    call    mark_prof
.b8_p9:
%endif

    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_UP * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p10
    mov     edi, 30
    call    mark_prof
.b8_p10:
%endif

    EMIT_Q  k_swiglu_batch_f16_q38, 17, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     rdi, rax
    mov     esi, PT_GRID_X_SWIGLU
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p11
    mov     edi, 16
    call    mark_prof
.b8_p11:
%endif
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF

.b8_ffn_down_go:
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART1_OFF
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    mov     r9d, 2
    cmp     r14d, 63
    jne     .b8_fd_go
    xor     r9d, r9d
.b8_fd_go:
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p12
    mov     edi, 18
    call    mark_prof
.b8_p12:
%endif

    cmp     r14d, 63
    je      .b8_ar2_last
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 8]
    add     r8, 256
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1a8], ecx
%ifdef DUMP_DF2_TAPS
    push    rax
    push    rdx
    mov     edi, r14d
    call    tap_slot_for_layer
    mov     ecx, eax
    pop     rdx
    pop     rax
    test    ecx, ecx
    js      .b8_ar2_notap
    test    r13d, r13d
    jnz     .b8_ar2_notap
    imul    rcx, 20480
    add     rcx, [rel g_tap_dump_va]
    mov     [rdx + 0x1b0], rcx
    mov     dword [rdx + 0x1b8], 1
    mov     dword [rdx + 0x1bc], 307200
    jmp     .b8_ar2_tapok
.b8_ar2_notap:
%endif
    push    rax
    push    rdx
    mov     edi, r14d
    mov     esi, r13d
    call    df2_tap_info
    mov     r8, rax
    mov     r9d, edx
    pop     rdx
    pop     rax
    mov     [rdx + 0x1b0], r8
    mov     [rdx + 0x1b8], r9d
    xor     ecx, ecx
    test    r9d, r9d
    jz      .b8_ar2_st0
    mov     ecx, 51200
.b8_ar2_st0:
    mov     [rdx + 0x1bc], ecx
%ifdef DUMP_DF2_TAPS
.b8_ar2_tapok:
%endif
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .b8_ar2_done
.b8_ar2_last:
    ; Layer-63 ffn_down keeps full FP32 partials (r9d=0). Default fuses AR2 + out_norm
    ; via bit-exact k_nvlink_ar_f32_res_rmsnorm_b8_sm70 (-1 QMD, -59 idle spin CTAs at B=1).
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .b8_ar2_last_unfused
    EMIT_Q  k_nvlink_ar_f32_res_rmsnorm_b8_sm70, 1, 1, 256, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     dword [rdx + 0x1a0], 128
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .b8_ar2_done
.b8_ar2_last_unfused:
    EMIT_Q  k_nvlink_allreduce_batch_add_v2, 64, 1, 256, 40, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x170], r9
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x190], r9
    mov     dword [rdx + 0x198], 128
.b8_ar2_done:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .b8_p13
    mov     edi, 19
    call    mark_prof
.b8_p13:
    cmp     r14d, 2
    jne     .b8_p14
    mov     edi, 31
    call    mark_prof
.b8_p14:
    cmp     r14d, 63
    jne     .b8_p15
    mov     edi, 27
    call    mark_prof
.b8_p15:
%endif

    inc     r14d
    cmp     r14d, 64
    jl      .b8_l_lp

    ; ===================== B<=8 TAIL: 1-pass FP16 output_norm + Pipelined HFMA2 LM-head + Argmax =====================
    cmp     dword [rel g_no_b1_qmd_trim], 0
    je      .b8_skip_out_norm
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
.b8_skip_out_norm:

    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .b8_lmh_diamond
    ; Q19a-2 Planar Q6_K Pipelined HFMA2 LM-Head (x_is_f16=1, 96 KB SMEM 0x19 -> 4 CTAs/SM = 320 CTAs/wave!)
    cmp     dword [rel g_decode_compact], 0
    jne     .b8_lmh_q22b
    EMIT_Q  k_lmhead_b8_hmma_planar_q6k_sm70, Q19_LM_VER_GRID, 1, 128, 64, 0x5500
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
    jmp     .b8_lmh_args
.b8_lmh_q22b:
    EMIT_Q  k_lmhead_b8_hmma_q6k_rd32_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
.b8_lmh_args:
    lea     rcx, [rel g_b8_lmh_qmd]
    cmp     dword [rel g_building_b8], 1
    je      .b8_save_lmh1
    lea     rcx, [rel g_spec_lmh_qmd]
.b8_save_lmh1:
    mov     [rcx + r13*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1                  ; x_is_f16 = 1!
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    push    rax
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    pop     rax
    jmp     .b8_tail_rel0

.b8_lmh_diamond:
    ; DIAMOND QT_I8G64_RD32 Decode/Verify full 248K persistent fused lm_head (0 logits HBM2 traffic!)
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    lea     rcx, [rel g_b8_lmh_qmd]
    cmp     dword [rel g_building_b8], 1
    je      .b8_save_lmh2
    lea     rcx, [rel g_spec_lmh_qmd]
.b8_save_lmh2:
    mov     [rcx + r13*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8                   ; out_pair_va [B, 320] {f32, u32}
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_i8g64_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    mov     qword [rdx + 0x178], 0
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8                   ; state_va (reads B dynamically!)
    mov     qword [rdx + 0x188], 0              ; logits_out_va = 0 (ZERO logits traffic!)
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d                  ; vocab_off
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1              ; x_is_f16 (ignored safely)
    mov     dword [rdx + 0x1a0], 1              ; B_imm
    mov     qword [rdx + 0x1a8], 0              ; top16_val_va = 0
    mov     qword [rdx + 0x1b0], 0              ; top16_id_va  = 0
    mov     dword [rdx + 0x1b8], 0              ; M_active = 0 (full 124,160!)

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    push    rax
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    pop     rax
    ; Host remaps winning greedy ID(s) via resident g_b8_perm_host_lut (-1 QMD, -1 SYSMEMBAR)
    cmp     dword [rel g_b8_host_remap_active], 0
    jne     .b8_tail_rel0
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    cmp     qword [r8 + rcx + GSLOT_VA], 0
    je      .b8_tail_rel0
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 8
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE

.b8_tail_rel0:
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    mov     r8, [r12 + G_CTRL_VA]
    mov     rdx, CTRL_PB_B8_OFF
    mov     r9, [r12 + G_B8_FIRST_QMD]
    mov     r10, [r12 + G_B8_LAST_QMD]
    cmp     dword [rel g_building_b8], 2
    jne     .b8_pb_go
    mov     rdx, CTRL_PB_SPEC_OFF
    mov     r9, [r12 + G_SPEC_FIRST_QMD]
    mov     r10, [r12 + G_SPEC_LAST_QMD]
.b8_pb_go:
    add     r8, rdx
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r9
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [r10 + QMD_REL0_PAYLOAD_OFF]
    lfence

    cmp     dword [rel df2_enabled], 0
    je      .b8_modes_done
    cmp     dword [rel g_building_b8], 1
    jne     .b8_modes_done
    mov     dword [rel g_building_b8], 2
    jmp     .b8_mode_lp
.b8_modes_done:
    cmp     dword [rel df2_enabled], 0
    je      .no_df2_graphs
    mov     rdi, [rsp + 0]
    call    build_df2_graphs
.no_df2_graphs:
    cmp     dword [r12 + G_NQMD], MAX_QMDS
    ja      .init_fail

    mov     dword [rel g_building_b8], 0

    inc     r13d
    cmp     r13d, 2
    jl      .graph_lp
.graphs_built:
    mov     dword [rel g_last_patched_B], 0
    mov     dword [rel g_last_b8_patched_B], 0
    call    df2_reset_spec_patch_cache
    mov     dword [rel g_df2_call_seq], 0
    call    q38_build_t20_graph
    call    q38_dlsa_build_rebuild_graph
    test    rax, rax
    js      .init_fail
    cmp     dword [rel g_tp1_mode], 0
    jne     .skip_vis_tp1
    call    q38_vision_init
    test    rax, rax
    js      .init_fail
.skip_vis_tp1:
    call    mg_vault_init
    test    rax, rax
    js      .init_fail
    call    ssw_init
    test    rax, rax
    js      .init_fail
    call    ssj_init
    test    rax, rax
    js      .init_fail
    call    sse_init
    test    rax, rax
    js      .init_fail
    call    q38_loop_init
    test    rax, rax
    js      .init_fail
    call    q38_pr4_init
    test    rax, rax
    js      .init_fail

%ifdef PROFILE_QMD
    mov     eax, [rel g_prof_marks + 8*4]
    mov     [rel g_prof_orig_8], eax
    mov     eax, [rel g_prof_marks + 28*4]
    mov     [rel g_prof_orig_28], eax
    mov     eax, [rel g_prof_marks + 29*4]
    mov     [rel g_prof_orig_29], eax
%endif

    cmp     dword [rel g_tp1_mode], 0
    je      .init_msg_tp2
    lea     rdi, [rel msg_eng_tp1_ok1]
    call    sys_write_str
    mov     edi, [rel g_gpu_index]
    call    sys_print_u64
    lea     rdi, [rel msg_eng_tp1_ok2]
    call    sys_write_str
    jmp     .init_msg_qmds
.init_msg_tp2:
    lea     rdi, [rel msg_eng_ok]
    call    sys_write_str
.init_msg_qmds:
    mov     rax, [rel g_dev + G_B8_FIRST_QMD]
    sub     rax, [rel g_dev + G_FIRST_QMD]
    shr     rax, 10
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_eng_b8]
    call    sys_write_str
    mov     edi, [rel g_dev + G_B8_NQMD]
    call    sys_print_u64
    cmp     dword [rel df2_enabled], 0
    je      .init_msg_end
    lea     rdi, [rel msg_eng_df2]
    call    sys_write_str
    mov     edi, [rel g_dev + G_NQMD]
    mov     rax, [rel g_dev + G_B8_FIRST_QMD]
    sub     rax, [rel g_dev + G_FIRST_QMD]
    shr     rax, 10
    sub     edi, eax
    sub     edi, [rel g_dev + G_B8_NQMD]
    call    sys_print_u64
.init_msg_end:
    lea     rdi, [rel msg_eng_end]
    call    sys_write_str

    xor     eax, eax
    jmp     .init_ret
.init_fail:
    mov     rax, -1
.init_ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_pf_patch_sem_qmd(r12 = &g_dev[rank], r13 = rank (0|1), edi = want_skip (0|1))
;   Toggles Layer-63 AR #2 QMD (g_l63_ar2_qmd[rank]) between tail-linked and
;   tail-detached (direct RELEASE0 -> CTRL_SEM_OFF), bumps G_SEM_SEQ, writes
;   the monotonic payload on the active terminal QMD, and flushes BAR1 WC via
;   mfence + uncached readback + lfence.
;   Preserves: rdi, rsi, rbp, r8..r15 (clobbers only rax, rbx, rcx, rdx).
;   Caller MUST update g_pf_tail_skipped = want_skip AFTER patching both ranks.
; ----------------------------------------------------------------------------
q38_pf_patch_sem_qmd:
    inc     qword [r12 + G_SEM_SEQ]
    test    edi, edi
    jz      .qps_norm
    lea     rcx, [rel g_l63_ar2_qmd]
    mov     rbx, [rcx + r13*8]
    test    rbx, rbx
    jz      .qps_sem_last
    cmp     dword [rel g_pf_tail_skipped], 0
    jne     .qps_skip_pay
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     rax, [r12 + G_SEM_SEQ]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    lea     rcx, [rel g_pf_l63_orig_dw4]
    mov     eax, [rcx + r13*4]
    and     eax, ~QMD_DW4_DEP_LINK
    or      eax, QMD_DW4_REL0_EN
    mov     [rbx + 4*4], eax
    jmp     .qps_flush
.qps_skip_pay:
    mov     rax, [r12 + G_SEM_SEQ]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    jmp     .qps_flush
.qps_norm:
    cmp     dword [rel g_pf_tail_skipped], 0
    je      .qps_sem_last
    lea     rcx, [rel g_l63_ar2_qmd]
    mov     rdx, [rcx + r13*8]
    test    rdx, rdx
    jz      .qps_sem_last
    lea     rcx, [rel g_pf_l63_orig_rel0_lo]
    mov     eax, [rcx + r13*4]
    mov     [rdx + QMD_REL0_ADDR_LO_OFF], eax
    lea     rcx, [rel g_pf_l63_orig_rel0_hi]
    mov     eax, [rcx + r13*4]
    mov     [rdx + QMD_REL0_ADDR_HI_OFF], eax
    lea     rcx, [rel g_pf_l63_orig_rel0_pay]
    mov     eax, [rcx + r13*4]
    mov     [rdx + QMD_REL0_PAYLOAD_OFF], eax
    lea     rcx, [rel g_pf_l63_orig_dw4]
    mov     eax, [rcx + r13*4]
    mov     [rdx + 4*4], eax
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rbx, [r12 + G_LAST_QMD]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rdx + 4*4]
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence
    ret
.qps_sem_last:
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rbx, [r12 + G_LAST_QMD]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
.qps_flush:
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence
    ret

; ----------------------------------------------------------------------------
; q38_forward_batch(rdi = tok_ids_u32_ptr, esi = B, edx = start_pos) -> eax = next_tok_id
; ----------------------------------------------------------------------------
q38_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                              ; 16B aligned; [+0]=req_skip, [+4]=eff_skip/chunk_sz

    ; Consume one-shot g_pf_skip_tail immediately so errors/early-exits/B<=8 never latch it.
    xor     eax, eax
    xchg    eax, [rel g_pf_skip_tail]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], 0

    mov     r14, rdi                            ; tok_ids_ptr
    mov     r15d, esi                           ; B
    mov     ebp, edx                            ; start_pos

    ; Project Diamond-Loop: when adapter active & effective T >= 2, route via looped B<=8 graph!
    cmp     dword [rel g_loop_active], 0
    je      .fb_no_loop
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .fb_no_loop
    cmp     r15d, 8
    jg      .fb_loop_chunk
    mov     rdi, r14
    mov     esi, r15d
    mov     edx, ebp
    call    q38_loop_forward_batch
    jmp     .fb_ret
.fb_loop_chunk:
    mov     r13d, [rel g_sampling_active]
    xor     ebx, ebx
    xor     r12d, r12d
.fb_lp_chk:
    mov     eax, r15d
    sub     eax, ebx
    jle     .fb_lp_dn
    cmp     eax, 8
    jle     .fb_lp_ok
    mov     eax, 8
.fb_lp_ok:
    xor     edx, edx
    lea     ecx, [ebx + eax]
    cmp     ecx, r15d
    jl      .fb_lp_sm
    mov     edx, r13d
.fb_lp_sm:
    mov     [rel g_sampling_active], edx
    push    rax
    lea     rdi, [r14 + rbx*4]
    mov     esi, eax
    lea     edx, [ebp + ebx]
    call    q38_loop_forward_batch
    mov     r12d, eax
    pop     rcx
    test    r12d, r12d
    js      .fb_lp_err
    add     ebx, ecx
    jmp     .fb_lp_chk
.fb_lp_dn:
    mov     [rel g_sampling_active], r13d
    mov     eax, r12d
    jmp     .fb_ret
.fb_lp_err:
    mov     [rel g_sampling_active], r13d
    mov     eax, -1
    jmp     .fb_ret
.fb_no_loop:
    ; Single-card TP=1: cap prefill chunk at TP1_MAX_PP_CHUNK (256) so 14 MiB local scratch holds exact partials
    cmp     dword [rel g_tp1_mode], 0
    je      .fb_no_tp1_chunk
    cmp     r15d, TP1_MAX_PP_CHUNK
    jle     .fb_no_tp1_chunk
    mov     r13d, [rel g_sampling_active]
    xor     ebx, ebx
    xor     r12d, r12d
.fb_tp1_lp:
    mov     eax, r15d
    sub     eax, ebx
    jle     .fb_tp1_dn
    cmp     eax, TP1_MAX_PP_CHUNK
    jle     .fb_tp1_sz
    mov     eax, TP1_MAX_PP_CHUNK
.fb_tp1_sz:
    xor     edx, edx
    mov     dword [rel g_pf_skip_tail], 1
    lea     ecx, [ebx + eax]
    cmp     ecx, r15d
    jl      .fb_tp1_sm
    mov     edx, r13d
    mov     ecx, [rsp + 0]
    mov     [rel g_pf_skip_tail], ecx
.fb_tp1_sm:
    mov     [rel g_sampling_active], edx
    mov     [rsp + 4], eax
    lea     rdi, [r14 + rbx*4]
    mov     esi, eax
    lea     edx, [ebp + ebx]
    call    q38_forward_batch
    mov     r12d, eax
    mov     ecx, [rsp + 4]
    test    r12d, r12d
    js      .fb_tp1_err
    add     ebx, ecx
    jmp     .fb_tp1_lp
.fb_tp1_dn:
    mov     [rel g_sampling_active], r13d
    mov     eax, r12d
    jmp     .fb_ret
.fb_tp1_err:
    mov     [rel g_sampling_active], r13d
    mov     eax, -1
    jmp     .fb_ret
.fb_no_tp1_chunk:
    ; Under --kv-fp4-nope: prefill graph reads/writes g_kv_fp4_va natively via
    ; k_attn_gate_256_fa2_fp4_nope_32_sm70 across 0..g_max_seq (up to 512K, exact --kv-v-center & DFlash2 taps).
    ; Chunk into <=512 only if a direct caller passes B > 512.
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .fb_no_fp4_chunk
    cmp     r15d, 512
    jle     .fb_no_fp4_chunk
    mov     r13d, [rel g_sampling_active]
    xor     ebx, ebx
    xor     r12d, r12d
.fb_fp4_lp:
    mov     eax, r15d
    sub     eax, ebx
    jle     .fb_fp4_dn
    cmp     eax, 512
    jle     .fb_fp4_sz
    mov     eax, 512
.fb_fp4_sz:
    xor     edx, edx
    mov     dword [rel g_pf_skip_tail], 1
    lea     ecx, [ebx + eax]
    cmp     ecx, r15d
    jl      .fb_fp4_sm
    mov     edx, r13d
    mov     ecx, [rsp + 0]
    mov     [rel g_pf_skip_tail], ecx
.fb_fp4_sm:
    mov     [rel g_sampling_active], edx
    mov     [rsp + 4], eax
    lea     rdi, [r14 + rbx*4]
    mov     esi, eax
    lea     edx, [ebp + ebx]
    call    q38_forward_batch
    mov     r12d, eax
    mov     ecx, [rsp + 4]
    test    r12d, r12d
    js      .fb_fp4_err
    add     ebx, ecx
    jmp     .fb_fp4_lp
.fb_fp4_dn:
    mov     [rel g_sampling_active], r13d
    mov     eax, r12d
    jmp     .fb_ret
.fb_fp4_err:
    mov     [rel g_sampling_active], r13d
    mov     eax, -1
    jmp     .fb_ret
.fb_no_fp4_chunk:
    ; Under --kv-q8: prefill graph reads/writes G_KV_Q8_VA natively via k_attn_gate_256_fa2_q8_32_sm70
    ; across the full context (0..g_max_seq, multi-turn after decode, and warm prefix-cache restore)!
    ; Chunk into <=512 only if a direct caller passes B > 512 (keeps ACT_* bounds and DFlash2 taps exact).
    cmp     dword [rel g_kv_q8], 0
    je      .fb_no_lc_chunk
    cmp     r15d, 512
    jg      .fb_do_lc_chunk
    ; Advance legacy watermark up to MAX_SEQ for callers that still inspect g_kv_fp16_valid_end.
    cmp     ebp, [rel g_kv_fp16_valid_end]
    ja      .fb_no_lc_chunk
    lea     eax, [ebp + r15d]
    cmp     eax, MAX_SEQ
    ja      .fb_no_lc_chunk
    cmp     eax, [rel g_kv_fp16_valid_end]
    jbe     .fb_no_lc_chunk
    mov     [rel g_kv_fp16_valid_end], eax
    jmp     .fb_no_lc_chunk
.fb_do_lc_chunk:
    mov     r13d, [rel g_sampling_active]
    xor     ebx, ebx
    xor     r12d, r12d
.fb_lc_lp:
    mov     eax, r15d
    sub     eax, ebx
    jle     .fb_lc_done
    cmp     eax, 512
    jle     .fb_lc_ok
    mov     eax, 512
.fb_lc_ok:
    xor     edx, edx
    mov     dword [rel g_pf_skip_tail], 1
    lea     ecx, [ebx + eax]
    cmp     ecx, r15d
    jl      .fb_lc_sm
    mov     edx, r13d
    mov     ecx, [rsp + 0]
    mov     [rel g_pf_skip_tail], ecx
.fb_lc_sm:
    mov     [rel g_sampling_active], edx
    mov     [rsp + 4], eax
    lea     rdi, [r14 + rbx*4]
    mov     esi, eax
    lea     edx, [ebp + ebx]
    call    q38_forward_batch
    mov     r12d, eax
    mov     ecx, [rsp + 4]
    test    r12d, r12d
    js      .fb_lc_err
    add     ebx, ecx
    jmp     .fb_lc_lp
.fb_lc_done:
    mov     [rel g_sampling_active], r13d
    mov     eax, r12d
    jmp     .fb_ret
.fb_lc_err:
    mov     [rel g_sampling_active], r13d
    mov     eax, -1
    jmp     .fb_ret
.fb_no_lc_chunk:
    cmp     dword [rel g_sampling_active], 0
    je      .fb_chk_b8
    cmp     r15d, 8
    jle     .fb_chk_b8
    cmp     qword [rel g_pf_lmh_qmd], 0
    jne     .fb_chk_b8
    mov     dword [rel g_sampling_active], 0
    mov     dword [rel g_pf_skip_tail], 1
    mov     rdi, r14
    lea     esi, [r15d - 1]
    mov     edx, ebp
    call    q38_forward_batch
    mov     dword [rel g_sampling_active], 1
    test    eax, eax
    js      .fb_ret
    lea     ecx, [r15d - 1]
    lea     rdi, [r14 + rcx*4]
    mov     esi, 1
    lea     edx, [ebp + ecx]
    call    q38_forward_batch
    jmp     .fb_ret
.fb_chk_b8:
    mov     edi, [rel g_sampling_active]
    call    q38_sync_lmh_t20_mode

    cmp     r15d, 8
    jle     .fb_b8
%ifdef PROFILE_QMD
    mov     dword [rel g_last_run_was_b8], 0
%endif
    ; Vision Layer-0 splice (0.00 ns when text-only!)
    mov     dword [rel g_vis_chunk_spliced], 0
    cmp     dword [rel g_vis_active], 0
    je      .pf_no_vis
    mov     edi, ebp
    mov     esi, r15d
    call    vis_chunk_has_imgs
    test    eax, eax
    jz      .pf_no_vis
    mov     edi, r15d
    mov     esi, ebp
    mov     edx, [rel g_call_seq]
    mov     ecx, [rel g_conv_parity]
    mov     r8d, [rel g_ce_call_seq]
    mov     r9,  r14
    call    vis_splice_chunk_both
    test    eax, eax
    js      .fb_ret
    mov     dword [rel g_vis_chunk_spliced], 1
.pf_no_vis:
    ; Fail-closed gate for skipping prefill tail lm_head/argmax on intermediate chunks:
    ; active iff caller set g_pf_skip_tail != 0, sampling is off, and both ranks' L63 AR2 QMDs are snapshotted.
    xor     eax, eax
    cmp     dword [rsp + 0], 0
    je      .pf_st_set
    cmp     dword [rel g_sampling_active], 0
    jne     .pf_st_set
    cmp     dword [rel g_tp1_mode], 0
    je      .pf_st_chk_tp2
    cmp     dword [rel g_pf_l63_snap_ok], 1
    jne     .pf_st_set
    cmp     qword [rel g_l63_ar2_qmd], 0
    je      .pf_st_set
    mov     eax, 1
    jmp     .pf_st_set
.pf_st_chk_tp2:
    cmp     dword [rel g_pf_l63_snap_ok], 2
    jne     .pf_st_set
    cmp     qword [rel g_l63_ar2_qmd], 0
    je      .pf_st_set
    cmp     qword [rel g_l63_ar2_qmd + 8], 0
    je      .pf_st_set
    mov     eax, 1
.pf_st_set:
    mov     [rsp + 4], eax

    ; Q10c: Only recompute grid params when B != g_last_patched_B!
    cmp     r15d, [rel g_last_patched_B]
    je      .skip_precomp

    ; Precompute patched grid values in registers:
    ;   r8d  = ceil(B / 64)
    ;   r9d  = ceil(B / 4)
    ;   r10d = (B * 8704 + 511) >> 9
    lea     r8d, [r15d + 63]
    shr     r8d, 6
    lea     r9d, [r15d + 3]
    shr     r9d, 2
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9
    lea     r11d, [r15d + 127]
    shr     r11d, 7                             ; ceil(B / 128)
.skip_precomp:

    ; Patch both GPUs' tok_ids, k_embed args, dynamic grids (if B changed), and semaphore payloads!
    xor     r13d, r13d
.patch_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    ; Copy B token IDs into CTRL_TOKS_OFF
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd

    ; Patch k_embed cbuf0[0x180] = B, cbuf0[0x184] = start_pos
    mov     rbx, [r12 + G_FIRST_QMD]
    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp
    mov     eax, [rel g_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    mov     eax, [rel g_conv_parity]
    mov     [rbx + QSLOT_CBUF_OFF + 0x18c], eax
    mov     eax, [rel g_ce_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x190], eax ; Q18: k_embed writes state_va[+60] = ce_call_seq!

    ; llm.asm 1948c13a: invalidate constant cache on head QMD whenever QMD rebake occurred
    cmp     dword [rel g_dec_inv_all], 0
    je      .pf_chk_b
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
.pf_chk_b:
    ; Q10c: Skip all scattered BAR1 grid/bypass writes when B == g_last_patched_B!
    cmp     r15d, [rel g_last_patched_B]
    je      .pt_done
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    ; Patch dynamic grids
    lea     edx, [r15d + 15]
    shr     edx, 4                              ; ceil(B / 16)
    mov     esi, r15d
    shr     esi, 5
    cmp     esi, 1
    adc     esi, 0                              ; max(1, B >> 5)
    mov     ecx, [r12 + G_NPATCH]
    mov     rax, r13
    shl     rax, 11
    shl     rax, 4
    lea     rbx, [rel g_patch_arr]
    add     rbx, rax
.pt_lp:
    test    ecx, ecx
    jz      .pt_sp
    mov     rdi, [rbx]
    mov     eax, [rbx + 8]
    cmp     eax, PT_GRID_X_B
    je      .p_xb
    cmp     eax, PT_GRID_Y_B
    je      .p_yb
    cmp     eax, PT_GRID_Y_CEIL64
    je      .p_y64
    cmp     eax, PT_GRID_X_CEIL4
    je      .p_x4
    cmp     eax, PT_GRID_Y_CEIL4
    je      .p_y4
    cmp     eax, PT_GRID_X_CEIL128
    je      .p_x128
    cmp     eax, PT_GRID_Y_CEIL16
    je      .p_y16
    cmp     eax, PT_GRID_Y_FL32_MIN1
    je      .p_yfl32
    cmp     eax, PT_GRID_Y_CEIL128
    je      .p_y128
    cmp     eax, PT_GRID_Y_CEIL8
    je      .p_y8
    cmp     eax, PT_GDN_BYPASS_TAIL
    je      .p_byp_tail
    cmp     eax, PT_GDN_BYPASS_WY
    je      .p_byp_wy
    cmp     eax, PT_GRID_Y_CEIL32
    je      .p_y32
    ; PT_GRID_X_SWIGLU
    mov     [rdi + 12*4], r10d
    jmp     .p_nxt
.p_byp_tail:
    ; If (B & 31) == 0 && B >= 32 -> skip Q_tail straight to Q_norm_gate (+2*QSLOT_STRIDE)
    lea     rax, [rdi + QSLOT_STRIDE]
    cmp     r15d, 32
    jb      .p_byp_tail_wr
    test    r15d, 31
    jnz     .p_byp_tail_wr
    lea     rax, [rdi + 2*QSLOT_STRIDE]
.p_byp_tail_wr:
    shr     rax, 8
    mov     [rdi + QMD_DEP0_PTR_OFF], eax
    jmp     .p_nxt
.p_byp_wy:
    ; If B < 32 -> skip Q_wy_prep + Q_wy_recur straight to Q_tail (+3*QSLOT_STRIDE)
    lea     rax, [rdi + QSLOT_STRIDE]
    cmp     r15d, 32
    jae     .p_byp_wy_wr
    lea     rax, [rdi + 3*QSLOT_STRIDE]
.p_byp_wy_wr:
    shr     rax, 8
    mov     [rdi + QMD_DEP0_PTR_OFF], eax
    jmp     .p_nxt
.p_yfl32:
    mov     [rdi + 13*4], esi
    jmp     .p_nxt
.p_y16:
    mov     [rdi + 13*4], edx
    jmp     .p_nxt
.p_y128:
    mov     [rdi + 13*4], r11d
    jmp     .p_nxt
.p_y8:
    lea     eax, [r15d + 7]
    shr     eax, 3
    mov     [rdi + 13*4], eax
    jmp     .p_nxt
.p_y32:
    lea     eax, [r15d + 31]
    shr     eax, 5
    mov     [rdi + 13*4], eax
    jmp     .p_nxt
.p_x128:
    mov     [rdi + 12*4], r11d
    jmp     .p_nxt
.p_xb:  mov [rdi + 12*4], r15d
        jmp .p_nxt
.p_yb:  mov [rdi + 13*4], r15d
        jmp .p_nxt
.p_y64: mov [rdi + 13*4], r8d
        jmp .p_nxt
.p_x4:  mov [rdi + 12*4], r9d
        jmp .p_nxt
.p_y4:  mov [rdi + 13*4], r9d
.p_nxt:
    add     rbx, 16
    dec     ecx
    jmp     .pt_lp
.pt_sp:
    ; Q18: Switch SP-TP mode (B >= 257) vs non-SP (B <= 256) when B changed! (Skipped in TP=1)
%ifndef DUMP_DF2_TAPS
    cmp     dword [rel g_tp1_mode], 0
    jne     .pt_done
    xor     edi, edi
    cmp     r15d, 257
    setge   dil
    call    patch_sp_mode
%endif
.pt_done:

    ; Toggle L63 tail-link (if state changed), bump host semaphore payload, and flush BAR1 WC!
    mov     edi, [rsp + 4]
    call    q38_pf_patch_sem_qmd

    inc     r13d
    cmp     r13d, [rel g_n_ranks]
    jl      .patch_rank
    mov     eax, [rsp + 4]
    mov     [rel g_pf_tail_skipped], eax
    mov     [rel g_last_patched_B], r15d
    mov     dword [rel g_dec_inv_all], 0
%ifndef DUMP_DF2_TAPS
    xor     eax, eax
    cmp     r15d, 257
    setge   al
    mov     [rel g_last_sp_active], eax
%endif
    inc     dword [rel g_call_seq]              ; monotonic! NEVER reset in q38_engine_reset!
    xor     dword [rel g_conv_parity], 1        ; flip C3 double-buffer parity once per call!

%ifdef PROFILE_QMD
    ; Alias bypassed L0 GDN profile marks so gdn_wy_tail and gdn_norm_gate stay valid!
    mov     eax, [rel g_prof_orig_28]
    mov     ecx, [rel g_prof_orig_29]
    mov     edx, [rel g_prof_orig_8]
    cmp     r15d, 32
    jb      .prof_lt32
    test    r15d, 31
    jnz     .prof_set
    mov     edx, ecx                            ; B>=32 && B%32==0: Q_tail bypassed -> mark 8 = mark 29
    jmp     .prof_set
.prof_lt32:
    mov     eax, [rel g_prof_marks + 7*4]       ; B<32: Q_wy_* bypassed -> marks 28,29 = mark 7
    mov     ecx, eax
.prof_set:
    mov     [rel g_prof_marks + 28*4], eax
    mov     [rel g_prof_marks + 29*4], ecx
    mov     [rel g_prof_marks + 8*4],  edx
%endif

%ifndef DUMP_DF2_TAPS
    ; Q18: If SP-TP active (B >= 257), patch 127 sysmem CE acquire payloads (<0.4 us) & bump CE sem!
    cmp     r15d, 257
    jl      .no_ce_prep

    ; Patch rank-1 LINE_LENGTH_IN = (B - 256) * 10240 ONLY when B != g_last_ce_B!
    cmp     r15d, [rel g_last_ce_B]
    je      .ce_len_ok
    mov     [rel g_last_ce_B], r15d
    lea     eax, [r15d - 256]
    imul    eax, 10240                          ; (B - 256) * 5120 * 2 bytes!
    lea     rbx, [rel g_ce_len_ptrs + 128*8]    ; rank 1 len ptrs
    xor     ecx, ecx
.ce_len_lp:
    mov     rdx, [rbx + rcx*8]
    mov     [rdx], eax
    inc     ecx
    cmp     ecx, 127
    jb      .ce_len_lp
.ce_len_ok:

    ; Patch all 127 sysmem SEM_PAYLOAD_LO dwords on BOTH ranks (base = g_ce_call_seq * 127)!
    mov     eax, [rel g_ce_call_seq]
    imul    eax, 127
    inc     eax                                 ; base + 1
    lea     r8,  [rel g_ce_acq_ptrs]            ; rank 0 acq ptrs
    lea     r9,  [rel g_ce_acq_ptrs + 128*8]    ; rank 1 acq ptrs
    xor     ecx, ecx
.ce_acq_lp:
    mov     rdx, [r8 + rcx*8]
    mov     [rdx], eax
    mov     rdx, [r9 + rcx*8]
    mov     [rdx], eax
    inc     eax
    inc     ecx
    cmp     ecx, 127
    jb      .ce_acq_lp

    ; Bump ACE_SEM_SEQ and patch final rel64_host payload (lo32 + hi32) on both ranks!
    lea     r8, [rel g_async_ce]
    inc     qword [r8 + ACE_SEM_SEQ]
    mov     rax, [r8 + ACE_SEM_SEQ]
    mov     rdx, [rel g_ce_rel64_ptr]
    mov     [rdx + 0], eax
    shr     rax, 32
    mov     [rdx + 4], eax

    lea     r9, [rel g_async_ce + ACE_CTX_SIZE]
    inc     qword [r9 + ACE_SEM_SEQ]
    mov     rax, [r9 + ACE_SEM_SEQ]
    mov     rdx, [rel g_ce_rel64_ptr + 8]
    mov     [rdx + 0], eax
    shr     rax, 32
    mov     [rdx + 4], eax
.no_ce_prep:
%endif

    sfence

    ; Launch BOTH GPUs' Compute graphs back-to-back via BAR0 doorbells!
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .pf_sub0_norm
    add     rdi, CTRL_PB_VIS_PF_OFF
.pf_sub0_norm:
    mov     esi, 8
    call    gpu_submit_compute

    cmp     dword [rel g_tp1_mode], 0
    jne     .pf_skip_sub1
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .pf_sub1_norm
    add     rdi, CTRL_PB_VIS_PF_OFF
.pf_sub1_norm:
    mov     esi, 8
    call    gpu_submit_compute
.pf_skip_sub1:

%ifndef DUMP_DF2_TAPS
    ; Q18: Ring BOTH GPUs' Dedicated Async CE doorbells when B >= 257!
    cmp     r15d, 257
    jl      .no_ce_sub
    xor     edi, edi
    mov     rsi, [rel g_async_ce + ACE_PB_VA]
    mov     edx, [rel g_ce_pb_dwords]
    call    ace_submit

    mov     edi, 1
    mov     rsi, [rel g_async_ce + ACE_CTX_SIZE + ACE_PB_VA]
    mov     edx, [rel g_ce_pb_dwords + 4]
    call    ace_submit

    inc     dword [rel g_ce_call_seq]           ; monotonic! NEVER reset in q38_engine_reset!
.no_ce_sub:
%endif

    ; Wait BOTH GPUs' final Compute RELEASE0 semaphores (3s hard timeout inside gpu_wait_u64!)
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .w0_ok
    lea     rdi, [rel msg_tout0]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.w0_ok:
    cmp     dword [rel g_tp1_mode], 0
    jne     .w1_ok
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .w1_ok
    lea     rdi, [rel msg_tout1]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.w1_ok:
%ifdef PROFILE_QMD
    ; When tail was skipped, L63 AR #2 wrote the 4W completion timestamp to CTRL_SEM_OFF;
    ; mirror it into mark 27 so end_of_layers is exact and (end_ts - mark 27) == 0 us.
    cmp     dword [rsp + 4], 0
    je      .pf_prof_m27_ok
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rdx, [rax + CTRL_SEM_OFF + 8]
    mov     ecx, [rel g_prof_marks + 27*4]
    shl     rcx, 4
    mov     [rax + rcx + CTRL_PROF_OFF + 8], rdx
.pf_prof_m27_ok:
%endif
%ifndef DUMP_DF2_TAPS
    ; Q18: Wait BOTH GPUs' Async CE host completion semaphores when B >= 257!
    cmp     r15d, 257
    jl      .ce_w_ok
    xor     edi, edi
    mov     rsi, [rel g_async_ce + ACE_SEM_SEQ]
    call    ace_wait_host_sem
    test    rax, rax
    jns     .wce0_ok
    lea     rdi, [rel msg_tout_ce0]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.wce0_ok:
    mov     edi, 1
    mov     rsi, [rel g_async_ce + ACE_CTX_SIZE + ACE_SEM_SEQ]
    call    ace_wait_host_sem
    test    rax, rax
    jns     .ce_w_ok
    lea     rdi, [rel msg_tout_ce1]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.ce_w_ok:
%endif
    lfence
    cmp     dword [rel g_dlsa_enabled], 0
    je      .pf_dlsa_done
    mov     edi, ebp
    mov     esi, r15d
    call    q38_dlsa_after_prefill
    test    rax, rax
    jns     .pf_dlsa_done
    mov     eax, -1
    jmp     .fb_ret
.pf_dlsa_done:
    cmp     dword [rsp + 4], 0
    je      .pf_read_tok
    xor     eax, eax                            ; tail skipped -> intermediate chunk result unused
    jmp     .fb_ret
.pf_read_tok:
    cmp     dword [rel g_sampling_active], 0
    je      .pf_greedy_cmp
    mov     edi, 1
    xor     esi, esi
    call    q38_sample_target_row
    jmp     .fb_ret
.pf_greedy_cmp:
    ; Compare half-0 vs half-1 {f32 max_val, u32 global_tok_id} (TP=1 local or TP=2 dual-GPU)
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rcx, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rax, CTRL_OUT_OFF
    add     rcx, CTRL_OUT_OFF
    cmp     dword [rel g_tp1_mode], 0
    je      .pf_gc_rcx_ok
    lea     rcx, [rax + (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)]
.pf_gc_rcx_ok:
    movss   xmm0, [rax]
    movss   xmm1, [rcx]
    mov     edx, [rax + 4]
    ucomiss xmm1, xmm0
    jbe     .use_g0
    mov     edx, [rcx + 4]
.use_g0:
    mov     eax, edx
    jmp     .fb_ret
.fb_b8:
%ifdef PROFILE_QMD
    mov     dword [rel g_last_run_was_b8], 1
%endif
    mov     dword [rel g_vis_chunk_spliced], 0
    cmp     dword [rel g_vis_active], 0
    je      .b8_no_vis
    mov     edi, ebp
    mov     esi, r15d
    call    vis_chunk_has_imgs
    test    eax, eax
    jz      .b8_no_vis
    mov     edi, r15d
    mov     esi, ebp
    mov     edx, [rel g_call_seq]
    mov     ecx, [rel g_conv_parity]
    xor     r8d, r8d
    mov     r9,  r14
    call    vis_splice_chunk_both
    test    eax, eax
    js      .fb_ret
    mov     dword [rel g_vis_chunk_spliced], 1
.b8_no_vis:
    cmp     dword [rel g_dlsa_enabled], 0
    je      .b8_dlsa_ready
    mov     edi, ebp
    mov     esi, r15d
    xor     edx, edx
    call    q38_dlsa_prepare_step
    test    rax, rax
    jns     .b8_dlsa_ready
    mov     eax, -1
    jmp     .fb_ret
.b8_dlsa_ready:
    cmp     r15d, [rel g_last_b8_patched_B]
    je      .b8_skip_pre
    lea     r9d, [r15d + 3]
    shr     r9d, 2
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9
.b8_skip_pre:
    xor     r13d, r13d
.b8_patch_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd

    mov     rbx, [r12 + G_B8_FIRST_QMD]
    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp
    mov     eax, [rel g_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    mov     eax, [rel g_conv_parity]
    mov     [rbx + QSLOT_CBUF_OFF + 0x18c], eax

    ; llm.asm 1948c13a: invalidate constant cache on head QMD whenever QMD rebake occurred
    cmp     dword [rel g_dec_inv_all], 0
    je      .b8_chk_b
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
.b8_chk_b:
    cmp     r15d, [rel g_last_b8_patched_B]
    je      .b8_pt_done
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    mov     ecx, [r12 + G_B8_NPATCH]
    mov     rax, r13
    shl     rax, 11
    shl     rax, 4
    lea     rbx, [rel g_b8_patch_arr]
    add     rbx, rax
.b8_pt_lp:
    test    ecx, ecx
    jz      .b8_pt_done
    mov     rdi, [rbx]
    mov     eax, [rbx + 8]
    cmp     eax, PT_GRID_X_B
    je      .b8_pxb
    cmp     eax, PT_GRID_Y_B
    je      .b8_pyb
    cmp     eax, PT_GRID_X_SWIGLU
    je      .b8_psw
    cmp     eax, PT_FD_Q8_IDP4A
    je      .b8_pfd
    cmp     eax, PT_FD_Q8_RED
    je      .b8_pfdr
    mov     [rdi + 13*4], r9d
    jmp     .b8_pnxt
.b8_pxb:
    mov     [rdi + 12*4], r15d
    jmp     .b8_pnxt
.b8_pyb:
    mov     [rdi + 13*4], r15d
    jmp     .b8_pnxt
.b8_psw:
    mov     [rdi + 12*4], r10d
    jmp     .b8_pnxt
.b8_pfd:
    lea     eax, [r15d + 1]
    shr     eax, 1
    cmp     eax, 4
    jbe     .b8_pfd_kc
    mov     eax, 4
.b8_pfd_kc:
    mov     [rdi + 12*4], eax
    mov     edx, 80
    cmp     eax, 1
    je      .b8_pfd_sk
    mov     edx, 60
    cmp     eax, 2
    je      .b8_pfd_sk
    mov     edx, 40
    cmp     eax, 3
    je      .b8_pfd_sk
    mov     edx, 30
.b8_pfd_sk:
    mov     [rdi + 14*4], edx
    mov     [rdi + QSLOT_CBUF_OFF + 0x198], edx
    jmp     .b8_pnxt
.b8_pfdr:
    mov     [rdi + 13*4], r15d
    mov     edx, 80
    cmp     r15d, 2
    jbe     .b8_pfdr_sk
    mov     edx, 60
    cmp     r15d, 4
    jbe     .b8_pfdr_sk
    mov     edx, 40
    cmp     r15d, 6
    jbe     .b8_pfdr_sk
    mov     edx, 30
.b8_pfdr_sk:
    mov     [rdi + QSLOT_CBUF_OFF + 0x180], edx
.b8_pnxt:
    add     rbx, 16
    dec     ecx
    jmp     .b8_pt_lp
.b8_pt_done:
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rbx, [r12 + G_B8_LAST_QMD]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax

    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, [rel g_n_ranks]
    jl      .b8_patch_rank
    mov     [rel g_last_b8_patched_B], r15d
    mov     dword [rel g_dec_inv_all], 0
    inc     dword [rel g_call_seq]
    xor     dword [rel g_conv_parity], 1
    sfence

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    mov     rax, CTRL_PB_B8_OFF
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .b8_sub0_ok
    mov     rax, CTRL_PB_VIS_B8_OFF
.b8_sub0_ok:
    add     rdi, rax
    mov     esi, 8
    call    gpu_submit_compute

    cmp     dword [rel g_tp1_mode], 0
    jne     .b8_skip_sub1
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     rax, CTRL_PB_B8_OFF
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .b8_sub1_ok
    mov     rax, CTRL_PB_VIS_B8_OFF
.b8_sub1_ok:
    add     rdi, rax
    mov     esi, 8
    call    gpu_submit_compute
.b8_skip_sub1:

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .b8_w0_ok
    lea     rdi, [rel msg_tout0]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.b8_w0_ok:
    cmp     dword [rel g_tp1_mode], 0
    jne     .b8_w1_ok
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .b8_w1_ok
    lea     rdi, [rel msg_tout1]
    call    sys_write_str
    mov     eax, -1
    jmp     .fb_ret
.b8_w1_ok:
    lfence
    cmp     dword [rel g_dlsa_enabled], 0
    je      .b8_dlsa_post
    lea     eax, [ebp + r15d]
    mov     [rel g_dlsa_last_end_pos], eax
.b8_dlsa_post:
    cmp     dword [rel g_sampling_active], 0
    je      .b8_greedy_cmp
    mov     edi, r15d
    lea     esi, [r15d - 1]
    call    q38_sample_target_row
    jmp     .fb_ret
.b8_greedy_cmp:
    mov     eax, r15d
    dec     eax
    shl     eax, 3
    mov     r8, [rel g_dev + G_CTRL_VA]
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    add     r9, CTRL_OUT_OFF
    cmp     dword [rel g_tp1_mode], 0
    je      .b8_gc_r9_ok
    lea     r9, [r8 + (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)]
.b8_gc_r9_ok:
    movss   xmm0, [r8 + rax]
    movss   xmm1, [r9 + rax]
    mov     edx, [r8 + rax + 4]
    ucomiss xmm1, xmm0
    jbe     .b8_use_g0
    mov     edx, [r9 + rax + 4]
.b8_use_g0:
    call    q38_b8_remap_tok_edx
    mov     eax, edx

.fb_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef PROFILE_QMD
; Helper: get_ts(edi = mark_id) -> rax = u64 GPU nanosecond timestamp
get_prof_ts:
    ; FIX7 (alesha-pro/llm.asm#151 40eb00d): visually spliced chunks skip mark 0 (k_embed) -> fallback to mark 1
    test    edi, edi
    jnz     .gpt_id_ok
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .gpt_id_ok
    mov     edi, 1
.gpt_id_ok:
    mov     edx, [rel g_last_run_was_b8]
    cmp     edx, 0
    je      .gpt_pf
    cmp     edx, 1
    je      .gpt_b8
    lea     rcx, [rel g_prof_spec_marks]
    jmp     .gpt_rd
.gpt_pf:
    lea     rcx, [rel g_prof_marks]
    jmp     .gpt_rd
.gpt_b8:
    lea     rcx, [rel g_prof_b8_marks]
.gpt_rd:
    mov     eax, [rcx + rdi*4]
    shl     rax, 4
    add     rax, [rel g_dev + G_CTRL_VA]
    mov     rax, [rax + CTRL_PROF_OFF + 8]
    ret

get_prof_df2_ts:
    lea     rcx, [rel g_prof_df2_marks]
    mov     eax, [rcx + rdi*4]
    shl     rax, 4
    add     rax, [rel g_dev + G_CTRL_VA]
    mov     rax, [rax + CTRL_PROF_OFF + 8]
    ret

; Helper: print_prof_line(rdi = label, rsi = delta_ns)
print_prof_line:
    push    rsi
    call    sys_write_str
    pop     rax
    xor     edx, edx
    mov     rcx, 1000
    div     rcx                                 ; convert ns -> us
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_prof_us]
    call    sys_write_str
    ret

; Helper: print_prof_dq(rdi = suffix_label, esi = bucket_id)
print_prof_dq:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                            ; suffix_label
    mov     r13d, esi                           ; bucket_id
    lea     rax, [rel g_prof_dq_cnt]
    mov     ebx, [rax + r13*4]                  ; exact remaining dequant count
    ; Right-align count to column 5 ("    0x", "   44x", "  109x")
    lea     rdi, [rel msg_p_sp4]
    cmp     ebx, 10
    jb      .ppd_pad
    lea     rdi, [rel msg_p_sp3]
    cmp     ebx, 100
    jb      .ppd_pad
    lea     rdi, [rel msg_p_sp2]
    cmp     ebx, 1000
    jb      .ppd_pad
    lea     rdi, [rel msg_p_sp1]
.ppd_pad:
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    xor     esi, esi                            ; delta_ns = 0 if cnt == 0
    test    ebx, ebx
    jz      .ppd_pr
    lea     rcx, [rel g_prof_dq_e]
    mov     eax, [rcx + r13*4]
    shl     rax, 4
    add     rax, [rel g_dev + G_CTRL_VA]
    mov     rsi, [rax + CTRL_PROF_OFF + 8]
    lea     rcx, [rel g_prof_dq_s]
    mov     eax, [rcx + r13*4]
    shl     rax, 4
    add     rax, [rel g_dev + G_CTRL_VA]
    sub     rsi, [rax + CTRL_PROF_OFF + 8]
    imul    rsi, rbx
.ppd_pr:
    mov     rdi, r12
    call    print_prof_line
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_print_profile:
    push    rbx
    push    r12
    push    r13
    cmp     dword [rel g_last_run_was_b8], 0
    jne     .pr_b8
    lea     rdi, [rel msg_prof_hdr]
    call    sys_write_str

    ; Print raw L0 & L3 mark deltas (scaled: GDN*48, ATT*16, FFN*64)!
    ; Mark 0=embed, 1=L0 norm, 2=qkv_dq, 3=qkv_gemm, 4=gate_dq, 5=gate_gemm, 6=ab,
    ; 7=conv+l2+g, 8=delta128, 9=norm_gate, 10=out_dq, 11=out_gemm, 12=ar1,
    ; 13=post_norm, 14=fg_dq, 15=fg_gemm, 16=fu+swiglu, 17=fd_dq, 18=fd_gemm, 19=ar2,
    ; 20=L3 q_dq, 21=L3 q_gemm, 22=L3 kv, 23=L3 qkr, 24=L3 attn, 25=L3 o_dq, 26=L3 o_gemm, 27=end64
    %macro PROF_D 4
        ; label, end_mark, start_mark, scale
        mov     edi, %2
        call    get_prof_ts
        mov     rbx, rax
        mov     edi, %3
        call    get_prof_ts
        sub     rbx, rax
        imul    rbx, %4
        lea     rdi, [rel %1]
        mov     rsi, rbx
        call    print_prof_line
    %endmacro

    %macro PROF_DQ 2
        ; suffix_label, bucket_id
        lea     rdi, [rel %1]
        mov     esi, %2
        call    print_prof_dq
    %endmacro

    ; Print complete, accurately-labeled breakdown across all 64 layers!
    PROF_D  msg_p_01, 1,  0,  1
    PROF_DQ msg_p_02, 0
    PROF_D  msg_p_03_f, 3,  2,  48
    PROF_DQ msg_p_04, 1
    PROF_D  msg_p_05, 5,  4,  48
    PROF_D  msg_p_06, 6,  5,  48
    PROF_D  msg_p_07, 7,  6,  48
    PROF_D  msg_p_08, 28, 7,  48
    PROF_D  msg_p_09, 29, 28, 48
    PROF_D  msg_p_10, 8,  29, 48
    PROF_D  msg_p_11, 9,  8,  48
    PROF_DQ msg_p_12, 2
    PROF_D  msg_p_13, 11, 10, 48
    PROF_D  msg_p_14, 19, 18, 128               ; steady-state L0 AR #2 (eliminates GPU0/1 doorbell launch skew!)
    PROF_DQ msg_p_15, 3
    PROF_D  msg_p_16, 15, 14, 64
    PROF_D  msg_p_17, 16, 30, 64
    PROF_DQ msg_p_18, 4
    PROF_D  msg_p_19, 18, 17, 64
    PROF_DQ msg_p_20, 5
    PROF_DQ msg_p_22_dq, 7
    PROF_D  msg_p_21_f, 21, 20, 16
    PROF_D  msg_p_23, 23, 22, 16
    PROF_D  msg_p_24, 24, 23, 16
    PROF_DQ msg_p_25, 6
    PROF_D  msg_p_26, 26, 25, 16
    PROF_D  msg_p_27, 27, 0,  1

    ; End of graph (CTRL_SEM_OFF + 8) - mark 27 = LM head + argmax!
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rbx, [rax + CTRL_SEM_OFF + 8]
    mov     edi, 27
    call    get_prof_ts
    sub     rbx, rax
    lea     rdi, [rel msg_p_28]
    mov     rsi, rbx
    call    print_prof_line

    jmp     .pr_done
.pr_b8:
    cmp     dword [rel g_last_run_was_b8], 2
    je      .pr_sp_hdr
    lea     rdi, [rel msg_prof_b8hdr]
    jmp     .pr_b8_go
.pr_sp_hdr:
    lea     rdi, [rel msg_prof_sphdr]
.pr_b8_go:
    call    sys_write_str
    PROF_D  msg_p_01,   1,  0,  1
    PROF_D  msg_p_03,   3,  1,  48
    PROF_D  msg_p_05,   5,  3,  48
    PROF_D  msg_pb8_ab, 6,  5,  48
    PROF_D  msg_p_07,   7,  6,  48
    PROF_D  msg_pb8_d128, 8, 7, 48
    PROF_D  msg_p_11,   9,  8,  48
    PROF_D  msg_p_13,   11, 9,  48
    PROF_D  msg_pb8_ar, 19, 18, 128
    PROF_D  msg_pb8_fg, 15, 12, 64
    PROF_D  msg_pb8_fu, 30, 15, 64
    PROF_D  msg_p_17,   16, 30, 64
    PROF_D  msg_p_19,   18, 16, 64
    PROF_D  msg_p_21,   21, 31, 16
    PROF_D  msg_p_22,   22, 21, 16
    PROF_D  msg_p_23,   23, 22, 16
    PROF_D  msg_p_24,   24, 23, 16
    PROF_D  msg_p_26,   26, 24, 16
    PROF_D  msg_p_27,   27, 0,  1
    cmp     dword [rel g_last_run_was_b8], 2
    je      .pr_sp_endts
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rbx, [rax + CTRL_SEM_OFF + 8]
    jmp     .pr_b8_lm
.pr_sp_endts:
    mov     rbx, [rel g_prof_spec_end_ts]
.pr_b8_lm:
    mov     edi, 27
    call    get_prof_ts
    sub     rbx, rax
    lea     rdi, [rel msg_p_28]
    mov     rsi, rbx
    call    print_prof_line

    cmp     dword [rel g_prof_df2_valid], 0
    je      .pr_done
    lea     rdi, [rel msg_prof_dfhdr]
    call    sys_write_str
    %macro PROF_DF2 4
        mov     edi, %2
        call    get_prof_df2_ts
        mov     rbx, rax
        mov     edi, %3
        call    get_prof_df2_ts
        sub     rbx, rax
        imul    rbx, %4
        lea     rdi, [rel %1]
        mov     rsi, rbx
        call    print_prof_line
    %endmacro
    PROF_DF2 msg_pdf_p2a, 0,  14, 1
    PROF_DF2 msg_pdf_emb, 1,  0,  1
    PROF_DF2 msg_pdf_acv, 2,  1,  5
    PROF_DF2 msg_pdf_qkv, 3,  2,  5
    PROF_DF2 msg_pdf_swa, 4,  3,  5
    PROF_DF2 msg_pdf_op,  5,  4,  5
    PROF_DF2 msg_pdf_fcv, 6,  5,  5
    PROF_DF2 msg_pdf_fgu, 7,  6,  5
    PROF_DF2 msg_pdf_fdn, 8,  7,  5
    PROF_DF2 msg_pdf_5l,  9,  1,  1
    PROF_DF2 msg_pdf_sh,  10, 9,  1
    PROF_DF2 msg_pdf_lm,  11, 10, 1
    PROF_DF2 msg_pdf_t16, 12, 11, 1
    PROF_DF2 msg_pdf_bar, 13, 12, 1
    mov     rbx, [rel g_prof_df2_end_ts]
    mov     edi, 13
    call    get_prof_df2_ts
    sub     rbx, rax
    lea     rdi, [rel msg_pdf_swk]
    mov     rsi, rbx
    call    print_prof_line
    mov     rbx, [rel g_prof_df2_end_ts]
    mov     edi, 14
    call    get_prof_df2_ts
    sub     rbx, rax
    lea     rdi, [rel msg_pdf_tot]
    mov     rsi, rbx
    call    print_prof_line
.pr_done:
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

%ifdef DUMP_GDN_STATE
q38_dump_gdn_state:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    call    sys_openat_wr
    test    rax, rax
    js      .ds_fail
    mov     r14, rax
    xor     r12d, r12d
.ds_rlp:
    mov     edi, r12d
    cmp     dword [rel g_tp1_mode], 0
    je      .ds_sa_ok
    xor     edi, edi
.ds_sa_ok:
    call    gpu_set_active
    mov     rax, r12
    imul    rax, G_STRIDE
    lea     r13, [rel g_dev]
    add     r13, rax
    mov     rsi, [r13 + G_ST_VA]
    cmp     dword [rel g_tp1_mode], 0
    je      .ds_st_ok
    test    r12d, r12d
    jz      .ds_st_ok
    mov     rsi, [rel g_tp1_st_va]
.ds_st_ok:
    cmp     dword [rel g_conv_parity], 0
    je      .ds_c0
    add     rsi, ST_CONV1_OFF
.ds_c0:
    mov     rdi, [rel g_zero_stage]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    gpu_dma_copy
    lfence
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    sys_write_all
    test    rax, rax
    js      .ds_err_cl
    mov     rbx, [r13 + G_ST_VA]
    cmp     dword [rel g_tp1_mode], 0
    je      .ds_ssm_ok
    test    r12d, r12d
    jz      .ds_ssm_ok
    mov     rbx, [rel g_tp1_st_va]
.ds_ssm_ok:
    add     rbx, ST_SSM_OFF
    mov     r15, (48 * ST_SSM_LAYER)
.ds_slp:
    test    r15, r15
    jz      .ds_rnxt
    mov     rbp, r15
    cmp     rbp, (16 << 20)
    jbe     .ds_sok
    mov     rbp, (16 << 20)
.ds_sok:
    mov     rdi, [rel g_zero_stage]
    mov     rsi, rbx
    mov     rdx, rbp
    call    gpu_dma_copy
    lfence
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    sys_write_all
    test    rax, rax
    js      .ds_err_cl
    add     rbx, rbp
    sub     r15, rbp
    jmp     .ds_slp
.ds_rnxt:
    inc     r12d
    cmp     r12d, 2
    jl      .ds_rlp
    mov     rdi, r14
    call    sys_close
    xor     eax, eax
    jmp     .ds_ret
.ds_err_cl:
    mov     rdi, r14
    call    sys_close
.ds_fail:
    mov     rax, -1
.ds_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif


; ============================================================================
%include "fast_divmod_x86.inc"
; PR #7: Target Top-20 Merge Graph, LM-Head Sampling Toggle, KV-FP4 Pointers
;        & Live Dual-V100 Silicon Self-Test (--bench-v100; alias --bench-pr7)
; ============================================================================

; Helper: fill_kv_fp4_ptrs(r12=dev_ptr, rbp=att_layer_idx, rdx=cbuf0_ptr, esi=base_off, r13d=rank)
; Writes 6 consecutive u64 pointers at [rdx + esi .. +40]:
;   k_rope_q8, k_rope_sc, k_nope_fp4, k_nope_sc, v_fp4, v_sc
fill_kv_fp4_ptrs:
    mov     r8, rbp
    imul    r8, [rel g_kv_fp4_layer_bytes]
    lea     r9, [rel g_kv_fp4_va]
    add     r8, [r9 + r13*8]
    lea     r9, [rel g_kv_fp4_sub_off]
    mov     r10, r8
    add     r10, [r9 + 0]
    mov     [rdx + rsi + 0],  r10               ; kv_k_rope_q8_va
    mov     r10, r8
    add     r10, [r9 + 8]
    mov     [rdx + rsi + 8],  r10               ; kv_k_rope_sc_va
    mov     r10, r8
    add     r10, [r9 + 16]
    mov     [rdx + rsi + 16], r10               ; kv_k_nope_fp4_va
    mov     r10, r8
    add     r10, [r9 + 24]
    mov     [rdx + rsi + 24], r10               ; kv_k_nope_sc_va
    mov     r10, r8
    add     r10, [r9 + 32]
    mov     [rdx + rsi + 32], r10               ; kv_v_fp4_va
    mov     r10, r8
    add     r10, [r9 + 40]
    mov     [rdx + rsi + 40], r10               ; kv_v_sc_va
    ret

; Helper: get_kv_v_center_layer_va(rbp=att_layer_idx, r13d=rank) -> r8 = layer VA or 0
; Preserves rax, rdx, rcx, rsi, rdi, rbp, r12, r13.
get_kv_v_center_layer_va:
    lea     r9, [rel g_kv_v_center_va]
    mov     r8, [r9 + r13*8]
    test    r8, r8
    jz      .gvcl_done
    mov     r9, rbp
    shl     r9, 11                              ; fa * (2 kv_h * 256 dims * 4 B) = fa * 2048 B
    add     r8, r9
.gvcl_done:
    ret

; Load optional kv_v_center.safetensors (F32 [16, 4, 256] = 64 KiB) when --kv-fp4-nope is enabled
; and --no-kv-v-center is NOT set. Explicit --kv-v-center fails closed on missing/invalid files;
; auto-detect (<model_dir>/kv_v_center.safetensors) skips silently on ENOENT, fails closed if corrupt.
; Returns 0 on OK/skipped, -1 on error (including gpu_dma_copy failure or g_gpu_poisoned).
q38_kv_v_center_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    ; [rsp+0..143]=stat_buf[144], [rsp+144..655]=path_buf[512]
    sub     rsp, 664

    mov     eax, [rel g_kv_fp4_nope]
    or      eax, [rel g_kv_k8v4]
    jz      .kvci_ok
    cmp     dword [rel g_no_kv_v_center], 0
    jne     .kvci_ok

    mov     r12, [rel g_kv_v_center_path]
    mov     ebp, 1                              ; explicit = 1
    test    r12, r12
    jnz     .kvci_load

    ; Auto-detect <g_vfp6_dir>/kv_v_center.safetensors iff g_vfp6_dir is a directory
    mov     rsi, [rel g_vfp6_dir]
    test    rsi, rsi
    jz      .kvci_ok
    mov     eax, 4                              ; SYS_stat
    mov     rdi, rsi
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .kvci_ok
    mov     eax, [rsp + 24]                     ; st_mode
    and     eax, 0xF000
    cmp     eax, 0x4000                         ; S_IFDIR
    jne     .kvci_ok

    ; Build path = g_vfp6_dir + "/kv_v_center.safetensors" (len 24 + NUL) in path_buf[512]
    mov     rsi, [rel g_vfp6_dir]
    lea     rdi, [rsp + 144]
    xor     ecx, ecx
.kvci_cpd:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .kvci_cpd_dn
    cmp     ecx, (512 - 26)
    jae     .kvci_err_nopath
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .kvci_cpd
.kvci_cpd_dn:
    test    ecx, ecx
    jz      .kvci_ok
    cmp     byte [rdi + rcx - 1], '/'
    jne     .kvci_add_sfx
    dec     ecx
.kvci_add_sfx:
    lea     rsi, [rel s_kv_vc_sfx]
    xor     edx, edx
.kvci_cps:
    mov     al, [rsi + rdx]
    mov     [rdi + rcx], al
    inc     ecx
    inc     edx
    test    al, al
    jnz     .kvci_cps
    lea     r12, [rsp + 144]
    xor     ebp, ebp                            ; explicit = 0

.kvci_load:
    mov     rdi, r12
    mov     rsi, [rel g_zero_stage]             ; out_r0 (32 KiB)
    lea     rdx, [rsi + 0x8000]                 ; out_r1 (32 KiB)
    lea     rcx, [rel g_kv_v_center_hash]
    call    st_parse_kv_v_center_file
    test    rax, rax
    jns     .kvci_upload
    cmp     rax, -2                             ; -ENOENT
    jne     .kvci_err_msg
    test    ebp, ebp
    jnz     .kvci_err_msg
    mov     qword [rel g_kv_v_center_hash], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .kvci_ok
    lea     rdi, [rel m_kv_vc_k8v4_miss]
    call    sys_write_str
    jmp     .kvci_ok

.kvci_upload:
    sfence
    xor     ebx, ebx                            ; rank = 0, 1
.kvci_rk:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .kvci_dma_err
    mov     edi, ebx
    cmp     dword [rel g_tp1_mode], 0
    je      .kvci_sa_ok
    xor     edi, edi                            ; TP=1: both 32 KiB halves live on physical GPU 0
.kvci_sa_ok:
    call    gpu_set_active
    mov     rdi, 0x8000                         ; 32 KiB = 16 * 2 * 256 * 4 B
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .kvci_dma_err
    mov     r13, rax
    lea     rcx, [rel g_kv_v_center_va]
    mov     [rcx + rbx*8], r13
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rax, rbx
    shl     rax, 15                             ; rank * 0x8000
    add     rsi, rax
    mov     edx, 0x8000
    call    gpu_dma_copy
    test    rax, rax
    js      .kvci_dma_err
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .kvci_dma_err
    inc     ebx
    cmp     ebx, 2
    jl      .kvci_rk

    ; Scrub 64 KiB staging area in g_zero_stage back to zero
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     ecx, 8192                           ; 8192 * 8 = 65536 B
    rep     stosq
    sfence

    lea     rdi, [rel m_kv_vc_ok1]
    cmp     dword [rel g_kv_k8v4], 0
    je      .kvci_ok_hdr
    lea     rdi, [rel m_kv_vc_k8v4_ok1]
.kvci_ok_hdr:
    call    sys_write_str
    mov     rdi, r12
    call    sys_write_str
    lea     rdi, [rel m_kv_vc_ok2]
    call    sys_write_str
.kvci_ok:
    xor     eax, eax
    jmp     .kvci_ret

.kvci_dma_err:
    mov     qword [rel g_kv_v_center_va], 0
    mov     qword [rel g_kv_v_center_va + 8], 0
    mov     qword [rel g_kv_v_center_hash], 0
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     ecx, 8192
    rep     stosq
    sfence
    lea     rdi, [rel m_kv_vc_dma_err]
    call    sys_write_str
    mov     rax, -1
    jmp     .kvci_ret

.kvci_err_msg:
    mov     qword [rel g_kv_v_center_hash], 0
    lea     rdi, [rel m_kv_vc_err1]
    call    sys_write_str
    mov     rdi, r12
    call    sys_write_str
    lea     rdi, [rel m_kv_vc_err2]
    call    sys_write_str
    mov     rax, -1
    jmp     .kvci_ret

.kvci_err_nopath:
    lea     rdi, [rel m_kv_vc_perr]
    call    sys_write_str
    mov     rax, -1
.kvci_ret:
    add     rsp, 664
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Build static 1- or 2-QMD Target Top-20 Merge graph on GPU 0 (CTRL_PB_T20_OFF)
; Uses next 1..2 free slots in G_QMD_VA[0] without touching G_FIRST_QMD/G_LAST_QMD!
q38_build_t20_graph:
    push    rbx
    push    r12
    push    r13
    push    r14
    xor     edi, edi
    call    gpu_set_active
    lea     r12, [rel g_dev]

    ; Allocate QMD 0: k_pr7_top20_merge_sm70 (grid=(B,1,1), block=256, regs=48, smem=0x400)
    mov     eax, [r12 + G_NQMD]
    inc     dword [r12 + G_NQMD]
    shl     rax, 10                             ; * QSLOT_STRIDE (0x400)
    add     rax, [r12 + G_QMD_VA]
    mov     rbx, rax
    mov     [rel g_t20_first_qmd], rbx
    mov     qword [rel g_t20_remap_qmd], 0

    lea     rsi, [rel k_pr7_top20_merge_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]
    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 56
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
    mov     dword [rbx + 12*4], 1               ; grid_x = B (patched dynamically)
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((256 << 16) | QMD_VERSION_V02_02)
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_T20_VAL_OFF]
    mov     [rdx + 0x160], r9                   ; out_val_va [B, 20] f32
    lea     r9, [r8 + CTRL_T20_ID_OFF]
    mov     [rdx + 0x168], r9                   ; out_id_va  [B, 20] u32
    cmp     dword [rel g_tp1_mode], 0
    jne     .bt20_tp1
    mov     r8, [r12 + G_PEER_VA]               ; GPU 0 local HBM2 (both rank 0 & rank 1 landed here!)
    lea     r9, [r8 + PEER_PART0_OFF]
    mov     [rdx + 0x170], r9                   ; val_a_va (GPU 0)
    add     r9, 0x40000
    mov     [rdx + 0x178], r9                   ; id_a_va  (GPU 0)
    lea     r9, [r8 + PEER_PART1_OFF]
    mov     [rdx + 0x180], r9                   ; val_b_va (GPU 1)
    add     r9, 0x40000
    mov     [rdx + 0x188], r9                   ; id_b_va  (GPU 1)
    jmp     .bt20_vas_ok
.bt20_tp1:
    mov     r8, [rel g_tp1_scratch_va]          ; TP=1 local scratch on GPU 0 (G_PEER_VA == 0!)
    lea     r9, [r8 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r9                   ; val_a_va (half 0)
    add     r9, 0x40000
    mov     [rdx + 0x178], r9                   ; id_a_va  (half 0)
    lea     r9, [r8 + TP1_PART1_OFF]
    mov     [rdx + 0x180], r9                   ; val_b_va (half 1)
    add     r9, 0x40000
    mov     [rdx + 0x188], r9                   ; id_b_va  (half 1)
.bt20_vas_ok:
    mov     dword [rdx + 0x190], (Q19_LM_VER_GRID * 16)
    mov     dword [rdx + 0x194], (Q19_LM_VER_GRID * 16)
    mov     dword [rdx + 0x198], 20
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0
    mov     r14, rbx                            ; last_qmd = QMD 0

    ; Optional QMD 1 on Diamond (st_gpu_perm_lut[0] != 0):
    ; Default trims GPU k_frspec_remap_top16_sm70 (-1 QMD, -1 SYSMEMBAR) and remaps
    ; [B*20] <= 160 u32 IDs on host CPU via resident g_b8_perm_host_lut (<0.15 us).
    ; --no-b1-qmd-trim (or missing host LUT) retains the GPU QMD 1 fallback cleanly.
    mov     dword [rel g_t20_host_remap_active], 0
    mov     r13, [rel st_gpu_perm_lut + GSLOT_VA]
    test    r13, r13
    jz      .bt20_rel0
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .bt20_gpu_remap
    cmp     dword [rel g_b8_perm_lut_ready], 0
    je      .bt20_gpu_remap
    mov     dword [rel g_t20_host_remap_active], 1
    jmp     .bt20_rel0
.bt20_gpu_remap:
    mov     eax, [r12 + G_NQMD]
    inc     dword [r12 + G_NQMD]
    shl     rax, 10
    add     rax, [r12 + G_QMD_VA]
    mov     r14, rax
    mov     [rel g_t20_remap_qmd], r14
    ; Chain QMD 0 -> QMD 1
    mov     rax, r14
    shr     rax, 8
    mov     [rbx + QMD_DEP0_PTR_OFF], eax
    or      dword [rbx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK

    lea     rsi, [rel k_frspec_remap_top16_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]
    mov     rdi, r14
    mov     rdx, 4096
    lea     rcx, [r14 + QSLOT_CBUF_OFF]
    mov     r8d, 32
    xor     r9d, r9d
    call    gpu_fill_qmd_base
    mov     dword [r14 + 11*4], QMD_DW11_SYSMEMBAR
    mov     dword [r14 + 12*4], 2               ; grid_x = 2 (256 threads >= 8*20=160)
    mov     dword [r14 + 13*4], 1
    mov     dword [r14 + 14*4], 1
    mov     dword [r14 + 18*4], ((128 << 16) | QMD_VERSION_V02_02)
    or      dword [r14 + 5*4],  QMD_DW5_INV_CONST
    or      dword [r14 + 33*4], QMD_DW33_CBUF0_INV
    lea     rdx, [r14 + QSLOT_CBUF_OFF]
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_T20_ID_OFF
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     [rdx + 0x170], r13                  ; st_gpu_perm_lut[0]
    mov     dword [rdx + 0x178], 20             ; n_ids = B * 20 (patched dynamically!)
    mov     dword [rdx + 0x17c], 4
    mov     dword [rdx + 0x180], 0
    mov     dword [rdx + 0x184], VOCAB_SIZE

.bt20_rel0:
    mov     [rel g_t20_last_qmd], r14
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [r14 + 4*4], QMD_DW4_REL0_EN
    mov     [r14 + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [r14 + QMD_REL0_ADDR_HI_OFF], ecx

    ; Write static 8-dword pushbuffer at G_CTRL_VA[0] + CTRL_PB_T20_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_T20_OFF
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    mfence
    mov     eax, [r14 + QMD_REL0_PAYLOAD_OFF]
    lfence
    mov     dword [rel g_lmh_t20_patched], 0
    mov     dword [rel g_t20_last_B], 0
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_sync_lmh_t20_mode(edi = target_active [0|1])
; Zero BAR1 traffic when mode unchanged; toggles cbuf0[0x1a8/0x1b0] on target LM-head QMDs!
q38_sync_lmh_t20_mode:
    xor     eax, eax
    test    edi, edi
    setnz   al
    cmp     eax, [rel g_lmh_t20_patched]
    je      .slt_ret
    push    rbx
    push    r12
    push    r13
    mov     r13d, eax                           ; target_active (0 or 1)
    mov     r12, [rel g_dev + G_PEER_VA]        ; GPU 0 peer base!
    xor     ecx, ecx                            ; rank = 0..1
.slt_rk:
    xor     r8, r8                              ; val_va = 0
    xor     r9, r9                              ; id_va  = 0
    test    r13d, r13d
    jz      .slt_vas_ok
    cmp     dword [rel g_tp1_mode], 0
    jne     .slt_tp1
    lea     r8, [r12 + PEER_PART0_OFF]
    test    ecx, ecx
    jz      .slt_r0
    lea     r8, [r12 + PEER_PART1_OFF]          ; GPU 1 pushes its Top-16 directly to GPU 0!
    jmp     .slt_r0
.slt_tp1:
    mov     rax, [rel g_tp1_scratch_va]
    lea     r8, [rax + TP1_PART0_OFF]
    test    ecx, ecx
    jz      .slt_r0
    lea     r8, [rax + TP1_PART1_OFF]
.slt_r0:
    lea     r9, [r8 + 0x40000]
.slt_vas_ok:
    ; Patch g_pf_lmh_qmd[rank], g_b8_lmh_qmd[rank], g_spec_lmh_qmd[rank], and Loop LM-head QMDs
    lea     rdx, [rel g_pf_lmh_qmd]
    mov     rbx, [rdx + rcx*8]
    call    .slt_patch_one
    lea     rdx, [rel g_b8_lmh_qmd]
    mov     rbx, [rdx + rcx*8]
    call    .slt_patch_one
    lea     rdx, [rel g_spec_lmh_qmd]
    mov     rbx, [rdx + rcx*8]
    call    .slt_patch_one
    lea     rdx, [rel g_loop_main_lmh_qmd]
    mov     rbx, [rdx + rcx*8]
    call    .slt_patch_one
    lea     rdx, [rel g_loop_spec_lmh_qmd]
    mov     rbx, [rdx + rcx*8]
    call    .slt_patch_one
    ; Invalidate constant cache on G_SPEC_FIRST_QMD & Loop first QMDs too
    mov     rax, rcx
    imul    rax, G_STRIDE
    lea     rdx, [rel g_dev]
    mov     rbx, [rdx + rax + G_SPEC_FIRST_QMD]
    call    .slt_inv_one
    lea     rdx, [rel g_loop_main_first]
    mov     rbx, [rdx + rcx*8]
    call    .slt_inv_one
    lea     rdx, [rel g_loop_main_l0_norm]
    mov     rbx, [rdx + rcx*8]
    call    .slt_inv_one
    lea     rdx, [rel g_loop_spec_first]
    mov     rbx, [rdx + rcx*8]
    call    .slt_inv_one
.slt_rk_nx:
    inc     ecx
    cmp     ecx, 2
    jl      .slt_rk
    mfence
    mov     rbx, [rel g_b8_lmh_qmd]
    test    rbx, rbx
    jz      .slt_done
    mov     eax, [rbx + QSLOT_CBUF_OFF + 0x1a8]
    lfence
.slt_done:
    mov     [rel g_lmh_t20_patched], r13d
    mov     dword [rel g_dec_inv_all], 1
    pop     r13
    pop     r12
    pop     rbx
.slt_ret:
    ret
.slt_inv_one:
    test    rbx, rbx
    jz      .slt_io_ret
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
.slt_io_ret:
    ret
.slt_patch_one:
    test    rbx, rbx
    jz      .slt_po_ret
    mov     [rbx + QSLOT_CBUF_OFF + 0x1a8], r8
    mov     [rbx + QSLOT_CBUF_OFF + 0x1b0], r9
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
    test    r13d, r13d
    jz      .slt_po_clr
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
    ret
.slt_po_clr:
    mov     dword [rbx + 11*4], QMD_DW11_FLAGS
.slt_po_ret:
    ret

; ----------------------------------------------------------------------------
; q38_b8_init_perm_host_lut(rdi = raw perm_to_vocab ptr, esi = pre_sharded)
; Mirrors exact GPU-layout st_gpu_perm_lut (matches safetensors_vfp6.asm TP=2
; even/odd 32-entry block split when pre_sharded == 0) into resident .bss.
; Preserves rdi so caller can immediately invoke df2_supp_build_inv.
; ----------------------------------------------------------------------------
q38_b8_init_perm_host_lut:
    push    rbx
    push    rcx
    push    rsi
    push    rdi
    push    r8
    push    r10
    mov     dword [rel g_b8_perm_lut_ready], 0
    test    rdi, rdi
    jz      .bipl_ret
    mov     ebx, esi
    mov     rsi, rdi
    lea     rdi, [rel g_b8_perm_host_lut]
    cld
    test    ebx, ebx
    jnz     .bipl_direct
    lea     rbx, [rdi + VOCAB_HALF * 4]
    mov     r8d, VOCAB_SIZE / 64
    xor     r10d, r10d
.bipl_eo_lp:
    cmp     r10d, r8d
    jae     .bipl_ok
    mov     ecx, 128 / 8
    rep     movsq
    xchg    rdi, rbx
    mov     ecx, 128 / 8
    rep     movsq
    xchg    rdi, rbx
    inc     r10d
    jmp     .bipl_eo_lp
.bipl_direct:
    mov     ecx, (VOCAB_SIZE * 4) / 8
    rep     movsq
.bipl_ok:
    mov     dword [rel g_b8_perm_lut_ready], 1
.bipl_ret:
    pop     r10
    pop     r8
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_b8_remap_tok_edx(edx = perm_tok_id) -> edx = canonical_tok_id
; Matches k_frspec_remap_top16_sm70 OOB guard (pid >= VOCAB_SIZE -> identity).
; Preserves all registers except rdx and flags.
; ----------------------------------------------------------------------------
q38_b8_remap_tok_edx:
    cmp     dword [rel g_b8_host_remap_active], 0
    je      .brte_ret
    cmp     edx, VOCAB_SIZE
    jae     .brte_ret
    push    rax
    mov     edx, edx
    lea     rax, [rel g_b8_perm_host_lut]
    mov     edx, [rax + rdx*4]
    pop     rax
.brte_ret:
    ret

; q38_run_target_top20_merge(edi = B in 1..8) -> eax = 0 OK / -1 err
q38_run_target_top20_merge:
    push    rbx
    push    r12
    mov     ebx, edi
    xor     edi, edi
    call    gpu_set_active
    lea     r12, [rel g_dev]
    cmp     ebx, [rel g_t20_last_B]
    je      .rt20_go
    mov     rax, [rel g_t20_first_qmd]
    mov     [rax + 12*4], ebx                   ; grid_x = B
    mov     rcx, [rel g_t20_remap_qmd]
    test    rcx, rcx
    jz      .rt20_bsave
    imul    edx, ebx, 20
    mov     [rcx + QSLOT_CBUF_OFF + 0x178], edx ; n_ids = B * 20
.rt20_bsave:
    mov     [rel g_t20_last_B], ebx
.rt20_go:
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [rel g_t20_last_qmd]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     edx, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_T20_OFF
    mov     esi, 8
    call    gpu_submit_compute
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .rt20_err
    lfence
    cmp     dword [rel g_t20_host_remap_active], 0
    je      .rt20_ok
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_T20_ID_OFF
    imul    esi, ebx, 20
    lea     rdx, [rel g_b8_perm_host_lut]
    mov     ecx, VOCAB_SIZE
    call    q38_t20_remap_ids_cpu
.rt20_ok:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret
.rt20_err:
    mov     eax, -1
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_t20_remap_ids_cpu(rdi = u32 *ids, esi = u32 n_ids,
;                       rdx = const u32 *perm_lut, ecx = u32 vocab_size)
; In-place host CPU perm_to_vocab remap matching k_frspec_remap_top16_sm70
; bit-for-bit: NULL ids/perm_lut or n_ids==0 is a safe no-op; OOB entries
; (pid >= vocab_size, including 0xFFFFFFFF pad) are preserved verbatim.
; ----------------------------------------------------------------------------
q38_t20_remap_ids_cpu:
    test    rdi, rdi
    jz      .t20rc_ret
    test    rdx, rdx
    jz      .t20rc_ret
    test    esi, esi
    jz      .t20rc_ret
    xor     r8d, r8d
.t20rc_lp:
    cmp     r8d, esi
    jae     .t20rc_ret
    mov     eax, [rdi + r8*4]
    cmp     eax, ecx
    jae     .t20rc_nxt
    mov     eax, [rdx + rax*4]
    mov     [rdi + r8*4], eax
.t20rc_nxt:
    inc     r8d
    jmp     .t20rc_lp
.t20rc_ret:
    ret

; q38_sample_target_row(edi = B, esi = row_idx) -> eax = sampled token_id (or -1)
q38_sample_target_row:
    push    rbx
    mov     ebx, esi
    call    q38_run_target_top20_merge
    test    eax, eax
    js      .str_ret
    imul    ebx, 80                             ; row_idx * 20 * 4
    mov     rdi, [rel g_dev + G_CTRL_VA]
    lea     rsi, [rdi + CTRL_T20_ID_OFF]
    add     rdi, CTRL_T20_VAL_OFF
    add     rdi, rbx
    add     rsi, rbx
    mov     edx, 20
    lea     rcx, [rel g_sampler_cfg]
    lea     r8,  [rel g_req_rng]
    lea     r9,  [rel g_presence_bitset]
    sub     rsp, 8
    push    qword 0                             ; out_probs = NULL (16B aligned!)
    call    pr7_sample_top20
    add     rsp, 16
.str_ret:
    pop     rbx
    ret

; ============================================================================
; --bench-v100 (alias --bench-pr7): Live Dual-V100 Verification of 7 SM70 Ext Kernels
; ============================================================================
_pr7_prep_qmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, esi                           ; gx
    mov     r13d, edx                           ; gy
    mov     r14d, ecx                           ; blk_x
    lea     r15, [rel g_dev]
    mov     rbx, [r15 + G_QMD_VA]
    add     rbx, ((MAX_QMDS - 1) * QSLOT_STRIDE)
    mov     rsi, rdi
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r15 + G_PROG_VA]
    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    call    gpu_fill_qmd_base
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
    mov     [rbx + 12*4], r12d
    mov     [rbx + 13*4], r13d
    mov     dword [rbx + 14*4], 1
    shl     r14d, 16
    or      r14d, QMD_VERSION_V02_02
    mov     [rbx + 18*4], r14d
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
    lea     rax, [rbx + QSLOT_CBUF_OFF]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

_pr7_exec_qmd:
    push    rbx
    push    r12
    lea     r12, [rel g_dev]
    mov     rbx, [r12 + G_QMD_VA]
    add     rbx, ((MAX_QMDS - 1) * QSLOT_STRIDE)
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     edx, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_PR7_BENCH_OFF
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence
    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    lfence
    pop     r12
    pop     rbx
    ret

q38_run_bench_pr7:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                             ; [rsp+0..23]=Pr7FastDivmod, [rsp+32]=errors
    mov     dword [rsp + 32], 0
    xor     edi, edi
    call    gpu_set_active
    mov     r12, [rel g_zero_stage]
    mov     r13, [rel g_dev + G_ACT_VA]

    lea     rdi, [rel m_bpr7_hdr]
    call    sys_write_str

    ; ---- Test 1: k_pr7_tap_f32_to_f16_clamped_sm70 ----
    cld
    mov     rdi, r12
    xor     eax, eax
    mov     ecx, 5120
    rep     stosd
    mov     dword [r12 + 0],  0x49742400        ; +1e6 -> 0x7bff (+65504)
    mov     dword [r12 + 4],  0xc9742400        ; -1e6 -> 0xfbff (-65504)
    mov     dword [r12 + 8],  0x7f800000        ; +Inf -> 0x7bff (+65504)
    mov     dword [r12 + 12], 0xff800000        ; -Inf -> 0xfbff (-65504)
    mov     dword [r12 + 16], 0x7fc00000        ; qNaN -> 0x0000 (0.0)
    mov     dword [r12 + 20], 0x40500000        ; 3.25 -> 0x4280
    mov     dword [r12 + 24], 0xbe000000        ; -0.125 -> 0xb000
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 20480
    call    gpu_dma_copy
    lea     rdi, [rel k_pr7_tap_f32_to_f16_clamped_sm70]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x10000]
    mov     [rax + 0x160], r8
    mov     [rax + 0x168], r13
    mov     dword [rax + 0x170], 0
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x10000]
    mov     edx, 10240
    call    gpu_dma_copy
    lfence
    cmp     word [r12 + 0],  0x7bff
    jne     .bpr7_t1_bad
    cmp     word [r12 + 2],  0xfbff
    jne     .bpr7_t1_bad
    cmp     word [r12 + 4],  0x7bff
    jne     .bpr7_t1_bad
    cmp     word [r12 + 6],  0xfbff
    jne     .bpr7_t1_bad
    cmp     word [r12 + 8],  0x0000
    jne     .bpr7_t1_bad
    cmp     word [r12 + 10], 0x4280
    jne     .bpr7_t1_bad
    cmp     word [r12 + 12], 0xb000
    je      .bpr7_t1_ok
.bpr7_t1_bad:
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t1_f]
    jmp     .bpr7_t1_p
.bpr7_t1_ok:
    lea     rdi, [rel m_bpr7_t1_p]
.bpr7_t1_p:
    call    sys_write_str

    ; ---- Test 2: k_pr7_fast_divmod_u32_sm70 ----
    xor     r14d, r14d
    xor     r15d, r15d
.bpr7_fd_dlp:
    cmp     r14d, 6
    jge     .bpr7_fd_done
    lea     rax, [rel d_pr7_fd_divs]
    mov     ebp, [rax + r14*4]
    mov     edi, ebp
    mov     rsi, rsp
    call    pr7_fast_divmod_prepare
    cld
    mov     rdi, r12
    lea     rsi, [rel d_pr7_fd_ns]
    mov     ecx, 16
    rep     movsd
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 64
    call    gpu_dma_copy
    lea     rdi, [rel k_pr7_fast_divmod_u32_sm70]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 32
    xor     r9d, r9d
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x1000]
    mov     [rax + 0x160], r8
    lea     r8, [r13 + 0x2000]
    mov     [rax + 0x168], r8
    mov     [rax + 0x170], r13
    mov     dword [rax + 0x178], 16
    mov     ecx, [rsp + FDM_D]
    mov     [rax + 0x17c], ecx
    mov     ecx, [rsp + FDM_MUL]
    mov     [rax + 0x180], ecx
    mov     ecx, [rsp + FDM_ADD]
    mov     [rax + 0x184], ecx
    mov     ecx, [rsp + FDM_SHIFT_MUL]
    mov     [rax + 0x188], ecx
    mov     ecx, [rsp + FDM_SHIFT_ADD]
    mov     [rax + 0x18c], ecx
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x1000]
    mov     edx, 64
    call    gpu_dma_copy
    lea     rdi, [r12 + 0x100]
    lea     rsi, [r13 + 0x2000]
    mov     edx, 64
    call    gpu_dma_copy
    lfence
    xor     ebx, ebx
.bpr7_fd_chk:
    cmp     ebx, 16
    jge     .bpr7_fd_dnx
    lea     rcx, [rel d_pr7_fd_ns]
    mov     eax, [rcx + rbx*4]
    xor     edx, edx
    div     ebp
    cmp     eax, [r12 + rbx*4]
    jne     .bpr7_fd_mis
    cmp     edx, [r12 + 0x100 + rbx*4]
    je      .bpr7_fd_cn
.bpr7_fd_mis:
    inc     r15d
.bpr7_fd_cn:
    inc     ebx
    jmp     .bpr7_fd_chk
.bpr7_fd_dnx:
    inc     r14d
    jmp     .bpr7_fd_dlp
.bpr7_fd_done:
    test    r15d, r15d
    jz      .bpr7_t2_ok
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t2_f]
    jmp     .bpr7_t2_p
.bpr7_t2_ok:
    lea     rdi, [rel m_bpr7_t2_p]
.bpr7_t2_p:
    call    sys_write_str

    ; ---- Test 3: k_pr7_i8g64_v2_unpack_test_sm70 ----
    cld
    mov     rdi, r12
    mov     eax, 0xC0C0C0C0                     ; u = 192 -> q = +64
    mov     ecx, 16
    rep     stosd
    mov     word [r12 + 0x100], 0x0800          ; sc_v2 = 2^-13 = (2^-20)*128
    mov     word [r12 + 0x102], 0x3C00          ; sc_v1 = 1.0 -> 64.0h = 0x5400
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 512
    call    gpu_dma_copy
    lea     rdi, [rel k_pr7_i8g64_v2_unpack_test_sm70]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 48
    xor     r9d, r9d
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x1000]
    mov     [rax + 0x160], r8
    mov     [rax + 0x168], r13
    lea     r8, [r13 + 0x100]
    mov     [rax + 0x170], r8
    mov     dword [rax + 0x178], 1
    mov     dword [rax + 0x17c], 1              ; v2_flag = 1
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    lea     rdi, [rel k_pr7_i8g64_v2_unpack_test_sm70]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 48
    xor     r9d, r9d
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x2000]
    mov     [rax + 0x160], r8
    mov     [rax + 0x168], r13
    lea     r8, [r13 + 0x102]
    mov     [rax + 0x170], r8
    mov     dword [rax + 0x178], 1
    mov     dword [rax + 0x17c], 0              ; v2_flag = 0
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x1000]
    mov     edx, 128
    call    gpu_dma_copy
    lea     rdi, [r12 + 0x100]
    lea     rsi, [r13 + 0x2000]
    mov     edx, 128
    call    gpu_dma_copy
    lfence
    cmp     word [r12 + 0], 0x0400
    jne     .bpr7_t3_bad
    cmp     word [r12 + 126], 0x0400
    jne     .bpr7_t3_bad
    cmp     word [r12 + 0x100], 0x5400
    jne     .bpr7_t3_bad
    cmp     word [r12 + 0x17e], 0x5400
    je      .bpr7_t3_ok
.bpr7_t3_bad:
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t3_f]
    jmp     .bpr7_t3_p
.bpr7_t3_ok:
    lea     rdi, [rel m_bpr7_t3_p]
.bpr7_t3_p:
    call    sys_write_str

    ; ---- Test 4: k_pr7_top20_merge_sm70 ----
    cld
    mov     rdi, r12
    mov     eax, 0xC1200000                     ; -10.0f
    mov     ecx, 10240
    rep     stosd
    xor     ecx, ecx
.bpr7_t4_id:
    mov     [r12 + 0x10000 + rcx*4], ecx
    inc     ecx
    cmp     ecx, 10240
    jl      .bpr7_t4_id
    mov     dword [r12 + 50*4], 0x41400000      ; A[50] = 12.0f
    mov     dword [r12 + 0x10000 + 50*4], 777
    mov     dword [r12 + 100*4], 0x41100000     ; A[100] = 9.0f
    mov     dword [r12 + 0x10000 + 100*4], 500
    mov     dword [r12 + (5120+200)*4], 0x41100000 ; B[200] = 9.0f (tie!)
    mov     dword [r12 + 0x10000 + (5120+200)*4], 300
    mov     dword [r12 + (5120+10)*4], 0x7fc00000  ; B[10] = qNaN
    mov     dword [r12 + 0x10000 + (5120+10)*4], 1
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 0x20000
    call    gpu_dma_copy
    lea     rdi, [rel k_pr7_top20_merge_sm70]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 56
    mov     r9d, 0x400
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x30000]
    mov     [rax + 0x160], r8
    lea     r8, [r13 + 0x31000]
    mov     [rax + 0x168], r8
    mov     [rax + 0x170], r13
    lea     r8, [r13 + 0x10000]
    mov     [rax + 0x178], r8
    lea     r8, [r13 + 5120*4]
    mov     [rax + 0x180], r8
    lea     r8, [r13 + 0x10000 + 5120*4]
    mov     [rax + 0x188], r8
    mov     dword [rax + 0x190], 5120
    mov     dword [rax + 0x194], 5120
    mov     dword [rax + 0x198], 20
    mov     dword [rax + 0x19c], 0
    mov     dword [rax + 0x1a0], 0
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x30000]
    mov     edx, 80
    call    gpu_dma_copy
    lea     rdi, [r12 + 0x100]
    lea     rsi, [r13 + 0x31000]
    mov     edx, 80
    call    gpu_dma_copy
    lfence
    cmp     dword [r12 + 0x100 + 0], 777
    jne     .bpr7_t4_bad
    cmp     dword [r12 + 0x100 + 4], 300
    jne     .bpr7_t4_bad
    cmp     dword [r12 + 0x100 + 8], 500
    jne     .bpr7_t4_bad
    cmp     dword [r12 + 0], 0x41400000
    je      .bpr7_t4_ok
.bpr7_t4_bad:
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t4_f]
    jmp     .bpr7_t4_p
.bpr7_t4_ok:
    lea     rdi, [rel m_bpr7_t4_p]
.bpr7_t4_p:
    call    sys_write_str

    ; ---- Test 5: k_pr7_flash_decode_fp16q_q8kv_sm70 ----
    cld
    mov     rdi, r12
    mov     eax, 0x3f800000                     ; Q = 1.0f
    mov     ecx, 3072
    rep     stosd
    lea     rdi, [r12 + 0x4000]
    mov     eax, 0x0a0a0a0a                     ; K_q8 = 10
    mov     ecx, 256
    rep     stosd
    lea     rdi, [r12 + 0x5000]
    mov     eax, 0x3dcccccd                     ; K_sc = 0.1f
    mov     ecx, 64
    rep     stosd
    lea     rdi, [r12 + 0x6000]
    mov     eax, 0x14141414                     ; V_q8 = 20
    mov     ecx, 256
    rep     stosd
    lea     rdi, [r12 + 0x7000]
    mov     eax, 0x3dcccccd                     ; V_sc = 0.1f -> V = 2.0f
    mov     ecx, 64
    rep     stosd
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 0x8000
    call    gpu_dma_copy
    lea     rdi, [rel k_pr7_flash_decode_fp16q_q8kv_sm70]
    mov     esi, 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 64
    mov     r9d, 0x9F00
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x10000]
    mov     [rax + 0x160], r8
    mov     [rax + 0x168], r13
    lea     r8, [r13 + 0x4000]
    mov     [rax + 0x170], r8
    lea     r8, [r13 + 0x5000]
    mov     [rax + 0x178], r8
    lea     r8, [r13 + 0x6000]
    mov     [rax + 0x180], r8
    lea     r8, [r13 + 0x7000]
    mov     [rax + 0x188], r8
    mov     qword [rax + 0x190], 0
    mov     dword [rax + 0x198], 1
    mov     dword [rax + 0x19c], 1
    mov     dword [rax + 0x1a0], 1
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x10000]
    mov     edx, (98304 + 96)
    call    gpu_dma_copy
    lfence
    movss   xmm0, [r12 + 0]
    divss   xmm0, [r12 + 98304 + 4]
    movss   xmm1, [r12 + 3071*4]
    divss   xmm1, [r12 + 98304 + 11*8 + 4]
    subss   xmm0, [rel f_pr7_two]
    andps   xmm0, [rel f_pr7_absmask]
    subss   xmm1, [rel f_pr7_two]
    andps   xmm1, [rel f_pr7_absmask]
    ucomiss xmm0, [rel f_pr7_tol]
    ja      .bpr7_t5_bad
    ucomiss xmm1, [rel f_pr7_tol]
    jbe     .bpr7_t5_ok
.bpr7_t5_bad:
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t5_f]
    jmp     .bpr7_t5_p
.bpr7_t5_ok:
    lea     rdi, [rel m_bpr7_t5_p]
.bpr7_t5_p:
    call    sys_write_str

    ; ---- Test 6: k_pr7_kv_pack_fp4_nope_sm70 + k_pr7_flash_decode_q8rope_fp4nope_sm70 ----
    cld
    mov     rdi, r12
    mov     eax, 0x3f800000                     ; Q[12,256] = 1.0f
    mov     ecx, 3072
    rep     stosd
    lea     rdi, [r12 + 0x4000]
    mov     eax, 0x3f800000                     ; K_in[2,256] = 1.0f
    mov     ecx, 512
    rep     stosd
    lea     rdi, [r12 + 0x5000]
    mov     eax, 0x3fc00000                     ; V_in[2,256] = 1.5f
    mov     ecx, 512
    rep     stosd
    sfence
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, 0x6000
    call    gpu_dma_copy
    xor     ebx, ebx
.bpr7_t6_pk:
    lea     rdi, [rel k_pr7_kv_pack_fp4_nope_sm70]
    mov     esi, 2
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 48
    mov     r9d, 0x100
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x4000]
    mov     [rax + 0x160], r8
    lea     r8, [r13 + 0x5000]
    mov     [rax + 0x168], r8
    lea     r8, [r13 + 0x10000]
    mov     [rax + 0x170], r8
    lea     r8, [r13 + 0x11000]
    mov     [rax + 0x178], r8
    lea     r8, [r13 + 0x12000]
    mov     [rax + 0x180], r8
    lea     r8, [r13 + 0x13000]
    mov     [rax + 0x188], r8
    lea     r8, [r13 + 0x14000]
    mov     [rax + 0x190], r8
    lea     r8, [r13 + 0x15000]
    mov     [rax + 0x198], r8
    mov     qword [rax + 0x1a0], 0
    mov     [rax + 0x1a8], ebx
    mov     dword [rax + 0x1ac], 1
    mov     qword [rax + 0x1b0], 0
    mov     qword [rax + 0x1b8], 0
    mov     qword [rax + 0x1c0], 0
    mov     qword [rax + 0x1c8], 0
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    inc     ebx
    cmp     ebx, 2
    jl      .bpr7_t6_pk
    lea     rdi, [rel k_pr7_flash_decode_q8rope_fp4nope_sm70]
    mov     esi, 12
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 64
    xor     r9d, r9d
    call    _pr7_prep_qmd
    lea     r8, [r13 + 0x20000]
    mov     [rax + 0x160], r8
    mov     [rax + 0x168], r13
    lea     r8, [r13 + 0x10000]
    mov     [rax + 0x170], r8
    lea     r8, [r13 + 0x11000]
    mov     [rax + 0x178], r8
    lea     r8, [r13 + 0x12000]
    mov     [rax + 0x180], r8
    lea     r8, [r13 + 0x13000]
    mov     [rax + 0x188], r8
    lea     r8, [r13 + 0x14000]
    mov     [rax + 0x190], r8
    lea     r8, [r13 + 0x15000]
    mov     [rax + 0x198], r8
    mov     qword [rax + 0x1a0], 0
    mov     dword [rax + 0x1a8], 1
    mov     dword [rax + 0x1ac], 1
    mov     dword [rax + 0x1b0], 1
    call    _pr7_exec_qmd
    test    rax, rax
    js      .bpr7_fail
    mov     rdi, r12
    lea     rsi, [r13 + 0x20000]
    mov     edx, (98304 + 96)
    call    gpu_dma_copy
    lfence
    movss   xmm0, [r12 + 0]
    divss   xmm0, [r12 + 98304 + 4]
    movss   xmm1, [r12 + 3071*4]
    divss   xmm1, [r12 + 98304 + 11*8 + 4]
    subss   xmm0, [rel f_pr7_one_half]
    andps   xmm0, [rel f_pr7_absmask]
    subss   xmm1, [rel f_pr7_one_half]
    andps   xmm1, [rel f_pr7_absmask]
    ucomiss xmm0, [rel f_pr7_tol]
    ja      .bpr7_t6_bad
    ucomiss xmm1, [rel f_pr7_tol]
    jbe     .bpr7_t6_ok
.bpr7_t6_bad:
    inc     dword [rsp + 32]
    lea     rdi, [rel m_bpr7_t6_f]
    jmp     .bpr7_t6_p
.bpr7_t6_ok:
    lea     rdi, [rel m_bpr7_t6_p]
.bpr7_t6_p:
    call    sys_write_str

    cmp     dword [rsp + 32], 0
    jne     .bpr7_fail
    lea     rdi, [rel m_bpr7_all_ok]
    call    sys_write_str
    xor     eax, eax
    jmp     .bpr7_ret
.bpr7_fail:
    lea     rdi, [rel m_bpr7_all_f]
    call    sys_write_str
    mov     eax, -1
.bpr7_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 16
f_pr7_absmask:  dd 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
f_pr7_two:      dd 0x40000000
f_pr7_one_half: dd 0x3fc00000
f_pr7_tol:      dd 0x3c23d70a
align 4
d_pr7_fd_divs:  dd 1, 7, 13, 64, 248320, 0x80000001
d_pr7_fd_ns:    dd 0, 1, 6, 7, 8, 12, 13, 63, 64, 65, 248319, 248320, 0x7fffffff, 0x80000000, 0xfffffffb, 0xffffffff
m_bpr7_hdr:     db "[V100-BENCH] Live Dual-V100 SM70 Silicon Verification (all 7 SM70 ext kernels):", 10, 0
m_bpr7_t1_p:    db "  [PASS] 1/6 k_pr7_tap_f32_to_f16_clamped_sm70 (+-1e6/+-Inf/NaN -> exact FP16 clamp)", 10, 0
m_bpr7_t1_f:    db "  [FAIL] 1/6 k_pr7_tap_f32_to_f16_clamped_sm70", 10, 0
m_bpr7_t2_p:    db "  [PASS] 2/6 k_pr7_fast_divmod_u32_sm70 (96/96 boundary u32 div/mod exact)", 10, 0
m_bpr7_t2_f:    db "  [FAIL] 2/6 k_pr7_fast_divmod_u32_sm70", 10, 0
m_bpr7_t3_p:    db "  [PASS] 3/6 k_pr7_i8g64_v2_unpack_test_sm70 (v2 0x4800 subnormal-free & v1 compat exact)", 10, 0
m_bpr7_t3_f:    db "  [FAIL] 3/6 k_pr7_i8g64_v2_unpack_test_sm70", 10, 0
m_bpr7_t4_p:    db "  [PASS] 4/6 k_pr7_top20_merge_sm70 (5120+5120 K=20 lowest-ID tie-break + NaN guard exact)", 10, 0
m_bpr7_t4_f:    db "  [FAIL] 4/6 k_pr7_top20_merge_sm70", 10, 0
m_bpr7_t5_p:    db "  [PASS] 5/6 k_pr7_flash_decode_fp16q_q8kv_sm70 (FP16-Q HMMA.884 exact output)", 10, 0
m_bpr7_t5_f:    db "  [FAIL] 5/6 k_pr7_flash_decode_fp16q_q8kv_sm70", 10, 0
m_bpr7_t6_p:    db "  [PASS] 6/6 k_pr7_kv_pack_fp4_nope_sm70 + k_pr7_flash_decode_q8rope_fp4nope_sm70 exact", 10, 0
m_bpr7_t6_f:    db "  [FAIL] 6/6 k_pr7_kv_pack_fp4_nope_sm70 + k_pr7_flash_decode_q8rope_fp4nope_sm70", 10, 0
s_kv_vc_sfx:    db "/kv_v_center.safetensors", 0
m_kv_vc_ok1:    db "[KV-FP4] V-centering active (16x4x256 F32, 32 KiB/GPU): ", 0
m_kv_vc_k8v4_ok1: db "[KV-K8V4] V-centering active (16x4x256 F32, 32 KiB/GPU): ", 0
m_kv_vc_k8v4_miss: db "[INFO] --kv-k8v4: kv_v_center.safetensors not found; using uncentered V (pass --kv-v-center <path> or --no-kv-v-center)", 10, 0
m_kv_k8v4_ok:   db "[OK] KV cache: K8V4 (Q8_0_64 K + FP4-E2M1 g=32 V, 832 B/tok/L/GPU, -23.53% vs Q8_0_64)", 10, 0
m_kv_vc_ok2:    db 10, 0
m_kv_vc_err1:   db "[ERR] invalid or missing kv_v_center safetensors: ", 0
m_kv_vc_err2:   db " (expected single F32 [16,4,256] tensor 'kv_v_center', 65536 B finite payload)", 10, 0
m_kv_vc_dma_err: db "[ERR] failed to allocate/DMA kv_v_center VRAM slab (or GPU poisoned)", 10, 0
m_kv_vc_perr:   db "[ERR] model directory path too long for kv_v_center.safetensors auto-detect", 10, 0
m_bpr7_all_ok:  db "[V100-BENCH] ALL 6/6 LIVE SILICON TESTS PASSED (7/7 SM70 ext kernels verified!)", 10, 0
m_bpr7_all_f:   db "[V100-BENCH] ONE OR MORE LIVE SILICON TESTS FAILED!", 10, 0
section .text

%include "frspec_special_pin.inc"
%include "spec_ctrl_runtime.inc"
%include "sampler_x86.inc"
%include "ev_tau_runtime.inc"
%include "dflash2_runtime.inc"
%include "dlsa_runtime.inc"
%include "vision_runtime.inc"
%include "vision_engine.inc"
%include "prefix_cache_x86.inc"
%include "urc_df2_ring.inc"
%include "serve_async_ttft.inc"
%include "hgca_avx2.inc"
%include "parallel_batch_runtime.inc"
%include "loop_runtime.inc"
%include "loop_engine.inc"
%define SERVING_SAFETY_EXPORT
%include "serving_safety.inc"
%include "serve_scale_runtime.inc"
%include "tp1_engine.inc"
%include "spec_sass_mindgit.inc"
%include "spec_sass_swap.inc"
%include "spec_sass_legal.inc"
%include "spec_sass_mutate.inc"
%include "spec_sass_judge.inc"
%include "spec_sass_evolve.inc"
%include "hw_sdc_runtime.inc"
