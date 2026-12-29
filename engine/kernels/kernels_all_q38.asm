bits 64
default rel

%include "sass_sm70.inc"

%define F32_ZERO 0x00000000
%define F32_ONE  0x3f800000

%macro S_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

%macro S_Q4K_PAD_256 0
    S_PAD_256
%endmacro

section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:

%include "hmma_64x64_sm70.inc"
%include "kernels_dequant_sm70.asm"
%include "kernels_gemm_f16_sm70.asm"
%include "kernels_gemm_f16_128x128_4w_sm70.asm"
%include "kernels_qwen38_sm70.asm"
%include "kernels_nvlink_q38_sm70.asm"
%include "kernels_gdn_nvlink_sm70.asm"
%include "kernels_dflash2_sm70.asm"
%include "kernels_nongemm_fused_sm70.asm"
%include "kernels_nvlink_overlap_sm70.asm"
%include "kernels_gemm_256x128_soa16_sm70.asm"
%include "kernels_decode_hmma_sm70.asm"
%include "kernels_gemm_256x128_h884_sm70.asm"
%include "kernels_gdn_f16_sm70.asm"
%include "kernels_decode_rd32_sm70.asm"
%include "kernels_gdn_decode_fused_sm70.asm"
%include "kernels_diamond_vfp6_sm70.asm"
%include "kernels_diamond_fast_sm70.asm"
%include "kernels_spec_decode_ext_sm70.asm"
%include "kernels_vision_sm70.asm"
%include "kernels_batched_decode_sm70.asm"
%include "kernels_loop_adapter_sm70.asm"
%include "kernels_v100_ext_sm70.asm"
%include "kernels_df2_retrieve_sm70.asm"
%include "kernels_fa2_q8_prefill_sm70.asm"
%include "kernels_fa_verify_hmma_q8_sm70.asm"
%include "kernels_fa2_fp4_prefill_sm70.asm"
%include "kernels_fa_verify_hmma_fp4_sm70.asm"
%include "kernels_df2_swa_hmma_sm70.asm"
%include "kernels_b1_fused_sm70.asm"
%define BN16F_PART1_ONLY
%include "kernels_bn16_fused_sm70.asm"
%undef BN16F_PART1_ONLY
%include "kernels_attn_multislot_sm70.asm"
%include "kernels_dlsa_sm70.asm"
%include "kernels_df2_multislot_sm70.asm"
%include "kernels_kv_k8v4_sm70.asm"
%include "kernels_diamond_v3_sm70.asm"
%include "kernels_lmhead_1bit_sm70.asm"
%include "kernels_diamond_v3_fast_sm70.asm"
%include "kernels_diamond_v3_decode_sm70.asm"
%include "kernels_tp1_sm70.asm"
%define BN16F_PART2_ONLY
%include "kernels_bn16_fused_sm70.asm"
%undef BN16F_PART2_ONLY
%include "kernels_hw_sdc_sm70.asm"
%include "kernels_k8v4_attn_ms_sm70.asm"
%define BN16F_PART3_ONLY
%include "kernels_bn16_fused_sm70.asm"
%undef BN16F_PART3_ONLY
%include "kernels_gdn_multislot_v2_sm70.asm"
%include "kernels_i8g64_16w_v2_sm70.asm"
%include "kernels_bn32_v2_sm70.asm"
%include "kernels_batch_top20_sm70.asm"
%include "kernels_i3g128_v2_sm70.asm"
%include "kernels_tp1_fullwidth_sm70.asm"

S_PAD_256
sass_kernels_end:
