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
%include "kernels_gemm_f16_128x128_sm70.asm"
%include "kernels_gemm_f16_128x128_4w_sm70.asm"
%include "kernels_qwen38_sm70.asm"
%include "kernels_nvlink_q38_sm70.asm"
%include "kernels_q3_conv_ab_sm70.asm"
%include "kernels_q4_gdn_wy_sm70.asm"
%include "kernels_q6_streamk_sm70.asm"
%include "kernels_q8_fa2_256_sm70.asm"
%include "kernels_q9a_ab_hmma_sm70.asm"
%include "kernels_trackb_128x256_sm70.asm"
%include "kernels_trackc_gdn_nvlink_sm70.asm"
%include "kernels_tracka_fused_dq_sm70.asm"
%include "kernels_trackab_fused_128x256_sm70.asm"
%include "kernels_trackd_dflash2_sm70.asm"
%include "kernels_p3_nongemm_sm70.asm"
%include "kernels_p2_nvlink_sm70.asm"
%include "kernels_p1_256x128_sm70.asm"
%include "kernels_q19_decode_rocket_sm70.asm"
%include "kernels_q20_h884_sm70.asm"
%include "kernels_q20_gdn_f16_sm70.asm"
%include "kernels_q21_compact_decode_sm70.asm"
%include "kernels_q22_decode_bw_sm70.asm"
%include "kernels_q23_m6lite_sm70.asm"
%include "kernels_diamond_vfp6_sm70.asm"
%include "kernels_diamond_fast_sm70.asm"
%include "kernels_top7_sm70.asm"
%include "kernels_vision_sm70.asm"
%include "kernels_q26_bn16_bn32_sm70.asm"
%include "kernels_q28_loop_adapter_sm70.asm"
%include "kernels_pr7_v100_sm70.asm"

S_PAD_256
sass_kernels_end:
