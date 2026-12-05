%assign _r 128
%rep 127
    %xdefine R%[_r] _r
    %assign _r _r+1
%endrep

; ============================================================================
; kernels_gemm_f16_128x128_4w_sm70.asm - Experiment Q5 (v2: 9.2 KB L0 I-Cache!)
;   4-Warp 64x64/Warp (regs=255, 2 CTAs/SM) 128x128x32 Pure-FP16 Volta HMMA.884
;   Single-stage XOR-flipped main loop (~9.3 KB < 12 KB Volta L0 I-Cache!)
;   + 100% !Y st=2 HMMA cadence + 0-way SMEM bank conflicts + interleaved STS/LDS!
; ============================================================================

global k_gemm_f16_128x128_4w_sm70

%macro Q5_HMMA_4STEP 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; lsu_kind:
;   1 = S_LDS_128         dst(%7), addr(%8), off(%9), ctrl(%10)
;   2 = S_LDG_E_128_NC    dst(%7), addr(%8), off(%9), ctrl(%10)
;   3 = S_LDG_E_128_NC    dst(%7), addr(%8), off(%9), ctrl(%10), pred(%11)
;   4 = S_STS_128         addr(%7), off(%8), src(%9), ctrl(%10)
;   5 = S_IMAD_WIDE_U32_I dst(%7), a(%8), imm(%9), c(%7), ctrl(%10)
;   6 = S_BAR_SYNC        ctrl(%10)
;   7 = S_LOP3_I          dst(%7), src(%7), imm(%8), LOP3_XOR, ctrl(%10)
%macro Q5_HMMA_4STEP_OP 11
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
%if %6 == 1
    S_LDS_128          %7, %8, %9, %10
%elif %6 == 2
    S_LDG_E_128_NC     %7, %8, %9, %10
%elif %6 == 3
    S_LDG_E_128_NC     %7, %8, %9, %10, %11
%elif %6 == 4
    S_STS_128          %7, %8, %9, %10
%elif %6 == 5
    S_IMAD_WIDE_U32_I  %7, %8, %9, %7, %10
%elif %6 == 6
    S_BAR_SYNC         %10
%elif %6 == 7
    S_LOP3_I           %7, %7, %8, LOP3_XOR, %10
%endif
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 2 interleaved XOR ops (after STEP0 and STEP2, keeping exact 2c HMMA cadence!)
%macro Q5_HMMA_4STEP_2XOR 9
    ; args: acc, ax, bw, c0, c3, reg1, ctrl1, reg2, ctrl2
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
    S_LOP3_I           %6, %6, 0x4000, LOP3_XOR, %7
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_I           %8, %8, 0x4000, LOP3_XOR, %9
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; One K=8 slice (128 HMMA.884). All stage bits (0x0000/0x4000) live inside R232..R241!
; args: cur_x, cur_w, wait_mask, end_mode, do_lds_ki0, nxt_x, nxt_w, lds_x_reg, lds_w_reg, lds_bar, aux_mode
%macro Q5_SLICE_K8 11
    %assign _ki 0
    %rep 2
        %assign _x0 (%1 +  0 + 2*_ki)
        %assign _x1 (%1 +  4 + 2*_ki)
        %assign _x2 (%1 +  8 + 2*_ki)
        %assign _x3 (%1 + 12 + 2*_ki)
        %assign _w0 (%2 +  0 + 2*_ki)
        %assign _w1 (%2 +  4 + 2*_ki)
        %assign _w2 (%2 +  8 + 2*_ki)
        %assign _w3 (%2 + 12 + 2*_ki)

        ; ---- Subtile (0, 0): acc=0 ----
        %if _ki == 0
            %if %11 == 4
                Q5_HMMA_4STEP_OP 0, _x0, _w0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R232, 0x2000, R208, CTRL_RD_WAIT(5, 2, 1), PRED_PT
            %else
                Q5_HMMA_4STEP    0, _x0, _w0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            %endif
        %else
            %if %11 == 1
                Q5_HMMA_4STEP_OP 0, _x0, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 2, R192, R224, 0,  CTRL_WR_WAIT(0, 32, 1), PRED_PT
            %elif %11 == 2
                Q5_HMMA_4STEP_OP 0, _x0, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 3, R208, R228, 0,  CTRL_WR(1, 1), PRED_P0
            %elif %11 == 3
                Q5_HMMA_4STEP_OP 0, _x0, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R232, 0x0000, R192, CTRL_RD_WAIT(5, 1, 1), PRED_PT
            %else
                Q5_HMMA_4STEP    0, _x0, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
            %endif
        %endif

        ; ---- Subtile (0, 1): acc=8 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 8, _x0, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%6+0), %8, 0x000, CTRL_WR_WAIT(%10, 16, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 8, _x0, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R233, 0x2000, R212, CTRL_RD(5, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    8, _x0, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (0, 2): acc=16 ----
        %if _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R232, 0x3000, R216, CTRL_RD(5, 1), PRED_PT
        %elif _ki == 1 && %11 == 1
            Q5_HMMA_4STEP_OP 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 2, R196, R224, 16, CTRL_WR(0, 1), PRED_PT
        %elif _ki == 1 && %11 == 2
            Q5_HMMA_4STEP_OP 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 3, R212, R228, 16, CTRL_WR(1, 1), PRED_P0
        %elif _ki == 1 && %11 == 3
            Q5_HMMA_4STEP_OP 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R233, 0x0000, R196, CTRL_RD(5, 1), PRED_PT
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%6+0), %8, 0x000, CTRL_WR_WAIT(%10, 16, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (0, 3): acc=24 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%6+4), %8, 0x400, CTRL_WR(%10, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 4, R233, 0x3000, R220, CTRL_RD(5, 1), PRED_PT
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%6+4), %8, 0x400, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        %endif

        ; ---- Subtile (1, 3): acc=56 ----
        %if _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 56, _x1, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 6, 0, 0, 0, CTRL_ALU(5), PRED_PT
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 56, _x1, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%6+8), %8, 0x800, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    56, _x1, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (1, 2): acc=48 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%6+8), %8, 0x800, CTRL_WR(%10, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 5, R228, R244, 64, CTRL_ALU(1), PRED_PT
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%6+12), %8, 0xC00, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (1, 1): acc=40 ----
        %if _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_OP 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 5, R230, R244, 64, CTRL_ALU(1), PRED_PT
        %elif _ki == 1 && %11 == 1
            Q5_HMMA_4STEP_OP 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 2, R200, R226, 0,  CTRL_WR(0, 1), PRED_PT
        %elif _ki == 1 && %11 == 2
            Q5_HMMA_4STEP_OP 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 3, R216, R230, 0,  CTRL_WR(1, 1), PRED_P2
        %elif _ki == 1 && %11 == 3
            Q5_HMMA_4STEP_OP 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R232, 0x1000, R200, CTRL_RD(5, 1), PRED_PT
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+0), %9, 0x000, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (1, 0): acc=32 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%6+12), %8, 0xC00, CTRL_WR(%10, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            ; Flip STS offsets R232, R233 ^= 0x4000 (wait bar 5 = mask 32 -> 0 WAR!)
            Q5_HMMA_4STEP_2XOR 32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), R232, CTRL_WAIT(32, 1), R233, CTRL_ALU(1)
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%7+4), %9, 0x400, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        %endif

        ; ---- Subtile (2, 0): acc=64 ----
        %if _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_2XOR 64, _x2, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), R234, CTRL_ALU(1), R238, CTRL_ALU(1)
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 64, _x2, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+8), %9, 0x800, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    64, _x2, _w0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (2, 1): acc=72 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+0), %9, 0x000, CTRL_WR(%10, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_2XOR 72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), R235, CTRL_ALU(1), R239, CTRL_ALU(1)
        %elif _ki == 1 && %11 == 4
            Q5_HMMA_4STEP_OP 72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+12), %9, 0xC00, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (2, 2): acc=80 ----
        %if _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_2XOR 80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), R236, CTRL_ALU(1), R240, CTRL_ALU(1)
        %elif _ki == 1 && %11 == 1
            Q5_HMMA_4STEP_OP 80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 2, R204, R226, 16, CTRL_WR(0, 1), PRED_PT
        %elif _ki == 1 && %11 == 2
            Q5_HMMA_4STEP_OP 80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 3, R220, R230, 16, CTRL_WR(1, 1), PRED_P2
        %elif _ki == 1 && %11 == 3
            Q5_HMMA_4STEP_OP 80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 4, R233, 0x1000, R204, CTRL_RD(5, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (2, 3): acc=88 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%7+4), %9, 0x400, CTRL_WR(%10, 1), PRED_PT
        %elif _ki == 0 && %11 == 4
            Q5_HMMA_4STEP_2XOR 88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), R237, CTRL_ALU(1), R241, CTRL_ALU(1)
        %elif _ki == 1 && %11 == 3
            Q5_HMMA_4STEP_OP 88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 5, R224, R244, 64, CTRL_ALU(1), PRED_PT
        %else
            Q5_HMMA_4STEP    88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        %endif

        ; ---- Subtile (3, 3): acc=120 ----
        %if _ki == 1 && %11 == 3
            Q5_HMMA_4STEP_OP 120, _x3, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 5, R226, R244, 64, CTRL_ALU(1), PRED_PT
        %else
            Q5_HMMA_4STEP    120, _x3, _w3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (3, 2): acc=112 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 112, _x3, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+8), %9, 0x800, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    112, _x3, _w2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (3, 1): acc=104 ----
        %if _ki == 0 && %5 == 1
            Q5_HMMA_4STEP_OP 104, _x3, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%7+12), %9, 0xC00, CTRL_WR(%10, 1), PRED_PT
        %else
            Q5_HMMA_4STEP    104, _x3, _w1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif

        ; ---- Subtile (3, 0): acc=96 ----
        %if _ki == 1
            %if %4 == 0
                Q5_HMMA_4STEP  96, _x3, _w0, CTRL_ALU(2), CTRL_RD(4, 2)
            %else
                Q5_HMMA_4STEP  96, _x3, _w0, CTRL_ALU(2), CTRL_WR(2, 2)
            %endif
        %else
            Q5_HMMA_4STEP      96, _x3, _w0, CTRL_ALU(2), CTRL_ALU(2)
        %endif
        %assign _ki (_ki + 1)
    %endrep
%endmacro

%macro Q5_BK32_STAGE 2
    ; args: do_ldg (1/0), unique_lbl
    Q5_SLICE_K8 128, 144, 4, 0, 1, 160, 176, R235, R239, 3, (1 * %1)
    Q5_SLICE_K8 160, 176, 8, 0, 1, 128, 144, R236, R240, 2, (2 * %1)
    Q5_SLICE_K8 128, 144, 4, 0, 1, 160, 176, R237, R241, 3, (3 * %1)

%if %1 == 1
    S_BRA               .%2_noz, PRED_P6, CTRL_ALU(5)
    S_MOV_I             R208, 0, CTRL_WAIT(2, 1), PRED_NP0
    S_MOV_I             R209, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R210, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R211, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R212, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R213, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R214, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R215, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R216, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R217, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R218, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R219, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R220, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R221, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R222, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R223, 0, CTRL_ALU(6), PRED_NP2
.%2_noz:
    Q5_SLICE_K8 160, 176, 8, 0, 0, 128, 144, R234, R238, 2, 4
%else
    Q5_SLICE_K8 160, 176, 8, 1, 0, 128, 144, R234, R238, 2, 0
    S_NOP               CTRL_WAIT_YLD(20, 12)
    S_NOP               CTRL_YLD(12)
%endif
%endmacro

%macro Q5_PROLOGUE_STAGE0 0
    S_LDG_E_128_NC      R192, R224, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_NC      R196, R224, 16, CTRL_WR(0, 1)
    S_LDG_E_128_NC      R200, R226, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_NC      R204, R226, 16, CTRL_WR(0, 1)
    S_LDG_E_128_NC      R208, R228, 0,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128_NC      R212, R228, 16, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128_NC      R216, R230, 0,  CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128_NC      R220, R230, 16, CTRL_WR(1, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R224, R244, 64, R224, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R226, R244, 64, R226, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R228, R244, 64, R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R230, R244, 64, R230, CTRL_ALU(1)
    S_BRA               .p0_noz, PRED_P6, CTRL_ALU(5)
    S_MOV_I             R208, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R209, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R210, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R211, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R212, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R213, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R214, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R215, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R216, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R217, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R218, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R219, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R220, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R221, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R222, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R223, 0, CTRL_ALU(6), PRED_NP2
.p0_noz:
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1)
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 1)
    S_STS_128           R232, 0x1000, R200, CTRL_RD(5, 1)
    S_STS_128           R233, 0x1000, R204, CTRL_RD(5, 1)
    S_STS_128           R232, 0x2000, R208, CTRL_RD(5, 1)
    S_STS_128           R233, 0x2000, R212, CTRL_RD(5, 1)
    S_STS_128           R232, 0x3000, R216, CTRL_RD(5, 1)
    S_STS_128           R233, 0x3000, R220, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Flip STS offsets to Stage 1 (+0x4000) while LDS offsets stay at Stage 0 (+0x0000)!
    S_LOP3_I            R232, R232, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R233, R233, 0x4000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R128, R234, 0x0000, CTRL_WR(2, 1)
    S_LDS_128           R132, R234, 0x0400, CTRL_WR(2, 1)
    S_LDS_128           R136, R234, 0x0800, CTRL_WR(2, 1)
    S_LDS_128           R140, R234, 0x0C00, CTRL_WR(2, 1)
    S_LDS_128           R144, R238, 0x0000, CTRL_WR(2, 1)
    S_LDS_128           R148, R238, 0x0400, CTRL_WR(2, 1)
    S_LDS_128           R152, R238, 0x0800, CTRL_WR(2, 1)
    S_LDS_128           R156, R238, 0x0C00, CTRL_WR(2, 2)
%endmacro

%macro EMIT_4W_EP_ROW 6
    S_IADD3_I           R150, R146, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R150, R142, CTRL_YLD(13)
    S_IMAD_R            R154, R150, R140, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R152, R154, 4, R136, CTRL_WAIT(32, 6)
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)

    S_LDG_E_64          R156, R152, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R158, R152, 16,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R160, R152, 64,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_64          R162, R152, 80,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_64          R164, R152, 128, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_64          R166, R152, 144, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_64          R168, R152, 192, CTRL_WR(3, 1), PRED_P0
    S_LDG_E_64          R170, R152, 208, CTRL_WR(3, 4), PRED_P0
    S_FADD_R            (%3+0), (%3+0), R156, CTRL_WAIT(1, 1)
    S_FADD_R            (%3+1), (%3+1), R157, CTRL_ALU(1)
    S_FADD_R            (%3+4), (%3+4), R158, CTRL_ALU(1)
    S_FADD_R            (%3+5), (%3+5), R159, CTRL_ALU(1)
    S_FADD_R            (%4+0), (%4+0), R160, CTRL_WAIT(2, 1)
    S_FADD_R            (%4+1), (%4+1), R161, CTRL_ALU(1)
    S_FADD_R            (%4+4), (%4+4), R162, CTRL_ALU(1)
    S_FADD_R            (%4+5), (%4+5), R163, CTRL_ALU(1)
    S_FADD_R            (%5+0), (%5+0), R164, CTRL_WAIT(4, 1)
    S_FADD_R            (%5+1), (%5+1), R165, CTRL_ALU(1)
    S_FADD_R            (%5+4), (%5+4), R166, CTRL_ALU(1)
    S_FADD_R            (%5+5), (%5+5), R167, CTRL_ALU(1)
    S_FADD_R            (%6+0), (%6+0), R168, CTRL_WAIT(8, 1)
    S_FADD_R            (%6+1), (%6+1), R169, CTRL_ALU(1)
    S_FADD_R            (%6+4), (%6+4), R170, CTRL_ALU(1)
    S_FADD_R            (%6+5), (%6+5), R171, CTRL_ALU(6)
.%1_st:
    S_STG_E_64          R152, 0,   (%3+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 16,  (%3+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 64,  (%4+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 80,  (%4+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 128, (%5+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 144, (%5+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 192, (%6+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 208, (%6+4), CTRL_RD(5, 4), PRED_P0
%endmacro


; FP16-output epilogue row (c0[0x18c] == 2): packs 8 float2 pairs -> 8 u32 half2 STG.E!
%macro EMIT_4W_EP_ROW_F16 5
    ; args: row_off, c0, c1, c2, c3
    S_IADD3_I           R150, R146, %1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R150, R142, CTRL_YLD(13)
    S_IMAD_R            R154, R150, R140, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R152, R154, 2, R136, CTRL_WAIT(32, 6)
    DQ_PACK4_F16        (%2+0), (%2+1), (%2+4), (%2+5), R156, R157
    DQ_PACK4_F16        (%3+0), (%3+1), (%3+4), (%3+5), R158, R159
    DQ_PACK4_F16        (%4+0), (%4+1), (%4+4), (%4+5), R160, R161
    DQ_PACK4_F16        (%5+0), (%5+1), (%5+4), (%5+5), R162, R163
    S_STG_E             R152, 0,   R156, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 8,   R157, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 32,  R158, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 40,  R159, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 64,  R160, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 72,  R161, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 96,  R162, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R152, 104, R163, CTRL_RD(5, 4), PRED_P0
%endmacro

align 256
k_gemm_f16_128x128_4w_sm70:
    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R129, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R130, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R132, 0x178, CTRL_ALU(1)
    S_MOV_C0            R133, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R143, 0x184, CTRL_ALU(1)
    S_MOV_C0            R144, 0x188, CTRL_ALU(1)
    S_MOV_C0            R140, 0x194, CTRL_ALU(6)
    S_LDG_E             R134, R132, 16, CTRL_WR(4, 1)
    S_MOV_I             R244, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R140, 0, CTRL_YLD(13)

    S_MOV_R             R140, R129, CTRL_WAIT(15, 6)
    S_SEL_R             R129, R130, R140, P1, CTRL_ALU(1)
    S_SEL_R             R130, R140, R130, P1, CTRL_ALU(6)

    S_SHF_R_U32_I       R141, R128, 1, CTRL_ALU(1)
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R145, R129, 128, R141, CTRL_ALU(1)
    S_IMAD_I            R146, R130, 128, R141, CTRL_ALU(6)
    S_IADD3_I           R147, R145, 64, RZ, CTRL_ALU(1)
    S_IADD3_I           R148, R146, 64, RZ, CTRL_ALU(6)

    S_IADD3_I           R149, R130, 1, RZ, CTRL_ALU(6)
    S_SHL_I             R149, R149, 7, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R146, R134, CTRL_WAIT(16, 1)
    S_ISETP_U32_R       CMP_LT, P2, R148, R134, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R149, R134, CTRL_YLD(13)

    S_MOV_C0            R224, 0x168, CTRL_ALU(1)
    S_MOV_C0            R225, 0x16c, CTRL_ALU(1)
    S_SHL_I             R149, R142, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R226, R147, R144, R224, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R224, R145, R144, R224, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R226, R149, 1, R226, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R224, R149, 1, R224, CTRL_ALU(1)

    S_MOV_C0            R228, 0x170, CTRL_ALU(1)
    S_MOV_C0            R229, 0x174, CTRL_ALU(1)
    S_SHL_I             R149, R142, 4, CTRL_ALU(6)
    S_IMAD_R            R150, R146, R143, R149, CTRL_ALU(1)
    S_IMAD_R            R151, R148, R143, R149, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R230, R151, 2, R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R228, R150, 2, R228, CTRL_ALU(1)

    ; 0-way bank-conflict swizzle for STS.128: ((row_ld>>1) ^ ((row_ld>>2)&2)) & 3
    S_SHF_R_U32_I       R152, R141, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R154, R141, 2, CTRL_ALU(1)
    S_SHL_I             R153, R142, 1, CTRL_ALU(6)
    S_LOP3_I            R154, R154, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R152, R154, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R152, R152, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R153, R152, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R152, R152, 4, CTRL_ALU(6)
    S_IMAD_I            R232, R141, 64, R152, CTRL_ALU(6)
    S_LOP3_I            R233, R232, 16, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R154, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R155, R154, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R156, R154, 1, CTRL_ALU(6)

    S_LOP3_I            R157, R131, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R158, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R159, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R160, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R158, R158, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R159, R159, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R160, R160, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R161, R160, 4, R157, CTRL_ALU(1)
    S_IMAD_I            R162, R160, 4, R157, CTRL_ALU(6)
    S_IMAD_I            R161, R158, 8, R161, CTRL_ALU(1)
    S_IMAD_I            R162, R159, 8, R162, CTRL_ALU(6)

    ; 0-way bank-conflict smem_X LDS offsets (R234..R237)
    S_SHF_R_U32_I       R163, R161, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R161, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R161, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R234, R156, 0x1000, R163, CTRL_ALU(6)
    S_IADD3_I           R234, R234, 0x2000, RZ, CTRL_ALU(6)
    S_LOP3_I            R235, R234, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R236, R234, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R237, R234, 48, LOP3_XOR, CTRL_ALU(1)

    ; 0-way bank-conflict smem_W LDS offsets (R238..R241)
    S_SHF_R_U32_I       R163, R162, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R162, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R162, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R238, R155, 0x1000, R163, CTRL_ALU(6)
    S_LOP3_I            R239, R238, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R240, R238, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R241, R238, 48, LOP3_XOR, CTRL_ALU(1)

    ; k_iters (R242) = (K >> 5) - 1, k_ctr (R243) = 0 (works for ANY K % 32 == 0!)
    S_SHF_R_U32_I       R242, R143, 5, CTRL_ALU(6)
    S_IADD3_I           R242, R242, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R243, 0, CTRL_ALU(6)

    Q5_PROLOGUE_STAGE0

    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .g4w_tail, PRED_NP3, CTRL_ALU(5)

.g4w_lp:
    Q5_BK32_STAGE       1, s0

    S_IADD3_I           R243, R243, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .g4w_lp, PRED_P3, CTRL_ALU(5)

.g4w_tail:
    Q5_BK32_STAGE       0, tail

    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R129, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R130, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R136, 0x160, CTRL_ALU(1)
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x178, CTRL_ALU(1)
    S_MOV_C0            R139, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(1)
    S_MOV_C0            R141, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R147, 0x190, CTRL_ALU(1)
    S_MOV_C0            R148, 0x194, CTRL_ALU(6)
    S_LDG_E             R142, R138, 16, CTRL_WR(4, 1)

    S_ISETP_U32_I       CMP_NE, P4, R147, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R141, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R141, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R148, 0, CTRL_YLD(13)
    S_SEL_R             R140, R147, R140, P4, CTRL_ALU(1)

    S_MOV_R             R149, R129, CTRL_WAIT(15, 6)
    S_SEL_R             R129, R130, R149, P1, CTRL_ALU(1)
    S_SEL_R             R130, R149, R130, P1, CTRL_ALU(6)

    S_SHF_R_U32_I       R132, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R133, R132, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R132, R132, 1, CTRL_ALU(6)

    S_LOP3_I            R134, R131, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R135, R131, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R145, R145, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R134, R145, 4, R134, CTRL_ALU(1)
    S_IMAD_I            R135, R144, 8, R135, CTRL_ALU(6)
    S_IMAD_I            R134, R143, 8, R134, CTRL_ALU(6)

    S_IMAD_I            R146, R130, 128, R134, CTRL_ALU(1)
    S_IMAD_I            R145, R129, 128, R135, CTRL_ALU(6)
    S_IMAD_I            R146, R132, 64, R146, CTRL_ALU(1)
    S_IMAD_I            R145, R133, 64, R145, CTRL_ALU(6)
    S_BRA               .g4w_ep_f16, PRED_P6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R136, R145, 4, R136, CTRL_WAIT(16, 6)

    EMIT_4W_EP_ROW g4w_r0, 0,   0,  8, 16, 24
    EMIT_4W_EP_ROW g4w_r1, 2,   2, 10, 18, 26
    EMIT_4W_EP_ROW g4w_r2, 16, 32, 40, 48, 56
    EMIT_4W_EP_ROW g4w_r3, 18, 34, 42, 50, 58
    EMIT_4W_EP_ROW g4w_r4, 32, 64, 72, 80, 88
    EMIT_4W_EP_ROW g4w_r5, 34, 66, 74, 82, 90
    EMIT_4W_EP_ROW g4w_r6, 48, 96, 104, 112, 120
    EMIT_4W_EP_ROW g4w_r7, 50, 98, 106, 114, 122

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.g4w_ep_f16:
    S_IMAD_WIDE_U32_I   R136, R145, 2, R136, CTRL_WAIT(16, 6)

    EMIT_4W_EP_ROW_F16 0,   0,  8, 16, 24
    EMIT_4W_EP_ROW_F16 2,   2, 10, 18, 26
    EMIT_4W_EP_ROW_F16 16, 32, 40, 48, 56
    EMIT_4W_EP_ROW_F16 18, 34, 42, 50, 58
    EMIT_4W_EP_ROW_F16 32, 64, 72, 80, 88
    EMIT_4W_EP_ROW_F16 34, 66, 74, 82, 90
    EMIT_4W_EP_ROW_F16 48, 96, 104, 112, 120
    EMIT_4W_EP_ROW_F16 50, 98, 106, 114, 122

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
