global k_nvlink_barrier_only
align 256
k_nvlink_barrier_only:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)

    S_LDG_E             R8, R6, 0, CTRL_WR(0, 4)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R8, CTRL_RD(1, 2)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(2, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R2, R8, CTRL_ALU(6)
.bo_spin:
    S_LDG_E_STRONG_SYS  R9, R4, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R9, R8, CTRL_WAIT_YLD(1, 13)
    S_BRA               .bo_spin, PRED_P1, CTRL_ALU(5)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
