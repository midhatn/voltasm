; ============================================================================
; nvrm_consts.inc - Exact NVIDIA 580.196.07 + UVM + Volta QMDv02_02
;                   constants, ioctl numbers, and struct offsets for GV100 (V100)
; Pure x86-64 NASM assembly (zero libc, zero libcuda.so)
; ============================================================================

; --- Linux x86-64 syscalls ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_fstat               5
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_sched_yield         24
%define SYS_clock_gettime       228
%define SYS_exit_group          231
%define SYS_openat              257

%define AT_FDCWD                -100
%define O_RDONLY                0
%define O_RDWR                  2
%define O_CLOEXEC               0x80000
%define O_RDWR_CLOEXEC          0x80002

%define PROT_READ               1
%define PROT_WRITE              2
%define PROT_RW                 3
%define MAP_SHARED              1
%define MAP_PRIVATE             2
%define MAP_FIXED               0x10
%define MAP_ANONYMOUS           0x20
%define MAP_PRIV_ANON           0x22
%define MAP_SHARED_FIXED        0x11
%define CLOCK_MONOTONIC         1

; --- NVRM ioctl command numbers (verified identical in 580.196.07 & 610.43.02) ---
%define IOCTL_NV_CARD_INFO          0xd20046c8  ; _IOWR('F', 200, nv_ioctl_card_info_t[64])
%define IOCTL_NV_REGISTER_FD        0xc00446c9  ; _IOWR('F', 201, nv_ioctl_register_fd_t)
%define IOCTL_NV_RM_FREE            0xc0104629  ; _IOWR('F', 0x29, NVOS00_PARAMETERS)
%define IOCTL_NV_RM_CONTROL         0xc020462a  ; _IOWR('F', 0x2a, NVOS54_PARAMETERS)
%define IOCTL_NV_RM_ALLOC           0xc020462b  ; _IOWR('F', 0x2b, NVOS21_PARAMETERS)
%define IOCTL_NV_RM_MAP_MEMORY      0xc038464e  ; _IOWR('F', 0x4e, nv_ioctl_nvos33_parameters_with_fd)
%define IOCTL_NV_RM_MAP_MEMORY_DMA  0xc0404657  ; _IOWR('F', 0x57, NVOS46_PARAMETERS)

; --- UVM ioctl command numbers (verified identical in 580.196.07) ---
%define IOCTL_UVM_INITIALIZE                0x30000001
%define IOCTL_UVM_MM_INITIALIZE             0x0000004b
%define IOCTL_UVM_REGISTER_GPU              0x00000025
%define IOCTL_UVM_REGISTER_GPU_VASPACE      0x00000019
%define IOCTL_UVM_REGISTER_CHANNEL          0x0000001b
%define IOCTL_UVM_ENABLE_PEER_ACCESS        0x0000001d
%define IOCTL_UVM_CREATE_EXTERNAL_RANGE     0x00000049
%define IOCTL_UVM_MAP_EXTERNAL_ALLOCATION   0x00000021
%define IOCTL_UVM_FREE                      0x00000022

; --- NVRM Class IDs (Volta GV100 / sm_70) ---
%define NV01_ROOT_CLIENT            0x00000041
%define NV01_DEVICE_0               0x00000080
%define NV20_SUBDEVICE_0            0x00002080
%define NV01_MEMORY_VIRTUAL         0x00000070
%define NV01_MEMORY_LOCAL_USER      0x00000040
%define NV01_MEMORY_SYSTEM          0x0000003e
%define FERMI_VASPACE_A             0x000090f1
%define FERMI_CONTEXT_SHARE_A       0x00009067
%define KEPLER_CHANNEL_GROUP_A      0x0000a06c
%define VOLTA_USERMODE_A            0x0000c361
%define VOLTA_CHANNEL_GPFIFO_A      0x0000c36f
%define VOLTA_COMPUTE_A             0x0000c3c0
%define VOLTA_DMA_COPY_A            0x0000c3b5

; --- NVRM Control Command IDs ---
%define NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2           0x00000205
%define NV2080_CTRL_CMD_GPU_GET_GID_INFO             0x2080014a
%define NV2080_CTRL_CMD_PERF_BOOST                   0x2080200a
%define NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE           0x2080130e
%define NVA06C_CTRL_CMD_GPFIFO_SCHEDULE              0xa06c0101
%define NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN 0xc36f0108

; --- Struct Sizes & Field Offsets (580.196.07 verified) ---

; nv_ioctl_card_info_t (72 bytes)
%define CARDINFO_SIZE           72
%define CARDINFO_VALID          0
%define CARDINFO_PCI_DOMAIN     4
%define CARDINFO_PCI_BUS        8
%define CARDINFO_GPU_ID         16
%define CARDINFO_FB_SIZE        48
%define CARDINFO_MINOR          56

; NVOS00_PARAMETERS (16 bytes, IOCTL_NV_RM_FREE)
%define NVOS00_SIZE             16
%define NVOS00_HROOT            0
%define NVOS00_HPARENT          4
%define NVOS00_HOLD             8
%define NVOS00_STATUS           12

; NVOS21_PARAMETERS (32 bytes)
%define NVOS21_SIZE             32
%define NVOS21_HROOT            0
%define NVOS21_HPARENT          4
%define NVOS21_HNEW             8
%define NVOS21_HCLASS           12
%define NVOS21_PPARMS           16
%define NVOS21_PARMSSIZE        24
%define NVOS21_STATUS           28

; NVOS54_PARAMETERS (32 bytes)
%define NVOS54_SIZE             32
%define NVOS54_HCLIENT          0
%define NVOS54_HOBJECT          4
%define NVOS54_CMD              8
%define NVOS54_FLAGS            12
%define NVOS54_PARAMS           16
%define NVOS54_PARAMSSIZE       24
%define NVOS54_STATUS           28

; nv_ioctl_nvos33_parameters_with_fd (56 bytes)
%define NVOS33FD_SIZE           56
%define NVOS33_HCLIENT          0
%define NVOS33_HDEVICE          4
%define NVOS33_HMEMORY          8
%define NVOS33_OFFSET           16
%define NVOS33_LENGTH           24
%define NVOS33_PLINEAR          32
%define NVOS33_STATUS           40
%define NVOS33_FLAGS            44
%define NVOS33_FD               48

; NVOS46_PARAMETERS (64 bytes)
%define NVOS46_SIZE             64
%define NVOS46_HCLIENT          0
%define NVOS46_HDEVICE          4
%define NVOS46_HDMA             8
%define NVOS46_HMEMORY          12
%define NVOS46_OFFSET           16
%define NVOS46_LENGTH           24
%define NVOS46_FLAGS            32
%define NVOS46_DMAOFFSET        48
%define NVOS46_STATUS           56

; NV0080_ALLOC_PARAMETERS (56 bytes)
%define NV0080_SIZE             56
%define NV0080_DEVICE_ID        0
%define NV0080_HCLIENT_SHARE    4
%define NV0080_VA_MODE          48

; NV2080_ALLOC_PARAMETERS (4 bytes)
%define NV2080_SIZE             4

; NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS (24 bytes)
%define NVMEMVIRT_SIZE          24
%define NVMEMVIRT_OFFSET        0
%define NVMEMVIRT_LIMIT         8
%define NVMEMVIRT_HVASPACE      16

; NV_VASPACE_ALLOCATION_PARAMETERS (56 bytes)
%define NVVASPACE_SIZE          56
%define NVVASPACE_INDEX         0
%define NVVASPACE_FLAGS         4
%define NVVASPACE_VASIZE        8
%define NVVASPACE_VABASE        40

; NV_MEMORY_ALLOCATION_PARAMS (128 bytes)
%define NVMEMALLOC_SIZE         128
%define NVMEMALLOC_OWNER        0
%define NVMEMALLOC_TYPE         4
%define NVMEMALLOC_FLAGS        8
%define NVMEMALLOC_ATTR         24
%define NVMEMALLOC_ATTR2        28
%define NVMEMALLOC_FORMAT       32
%define NVMEMALLOC_MEMSIZE      64
%define NVMEMALLOC_ALIGN        72
%define NVMEMALLOC_OFFSET       80
%define NVMEMALLOC_LIMIT        88

; NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS (20 bytes)
%define NVCHGRP_SIZE            20
%define NVCHGRP_ENGINETYPE      12

; NV_CTXSHARE_ALLOCATION_PARAMETERS (12 bytes)
%define NVCTXSHARE_SIZE         12
%define NVCTXSHARE_HVASPACE     0
%define NVCTXSHARE_FLAGS        4

; NV_CHANNEL_ALLOC_PARAMS (580.196.07 = 368 bytes; NO hHandleVASpace!)
%define NVCHAN_SIZE             368
%define NVCHAN_HOBJ_ERR         0
%define NVCHAN_HOBJ_BUF         4
%define NVCHAN_GPFIFO_OFF       8
%define NVCHAN_GPFIFO_ENT       16
%define NVCHAN_FLAGS            20
%define NVCHAN_HCTXSHARE        24
%define NVCHAN_HVASPACE         28
%define NVCHAN_HUSERD_MEM       32
%define NVCHAN_USERD_OFF        64
%define NVCHAN_ENGINETYPE       128

; Control param sizes & offsets
%define CTRL_IDINFO_SIZE        32
%define CTRL_IDINFO_GPUID       0
%define CTRL_IDINFO_DEVINST     8

%define CTRL_GID_SIZE           268
%define CTRL_GID_INDEX          0
%define CTRL_GID_FLAGS          4
%define CTRL_GID_LENGTH         8
%define CTRL_GID_DATA           12

%define CTRL_BOOST_SIZE         8
%define CTRL_BOOST_FLAGS        0
%define CTRL_BOOST_DURATION     4

%define CTRL_SCHED_SIZE         4
%define CTRL_SCHED_ACTUAL_SIZE  3
%define CTRL_TOKEN_SIZE         4

; VoltaAControlGPFifo (USERD, 512 bytes)
%define USERD_GPGET             136
%define USERD_GPPUT             140

; BAR0 Usermode doorbell offset (NVC361_NOTIFY_CHANNEL_PENDING)
%define USERMODE_DOORBELL_OFF   0x90

; --- UVM Struct Sizes & Offsets (580.196.07 verified) ---
%define UVM_INIT_SIZE           16
%define UVM_INIT_FLAGS          0
%define UVM_INIT_STATUS         8

%define UVM_MM_INIT_SIZE        8
%define UVM_MM_INIT_FD          0
%define UVM_MM_INIT_STATUS      4

%define UVM_REGGPU_SIZE         40
%define UVM_REGGPU_UUID         0
%define UVM_REGGPU_RMFD         24
%define UVM_REGGPU_STATUS       36

%define UVM_REGVA_SIZE          32
%define UVM_REGVA_UUID          0
%define UVM_REGVA_RMFD          16
%define UVM_REGVA_HCLIENT       20
%define UVM_REGVA_HVASPACE      24
%define UVM_REGVA_STATUS        28

%define UVM_REGCH_SIZE          56
%define UVM_REGCH_UUID          0
%define UVM_REGCH_RMFD          16
%define UVM_REGCH_HCLIENT       20
%define UVM_REGCH_HCHAN         24
%define UVM_REGCH_BASE          32
%define UVM_REGCH_LENGTH        40
%define UVM_REGCH_STATUS        48

%define UVM_EXTRANGE_SIZE       24
%define UVM_EXTRANGE_BASE       0
%define UVM_EXTRANGE_LENGTH     8
%define UVM_EXTRANGE_STATUS     16

%define UVM_FREE_SIZE           24
%define UVM_FREE_BASE           0
%define UVM_FREE_LENGTH         8
%define UVM_FREE_STATUS         16

%define UVM_PEER_SIZE           36
%define UVM_PEER_UUIDA          0
%define UVM_PEER_UUIDB          16
%define UVM_PEER_STATUS         32

%define UVM_MAPEXT_SIZE         9264
%define UVM_MAPEXT_BASE         0
%define UVM_MAPEXT_LENGTH       8
%define UVM_MAPEXT_OFFSET       16
%define UVM_MAPEXT_ATTRS        24
%define UVM_MAPEXT_ATTR_MTYPE   40
%define UVM_MAPEXT_ATTR_STRIDE  36
%define UVM_MAPEXT_ATTR_CNT     9240
%define UVM_MAPEXT_RMFD         9248
%define UVM_MAPEXT_HCLIENT      9252
%define UVM_MAPEXT_HMEMORY      9256
%define UVM_MAPEXT_STATUS       9260

; --- Memory & Channel Flags ---
%define VASPACE_FLAGS_UVM       0x48
%define CTXSHARE_FLAGS_ASYNC    1
%define ENGINE_TYPE_GRAPHICS    1
%define PERF_BOOST_FLAGS        0x52

%define NVOS32_TYPE_IMAGE       0
%define NVOS32_TYPE_NOTIFIER    13
%define NVOS32_FL_VRAM          0x0001c101
%define NVOS32_FL_SYSMEM        0x0000c101

%define NVOS32_ATTR_VRAM_4K     0x18000000
%define NVOS32_ATTR_VRAM_4K_C   0x10000000
%define NVOS32_ATTR_VRAM_2M     0x19800000
%define NVOS32_ATTR_SYSMEM_4K   0x1a000000
%define NVOS32_ATTR2_VRAM_4K    0x00000005
%define NVOS32_ATTR2_VRAM_2M    0x00100005
%define NVOS32_ATTR2_SYSMEM_4K  0x00000009

%define NVOS33_FLAGS_WC         0x01000000
%define NVOS46_FLAGS_MAP        0x00008110

; --- GPU Virtual Address Windows ---
%define GPU_LOW_VA_BASE         0x0000001000000000  ; 64 GB (<40-bit)
%define GPU_HIGH_VA_BASE        0x0000002000000000  ; 128 GB
%define GPU_LOCAL_MEM_WINDOW    0x0000729300000000
%define GPU_SHARED_MEM_WINDOW   0x0000729400000000

; --- Pushbuffer Methods (subc 0 = 0xC36F, subc 1 = 0xC3C0, subc 4 = 0xC3B5) ---
%define NVC36F_NON_STALL_INTR   0x0020
%define NVC36F_SEM_ADDR_LO      0x005c
%define NVC36F_SEM_EXECUTE      0x006c
%define NVC36F_SEM_EXEC_REL64   0x01100001
%define NVC36F_SEM_EXEC_ACQ64   0x01000003

%define NVC3C0_SET_OBJECT                       0x0000
%define NVC3C0_WAIT_FOR_IDLE                    0x0110
%define NVC3C0_INVALIDATE_SKED_CACHES           0x0298
%define NVC3C0_SET_SHADER_SHARED_MEM_WIN_A      0x02a0
%define NVC3C0_SEND_PCAS_A                      0x02b4
%define NVC3C0_SEND_SIGNALING_PCAS_B            0x02bc
%define NVC3C0_PCAS_INVALIDATE_SCHEDULE         0x00000003  ; INVALIDATE(1) | SCHEDULE(1<<1)
%define NVC3C0_SET_SHADER_LOCAL_MEM_NT_A        0x02e4
%define NVC3C0_SET_SHADER_LOCAL_MEM_A           0x0790
%define NVC3C0_SET_SHADER_LOCAL_MEM_WIN_A       0x07b0
%define NVC3C0_INV_SHADER_CACHES_NO_WFI         0x1698
%define NVC3C0_INV_ALL_CACHES_VAL               0x00001011
%define NVC3C0_INV_GLOBAL_DATA_VAL              0x00000010

%define NVC3B5_SET_SEMAPHORE_A                  0x0240
%define NVC3B5_LAUNCH_DMA                       0x0300
%define NVC3B5_OFFSET_IN_UPPER                  0x0400
%define NVC3B5_LINE_LENGTH_IN                   0x0418
%define NVC3B5_DMA_COPY_PITCH_NP                0x00000182

%define NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))

; --- Volta QMD v02_02 (NVC3C0_QMDV02_02, 256 bytes = 64 dwords) ---
%define QMD_SIZE                256
%define QMD_SLOT_STRIDE         1024
%define QMD_DW4_FLAGS           0x0000007f  ; GROUP_ID=0x3f | SM_GLOBAL_CACHING_ENABLE=1
%define QMD_DW4_REL0_EN         0x00000400  ; bit 10: SEMAPHORE_RELEASE_ENABLE0
%define QMD_DW4_DEP_LINK        0x00006000  ; bit 13: DEP_SCHEDULE_EN | bit 14: DEP_TYPE_GRID
%define QMD_DW5_INVALIDATE      0x20000000  ; bit 29: INVALIDATE_SHADER_DATA_CACHE
%define QMD_DW5_INV_CONST       0x80000000  ; bit 31: INVALIDATE_SHADER_CONSTANT_CACHE (clc3c0qmd.h)
%define QMD_DW33_CBUF0_INV      0x00040000  ; DW33 bit 18: CONSTANT_BUFFER_INVALIDATE(0)
%define QMD_DW11_FLAGS          0x44034000  ; FE_SYSMEMBAR(1<<14) | L1_MEMBAR(3<<16) | API_CALL_LIMIT(1<<26) | SAMPLER_INDEX(1<<30)
%define QMD_DW11_SYSMEMBAR      0x44014000  ; FE_SYSMEMBAR(1<<14) | L1_SYSMEMBAR(1<<16) | API_CALL_LIMIT(1<<26) | SAMPLER_INDEX(1<<30)
%define QMD_DEP0_PTR_OFF        (15 * 4)    ; DW15: DEPENDENT_QMD_POINTER (child_va >> 8)
%define QMD_DEP0_CTRL_OFF       (4 * 4)     ; DW4:  DEP_SCHEDULE_EN | DEP_TYPE_GRID
%define QMD_DEP0_LINK           QMD_DW4_DEP_LINK
%define QMD_REL0_ADDR_LO_OFF    (23 * 4)    ; DW23: RELEASE0_ADDRESS_LOWER
%define QMD_REL0_ADDR_HI_OFF    (24 * 4)    ; DW24: RELEASE0_ADDRESS_UPPER[7:0] | STRUCT_SIZE[31]
%define QMD_REL0_PAYLOAD_OFF    (25 * 4)    ; DW25: RELEASE0_PAYLOAD (32-bit)
%define QMD_REL0_STRUCT_1W      0x80000000  ; DW24[31]=1: ONE_WORD (writes 32-bit payload)
%define QMD_REL0_STRUCT_4W      0x00000000  ; DW24[31]=0: FOUR_WORDS (writes payload, 0, ts_lo, ts_hi)
%define QMD_VERSION_V02_02      0x00000022  ; DW18[7:0]: major=2, minor=2
%define QMD_SASS_SM70           0x70        ; DW31[31:24]
%define QMD_MAX_SMEM_CFG_VOLTA  0x19        ; 96 KiB max SMEM on Volta (DW17[31:25])
