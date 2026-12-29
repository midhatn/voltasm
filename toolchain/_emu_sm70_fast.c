/* SPDX-License-Identifier: MIT */
/*
 * Portable C99 execution accelerator for the offline Volta SM70 (GV100)
 * functional SASS warp/CTA emulator (toolchain/emu_sm70.py).
 *
 * Strictly offline test/verification tooling -- zero C code enters engine/.
 * Preserves 100% bit-exact parity with the pure-Python reference oracle:
 *   - Bit-accurate Volta V100 (2, 23, 0) HMMA.884 Tensor Core arithmetic
 *     (F32.F32, F32.F16 with denormalized subnormal c at exp=-14, F16.F16)
 *   - Bit-exact Volta SM70 MUFU SFU piecewise-quadratic ROMs (RCP, RSQ,
 *     SQRT, EX2, LG2, SIN, COS) and 15-bit truncated squarer S15(v)
 *   - True single-rounded IEEE-754 FMA for DFMA, FFMA, and HFMA2 (non-FTZ)
 *   - Directed IEEE-754 rounding modes (RN/RM/RP/RZ) for FADD/FMUL/F2F/F2I/I2F/FRND
 *   - Dynamic RAW/WAR/WAW scoreboard checks, Volta 32-bank SMEM conflict
 *     telemetry, bounds/alignment/uninitialized-register/ITS deadlock traps.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LANES   32
#define REG_RZ  255
#define PRED_PT 7
#define UR_URZ  63

/* Lane execution states (match toolchain/emu_sm70.py) */
#define ST_RUN           0
#define ST_WAIT_BSYNC    1
#define ST_WAIT_WARPSYNC 2
#define ST_WAIT_BAR      3
#define ST_EXIT          4
#define ST_ABSENT        5

/* Operand kinds */
#define K_NONE 0
#define K_REG  1
#define K_IMM  2
#define K_CB   3

/* Special register numbers */
#define SR_LANEID        0x00u
#define SR_CLOCKLO       0x04u
#define SR_TID_X         0x21u
#define SR_TID_Y         0x22u
#define SR_TID_Z         0x23u
#define SR_CTAID_X       0x25u
#define SR_CTAID_Y       0x26u
#define SR_CTAID_Z       0x27u
#define SR_CLOCKHI       0x50u
#define SR_GLOBALTIMERLO 0x52u
#define SR_GLOBALTIMERHI 0x53u
#define SR_SRZ           0xFFu

/* Trap return codes */
enum {
    TRAP_OK                 = 0,
    TRAP_DECODE             = 1,
    TRAP_UNINIT_REG         = 2,
    TRAP_MISALIGNED_REG     = 3,
    TRAP_OOB_MEM            = 4,
    TRAP_MISALIGNED_ADDR    = 5,
    TRAP_INVALID_ADDR_SPACE = 6,
    TRAP_DEADLOCK           = 7,
    TRAP_SCOREBOARD         = 8,
    TRAP_ALLOC              = 9
};

/* Opcode IDs (must match _OP_TO_ID in toolchain/emu_sm70.py) */
enum {
    OP_NOP = 0,
    OP_EXIT,
    OP_BRA,
    OP_BSSY,
    OP_BSYNC,
    OP_BMOV_B2R,
    OP_BMOV_R2B,
    OP_WARPSYNC,
    OP_BAR_SYNC,
    OP_MEMBAR,
    OP_ERRBAR,
    OP_CCTL,
    OP_S2R,
    OP_CS2R,
    OP_P2R,
    OP_R2P,
    OP_VOTE,
    OP_POPC,
    OP_MUFU,
    OP_F2F_F16_F32,
    OP_F2F_F32_F16,
    OP_F2F_F32_F32,
    OP_F2F_F32_F64,
    OP_F2I,
    OP_I2F_F32,
    OP_I2F_F64,
    OP_FRND_F64,
    OP_DMUL,
    OP_DADD,
    OP_DFMA,
    OP_SHFL,
    OP_HMMA_884,
    OP_LDG,
    OP_STG,
    OP_LDS,
    OP_STS,
    OP_LDC,
    OP_ATOMG,
    OP_MOV,
    OP_IMAD,
    OP_IMAD_WIDE,
    OP_IMAD_HI,
    OP_IADD3,
    OP_LEA,
    OP_LOP3,
    OP_SHF,
    OP_PRMT,
    OP_IDP4A,
    OP_ISETP,
    OP_FSETP,
    OP_SEL,
    OP_FSEL,
    OP_FMNMX,
    OP_FADD,
    OP_FMUL,
    OP_FFMA,
    OP_HADD2_F32,
    OP_HADD2,
    OP_HMUL2,
    OP_HFMA2,
    OP_COUNT
};

/* ABI structs shared with ctypes in toolchain/emu_sm70.py */
typedef struct {
    uint8_t  kind;
    uint8_t  reg;
    uint8_t  neg;
    uint8_t  abs_v;
    uint32_t imm;
} OpndC;

typedef struct {
    uint64_t pc;
    uint64_t target;
    int32_t  offset;
    uint32_t imm_a;
    uint32_t imm_b;
    uint32_t imm_c;
    OpndC    s0;
    OpndC    s1;
    OpndC    s2;
    uint8_t  op;
    uint8_t  guard;
    uint8_t  guard_inv;
    uint8_t  dst;
    uint8_t  pdst;
    uint8_t  pdst2;
    uint8_t  psrc;
    uint8_t  psrc_inv;
    uint8_t  psrc2;
    uint8_t  psrc2_inv;
    uint8_t  stall;
    uint8_t  wr;
    uint8_t  rd;
    uint8_t  wait;
    uint8_t  _pad[2];
} InstrC;

typedef struct {
    uint64_t base;
    uint64_t size;
    uint8_t *data;
    uint32_t readonly;
    uint32_t _pad;
} MemRegionC;

typedef struct {
    uint64_t size;
    uint8_t *data;
    uint32_t present;
    uint32_t _pad;
} CbufBankC;

typedef struct {
    uint64_t instructions_executed;
    uint64_t warp_steps;
    uint64_t smem_transactions;
    uint64_t smem_bank_conflicts;
    uint64_t smem_max_way;
    uint64_t global_loads;
    uint64_t global_stores;
    uint64_t hmma_steps;
    uint64_t bar_syncs;
} EmuStatsC;

typedef struct {
    const InstrC     *prog;
    const void       *sb_precomp; /* optional precomputed SbInfoC[n_instrs] */
    uint64_t          base_pc;
    uint32_t          n_instrs;
    uint32_t          max_steps;
    uint32_t          check_scoreboard;
    uint32_t          n_gmem;
    const MemRegionC *gmem;
    const CbufBankC  *cbuf;      /* 32 banks */
    uint8_t          *smem_data; /* NULL in run_grid (allocated internally) */
    uint64_t          smem_size;
    uint32_t          bx, by, bz;
    uint32_t          cx, cy, cz; /* grid dims gx, gy, gz for run_grid */
    EmuStatsC        *stats;
    char             *err_buf;
    uint32_t          err_buf_len;
    uint32_t          _pad;
} RunArgsC;

/* Precomputed scoreboard bitmasks per instruction (256-bit mask = 4 x uint64_t) */
typedef struct {
    uint64_t reads[4];
    uint64_t writes[4];
    uint64_t rd_regs[4];
} SbInfoC;

/* Per-warp state (register-major layout for cache locality & SIMD auto-vectorization) */
typedef struct {
    uint32_t warp_id;
    uint32_t ctaid_x, ctaid_y, ctaid_z;
    uint64_t clock;
    uint32_t r[256][LANES];
    uint32_t r_init[256];      /* lane bitmask of initialized GPRs */
    uint32_t p_val[8];         /* lane bitmask of predicate truth; [7]=PT=0xFFFFFFFF */
    uint32_t p_init[8];        /* lane bitmask of initialized preds; [7]=0xFFFFFFFF */
    uint64_t pc[LANES];
    uint32_t tid_x[LANES];
    uint32_t tid_y[LANES];
    uint32_t tid_z[LANES];
    uint8_t  state[LANES];
    int8_t   wait_bar[LANES];
    uint32_t wait_mask[LANES];
    uint32_t bar_mask[16];
    int64_t  bar_target[16];
    uint8_t  bar_poison[16];
    uint64_t pending_wr[6][4];
    uint64_t pending_rd[6][4];
    uint8_t  pending_wr_any;   /* 6-bit mask of non-empty pending_wr barriers */
    uint8_t  pending_rd_any;   /* 6-bit mask of non-empty pending_rd barriers */
} WarpC;

typedef struct {
    const RunArgsC *args;
    const SbInfoC  *sb;
    uint64_t        end_pc;
    uint8_t        *smem;
    uint64_t        smem_size;
    uint64_t        smem_transactions;
    uint64_t        smem_bank_conflicts;
    uint64_t        smem_max_way;
    uint32_t        last_gmem_idx;
    EmuStatsC      *stats;
    char           *err_buf;
    uint32_t        err_buf_len;
} ExecCtxC;

/* -------------------------------------------------------------------------
 * Portable Bit & Little-Endian Helpers
 * ------------------------------------------------------------------------- */

static inline int bit_len32(uint32_t x) {
    if (x == 0u) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return 32 - __builtin_clz(x);
#else
    int n = 0;
    while (x) { n++; x >>= 1; }
    return n;
#endif
}

static inline int bit_len64(uint64_t x) {
    if (x == 0ULL) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return 64 - __builtin_clzll(x);
#else
    int n = 0;
    while (x) { n++; x >>= 1; }
    return n;
#endif
}

static inline int ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#else
    int n = 0;
    while ((x & 1u) == 0u) { n++; x >>= 1; }
    return n;
#endif
}

static inline uint32_t popcount32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

static inline uint16_t load_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint64_t load_le64(const uint8_t *p) {
    return (uint64_t)load_le32(p) | ((uint64_t)load_le32(p + 4) << 32);
}

static inline void store_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void store_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline int mem_size_bytes(uint32_t code) {
    static const uint8_t tbl[8] = {1, 1, 2, 2, 4, 8, 16, 0};
    return (code < 8u) ? (int)tbl[code] : 0;
}

static inline int set_err(ExecCtxC *ctx, int code, const char *msg) {
    if (ctx->err_buf && ctx->err_buf_len > 0u) {
        snprintf(ctx->err_buf, (size_t)ctx->err_buf_len, "%s", msg);
    }
    return code;
}

/* -------------------------------------------------------------------------
 * IEEE-754 Bit-Level Helpers (FP16 non-FTZ, FP32, FP64)
 * ------------------------------------------------------------------------- */

static inline float u32_to_f32_f(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline double u32_to_f64(uint32_t bits) {
    return (double)u32_to_f32_f(bits);
}

static inline uint32_t f32_to_u32_raw(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t f64_to_f32_u32(double val) {
    if (isnan(val)) return 0x7FC00000u;
    float f = (float)val;
    return f32_to_u32_raw(f);
}

static inline double u64_to_f64(uint64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static inline uint64_t f64_to_u64_canon(double val) {
    if (isnan(val)) return 0x7FF8000000000000ULL;
    uint64_t u;
    memcpy(&u, &val, sizeof(u));
    return u;
}

static inline uint32_t u16_to_f32_bits_exact(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15);
    uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t f = (uint32_t)(h & 0x3FFu);
    if (e == 31u) {
        return f ? 0x7FC00000u : ((s << 31) | 0x7F800000u);
    }
    if (e == 0u) {
        if (f == 0u) return s << 31;
        int bl = bit_len32(f);
        return (s << 31) | ((uint32_t)(bl + 102) << 23) | ((f << (24 - bl)) & 0x7FFFFFu);
    }
    return (s << 31) | ((e + 112u) << 23) | (f << 13);
}

static inline double u16_to_f64(uint16_t h) {
    return u32_to_f64(u16_to_f32_bits_exact(h));
}

static inline uint16_t f64_to_u16_rne(double val) {
    uint64_t bits;
    memcpy(&bits, &val, sizeof(bits));
    uint32_t sign = (uint32_t)(bits >> 63);
    uint32_t exp  = (uint32_t)((bits >> 52) & 0x7FFu);
    uint64_t frac = bits & 0xFFFFFFFFFFFFFULL;
    if (exp == 0x7FFu) {
        return frac ? 0x7E00u : (uint16_t)((sign << 15) | 0x7C00u);
    }
    if (exp == 0u) {
        return (uint16_t)(sign << 15);
    }
    int e = (int)exp - 1023;
    if (e > 15) {
        return (uint16_t)((sign << 15) | 0x7C00u);
    }
    if (e < -25) {
        return (uint16_t)(sign << 15);
    }
    if (e < -14) {
        uint64_t sig53 = (1ULL << 52) | frac;
        int rshift = 28 - e; /* 43 .. 53 */
        uint64_t q = sig53 >> rshift;
        uint64_t rem = sig53 & ((1ULL << rshift) - 1ULL);
        uint64_t half = 1ULL << (rshift - 1);
        if (rem > half || (rem == half && (q & 1ULL))) {
            q++;
        }
        if (q >= 0x400ULL) {
            return (uint16_t)((sign << 15) | 0x0400u);
        }
        return (uint16_t)((sign << 15) | (uint32_t)q);
    }
    uint64_t f10 = frac >> 42;
    uint64_t rem = frac & ((1ULL << 42) - 1ULL);
    uint64_t half = 1ULL << 41;
    if (rem > half || (rem == half && (f10 & 1ULL))) {
        f10++;
        if (f10 == 0x400ULL) {
            f10 = 0ULL;
            e++;
        }
    }
    if (e > 15) {
        return (uint16_t)((sign << 15) | 0x7C00u);
    }
    return (uint16_t)((sign << 15) | ((uint32_t)(e + 15) << 10) | (uint32_t)f10);
}

static inline double apply_f32_mod(double val, int neg, int absv) {
    uint32_t bits = f64_to_f32_u32(val);
    if (absv) bits &= 0x7FFFFFFFu;
    if (neg)  bits ^= 0x80000000u;
    return u32_to_f64(bits);
}

static inline double apply_f64_mod(double val, int neg, int absv) {
    uint64_t bits = f64_to_u64_canon(val);
    if (absv) bits &= 0x7FFFFFFFFFFFFFFFULL;
    if (neg)  bits ^= 0x8000000000000000ULL;
    return u64_to_f64(bits);
}

static inline double round_rn_even_f64(double x) {
    if (isnan(x) || isinf(x)) return x;
    if (fabs(x) >= 4503599627370496.0) return x; /* >= 2^52 already integer */
    double fl = floor(x);
    double diff = x - fl;
    if (diff > 0.5) return fl + 1.0;
    if (diff < 0.5) return fl;
    int64_t fi = (int64_t)fl;
    return (fi & 1LL) ? (fl + 1.0) : fl;
}

static inline uint32_t f64_to_f32_rnd(double s, uint32_t rnd) {
    if (isnan(s)) return 0x7FC00000u;
    if (isinf(s)) return (s < 0.0) ? 0xFF800000u : 0x7F800000u;
    uint32_t u = f64_to_f32_u32(s);
    if (rnd == 0u) return u;
    double r = u32_to_f64(u);
    if (r == s) return u;
    if (rnd == 1u) { /* RM (-inf) */
        if (r > s) {
            if (u == 0x00000000u) return 0x80000001u;
            return (u & 0x80000000u) ? (u + 1u) : (u - 1u);
        }
    } else if (rnd == 2u) { /* RP (+inf) */
        if (r < s) {
            if (u == 0x80000000u) return 0x00000001u;
            return (u & 0x80000000u) ? (u - 1u) : (u + 1u);
        }
    } else if (rnd == 3u) { /* RZ */
        if (fabs(r) > fabs(s)) {
            return u - 1u;
        }
    }
    return u;
}

static inline uint16_t f64_to_f16_rnd(double s, uint32_t rnd) {
    if (isnan(s)) return 0x7E00u;
    if (isinf(s)) return (s < 0.0) ? 0xFC00u : 0x7C00u;
    if (s == 0.0) return signbit(s) ? 0x8000u : 0x0000u;
    uint16_t u = f64_to_u16_rne(s);
    if (rnd == 0u) return u;
    double r = u16_to_f64(u);
    if (r == s) return u;
    if (rnd == 1u) { /* RM */
        if (r > s) {
            if (u == 0x0000u) return 0x8001u;
            return (u & 0x8000u) ? (uint16_t)(u + 1u) : (uint16_t)(u - 1u);
        }
    } else if (rnd == 2u) { /* RP */
        if (r < s) {
            if (u == 0x8000u) return 0x0001u;
            return (u & 0x8000u) ? (uint16_t)(u - 1u) : (uint16_t)(u + 1u);
        }
    } else if (rnd == 3u) { /* RZ */
        if (fabs(r) > fabs(s)) {
            return (uint16_t)(u - 1u);
        }
    }
    return u;
}

static inline uint32_t f32_add_rnd(double a, double b, uint32_t rnd) {
    double s = a + b;
    if (s == 0.0 && !isnan(s)) {
        int sa = signbit(a) ? 1 : 0;
        int sb = signbit(b) ? 1 : 0;
        if (sa && sb) return 0x80000000u;
        if (!sa && !sb) return 0x00000000u;
        return (rnd == 1u) ? 0x80000000u : 0x00000000u;
    }
    return f64_to_f32_rnd(s, rnd);
}

/* True single-rounded IEEE-754 RNE FMA (binary64, binary32, binary16) */

uint64_t emu_f64_fma_u64(uint64_t a_u, uint64_t b_u, uint64_t c_u) {
    double res = fma(u64_to_f64(a_u), u64_to_f64(b_u), u64_to_f64(c_u));
    return f64_to_u64_canon(res);
}

uint32_t emu_f32_fma_u32(uint32_t a_u, uint32_t b_u, uint32_t c_u) {
    float res = fmaf(u32_to_f32_f(a_u), u32_to_f32_f(b_u), u32_to_f32_f(c_u));
    if (isnan(res)) return 0x7FC00000u;
    return f32_to_u32_raw(res);
}

uint16_t emu_f16_fma_u16(uint16_t a_u, uint16_t b_u, uint16_t c_u) {
    uint32_t sa = (a_u >> 15) & 1u;
    uint32_t ea = (a_u >> 10) & 0x1Fu;
    uint32_t fa = a_u & 0x3FFu;
    uint32_t sb = (b_u >> 15) & 1u;
    uint32_t eb = (b_u >> 10) & 0x1Fu;
    uint32_t fb = b_u & 0x3FFu;
    uint32_t sc = (c_u >> 15) & 1u;
    uint32_t ec = (c_u >> 10) & 0x1Fu;
    uint32_t fc = c_u & 0x3FFu;

    if ((ea == 31u && fa != 0u) || (eb == 31u && fb != 0u) || (ec == 31u && fc != 0u)) {
        return 0x7E00u;
    }

    int a_inf = (ea == 31u);
    int b_inf = (eb == 31u);
    int c_inf = (ec == 31u);
    int a_zero = (ea == 0u && fa == 0u);
    int b_zero = (eb == 0u && fb == 0u);
    int c_zero = (ec == 0u && fc == 0u);
    uint32_t p_sign = sa ^ sb;

    if ((a_inf && b_zero) || (b_inf && a_zero)) return 0x7E00u;
    if (a_inf || b_inf) {
        if (c_inf && p_sign != sc) return 0x7E00u;
        return (uint16_t)((p_sign << 15) | 0x7C00u);
    }
    if (c_inf) {
        return (uint16_t)((sc << 15) | 0x7C00u);
    }
    if (a_zero || b_zero) {
        if (c_zero) return (uint16_t)((p_sign & sc) << 15);
        return c_u;
    }

    int64_t ma, mb;
    int xa, xb;
    if (ea == 0u) { ma = (int64_t)fa; xa = -24; }
    else          { ma = (int64_t)(0x400u | fa); xa = (int)ea - 25; }
    if (eb == 0u) { mb = (int64_t)fb; xb = -24; }
    else          { mb = (int64_t)(0x400u | fb); xb = (int)eb - 25; }

    int64_t mp = ma * mb; /* 1 .. 4,190,209 (<= 22 bits) */
    int xp = xa + xb;     /* -48 .. +10 */

    uint32_t out_sign;
    uint64_t mag;
    int e_lsb;

    if (c_zero) {
        out_sign = p_sign;
        mag = (uint64_t)mp;
        e_lsb = xp;
    } else {
        int64_t mc;
        int xc;
        if (ec == 0u) { mc = (int64_t)fc; xc = -24; }
        else          { mc = (int64_t)(0x400u | fc); xc = (int)ec - 25; }

        int64_t signed_sum;
        if (xc >= xp) {
            int diff = xc - xp; /* 0 .. 53 */
            if (diff <= 38) {
                int64_t sp = p_sign ? -mp : mp;
                int64_t smc = (sc ? -mc : mc) * ((int64_t)1 << diff);
                signed_sum = sp + smc;
                e_lsb = xp;
            } else {
                /*
                 * diff in [39..53] implies xc >= -9, so c is normal (mc >= 1024).
                 * mc << 38 >= 2^48 while mp / 2^(diff-38) < 2^21 (>27 bits below MSB);
                 * collapsing non-zero mp to +/-1 at bit 0 preserves exact sticky bit.
                 */
                int64_t smc = (sc ? -mc : mc) * ((int64_t)1 << 38);
                signed_sum = smc + (p_sign ? -1LL : 1LL);
                e_lsb = xc - 38;
            }
        } else {
            int diff = xp - xc; /* 1 .. 34; mp <= 22b so mp<<34 <= 56b fits in int64 */
            int64_t sp = (p_sign ? -mp : mp) * ((int64_t)1 << diff);
            int64_t smc = sc ? -mc : mc;
            signed_sum = sp + smc;
            e_lsb = xc;
        }
        if (signed_sum == 0LL) return 0u;
        if (signed_sum < 0LL) {
            out_sign = 1u;
            mag = (uint64_t)(-signed_sum);
        } else {
            out_sign = 0u;
            mag = (uint64_t)signed_sum;
        }
    }

    int bl = bit_len64(mag);
    int exp_v = e_lsb + bl - 1;

    if (exp_v > 15) {
        return (uint16_t)((out_sign << 15) | 0x7C00u);
    }
    if (exp_v < -14) {
        int rshift = -24 - e_lsb;
        uint64_t q;
        if (rshift <= 0) {
            q = mag << (-rshift);
        } else if (rshift > bl) {
            q = 0ULL;
        } else {
            q = mag >> rshift;
            uint64_t rem = mag & ((1ULL << rshift) - 1ULL);
            uint64_t half = 1ULL << (rshift - 1);
            if (rem > half || (rem == half && (q & 1ULL))) {
                q++;
            }
        }
        return (uint16_t)((out_sign << 15) | (uint32_t)q);
    }

    int rshift = bl - 11;
    uint64_t sig;
    if (rshift <= 0) {
        sig = mag << (-rshift);
    } else {
        sig = mag >> rshift;
        uint64_t rem = mag & ((1ULL << rshift) - 1ULL);
        uint64_t half = 1ULL << (rshift - 1);
        if (rem > half || (rem == half && (sig & 1ULL))) {
            sig++;
            if (sig == (1ULL << 11)) {
                sig >>= 1;
                exp_v++;
            }
        }
    }
    if (exp_v > 15) {
        return (uint16_t)((out_sign << 15) | 0x7C00u);
    }
    return (uint16_t)((out_sign << 15) | ((uint32_t)(exp_v + 15) << 10) | ((uint32_t)sig & 0x3FFu));
}

/* -------------------------------------------------------------------------
 * Bit-Accurate Volta V100 (SM70) (2, 23, 0) HMMA.884 Inner Product
 * ------------------------------------------------------------------------- */

uint32_t emu_hmma_v100_dot4(
    const uint16_t a_u16[4],
    const uint16_t b_u16[4],
    uint32_t c_raw,
    int out_f16,
    int c_is_f16
) {
    int has_nan = 0;
    int has_pos_inf = 0;
    int has_neg_inf = 0;
    int n_terms = 0;
    int t_sign[5];
    int t_exp[5];
    uint32_t t_sig[5];

    for (int i = 0; i < 4; i++) {
        uint32_t a_u = a_u16[i];
        uint32_t b_u = b_u16[i];
        uint32_t sa = a_u >> 15;
        uint32_t ea = (a_u >> 10) & 0x1Fu;
        uint32_t fa = a_u & 0x3FFu;
        uint32_t sb = b_u >> 15;
        uint32_t eb = (b_u >> 10) & 0x1Fu;
        uint32_t fb = b_u & 0x3FFu;

        if ((ea == 31u && fa != 0u) || (eb == 31u && fb != 0u)) {
            has_nan = 1;
            continue;
        }
        int a_zero = (ea == 0u && fa == 0u);
        int b_zero = (eb == 0u && fb == 0u);
        if (ea == 31u || eb == 31u) {
            if (a_zero || b_zero) has_nan = 1;
            else if (sa ^ sb)     has_neg_inf = 1;
            else                  has_pos_inf = 1;
            continue;
        }
        if (a_zero || b_zero) continue;

        int exp_a = (ea == 0u) ? -14 : ((int)ea - 15);
        uint32_t sig_a = (ea == 0u) ? fa : (0x400u | fa);
        int exp_b = (eb == 0u) ? -14 : ((int)eb - 15);
        uint32_t sig_b = (eb == 0u) ? fb : (0x400u | fb);

        t_sign[n_terms] = (int)(sa ^ sb);
        t_exp[n_terms]  = exp_a + exp_b;
        t_sig[n_terms]  = (sig_a * sig_b) << 3;
        n_terms++;
    }

    if (c_is_f16) {
        uint32_t c_u16 = c_raw & 0xFFFFu;
        uint32_t sc = c_u16 >> 15;
        uint32_t ec = (c_u16 >> 10) & 0x1Fu;
        uint32_t fc = c_u16 & 0x3FFu;
        if (ec == 31u) {
            if (fc != 0u) has_nan = 1;
            else if (sc)  has_neg_inf = 1;
            else          has_pos_inf = 1;
        } else if (ec != 0u || fc != 0u) {
            t_sign[n_terms] = (int)sc;
            if (ec == 0u) {
                t_exp[n_terms] = -14;
                t_sig[n_terms] = fc << 13;
            } else {
                t_exp[n_terms] = (int)ec - 15;
                t_sig[n_terms] = (0x400u | fc) << 13;
            }
            n_terms++;
        }
    } else {
        uint32_t sc = c_raw >> 31;
        uint32_t ec = (c_raw >> 23) & 0xFFu;
        uint32_t fc = c_raw & 0x7FFFFFu;
        if (ec == 255u) {
            if (fc != 0u) has_nan = 1;
            else if (sc)  has_neg_inf = 1;
            else          has_pos_inf = 1;
        } else if (ec != 0u || fc != 0u) {
            t_sign[n_terms] = (int)sc;
            if (ec == 0u) {
                t_exp[n_terms] = -126;
                t_sig[n_terms] = fc;
            } else {
                t_exp[n_terms] = (int)ec - 127;
                t_sig[n_terms] = 0x800000u | fc;
            }
            n_terms++;
        }
    }

    if (has_nan || (has_pos_inf && has_neg_inf)) {
        return out_f16 ? 0x7E00u : 0x7FC00000u;
    }
    if (has_pos_inf) return out_f16 ? 0x7C00u : 0x7F800000u;
    if (has_neg_inf) return out_f16 ? 0xFC00u : 0xFF800000u;
    if (n_terms == 0) return 0u;

    int max_exp = t_exp[0];
    for (int i = 1; i < n_terms; i++) {
        if (t_exp[i] > max_exp) max_exp = t_exp[i];
    }
    if (out_f16 && max_exp < -19) {
        max_exp = -19;
    }

    int64_t acc = 0;
    for (int i = 0; i < n_terms; i++) {
        int shift = max_exp - t_exp[i];
        int64_t aligned = (shift < 32) ? (int64_t)(t_sig[i] >> shift) : 0LL;
        acc += t_sign[i] ? -aligned : aligned;
    }
    if (acc == 0LL) return 0u;

    uint32_t out_sign = (acc < 0LL) ? 1u : 0u;
    uint64_t mag = out_sign ? (uint64_t)(-acc) : (uint64_t)acc;
    int bl = bit_len64(mag);
    int dexp = max_exp + bl - 24;

    if (!out_f16) {
        if (dexp > 127) {
            return (out_sign << 31) | 0x7F800000u;
        }
        if (dexp < -126) {
            int shift = -(max_exp + 126);
            uint64_t frac;
            if (shift >= 64) frac = 0ULL;
            else if (shift >= 0) frac = mag >> shift;
            else frac = mag << (-shift);
            if (frac == 0ULL) return 0u;
            return (out_sign << 31) | (uint32_t)frac;
        }
        uint64_t sig24 = (bl >= 24) ? (mag >> (bl - 24)) : (mag << (24 - bl));
        return (out_sign << 31) | ((uint32_t)(dexp + 127) << 23) | ((uint32_t)sig24 & 0x7FFFFFu);
    }

    /* FP16 output: RNE over all surviving grid bits */
    if (dexp < -14) {
        int rshift = -1 - max_exp;
        uint64_t q;
        if (rshift <= 0) {
            q = mag << (-rshift);
        } else if (rshift >= 64) {
            q = 0ULL;
        } else {
            q = mag >> rshift;
            uint64_t rem = mag & ((1ULL << rshift) - 1ULL);
            uint64_t half = 1ULL << (rshift - 1);
            if (rem > half || (rem == half && (q & 1ULL))) {
                q++;
            }
        }
        if (q == 0ULL) return 0u;
        if (q >= 0x400ULL) return (out_sign << 15) | 0x0400u;
        return (out_sign << 15) | (uint32_t)q;
    }

    int rshift = bl - 11;
    uint64_t sig11;
    if (rshift <= 0) {
        sig11 = mag << (-rshift);
    } else {
        sig11 = mag >> rshift;
        uint64_t rem = mag & ((1ULL << rshift) - 1ULL);
        uint64_t half = 1ULL << (rshift - 1);
        if (rem > half || (rem == half && (sig11 & 1ULL))) {
            sig11++;
            if (sig11 == 0x800ULL) {
                sig11 >>= 1;
                dexp++;
            }
        }
    }
    if (dexp > 15) return (out_sign << 15) | 0x7C00u;
    return (out_sign << 15) | ((uint32_t)(dexp + 15) << 10) | ((uint32_t)sig11 & 0x3FFu);
}

/* -------------------------------------------------------------------------
 * Bit-Exact Volta SM70 (Tesla V100) MUFU SFU ROM Models
 * ------------------------------------------------------------------------- */

#define MUFU_V100_CANON_NAN 0x7FFFFFFFu

static const int64_t MUFU_RCP_C0[128] = {
    1099511599054LL, 1090988281807LL, 1082596069327LL, 1074331963344LL,
    1066193063888LL, 1058176602062LL, 1050279776206LL, 1042499899343LL,
    1034834448335LL, 1027280932815LL, 1019836878799LL, 1012499894223LL,
    1005267767247LL, 998138220494LL, 991109074894LL, 984178233295LL,
    977343664079LL, 970603368396LL, 963955396559LL, 957397864398LL,
    950928953295LL, 944546893775LL, 938249899983LL, 932036349903LL,
    925904523215LL, 919852879819LL, 913879797710LL, 907983785932LL,
    902163402701LL, 896417124301LL, 890743607246LL, 885141426127LL,
    879609302991LL, 874145894351LL, 868749905871LL, 863420174286LL,
    858155405264LL, 852954484687LL, 847816200143LL, 842739470287LL,
    837723148240LL, 832766201807LL, 827867582416LL, 823026257870LL,
    818241212366LL, 813511495628LL, 808836141007LL, 804214214607LL,
    799644831694LL, 795127041999LL, 790660026318LL, 786242965456LL,
    781874941902LL, 777555185614LL, 773282893775LL, 769057296335LL,
    764877656015LL, 760743202767LL, 756653166543LL, 752606875599LL,
    748603658191LL, 744642809805LL, 740723642319LL, 736845483982LL,
    733007744975LL, 729209802703LL, 725450985424LL, 721730703311LL,
    718048415695LL, 714403483599LL, 710795399118LL, 707223572431LL,
    703687446479LL, 700186513358LL, 696720232398LL, 693288112072LL,
    689889660879LL, 686524338126LL, 683191701455LL, 679891242958LL,
    676622536654LL, 673385123791LL, 670178529231LL, 667002326991LL,
    663856074703LL, 660739379150LL, 657651814350LL, 654592970702LL,
    651562454990LL, 648559873998LL, 645584801743LL, 642636943308LL,
    639715856334LL, 636821213135LL, 633952653262LL, 631109816272LL,
    628292358095LL, 625499951056LL, 622732267469LL, 619988930511LL,
    617269694415LL, 614574182353LL, 611902115791LL, 609253199822LL,
    606627106768LL, 604023541710LL, 601442258895LL, 598882930639LL,
    596345294799LL, 593829072844LL, 591333986255LL, 588859789263LL,
    586406203343LL, 583972982734LL, 581559865294LL, 579166638031LL,
    576792989647LL, 574438723537LL, 572103626703LL, 569787387856LL,
    567489875918LL, 565210812368LL, 562949967823LL, 560707129295LL,
    558482100175LL, 556274667471LL, 554084585422LL, 551911706574LL
};
static const int32_t MUFU_RCP_C1[128] = {
    -131068, -129044, -127066, -125134, -123244, -121398, -119594, -117828,
    -116102, -114414, -112762, -111144, -109562, -108014, -106498, -105014,
    -103560, -102136, -100742, -99376, -98038, -96726, -95442, -94182,
    -92946, -91736, -90548, -89384, -88242, -87120, -86022, -84942,
    -83884, -82846, -81826, -80824, -79842, -78878, -77930, -77000,
    -76086, -75188, -74306, -73440, -72588, -71752, -70928, -70120,
    -69326, -68544, -67776, -67022, -66280, -65548, -64830, -64124,
    -63428, -62746, -62072, -61410, -60758, -60118, -59486, -58864,
    -58254, -57652, -57058, -56474, -55900, -55334, -54776, -54228,
    -53686, -53154, -52628, -52112, -51602, -51100, -50604, -50116,
    -49636, -49162, -48696, -48234, -47780, -47334, -46892, -46456,
    -46028, -45604, -45186, -44776, -44368, -43968, -43574, -43184,
    -42798, -42418, -42044, -41674, -41310, -40950, -40594, -40244,
    -39898, -39556, -39218, -38886, -38556, -38232, -37912, -37594,
    -37282, -36974, -36668, -36368, -36070, -35776, -35486, -35200,
    -34916, -34636, -34360, -34086, -33816, -33550, -33286, -33026
};
static const int32_t MUFU_RCP_C2[128] = {
    2026, 1978, 1932, 1890, 1846, 1804, 1766, 1726, 1690, 1654, 1618, 1582,
    1548, 1516, 1484, 1454, 1422, 1392, 1364, 1338, 1312, 1284, 1262, 1236,
    1210, 1188, 1164, 1144, 1122, 1098, 1080, 1058, 1038, 1020, 1002, 980,
    964, 948, 930, 914, 898, 882, 866, 852, 836, 824, 806, 794,
    780, 766, 754, 742, 732, 716, 706, 696, 682, 674, 662, 652,
    640, 632, 620, 610, 604, 594, 582, 574, 566, 558, 548, 542,
    532, 526, 516, 512, 502, 496, 486, 480, 474, 466, 462, 452,
    446, 444, 436, 428, 424, 416, 410, 408, 398, 394, 392, 386,
    378, 372, 368, 364, 360, 356, 350, 346, 342, 338, 332, 330,
    322, 320, 318, 310, 308, 306, 300, 298, 294, 290, 286, 286,
    280, 276, 274, 270, 266, 264, 262, 260
};

static const int64_t MUFU_RSQ_R0_C0[64] = {
    2199023157246LL, 2182041993212LL, 2165448343551LL, 2149227528190LL,
    2133365882878LL, 2117850267647LL, 2102668328959LL, 2087808303103LL,
    2073258983423LL, 2059009589246LL, 2045049962492LL, 2031370600447LL,
    2017962033151LL, 2004815642622LL, 1991922778109LL, 1979275542520LL,
    1966866104319LL, 1954687320062LL, 1942731882494LL, 1930993238012LL,
    1919464833022LL, 1908140441600LL, 1897014132735LL, 1886080237564LL,
    1875333251070LL, 1864767995902LL, 1854379229182LL, 1844162199548LL,
    1834112188415LL, 1824224706556LL, 1814495363064LL, 1804920160255LL,
    1795494969340LL, 1786215890942LL, 1777079091198LL, 1768081195007LL,
    1759218597886LL, 1750487924728LL, 1741885997054LL, 1733409538046LL,
    1725055762428LL, 1716821491711LL, 1708704104447LL, 1700700782591LL,
    1692808871935LL, 1685025783807LL, 1677349158908LL, 1669776408574LL,
    1662305370108LL, 1654933651455LL, 1647659155456LL, 1640479784952LL,
    1633393475583LL, 1626398162943LL, 1619491979263LL, 1612672991224LL,
    1605939494911LL, 1599289655295LL, 1592721735676LL, 1586234032127LL,
    1579824971772LL, 1573492883455LL, 1567236489212LL, 1561054052348LL
};
static const int32_t MUFU_RSQ_R0_C1[64] = {
    -131062, -128048, -125150, -122358, -119670, -117078, -114578, -112166,
    -109838, -107588, -105416, -103314, -101282, -99316, -97412, -95568,
    -93782, -92052, -90372, -88744, -87164, -85630, -84142, -82696,
    -81290, -79924, -78596, -77304, -76046, -74824, -73632, -72474,
    -71344, -70244, -69172, -68126, -67106, -66112, -65142, -64196,
    -63272, -62370, -61490, -60630, -59790, -58970, -58168, -57382,
    -56616, -55866, -55132, -54416, -53714, -53026, -52354, -51696,
    -51050, -50418, -49800, -49194, -48600, -48018, -47448, -46888
};
static const int32_t MUFU_RSQ_R0_C2[64] = {
    6032, 5800, 5584, 5376, 5184, 5000, 4824, 4656, 4496, 4344, 4208, 4064,
    3936, 3808, 3688, 3568, 3464, 3360, 3256, 3160, 3064, 2976, 2896, 2816,
    2736, 2656, 2584, 2512, 2440, 2384, 2320, 2264, 2200, 2144, 2096, 2040,
    1984, 1936, 1888, 1848, 1800, 1760, 1720, 1680, 1640, 1608, 1568, 1528,
    1496, 1464, 1432, 1408, 1376, 1344, 1320, 1296, 1264, 1232, 1208, 1184,
    1160, 1144, 1120, 1096
};

static const int64_t MUFU_RSQ_R1_C0[64] = {
    1554944131073LL, 1542936657916LL, 1531203223551LL, 1519733342203LL,
    1508517412862LL, 1497546227711LL, 1486811070462LL, 1476303388673LL,
    1466015481854LL, 1455939616765LL, 1446068781054LL, 1436395929599LL,
    1426914705407LL, 1417618718719LL, 1408502038520LL, 1399559192575LL,
    1390784380927LL, 1382172622847LL, 1373718970352LL, 1365418475516LL,
    1357266583551LL, 1349259067391LL, 1341391601663LL, 1333660188670LL,
    1326060896252LL, 1318590021631LL, 1311244058620LL, 1304019599359LL,
    1296913104894LL, 1289921691646LL, 1283042017279LL, 1276271362047LL,
    1269606612988LL, 1263045312511LL, 1256584740859LL, 1250222211070LL,
    1243955396606LL, 1237781872638LL, 1231699378175LL, 1225705717759LL,
    1219798630398LL, 1213976182783LL, 1208236277756LL, 1202577113084LL,
    1196996624383LL, 1191493173246LL, 1186064990207LL, 1180710174688LL,
    1175427317759LL, 1170214780920LL, 1165071024124LL, 1159994441727LL,
    1154983591935LL, 1150037229564LL, 1145153716222LL, 1140332036094LL,
    1135570681854LL, 1130868506622LL, 1126224330752LL, 1121636843517LL,
    1117104963583LL, 1112627511295LL, 1108203503615LL, 1103831990270LL
};
static const int32_t MUFU_RSQ_R1_C1[64] = {
    -92674, -90544, -88494, -86520, -84620, -82786, -81020, -79314,
    -77668, -76076, -74540, -73054, -71618, -70226, -68880, -67578,
    -66314, -65090, -63904, -62752, -61634, -60550, -59498, -58474,
    -57480, -56514, -55576, -54662, -53774, -52908, -52066, -51246,
    -50448, -49670, -48912, -48172, -47452, -46748, -46062, -45394,
    -44740, -44102, -43480, -42872, -42278, -41698, -41130, -40576,
    -40034, -39504, -38984, -38478, -37982, -37496, -37020, -36554,
    -36098, -35652, -35214, -34786, -34366, -33954, -33550, -33156
};
static const int32_t MUFU_RSQ_R1_C2[64] = {
    4264, 4104, 3944, 3800, 3672, 3536, 3416, 3296, 3184, 3072, 2968, 2872,
    2784, 2688, 2608, 2528, 2448, 2376, 2304, 2232, 2168, 2104, 2048, 1984,
    1928, 1880, 1832, 1776, 1736, 1680, 1640, 1592, 1560, 1520, 1480, 1440,
    1408, 1368, 1336, 1304, 1272, 1240, 1216, 1184, 1160, 1136, 1104, 1088,
    1064, 1040, 1008, 992, 976, 952, 936, 912, 896, 880, 856, 840,
    824, 808, 792, 776
};

static const int64_t MUFU_SQRT_R0_C0[64] = {
    1099511660543LL, 1108068302845LL, 1116559376382LL, 1124986355712LL,
    1133350682622LL, 1141653733373LL, 1149896818686LL, 1158081249278LL,
    1166208237566LL, 1174278963199LL, 1182294605823LL, 1190256279553LL,
    1198165065724LL, 1206021947390LL, 1213828005887LL, 1221584158719LL,
    1229291388927LL, 1236950614012LL, 1244562685950LL, 1252128489469LL,
    1259648843774LL, 1267124568063LL, 1274556448767LL, 1281945239550LL,
    1289291694078LL, 1296596533246LL, 1303860445167LL, 1311084085246LL,
    1318268174333LL, 1325413302270LL, 1332520124414LL, 1339589263358LL,
    1346621243390LL, 1353616752639LL, 1360576249854LL, 1367500357631LL,
    1374389567487LL, 1381244436478LL, 1388065423355LL, 1394853052414LL,
    1401607847934LL, 1408330235902LL, 1415020675071LL, 1421679624191LL,
    1428307542015LL, 1434904821758LL, 1441471922174LL, 1448009269247LL,
    1454517190655LL, 1460996145151LL, 1467446493181LL, 1473868595198LL,
    1480262877183LL, 1486629601279LL, 1492969226237LL, 1499282014207LL,
    1505568325632LL, 1511828520958LL, 1518062895101LL, 1524271775743LL,
    1530455457790LL, 1536614236158LL, 1542748471295LL, 1548858392575LL
};
static const int32_t MUFU_SQRT_R0_C1[64] = {
    65535, 65029, 64534, 64051, 63578, 63116, 62664, 62221,
    61787, 61363, 60947, 60539, 60139, 59748, 59363, 58987,
    58617, 58254, 57898, 57548, 57204, 56867, 56535, 56209,
    55889, 55574, 55264, 54960, 54660, 54366, 54076, 53790,
    53510, 53233, 52961, 52693, 52429, 52168, 51912, 51660,
    51410, 51165, 50923, 50685, 50449, 50218, 49989, 49763,
    49541, 49321, 49104, 48890, 48678, 48471, 48264, 48061,
    47861, 47662, 47467, 47273, 47082, 46894, 46707, 46523
};
static const int32_t MUFU_SQRT_R0_C2[64] = {
    -1012, -988, -964, -944, -922, -904, -886, -868, -848, -834, -816, -798,
    -782, -770, -752, -740, -726, -714, -702, -688, -674, -664, -650, -638,
    -630, -618, -608, -598, -588, -580, -570, -560, -554, -544, -536, -530,
    -522, -510, -504, -498, -488, -484, -476, -472, -462, -458, -452, -444,
    -442, -434, -428, -422, -414, -414, -404, -400, -398, -388, -388, -380,
    -376, -374, -368, -364
};

static const int64_t MUFU_SQRT_R1_C0[64] = {
    777472147455LL, 783522611199LL, 789526691839LL, 795485470719LL,
    801399947263LL, 807271088127LL, 813099827198LL, 818887081983LL,
    824633737215LL, 830340612094LL, 836008525823LL, 841638281215LL,
    847230631934LL, 852786298875LL, 858306002943LL, 863790448638LL,
    869240291323LL, 874656153599LL, 880038707197LL, 885388541949LL,
    890706247679LL, 895992365055LL, 901247516671LL, 906472177663LL,
    911666905087LL, 916832190463LL, 921968541695LL, 927076433919LL,
    932156342271LL, 937208725502LL, 942234009599LL, 947232636927LL,
    952205017087LL, 957151576063LL, 962072690687LL, 966968770559LL,
    971840176126LL, 976687284223LL, 981510471679LL, 986310049791LL,
    991086395391LL, 995839852542LL, 1000570699771LL, 1005279297535LL,
    1009965940735LL, 1014630940670LL, 1019274575871LL, 1023897157629LL,
    1028498964479LL, 1033080274942LL, 1037641351167LL, 1042182488064LL,
    1046703898623LL, 1051205877759LL, 1055688654847LL, 1060152475646LL,
    1064597569535LL, 1069024198655LL, 1073432559615LL, 1077822898175LL,
    1082195427326LL, 1086550343679LL, 1090887892991LL, 1095208255486LL
};
static const int32_t MUFU_SQRT_R1_C1[64] = {
    46340, 45982, 45633, 45291, 44957, 44630, 44310, 43997,
    43690, 43390, 43096, 42808, 42525, 42248, 41976, 41710,
    41448, 41192, 40940, 40692, 40449, 40211, 39976, 39746,
    39519, 39297, 39078, 38863, 38651, 38442, 38237, 38036,
    37837, 37641, 37449, 37259, 37073, 36889, 36707, 36529,
    36353, 36179, 36008, 35839, 35673, 35509, 35347, 35188,
    35030, 34875, 34722, 34570, 34421, 34274, 34128, 33984,
    33843, 33702, 33564, 33427, 33292, 33159, 33027, 32897
};
static const int32_t MUFU_SQRT_R1_C2[64] = {
    -714, -697, -684, -668, -655, -641, -626, -613, -599, -588, -577, -567,
    -554, -544, -531, -524, -512, -505, -496, -484, -476, -470, -459, -453,
    -443, -439, -431, -425, -417, -408, -401, -399, -391, -383, -379, -372,
    -370, -364, -356, -353, -348, -341, -336, -330, -327, -323, -317, -316,
    -309, -306, -303, -297, -294, -293, -287, -282, -282, -275, -273, -269,
    -266, -264, -261, -259
};

static const int64_t MUFU_EX2_C0[64] = {
    274877937634LL, 277871155170LL, 280896985058LL, 283955738594LL,
    287047833570LL, 290173564898LL, 293333342178LL, 296527542242LL,
    299756525538LL, 303020652514LL, 306320316386LL, 309655943138LL,
    313027868642LL, 316436518882LL, 319882295265LL, 323365582818LL,
    326886799330LL, 330446362593LL, 334044674018LL, 337682192354LL,
    341359302626LL, 345076471778LL, 348834093026LL, 352632649698LL,
    356472567778LL, 360354297826LL, 364278298594LL, 368245037026LL,
    372254955490LL, 376308545506LL, 380406290402LL, 384548632546LL,
    388736088034LL, 392969156578LL, 397248313314LL, 401574049762LL,
    405946906594LL, 410367383522LL, 414835996642LL, 419353253858LL,
    423919712226LL, 428535896034LL, 433202354146LL, 437919610850LL,
    442688239586LL, 447508797410LL, 452381849570LL, 457307961314LL,
    462287730658LL, 467321706466LL, 472410503138LL, 477554726882LL,
    482754959330LL, 488011814882LL, 493325907938LL, 498697877474LL,
    504128346082LL, 509617936354LL, 515167311842LL, 520777111522LL,
    526448007139LL, 532180654050LL, 537975715810LL, 543833888737LL
};
static const int32_t MUFU_EX2_C1[64] = {
    22713, 22960, 23210, 23463, 23718, 23977, 24238, 24502,
    24768, 25038, 25311, 25586, 25865, 26147, 26431, 26719,
    27010, 27304, 27602, 27902, 28206, 28513, 28824, 29138,
    29455, 29776, 30100, 30428, 30759, 31094, 31432, 31775,
    32121, 32471, 32824, 33182, 33543, 33908, 34277, 34651,
    35028, 35409, 35795, 36185, 36579, 36977, 37380, 37787,
    38198, 38614, 39035, 39460, 39889, 40324, 40763, 41207,
    41655, 42109, 42568, 43031, 43500, 43973, 44452, 44936
};
static const int32_t MUFU_EX2_C2[64] = {
    494, 501, 506, 511, 518, 521, 527, 532, 541, 546, 551, 559,
    564, 568, 577, 583, 589, 596, 600, 609, 615, 622, 627, 633,
    641, 647, 655, 661, 670, 677, 686, 691, 699, 705, 715, 721,
    730, 739, 748, 753, 763, 773, 779, 787, 796, 806, 813, 822,
    833, 842, 849, 858, 870, 877, 887, 896, 909, 917, 925, 938,
    946, 959, 969, 980
};

static const int64_t MUFU_LG2_C0[64] = {
    29508LL, 6148432709LL, 12203000645LL, 18166489924LL,
    24041640775LL, 29831013189LL, 35537077061LL, 41162191685LL,
    46708667205LL, 52178604869LL, 57574130501LL, 62897230661LL,
    68149822277LL, 73333732165LL, 78450783044LL, 83502646085LL,
    88490939205LL, 93417288517LL, 98283180868LL, 103090078533LL,
    107839419205LL, 112532534085LL, 117170770757LL, 121755394887LL,
    126287618884LL, 130768622404LL, 135199564623LL, 139581543237LL,
    143915623237LL, 148202869573LL, 152444248900LL, 156640731973LL,
    160793285445LL, 164902798149LL, 168970179396LL, 172996260677LL,
    176981869381LL, 180927816517LL, 184834904901LL, 188703847236LL,
    192535413573LL, 196330328900LL, 200089273156LL, 203812897605LL,
    207501906756LL, 211156931397LL, 214778549061LL, 218367394629LL,
    221924049733LL, 225449096004LL, 228943086405LL, 232406541125LL,
    235840037700LL, 239244047173LL, 242619102019LL, 245965656900LL,
    249284195141LL, 252575208261LL, 255839150917LL, 259076424516LL,
    262287512389LL, 265472783173LL, 268632675140LL, 271767585605LL
};
static const int32_t MUFU_LG2_C1[64] = {
    47272, 46545, 45840, 45156, 44492, 43847, 43221, 42612,
    42020, 41444, 40884, 40339, 39809, 39292, 38788, 38297,
    37818, 37351, 36896, 36451, 36018, 35594, 35180, 34776,
    34380, 33994, 33616, 33247, 32886, 32532, 32186, 31847,
    31516, 31191, 30872, 30561, 30255, 29955, 29662, 29374,
    29091, 28814, 28542, 28276, 28014, 27757, 27505, 27257,
    27013, 26774, 26540, 26309, 26082, 25859, 25640, 25424,
    25213, 25004, 24799, 24598, 24399, 24204, 24012, 23823
};
static const int32_t MUFU_LG2_C2[64] = {
    -1454, -1410, -1370, -1330, -1292, -1254, -1220, -1184, -1152, -1118, -1088, -1060,
    -1036, -1008, -982, -958, -932, -910, -890, -866, -850, -828, -808, -792,
    -770, -754, -736, -722, -708, -692, -678, -662, -652, -638, -622, -614,
    -600, -586, -578, -566, -552, -542, -532, -524, -514, -506, -498, -488,
    -476, -468, -464, -454, -446, -438, -432, -422, -418, -408, -402, -398,
    -390, -384, -378, -372
};

static const int64_t MUFU_SINCOS_C0[64] = {
    0LL, 3372904448LL, 6743801857LL, 10110623744LL,
    13471358976LL, 16823984128LL, 20166463488LL, 23496810496LL,
    26812993536LL, 30113038337LL, 33394933760LL, 36656717824LL,
    39896412160LL, 43112091648LL, 46301777920LL, 49463582720LL,
    52595609600LL, 55695945728LL, 58762719232LL, 61794107392LL,
    64788275200LL, 67743399936LL, 70657728513LL, 73529516039LL,
    76356976640LL, 79138471936LL, 81872281600LL, 84556783616LL,
    87190335488LL, 89771380736LL, 92298346496LL, 94769717248LL,
    97184010240LL, 99539755008LL, 101835546624LL, 104069984256LL,
    106241736705LL, 108349513728LL, 110391992320LL, 112367996928LL,
    114276302848LL, 116115795968LL, 117885313024LL, 119583838208LL,
    121210322944LL, 122763804673LL, 124243337217LL, 125648027648LL,
    126977036288LL, 128229548032LL, 129404821504LL, 130502160384LL,
    131520880640LL, 132460384259LL, 133320069120LL, 134099484672LL,
    134798106624LL, 135415529472LL, 135951388672LL, 136405348352LL,
    136777142272LL, 137066565632LL, 137273401344LL, 137397559296LL
};
static const int32_t MUFU_SINCOS_C1[64] = {
    25737, 25730, 25706, 25668, 25613, 25544, 25459, 25358,
    25243, 25112, 24966, 24805, 24629, 24438, 24233, 24013,
    23778, 23529, 23266, 22989, 22698, 22394, 22076, 21744,
    21400, 21042, 20672, 20290, 19895, 19489, 19070, 18640,
    18199, 17747, 17284, 16811, 16328, 15834, 15332, 14820,
    14299, 13769, 13232, 12686, 12133, 11572, 11004, 10430,
    9849, 9263, 8671, 8073, 7471, 6864, 6254, 5639,
    5021, 4400, 3776, 3151, 2523, 1893, 1263, 632
};
static const int32_t MUFU_SINCOS_C2[64] = {
    -14, -48, -76, -110, -137, -171, -201, -229, -262, -292, -322, -352,
    -381, -410, -441, -470, -497, -525, -553, -581, -608, -637, -664, -688,
    -715, -738, -763, -790, -812, -839, -859, -881, -904, -926, -946, -967,
    -988, -1004, -1025, -1043, -1059, -1074, -1093, -1107, -1123, -1136, -1148, -1162,
    -1172, -1185, -1196, -1203, -1213, -1220, -1230, -1236, -1242, -1247, -1250, -1258,
    -1260, -1260, -1263, -1265
};

static inline int64_t mufu_s15(uint32_t v) {
    uint32_t om = 0u;
    uint32_t t = v & 0x3FFFu;
    uint32_t rem = t;
    while (rem) {
        uint32_t lsb = rem & (0u - rem);
        int m = ctz32(rem);
        om += (t & ((1u << (14 - m)) - 1u)) << m;
        rem ^= lsb;
    }
    return (int64_t)((v * v - om) >> 15);
}

static inline uint32_t mufu_fixed_to_f32_mag(int64_t val, int q_bits, int rne, int exp_shift) {
    if (val <= 0LL) return 0u;
    uint64_t uval = (uint64_t)val;
    int msb = bit_len64(uval) - 1;
    int exp_b = (msb - q_bits) + 127 + exp_shift;
    uint64_t sig;
    if (msb >= 23) {
        int rsh = msb - 23;
        sig = uval >> rsh;
        if (rne && rsh > 0) {
            uint64_t rem = uval & ((1ULL << rsh) - 1ULL);
            uint64_t half = 1ULL << (rsh - 1);
            if (rem > half || (rem == half && (sig & 1ULL))) {
                sig++;
                if (sig == (1ULL << 24)) {
                    sig >>= 1;
                    exp_b++;
                }
            }
        }
    } else {
        sig = uval << (23 - msb);
    }
    if (exp_b <= 0) return 0u;
    if (exp_b >= 255) return 0x7F800000u;
    return ((uint32_t)exp_b << 23) | ((uint32_t)sig & 0x7FFFFFu);
}

static inline int floor_div2(int e) {
    return (e < 0) ? ((e - 1) / 2) : (e / 2);
}

static uint32_t mufu_v100_rcp(uint32_t x_u) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu) return frac ? MUFU_V100_CANON_NAN : sign;
    if (exp_u == 0u) return sign | 0x7F800000u;
    uint32_t s = frac >> 16;
    uint32_t l = frac & 0xFFFFu;
    int64_t y = MUFU_RCP_C0[s]
              + (int64_t)MUFU_RCP_C1[s] * (int64_t)l
              + (int64_t)MUFU_RCP_C2[s] * mufu_s15(l >> 1);
    return sign | mufu_fixed_to_f32_mag(y, 40, 1, 127 - (int)exp_u);
}

static uint32_t mufu_v100_rsq(uint32_t x_u) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu && frac) return MUFU_V100_CANON_NAN;
    if (exp_u == 0u) return sign | 0x7F800000u;
    if (sign) return MUFU_V100_CANON_NAN;
    if (exp_u == 0xFFu) return 0u;
    int e = (int)exp_u - 127;
    int k = floor_div2(e);
    const int64_t *c0;
    const int32_t *c1;
    const int32_t *c2;
    if ((e & 1) == 0) {
        if (frac == 0u) return (uint32_t)((-k) + 127) << 23;
        c0 = MUFU_RSQ_R0_C0; c1 = MUFU_RSQ_R0_C1; c2 = MUFU_RSQ_R0_C2;
    } else {
        c0 = MUFU_RSQ_R1_C0; c1 = MUFU_RSQ_R1_C1; c2 = MUFU_RSQ_R1_C2;
    }
    uint32_t s = frac >> 17;
    uint32_t l = frac & 0x1FFFFu;
    int64_t y = c0[s]
              + (int64_t)c1[s] * (int64_t)l
              + (int64_t)c2[s] * mufu_s15(l >> 2);
    return mufu_fixed_to_f32_mag(y, 41, 1, -k);
}

static uint32_t mufu_v100_sqrt(uint32_t x_u) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu && frac) return MUFU_V100_CANON_NAN;
    if (exp_u == 0u) return sign;
    if (sign) return MUFU_V100_CANON_NAN;
    if (exp_u == 0xFFu) return 0x7F800000u;
    int e = (int)exp_u - 127;
    int k = floor_div2(e);
    uint32_t s = frac >> 17;
    uint32_t l = frac & 0x1FFFFu;
    if ((e & 1) == 0) {
        int64_t y = MUFU_SQRT_R0_C0[s]
                  + (int64_t)MUFU_SQRT_R0_C1[s] * (int64_t)l
                  + (int64_t)MUFU_SQRT_R0_C2[s] * mufu_s15(l >> 2);
        return mufu_fixed_to_f32_mag(y, 40, 0, k);
    }
    int64_t y = MUFU_SQRT_R1_C0[s]
              + (int64_t)MUFU_SQRT_R1_C1[s] * (int64_t)l
              + (int64_t)MUFU_SQRT_R1_C2[s] * mufu_s15(l >> 2);
    return mufu_fixed_to_f32_mag(y, 39, 0, k);
}

static uint32_t mufu_v100_ex2(uint32_t x_u) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu && frac) return MUFU_V100_CANON_NAN;
    if (exp_u == 0u) return 0x3F800000u;
    if (exp_u == 0xFFu) return sign ? 0u : 0x7F800000u;
    int e = (int)exp_u - 127;
    if (e >= 7) return sign ? 0u : 0x7F800000u;
    uint32_t m24 = (1u << 23) | frac;
    uint32_t fx;
    if (e >= 0) {
        fx = m24 << e;
    } else {
        int rsh = -e;
        fx = (rsh >= 32) ? 0u : (m24 >> rsh);
    }
    int n_abs = (int)(fx >> 23);
    uint32_t u_abs = fx & 0x7FFFFFu;
    int n_i;
    uint32_t u;
    if (!sign) {
        n_i = n_abs;
        u = u_abs;
    } else if (u_abs == 0u) {
        n_i = -n_abs;
        u = 0u;
    } else {
        n_i = -n_abs - 1;
        u = 0x7FFFFFu - u_abs;
    }
    if (n_i < -126) return 0u;
    if (n_i >= 128) return 0x7F800000u;
    uint32_t s = u >> 17;
    uint32_t l = u & 0x1FFFFu;
    int64_t y = MUFU_EX2_C0[s]
              + (int64_t)MUFU_EX2_C1[s] * (int64_t)l
              + (int64_t)MUFU_EX2_C2[s] * mufu_s15(l >> 2);
    return mufu_fixed_to_f32_mag(y, 38, 0, n_i);
}

static uint32_t mufu_v100_lg2(uint32_t x_u) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu && frac) return MUFU_V100_CANON_NAN;
    if (exp_u == 0u) return 0xFF800000u;
    if (sign) return MUFU_V100_CANON_NAN;
    if (exp_u == 0xFFu) return 0x7F800000u;
    if (x_u == 0x3F800000u) return 0u;
    int e = (int)exp_u - 127;
    uint32_t s = frac >> 17;
    uint32_t l = frac & 0x1FFFFu;
    int64_t y = MUFU_LG2_C0[s]
              + (int64_t)MUFU_LG2_C1[s] * (int64_t)l
              + (int64_t)MUFU_LG2_C2[s] * mufu_s15(l >> 2);
    int64_t y_q36 = y >> 2;
    if (e >= 0) {
        return mufu_fixed_to_f32_mag(((int64_t)e << 36) + y_q36, 36, 0, 0);
    }
    return 0x80000000u | mufu_fixed_to_f32_mag(((int64_t)(-e) << 36) - 1LL - y_q36, 36, 0, 0);
}

static uint32_t mufu_v100_sincos(uint32_t x_u, int is_cos) {
    uint32_t sign = x_u & 0x80000000u;
    uint32_t exp_u = (x_u >> 23) & 0xFFu;
    uint32_t frac = x_u & 0x7FFFFFu;
    if (exp_u == 0xFFu) return MUFU_V100_CANON_NAN;
    if (exp_u == 0u) return is_cos ? 0x3F800000u : sign;
    int e = (int)exp_u - 127;
    uint32_t m24 = (1u << 23) | frac;
    int sh = e + 2;
    uint32_t f25;
    if (sh >= 0) {
        f25 = (sh >= 25) ? 0u : ((m24 << sh) & 0x1FFFFFFu);
    } else {
        int rsh = -sh;
        f25 = (rsh >= 32) ? 0u : (m24 >> rsh);
    }
    uint32_t q = (f25 >> 23) & 3u;
    uint32_t p = f25 & 0x7FFFFFu;
    if (is_cos) q = (q + 1u) & 3u;
    uint32_t u = (q & 1u) ? (0x7FFFFFu - p) : p;
    uint32_t out_s = (q >= 2u) ? 0x80000000u : 0u;
    if (!is_cos) out_s ^= sign;
    uint32_t s = u >> 17;
    uint32_t l = u & 0x1FFFFu;
    int64_t y = MUFU_SINCOS_C0[s]
              + (int64_t)MUFU_SINCOS_C1[s] * (int64_t)l
              + (int64_t)MUFU_SINCOS_C2[s] * mufu_s15(l >> 2);
    return out_s | mufu_fixed_to_f32_mag(y, 37, 0, 0);
}

int emu_mufu_v100_f32(uint32_t subop, uint32_t x_u, uint32_t *out) {
    switch (subop) {
        case 0u: *out = mufu_v100_sincos(x_u, 1); return 0;
        case 1u: *out = mufu_v100_sincos(x_u, 0); return 0;
        case 2u: *out = mufu_v100_ex2(x_u);       return 0;
        case 3u: *out = mufu_v100_lg2(x_u);       return 0;
        case 4u: *out = mufu_v100_rcp(x_u);       return 0;
        case 5u: *out = mufu_v100_rsq(x_u);       return 0;
        case 8u: *out = mufu_v100_sqrt(x_u);      return 0;
        default: return -1;
    }
}

/* -------------------------------------------------------------------------
 * Register, Predicate & Memory Helpers
 * ------------------------------------------------------------------------- */

static inline int check_align(ExecCtxC *ctx, uint64_t pc, uint8_t reg, uint32_t align) {
    if (reg == REG_RZ) return TRAP_OK;
    if (((uint32_t)reg % align) != 0u) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: register R%u must be %u-aligned",
                     (unsigned long long)pc, (unsigned)reg, (unsigned)align);
        }
        return TRAP_MISALIGNED_REG;
    }
    if ((uint32_t)reg + align > REG_RZ) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: %u-register bundle R%u..R%u exceeds R254",
                     (unsigned long long)pc, (unsigned)align,
                     (unsigned)reg, (unsigned)(reg + align - 1u));
        }
        return TRAP_MISALIGNED_REG;
    }
    return TRAP_OK;
}

static inline int read_r(ExecCtxC *ctx, const WarpC *w, int lane, uint8_t reg,
                         uint64_t pc, uint32_t *out) {
    if (reg == REG_RZ) {
        *out = 0u;
        return TRAP_OK;
    }
    if (((w->r_init[reg] >> lane) & 1u) == 0u) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: lane %d read uninitialized R%u",
                     (unsigned long long)pc, lane, (unsigned)reg);
        }
        return TRAP_UNINIT_REG;
    }
    *out = w->r[reg][lane];
    return TRAP_OK;
}

static inline void write_r(WarpC *w, int lane, uint8_t reg, uint32_t val) {
    if (reg == REG_RZ) return;
    w->r[reg][lane] = val;
    w->r_init[reg] |= (1u << lane);
}

static inline int read_r64(ExecCtxC *ctx, const WarpC *w, int lane, uint8_t reg,
                           uint64_t pc, uint64_t *out) {
    if (reg == REG_RZ) {
        *out = 0ULL;
        return TRAP_OK;
    }
    int rc = check_align(ctx, pc, reg, 2u);
    if (rc != TRAP_OK) return rc;
    uint32_t lo, hi;
    rc = read_r(ctx, w, lane, reg, pc, &lo);
    if (rc != TRAP_OK) return rc;
    rc = read_r(ctx, w, lane, (uint8_t)(reg + 1u), pc, &hi);
    if (rc != TRAP_OK) return rc;
    *out = (uint64_t)lo | ((uint64_t)hi << 32);
    return TRAP_OK;
}

static inline int write_r64(ExecCtxC *ctx, WarpC *w, int lane, uint8_t reg,
                            uint32_t lo, uint32_t hi, uint64_t pc) {
    if (reg == REG_RZ) return TRAP_OK;
    int rc = check_align(ctx, pc, reg, 2u);
    if (rc != TRAP_OK) return rc;
    write_r(w, lane, reg, lo);
    write_r(w, lane, (uint8_t)(reg + 1u), hi);
    return TRAP_OK;
}

static inline int read_p(ExecCtxC *ctx, const WarpC *w, int lane, uint8_t pred,
                         uint8_t inv, uint64_t pc, int *out) {
    int val;
    if (pred == PRED_PT) {
        val = 1;
    } else {
        if (((w->p_init[pred] >> lane) & 1u) == 0u) {
            if (ctx->err_buf && ctx->err_buf_len > 0u) {
                snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                         "pc=0x%llx: lane %d read uninitialized P%u",
                         (unsigned long long)pc, lane, (unsigned)pred);
            }
            return TRAP_UNINIT_REG;
        }
        val = (int)((w->p_val[pred] >> lane) & 1u);
    }
    *out = inv ? !val : val;
    return TRAP_OK;
}

static inline void write_p(WarpC *w, int lane, uint8_t pred, int val) {
    if (pred == PRED_PT) return;
    uint32_t bit = 1u << lane;
    if (val) w->p_val[pred] |= bit;
    else     w->p_val[pred] &= ~bit;
    w->p_init[pred] |= bit;
}

static inline int cbuf_read_ptr(ExecCtxC *ctx, uint32_t bank, int64_t offset,
                                uint32_t nbytes, uint64_t pc, const uint8_t **out_ptr) {
    if (bank >= 32u || !ctx->args->cbuf[bank].present) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: unmapped constant bank c[0x%x]",
                     (unsigned long long)pc, (unsigned)bank);
        }
        return TRAP_OOB_MEM;
    }
    const CbufBankC *cb = &ctx->args->cbuf[bank];
    if (offset < 0LL || (uint64_t)offset > cb->size || (cb->size - (uint64_t)offset) < (uint64_t)nbytes) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: OOB %uB read at c[0x%x][0x%llx] (size=0x%llx)",
                     (unsigned long long)pc, (unsigned)nbytes, (unsigned)bank,
                     (unsigned long long)offset, (unsigned long long)cb->size);
        }
        return TRAP_OOB_MEM;
    }
    if (((uint64_t)offset & ((uint64_t)nbytes - 1ULL)) != 0ULL) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: misaligned %uB read at c[0x%x][0x%llx]",
                     (unsigned long long)pc, (unsigned)nbytes, (unsigned)bank,
                     (unsigned long long)offset);
        }
        return TRAP_MISALIGNED_ADDR;
    }
    *out_ptr = cb->data + (uint64_t)offset;
    return TRAP_OK;
}

static inline int eval_u32(ExecCtxC *ctx, const WarpC *w, int lane,
                           const OpndC *opnd, uint64_t pc, uint32_t *out) {
    if (opnd->kind == K_REG) {
        return read_r(ctx, w, lane, opnd->reg, pc, out);
    }
    if (opnd->kind == K_IMM) {
        *out = opnd->imm;
        return TRAP_OK;
    }
    if (opnd->kind == K_CB) {
        const uint8_t *p = NULL;
        int rc = cbuf_read_ptr(ctx, opnd->reg, (int64_t)opnd->imm, 4u, pc, &p);
        if (rc != TRAP_OK) return rc;
        *out = load_le32(p);
        return TRAP_OK;
    }
    return set_err(ctx, TRAP_DECODE, "empty operand");
}

static inline int eval_f32_bits(ExecCtxC *ctx, const WarpC *w, int lane,
                                const OpndC *opnd, uint64_t pc, uint32_t *out) {
    uint32_t bits;
    int rc = eval_u32(ctx, w, lane, opnd, pc, &bits);
    if (rc != TRAP_OK) return rc;
    if (opnd->abs_v) bits &= 0x7FFFFFFFu;
    if (opnd->neg)   bits ^= 0x80000000u;
    *out = bits;
    return TRAP_OK;
}

static inline int gmem_locate(ExecCtxC *ctx, uint64_t base_va, int32_t offset,
                              uint32_t nbytes, int is_write, uint64_t pc,
                              uint8_t **out_ptr) {
    if (offset < 0 && base_va < (uint64_t)(-(int64_t)offset)) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: negative global %s address",
                     (unsigned long long)pc, is_write ? "store" : "load");
        }
        return TRAP_MISALIGNED_ADDR;
    }
    uint64_t addr = (offset >= 0) ? (base_va + (uint64_t)offset)
                                  : (base_va - (uint64_t)(-(int64_t)offset));
    if ((offset > 0 && addr < base_va)) {
        return set_err(ctx, TRAP_OOB_MEM, "global address overflow");
    }
    if ((addr & ((uint64_t)nbytes - 1ULL)) != 0ULL) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: misaligned %uB global %s at 0x%llx",
                     (unsigned long long)pc, (unsigned)nbytes,
                     is_write ? "store" : "load", (unsigned long long)addr);
        }
        return TRAP_MISALIGNED_ADDR;
    }
    uint32_t n = ctx->args->n_gmem;
    const MemRegionC *regs = ctx->args->gmem;
    if (n > 0u) {
        uint32_t h = ctx->last_gmem_idx;
        if (h < n) {
            const MemRegionC *r = &regs[h];
            if (addr >= r->base && (addr - r->base) <= r->size
                && (r->size - (addr - r->base)) >= (uint64_t)nbytes) {
                if (is_write && r->readonly) {
                    if (ctx->err_buf && ctx->err_buf_len > 0u) {
                        snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                                 "pc=0x%llx: write to read-only global region at 0x%llx",
                                 (unsigned long long)pc, (unsigned long long)addr);
                    }
                    return TRAP_OOB_MEM;
                }
                *out_ptr = r->data + (addr - r->base);
                return TRAP_OK;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            const MemRegionC *r = &regs[i];
            if (addr >= r->base && (addr - r->base) <= r->size
                && (r->size - (addr - r->base)) >= (uint64_t)nbytes) {
                if (is_write && r->readonly) {
                    if (ctx->err_buf && ctx->err_buf_len > 0u) {
                        snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                                 "pc=0x%llx: write to read-only global region at 0x%llx",
                                 (unsigned long long)pc, (unsigned long long)addr);
                    }
                    return TRAP_OOB_MEM;
                }
                ctx->last_gmem_idx = i;
                *out_ptr = r->data + (addr - r->base);
                return TRAP_OK;
            }
        }
    }
    if (ctx->err_buf && ctx->err_buf_len > 0u) {
        snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                 "pc=0x%llx: out-of-bounds %uB global %s at 0x%llx",
                 (unsigned long long)pc, (unsigned)nbytes,
                 is_write ? "store" : "load", (unsigned long long)addr);
    }
    return TRAP_OOB_MEM;
}

static inline int smem_check(ExecCtxC *ctx, uint32_t addr, uint32_t nbytes, uint64_t pc) {
    if ((uint64_t)addr > ctx->smem_size || (ctx->smem_size - (uint64_t)addr) < (uint64_t)nbytes) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: OOB %uB SMEM access at 0x%x (size=0x%llx)",
                     (unsigned long long)pc, (unsigned)nbytes, (unsigned)addr,
                     (unsigned long long)ctx->smem_size);
        }
        return TRAP_OOB_MEM;
    }
    if ((addr & (nbytes - 1u)) != 0u) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: misaligned %uB SMEM access at 0x%x",
                     (unsigned long long)pc, (unsigned)nbytes, (unsigned)addr);
        }
        return TRAP_MISALIGNED_ADDR;
    }
    return TRAP_OK;
}

static inline void smem_record_warp_access(ExecCtxC *ctx, uint32_t active_mask,
                                           const uint32_t lane_addrs[LANES],
                                           uint32_t nbytes) {
    if (active_mask == 0u) return;
    int phase_width, words_per_lane;
    if (nbytes <= 4u) {
        phase_width = 32;
        words_per_lane = 1;
    } else if (nbytes == 8u) {
        phase_width = 16;
        words_per_lane = 2;
    } else {
        phase_width = 8;
        words_per_lane = 4;
    }

    uint32_t bank_seen[32][32];
    uint8_t cnt[32];

    for (int p_start = 0; p_start < LANES; p_start += phase_width) {
        uint32_t pmask = (phase_width == 32)
            ? active_mask
            : (active_mask & (((1u << phase_width) - 1u) << p_start));
        if (pmask == 0u) continue;
        ctx->smem_transactions++;
        memset(cnt, 0, sizeof(cnt));
        uint64_t way = 1ULL;
        uint32_t m = pmask;
        while (m) {
            int l = ctz32(m);
            m &= m - 1u;
            uint32_t base_word = lane_addrs[l] >> 2;
            for (int w = 0; w < words_per_lane; w++) {
                uint32_t wi = base_word + (uint32_t)w;
                uint32_t b = wi & 31u;
                int dup = 0;
                for (uint8_t k = 0; k < cnt[b]; k++) {
                    if (bank_seen[b][k] == wi) { dup = 1; break; }
                }
                if (!dup) {
                    bank_seen[b][cnt[b]++] = wi;
                    if ((uint64_t)cnt[b] > way) way = (uint64_t)cnt[b];
                }
            }
        }
        if (way > ctx->smem_max_way) ctx->smem_max_way = way;
        if (way > 1ULL) ctx->smem_bank_conflicts += (way - 1ULL);
    }
}

static inline int store_loaded_bytes(ExecCtxC *ctx, WarpC *w, int lane,
                                     uint8_t dst, uint32_t size_code,
                                     const uint8_t *raw, uint64_t pc) {
    if (dst == REG_RZ) return TRAP_OK;
    switch (size_code) {
        case 0u:
            write_r(w, lane, dst, (uint32_t)raw[0]);
            return TRAP_OK;
        case 1u: {
            int8_t sv = (int8_t)raw[0];
            write_r(w, lane, dst, (uint32_t)(int32_t)sv);
            return TRAP_OK;
        }
        case 2u:
            write_r(w, lane, dst, (uint32_t)load_le16(raw));
            return TRAP_OK;
        case 3u: {
            int16_t sv = (int16_t)load_le16(raw);
            write_r(w, lane, dst, (uint32_t)(int32_t)sv);
            return TRAP_OK;
        }
        case 4u:
            write_r(w, lane, dst, load_le32(raw));
            return TRAP_OK;
        case 5u: {
            int rc = check_align(ctx, pc, dst, 2u);
            if (rc != TRAP_OK) return rc;
            write_r(w, lane, dst, load_le32(raw));
            write_r(w, lane, (uint8_t)(dst + 1u), load_le32(raw + 4));
            return TRAP_OK;
        }
        case 6u: {
            int rc = check_align(ctx, pc, dst, 4u);
            if (rc != TRAP_OK) return rc;
            write_r(w, lane, dst, load_le32(raw));
            write_r(w, lane, (uint8_t)(dst + 1u), load_le32(raw + 4));
            write_r(w, lane, (uint8_t)(dst + 2u), load_le32(raw + 8));
            write_r(w, lane, (uint8_t)(dst + 3u), load_le32(raw + 12));
            return TRAP_OK;
        }
        default:
            return set_err(ctx, TRAP_DECODE, "invalid load size code");
    }
}

static inline int gather_store_bytes(ExecCtxC *ctx, const WarpC *w, int lane,
                                     uint8_t data_reg, uint32_t size_code,
                                     uint8_t *dst_mem, uint64_t pc) {
    uint32_t v0, v1, v2, v3;
    int rc;
    switch (size_code) {
        case 0u:
        case 1u:
            rc = read_r(ctx, w, lane, data_reg, pc, &v0);
            if (rc != TRAP_OK) return rc;
            dst_mem[0] = (uint8_t)(v0 & 0xFFu);
            return TRAP_OK;
        case 2u:
        case 3u:
            rc = read_r(ctx, w, lane, data_reg, pc, &v0);
            if (rc != TRAP_OK) return rc;
            store_le16(dst_mem, (uint16_t)(v0 & 0xFFFFu));
            return TRAP_OK;
        case 4u:
            rc = read_r(ctx, w, lane, data_reg, pc, &v0);
            if (rc != TRAP_OK) return rc;
            store_le32(dst_mem, v0);
            return TRAP_OK;
        case 5u:
            rc = check_align(ctx, pc, data_reg, 2u);
            if (rc != TRAP_OK) return rc;
            if (data_reg == REG_RZ) {
                memset(dst_mem, 0, 8);
                return TRAP_OK;
            }
            rc = read_r(ctx, w, lane, data_reg, pc, &v0);
            if (rc != TRAP_OK) return rc;
            rc = read_r(ctx, w, lane, (uint8_t)(data_reg + 1u), pc, &v1);
            if (rc != TRAP_OK) return rc;
            store_le32(dst_mem, v0);
            store_le32(dst_mem + 4, v1);
            return TRAP_OK;
        case 6u:
            rc = check_align(ctx, pc, data_reg, 4u);
            if (rc != TRAP_OK) return rc;
            if (data_reg == REG_RZ) {
                memset(dst_mem, 0, 16);
                return TRAP_OK;
            }
            rc = read_r(ctx, w, lane, data_reg, pc, &v0);
            if (rc != TRAP_OK) return rc;
            rc = read_r(ctx, w, lane, (uint8_t)(data_reg + 1u), pc, &v1);
            if (rc != TRAP_OK) return rc;
            rc = read_r(ctx, w, lane, (uint8_t)(data_reg + 2u), pc, &v2);
            if (rc != TRAP_OK) return rc;
            rc = read_r(ctx, w, lane, (uint8_t)(data_reg + 3u), pc, &v3);
            if (rc != TRAP_OK) return rc;
            store_le32(dst_mem, v0);
            store_le32(dst_mem + 4, v1);
            store_le32(dst_mem + 8, v2);
            store_le32(dst_mem + 12, v3);
            return TRAP_OK;
        default:
            return set_err(ctx, TRAP_DECODE, "invalid store size code");
    }
}

/* -------------------------------------------------------------------------
 * Scoreboard Precomputation & Dynamic Checking
 * ------------------------------------------------------------------------- */

static inline void mask_add_span(uint64_t m[4], uint8_t reg, int count) {
    if (reg == REG_RZ) return;
    for (int k = 0; k < count; k++) {
        int r = (int)reg + k;
        if (r < REG_RZ) {
            m[r >> 6] |= (1ULL << (r & 63));
        }
    }
}

static void precompute_scoreboard(const InstrC *prog, uint32_t n_instrs, SbInfoC *sb) {
    for (uint32_t i = 0u; i < n_instrs; i++) {
        const InstrC *ins = &prog[i];
        SbInfoC *info = &sb[i];
        memset(info, 0, sizeof(*info));

        switch (ins->op) {
            case OP_NOP: case OP_EXIT: case OP_BRA: case OP_BSSY: case OP_BSYNC:
            case OP_BAR_SYNC: case OP_MEMBAR: case OP_ERRBAR: case OP_CCTL:
                break;
            case OP_LDG: {
                int sz = mem_size_bytes(ins->imm_a);
                int cnt = (sz >= 4) ? (sz / 4) : 1;
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->writes, ins->dst, cnt);
                break;
            }
            case OP_STG: {
                int sz = mem_size_bytes(ins->imm_a);
                int cnt = (sz >= 4) ? (sz / 4) : 1;
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->reads, ins->s1.reg, cnt);
                break;
            }
            case OP_LDS:
            case OP_LDC: {
                int sz = mem_size_bytes(ins->imm_a);
                int cnt = (sz >= 4) ? (sz / 4) : 1;
                mask_add_span(info->reads, ins->s0.reg, 1);
                mask_add_span(info->writes, ins->dst, cnt);
                break;
            }
            case OP_STS: {
                int sz = mem_size_bytes(ins->imm_a);
                int cnt = (sz >= 4) ? (sz / 4) : 1;
                mask_add_span(info->reads, ins->s0.reg, 1);
                mask_add_span(info->reads, ins->s1.reg, cnt);
                break;
            }
            case OP_ATOMG:
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->reads, ins->s1.reg, 1);
                mask_add_span(info->writes, ins->dst, 1);
                break;
            case OP_HMMA_884:
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->reads, ins->s1.reg, 2);
                mask_add_span(info->reads, ins->s2.reg, 2);
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_IMAD_WIDE:
                if (ins->s0.kind == K_REG) mask_add_span(info->reads, ins->s0.reg, 1);
                if (ins->s1.kind == K_REG) mask_add_span(info->reads, ins->s1.reg, 1);
                if (ins->s2.kind == K_REG) mask_add_span(info->reads, ins->s2.reg, 2);
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_CS2R:
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_DMUL:
            case OP_DADD:
            case OP_DFMA:
                if (ins->s0.kind == K_REG) mask_add_span(info->reads, ins->s0.reg, 2);
                if (ins->s1.kind == K_REG) mask_add_span(info->reads, ins->s1.reg, 2);
                if (ins->s2.kind == K_REG) mask_add_span(info->reads, ins->s2.reg, 2);
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_FRND_F64:
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_F2F_F32_F64:
                mask_add_span(info->reads, ins->s0.reg, 2);
                mask_add_span(info->writes, ins->dst, 1);
                break;
            case OP_I2F_F64:
                mask_add_span(info->reads, ins->s0.reg, 1);
                mask_add_span(info->writes, ins->dst, 2);
                break;
            case OP_LEA:
                if (ins->s0.kind == K_REG) mask_add_span(info->reads, ins->s0.reg, 1);
                if (ins->s1.kind == K_REG) mask_add_span(info->reads, ins->s1.reg, 1);
                if ((ins->imm_b & 1u) && !(ins->imm_b & 4u) && ins->s2.kind == K_REG) {
                    mask_add_span(info->reads, ins->s2.reg, 1);
                }
                mask_add_span(info->writes, ins->dst, 1);
                break;
            default:
                if (ins->s0.kind == K_REG) mask_add_span(info->reads, ins->s0.reg, 1);
                if (ins->s1.kind == K_REG) mask_add_span(info->reads, ins->s1.reg, 1);
                if (ins->s2.kind == K_REG) mask_add_span(info->reads, ins->s2.reg, 1);
                if (ins->op != OP_ISETP && ins->op != OP_FSETP && ins->op != OP_R2P
                    && ins->op != OP_BMOV_R2B && ins->op != OP_WARPSYNC) {
                    mask_add_span(info->writes, ins->dst, 1);
                }
                break;
        }

        if (ins->op == OP_HMMA_884 && ins->s2.reg == ins->dst) {
            mask_add_span(info->rd_regs, ins->s0.reg, 2);
            mask_add_span(info->rd_regs, ins->s1.reg, 2);
        } else {
            memcpy(info->rd_regs, info->reads, sizeof(info->rd_regs));
        }
    }
}

static inline int update_scoreboard(ExecCtxC *ctx, WarpC *w, const InstrC *ins,
                                    uint32_t idx, int has_active) {
    if (ins->wr == 6u || ins->rd == 6u) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "pc=0x%llx: reserved scoreboard barrier 6 is illegal on Volta SM70",
                     (unsigned long long)ins->pc);
        }
        return TRAP_SCOREBOARD;
    }
    uint8_t wait = ins->wait;
    if (wait != 0u) {
        uint8_t clr = wait & (w->pending_wr_any | w->pending_rd_any);
        for (int b = 0; clr && b < 6; b++) {
            if ((clr >> b) & 1u) {
                w->pending_wr[b][0] = 0ULL; w->pending_wr[b][1] = 0ULL;
                w->pending_wr[b][2] = 0ULL; w->pending_wr[b][3] = 0ULL;
                w->pending_rd[b][0] = 0ULL; w->pending_rd[b][1] = 0ULL;
                w->pending_rd[b][2] = 0ULL; w->pending_rd[b][3] = 0ULL;
            }
        }
        w->pending_wr_any &= (uint8_t)~wait;
        w->pending_rd_any &= (uint8_t)~wait;
    }
    if (!has_active) return TRAP_OK;

    const SbInfoC *info = &ctx->sb[idx];
    uint8_t wr_any = w->pending_wr_any;
    if (wr_any != 0u) {
        for (int b = 0; b < 6; b++) {
            if (((wr_any >> b) & 1u) == 0u) continue;
            if ((info->reads[0] & w->pending_wr[b][0])
                | (info->reads[1] & w->pending_wr[b][1])
                | (info->reads[2] & w->pending_wr[b][2])
                | (info->reads[3] & w->pending_wr[b][3])) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: RAW scoreboard hazard (missing wait for wr bar %d)",
                             (unsigned long long)ins->pc, b);
                }
                return TRAP_SCOREBOARD;
            }
            if ((info->writes[0] & w->pending_wr[b][0])
                | (info->writes[1] & w->pending_wr[b][1])
                | (info->writes[2] & w->pending_wr[b][2])
                | (info->writes[3] & w->pending_wr[b][3])) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: WAW scoreboard hazard (missing wait for wr bar %d)",
                             (unsigned long long)ins->pc, b);
                }
                return TRAP_SCOREBOARD;
            }
        }
    }
    uint8_t rd_any = w->pending_rd_any;
    if (rd_any != 0u) {
        for (int b = 0; b < 6; b++) {
            if (((rd_any >> b) & 1u) == 0u) continue;
            if ((info->writes[0] & w->pending_rd[b][0])
                | (info->writes[1] & w->pending_rd[b][1])
                | (info->writes[2] & w->pending_rd[b][2])
                | (info->writes[3] & w->pending_rd[b][3])) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: WAR scoreboard hazard (missing wait for rd bar %d)",
                             (unsigned long long)ins->pc, b);
                }
                return TRAP_SCOREBOARD;
            }
        }
    }
    if (ins->wr < 6u) {
        uint64_t any = info->writes[0] | info->writes[1] | info->writes[2] | info->writes[3];
        if (any) {
            w->pending_wr[ins->wr][0] |= info->writes[0];
            w->pending_wr[ins->wr][1] |= info->writes[1];
            w->pending_wr[ins->wr][2] |= info->writes[2];
            w->pending_wr[ins->wr][3] |= info->writes[3];
            w->pending_wr_any |= (uint8_t)(1u << ins->wr);
        }
    }
    if (ins->rd < 6u) {
        uint64_t any = info->rd_regs[0] | info->rd_regs[1] | info->rd_regs[2] | info->rd_regs[3];
        if (any) {
            w->pending_rd[ins->rd][0] |= info->rd_regs[0];
            w->pending_rd[ins->rd][1] |= info->rd_regs[1];
            w->pending_rd[ins->rd][2] |= info->rd_regs[2];
            w->pending_rd[ins->rd][3] |= info->rd_regs[3];
            w->pending_rd_any |= (uint8_t)(1u << ins->rd);
        }
    }
    return TRAP_OK;
}

/* -------------------------------------------------------------------------
 * HMMA.884 Quadpair Execution
 * ------------------------------------------------------------------------- */

static int exec_hmma_884(ExecCtxC *ctx, WarpC *w, uint32_t active_mask, const InstrC *ins) {
    uint8_t a_reg = ins->s0.reg;
    uint8_t b_reg = ins->s1.reg;
    uint8_t c_reg = ins->s2.reg;
    uint8_t d_reg = ins->dst;
    int rc;

    if ((rc = check_align(ctx, ins->pc, a_reg, 2u)) != TRAP_OK) return rc;
    if ((rc = check_align(ctx, ins->pc, b_reg, 2u)) != TRAP_OK) return rc;
    if ((rc = check_align(ctx, ins->pc, c_reg, 2u)) != TRAP_OK) return rc;
    if ((rc = check_align(ctx, ins->pc, d_reg, 2u)) != TRAP_OK) return rc;

    uint32_t step = ins->imm_a;
    int a_col = (int)(ins->imm_b & 1u);
    int b_col = (int)((ins->imm_b >> 1) & 1u);
    int d_f32 = (int)(ins->imm_c & 1u);
    int c_f32 = (int)((ins->imm_c >> 1) & 1u);

    uint16_t lane_a[LANES][4];
    uint16_t lane_b[LANES][4];
    uint32_t lane_c0[LANES];
    uint32_t lane_c1[LANES];

    uint32_t m = active_mask;
    while (m) {
        int lid = ctz32(m);
        m &= m - 1u;
        uint32_t ra0 = 0u, ra1 = 0u, rb0 = 0u, rb1 = 0u, rc0 = 0u, rc1 = 0u;
        if (a_reg != REG_RZ) {
            if ((rc = read_r(ctx, w, lid, a_reg, ins->pc, &ra0)) != TRAP_OK) return rc;
            if ((rc = read_r(ctx, w, lid, (uint8_t)(a_reg + 1u), ins->pc, &ra1)) != TRAP_OK) return rc;
        }
        if (b_reg != REG_RZ) {
            if ((rc = read_r(ctx, w, lid, b_reg, ins->pc, &rb0)) != TRAP_OK) return rc;
            if ((rc = read_r(ctx, w, lid, (uint8_t)(b_reg + 1u), ins->pc, &rb1)) != TRAP_OK) return rc;
        }
        if (c_reg != REG_RZ) {
            if ((rc = read_r(ctx, w, lid, c_reg, ins->pc, &rc0)) != TRAP_OK) return rc;
            if ((rc = read_r(ctx, w, lid, (uint8_t)(c_reg + 1u), ins->pc, &rc1)) != TRAP_OK) return rc;
        }
        lane_a[lid][0] = (uint16_t)(ra0 & 0xFFFFu);
        lane_a[lid][1] = (uint16_t)(ra0 >> 16);
        lane_a[lid][2] = (uint16_t)(ra1 & 0xFFFFu);
        lane_a[lid][3] = (uint16_t)(ra1 >> 16);
        lane_b[lid][0] = (uint16_t)(rb0 & 0xFFFFu);
        lane_b[lid][1] = (uint16_t)(rb0 >> 16);
        lane_b[lid][2] = (uint16_t)(rb1 & 0xFFFFu);
        lane_b[lid][3] = (uint16_t)(rb1 >> 16);
        lane_c0[lid] = rc0;
        lane_c1[lid] = rc1;
    }

    for (int qp = 0; qp < 4; qp++) {
        int qp_lanes[8];
        int present = 0;
        for (int t = 0; t < 8; t++) {
            int lid = qp * 4 + (t & 3) + (t >> 2) * 16;
            qp_lanes[t] = lid;
            if ((active_mask >> lid) & 1u) present++;
        }
        if (present == 0) continue;
        if (present != 8) {
            if (ctx->err_buf && ctx->err_buf_len > 0u) {
                snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                         "pc=0x%llx HMMA.884: divergent execution in quadpair %d (%d/8 active)",
                         (unsigned long long)ins->pc, qp, present);
            }
            return TRAP_DEADLOCK;
        }
        if (d_reg == REG_RZ) continue;

        uint16_t mat_a[8][4];
        uint16_t mat_b_t[8][4];
        for (int t = 0; t < 8; t++) {
            int lid = qp_lanes[t];
            if (!a_col) {
                for (int k = 0; k < 4; k++) mat_a[t][k] = lane_a[lid][k];
            } else {
                int m0 = (t >> 2) * 4;
                int k = t & 3;
                for (int v = 0; v < 4; v++) mat_a[m0 + v][k] = lane_a[lid][v];
            }
            if (b_col) {
                for (int k = 0; k < 4; k++) mat_b_t[t][k] = lane_b[lid][k];
            } else {
                int n0 = (t >> 2) * 4;
                int k = t & 3;
                for (int v = 0; v < 4; v++) mat_b_t[n0 + v][k] = lane_b[lid][v];
            }
        }

        uint16_t mat_c[8][4];
        if (d_f32 && !c_f32) {
            for (int t = 0; t < 8; t++) {
                int lid = qp_lanes[t];
                mat_c[t][0] = (uint16_t)(lane_c0[lid] & 0xFFFFu);
                mat_c[t][1] = (uint16_t)(lane_c0[lid] >> 16);
                mat_c[t][2] = (uint16_t)(lane_c1[lid] & 0xFFFFu);
                mat_c[t][3] = (uint16_t)(lane_c1[lid] >> 16);
            }
        }

        for (int t = 0; t < 8; t++) {
            int lid = qp_lanes[t];
            if (d_f32) {
                int mr = (t & 1) + ((int)(step & 1u) * 2) + ((t >> 2) * 4);
                int n_sub = t & 2;
                int n0 = n_sub + ((int)(step >> 1) * 4);
                uint32_t out0, out1;
                if (c_f32) {
                    out0 = emu_hmma_v100_dot4(mat_a[mr], mat_b_t[n0], lane_c0[lid], 0, 0);
                    out1 = emu_hmma_v100_dot4(mat_a[mr], mat_b_t[n0 + 1], lane_c1[lid], 0, 0);
                } else {
                    out0 = emu_hmma_v100_dot4(mat_a[mr], mat_b_t[n0], mat_c[mr][n_sub], 0, 1);
                    out1 = emu_hmma_v100_dot4(mat_a[mr], mat_b_t[n0 + 1], mat_c[mr][n_sub + 1], 0, 1);
                }
                write_r(w, lid, d_reg, out0);
                write_r(w, lid, (uint8_t)(d_reg + 1u), out1);
            } else {
                int n0 = (int)step * 4;
                uint32_t lc0 = lane_c0[lid];
                uint32_t lc1 = lane_c1[lid];
                uint32_t d0 = emu_hmma_v100_dot4(mat_a[t], mat_b_t[n0],     lc0 & 0xFFFFu, 1, 1);
                uint32_t d1 = emu_hmma_v100_dot4(mat_a[t], mat_b_t[n0 + 1], lc0 >> 16,     1, 1);
                uint32_t d2 = emu_hmma_v100_dot4(mat_a[t], mat_b_t[n0 + 2], lc1 & 0xFFFFu, 1, 1);
                uint32_t d3 = emu_hmma_v100_dot4(mat_a[t], mat_b_t[n0 + 3], lc1 >> 16,     1, 1);
                write_r(w, lid, d_reg, d0 | (d1 << 16));
                write_r(w, lid, (uint8_t)(d_reg + 1u), d2 | (d3 << 16));
            }
        }
    }

    ctx->stats->hmma_steps++;
    return TRAP_OK;
}

/* -------------------------------------------------------------------------
 * Convergence Barrier Release Helpers
 * ------------------------------------------------------------------------- */

static int try_release_bsync(WarpC *w) {
    int released = 0;
    for (int b = 0; b < 16; b++) {
        uint32_t mask = w->bar_mask[b];
        if (mask == 0u) continue;
        int ready = 1;
        int has_waiter = 0;
        uint32_t m = mask;
        while (m) {
            int i = ctz32(m);
            m &= m - 1u;
            uint8_t st = w->state[i];
            if (st == ST_WAIT_BSYNC && w->wait_bar[i] == b) {
                has_waiter = 1;
            } else if (st == ST_EXIT || st == ST_ABSENT) {
                continue;
            } else {
                ready = 0;
                break;
            }
        }
        if (ready && has_waiter) {
            m = mask;
            while (m) {
                int i = ctz32(m);
                m &= m - 1u;
                if (w->state[i] == ST_WAIT_BSYNC && w->wait_bar[i] == b) {
                    w->state[i] = ST_RUN;
                    w->wait_bar[i] = -1;
                    w->pc[i] += 16ULL;
                }
            }
            w->bar_mask[b] = 0u;
            w->bar_target[b] = -1LL;
            released = 1;
        }
    }
    return released;
}

static int try_release_warpsync(ExecCtxC *ctx, WarpC *w, int *out_released) {
    uint32_t visited = 0u;
    int released = 0;
    for (int i = 0; i < LANES; i++) {
        if (w->state[i] != ST_WAIT_WARPSYNC || ((visited >> i) & 1u)) continue;
        uint64_t key_pc = w->pc[i];
        uint32_t req_mask = w->wait_mask[i];
        uint32_t arrived_mask = 0u;
        for (int j = i; j < LANES; j++) {
            if (w->state[j] == ST_WAIT_WARPSYNC
                && w->pc[j] == key_pc && w->wait_mask[j] == req_mask) {
                arrived_mask |= (1u << j);
                visited |= (1u << j);
            }
        }
        int all_arrived = 1;
        uint32_t m = req_mask;
        while (m) {
            int k = ctz32(m);
            m &= m - 1u;
            uint8_t st = w->state[k];
            if (st == ST_ABSENT) continue;
            if (st == ST_EXIT) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: WARPSYNC mask=0x%x deadlock -- lane %d exited",
                             (unsigned long long)key_pc, (unsigned)req_mask, k);
                }
                return TRAP_DEADLOCK;
            }
            if (((arrived_mask >> k) & 1u) == 0u) {
                all_arrived = 0;
                break;
            }
        }
        if (all_arrived) {
            uint32_t am = arrived_mask;
            while (am) {
                int k = ctz32(am);
                am &= am - 1u;
                w->state[k] = ST_RUN;
                w->wait_mask[k] = 0u;
                w->pc[k] += 16ULL;
            }
            released = 1;
        }
    }
    *out_released = released;
    return TRAP_OK;
}

static inline int warp_all_done(const WarpC *w) {
    for (int i = 0; i < LANES; i++) {
        if (w->state[i] != ST_EXIT && w->state[i] != ST_ABSENT) return 0;
    }
    return 1;
}

static inline int warp_at_cta_bar(const WarpC *w) {
    int has_bar = 0;
    for (int i = 0; i < LANES; i++) {
        uint8_t st = w->state[i];
        if (st == ST_WAIT_BAR) has_bar = 1;
        else if (st == ST_RUN || st == ST_WAIT_BSYNC || st == ST_WAIT_WARPSYNC) return 0;
    }
    return has_bar;
}

/* -------------------------------------------------------------------------
 * Per-Lane Execution (Non-Warp-Collective Instructions)
 * ------------------------------------------------------------------------- */

static inline void unpack_h2_u16(uint32_t u, uint32_t swiz, const OpndC *opnd,
                                 uint16_t *o0, uint16_t *o1) {
    uint16_t h0 = (uint16_t)(u & 0xFFFFu);
    uint16_t h1 = (uint16_t)((u >> 16) & 0xFFFFu);
    uint16_t x0, x1;
    if (swiz == 2u)      { x0 = h0; x1 = h0; }
    else if (swiz == 3u) { x0 = h1; x1 = h1; }
    else                 { x0 = h0; x1 = h1; }
    if (opnd->abs_v) { x0 &= 0x7FFFu; x1 &= 0x7FFFu; }
    if (opnd->neg)   { x0 ^= 0x8000u; x1 ^= 0x8000u; }
    *o0 = x0;
    *o1 = x1;
}

static inline void unpack_h2_f64(uint32_t u, uint32_t swiz, const OpndC *opnd,
                                 double *o0, double *o1) {
    double h0 = u16_to_f64((uint16_t)(u & 0xFFFFu));
    double h1 = u16_to_f64((uint16_t)(u >> 16));
    double x0, x1;
    if (swiz == 2u)      { x0 = h0; x1 = h0; }
    else if (swiz == 3u) { x0 = h1; x1 = h1; }
    else                 { x0 = h0; x1 = h1; }
    *o0 = apply_f32_mod(x0, opnd->neg, opnd->abs_v);
    *o1 = apply_f32_mod(x1, opnd->neg, opnd->abs_v);
}

static int exec_lane_instr(ExecCtxC *ctx, WarpC *w, int l, const InstrC *ins) {
    int rc;
    uint64_t pc = ins->pc;

    switch (ins->op) {
        case OP_NOP:
        case OP_MEMBAR:
        case OP_ERRBAR:
        case OP_CCTL:
            w->pc[l] += 16ULL;
            return TRAP_OK;

        case OP_EXIT: {
            int cond;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &cond)) != TRAP_OK) return rc;
            if (cond) w->state[l] = ST_EXIT;
            else      w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_BRA: {
            int cond;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &cond)) != TRAP_OK) return rc;
            w->pc[l] = cond ? ins->target : (w->pc[l] + 16ULL);
            return TRAP_OK;
        }

        case OP_S2R: {
            uint32_t val;
            switch (ins->imm_a) {
                case SR_LANEID:        val = (uint32_t)l; break;
                case SR_TID_X:         val = w->tid_x[l]; break;
                case SR_TID_Y:         val = w->tid_y[l]; break;
                case SR_TID_Z:         val = w->tid_z[l]; break;
                case SR_CTAID_X:       val = w->ctaid_x; break;
                case SR_CTAID_Y:       val = w->ctaid_y; break;
                case SR_CTAID_Z:       val = w->ctaid_z; break;
                case SR_CLOCKLO:       val = (uint32_t)(w->clock & 0xFFFFFFFFULL); break;
                case SR_CLOCKHI:       val = (uint32_t)((w->clock >> 32) & 0xFFFFFFFFULL); break;
                case SR_GLOBALTIMERLO: val = (uint32_t)((w->clock * 10ULL) & 0xFFFFFFFFULL); break;
                case SR_GLOBALTIMERHI: val = (uint32_t)(((w->clock * 10ULL) >> 32) & 0xFFFFFFFFULL); break;
                case SR_SRZ:           val = 0u; break;
                default:
                    return set_err(ctx, TRAP_DECODE, "unsupported S2R special register");
            }
            write_r(w, l, ins->dst, val);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_CS2R: {
            uint32_t lo, hi;
            switch (ins->imm_a) {
                case SR_SRZ:
                    lo = 0u; hi = 0u; break;
                case SR_GLOBALTIMERLO: {
                    uint64_t t = w->clock * 10ULL;
                    lo = (uint32_t)(t & 0xFFFFFFFFULL);
                    hi = (uint32_t)((t >> 32) & 0xFFFFFFFFULL);
                    break;
                }
                case SR_CLOCKLO:
                    lo = (uint32_t)(w->clock & 0xFFFFFFFFULL);
                    hi = (uint32_t)((w->clock >> 32) & 0xFFFFFFFFULL);
                    break;
                default:
                    return set_err(ctx, TRAP_DECODE, "unsupported CS2R special register");
            }
            if ((rc = write_r64(ctx, w, l, ins->dst, lo, hi, pc)) != TRAP_OK) return rc;
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_MOV: {
            uint32_t v;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &v)) != TRAP_OK) return rc;
            write_r(w, l, ins->dst, v);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_IMAD: {
            uint32_t a, b, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            if (ins->s0.neg) a = 0u - a;
            if (ins->s1.neg) b = 0u - b;
            if (ins->s2.neg) c = 0u - c;
            uint64_t prod;
            if (ins->imm_a) {
                int64_t sp = (int64_t)(int32_t)a * (int64_t)(int32_t)b + (int64_t)(int32_t)c;
                prod = (uint64_t)sp;
            } else {
                prod = (uint64_t)a * (uint64_t)b + (uint64_t)c;
            }
            write_r(w, l, ins->dst, (uint32_t)prod);
            if (ins->pdst != PRED_PT) {
                write_p(w, l, ins->pdst, (int)((prod >> 32) & 1ULL));
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_IMAD_WIDE: {
            uint32_t a, b;
            uint64_t c64;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if (ins->s2.kind == K_REG) {
                if ((rc = read_r64(ctx, w, l, ins->s2.reg, pc, &c64)) != TRAP_OK) return rc;
            } else if (ins->s2.kind == K_CB) {
                const uint8_t *p = NULL;
                if ((rc = cbuf_read_ptr(ctx, ins->s2.reg, (int64_t)ins->s2.imm, 8u, pc, &p)) != TRAP_OK) {
                    return rc;
                }
                c64 = load_le64(p);
            } else {
                return set_err(ctx, TRAP_DECODE, "unsupported IMAD.WIDE addend kind");
            }
            uint64_t res;
            int bit64;
            if (ins->imm_a) {
                int64_t p = (int64_t)(int32_t)a * (int64_t)(int32_t)b;
                int64_t cv = (int64_t)c64;
                res = (uint64_t)p + c64;
                if (p < 0 && cv < 0)       bit64 = 1;
                else if (p >= 0 && cv >= 0) bit64 = 0;
                else                        bit64 = ((int64_t)res < 0) ? 1 : 0;
            } else {
                uint64_t p = (uint64_t)a * (uint64_t)b;
                res = p + c64;
                bit64 = (res < p) ? 1 : 0;
            }
            if ((rc = write_r64(ctx, w, l, ins->dst,
                                (uint32_t)(res & 0xFFFFFFFFULL),
                                (uint32_t)(res >> 32), pc)) != TRAP_OK) {
                return rc;
            }
            if (ins->pdst != PRED_PT) {
                write_p(w, l, ins->pdst, bit64);
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_IMAD_HI: {
            uint32_t a, b, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            uint64_t res;
            if (ins->imm_a) {
                int64_t prod = (int64_t)(int32_t)a * (int64_t)(int32_t)b;
                int64_t hi32 = (prod >= 0) ? (prod >> 32)
                                           : -(((-prod) + 0xFFFFFFFFLL) >> 32);
                res = (uint64_t)(hi32 + (int64_t)(int32_t)c);
            } else {
                uint64_t hi32 = ((uint64_t)a * (uint64_t)b) >> 32;
                res = hi32 + (uint64_t)c;
            }
            write_r(w, l, ins->dst, (uint32_t)res);
            if (ins->pdst != PRED_PT) {
                write_p(w, l, ins->pdst, (int)((res >> 32) & 1ULL));
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_IADD3: {
            uint32_t a, b, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            uint64_t total;
            if (ins->imm_a) { /* .X */
                if (ins->s0.neg) a = ~a;
                if (ins->s1.neg) b = ~b;
                if (ins->s2.neg) c = ~c;
                int p1, p2;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &p1)) != TRAP_OK) return rc;
                if ((rc = read_p(ctx, w, l, ins->psrc2, ins->psrc2_inv, pc, &p2)) != TRAP_OK) return rc;
                total = (uint64_t)a + (uint64_t)b + (uint64_t)c + (uint64_t)p1 + (uint64_t)p2;
            } else {
                uint64_t cin = 0ULL;
                if (ins->s0.neg) { a = ~a; cin++; }
                if (ins->s1.neg) { b = ~b; cin++; }
                if (ins->s2.neg) { c = ~c; cin++; }
                total = (uint64_t)a + (uint64_t)b + (uint64_t)c + cin;
            }
            write_r(w, l, ins->dst, (uint32_t)total);
            if (ins->pdst != PRED_PT)  write_p(w, l, ins->pdst,  total >= 0x100000000ULL);
            if (ins->pdst2 != PRED_PT) write_p(w, l, ins->pdst2, total >= 0x200000000ULL);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_LEA: {
            uint32_t a, b;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            uint32_t shift = ins->imm_a;
            int dst_hi = (int)(ins->imm_b & 1u);
            int ext_x  = (int)((ins->imm_b >> 1) & 1u);
            int sx32   = (int)((ins->imm_b >> 2) & 1u);
            uint64_t carry = 0ULL;
            if (ext_x) {
                int pv;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &pv)) != TRAP_OK) return rc;
                carry = (uint64_t)pv;
            }
            uint64_t total;
            if (!dst_hi) {
                uint64_t shifted = ((uint64_t)a << shift) & 0xFFFFFFFFULL;
                if (ins->s0.neg) {
                    shifted = ((~shifted) & 0xFFFFFFFFULL) + (ext_x ? 0ULL : 1ULL);
                }
                total = shifted + (uint64_t)b + carry;
            } else {
                uint32_t a_hi;
                if (sx32) {
                    a_hi = (a & 0x80000000u) ? 0xFFFFFFFFu : 0u;
                } else {
                    if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &a_hi)) != TRAP_OK) return rc;
                }
                uint64_t val64 = ((uint64_t)a_hi << 32) | (uint64_t)a;
                if (ins->s0.neg) {
                    val64 = ext_x ? ~val64 : (0ULL - val64);
                }
                uint64_t hi_shifted = (val64 << shift) >> 32;
                total = hi_shifted + (uint64_t)b + carry;
            }
            write_r(w, l, ins->dst, (uint32_t)total);
            if (ins->pdst != PRED_PT) write_p(w, l, ins->pdst, total >= 0x100000000ULL);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_LOP3: {
            uint32_t a, b, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            uint32_t lut = ins->imm_a;
            uint32_t res = 0u;
            if (lut & 0x01u) res |= (~a & ~b & ~c);
            if (lut & 0x02u) res |= (~a & ~b &  c);
            if (lut & 0x04u) res |= (~a &  b & ~c);
            if (lut & 0x08u) res |= (~a &  b &  c);
            if (lut & 0x10u) res |= ( a & ~b & ~c);
            if (lut & 0x20u) res |= ( a & ~b &  c);
            if (lut & 0x40u) res |= ( a &  b & ~c);
            if (lut & 0x80u) res |= ( a &  b &  c);
            write_r(w, l, ins->dst, res);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_SHF: {
            uint32_t lo_v, sh_raw, hi_v;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &lo_v)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &sh_raw)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &hi_v)) != TRAP_OK) return rc;
            uint32_t dtype = ins->imm_a;
            int wrap = (int)(ins->imm_b & 1u);
            int right = (int)((ins->imm_b >> 1) & 1u);
            int hi_sel = (int)((ins->imm_b >> 2) & 1u);
            int is_64 = (dtype == 0u || dtype == 1u);
            int is_signed = (dtype == 0u || dtype == 2u);
            uint32_t max_sh = is_64 ? 64u : 32u;
            uint32_t sh = wrap ? (sh_raw & (max_sh - 1u)) : (sh_raw < max_sh ? sh_raw : max_sh);
            uint64_t val64 = ((uint64_t)hi_v << 32) | (uint64_t)lo_v;
            uint32_t out;
            if (right) {
                uint32_t tot_sh = sh + (hi_sel ? 32u : 0u);
                if (is_signed && (val64 & (1ULL << 63))) {
                    if (tot_sh >= 64u)     out = 0xFFFFFFFFu;
                    else if (tot_sh == 0u) out = (uint32_t)val64;
                    else                   out = (uint32_t)((val64 >> tot_sh) | (~0ULL << (64u - tot_sh)));
                } else {
                    out = (tot_sh >= 64u) ? 0u : (uint32_t)(val64 >> tot_sh);
                }
            } else {
                if (sh >= 64u) {
                    out = 0u;
                } else if (hi_sel) {
                    out = (uint32_t)((val64 << sh) >> 32);
                } else {
                    out = (sh >= 32u) ? 0u : (uint32_t)(val64 << sh);
                }
            }
            write_r(w, l, ins->dst, out);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_PRMT: {
            uint32_t a, sel_word, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &sel_word)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            if (ins->imm_a != 0u) {
                return set_err(ctx, TRAP_DECODE, "unsupported PRMT mode");
            }
            uint8_t tbl[8];
            tbl[0] = (uint8_t)(a & 0xFFu);
            tbl[1] = (uint8_t)((a >> 8) & 0xFFu);
            tbl[2] = (uint8_t)((a >> 16) & 0xFFu);
            tbl[3] = (uint8_t)((a >> 24) & 0xFFu);
            tbl[4] = (uint8_t)(c & 0xFFu);
            tbl[5] = (uint8_t)((c >> 8) & 0xFFu);
            tbl[6] = (uint8_t)((c >> 16) & 0xFFu);
            tbl[7] = (uint8_t)((c >> 24) & 0xFFu);
            uint32_t out = 0u;
            for (int k = 0; k < 4; k++) {
                uint32_t nib = (sel_word >> (4 * k)) & 0xFu;
                uint32_t bv = tbl[nib & 7u];
                if (nib & 8u) bv = (bv & 0x80u) ? 0xFFu : 0x00u;
                out |= bv << (8 * k);
            }
            write_r(w, l, ins->dst, out);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_IDP4A: {
            uint32_t a, b, c;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &c)) != TRAP_OK) return rc;
            int a_sig = (int)(ins->imm_a != 0u);
            int b_sig = (int)(ins->imm_b != 0u);
            int64_t acc = (a_sig || b_sig) ? (int64_t)(int32_t)c : (int64_t)c;
            for (int i = 0; i < 4; i++) {
                int32_t ba = (int32_t)((a >> (8 * i)) & 0xFFu);
                int32_t bb = (int32_t)((b >> (8 * i)) & 0xFFu);
                if (a_sig && ba >= 128) ba -= 256;
                if (b_sig && bb >= 128) bb -= 256;
                acc += (int64_t)ba * (int64_t)bb;
            }
            write_r(w, l, ins->dst, (uint32_t)acc);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_POPC: {
            uint32_t val;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &val)) != TRAP_OK) return rc;
            if (ins->s0.neg) val = ~val;
            write_r(w, l, ins->dst, popcount32(val));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_P2R: {
            uint32_t ra;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &ra)) != TRAP_OK) return rc;
            uint32_t mask = ins->imm_a & 0xFFu;
            uint32_t byte_shift = 8u * ins->imm_b;
            uint32_t pr_bits = 0u;
            for (uint8_t pidx = 0u; pidx < 7u; pidx++) {
                if ((mask >> pidx) & 1u) {
                    int pv;
                    if ((rc = read_p(ctx, w, l, pidx, 0u, pc, &pv)) != TRAP_OK) return rc;
                    if (pv) pr_bits |= (1u << pidx);
                }
            }
            uint32_t res = (ra & ~(mask << byte_shift)) | ((pr_bits & mask) << byte_shift);
            write_r(w, l, ins->dst, res);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_R2P: {
            uint32_t ra;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &ra)) != TRAP_OK) return rc;
            uint32_t mask = ins->imm_a & 0xFFu;
            uint32_t byte_shift = 8u * ins->imm_b;
            uint32_t bits_in = (ra >> byte_shift) & 0xFFu;
            for (uint8_t pidx = 0u; pidx < 7u; pidx++) {
                if ((mask >> pidx) & 1u) {
                    write_p(w, l, pidx, (int)((bits_in >> pidx) & 1u));
                }
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_ISETP: {
            uint32_t a, b;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            int r;
            if (ins->imm_c) {
                int32_t sa = (int32_t)a, sb = (int32_t)b;
                switch (ins->imm_a) {
                    case 1u: r = (sa <  sb); break;
                    case 2u: r = (sa == sb); break;
                    case 3u: r = (sa <= sb); break;
                    case 4u: r = (sa >  sb); break;
                    case 5u: r = (sa != sb); break;
                    case 6u: r = (sa >= sb); break;
                    default: return set_err(ctx, TRAP_DECODE, "invalid ISETP cmp");
                }
            } else {
                switch (ins->imm_a) {
                    case 1u: r = (a <  b); break;
                    case 2u: r = (a == b); break;
                    case 3u: r = (a <= b); break;
                    case 4u: r = (a >  b); break;
                    case 5u: r = (a != b); break;
                    case 6u: r = (a >= b); break;
                    default: return set_err(ctx, TRAP_DECODE, "invalid ISETP cmp");
                }
            }
            int pin;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &pin)) != TRAP_OK) return rc;
            int o1, o2;
            switch (ins->imm_b) {
                case 0u: o1 = (r && pin);  o2 = ((!r) && pin);  break;
                case 1u: o1 = (r || pin);  o2 = ((!r) || pin);  break;
                case 2u: o1 = (r != pin);  o2 = ((!r) != pin);  break;
                default: return set_err(ctx, TRAP_DECODE, "invalid ISETP bop");
            }
            write_p(w, l, ins->pdst, o1);
            write_p(w, l, ins->pdst2, o2);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FSETP: {
            uint32_t au, bu;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            double a = u32_to_f64(au);
            double b = u32_to_f64(bu);
            int is_nan = isnan(a) || isnan(b);
            uint32_t cmp_c = ins->imm_a;
            int unordered = (int)((cmp_c >> 3) & 1u);
            uint32_t base_c = cmp_c & 7u;
            int r;
            if (is_nan) {
                r = unordered;
            } else {
                switch (base_c) {
                    case 1u: r = (a <  b); break;
                    case 2u: r = (a == b); break;
                    case 3u: r = (a <= b); break;
                    case 4u: r = (a >  b); break;
                    case 5u: r = (a != b); break;
                    case 6u: r = (a >= b); break;
                    case 7u: r = 1;        break;
                    default: r = 0;        break;
                }
            }
            int pin;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &pin)) != TRAP_OK) return rc;
            int o1, o2;
            switch (ins->imm_b) {
                case 0u: o1 = (r && pin);  o2 = ((!r) && pin);  break;
                case 1u: o1 = (r || pin);  o2 = ((!r) || pin);  break;
                case 2u: o1 = (r != pin);  o2 = ((!r) != pin);  break;
                default: return set_err(ctx, TRAP_DECODE, "invalid FSETP bop");
            }
            write_p(w, l, ins->pdst, o1);
            write_p(w, l, ins->pdst2, o2);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_SEL: {
            uint32_t a, b;
            int pv;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &a)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &b)) != TRAP_OK) return rc;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &pv)) != TRAP_OK) return rc;
            write_r(w, l, ins->dst, pv ? a : b);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FSEL: {
            uint32_t au, bu;
            int pv;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &pv)) != TRAP_OK) return rc;
            uint32_t chosen = pv ? au : bu;
            write_r(w, l, ins->dst, f64_to_f32_u32(u32_to_f64(chosen)));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FMNMX: {
            uint32_t au, bu;
            int want_min;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, pc, &want_min)) != TRAP_OK) return rc;
            double a = u32_to_f64(au);
            double b = u32_to_f64(bu);
            uint32_t out_u;
            if (isnan(a) && isnan(b)) {
                out_u = 0x7FC00000u;
            } else if (isnan(a)) {
                out_u = f64_to_f32_u32(b);
            } else if (isnan(b)) {
                out_u = f64_to_f32_u32(a);
            } else if (want_min) {
                double o = (a < b || (a == b && signbit(a))) ? a : b;
                out_u = f64_to_f32_u32(o);
            } else {
                double o = (a > b || (a == b && !signbit(a))) ? a : b;
                out_u = f64_to_f32_u32(o);
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FADD: {
            uint32_t au, bu;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            uint32_t out_u = f32_add_rnd(u32_to_f64(au), u32_to_f64(bu), ins->imm_b);
            if (ins->imm_a) {
                double fv = u32_to_f64(out_u);
                if (isnan(fv) || fv < 0.0) out_u = 0u;
                else if (fv > 1.0)         out_u = 0x3F800000u;
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FMUL: {
            uint32_t au, bu;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            uint32_t out_u = f64_to_f32_rnd(u32_to_f64(au) * u32_to_f64(bu), ins->imm_b);
            if (ins->imm_a) {
                double fv = u32_to_f64(out_u);
                if (isnan(fv) || fv < 0.0) out_u = 0u;
                else if (fv > 1.0)         out_u = 0x3F800000u;
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FFMA: {
            uint32_t au, bu, cu;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s2, pc, &cu)) != TRAP_OK) return rc;
            uint32_t out_u = emu_f32_fma_u32(au, bu, cu);
            if (ins->imm_a) {
                if (((out_u & 0x7FFFFFFFu) > 0x7F800000u) || (out_u & 0x80000000u)) {
                    out_u = 0u;
                } else if (out_u > 0x3F800000u) {
                    out_u = 0x3F800000u;
                }
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_MUFU: {
            uint32_t x_u, out_u;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &x_u)) != TRAP_OK) return rc;
            if (emu_mufu_v100_f32(ins->imm_a, x_u, &out_u) != 0) {
                return set_err(ctx, TRAP_DECODE, "unsupported MUFU subop");
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_HFMA2: {
            uint32_t au, bu, cu;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s2, pc, &cu)) != TRAP_OK) return rc;
            uint16_t a0, a1, b0, b1, c0, c1;
            unpack_h2_u16(au, ins->imm_a, &ins->s0, &a0, &a1);
            unpack_h2_u16(bu, ins->imm_b, &ins->s1, &b0, &b1);
            unpack_h2_u16(cu, (ins->imm_c >> 1) & 3u, &ins->s2, &c0, &c1);
            uint16_t r0 = emu_f16_fma_u16(a0, b0, c0);
            uint16_t r1 = emu_f16_fma_u16(a1, b1, c1);
            if (ins->imm_c & 1u) {
                if (((r0 & 0x7FFFu) > 0x7C00u) || (r0 & 0x8000u)) r0 = 0u;
                else if (r0 > 0x3C00u) r0 = 0x3C00u;
                if (((r1 & 0x7FFFu) > 0x7C00u) || (r1 & 0x8000u)) r1 = 0u;
                else if (r1 > 0x3C00u) r1 = 0x3C00u;
            }
            write_r(w, l, ins->dst, (uint32_t)r0 | ((uint32_t)r1 << 16));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_HADD2_F32:
        case OP_HADD2:
        case OP_HMUL2: {
            uint32_t au, bu;
            if ((rc = eval_u32(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            if ((rc = eval_u32(ctx, w, l, &ins->s1, pc, &bu)) != TRAP_OK) return rc;
            double a0, a1, b0, b1;
            unpack_h2_f64(au, ins->imm_a, &ins->s0, &a0, &a1);
            unpack_h2_f64(bu, ins->imm_b, &ins->s1, &b0, &b1);
            int sat = (int)(ins->imm_c & 1u);
            if (ins->op == OP_HADD2_F32) {
                double fv = a0 + b0;
                if (sat) {
                    if (isnan(fv) || fv <= 0.0) fv = 0.0;
                    else if (fv > 1.0) fv = 1.0;
                }
                write_r(w, l, ins->dst, f64_to_f32_u32(fv));
            } else {
                double v0 = (ins->op == OP_HADD2) ? (a0 + b0) : (a0 * b0);
                double v1 = (ins->op == OP_HADD2) ? (a1 + b1) : (a1 * b1);
                if (sat) {
                    if (isnan(v0) || v0 <= 0.0) v0 = 0.0;
                    else if (v0 > 1.0) v0 = 1.0;
                    if (isnan(v1) || v1 <= 0.0) v1 = 0.0;
                    else if (v1 > 1.0) v1 = 1.0;
                }
                uint32_t r0 = f64_to_u16_rne(v0);
                uint32_t r1 = f64_to_u16_rne(v1);
                write_r(w, l, ins->dst, r0 | (r1 << 16));
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_F2F_F16_F32: {
            uint32_t au;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            double val = u32_to_f64(au);
            if (ins->imm_c) {
                if (isnan(val) || val < 0.0) val = 0.0;
                else if (val > 1.0) val = 1.0;
            }
            write_r(w, l, ins->dst, (uint32_t)f64_to_f16_rnd(val, ins->imm_a));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_F2F_F32_F16: {
            uint32_t raw_u;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &raw_u)) != TRAP_OK) return rc;
            uint16_t h16 = ins->imm_b ? (uint16_t)(raw_u >> 16) : (uint16_t)(raw_u & 0xFFFFu);
            double val = apply_f32_mod(u16_to_f64(h16), ins->s0.neg, ins->s0.abs_v);
            if (ins->imm_c) {
                if (isnan(val) || val < 0.0) val = 0.0;
                else if (val > 1.0) val = 1.0;
            }
            write_r(w, l, ins->dst, f64_to_f32_u32(val));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_F2F_F32_F32: {
            uint32_t au;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            double val = u32_to_f64(au);
            if (ins->imm_c) {
                if (isnan(val) || val < 0.0) val = 0.0;
                else if (val > 1.0) val = 1.0;
            }
            write_r(w, l, ins->dst, f64_to_f32_u32(val));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_F2F_F32_F64: {
            uint64_t v64;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &v64)) != TRAP_OK) return rc;
            double d = apply_f64_mod(u64_to_f64(v64), ins->s0.neg, ins->s0.abs_v);
            write_r(w, l, ins->dst, f64_to_f32_rnd(d, ins->imm_a));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_F2I: {
            uint32_t au;
            if ((rc = eval_f32_bits(ctx, w, l, &ins->s0, pc, &au)) != TRAP_OK) return rc;
            double x = u32_to_f64(au);
            int is_signed = (int)(ins->imm_a != 0u);
            uint32_t rnd = ins->imm_b;
            uint32_t out_u;
            if (isnan(x)) {
                out_u = 0u;
            } else if (isinf(x)) {
                if (is_signed) out_u = (x > 0.0) ? 0x7FFFFFFFu : 0x80000000u;
                else           out_u = (x > 0.0) ? 0xFFFFFFFFu : 0u;
            } else {
                double rx;
                if (rnd == 0u)      rx = round_rn_even_f64(x);
                else if (rnd == 1u) rx = floor(x);
                else if (rnd == 2u) rx = ceil(x);
                else                rx = trunc(x);
                if (is_signed) {
                    if (rx < -2147483648.0)     out_u = 0x80000000u;
                    else if (rx > 2147483647.0) out_u = 0x7FFFFFFFu;
                    else                        out_u = (uint32_t)(int32_t)(int64_t)rx;
                } else {
                    if (rx < 0.0)               out_u = 0u;
                    else if (rx > 4294967295.0) out_u = 0xFFFFFFFFu;
                    else                        out_u = (uint32_t)(uint64_t)rx;
                }
            }
            write_r(w, l, ins->dst, out_u);
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_I2F_F32: {
            uint32_t raw;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &raw)) != TRAP_OK) return rc;
            double dv = ins->imm_a ? (double)(int32_t)raw : (double)raw;
            write_r(w, l, ins->dst, f64_to_f32_rnd(dv, ins->imm_b));
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_I2F_F64: {
            uint32_t raw;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &raw)) != TRAP_OK) return rc;
            double dv = ins->imm_a ? (double)(int32_t)raw : (double)raw;
            uint64_t u64 = f64_to_u64_canon(dv);
            if ((rc = write_r64(ctx, w, l, ins->dst,
                                (uint32_t)(u64 & 0xFFFFFFFFULL),
                                (uint32_t)(u64 >> 32), pc)) != TRAP_OK) {
                return rc;
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_FRND_F64: {
            uint64_t v64;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &v64)) != TRAP_OK) return rc;
            double d = apply_f64_mod(u64_to_f64(v64), ins->s0.neg, ins->s0.abs_v);
            double res;
            if (isnan(d) || isinf(d)) {
                res = d;
            } else {
                uint32_t rnd = ins->imm_b;
                if (rnd == 0u)      res = round_rn_even_f64(d);
                else if (rnd == 1u) res = floor(d);
                else if (rnd == 2u) res = ceil(d);
                else                res = trunc(d);
                if (res == 0.0) res = copysign(0.0, d);
            }
            uint64_t u64 = f64_to_u64_canon(res);
            if ((rc = write_r64(ctx, w, l, ins->dst,
                                (uint32_t)(u64 & 0xFFFFFFFFULL),
                                (uint32_t)(u64 >> 32), pc)) != TRAP_OK) {
                return rc;
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_DMUL:
        case OP_DADD:
        case OP_DFMA: {
            uint64_t va, vb;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &va)) != TRAP_OK) return rc;
            if ((rc = read_r64(ctx, w, l, ins->s1.reg, pc, &vb)) != TRAP_OK) return rc;
            uint64_t out_u64;
            if (ins->op == OP_DFMA) {
                uint64_t vc;
                if ((rc = read_r64(ctx, w, l, ins->s2.reg, pc, &vc)) != TRAP_OK) return rc;
                if (ins->s0.abs_v) va &= 0x7FFFFFFFFFFFFFFFULL;
                if (ins->s0.neg)   va ^= 0x8000000000000000ULL;
                if (ins->s1.abs_v) vb &= 0x7FFFFFFFFFFFFFFFULL;
                if (ins->s1.neg)   vb ^= 0x8000000000000000ULL;
                if (ins->s2.abs_v) vc &= 0x7FFFFFFFFFFFFFFFULL;
                if (ins->s2.neg)   vc ^= 0x8000000000000000ULL;
                out_u64 = emu_f64_fma_u64(va, vb, vc);
            } else {
                double a = apply_f64_mod(u64_to_f64(va), ins->s0.neg, ins->s0.abs_v);
                double b = apply_f64_mod(u64_to_f64(vb), ins->s1.neg, ins->s1.abs_v);
                double o = (ins->op == OP_DMUL) ? (a * b) : (a + b);
                out_u64 = f64_to_u64_canon(o);
            }
            if ((rc = write_r64(ctx, w, l, ins->dst,
                                (uint32_t)(out_u64 & 0xFFFFFFFFULL),
                                (uint32_t)(out_u64 >> 32), pc)) != TRAP_OK) {
                return rc;
            }
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_LDG: {
            if (ins->imm_b && ins->imm_c != UR_URZ) {
                return set_err(ctx, TRAP_INVALID_ADDR_SPACE,
                               "SM8x .E load with non-URZ uniform register");
            }
            uint32_t sz = (uint32_t)mem_size_bytes(ins->imm_a);
            if (sz == 8u) {
                if ((rc = check_align(ctx, pc, ins->dst, 2u)) != TRAP_OK) return rc;
            } else if (sz == 16u) {
                if ((rc = check_align(ctx, pc, ins->dst, 4u)) != TRAP_OK) return rc;
            }
            uint64_t base_va;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &base_va)) != TRAP_OK) return rc;
            uint8_t *ptr = NULL;
            if ((rc = gmem_locate(ctx, base_va, ins->offset, sz, 0, pc, &ptr)) != TRAP_OK) return rc;
            if ((rc = store_loaded_bytes(ctx, w, l, ins->dst, ins->imm_a, ptr, pc)) != TRAP_OK) return rc;
            ctx->stats->global_loads++;
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_STG: {
            if (ins->imm_b && ins->imm_c != UR_URZ) {
                return set_err(ctx, TRAP_INVALID_ADDR_SPACE,
                               "SM8x .E store with non-URZ uniform register");
            }
            uint32_t sz = (uint32_t)mem_size_bytes(ins->imm_a);
            uint8_t data_reg = ins->s1.reg;
            if (sz == 8u) {
                if ((rc = check_align(ctx, pc, data_reg, 2u)) != TRAP_OK) return rc;
            } else if (sz == 16u) {
                if ((rc = check_align(ctx, pc, data_reg, 4u)) != TRAP_OK) return rc;
            }
            uint64_t base_va;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &base_va)) != TRAP_OK) return rc;
            uint8_t payload[16];
            if ((rc = gather_store_bytes(ctx, w, l, data_reg, ins->imm_a, payload, pc)) != TRAP_OK) {
                return rc;
            }
            uint8_t *ptr = NULL;
            if ((rc = gmem_locate(ctx, base_va, ins->offset, sz, 1, pc, &ptr)) != TRAP_OK) return rc;
            memcpy(ptr, payload, sz);
            ctx->stats->global_stores++;
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_LDC: {
            uint32_t sz = (uint32_t)mem_size_bytes(ins->imm_a);
            if (sz == 8u) {
                if ((rc = check_align(ctx, pc, ins->dst, 2u)) != TRAP_OK) return rc;
            } else if (sz == 16u) {
                if ((rc = check_align(ctx, pc, ins->dst, 4u)) != TRAP_OK) return rc;
            }
            uint32_t reg_off;
            if ((rc = read_r(ctx, w, l, ins->s0.reg, pc, &reg_off)) != TRAP_OK) return rc;
            int64_t addr = (int64_t)(int32_t)reg_off + (int64_t)ins->offset;
            const uint8_t *ptr = NULL;
            if ((rc = cbuf_read_ptr(ctx, ins->imm_b, addr, sz, pc, &ptr)) != TRAP_OK) return rc;
            if ((rc = store_loaded_bytes(ctx, w, l, ins->dst, ins->imm_a, ptr, pc)) != TRAP_OK) return rc;
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        case OP_ATOMG: {
            uint64_t base_va;
            uint32_t val;
            if ((rc = read_r64(ctx, w, l, ins->s0.reg, pc, &base_va)) != TRAP_OK) return rc;
            if ((rc = read_r(ctx, w, l, ins->s1.reg, pc, &val)) != TRAP_OK) return rc;
            uint8_t *ptr = NULL;
            if ((rc = gmem_locate(ctx, base_va, ins->offset, 4u, 1, pc, &ptr)) != TRAP_OK) return rc;
            uint32_t old = load_le32(ptr);
            uint32_t op = ins->imm_a;
            uint32_t dtype = ins->imm_b;
            uint32_t nw;
            if (dtype == 5u) {
                if (op != 0u) return set_err(ctx, TRAP_DECODE, "unsupported F32 ATOMG op");
                nw = f64_to_f32_u32(u32_to_f64(old) + u32_to_f64(val));
            } else if (dtype == 0u || dtype == 1u) {
                switch (op) {
                    case 0u: nw = old + val; break;
                    case 1u:
                        if (dtype == 1u) nw = ((int32_t)old < (int32_t)val) ? old : val;
                        else             nw = (old < val) ? old : val;
                        break;
                    case 2u:
                        if (dtype == 1u) nw = ((int32_t)old > (int32_t)val) ? old : val;
                        else             nw = (old > val) ? old : val;
                        break;
                    case 3u: nw = (old >= val) ? 0u : (old + 1u); break;
                    case 4u: nw = (old == 0u || old > val) ? val : (old - 1u); break;
                    case 5u: nw = old & val; break;
                    case 6u: nw = old | val; break;
                    case 7u: nw = old ^ val; break;
                    case 8u: nw = val; break;
                    default: return set_err(ctx, TRAP_DECODE, "unsupported ATOMG op");
                }
            } else {
                return set_err(ctx, TRAP_DECODE, "unsupported ATOMG dtype");
            }
            store_le32(ptr, nw);
            write_r(w, l, ins->dst, old);
            ctx->stats->global_loads++;
            ctx->stats->global_stores++;
            w->pc[l] += 16ULL;
            return TRAP_OK;
        }

        default:
            return set_err(ctx, TRAP_DECODE, "unimplemented opcode handler");
    }
}

/* -------------------------------------------------------------------------
 * Single Warp Step
 * ------------------------------------------------------------------------- */

static int step_warp(ExecCtxC *ctx, WarpC *w, int *out_progressed) {
    uint32_t run_mask = 0u;
    uint64_t min_pc = UINT64_MAX;
    for (int i = 0; i < LANES; i++) {
        if (w->state[i] == ST_RUN) {
            run_mask |= (1u << i);
            if (w->pc[i] < min_pc) min_pc = w->pc[i];
        }
    }

    if (run_mask == 0u) {
        if (try_release_bsync(w)) {
            *out_progressed = 1;
            return TRAP_OK;
        }
        int ws_rel = 0;
        int rc = try_release_warpsync(ctx, w, &ws_rel);
        if (rc != TRAP_OK) return rc;
        if (ws_rel) {
            *out_progressed = 1;
            return TRAP_OK;
        }
        for (int i = 0; i < LANES; i++) {
            if (w->state[i] == ST_WAIT_BSYNC) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: lane %d deadlocked at BSYNC B%d",
                             (unsigned long long)w->pc[i], i, (int)w->wait_bar[i]);
                }
                return TRAP_DEADLOCK;
            }
            if (w->state[i] == ST_WAIT_WARPSYNC) {
                if (ctx->err_buf && ctx->err_buf_len > 0u) {
                    snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                             "pc=0x%llx: lane %d deadlocked at WARPSYNC mask=0x%x",
                             (unsigned long long)w->pc[i], i, (unsigned)w->wait_mask[i]);
                }
                return TRAP_DEADLOCK;
            }
        }
        *out_progressed = 0;
        return TRAP_OK;
    }

    uint64_t base_pc = ctx->args->base_pc;
    if (min_pc < base_pc || min_pc >= ctx->end_pc || ((min_pc - base_pc) & 15ULL) != 0ULL) {
        if (ctx->err_buf && ctx->err_buf_len > 0u) {
            snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                     "warp %u fell off end of program at pc=0x%llx without EXIT",
                     (unsigned)w->warp_id, (unsigned long long)min_pc);
        }
        return TRAP_DEADLOCK;
    }

    uint32_t idx = (uint32_t)((min_pc - base_pc) >> 4);
    const InstrC *ins = &ctx->args->prog[idx];

    uint32_t group_mask = 0u;
    {
        uint32_t m = run_mask;
        while (m) {
            int i = ctz32(m);
            m &= m - 1u;
            if (w->pc[i] == min_pc) group_mask |= (1u << i);
        }
    }

    uint32_t active_mask;
    uint32_t skipped_mask;
    if (ins->guard == PRED_PT && !ins->guard_inv) {
        active_mask = group_mask;
        skipped_mask = 0u;
    } else {
        uint8_t g = ins->guard;
        if (g != PRED_PT && ((w->p_init[g] & group_mask) != group_mask)) {
            int bad_lane = ctz32(group_mask & ~w->p_init[g]);
            if (ctx->err_buf && ctx->err_buf_len > 0u) {
                snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                         "pc=0x%llx: lane %d read uninitialized P%u",
                         (unsigned long long)ins->pc, bad_lane, (unsigned)g);
            }
            return TRAP_UNINIT_REG;
        }
        uint32_t pbits = (g == PRED_PT) ? 0xFFFFFFFFu : w->p_val[g];
        if (ins->guard_inv) pbits = ~pbits;
        active_mask = group_mask & pbits;
        skipped_mask = group_mask & ~pbits;
    }

    if (skipped_mask != 0u) {
        uint32_t sm = skipped_mask;
        while (sm) {
            int i = ctz32(sm);
            sm &= sm - 1u;
            w->pc[i] += 16ULL;
        }
    }

    ctx->stats->warp_steps++;
    ctx->stats->instructions_executed++;
    w->clock += (ins->stall > 1u) ? (uint64_t)ins->stall : 1ULL;

    if (ctx->args->check_scoreboard) {
        int rc = update_scoreboard(ctx, w, ins, idx, active_mask != 0u);
        if (rc != TRAP_OK) return rc;
    }

    if (active_mask == 0u) {
        *out_progressed = 1;
        return TRAP_OK;
    }

    int rc;
    switch (ins->op) {
        case OP_BSSY: {
            uint32_t b = ins->imm_a;
            uint32_t arm_mask = 0u;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                int pv;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, ins->pc, &pv)) != TRAP_OK) {
                    return rc;
                }
                if (pv) arm_mask |= (1u << l);
            }
            if (arm_mask != 0u) {
                if (w->bar_mask[b] != 0u || w->bar_poison[b]) {
                    return set_err(ctx, TRAP_DEADLOCK, "BSSY on uncleared or poisoned barrier");
                }
                w->bar_mask[b] = arm_mask;
                w->bar_target[b] = (int64_t)ins->target;
            }
            m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                w->pc[l] += 16ULL;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_BSYNC: {
            uint32_t b = ins->imm_a;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                int pv;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, ins->pc, &pv)) != TRAP_OK) {
                    return rc;
                }
                if (!pv) {
                    w->pc[l] += 16ULL;
                    continue;
                }
                if (((w->bar_mask[b] >> l) & 1u) == 0u) {
                    return set_err(ctx, TRAP_DEADLOCK, "lane reached BSYNC without being armed by BSSY");
                }
                if (w->bar_target[b] != -1LL && (uint64_t)w->bar_target[b] != ins->pc) {
                    return set_err(ctx, TRAP_DEADLOCK, "DIVERGENT_REC_PC on BSYNC");
                }
                w->state[l] = ST_WAIT_BSYNC;
                w->wait_bar[l] = (int8_t)b;
            }
            try_release_bsync(w);
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_BMOV_B2R: {
            uint32_t b = ins->imm_a;
            int clr = (int)(ins->imm_b != 0u);
            if (clr) {
                for (int i = 0; i < LANES; i++) {
                    if (w->state[i] == ST_WAIT_BSYNC && w->wait_bar[i] == (int8_t)b) {
                        return set_err(ctx, TRAP_DEADLOCK, "BMOV.32.CLEAR while lane parked at BSYNC");
                    }
                }
            }
            uint32_t val = w->bar_mask[b];
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                write_r(w, l, ins->dst, val);
                w->pc[l] += 16ULL;
            }
            if (clr) {
                w->bar_mask[b] = 0u;
                w->bar_target[b] = -1LL;
                w->bar_poison[b] = 0u;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_BMOV_R2B: {
            uint32_t b = ins->imm_a;
            int clr = (int)(ins->imm_b != 0u);
            int first_lane = ctz32(active_mask);
            uint32_t val;
            if ((rc = read_r(ctx, w, first_lane, ins->s0.reg, ins->pc, &val)) != TRAP_OK) return rc;
            w->bar_mask[b] = val;
            if (clr) w->bar_poison[b] = 0u;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                w->pc[l] += 16ULL;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_WARPSYNC: {
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                int pv;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, ins->pc, &pv)) != TRAP_OK) {
                    return rc;
                }
                if (!pv) {
                    w->pc[l] += 16ULL;
                    continue;
                }
                uint32_t mask;
                if (ins->imm_b) {
                    mask = ins->imm_a;
                } else {
                    if ((rc = read_r(ctx, w, l, ins->s0.reg, ins->pc, &mask)) != TRAP_OK) return rc;
                }
                if (((mask >> l) & 1u) == 0u) {
                    return set_err(ctx, TRAP_DEADLOCK, "WARPSYNC mask excludes self lane");
                }
                w->state[l] = ST_WAIT_WARPSYNC;
                w->wait_mask[l] = mask;
            }
            int dummy_rel = 0;
            if ((rc = try_release_warpsync(ctx, w, &dummy_rel)) != TRAP_OK) return rc;
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_BAR_SYNC: {
            int8_t bar_id = (int8_t)ins->imm_a;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                w->state[l] = ST_WAIT_BAR;
                w->wait_bar[l] = bar_id;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_HMMA_884: {
            if ((rc = exec_hmma_884(ctx, w, active_mask, ins)) != TRAP_OK) return rc;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                w->pc[l] += 16ULL;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_SHFL: {
            uint32_t snap[LANES];
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                if ((rc = read_r(ctx, w, l, ins->s0.reg, ins->pc, &snap[l])) != TRAP_OK) return rc;
            }
            uint32_t mode = ins->imm_a;
            uint32_t c_val = ins->imm_c;
            int clamp = (int)(c_val & 0x1Fu);
            int seg_mask = (int)((c_val >> 8) & 0x1Fu);
            int inv_seg = (~seg_mask) & 0x1F;
            m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                int b_val;
                if (ins->offset) {
                    b_val = (int)ins->imm_b;
                } else {
                    uint32_t rv;
                    if ((rc = read_r(ctx, w, l, ins->s1.reg, ins->pc, &rv)) != TRAP_OK) return rc;
                    b_val = (int)(rv & 0x1Fu);
                }
                int min_lane = l & seg_mask;
                int max_lane = min_lane | (clamp & inv_seg);
                int src_lane, in_bounds;
                if (mode == 0u) {
                    src_lane = min_lane | (b_val & inv_seg);
                    in_bounds = (src_lane <= max_lane);
                } else if (mode == 1u) {
                    src_lane = l - b_val;
                    in_bounds = (src_lane >= max_lane);
                } else if (mode == 2u) {
                    src_lane = l + b_val;
                    in_bounds = (src_lane <= max_lane);
                } else {
                    src_lane = l ^ b_val;
                    in_bounds = (src_lane <= max_lane);
                }
                if (in_bounds && src_lane >= 0 && src_lane < LANES) {
                    if (((active_mask >> src_lane) & 1u) == 0u) {
                        return set_err(ctx, TRAP_DEADLOCK,
                                       "SHFL read from non-participating lane");
                    }
                    write_r(w, l, ins->dst, snap[src_lane]);
                    write_p(w, l, ins->pdst, 1);
                } else {
                    write_r(w, l, ins->dst, snap[l]);
                    write_p(w, l, ins->pdst, 0);
                }
                w->pc[l] += 16ULL;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_VOTE: {
            uint32_t mode = ins->imm_a;
            uint32_t ballot = 0u;
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                int pv;
                if ((rc = read_p(ctx, w, l, ins->psrc, ins->psrc_inv, ins->pc, &pv)) != TRAP_OK) {
                    return rc;
                }
                if (pv) ballot |= (1u << l);
            }
            int all_t = (ballot == active_mask);
            int any_t = (ballot != 0u);
            int eq_t  = (all_t || !any_t);
            int pred_out = (mode == 0u) ? all_t : ((mode == 1u) ? any_t : eq_t);
            m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                write_r(w, l, ins->dst, ballot);
                write_p(w, l, ins->pdst, pred_out);
                w->pc[l] += 16ULL;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_LDS: {
            uint32_t sz = (uint32_t)mem_size_bytes(ins->imm_a);
            if (sz == 8u) {
                if ((rc = check_align(ctx, ins->pc, ins->dst, 2u)) != TRAP_OK) return rc;
            } else if (sz == 16u) {
                if ((rc = check_align(ctx, ins->pc, ins->dst, 4u)) != TRAP_OK) return rc;
            }
            uint32_t lane_addrs[LANES];
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                uint32_t base;
                if ((rc = read_r(ctx, w, l, ins->s0.reg, ins->pc, &base)) != TRAP_OK) return rc;
                uint32_t addr = base + (uint32_t)ins->offset;
                lane_addrs[l] = addr;
                if ((rc = smem_check(ctx, addr, sz, ins->pc)) != TRAP_OK) return rc;
                if ((rc = store_loaded_bytes(ctx, w, l, ins->dst, ins->imm_a,
                                             ctx->smem + addr, ins->pc)) != TRAP_OK) {
                    return rc;
                }
                w->pc[l] += 16ULL;
            }
            smem_record_warp_access(ctx, active_mask, lane_addrs, sz);
            *out_progressed = 1;
            return TRAP_OK;
        }

        case OP_STS: {
            uint32_t sz = (uint32_t)mem_size_bytes(ins->imm_a);
            uint8_t data_reg = ins->s1.reg;
            if (sz == 8u) {
                if ((rc = check_align(ctx, ins->pc, data_reg, 2u)) != TRAP_OK) return rc;
            } else if (sz == 16u) {
                if ((rc = check_align(ctx, ins->pc, data_reg, 4u)) != TRAP_OK) return rc;
            }
            uint32_t lane_addrs[LANES];
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                uint32_t base;
                if ((rc = read_r(ctx, w, l, ins->s0.reg, ins->pc, &base)) != TRAP_OK) return rc;
                uint32_t addr = base + (uint32_t)ins->offset;
                lane_addrs[l] = addr;
                uint8_t payload[16];
                if ((rc = gather_store_bytes(ctx, w, l, data_reg, ins->imm_a, payload, ins->pc)) != TRAP_OK) {
                    return rc;
                }
                if ((rc = smem_check(ctx, addr, sz, ins->pc)) != TRAP_OK) return rc;
                memcpy(ctx->smem + addr, payload, sz);
                w->pc[l] += 16ULL;
            }
            smem_record_warp_access(ctx, active_mask, lane_addrs, sz);
            *out_progressed = 1;
            return TRAP_OK;
        }

        default: {
            uint32_t m = active_mask;
            while (m) {
                int l = ctz32(m);
                m &= m - 1u;
                if ((rc = exec_lane_instr(ctx, w, l, ins)) != TRAP_OK) return rc;
            }
            *out_progressed = 1;
            return TRAP_OK;
        }
    }
}

/* -------------------------------------------------------------------------
 * CTA & Grid Entrypoints
 * ------------------------------------------------------------------------- */

static void init_warps(WarpC *warps, uint32_t n_warps,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       uint32_t cx, uint32_t cy, uint32_t cz,
                       uint64_t base_pc) {
    uint32_t total_threads = bx * by * bz;
    memset(warps, 0, (size_t)n_warps * sizeof(WarpC));
    for (uint32_t wi = 0u; wi < n_warps; wi++) {
        WarpC *w = &warps[wi];
        w->warp_id = wi;
        w->ctaid_x = cx;
        w->ctaid_y = cy;
        w->ctaid_z = cz;
        w->p_val[PRED_PT]  = 0xFFFFFFFFu;
        w->p_init[PRED_PT] = 0xFFFFFFFFu;
        for (int b = 0; b < 16; b++) {
            w->bar_target[b] = -1LL;
        }
        for (int lane = 0; lane < LANES; lane++) {
            uint32_t flat = wi * LANES + (uint32_t)lane;
            w->pc[lane] = base_pc;
            w->wait_bar[lane] = -1;
            if (flat < total_threads) {
                w->state[lane] = ST_RUN;
                uint32_t tx = flat % bx;
                uint32_t rem = flat / bx;
                uint32_t ty = rem % by;
                uint32_t tz = rem / by;
                w->tid_x[lane] = tx;
                w->tid_y[lane] = ty;
                w->tid_z[lane] = tz;
            } else {
                w->state[lane] = ST_ABSENT;
            }
        }
    }
}

static int run_single_cta(ExecCtxC *ctx, WarpC *warps, uint32_t n_warps,
                          uint32_t cx, uint32_t cy, uint32_t cz) {
    const RunArgsC *a = ctx->args;
    init_warps(warps, n_warps, a->bx, a->by, a->bz, cx, cy, cz, a->base_pc);

    uint64_t steps = 0ULL;
    uint64_t max_steps = (uint64_t)a->max_steps;

    for (;;) {
        int all_done = 1;
        for (uint32_t wi = 0u; wi < n_warps; wi++) {
            if (!warp_all_done(&warps[wi])) {
                all_done = 0;
                break;
            }
        }
        if (all_done) break;

        int progressed = 0;
        for (uint32_t wi = 0u; wi < n_warps; wi++) {
            WarpC *w = &warps[wi];
            if (warp_all_done(w) || warp_at_cta_bar(w)) continue;
            int wp = 0;
            int rc = step_warp(ctx, w, &wp);
            if (rc != TRAP_OK) return rc;
            if (wp) {
                progressed = 1;
                steps++;
                if (steps > max_steps) {
                    if (ctx->err_buf && ctx->err_buf_len > 0u) {
                        snprintf(ctx->err_buf, (size_t)ctx->err_buf_len,
                                 "CTA (%u,%u,%u): watchdog exceeded %u warp steps",
                                 cx, cy, cz, (unsigned)a->max_steps);
                    }
                    return TRAP_DEADLOCK;
                }
            }
        }

        if (!progressed) {
            uint32_t n_bar = 0u, n_done = 0u;
            for (uint32_t wi = 0u; wi < n_warps; wi++) {
                if (warp_at_cta_bar(&warps[wi])) n_bar++;
                if (warp_all_done(&warps[wi]))   n_done++;
            }
            if (n_bar == n_warps) {
                int bar_id = -1;
                for (uint32_t wi = 0u; wi < n_warps; wi++) {
                    WarpC *w = &warps[wi];
                    for (int l = 0; l < LANES; l++) {
                        if (w->state[l] == ST_EXIT) {
                            return set_err(ctx, TRAP_DEADLOCK,
                                           "divergent BAR.SYNC (lane exited before barrier)");
                        }
                        if (w->state[l] == ST_WAIT_BAR) {
                            if (bar_id == -1) {
                                bar_id = (int)w->wait_bar[l];
                            } else if (bar_id != (int)w->wait_bar[l]) {
                                return set_err(ctx, TRAP_DEADLOCK,
                                               "mismatched BAR.SYNC barrier IDs across CTA");
                            }
                        }
                    }
                }
                for (uint32_t wi = 0u; wi < n_warps; wi++) {
                    WarpC *w = &warps[wi];
                    for (int l = 0; l < LANES; l++) {
                        if (w->state[l] == ST_WAIT_BAR) {
                            w->state[l] = ST_RUN;
                            w->wait_bar[l] = -1;
                            w->pc[l] += 16ULL;
                        }
                    }
                }
                ctx->stats->bar_syncs++;
                continue;
            }
            if (n_bar > 0u && n_done > 0u) {
                return set_err(ctx, TRAP_DEADLOCK, "divergent CTA BAR.SYNC across warps");
            }
            return set_err(ctx, TRAP_DEADLOCK, "warp scheduler stalled with no runnable lanes");
        }
    }

    return TRAP_OK;
}

uint32_t emu_sb_sizeof(void) {
    return (uint32_t)sizeof(SbInfoC);
}

void emu_precompute_sb(const InstrC *prog, uint32_t n_instrs, void *sb_out) {
    if (prog && sb_out && n_instrs > 0u) {
        precompute_scoreboard(prog, n_instrs, (SbInfoC *)sb_out);
    }
}

uint32_t emu_warp_sizeof(void) {
    return (uint32_t)sizeof(WarpC);
}

void emu_warp_init(void *warp_buf, uint32_t warp_id,
                   uint32_t cx, uint32_t cy, uint32_t cz,
                   uint64_t base_pc,
                   const uint32_t tid_x[LANES],
                   const uint32_t tid_y[LANES],
                   const uint32_t tid_z[LANES],
                   const uint8_t active[LANES]) {
    WarpC *w = (WarpC *)warp_buf;
    memset(w, 0, sizeof(WarpC));
    w->warp_id = warp_id;
    w->ctaid_x = cx;
    w->ctaid_y = cy;
    w->ctaid_z = cz;
    w->p_val[PRED_PT]  = 0xFFFFFFFFu;
    w->p_init[PRED_PT] = 0xFFFFFFFFu;
    for (int b = 0; b < 16; b++) {
        w->bar_target[b] = -1LL;
    }
    for (int lane = 0; lane < LANES; lane++) {
        w->pc[lane] = base_pc;
        w->wait_bar[lane] = -1;
        if (active[lane]) {
            w->state[lane] = ST_RUN;
            w->tid_x[lane] = tid_x[lane];
            w->tid_y[lane] = tid_y[lane];
            w->tid_z[lane] = tid_z[lane];
        } else {
            w->state[lane] = ST_ABSENT;
        }
    }
}

void emu_warp_sync_lanes_in(void *warp_buf, const uint8_t state[LANES],
                            const int8_t wait_bar[LANES], const uint64_t pc[LANES]) {
    WarpC *w = (WarpC *)warp_buf;
    memcpy(w->state, state, LANES * sizeof(uint8_t));
    memcpy(w->wait_bar, wait_bar, LANES * sizeof(int8_t));
    memcpy(w->pc, pc, LANES * sizeof(uint64_t));
}

void emu_warp_sync_lanes_out(const void *warp_buf, uint8_t state[LANES],
                             int8_t wait_bar[LANES], uint64_t pc[LANES],
                             uint64_t *clock_out) {
    const WarpC *w = (const WarpC *)warp_buf;
    memcpy(state, w->state, LANES * sizeof(uint8_t));
    memcpy(wait_bar, w->wait_bar, LANES * sizeof(int8_t));
    memcpy(pc, w->pc, LANES * sizeof(uint64_t));
    if (clock_out) *clock_out = w->clock;
}

int emu_step_warp_one(const RunArgsC *args, void *warp_buf, uint32_t *out_flags) {
    WarpC *w = (WarpC *)warp_buf;
    SbInfoC *sb_owned = NULL;
    const SbInfoC *sb = (const SbInfoC *)args->sb_precomp;
    if (args->check_scoreboard && !sb && args->n_instrs > 0u) {
        sb_owned = (SbInfoC *)malloc((size_t)args->n_instrs * sizeof(SbInfoC));
        if (!sb_owned) return TRAP_ALLOC;
        precompute_scoreboard(args->prog, args->n_instrs, sb_owned);
        sb = sb_owned;
    }

    uint8_t prev_state[LANES];
    memcpy(prev_state, w->state, LANES * sizeof(uint8_t));

    ExecCtxC ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.args = args;
    ctx.sb = sb;
    ctx.end_pc = args->base_pc + (uint64_t)args->n_instrs * 16ULL;
    ctx.smem = args->smem_data;
    ctx.smem_size = args->smem_size;
    ctx.smem_transactions = args->stats->smem_transactions;
    ctx.smem_bank_conflicts = args->stats->smem_bank_conflicts;
    ctx.smem_max_way = args->stats->smem_max_way;
    ctx.stats = args->stats;
    ctx.err_buf = args->err_buf;
    ctx.err_buf_len = args->err_buf_len;

    int progressed = 0;
    int rc = step_warp(&ctx, w, &progressed);

    args->stats->smem_transactions   = ctx.smem_transactions;
    args->stats->smem_bank_conflicts = ctx.smem_bank_conflicts;
    args->stats->smem_max_way        = ctx.smem_max_way;

    if (out_flags) {
        uint32_t fl = 0u;
        if (progressed)         fl |= 1u;
        if (warp_all_done(w))   fl |= 2u;
        if (warp_at_cta_bar(w)) fl |= 4u;
        if (memcmp(prev_state, w->state, LANES * sizeof(uint8_t)) != 0) fl |= 8u;
        *out_flags = fl;
    }

    free(sb_owned);
    return rc;
}

int emu_run_cta(const RunArgsC *args) {
    uint32_t total_threads = args->bx * args->by * args->bz;
    uint32_t n_warps = (total_threads + LANES - 1u) / LANES;

    WarpC *warps = (WarpC *)malloc((size_t)n_warps * sizeof(WarpC));
    if (!warps) return TRAP_ALLOC;

    SbInfoC *sb_owned = NULL;
    const SbInfoC *sb = (const SbInfoC *)args->sb_precomp;
    if (args->check_scoreboard && !sb && args->n_instrs > 0u) {
        sb_owned = (SbInfoC *)malloc((size_t)args->n_instrs * sizeof(SbInfoC));
        if (!sb_owned) {
            free(warps);
            return TRAP_ALLOC;
        }
        precompute_scoreboard(args->prog, args->n_instrs, sb_owned);
        sb = sb_owned;
    }

    ExecCtxC ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.args = args;
    ctx.sb = sb;
    ctx.end_pc = args->base_pc + (uint64_t)args->n_instrs * 16ULL;
    ctx.smem = args->smem_data;
    ctx.smem_size = args->smem_size;
    ctx.smem_transactions = args->stats->smem_transactions;
    ctx.smem_bank_conflicts = args->stats->smem_bank_conflicts;
    ctx.smem_max_way = args->stats->smem_max_way;
    ctx.stats = args->stats;
    ctx.err_buf = args->err_buf;
    ctx.err_buf_len = args->err_buf_len;

    int rc = run_single_cta(&ctx, warps, n_warps, args->cx, args->cy, args->cz);

    args->stats->smem_transactions   = ctx.smem_transactions;
    args->stats->smem_bank_conflicts = ctx.smem_bank_conflicts;
    args->stats->smem_max_way        = ctx.smem_max_way;

    free(sb_owned);
    free(warps);
    return rc;
}

int emu_run_grid(const RunArgsC *args) {
    uint32_t total_threads = args->bx * args->by * args->bz;
    uint32_t n_warps = (total_threads + LANES - 1u) / LANES;

    WarpC *warps = (WarpC *)malloc((size_t)n_warps * sizeof(WarpC));
    uint8_t *smem_buf = (uint8_t *)malloc((size_t)args->smem_size);
    if (!warps || !smem_buf) {
        free(warps);
        free(smem_buf);
        return TRAP_ALLOC;
    }

    SbInfoC *sb_owned = NULL;
    const SbInfoC *sb = (const SbInfoC *)args->sb_precomp;
    if (args->check_scoreboard && !sb && args->n_instrs > 0u) {
        sb_owned = (SbInfoC *)malloc((size_t)args->n_instrs * sizeof(SbInfoC));
        if (!sb_owned) {
            free(warps);
            free(smem_buf);
            return TRAP_ALLOC;
        }
        precompute_scoreboard(args->prog, args->n_instrs, sb_owned);
        sb = sb_owned;
    }

    uint32_t gx = args->cx, gy = args->cy, gz = args->cz;
    EmuStatsC total;
    memset(&total, 0, sizeof(total));
    int rc = TRAP_OK;
    uint32_t last_gmem = 0u;

    for (uint32_t cz = 0u; cz < gz && rc == TRAP_OK; cz++) {
        for (uint32_t cy = 0u; cy < gy && rc == TRAP_OK; cy++) {
            for (uint32_t cx = 0u; cx < gx && rc == TRAP_OK; cx++) {
                memset(smem_buf, 0, (size_t)args->smem_size);
                EmuStatsC st;
                memset(&st, 0, sizeof(st));

                ExecCtxC ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.args = args;
                ctx.sb = sb;
                ctx.end_pc = args->base_pc + (uint64_t)args->n_instrs * 16ULL;
                ctx.smem = smem_buf;
                ctx.smem_size = args->smem_size;
                ctx.last_gmem_idx = last_gmem;
                ctx.stats = &st;
                ctx.err_buf = args->err_buf;
                ctx.err_buf_len = args->err_buf_len;

                rc = run_single_cta(&ctx, warps, n_warps, cx, cy, cz);
                last_gmem = ctx.last_gmem_idx;
                if (rc == TRAP_OK) {
                    total.instructions_executed += st.instructions_executed;
                    total.warp_steps            += st.warp_steps;
                    total.smem_transactions     += ctx.smem_transactions;
                    total.smem_bank_conflicts   += ctx.smem_bank_conflicts;
                    if (ctx.smem_max_way > total.smem_max_way) {
                        total.smem_max_way = ctx.smem_max_way;
                    }
                    total.global_loads          += st.global_loads;
                    total.global_stores         += st.global_stores;
                    total.hmma_steps            += st.hmma_steps;
                    total.bar_syncs             += st.bar_syncs;
                }
            }
        }
    }

    *args->stats = total;
    free(sb_owned);
    free(smem_buf);
    free(warps);
    return rc;
}
