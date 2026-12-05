# Volta `SM70` 128-Bit Instruction & Control-Word Reference

Every Volta `SM70` (`GV100`) machine instruction is a fixed-width **128-bit (16-byte) little-endian**
pair of 64-bit words `(lo, hi)`:

- **`lo` (`bits 0..63`):** opcode (`lo[11:0]`), predicate guard (`lo[15:12]`), destination
  register `D` (`lo[23:16]`), source register `A` (`lo[31:24]`), source register `B` / 32-bit
  immediate / constant offset / branch target (`lo[63:32]`).
- **`hi` (`bits 64..127`):** source register `C` (`hi[7:0]`), modifier / sub-opcode / predicate
  fields (`hi[40:8]`), and the **23-bit warp-scheduler control word** in **`hi[63:41]`**
  (instruction bits **`105..127`**).

---

## Predicate Guard Encoding (`lo[15:12]`)

| Encoding (`lo[15:12]`) | NASM Constant (`sass_sm70.inc`) | Text Syntax (`sass.py`) | Meaning |
|---:|---|---|---|
| `0..6` | `PRED_P0` .. `PRED_P6` | `@P0` .. `@P6` | Execute when `Pn == 1` |
| `7` | `PRED_PT` | *(omitted)* | Unconditional execution (`@PT`) |
| `8..14` | `PRED_NP0` .. `PRED_NP6` | `@!P0` .. `@!P6` | Execute when `Pn == 0` |
| `15` | — | `@!PT` | Never execute (predicated-off no-op) |

Unguarded instructions (`NOP`, `BAR.SYNC`, `BAR.SYNC.DEFER_BLOCKING`, `WARPSYNC`) fix
`lo[15:12] = 0x7` (`PRED_PT`); attempting to predicate them is rejected by `codec.py`.

---

## 23-Bit Scheduling Control Word (`hi[63:41]` / Bits `105..127`)

```text
hi bit:   63 62 | 61 60 59 58 | 57 56 55 54 53 52 | 51 50 49 | 48 47 46 |   45   | 44 43 42 41
128-bit: 127..126| 125 .. 122 |    121 .. 116     | 115..113 | 112..110 |  109   |  108 .. 105
          +-----+-------------+-------------------+----------+----------+--------+-------------+
          |  0  |  reuse[3:0] |    wait_mask[5:0] | rd[2:0]  | wr[2:0]  | no_yld | stall[3:0]  |
          +-----+-------------+-------------------+----------+----------+--------+-------------+
```

| Field | `hi` Bits | 128-bit Bits | Width | Values | Hardware Meaning |
|---|---|---|---:|---|---|
| `stall` | `hi[44:41]` | `108..105` | 4 | `0..15` | Minimum warp issue delay in cycles before next instruction |
| `no_yield` | `hi[45]` | `109` | 1 | `0` or `1` | **`1` = no-yield** (keep warp selected); **`0` = yield hint** (allow scheduler switch) |
| `wr` | `hi[48:46]` | `112..110` | 3 | `0..5`, `7` | Write scoreboard barrier set by variable-latency producer (`6` reserved; `7` = none) |
| `rd` | `hi[51:49]` | `115..113` | 3 | `0..5`, `7` | Read scoreboard barrier set by async consumer (`LDG`/`LDS`/`STG`/`STS`; `6` reserved; `7` = none) |
| `wait` | `hi[57:52]` | `121..116` | 6 | `0x00..0x3f` | Bitmask of scoreboards to drain before issue (`bit i` waits on `Bi`) |
| `reuse` | `hi[61:58]` | `125..122` | 4 | `0x0..0xf` | Operand collector reuse hints: bit `58` = A (`CTRL_REUSE_A`), bit `59` = B (`CTRL_REUSE_B`), bit `60` = C (`Q22_REUSE_C`), bit `61` = D |
| *(unused)* | `hi[63:62]` | `127..126` | 2 | `0` | Must remain zero |

---

## Polarity Note: NASM `SASS_CTRL` vs `toolchain/sass.py` Text Syntax

Pay close attention to the **inverted polarity** of bit `45` (`bit 109`) between the raw hardware
bit used by NASM macros and the human-oriented `yield=` keyword in `toolchain/sass.py`:

- **NASM (`engine/kernels/sass_sm70.inc`):**
  ```nasm
  %define SASS_CTRL(st, yld, wr, rd, wt) \
      ((((st) & 15) << 41) | (((yld) & 1) << 45) | (((wr) & 7) << 46) | \
       (((rd) & 7) << 49) | (((wt) & 63) << 52))
  ```
  Here the second parameter `yld` is the **raw hardware `no_yield` bit**:
  - `CTRL_ALU(st)` = `SASS_CTRL(st, 1, 7, 7, 0)` -> bit `45 = 1` (**no yield**)
  - `CTRL_YLD(st)` = `SASS_CTRL(st, 0, 7, 7, 0)` -> bit `45 = 0` (**yield hint**)
  - `CTRL_WAIT(wt, st)` = `SASS_CTRL(st, 1, 7, 7, wt)` -> bit `45 = 1`
  - `CTRL_WAIT_YLD(wt, st)` = `SASS_CTRL(st, 0, 7, 7, wt)` -> bit `45 = 0`
  - `CTRL_WR(bar, st)`, `CTRL_WR_WAIT(bar, wt, st)`, `CTRL_RD(bar, st)`, `CTRL_RD_WAIT(bar, wt, st)`,
    `CTRL_WR_RD_WAIT(w, r, wt, st)` -> bit `45 = 1`
  - Operand reuse flags OR'd directly into `hi`: `CTRL_REUSE_A = (1 << 58)`,
    `CTRL_REUSE_B = (1 << 59)`, `CTRL_REUSE_AB = (3 << 58)`, `Q22_REUSE_C = (1 << 60)`.

- **Standalone Toolchain (`toolchain/codec.py` `Control` class):**
  ```python
  word = (stall << 105 | (1 - yield_hint) << 109 | wr << 110 |
          rd << 113 | wait << 116 | reuse << 122)
  ```
  Here `yield=1` means **"request yield"** (hardware bit `109 = 0`), and omitting `yield`
  defaults to `yield=0` (hardware bit `109 = 1`, no-yield).

| Intent | Hardware `hi[45]` | NASM Macro | `toolchain/sass.py` Text |
|---|---:|---|---|
| 4-cycle ALU stall, no yield | `1` | `CTRL_ALU(4)` | `stall=4` |
| 12-cycle stall with yield (required for `12..15`) | `0` | `CTRL_YLD(12)` | `stall=12 yield=1` |
| Set write barrier `B0`, stall 4 | `1` | `CTRL_WR(0, 4)` | `stall=4 wr=0` |
| Wait `B0` + `B1` (`0x3`), set `rd=2`, stall 4 | `1` | `CTRL_RD_WAIT(2, 3, 4)` | `stall=4 rd=2 wait=0x3` |
| Reuse operands A and B | `1` | `CTRL_ALU(2) \| CTRL_REUSE_AB` | `stall=2 reuse=0x3` |

---

## Legal vs Forbidden Stall/Yield Matrix on Volta `SM70`

| `stall` Value | `hi[45] == 1` (`CTRL_ALU` / `yield=0`) | `hi[45] == 0` (`CTRL_YLD` / `yield=1`) |
|---|---|---|
| `0` | Legal *(rare; usually paired with yield or NOP padding)* | Legal (`CTRL_YLD(0)` in `S_END_KERNEL` padding) |
| `1..11` | Legal *(default for ALU / pipe pacing)* | Legal *(hints warp switch)* |
| `12..15` | **FORBIDDEN** (`stall-yield` error in `hazards.py` & `audit_sass_sm70.py`) | **Legal** (`CTRL_YLD(12)` required for 12c predicate stalls) |

*Contrast with Blackwell (`SM120`) OPEX tables:* whereas Blackwell couples stall and yield
through a dedicated OPEX lookup table with multi-mode wait encodings, Volta `SM70` uses a direct
orthogonal bit-field layout in `hi[63:41]` with the single forbidden region
`(stall >= 12 && hi[45] == 1)` and reserved barrier index `6`.
