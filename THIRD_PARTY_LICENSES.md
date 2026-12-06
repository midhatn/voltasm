# Third-Party Licenses

`voltasm` is licensed under the MIT License (`Copyright (c) 2026 Midhat Nashar`, see [`LICENSE`](LICENSE)) and incorporates portions of the following MIT-licensed upstream software. See [`NOTICE`](NOTICE) for the exact file-by-file provenance list.

---

## alesha-pro/llm.asm

- **Source:** https://github.com/alesha-pro/llm.asm (base commit `cb3d23c`)
- **Files:** `engine/runtime/{constants.inc,isa.inc,math.asm,pretok.asm,sse2_compat.inc,syscalls.asm,tokenizer.asm,unicode.inc}` and the initial Linux-static GGUF tokenizer, NVRM driver skeleton, and multi-arch SASS toolchain scaffolding listed in [`NOTICE`](NOTICE).

```text
MIT License

Copyright (c) 2026 Alexey Fateev (alesha-pro)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Architectural References & Hardware Header Notices

The following upstream repositories informed clean-room Python implementations and
hardware bitfield verification in `toolchain/emu_sm70.py`, `toolchain/qmd_ampere.py`,
`tools/sandbox_guard.py`, and [`docs/AMPERE_SM80_SM86_PORTING.md`](docs/AMPERE_SM80_SM86_PORTING.md).
No Apache-2.0 source code is copied or vendored into `voltasm`; `voltasm` remains
licensed solely under the MIT License (`Copyright (c) 2026 Midhat Nashar`, see [`LICENSE`](LICENSE)).

- **`MisaZhu/ewokos` (`c409974`, Apache-2.0), `MisaZhu/ewokos.hardwares` (`3af01f1`, `nv_emu.c` MIT License / repository Apache-2.0), and `MisaZhu/ewokos.projects` (`10ad462`, Apache-2.0):**
  - Clean-room architectural design inspiration for the independent-decoder Volta `SM70` warp emulator (`toolchain/emu_sm70.py`), Ampere QMD v3.00 / PTIMER profiling workflows (`toolchain/qmd_ampere.py`), and Linux-native `pidfd`/circuit-breaker/Landlock worker containment (`tools/sandbox_guard.py`). Zero upstream source files are vendored.
- **`NVIDIA/open-gpu-doc` (MIT License, `Copyright (c) 2016-2020 NVIDIA CORPORATION`):**
  - Public hardware class and QMD bitfield specifications (`clc3c0qmd.h`, `clc7c0qmd.h`, `clc7c0.h`) used to cross-verify `NVC3C0_QMDV02_02` and `NVC7C0_QMDV03_00` field layouts in `toolchain/qmd_ampere.py`.
- **`OE4T/linux-nvgpu` (MIT License, `Copyright (c) 2019-2023, NVIDIA CORPORATION`):**
  - Public hardware exception enum definitions (`drivers/gpu/nvgpu/include/nvgpu/hw/ga10b/hw_gr_ga10b.h`) used to cross-verify `HWW_WARP_ESR` (`warp_esr[15:0]`) exception codes in `toolchain/qmd_ampere.py`.
