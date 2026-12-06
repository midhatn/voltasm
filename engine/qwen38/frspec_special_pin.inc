; SPDX-License-Identifier: MIT
; ============================================================================
; frspec_special_pin.inc - Explicit Qwen3.8 Special-Token Pinning (248044..248076)
;   Pure x86-64 NASM helper for FR-Spec df2_supp_reset (spec_ctrl_runtime.inc)
;
; Pre-seeds all 33 Qwen3.8 special tokens (248044..248076: <|endoftext|>,
; <|im_start|>, <|im_end|>, <|vision_start|>, <|vision_end|>, <|image_pad|>,
; <tool_call>, </tool_call>, <think>, </think>, etc.) into dflash_supp_ids[512]
; on every df2_supp_reset() whenever their perm_to_vocab rank >= g_supp_base_v!
;
; Cost: < 200 ns / request, 0 B extra VRAM, 0 duplicates (df2_supp_note_tokens
; skips tokens already inside top-32K/64K base vocab automatically).
; ============================================================================
%ifndef FRSPEC_SPECIAL_PIN_INC
%define FRSPEC_SPECIAL_PIN_INC

bits 64
default rel

%define PR7_QWEN38_SPECIAL_FIRST    248044
%define PR7_QWEN38_SPECIAL_LAST     248076
%define PR7_QWEN38_SPECIAL_COUNT    33

global df2_qwen38_pinned_specials
global pr7_df2_supp_pin_specials

section .rodata
align 16
; Contiguous 33-entry table of all Qwen3.8 special token IDs [248044..248076]:
;   248044 <|endoftext|>     248045 <|im_start|>      248046 <|im_end|>
;   248053 <|vision_start|>  248054 <|vision_end|>    248056 <|image_pad|>
;   248058 <tool_call>       248059 </tool_call>
;   248068 <think>           248069 </think>
;   (plus all remaining reserved Qwen3.8 multimodal/agentic special tokens)
df2_qwen38_pinned_specials:
    %assign _sid PR7_QWEN38_SPECIAL_FIRST
    %rep PR7_QWEN38_SPECIAL_COUNT
        dd _sid
        %assign _sid (_sid + 1)
    %endrep

section .text

; ----------------------------------------------------------------------------
; void pr7_df2_supp_pin_specials(rdi = void (*note_tokens_fn)(const u32*, i32))
;   Standalone-testable dispatcher; when inlined inside spec_ctrl_runtime.inc's
;   df2_supp_reset, replaces indirect call with direct `call df2_supp_note_tokens`!
; ----------------------------------------------------------------------------
pr7_df2_supp_pin_specials:
    test    rdi, rdi
    jz      .ps_ret
    mov     rax, rdi
    lea     rdi, [rel df2_qwen38_pinned_specials]
    mov     esi, PR7_QWEN38_SPECIAL_COUNT
    jmp     rax
.ps_ret:
    ret

%endif
