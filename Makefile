# voltasm - Pure x86-64 NASM + Hand-Assembled NVIDIA Volta (SM70 / GV100) SASS Engine
# Zero C/C++. Zero libc. Zero libcuda.so. Zero cuBLAS. Zero NCCL. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
PYTHON    := python3
BUILD     := build
NASMFLAGS := -Werror -f elf64 -Iengine/driver -Iengine/runtime -Iengine/kernels -Iengine/qwen38 $(EXTRA_NASMFLAGS)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

KERNEL_SRCS := \
	engine/kernels/kernels_all_q38.asm \
	engine/kernels/sass_sm70.inc \
	engine/kernels/hmma_64x64_sm70.inc \
	engine/kernels/kernels_dequant_sm70.asm \
	engine/kernels/kernels_gemm_f16_sm70.asm \
	engine/kernels/kernels_gemm_f16_128x128_4w_sm70.asm \
	engine/kernels/kernels_qwen38_sm70.asm \
	engine/kernels/kernels_nvlink_q38_sm70.asm \
	engine/kernels/kernels_gdn_nvlink_sm70.asm \
	engine/kernels/kernels_dflash2_sm70.asm \
	engine/kernels/kernels_nongemm_fused_sm70.asm \
	engine/kernels/kernels_nvlink_overlap_sm70.asm \
	engine/kernels/kernels_gemm_256x128_soa16_sm70.asm \
	engine/kernels/kernels_decode_hmma_sm70.asm \
	engine/kernels/kernels_gemm_256x128_h884_sm70.asm \
	engine/kernels/kernels_gdn_f16_sm70.asm \
	engine/kernels/kernels_decode_rd32_sm70.asm \
	engine/kernels/kernels_gdn_decode_fused_sm70.asm \
	engine/kernels/kernels_diamond_vfp6_sm70.asm \
	engine/kernels/kernels_diamond_fast_sm70.asm \
	engine/kernels/kernels_spec_decode_ext_sm70.asm \
	engine/kernels/kernels_vision_sm70.asm \
	engine/kernels/kernels_batched_decode_sm70.asm \
	engine/kernels/kernels_loop_adapter_sm70.asm \
	engine/kernels/kernels_v100_ext_sm70.asm \
	engine/kernels/kernels_df2_retrieve_sm70.asm \
	engine/kernels/kernels_fa2_q8_prefill_sm70.asm \
	engine/kernels/kernels_fa_verify_hmma_q8_sm70.asm \
	engine/kernels/kernels_fa2_fp4_prefill_sm70.asm \
	engine/kernels/kernels_fa_verify_hmma_fp4_sm70.asm \
	engine/kernels/kernels_df2_swa_hmma_sm70.asm \
	engine/kernels/kernels_b1_fused_sm70.asm \
	engine/kernels/kernels_bn16_fused_sm70.asm \
	engine/kernels/kernels_attn_multislot_sm70.asm \
	engine/kernels/kernels_dlsa_sm70.asm \
	engine/kernels/kernels_df2_multislot_sm70.asm \
	engine/kernels/kernels_kv_k8v4_sm70.asm \
	engine/kernels/kernels_diamond_v3_sm70.asm \
	engine/kernels/kernels_lmhead_1bit_sm70.asm \
	engine/kernels/kernels_diamond_v3_fast_sm70.asm \
	engine/kernels/kernels_diamond_v3_decode_sm70.asm \
	engine/kernels/kernels_tp1_sm70.asm

COMMON_OBJS := \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_all_q38.o \
	$(BUILD)/gguf_qwen38.o \
	$(BUILD)/gguf_dflash2.o \
	$(BUILD)/safetensors_vfp6.o \
	$(BUILD)/tokenizer_gguf.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all prof examples verify-static test test-core emu-ci audit-cpu audit hygiene clean help

all: voltasm

prof: $(BUILD)/voltasm-prof

examples: $(BUILD)/test_hello $(BUILD)/test_nvlink

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: engine/driver/nvrm.asm engine/driver/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_all_q38.o: $(KERNEL_SRCS) | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_qwen38.o: engine/qwen38/gguf_qwen38.asm engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_dflash2.o: engine/qwen38/gguf_dflash2.asm engine/qwen38/df2_safetensors.inc engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/safetensors_vfp6.o: engine/qwen38/safetensors_vfp6.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/qwen38_engine.o: engine/qwen38/qwen38_engine.asm engine/qwen38/tp1_engine.inc engine/qwen38/spec_sass_mindgit.inc engine/qwen38/spec_sass_swap.inc engine/qwen38/spec_sass_legal.inc engine/qwen38/spec_sass_mutate.inc engine/qwen38/spec_sass_judge.inc engine/qwen38/spec_sass_evolve.inc engine/qwen38/frspec_special_pin.inc engine/qwen38/spec_ctrl_runtime.inc engine/qwen38/sampler_x86.inc engine/qwen38/ev_tau_runtime.inc engine/qwen38/fast_divmod_x86.inc engine/qwen38/sam_cpu_x86.inc engine/qwen38/dflash2_runtime.inc engine/qwen38/dlsa_runtime.inc engine/qwen38/vision_runtime.inc engine/qwen38/vision_engine.inc engine/qwen38/prefix_cache_x86.inc engine/qwen38/urc_df2_ring.inc engine/qwen38/serve_async_ttft.inc engine/qwen38/hgca_avx2.inc engine/qwen38/parallel_batch_runtime.inc engine/qwen38/serving_safety.inc engine/qwen38/serve_scale_runtime.inc engine/qwen38/joint_spec_runtime.inc engine/runtime/loop_runtime.inc engine/qwen38/loop_engine.inc engine/driver/async_ce_nvrm.inc engine/driver/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/qwen38_engine_prof.o: engine/qwen38/qwen38_engine.asm engine/qwen38/tp1_engine.inc engine/qwen38/spec_sass_mindgit.inc engine/qwen38/spec_sass_swap.inc engine/qwen38/spec_sass_legal.inc engine/qwen38/spec_sass_mutate.inc engine/qwen38/spec_sass_judge.inc engine/qwen38/spec_sass_evolve.inc engine/qwen38/frspec_special_pin.inc engine/qwen38/spec_ctrl_runtime.inc engine/qwen38/sampler_x86.inc engine/qwen38/ev_tau_runtime.inc engine/qwen38/fast_divmod_x86.inc engine/qwen38/sam_cpu_x86.inc engine/qwen38/dflash2_runtime.inc engine/qwen38/dlsa_runtime.inc engine/qwen38/vision_runtime.inc engine/qwen38/vision_engine.inc engine/qwen38/prefix_cache_x86.inc engine/qwen38/urc_df2_ring.inc engine/qwen38/serve_async_ttft.inc engine/qwen38/hgca_avx2.inc engine/qwen38/parallel_batch_runtime.inc engine/qwen38/serving_safety.inc engine/qwen38/serve_scale_runtime.inc engine/qwen38/joint_spec_runtime.inc engine/runtime/loop_runtime.inc engine/qwen38/loop_engine.inc engine/driver/async_ce_nvrm.inc engine/driver/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -DPROFILE_QMD -o $@ $<

$(BUILD)/main.o: engine/qwen38/main.asm engine/qwen38/hf_tokenizer.inc engine/qwen38/http_openai.inc engine/qwen38/serve_runtime.inc engine/qwen38/serve_concurrent.inc engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main_prof.o: engine/qwen38/main.asm engine/qwen38/hf_tokenizer.inc engine/qwen38/http_openai.inc engine/qwen38/serve_runtime.inc engine/qwen38/serve_concurrent.inc engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -DPROFILE_QMD -o $@ $<

$(BUILD)/tokenizer_gguf.o: engine/runtime/tokenizer_gguf.asm engine/runtime/pretokenizer.inc engine/runtime/unicode_categories.inc engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: engine/runtime/syscalls.asm engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: engine/runtime/tokenizer.asm engine/runtime/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: engine/runtime/pretok.asm engine/runtime/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: engine/runtime/math.asm engine/runtime/isa.inc engine/runtime/sse2_compat.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

voltasm: $(COMMON_OBJS) $(BUILD)/qwen38_engine.o $(BUILD)/main.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

$(BUILD)/voltasm-prof: $(COMMON_OBJS) $(BUILD)/qwen38_engine_prof.o $(BUILD)/main_prof.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

$(BUILD)/test_hello.o: examples/test_hello.asm engine/driver/nvrm_consts.inc engine/kernels/sass_sm70.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello: $(BUILD)/nvrm.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

$(BUILD)/test_nvlink.o: examples/test_nvlink.asm engine/driver/nvrm_consts.inc engine/kernels/sass_sm70.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_nvlink: $(BUILD)/nvrm.o $(BUILD)/test_nvlink.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

verify-static: voltasm $(BUILD)/voltasm-prof $(BUILD)/test_hello $(BUILD)/test_nvlink
	bash tests/verify_static_elf.sh $^
	./voltasm --help | grep -q '^Usage: voltasm '
	./$(BUILD)/voltasm-prof --help | grep -q '^Usage: voltasm '

EMU_CI_TESTS := \
	tests/test_emu_sm70.py \
	tests/test_emu_mufu_sm70.py \
	tests/test_qmd_ampere.py \
	tests/test_sandbox_guard.py \
	tests/test_sampler_x86.py \
	tests/test_v100_ext_upgrades.py \
	tests/test_kv_value_centering.py \
	tests/test_flash_decode_q8_2cta.py \
	tests/test_fa_verify_hmma_q8.py \
	tests/test_serving_coalesce.py \
	tests/test_df2_retrieve.py \
	tests/test_df2_swa_hmma.py \
	tests/test_joint_spec_runtime.py \
	tests/test_ev_tau.py \
	tests/test_ops_qa_gate.py \
	tests/test_serve_concurrent.py \
	tests/test_serve_slots_sampled.py \
	tests/test_fa2_q8_prefill.py \
	tests/test_fa2_fp4_prefill.py \
	tests/test_fa_verify_hmma_fp4.py \
	tests/test_df2_qmd_prune.py \
	tests/test_b1_barrier_qmd_trim.py \
	tests/test_bn16_fused.py \
	tests/test_gdn_multislot_sm70.py \
	tests/test_attn_multislot_sm70.py \
	tests/test_nvlink_watchdog.py \
	tests/test_dlsa_sm70.py \
	tests/test_dlsa_host_runtime.py \
	tests/test_diamond_v2_i8g64.py \
	tests/test_diamond_v3_i3g128_sm70.py \
	tests/test_gdn_fp32_decay.py \
	tests/test_prefill_lmhead_skip.py \
	tests/test_df2_multislot_draft_sm70.py \
	tests/test_kv_k8v4_sm70.py \
	tests/test_lmhead_1bit_sm70.py \
	tests/test_diamond_v3_fast_sm70.py \
	tests/test_diamond_v3_decode_sm70.py \
	tests/test_tp1_single_card_sm70.py \
	tests/test_dflash2_host_trim.py

# Auto-discover all non-emu-ci tests so CORE_TESTS + EMU_CI_TESTS partitions tests/test_*.py with 0 duplicates.
CORE_TESTS := $(sort $(filter-out $(EMU_CI_TESTS),$(wildcard tests/test_*.py)))

test-core: $(BUILD)/kernels_all_q38.o voltasm | $(BUILD)
	PYTHONPATH=toolchain:tools $(PYTHON) -B -m unittest -v $(CORE_TESTS)
	$(PYTHON) -B toolchain/sass.py asm --arch SM86 examples/hello.sass -o $(BUILD)/hello_sm86.bin
	$(PYTHON) -B toolchain/sass.py dis --arch SM86 $(BUILD)/hello_sm86.bin > $(BUILD)/hello_sm86.dis.sass
	$(PYTHON) -B toolchain/sass.py verify --arch SM86 $(BUILD)/hello_sm86.bin
	$(PYTHON) -B toolchain/sass.py asm --arch SM70 examples/nvlink_add1_sm70.sass -o $(BUILD)/nvlink_add1_sm70.bin
	$(PYTHON) -B toolchain/sass.py dis --arch SM70 $(BUILD)/nvlink_add1_sm70.bin > $(BUILD)/nvlink_add1_sm70.dis.sass
	$(PYTHON) -B toolchain/sass.py verify --arch SM70 $(BUILD)/nvlink_add1_sm70.bin
	$(PYTHON) -B toolchain/sass.py asm --arch SM70 examples/hmma_884_sm70.sass -o $(BUILD)/hmma_884_sm70.bin
	$(PYTHON) -B toolchain/sass.py dis --arch SM70 $(BUILD)/hmma_884_sm70.bin > $(BUILD)/hmma_884_sm70.dis.sass
	$(PYTHON) -B toolchain/sass.py verify --arch SM70 $(BUILD)/hmma_884_sm70.bin
	$(PYTHON) -B tests/check_provenance.py $(BUILD)/kernels_all_q38.o

emu-ci: $(BUILD)/kernels_all_q38.o
	PYTHONPATH=toolchain:tools $(PYTHON) -B -W error -m unittest -v $(EMU_CI_TESTS)

test: test-core emu-ci

audit-cpu: $(BUILD)/kernels_all_q38.o voltasm
	$(PYTHON) -B toolchain/sass.py verify --arch SM70 $(BUILD)/kernels_all_q38.o
	$(PYTHON) -B toolchain/audit_sass_sm70.py --disasm builtin $(BUILD)/kernels_all_q38.o voltasm
	$(PYTHON) -B toolchain/check_raw_sm70.py --disasm builtin $(BUILD)/kernels_all_q38.o

audit: $(BUILD)/kernels_all_q38.o voltasm
	@NV="$$($(PYTHON) -B -c 'import sys; sys.path.insert(0, "toolchain"); import audit_sass_sm70 as a; print(a.resolve_nvdisasm(sys.argv[1] or None) or "")' "$(NVDISASM)")"; \
	if [ -z "$$NV" ]; then \
		echo "audit: FAIL: CUDA 12.x nvdisasm not found (set NVDISASM=/path/to/cuda-12.x/bin/nvdisasm)" >&2; \
		exit 2; \
	fi; \
	$(PYTHON) -B toolchain/sass.py verify --arch SM70 --nvdisasm "$$NV" $(BUILD)/kernels_all_q38.o && \
	$(PYTHON) -B toolchain/audit_sass_sm70.py --disasm nvdisasm --nvdisasm "$$NV" $(BUILD)/kernels_all_q38.o voltasm && \
	$(PYTHON) -B toolchain/check_raw_sm70.py --disasm nvdisasm --nvdisasm "$$NV" $(BUILD)/kernels_all_q38.o

hygiene:
	$(PYTHON) -B tests/check_hygiene.py

clean:
	rm -rf $(BUILD) voltasm

help:
	@echo "voltasm build & verification targets:"
	@echo "  make all           Build static release ELF (./voltasm)"
	@echo "  make prof          Build QMDv02_02 hardware profiler ELF (build/voltasm-prof)"
	@echo "  make examples      Build bare-metal NVRM/NVLink smoke ELFs (test_hello, test_nvlink)"
	@echo "  make verify-static Assert 0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped static ELFs & --help"
	@echo "  make test          Run full disjoint suite (test-core + emu-ci, zero duplicate runs)"
	@echo "  make test-core     Run non-emu-ci unit/runtime/auditor tests, .sass examples & provenance"
	@echo "  make emu-ci        Zero-GPU SM70 SASS emulator, Ampere QMD v3.0, sandbox, sampler & upgrade tests (-W error)"
	@echo "  make audit-cpu     Zero-CUDA 129,280-slot SM70 round-trip + all 3 CFG hazard auditors"
	@echo "  make audit         CUDA 12.x nvdisasm independent differential oracle audit (fail-closed)"
	@echo "  make hygiene       Verify LICENSE/NOTICE, zero leaked paths/IPs, valid doc links"
	@echo "  make clean         Remove build/ directory and ./voltasm"
