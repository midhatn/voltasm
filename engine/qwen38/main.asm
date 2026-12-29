; ============================================================================
; main.asm - CLI Driver for Pure-NASM + Volta SM70 SASS Qwen3.8-27B --tp 2
;
; Usage:
;   voltasm [-m] <model.gguf|diamond_dir> [-p "prompt"] [-n gen_toks] [--image path.ppm]
;           [--dflash2 df2.gguf|dir] [--raw] [--tokens] [--bench-pp B]
;
; Zero libc. Zero libcuda.so. Static ELF binary built only with nasm + ld.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx, gg_encode_prompt, tok_write_stdout, g_gpu_poisoned, g_nvl_abort_ptrs
%define HAVE_NVL_ABORT_PTRS 1
extern q38_gguf_load, q38_engine_init, q38_engine_reset, q38_forward_batch, g_pf_skip_tail
%define HAVE_PF_SKIP_TAIL 1
extern df2_gguf_load, df2_mode, q38_df2_ingest_tap_slice, q38_df2_begin_decode
extern q38_df2_step, q38_df2_commit_meta, q38_df2_flush
extern g_df2_steps, g_df2_acc_total, g_df2_draft_ns, g_df2_verify_ns
extern st_vfp6_load_dir, g_vfp6_i8g64_v2, g_vfp6_meta_err, g_vfp6_v3
extern g_vfp6_dir, g_tok_gguf_path, g_prompt_ids_str
%define SCFG_TEMPERATURE        0
%define SCFG_TOP_P              4
%define SCFG_TOP_K              8
%define SCFG_PRESENCE_PENALTY   12
%define SCFG_SEED               16
%define SCFG_FLAGS              24
extern g_kv_q8, g_kv_fp16_force, g_max_seq, g_rope_fp64, g_kv_fp16_valid_end
extern g_kv_fp16q, g_kv_fp4_nope, g_kv_k8v4, g_bench_pr7, q38_run_bench_pr7
extern g_no_b1_qmd_trim
extern g_tp1_mode, g_n_ranks, g_gpu_index
extern g_check_hw_enabled, g_check_hw_sec, g_check_hw_gb, g_check_hw_gb_explicit, hw_sdc_run_cli
extern g_nvl_vault_slots, g_nvl_vault_full, g_bench_nvl_vault, q38_run_bench_nvlink_vault
extern g_spec_swap_enabled, g_bench_spec_swap, q38_run_bench_spec_swap
extern g_spec_sass_enabled, g_spec_sass_bench, g_spec_sass_tune_path, g_spec_sass_fault_step
extern g_spec_sass_min_gain_bps, g_spec_sass_duty_pct, g_spec_sass_strict_sse
extern g_ssj_enabled, g_ssj_rate, g_sse_last_vault_slot
extern sse_start, sse_stop, sse_tune_offline, sse_live_step_hook, sse_live_probe_after_step
extern sse_run_bench_spec_sass, mg_vault_get_slot
extern g_kv_v_center_path, g_no_kv_v_center, g_kv_v_center_hash
extern g_dlsa_enabled, g_dlsa_router_path, g_dlsa_min_seq
extern g_dlsa_key_int8, g_dlsa_sal_scale_bits, g_dlsa_hash
extern g_sampling_active, g_sampler_cfg, g_req_rng, g_presence_bitset
extern g_cli_temp, g_cli_top_p, g_cli_top_k, g_cli_pres_pen, g_cli_seed, g_cli_has_seed
extern g_df2_last_prob_n_comm, pr7_rng_seed, pr7_presence_reset, pr7_presence_mark
extern g_frspec_m, g_lmh_1bit_kg, g_sam_enabled, g_sam_min_len, g_spec_auto, g_df2_ret_cap
extern g_embed_host, g_embed_host_mode, g_host_reserve_mib, g_pc_evict_only, g_pc_min_tokens
extern meminfo_read_avail_mib, mem_admit_host_mib
extern g_sam_steps, g_sam_acc_total, g_sam_draft_toks, g_plain_steps
extern g_df2_last_verify_b, g_df2_last_mode, g_df2_last_k
extern g_df2_last_draft_ns, g_df2_last_verify_ns
extern q38_sam_init, q38_sam_reset, q38_sam_feed_prompt
extern q38_sam_step_anchor, q38_sam_on_step_done, q38_sam_record_commit
extern g_ev_tau_enabled, g_ev_tau_steps, g_ev_tau_b_sum, g_ev_tau_hist
extern g_vis_mmproj_path, g_vis_dump_emb_path
extern g_vis_max_pixels, g_vis_max_patches
extern g_vis_n_images, g_vis_img_paths, g_vis_img_nm
extern g_vis_rope_delta, g_vis_last_ns, g_vis_last_hits, g_vis_last_patches, g_vis_last_merged
extern q38_vision_prepare_images, q38_vision_encode_all, q38_vision_setup_mrope
extern g_batch_max, g_bench_batch, g_hgca_enabled, g_hgca_threads, g_bench_hgca
extern g_tp_asym_mode, q38_run_bench_batch, q38_run_bench_hgca
extern g_bench_jspec, q38_run_bench_joint_spec
extern g_loop_path, g_loop_t, g_loop_cd_mode, g_loop_omega
extern g_loop_echolock, g_loop_riccati, g_loop_chase, g_bench_loop
extern g_loop_active, q38_loop_reset_seq, q38_loop_reset_seq_empty
extern q38_loop_feed_tokens, q38_loop_clip_prefill_chunk, q38_loop_ensure_compiled_t
extern q38_loop_on_token, q38_loop_print_stats, q38_run_bench_loop
%ifdef PROFILE_QMD
extern q38_print_profile
%endif
extern sys_clock_ns, sys_exit_group
extern sys_write_str, sys_print_u64
extern str_eq, str_len, parse_u64, write_f64_2dp, sys_munmap
%ifdef DUMP_DF2_TAPS
extern g_tap_dump_va, sys_openat_wr, sys_write_all, sys_close
%endif
%ifdef DUMP_GDN_STATE
extern q38_dump_gdn_state
%endif

section .rodata
m_usage:    db "Usage: voltasm [-m] <model.gguf|diamond_dir> [--single-card] [--gpu N] [--nvlink-vault [1..64]] [--nvlink-vault-full] [--bench-nvlink-vault] [--spec-swap] [--bench-spec-swap] [--spec-sass] [--spec-sass-tune out.spatch] [--spec-sass-fault-step N] [--spec-sass-judge-rate K] [--spec-sass-min-gain BPS] [--spec-sass-duty PCT] [--spec-sass-strict-sse] [--bench-spec-sass] [-p prompt] [-n N] [--temp F] [--top-p F] [--top-k N] [--presence-penalty F] [--seed N] [--serve [host:port]] [--serve-slots 1..4] [--prefix-cache [MiB]] [--pc-evict-only] [--pc-min-tokens N] [--host-reserve-mib N] [--batch-max N] [--hgca] [--hgca-threads N] [--tp-asym auto|off] [--loop-adapter path.dloop|dir] [--loop-t 1..4] [--loop-cd off|hidden|logits] [--loop-omega F] [--loop-echolock on|off] [--loop-riccati on|off] [--loop-chase on|off] [--bench-loop] [--image path.ppm] [--mmproj path.gguf] [--dump-vision-emb path.bin] [--raw] [--tokens] [--dflash2 df2.gguf|dir] [--df2-retrieve [32k|16k|off]] [--kv-q8|--kv-k8v4|--kv-fp16q|--kv-fp4-nope|--kv-fp16] [--kv-v-center path.safetensors|--no-kv-v-center] [--attn-dlsa [path.safetensors]] [--attn-dlsa-min-seq N] [--attn-dlsa-key-fmt fp16|int8] [--dlsa-sal-scale F] [--no-b1-qmd-trim] [--max-seq N] [--rope-fp64] [--embed-host|--no-embed-host] [--frspec 32k|64k|1bit|1bit-512|1bit-1k|off] [--sam] [--spec auto|sam] [--ev-tau|--no-ev-tau] [--api-key secret] [--model-id name] [--prefill-think|--no-prefill-think] [--bench-pp B] [--bench-batch] [--bench-joint-spec [2..4]] [--bench-hgca] [--bench-v100] [--check-hw [sec] | --bench-sdc [sec]] [--check-hw-gb 1..14]", 10, 0
m_fl_help:  db "--help", 0
m_fl_h:     db "-h", 0
m_def_p:    db "The capital of France is", 0
m_fl_m:     db "-m", 0
m_fl_p:     db "-p", 0
m_fl_n:     db "-n", 0
m_fl_raw:   db "--raw", 0
m_fl_toks:  db "--tokens", 0
m_fl_bpp:   db "--bench-pp", 0
m_fl_bit:   db "--bench-iters", 0
m_fl_bwm:   db "--bench-warm", 0
m_fl_df2:   db "--dflash2", 0
m_fl_df2r:  db "--df2-retrieve", 0
m_fl_flat:  db "--df2-flush-at", 0
m_fl_rep:   db "--repeat", 0
m_fl_t2:    db "--turn2", 0
m_fl_draw:  db "--decode-raw", 0
m_fl_dcmp:  db "--decode-compact", 0
m_fl_vfp6:  db "--vfp6", 0
m_fl_tokg:  db "--tokenizer", 0
m_fl_pids:  db "--prompt-ids", 0
m_fl_kvq8:  db "--kv-q8", 0
m_fl_kv16:  db "--kv-fp16", 0
m_fl_mseq:  db "--max-seq", 0
m_fl_rf64:  db "--rope-fp64", 0
m_fl_frsp:  db "--frspec", 0
m_fl_sam:   db "--sam", 0
m_fl_sml:   db "--sam-min-len", 0
m_fl_spec:  db "--spec", 0
m_fl_ehst:  db "--embed-host", 0
m_fl_nehst: db "--no-embed-host", 0
m_fl_pceo:  db "--pc-evict-only", 0
m_fl_pcmt:  db "--pc-min-tokens", 0
m_fl_hres:  db "--host-reserve-mib", 0
m_err_ram_pfx: db "[ERR] Host RAM admission denied for --prefix-cache (requested=", 0
m_err_ram_mi:  db "[ERR] Host RAM admission: failed to read /proc/meminfo", 10, 0
m_err_ram_av:  db " MiB, avail=", 0
m_err_ram_rs:  db " MiB, reserve=", 0
m_err_ram_end: db " MiB)", 10, 0
m_fl_img:   db "--image", 0
m_fl_mmp:   db "--mmproj", 0
m_fl_dve:   db "--dump-vision-emb", 0
m_fl_vmpx:  db "--vision-max-pixels", 0
m_fl_vmpt:  db "--vision-max-patches", 0
m_fl_srv:   db "--serve", 0
m_fl_sslots: db "--serve-slots", 0
m_fl_akey:  db "--api-key", 0
m_fl_mid:   db "--model-id", 0
m_fl_pth:   db "--prefill-think", 0
m_fl_npth:  db "--no-prefill-think", 0
m_fl_ntd:   db "--no-think-dfa", 0
m_fl_ntld:  db "--no-tool-dfa", 0
m_fl_mbmb:  db "--max-body-mb", 0
m_fl_pfx:   db "--prefix-cache", 0
m_fl_bmax:  db "--batch-max", 0
m_fl_bbat:  db "--bench-batch", 0
m_fl_bjsp:  db "--bench-joint-spec", 0
m_err_js_ret: db "[ERR] --bench-joint-spec is incompatible with --df2-retrieve (Phase-1 uses single shared far-KV ring)", 10, 0
m_err_ss_need_srv: db "[ERR] --serve-slots 2..4 requires --serve [host:port]", 10, 0
m_err_ss_need_df2: db "[ERR] --serve-slots 2..4 requires --dflash2 <df2_dir|gguf>", 10, 0
m_err_ss_no_ret:   db "[ERR] --serve-slots 2..4 is incompatible with --df2-retrieve (Phase-1 uses single shared far-KV ring)", 10, 0
m_err_ss_no_loop:  db "[ERR] --serve-slots 2..4 is incompatible with --loop-adapter", 10, 0
m_err_ss_need_q8:  db "[ERR] --serve-slots 2..4 requires default Q8_0_64 KV (incompatible with --kv-fp16 / --kv-fp4-nope)", 10, 0
m_err_ss_no_bjsp:  db "[ERR] --serve-slots 2..4 cannot be combined with --bench-joint-spec", 10, 0
m_fl_hgca:  db "--hgca", 0
m_fl_hthr:  db "--hgca-threads", 0
m_fl_bhgc:  db "--bench-hgca", 0
m_fl_tpa:   db "--tp-asym", 0
m_fl_ladp:  db "--loop-adapter", 0
m_fl_lt:    db "--loop-t", 0
m_fl_lpas:  db "--loop-passes", 0
m_fl_lcd:   db "--loop-cd", 0
m_fl_lomg:  db "--loop-omega", 0
m_fl_lech:  db "--loop-echolock", 0
m_fl_lric:  db "--loop-riccati", 0
m_fl_lchs:  db "--loop-chase", 0
m_fl_blp:   db "--bench-loop", 0
m_fl_temp:  db "--temp", 0
m_fl_topp:  db "--top-p", 0
m_fl_topk:  db "--top-k", 0
m_fl_ppen:  db "--presence-penalty", 0
m_fl_seed:  db "--seed", 0
m_fl_kv16q: db "--kv-fp16q", 0
m_fl_kvfp4: db "--kv-fp4-nope", 0
m_fl_kvk8v4: db "--kv-k8v4", 0
m_err_k8v4_kv:   db "[ERR] --kv-k8v4 is mutually exclusive with --kv-q8, --kv-fp16q, --kv-fp4-nope, and --kv-fp16", 10, 0
m_err_k8v4_loop: db "[ERR] --kv-k8v4 is incompatible with --loop-adapter", 10, 0
m_err_k8v4_ss:   db "[ERR] --kv-k8v4 does not yet support multi-slot serving (--serve-slots >= 2); use single-slot --serve-slots 1", 10, 0
m_err_k8v4_bmax: db "[ERR] --kv-k8v4 does not yet support --batch-max >= 2 (single-stream B=1..8 only)", 10, 0
m_err_k8v4_bbat: db "[ERR] --kv-k8v4 is incompatible with --bench-batch", 10, 0
m_err_k8v4_bjsp: db "[ERR] --kv-k8v4 is incompatible with --bench-joint-spec", 10, 0
m_err_k8v4_hgca: db "[ERR] --kv-k8v4 is incompatible with --hgca / --bench-hgca", 10, 0
m_err_k8v4_ret:  db "[ERR] --kv-k8v4 is incompatible with --df2-retrieve", 10, 0
m_err_k8v4_pfx:  db "[ERR] --kv-k8v4 is incompatible with --prefix-cache (URC kv_mode=3 pending follow-up)", 10, 0
m_fl_kvvc:  db "--kv-v-center", 0
m_fl_nokvvc: db "--no-kv-v-center", 0
m_fl_adlsa: db "--attn-dlsa", 0
m_fl_adlsa_ms: db "--attn-dlsa-min-seq", 0
m_fl_adlsa_kf: db "--attn-dlsa-key-fmt", 0
m_fl_adlsa_ss: db "--dlsa-sal-scale", 0
m_val_dlsa_f16: db "fp16", 0
m_val_dlsa_i8:  db "int8", 0
m_sfx_st:       db ".safetensors", 0
m_err_dlsa_fp16: db "[ERR] --attn-dlsa requires Q8_0_64 KV (--kv-q8); incompatible with --kv-fp16", 10, 0
m_err_dlsa_fp4:  db "[ERR] --attn-dlsa v1 requires Q8_0_64 KV (--kv-q8); --kv-fp4-nope sparse attention is not yet wired", 10, 0
m_err_dlsa_16q:  db "[ERR] --attn-dlsa is incompatible with legacy --kv-fp16q (uses native HMMA.884 Q8_0_64 sparse attention)", 10, 0
m_err_dlsa_loop: db "[ERR] --attn-dlsa is not supported with --loop-adapter", 10, 0
m_err_dlsa_ss:   db "[ERR] --attn-dlsa is not supported with --serve-slots >= 2 (single-stream B=1..8 only)", 10, 0
m_fl_evtau:  db "--ev-tau", 0
m_fl_noevtau: db "--no-ev-tau", 0
m_fl_nob1qt: db "--no-b1-qmd-trim", 0
m_fl_bv100: db "--bench-v100", 0
m_fl_bpr7:  db "--bench-pr7", 0
m_fl_scard: db "--single-card", 0
m_fl_gpu:   db "--gpu", 0
m_fl_chkhw: db "--check-hw", 0
m_fl_bsdc:  db "--bench-sdc", 0
m_fl_chwgb: db "--check-hw-gb", 0
m_err_chw_sec: db "[ERR] --check-hw / --bench-sdc: expected positive integer seconds in 1..86400", 10, 0
m_err_chw_gb:  db "[ERR] --check-hw-gb: expected integer GiB in 1..14", 10, 0
m_err_chw_req: db "[ERR] --check-hw-gb requires --check-hw or --bench-sdc", 10, 0
m_fl_nvlv:  db "--nvlink-vault", 0
m_fl_nvlvf: db "--nvlink-vault-full", 0
m_fl_bnvlv: db "--bench-nvlink-vault", 0
m_fl_sswap: db "--spec-swap", 0
m_fl_bssw:      db "--bench-spec-swap", 0
m_fl_ssass:     db "--spec-sass", 0
m_fl_sstune:    db "--spec-sass-tune", 0
m_fl_ssflt:     db "--spec-sass-fault-step", 0
m_fl_ssjrate:   db "--spec-sass-judge-rate", 0
m_fl_ssgain:    db "--spec-sass-min-gain", 0
m_fl_ssduty:    db "--spec-sass-duty", 0
m_fl_ssstrict:  db "--spec-sass-strict-sse", 0
m_fl_bssass:    db "--bench-spec-sass", 0
m_err_ss_tp1:   db "[ERR] --spec-sass / --spec-sass-tune / --bench-spec-sass require --single-card (TP=1 + NVLink peer GPU 1)", 10, 0
m_err_ss_duty:  db "[ERR] --spec-sass-duty: expected integer percentage in 10..100", 10, 0
m_err_ss_jrate: db "[ERR] --spec-sass-judge-rate: expected integer K >= 1", 10, 0
m_err_nvlv_val:  db "[ERR] --nvlink-vault: expected slot count in 1..64", 10, 0
m_err_nvlvf_req: db "[ERR] --nvlink-vault-full requires --nvlink-vault", 10, 0
m_err_bnvlv_req: db "[ERR] --bench-nvlink-vault requires --nvlink-vault", 10, 0
m_err_gpu_val:   db "[ERR] --gpu: expected integer device index in 0..15", 10, 0
m_err_gpu_need:  db "[ERR] --gpu requires --single-card", 10, 0
m_err_tp1_df2_gguf: db "[ERR] --single-card: GGUF DFlash2 drafters are not supported in TP=1 mode; pass a Diamond safetensors drafter directory or file", 10, 0
m_err_tp1_df2_ret:  db "[ERR] --single-card: --df2-retrieve is not supported yet in TP=1 mode", 10, 0
m_err_tp1_df2_ss:   db "[ERR] --single-card: --dflash2 is incompatible with --spec-sass / --spec-sass-tune / --bench-spec-sass", 10, 0
m_sfx_gguf:         db ".gguf", 0
m_err_tp1_ss:    db "[ERR] --single-card: --serve-slots 2..4 is not supported in TP=1 mode (use solo --serve / --serve-slots 1)", 10, 0
m_err_tp1_bmax:  db "[ERR] --single-card: --batch-max >= 2 is not supported in TP=1 mode", 10, 0
m_err_tp1_loop:  db "[ERR] --single-card: --loop-adapter / --bench-loop are not supported in TP=1 mode", 10, 0
m_err_tp1_bbat:  db "[ERR] --single-card: --bench-batch is not supported in TP=1 mode", 10, 0
m_err_tp1_bjsp:  db "[ERR] --single-card: --bench-joint-spec is not supported in TP=1 mode", 10, 0
m_err_tp1_hgca:  db "[ERR] --single-card: --hgca / --bench-hgca are not supported in TP=1 mode", 10, 0
m_err_tp1_tpa:   db "[ERR] --single-card: --tp-asym is incompatible with single-GPU TP=1 mode", 10, 0
m_err_tp1_vis:   db "[ERR] --single-card: --image / --mmproj / --dump-vision-emb are not supported yet in TP=1 mode", 10, 0
m_err_tp1_dlsa:  db "[ERR] --single-card: --attn-dlsa is not supported yet in TP=1 mode", 10, 0
m_err_tp1_pfx:   db "[ERR] --single-card: --prefix-cache is not supported yet in TP=1 mode", 10, 0
m_err_tp1_gguf:  db "[ERR] --single-card: GGUF checkpoints are not supported yet; pass a Diamond safetensors directory or file", 10, 0
align 4
cli_f32_one: dd 0x3f800000
m_val_on:   db "on", 0
m_val_hid:  db "hidden", 0
m_val_log:  db "logits", 0
m_def_srv:  db "127.0.0.1:8080", 0
m_err_mmov: db "[ERR] Multimodal prompt exceeds --max-seq limit or failed to encode", 10, 0
m_vis_x:    db "X", 0
m_vis_y:    db "Y", 0
m_vis_tag:  db "<image>", 0
m_vs_st:    db "<|vision_start|>", 0
m_vs_en:    db "<|vision_end|>", 0
m_vs_ip:    db "<|image_pad|>", 0
m_vs_vp:    db "<|video_pad|>", 0
m_vis_h1:   db "[Vision] ", 0
m_vis_h2:   db " ms (hits=", 0
m_vis_sl:   db "/", 0
m_vis_h3:   db ", patches=", 0
m_vis_h4:   db ", merged=", 0
m_vis_h5:   db ", rope_delta=", 0
m_vis_min:  db "-", 0
m_vis_end:  db ")", 10, 0
m_val_16k:  db "16k", 0
m_val_32k:  db "32k", 0
m_val_64k:  db "64k", 0
m_val_1bit: db "1bit", 0
m_val_1bit1k: db "1bit-1k", 0
m_val_1bit512: db "1bit-512", 0
m_val_off:  db "off", 0
m_val_auto: db "auto", 0
m_val_sam:  db "sam", 0
m_suf_st:   db ".safetensors", 0
m_sam_h1:   db "M8-SAM:  steps=", 0
m_sam_h2:   db " acc=", 0
m_sam_h3:   db " draft_toks=", 0
m_sam_h4:   db " plain_steps=", 0
%ifdef DUMP_DF2_TAPS
m_fl_dump:  db "--dump-taps", 0
%endif
%ifdef DUMP_GDN_STATE
m_fl_dst:   db "--dump-state", 0
%endif
m_ptok:     db "Prompt tokens (", 0
m_ptok2:    db "): ", 0
m_gtok:     db "Gen tokens: ", 0
m_sp:       db " ", 0
m_nl:       db 10, 0
m_pp_hdr:   db "Prefill (", 0
m_pp_mid:   db " tok): ", 0
m_pp_ms:    db " ms (", 0
m_pp_ts:    db " tok/s)", 10, 0
m_tg_hdr:   db "Decode  (", 0
m_df2_h1:   db "DFlash2: accepted=", 0
m_df2_h2:   db " steps=", 0
m_df2_h3:   db " tau=", 0
m_df2_h4:   db " draft=", 0
m_df2_h5:   db " ms/step verify=", 0
m_df2_h6:   db " ms/step", 10, 0
m_evt_h1:   db "EV-tau:  steps=", 0
m_evt_h2:   db " avg_B=", 0
m_evt_h3:   db " hist=[", 0
m_evt_cm:   db ",", 0
m_evt_h4:   db "]", 10, 0
m_b_sample: db "BENCH_PP ", 0
m_b_ns:     db " ns=", 0
m_b_tok:    db " next_tok=", 0

align 8
d_1e6:      dq 1000000.0
d_1e9:      dq 1000000000.0

section .bss
alignb 16
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_n_gen:      resq 1
cfg_raw:        resq 1
cfg_tokens:     resq 1
cfg_bench_pp:   resq 1
cfg_bench_it:   resq 1
cfg_bench_wm:   resq 1
cfg_df2_path:   resq 1
cfg_flush_at:   resq 1
cfg_repeat:     resq 1
cur_rep_idx:    resq 1
cfg_turn2:      resq 1
cur_turn_idx:   resq 1
global g_decode_raw
g_decode_raw:   resd 1
global g_decode_compact
g_decode_compact: resd 1
cfg_serve_slots: resd 1
cfg_kv_q8_explicit: resd 1
cfg_gpu_explicit: resd 1
%ifdef DUMP_DF2_TAPS
cfg_dump_path:  resq 1
cfg_dump_fd:    resq 1
%endif
%ifdef DUMP_GDN_STATE
cfg_dst_path:   resq 1
%endif

alignb 16
prompt_buf:     resd 262144
gen_buf:        resd 262144
one_tok:        resd 4
df2_vids:       resd 8
df2_ttoks:      resd 8
cfg_has_tok:    resq 1
main_stat_buf:  resb 160
vis_tmp_tok1:   resd 64
vis_tmp_tok2:   resd 64
vis_seg_buf:    resb 65536

section .text
global _start

_start:
    ; Defaults
    lea     rax, [rel m_def_p]
    mov     [rel cfg_prompt], rax
    mov     qword [rel cfg_n_gen], 16
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_tokens], 0
    mov     qword [rel cfg_bench_pp], 0
    mov     qword [rel cfg_bench_it], 6
    mov     qword [rel cfg_bench_wm], 2
    mov     qword [rel cfg_df2_path], 0
    mov     qword [rel cfg_flush_at], 0
    mov     qword [rel cfg_repeat], 1
    mov     qword [rel cfg_turn2], 0
    mov     dword [rel g_decode_raw], 0
    mov     dword [rel g_decode_compact], 0
    mov     qword [rel g_vfp6_dir], 0
    mov     qword [rel g_tok_gguf_path], 0
    mov     qword [rel g_prompt_ids_str], 0
    mov     dword [rel g_kv_q8], 0
    mov     dword [rel cfg_kv_q8_explicit], 0
    mov     dword [rel g_kv_fp16_force], 0
    mov     dword [rel g_kv_fp16q], 0
    mov     dword [rel g_kv_fp4_nope], 0
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_no_kv_v_center], 0
    mov     dword [rel g_no_b1_qmd_trim], 0
    mov     dword [rel g_tp1_mode], 0
    mov     dword [rel g_n_ranks], 2
    mov     dword [rel g_gpu_index], 0
    mov     dword [rel cfg_gpu_explicit], 0
    mov     dword [rel g_check_hw_enabled], 0
    mov     dword [rel g_check_hw_sec], 60
    mov     dword [rel g_check_hw_gb], 12
    mov     dword [rel g_check_hw_gb_explicit], 0
    mov     dword [rel g_nvl_vault_slots], 0
    mov     dword [rel g_nvl_vault_full], 0
    mov     dword [rel g_bench_nvl_vault], 0
    mov     dword [rel g_spec_swap_enabled], 0
    mov     dword [rel g_bench_spec_swap], 0
    mov     qword [rel g_kv_v_center_path], 0
    mov     qword [rel g_kv_v_center_hash], 0
    mov     dword [rel g_dlsa_enabled], 0
    mov     qword [rel g_dlsa_router_path], 0
    mov     dword [rel g_dlsa_min_seq], 20480
    mov     dword [rel g_dlsa_key_int8], 0
    mov     dword [rel g_dlsa_sal_scale_bits], 0
    mov     qword [rel g_dlsa_hash], 0
    mov     dword [rel g_bench_pr7], 0
    mov     dword [rel g_sampling_active], 0
    mov     dword [rel g_cli_temp], 0
    mov     eax, [rel cli_f32_one]
    mov     [rel g_cli_top_p], eax
    mov     dword [rel g_cli_top_k], 0
    mov     dword [rel g_cli_pres_pen], 0
    mov     dword [rel g_cli_has_seed], 0
    mov     qword [rel g_cli_seed], 0
    mov     dword [rel g_max_seq], 4096
    mov     dword [rel g_rope_fp64], 0
    mov     dword [rel g_frspec_m], 0
    mov     dword [rel g_lmh_1bit_kg], 0
    mov     dword [rel g_df2_ret_cap], 0
    mov     dword [rel g_sam_enabled], 0
    mov     dword [rel g_sam_min_len], 10
    mov     dword [rel g_spec_auto], 0
    mov     dword [rel g_ev_tau_enabled], 1
    mov     dword [rel g_embed_host], 0
    mov     dword [rel g_embed_host_mode], 0
    mov     dword [rel g_host_reserve_mib], 1536
    mov     dword [rel g_pc_evict_only], 0
    mov     dword [rel g_pc_min_tokens], 1024
    mov     qword [rel cfg_has_tok], 0
    mov     qword [rel g_vis_mmproj_path], 0
    mov     qword [rel g_vis_dump_emb_path], 0
    mov     dword [rel g_vis_max_pixels], 16777216
    mov     dword [rel g_vis_max_patches], 65536
    mov     dword [rel g_vis_n_images], 0
    mov     dword [rel g_serve_mode], 0
    mov     dword [rel cfg_serve_slots], 1
    mov     qword [rel cfg_serve_addr], 0
    mov     qword [rel cfg_api_key], 0
    mov     qword [rel cfg_model_id], 0
    mov     dword [rel cfg_prefill_think], 1
    mov     dword [rel cfg_no_think_dfa], 0
    mov     dword [rel cfg_no_tool_dfa], 0
    mov     dword [rel cfg_max_body_mb], 16
    mov     dword [rel g_pfx_budget_mib], 0
    mov     dword [rel g_batch_max], 1
    mov     dword [rel g_bench_batch], 0
    mov     dword [rel g_bench_jspec], 0
    mov     dword [rel g_hgca_enabled], 0
    mov     dword [rel g_hgca_threads], 0
    mov     dword [rel g_bench_hgca], 0
    mov     dword [rel g_tp_asym_mode], 0
%ifdef DUMP_GDN_STATE
    mov     qword [rel cfg_dst_path], 0
%endif
%ifdef DUMP_DF2_TAPS
    mov     qword [rel cfg_dump_path], 0
    mov     qword [rel cfg_dump_fd], -1
%endif

    ; Parse argc/argv from initial stack: [rsp]=argc, [rsp+8]=argv[0], [rsp+16]=argv[1]...
    mov     qword [rel cfg_model], 0
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    cmp     r12, 2
    jl      .usage
    mov     rbx, 1

.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel m_fl_help]
    call    str_eq
    test    rax, rax
    jnz     .help
    mov     rdi, r14
    lea     rsi, [rel m_fl_h]
    call    str_eq
    test    rax, rax
    jnz     .help

    mov     rdi, r14
    lea     rsi, [rel m_fl_m]
    call    str_eq
    test    rax, rax
    jz      .chk_pos_model
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_model], rax
    jmp     .arg_next
.chk_pos_model:
    cmp     qword [rel cfg_model], 0
    jne     .chk_p
    cmp     byte [r14], '-'
    je      .chk_p
    mov     [rel cfg_model], r14
    jmp     .arg_next
.chk_p:
    mov     rdi, r14
    lea     rsi, [rel m_fl_p]
    call    str_eq
    test    rax, rax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    jmp     .arg_next
.chk_n:
    mov     rdi, r14
    lea     rsi, [rel m_fl_n]
    call    str_eq
    test    rax, rax
    jz      .chk_raw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, 262144
    jbe     .ngen_ok
    mov     rax, 262144
.ngen_ok:
    mov     [rel cfg_n_gen], rax
    jmp     .arg_next
.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_raw]
    call    str_eq
    test    rax, rax
    jz      .chk_toks
    mov     qword [rel cfg_raw], 1
    jmp     .arg_next
.chk_toks:
    mov     rdi, r14
    lea     rsi, [rel m_fl_toks]
    call    str_eq
    test    rax, rax
    jz      .chk_bpp
    mov     qword [rel cfg_tokens], 1
    jmp     .arg_next
.chk_bpp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bpp]
    call    str_eq
    test    rax, rax
    jz      .chk_bit
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    jmp     .arg_next
.chk_bit:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bit]
    call    str_eq
    test    rax, rax
    jz      .chk_bwm
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_it], rax
    jmp     .arg_next
.chk_bwm:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bwm]
    call    str_eq
    test    rax, rax
    jz      .chk_df2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_wm], rax
    jmp     .arg_next
.chk_df2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_df2]
    call    str_eq
    test    rax, rax
    jz      .chk_df2r
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_df2_path], rax
    jmp     .arg_next
.chk_df2r:
    mov     rdi, r14
    lea     rsi, [rel m_fl_df2r]
    call    str_eq
    test    rax, rax
    jz      .chk_flat
    ; Optional argument: bare --df2-retrieve defaults to 32k; else 32k|16k|off
    lea     rcx, [rbx + 1]
    cmp     rcx, r12
    jge     .df2r_def32
    mov     rdi, [r13 + rcx*8]
    cmp     byte [rdi], '-'
    je      .df2r_def32
    mov     rbx, rcx
    push    rdi
    lea     rsi, [rel m_val_32k]
    call    str_eq
    pop     rdi
    test    rax, rax
    jnz     .df2r_def32
    push    rdi
    lea     rsi, [rel m_val_16k]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .df2r_off
    mov     dword [rel g_df2_ret_cap], 16384
    jmp     .arg_next
.df2r_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_df2_ret_cap], 0
    jmp     .arg_next
.df2r_def32:
    mov     dword [rel g_df2_ret_cap], 32768
    jmp     .arg_next
.chk_flat:
    mov     rdi, r14
    lea     rsi, [rel m_fl_flat]
    call    str_eq
    test    rax, rax
    jz      .chk_rep
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_flush_at], rax
    jmp     .arg_next
.chk_rep:
    mov     rdi, r14
    lea     rsi, [rel m_fl_rep]
    call    str_eq
    test    rax, rax
    jz      .chk_t2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_repeat], rax
    jmp     .arg_next
.chk_t2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_t2]
    call    str_eq
    test    rax, rax
    jz      .chk_draw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_turn2], rax
    jmp     .arg_next
.chk_draw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_draw]
    call    str_eq
    test    rax, rax
    jz      .chk_dcmp
    mov     dword [rel g_decode_raw], 1
    jmp     .arg_next
.chk_dcmp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_dcmp]
    call    str_eq
    test    rax, rax
    jz      .chk_pr3_flags
    mov     dword [rel g_decode_compact], 1
    jmp     .arg_next
.chk_pr3_flags:
    mov     rdi, r14
    lea     rsi, [rel m_fl_vfp6]
    call    str_eq
    test    rax, rax
    jz      .chk_tokg
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_vfp6_dir], rax
    jmp     .arg_next
.chk_tokg:
    mov     rdi, r14
    lea     rsi, [rel m_fl_tokg]
    call    str_eq
    test    rax, rax
    jz      .chk_pids
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_tok_gguf_path], rax
    jmp     .arg_next
.chk_pids:
    mov     rdi, r14
    lea     rsi, [rel m_fl_pids]
    call    str_eq
    test    rax, rax
    jz      .chk_kvq8
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_prompt_ids_str], rax
    jmp     .arg_next
.chk_kvq8:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kvq8]
    call    str_eq
    test    rax, rax
    jz      .chk_kvk8v4
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel cfg_kv_q8_explicit], 1
    jmp     .arg_next
.chk_kvk8v4:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kvk8v4]
    call    str_eq
    test    rax, rax
    jz      .chk_kv16
    mov     dword [rel g_kv_k8v4], 1
    mov     dword [rel g_kv_q8], 1
    jmp     .arg_next
.chk_kv16:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kv16]
    call    str_eq
    test    rax, rax
    jz      .chk_mseq
    mov     dword [rel g_kv_q8], 0
    mov     dword [rel g_kv_fp16_force], 1
    jmp     .arg_next
.chk_mseq:
    mov     rdi, r14
    lea     rsi, [rel m_fl_mseq]
    call    str_eq
    test    rax, rax
    jz      .chk_rf64
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, 512
    jb      .usage
    cmp     rax, 524288
    ja      .usage
    mov     [rel g_max_seq], eax
    jmp     .arg_next
.chk_rf64:
    mov     rdi, r14
    lea     rsi, [rel m_fl_rf64]
    call    str_eq
    test    rax, rax
    jz      .chk_frsp
    mov     dword [rel g_rope_fp64], 1
    jmp     .arg_next
.chk_frsp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_frsp]
    call    str_eq
    test    rax, rax
    jz      .chk_sam
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_32k]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .fr_64
    mov     dword [rel g_frspec_m], 16384
    mov     dword [rel g_lmh_1bit_kg], 0
    jmp     .arg_next
.fr_64:
    push    rdi
    lea     rsi, [rel m_val_64k]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .fr_1bit
    mov     dword [rel g_frspec_m], 32768
    mov     dword [rel g_lmh_1bit_kg], 0
    jmp     .arg_next
.fr_1bit:
    push    rdi
    lea     rsi, [rel m_val_1bit]
    call    str_eq
    pop     rdi
    test    rax, rax
    jnz     .fr_1bit_set512
    push    rdi
    lea     rsi, [rel m_val_1bit1k]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .fr_1bit_512
.fr_1bit_set512:
    mov     dword [rel g_frspec_m], -1
    mov     dword [rel g_lmh_1bit_kg], 512
    jmp     .arg_next
.fr_1bit_512:
    push    rdi
    lea     rsi, [rel m_val_1bit512]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .fr_off
    mov     dword [rel g_frspec_m], -1
    mov     dword [rel g_lmh_1bit_kg], 256
    jmp     .arg_next
.fr_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_frspec_m], -1
    mov     dword [rel g_lmh_1bit_kg], 0
    jmp     .arg_next
.chk_sam:
    mov     rdi, r14
    lea     rsi, [rel m_fl_sam]
    call    str_eq
    test    rax, rax
    jz      .chk_sml
    mov     dword [rel g_sam_enabled], 1
    jmp     .arg_next
.chk_sml:
    mov     rdi, r14
    lea     rsi, [rel m_fl_sml]
    call    str_eq
    test    rax, rax
    jz      .chk_spec
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_sam_min_len], eax
    jmp     .arg_next
.chk_spec:
    mov     rdi, r14
    lea     rsi, [rel m_fl_spec]
    call    str_eq
    test    rax, rax
    jz      .chk_ehst
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_auto]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .sp_sam
    mov     dword [rel g_spec_auto], 1
    mov     dword [rel g_sam_enabled], 1
    jmp     .arg_next
.sp_sam:
    lea     rsi, [rel m_val_sam]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_sam_enabled], 1
    jmp     .arg_next
.chk_ehst:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ehst]
    call    str_eq
    test    rax, rax
    jz      .chk_nehst
    mov     dword [rel g_embed_host], 1
    mov     dword [rel g_embed_host_mode], 1
    jmp     .arg_next
.chk_nehst:
    mov     rdi, r14
    lea     rsi, [rel m_fl_nehst]
    call    str_eq
    test    rax, rax
    jz      .chk_pceo
    mov     dword [rel g_embed_host], 0
    mov     dword [rel g_embed_host_mode], -1
    jmp     .arg_next
.chk_pceo:
    mov     rdi, r14
    lea     rsi, [rel m_fl_pceo]
    call    str_eq
    test    rax, rax
    jz      .chk_pcmt
    mov     dword [rel g_pc_evict_only], 1
    jmp     .arg_next
.chk_pcmt:
    mov     rdi, r14
    lea     rsi, [rel m_fl_pcmt]
    call    str_eq
    test    rax, rax
    jz      .chk_hres
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    main_parse_u64_strict
    test    edx, edx
    jz      .usage
    cmp     rax, 524288
    ja      .usage
    mov     [rel g_pc_min_tokens], eax
    jmp     .arg_next
.chk_hres:
    mov     rdi, r14
    lea     rsi, [rel m_fl_hres]
    call    str_eq
    test    rax, rax
    jz      .chk_img
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    main_parse_u64_strict
    test    edx, edx
    jz      .usage
    cmp     rax, 65536
    ja      .usage
    mov     [rel g_host_reserve_mib], eax
    jmp     .arg_next
.chk_img:
    mov     rdi, r14
    lea     rsi, [rel m_fl_img]
    call    str_eq
    test    rax, rax
    jz      .chk_mmp
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     eax, [rel g_vis_n_images]
    cmp     eax, 64
    jae     .usage
    mov     rcx, [r13 + rbx*8]
    lea     rdx, [rel g_vis_img_paths]
    mov     [rdx + rax*8], rcx
    inc     eax
    mov     [rel g_vis_n_images], eax
    jmp     .arg_next
.chk_mmp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_mmp]
    call    str_eq
    test    rax, rax
    jz      .chk_dve
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_vis_mmproj_path], rax
    jmp     .arg_next
.chk_dve:
    mov     rdi, r14
    lea     rsi, [rel m_fl_dve]
    call    str_eq
    test    rax, rax
    jz      .chk_vmpx
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_vis_dump_emb_path], rax
    jmp     .arg_next
.chk_vmpx:
    mov     rdi, r14
    lea     rsi, [rel m_fl_vmpx]
    call    str_eq
    test    rax, rax
    jz      .chk_vmpt
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    ; FIX4 (alesha-pro/llm.asm#151 40eb00d): saturate u64 -> u32 (0xffffffff)
    mov     ecx, 0xffffffff
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_vis_max_pixels], eax
    jmp     .arg_next
.chk_vmpt:
    mov     rdi, r14
    lea     rsi, [rel m_fl_vmpt]
    call    str_eq
    test    rax, rax
    jz      .chk_srv
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    ; FIX4: saturate u64 -> u32 (0xffffffff)
    mov     ecx, 0xffffffff
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_vis_max_patches], eax
    jmp     .arg_next
.chk_srv:
    mov     rdi, r14
    lea     rsi, [rel m_fl_srv]
    call    str_eq
    test    rax, rax
    jz      .chk_sslots
    mov     dword [rel g_serve_mode], 1
    lea     rax, [rel m_def_srv]
    mov     [rel cfg_serve_addr], rax
    lea     rcx, [rbx + 1]
    cmp     rcx, r12
    jge     .arg_next
    mov     rax, [r13 + rcx*8]
    cmp     byte [rax], '-'
    je      .arg_next
    mov     rbx, rcx
    mov     [rel cfg_serve_addr], rax
    jmp     .arg_next
.chk_sslots:
    mov     rdi, r14
    lea     rsi, [rel m_fl_sslots]
    call    str_eq
    test    rax, rax
    jz      .chk_akey
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    srv_parse_serve_slots_strict
    test    eax, eax
    js      .usage
    mov     [rel cfg_serve_slots], eax
    jmp     .arg_next
.chk_akey:
    mov     rdi, r14
    lea     rsi, [rel m_fl_akey]
    call    str_eq
    test    rax, rax
    jz      .chk_mid
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_api_key], rax
    jmp     .arg_next
.chk_mid:
    mov     rdi, r14
    lea     rsi, [rel m_fl_mid]
    call    str_eq
    test    rax, rax
    jz      .chk_pth
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_model_id], rax
    jmp     .arg_next
.chk_pth:
    mov     rdi, r14
    lea     rsi, [rel m_fl_pth]
    call    str_eq
    test    rax, rax
    jz      .chk_npth
    mov     dword [rel cfg_prefill_think], 1
    jmp     .arg_next
.chk_npth:
    mov     rdi, r14
    lea     rsi, [rel m_fl_npth]
    call    str_eq
    test    rax, rax
    jz      .chk_ntd
    mov     dword [rel cfg_prefill_think], 0
    jmp     .arg_next
.chk_ntd:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ntd]
    call    str_eq
    test    rax, rax
    jz      .chk_ntld
    mov     dword [rel cfg_no_think_dfa], 1
    jmp     .arg_next
.chk_ntld:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ntld]
    call    str_eq
    test    rax, rax
    jz      .chk_mbmb
    mov     dword [rel cfg_no_tool_dfa], 1
    jmp     .arg_next
.chk_mbmb:
    mov     rdi, r14
    lea     rsi, [rel m_fl_mbmb]
    call    str_eq
    test    rax, rax
    jz      .chk_pfx
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jz      .usage
    cmp     rax, 256
    ja      .usage
    mov     [rel cfg_max_body_mb], eax
    jmp     .arg_next
.chk_pfx:
    mov     rdi, r14
    lea     rsi, [rel m_fl_pfx]
    call    str_eq
    test    rax, rax
    jz      .chk_bmax
    mov     dword [rel g_pfx_budget_mib], 8192
    lea     rcx, [rbx + 1]
    cmp     rcx, r12
    jge     .arg_next
    mov     rdi, [r13 + rcx*8]
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .arg_next
    mov     rbx, rcx
    call    parse_u64
    test    rax, rax
    jz      .usage
    cmp     rax, 262144
    ja      .usage
    mov     [rel g_pfx_budget_mib], eax
    jmp     .arg_next
.chk_bmax:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bmax]
    call    str_eq
    test    rax, rax
    jz      .chk_bbat
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jz      .usage
    cmp     rax, 16
    ja      .usage
    mov     [rel g_batch_max], eax
    jmp     .arg_next
.chk_bbat:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bbat]
    call    str_eq
    test    rax, rax
    jz      .chk_bjsp
    mov     dword [rel g_bench_batch], 1
    jmp     .arg_next
.chk_bjsp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bjsp]
    call    str_eq
    test    rax, rax
    jz      .chk_hgca
    mov     dword [rel g_bench_jspec], 2
    lea     rcx, [rbx + 1]
    cmp     rcx, r12
    jge     .arg_next
    mov     rdi, [r13 + rcx*8]
    movzx   eax, byte [rdi]
    cmp     eax, '-'
    je      .arg_next
    cmp     eax, '0'
    jb      .bjsp_non_dig
    cmp     eax, '9'
    ja      .bjsp_non_dig
    cmp     byte [rdi + 1], 0
    jne     .usage
    sub     eax, '0'
    cmp     eax, 2
    jb      .usage
    cmp     eax, 4
    ja      .usage
    mov     rbx, rcx
    mov     [rel g_bench_jspec], eax
    jmp     .arg_next
.bjsp_non_dig:
    mov     rax, [rel cfg_model]
    or      rax, [rel g_vfp6_dir]
    jnz     .usage
    jmp     .arg_next
.chk_hgca:
    mov     rdi, r14
    lea     rsi, [rel m_fl_hgca]
    call    str_eq
    test    rax, rax
    jz      .chk_hthr
    mov     dword [rel g_hgca_enabled], 1
    jmp     .arg_next
.chk_hthr:
    mov     rdi, r14
    lea     rsi, [rel m_fl_hthr]
    call    str_eq
    test    rax, rax
    jz      .chk_bhgc
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jz      .usage
    cmp     rax, 72
    ja      .usage
    mov     [rel g_hgca_threads], eax
    jmp     .arg_next
.chk_bhgc:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bhgc]
    call    str_eq
    test    rax, rax
    jz      .chk_tpa
    mov     dword [rel g_bench_hgca], 1
    jmp     .arg_next
.chk_tpa:
    mov     rdi, r14
    lea     rsi, [rel m_fl_tpa]
    call    str_eq
    test    rax, rax
    jz      .chk_extra_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_auto]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .tpa_off
    mov     dword [rel g_tp_asym_mode], 1
    jmp     .arg_next
.tpa_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_tp_asym_mode], 0
    jmp     .arg_next
.chk_extra_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ladp]
    call    str_eq
    test    rax, rax
    jz      .chk_lt
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_loop_path], rax
    jmp     .arg_next
.chk_lt:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lt]
    call    str_eq
    test    rax, rax
    jnz     .do_lt
    mov     rdi, r14
    lea     rsi, [rel m_fl_lpas]
    call    str_eq
    test    rax, rax
    jz      .chk_lcd
.do_lt:
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, 1
    jb      .usage
    cmp     rax, 4
    ja      .usage
    mov     [rel g_loop_t], eax
    jmp     .arg_next
.chk_lcd:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lcd]
    call    str_eq
    test    rax, rax
    jz      .chk_lomg
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_off]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .lcd_hid
    mov     dword [rel g_loop_cd_mode], 0
    jmp     .arg_next
.lcd_hid:
    push    rdi
    lea     rsi, [rel m_val_hid]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .lcd_log
    mov     dword [rel g_loop_cd_mode], 1
    jmp     .arg_next
.lcd_log:
    lea     rsi, [rel m_val_log]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_loop_cd_mode], 2
    jmp     .arg_next
.chk_lomg:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lomg]
    call    str_eq
    test    rax, rax
    jz      .chk_lech
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32_arg
    test    edx, edx
    jz      .usage
    movss   [rel g_loop_omega], xmm0
    jmp     .arg_next
.chk_lech:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lech]
    call    str_eq
    test    rax, rax
    jz      .chk_lric
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_on]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .lech_off
    mov     dword [rel g_loop_echolock], 1
    jmp     .arg_next
.lech_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_loop_echolock], 0
    jmp     .arg_next
.chk_lric:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lric]
    call    str_eq
    test    rax, rax
    jz      .chk_lchs
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_on]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .lric_off
    mov     dword [rel g_loop_riccati], 1
    jmp     .arg_next
.lric_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_loop_riccati], 0
    jmp     .arg_next
.chk_lchs:
    mov     rdi, r14
    lea     rsi, [rel m_fl_lchs]
    call    str_eq
    test    rax, rax
    jz      .chk_blp
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    push    rdi
    lea     rsi, [rel m_val_on]
    call    str_eq
    pop     rdi
    test    rax, rax
    jz      .lchs_off
    mov     dword [rel g_loop_chase], 1
    jmp     .arg_next
.lchs_off:
    lea     rsi, [rel m_val_off]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_loop_chase], 0
    jmp     .arg_next
.chk_blp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_blp]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_temp
    mov     dword [rel g_bench_loop], 1
    jmp     .arg_next
.chk_pr7_temp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_temp]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_topp
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32_arg
    test    edx, edx
    jz      .usage
    movss   [rel g_cli_temp], xmm0
    jmp     .arg_next
.chk_pr7_topp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_topp]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_topk
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32_arg
    test    edx, edx
    jz      .usage
    movss   [rel g_cli_top_p], xmm0
    jmp     .arg_next
.chk_pr7_topk:
    mov     rdi, r14
    lea     rsi, [rel m_fl_topk]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_ppen
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_cli_top_k], eax
    jmp     .arg_next
.chk_pr7_ppen:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ppen]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_seed
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32_arg
    test    edx, edx
    jz      .usage
    movss   [rel g_cli_pres_pen], xmm0
    jmp     .arg_next
.chk_pr7_seed:
    mov     rdi, r14
    lea     rsi, [rel m_fl_seed]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_kv16q
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_cli_seed], rax
    mov     dword [rel g_cli_has_seed], 1
    jmp     .arg_next
.chk_pr7_kv16q:
    mov     rdi, r14
    lea     rsi, [rel m_fl_nob1qt]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_kv16q_go
    mov     dword [rel g_no_b1_qmd_trim], 1
    jmp     .arg_next
.chk_pr7_kv16q_go:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kv16q]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_kvfp4
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel g_kv_fp16q], 1
    jmp     .arg_next
.chk_pr7_kvfp4:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kvfp4]
    call    str_eq
    test    rax, rax
    jz      .chk_kv_v_center
    mov     dword [rel g_kv_fp4_nope], 1
    mov     dword [rel g_kv_q8], 0
    jmp     .arg_next
.chk_kv_v_center:
    mov     rdi, r14
    lea     rsi, [rel m_fl_kvvc]
    call    str_eq
    test    rax, rax
    jz      .chk_no_kv_v_center
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_kv_v_center_path], rax
    mov     dword [rel g_no_kv_v_center], 0
    jmp     .arg_next
.chk_no_kv_v_center:
    mov     rdi, r14
    lea     rsi, [rel m_fl_nokvvc]
    call    str_eq
    test    rax, rax
    jz      .chk_attn_dlsa
    mov     dword [rel g_no_kv_v_center], 1
    mov     qword [rel g_kv_v_center_path], 0
    jmp     .arg_next
.chk_attn_dlsa:
    mov     rdi, r14
    lea     rsi, [rel m_fl_adlsa]
    call    str_eq
    test    rax, rax
    jz      .chk_attn_dlsa_ms
    mov     dword [rel g_dlsa_enabled], 1
    lea     rax, [rbx + 1]
    cmp     rax, r12
    jge     .arg_next
    mov     r15, [r13 + rax*8]
    cmp     byte [r15], '-'
    je      .arg_next
    cmp     byte [r15], 0
    je      .arg_next
    ; Consume next arg as explicit router path if model already provided OR it ends in .safetensors
    cmp     qword [rel cfg_model], 0
    jne     .adlsa_take_path
    cmp     qword [rel g_vfp6_dir], 0
    jne     .adlsa_take_path
    mov     rdi, r15
    call    str_len
    cmp     rax, 12
    jb      .arg_next
    lea     rdi, [r15 + rax - 12]
    lea     rsi, [rel m_sfx_st]
    call    str_eq
    test    rax, rax
    jz      .arg_next
.adlsa_take_path:
    inc     rbx
    mov     [rel g_dlsa_router_path], r15
    jmp     .arg_next
.chk_attn_dlsa_ms:
    mov     rdi, r14
    lea     rsi, [rel m_fl_adlsa_ms]
    call    str_eq
    test    rax, rax
    jz      .chk_attn_dlsa_kf
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    main_parse_u64_strict
    test    edx, edx
    jz      .usage
    cmp     rax, 5120
    jb      .usage
    cmp     rax, 262144
    ja      .usage
    mov     [rel g_dlsa_min_seq], eax
    jmp     .arg_next
.chk_attn_dlsa_kf:
    mov     rdi, r14
    lea     rsi, [rel m_fl_adlsa_kf]
    call    str_eq
    test    rax, rax
    jz      .chk_dlsa_sal_scale
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     r15, [r13 + rbx*8]
    mov     rdi, r15
    lea     rsi, [rel m_val_dlsa_f16]
    call    str_eq
    test    rax, rax
    jz      .adlsa_kf_i8
    mov     dword [rel g_dlsa_key_int8], 0
    jmp     .arg_next
.adlsa_kf_i8:
    mov     rdi, r15
    lea     rsi, [rel m_val_dlsa_i8]
    call    str_eq
    test    rax, rax
    jz      .usage
    mov     dword [rel g_dlsa_key_int8], 1
    jmp     .arg_next
.chk_dlsa_sal_scale:
    mov     rdi, r14
    lea     rsi, [rel m_fl_adlsa_ss]
    call    str_eq
    test    rax, rax
    jz      .chk_ev_tau
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32_arg
    test    edx, edx
    jz      .usage
    movd    eax, xmm0
    mov     ecx, eax
    and     ecx, 0x7F800000
    cmp     ecx, 0x7F800000
    je      .usage
    test    eax, 0x80000000
    jnz     .usage
    test    eax, 0x7FFFFFFF
    jz      .usage
    mov     [rel g_dlsa_sal_scale_bits], eax
    jmp     .arg_next
.chk_ev_tau:
    mov     rdi, r14
    lea     rsi, [rel m_fl_evtau]
    call    str_eq
    test    rax, rax
    jz      .chk_no_ev_tau
    mov     dword [rel g_ev_tau_enabled], 1
    jmp     .arg_next
.chk_no_ev_tau:
    mov     rdi, r14
    lea     rsi, [rel m_fl_noevtau]
    call    str_eq
    test    rax, rax
    jz      .chk_pr7_bench
    mov     dword [rel g_ev_tau_enabled], 0
    jmp     .arg_next
.chk_pr7_bench:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bv100]
    call    str_eq
    test    rax, rax
    jnz     .set_v100_bench
    mov     rdi, r14
    lea     rsi, [rel m_fl_bpr7]
    call    str_eq
    test    rax, rax
    jz      .chk_extra_fl2
.set_v100_bench:
    mov     dword [rel g_bench_pr7], 1
    jmp     .arg_next
.chk_extra_fl2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_scard]
    call    str_eq
    test    rax, rax
    jz      .chk_gpu_fl
    mov     dword [rel g_tp1_mode], 1
    mov     dword [rel g_n_ranks], 1
    jmp     .arg_next
.chk_gpu_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_gpu]
    call    str_eq
    test    rax, rax
    jz      .chk_nvlv_fl
    inc     rbx
    cmp     rbx, r12
    jge     .bad_gpu_arg
    mov     rdi, [r13 + rbx*8]
    call    main_parse_u64_strict
    test    edx, edx
    jz      .bad_gpu_arg
    cmp     rax, 15
    ja      .bad_gpu_arg
    mov     [rel g_gpu_index], eax
    mov     dword [rel cfg_gpu_explicit], 1
    jmp     .arg_next
.bad_gpu_arg:
    lea     rdi, [rel m_err_gpu_val]
    call    sys_write_str
    jmp     .die
.chk_nvlv_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_nvlv]
    call    str_eq
    test    rax, rax
    jz      .chk_nvlvf_fl
    mov     dword [rel g_nvl_vault_slots], 8
    lea     rax, [rbx + 1]
    cmp     rax, r12
    jge     .arg_next
    mov     rdi, [r13 + rax*8]
    movzx   ecx, byte [rdi]
    cmp     cl, '-'
    je      .arg_next
    call    main_parse_u64_strict
    test    edx, edx
    jz      .bad_nvlv_arg
    cmp     rax, 1
    jb      .bad_nvlv_arg
    cmp     rax, 64
    ja      .bad_nvlv_arg
    mov     [rel g_nvl_vault_slots], eax
    inc     rbx
    jmp     .arg_next
.bad_nvlv_arg:
    lea     rdi, [rel m_err_nvlv_val]
    call    sys_write_str
    jmp     .die
.chk_nvlvf_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_nvlvf]
    call    str_eq
    test    rax, rax
    jz      .chk_bnvlv_fl
    mov     dword [rel g_nvl_vault_full], 1
    jmp     .arg_next
.chk_bnvlv_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bnvlv]
    call    str_eq
    test    rax, rax
    jz      .chk_sswap_fl
    mov     dword [rel g_bench_nvl_vault], 1
    jmp     .arg_next
.chk_sswap_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_sswap]
    call    str_eq
    test    rax, rax
    jz      .chk_bssw_fl
    mov     dword [rel g_spec_swap_enabled], 1
    jmp     .arg_next
.chk_bssw_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bssw]
    call    str_eq
    test    rax, rax
    jz      .chk_ssass_fl
    mov     dword [rel g_spec_swap_enabled], 1
    mov     dword [rel g_bench_spec_swap], 1
    jmp     .arg_next
.chk_ssass_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssass]
    call    str_eq
    test    rax, rax
    jz      .chk_sstune_fl
    mov     dword [rel g_spec_sass_enabled], 1
    mov     dword [rel g_spec_swap_enabled], 1
    mov     dword [rel g_ssj_enabled], 1
    jmp     .arg_next
.chk_sstune_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_sstune]
    call    str_eq
    test    rax, rax
    jz      .chk_ssflt_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_spec_sass_tune_path], rax
    mov     dword [rel g_spec_swap_enabled], 1
    mov     dword [rel g_ssj_enabled], 1
    jmp     .arg_next
.chk_ssflt_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssflt]
    call    str_eq
    test    rax, rax
    jz      .chk_ssjrate_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_spec_sass_fault_step], eax
    jmp     .arg_next
.chk_ssjrate_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssjrate]
    call    str_eq
    test    rax, rax
    jz      .chk_ssgain_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jz      .bad_ss_jrate
    mov     [rel g_ssj_rate], eax
    jmp     .arg_next
.bad_ss_jrate:
    lea     rdi, [rel m_err_ss_jrate]
    call    sys_write_str
    jmp     .die
.chk_ssgain_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssgain]
    call    str_eq
    test    rax, rax
    jz      .chk_ssduty_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_spec_sass_min_gain_bps], eax
    jmp     .arg_next
.chk_ssduty_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssduty]
    call    str_eq
    test    rax, rax
    jz      .chk_ssstrict_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, 10
    jb      .bad_ss_duty
    cmp     rax, 100
    ja      .bad_ss_duty
    mov     [rel g_spec_sass_duty_pct], eax
    jmp     .arg_next
.bad_ss_duty:
    lea     rdi, [rel m_err_ss_duty]
    call    sys_write_str
    jmp     .die
.chk_ssstrict_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_ssstrict]
    call    str_eq
    test    rax, rax
    jz      .chk_bssass_fl
    mov     dword [rel g_spec_sass_strict_sse], 1
    jmp     .arg_next
.chk_bssass_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bssass]
    call    str_eq
    test    rax, rax
    jz      .chk_hw_sdc_fl
    mov     dword [rel g_spec_sass_bench], 1
    mov     dword [rel g_spec_swap_enabled], 1
    mov     dword [rel g_ssj_enabled], 1
    jmp     .arg_next
.chk_hw_sdc_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_chkhw]
    call    str_eq
    test    rax, rax
    jnz     .do_check_hw
    mov     rdi, r14
    lea     rsi, [rel m_fl_bsdc]
    call    str_eq
    test    rax, rax
    jz      .chk_hw_gb_fl
.do_check_hw:
    mov     dword [rel g_check_hw_enabled], 1
    mov     dword [rel g_check_hw_sec], 60
    lea     rax, [rbx + 1]
    cmp     rax, r12
    jge     .arg_next
    mov     rdi, [r13 + rax*8]
    cmp     byte [rdi], '-'
    je      .arg_next
    call    main_parse_u64_strict
    test    edx, edx
    jz      .bad_chw_sec
    cmp     rax, 1
    jb      .bad_chw_sec
    cmp     rax, 86400
    ja      .bad_chw_sec
    mov     [rel g_check_hw_sec], eax
    inc     rbx
    jmp     .arg_next
.bad_chw_sec:
    lea     rdi, [rel m_err_chw_sec]
    call    sys_write_str
    jmp     .die
.chk_hw_gb_fl:
    mov     rdi, r14
    lea     rsi, [rel m_fl_chwgb]
    call    str_eq
    test    rax, rax
    jz      .chk_dump_fl
    inc     rbx
    cmp     rbx, r12
    jge     .bad_chw_gb
    mov     rdi, [r13 + rbx*8]
    call    main_parse_u64_strict
    test    edx, edx
    jz      .bad_chw_gb
    cmp     rax, 1
    jb      .bad_chw_gb
    cmp     rax, 14
    ja      .bad_chw_gb
    mov     [rel g_check_hw_gb], eax
    mov     dword [rel g_check_hw_gb_explicit], 1
    jmp     .arg_next
.bad_chw_gb:
    lea     rdi, [rel m_err_chw_gb]
    call    sys_write_str
    jmp     .die
.chk_dump_fl:
%ifdef DUMP_DF2_TAPS
    mov     rdi, r14
    lea     rsi, [rel m_fl_dump]
    call    str_eq
    test    rax, rax
    jz      .chk_dst
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dump_path], rax
    jmp     .arg_next
.chk_dst:
%endif
%ifdef DUMP_GDN_STATE
    mov     rdi, r14
    lea     rsi, [rel m_fl_dst]
    call    str_eq
    test    rax, rax
    jz      .chk_unknown_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dst_path], rax
    jmp     .arg_next
%endif
.chk_unknown_fl:
    ; Fail closed on any unrecognized -* / --* flag (incl. removed --vision-resident!)
    cmp     byte [r14], '-'
    je      .usage
.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    ; Early fail-closed validation for --gpu N and --single-card (TP=1) BEFORE touching any GPU!
    cmp     dword [rel cfg_gpu_explicit], 0
    je      .gpu_req_ok
    cmp     dword [rel g_tp1_mode], 0
    jne     .gpu_req_ok
    lea     rdi, [rel m_err_gpu_need]
    call    sys_write_str
    jmp     .die
.gpu_req_ok:
    ; Standalone pure-ASM hardware SDC & thermal soak (--check-hw / --bench-sdc, zero model needed!)
    cmp     dword [rel g_check_hw_gb_explicit], 0
    je      .chw_gb_req_ok
    cmp     dword [rel g_check_hw_enabled], 0
    jne     .chw_gb_req_ok
    lea     rdi, [rel m_err_chw_req]
    call    sys_write_str
    jmp     .die
.chw_gb_req_ok:
    cmp     dword [rel g_check_hw_enabled], 0
    je      .chw_mode_done
    call    hw_sdc_run_cli
    test    rax, rax
    js      .die
    jmp     .exit_ok
.chw_mode_done:
    ; Early fail-closed validation for --nvlink-vault / --nvlink-vault-full / --bench-nvlink-vault
    ; Supported in BOTH TP=1 (--single-card peer vault) and TP=2 (rank-parallel local HBM2 vault).
    cmp     dword [rel g_nvl_vault_full], 0
    je      .nvlvf_ok
    cmp     dword [rel g_nvl_vault_slots], 0
    jne     .nvlvf_ok
    lea     rdi, [rel m_err_nvlvf_req]
    call    sys_write_str
    jmp     .die
.nvlvf_ok:
    cmp     dword [rel g_bench_nvl_vault], 0
    je      .bnvlv_ok
    cmp     dword [rel g_nvl_vault_slots], 0
    jne     .bnvlv_ok
    lea     rdi, [rel m_err_bnvlv_req]
    call    sys_write_str
    jmp     .die
.bnvlv_ok:
    cmp     dword [rel g_spec_sass_enabled], 0
    jne     .chk_ss_tp1
    cmp     dword [rel g_spec_sass_bench], 0
    jne     .chk_ss_tp1
    cmp     qword [rel g_spec_sass_tune_path], 0
    je      .ssass_cfg_ok
.chk_ss_tp1:
    cmp     dword [rel g_tp1_mode], 0
    jne     .ss_auto_vault
    lea     rdi, [rel m_err_ss_tp1]
    call    sys_write_str
    jmp     .die
.ss_auto_vault:
    ; Default to 8 Mind-Git rollback slots for live --spec-sass / --bench-spec-sass
    cmp     dword [rel g_spec_sass_enabled], 0
    jne     .ss_av_chk
    cmp     dword [rel g_spec_sass_bench], 0
    je      .ssass_cfg_ok
.ss_av_chk:
    cmp     dword [rel g_nvl_vault_slots], 0
    jne     .ssass_cfg_ok
    mov     dword [rel g_nvl_vault_slots], 8
.ssass_cfg_ok:
    cmp     dword [rel g_tp1_mode], 0
    je      .tp1_cfg_ok
    cmp     dword [rel g_df2_ret_cap], 0
    je      .tp1_no_df2r
    lea     rdi, [rel m_err_tp1_df2_ret]
    call    sys_write_str
    jmp     .die
.tp1_no_df2r:
    mov     rdi, [rel cfg_df2_path]
    test    rdi, rdi
    jz      .tp1_no_df2
    ; Fail closed on .gguf drafter path BEFORE touching any GPU (TP=1 requires Diamond safetensors drafter)
    call    str_len
    cmp     rax, 5
    jb      .tp1_chk_df2_ss
    mov     rdi, [rel cfg_df2_path]
    lea     rdi, [rdi + rax - 5]
    lea     rsi, [rel m_sfx_gguf]
    call    str_eq
    test    rax, rax
    jz      .tp1_chk_df2_ss
    lea     rdi, [rel m_err_tp1_df2_gguf]
    call    sys_write_str
    jmp     .die
.tp1_chk_df2_ss:
    mov     eax, [rel g_spec_sass_enabled]
    or      eax, [rel g_spec_sass_bench]
    or      rax, [rel g_spec_sass_tune_path]
    jz      .tp1_no_df2
    lea     rdi, [rel m_err_tp1_df2_ss]
    call    sys_write_str
    jmp     .die
.tp1_no_df2:
    cmp     dword [rel cfg_serve_slots], 2
    jb      .tp1_no_ss
    lea     rdi, [rel m_err_tp1_ss]
    call    sys_write_str
    jmp     .die
.tp1_no_ss:
    cmp     dword [rel g_batch_max], 2
    jb      .tp1_no_bmax
    lea     rdi, [rel m_err_tp1_bmax]
    call    sys_write_str
    jmp     .die
.tp1_no_bmax:
    mov     rax, [rel g_loop_path]
    mov     ecx, [rel g_bench_loop]
    or      rax, rcx
    jz      .tp1_no_loop
    lea     rdi, [rel m_err_tp1_loop]
    call    sys_write_str
    jmp     .die
.tp1_no_loop:
    cmp     dword [rel g_bench_batch], 0
    je      .tp1_no_bbat
    lea     rdi, [rel m_err_tp1_bbat]
    call    sys_write_str
    jmp     .die
.tp1_no_bbat:
    cmp     dword [rel g_bench_jspec], 0
    je      .tp1_no_bjsp
    lea     rdi, [rel m_err_tp1_bjsp]
    call    sys_write_str
    jmp     .die
.tp1_no_bjsp:
    mov     eax, [rel g_hgca_enabled]
    or      eax, [rel g_bench_hgca]
    jz      .tp1_no_hgca
    lea     rdi, [rel m_err_tp1_hgca]
    call    sys_write_str
    jmp     .die
.tp1_no_hgca:
    cmp     dword [rel g_tp_asym_mode], 0
    je      .tp1_no_tpa
    lea     rdi, [rel m_err_tp1_tpa]
    call    sys_write_str
    jmp     .die
.tp1_no_tpa:
    mov     eax, [rel g_vis_n_images]
    or      rax, [rel g_vis_mmproj_path]
    or      rax, [rel g_vis_dump_emb_path]
    jz      .tp1_no_vis
    lea     rdi, [rel m_err_tp1_vis]
    call    sys_write_str
    jmp     .die
.tp1_no_vis:
    cmp     dword [rel g_dlsa_enabled], 0
    je      .tp1_no_dlsa
    lea     rdi, [rel m_err_tp1_dlsa]
    call    sys_write_str
    jmp     .die
.tp1_no_dlsa:
    cmp     dword [rel g_pfx_budget_mib], 0
    je      .tp1_cfg_ok
    lea     rdi, [rel m_err_tp1_pfx]
    call    sys_write_str
    jmp     .die
.tp1_cfg_ok:
    ; Enforce --max-seq <= 262144 unless --kv-fp4-nope is enabled (up to 524288)!
    cmp     dword [rel g_max_seq], 262144
    jbe     .mseq_lim_ok
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .usage
.mseq_lim_ok:
    ; Reject incompatible --loop-adapter + --kv-fp4-nope cleanly (Loop extra-pass KV supports FP16/Q8_0_64)
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .fp4_loop_ok
    cmp     qword [rel g_loop_path], 0
    je      .fp4_loop_ok
    lea     rdi, [rel m_err_fp4_loop]
    call    sys_write_str
    jmp     .die
.fp4_loop_ok:
    ; Early fail-closed validation for opt-in --kv-k8v4 (0 B VRAM allocated on error!)
    cmp     dword [rel g_kv_k8v4], 0
    je      .k8v4_cfg_ok
    mov     eax, [rel g_kv_fp4_nope]
    or      eax, [rel g_kv_fp16_force]
    or      eax, [rel g_kv_fp16q]
    or      eax, [rel cfg_kv_q8_explicit]
    jz      .k8v4_chk_loop
    lea     rdi, [rel m_err_k8v4_kv]
    call    sys_write_str
    jmp     .die
.k8v4_chk_loop:
    cmp     qword [rel g_loop_path], 0
    je      .k8v4_chk_ss
    lea     rdi, [rel m_err_k8v4_loop]
    call    sys_write_str
    jmp     .die
.k8v4_chk_ss:
    cmp     dword [rel cfg_serve_slots], 2
    jb      .k8v4_chk_bmax
    lea     rdi, [rel m_err_k8v4_ss]
    call    sys_write_str
    jmp     .die
.k8v4_chk_bmax:
    cmp     dword [rel g_batch_max], 2
    jb      .k8v4_chk_bbat
    lea     rdi, [rel m_err_k8v4_bmax]
    call    sys_write_str
    jmp     .die
.k8v4_chk_bbat:
    cmp     dword [rel g_bench_batch], 0
    je      .k8v4_chk_bjsp
    lea     rdi, [rel m_err_k8v4_bbat]
    call    sys_write_str
    jmp     .die
.k8v4_chk_bjsp:
    cmp     dword [rel g_bench_jspec], 0
    je      .k8v4_chk_hgca
    lea     rdi, [rel m_err_k8v4_bjsp]
    call    sys_write_str
    jmp     .die
.k8v4_chk_hgca:
    mov     eax, [rel g_bench_hgca]
    or      eax, [rel g_hgca_enabled]
    jz      .k8v4_chk_ret
    lea     rdi, [rel m_err_k8v4_hgca]
    call    sys_write_str
    jmp     .die
.k8v4_chk_ret:
    cmp     dword [rel g_df2_ret_cap], 0
    je      .k8v4_chk_pfx
    lea     rdi, [rel m_err_k8v4_ret]
    call    sys_write_str
    jmp     .die
.k8v4_chk_pfx:
    cmp     dword [rel g_pfx_budget_mib], 0
    je      .k8v4_cfg_ok
    lea     rdi, [rel m_err_k8v4_pfx]
    call    sys_write_str
    jmp     .die
.k8v4_cfg_ok:
    ; Reject incompatible --bench-joint-spec + --df2-retrieve cleanly before loading weights
    cmp     dword [rel g_bench_jspec], 0
    je      .js_ret_ok
    cmp     dword [rel g_df2_ret_cap], 0
    je      .js_ret_ok
    lea     rdi, [rel m_err_js_ret]
    call    sys_write_str
    jmp     .die
.js_ret_ok:
    ; Early fail-closed validation for opt-in --serve-slots 2..4 (< 1 ms, 0 MiB!)
    cmp     dword [rel cfg_serve_slots], 2
    jb      .ss_cfg_ok
    cmp     dword [rel g_serve_mode], 0
    jne     .ss_has_srv
    lea     rdi, [rel m_err_ss_need_srv]
    call    sys_write_str
    jmp     .die
.ss_has_srv:
    cmp     qword [rel cfg_df2_path], 0
    jne     .ss_has_df2
    lea     rdi, [rel m_err_ss_need_df2]
    call    sys_write_str
    jmp     .die
.ss_has_df2:
    cmp     dword [rel g_df2_ret_cap], 0
    je      .ss_no_ret
    lea     rdi, [rel m_err_ss_no_ret]
    call    sys_write_str
    jmp     .die
.ss_no_ret:
    cmp     qword [rel g_loop_path], 0
    je      .ss_no_loop
    lea     rdi, [rel m_err_ss_no_loop]
    call    sys_write_str
    jmp     .die
.ss_no_loop:
    mov     eax, [rel g_kv_fp16_force]
    or      eax, [rel g_kv_fp4_nope]
    jz      .ss_kv_ok
    lea     rdi, [rel m_err_ss_need_q8]
    call    sys_write_str
    jmp     .die
.ss_kv_ok:
    cmp     dword [rel g_bench_jspec], 0
    je      .ss_bjsp_ok
    lea     rdi, [rel m_err_ss_no_bjsp]
    call    sys_write_str
    jmp     .die
.ss_bjsp_ok:
    mov     eax, [rel cfg_serve_slots]
    cmp     [rel g_batch_max], eax
    jae     .ss_cfg_ok
    mov     [rel g_batch_max], eax
.ss_cfg_ok:
    ; Early fail-closed validation for opt-in --attn-dlsa (0 B VRAM allocated on error!)
    cmp     dword [rel g_dlsa_enabled], 0
    je      .dlsa_cfg_ok
    cmp     dword [rel g_kv_fp16_force], 0
    je      .dlsa_chk_fp4
    lea     rdi, [rel m_err_dlsa_fp16]
    call    sys_write_str
    jmp     .die
.dlsa_chk_fp4:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .dlsa_chk_16q
    lea     rdi, [rel m_err_dlsa_fp4]
    call    sys_write_str
    jmp     .die
.dlsa_chk_16q:
    cmp     dword [rel g_kv_fp16q], 0
    je      .dlsa_chk_loop
    lea     rdi, [rel m_err_dlsa_16q]
    call    sys_write_str
    jmp     .die
.dlsa_chk_loop:
    cmp     qword [rel g_loop_path], 0
    je      .dlsa_chk_ss
    lea     rdi, [rel m_err_dlsa_loop]
    call    sys_write_str
    jmp     .die
.dlsa_chk_ss:
    cmp     dword [rel cfg_serve_slots], 2
    jb      .dlsa_force_q8
    lea     rdi, [rel m_err_dlsa_ss]
    call    sys_write_str
    jmp     .die
.dlsa_force_q8:
    mov     dword [rel g_kv_q8], 1
.dlsa_cfg_ok:
    ; 1. Auto-detect Diamond .safetensors dir/file vs GGUF (zero GGUF regression!)
    cmp     qword [rel g_vfp6_dir], 0
    jne     .load_diamond
    cmp     qword [rel cfg_model], 0
    je      .usage
    ; Check stat(cfg_model).st_mode -> S_IFDIR (0040000)
    mov     eax, 4                              ; SYS_stat
    mov     rdi, [rel cfg_model]
    lea     rsi, [rel main_stat_buf]
    syscall
    test    rax, rax
    js      .chk_st_suffix
    mov     eax, [rel main_stat_buf + 24]       ; st_mode on x86-64 Linux struct stat
    and     eax, 0xF000
    cmp     eax, 0x4000                         ; S_IFDIR
    je      .auto_is_diamond
.chk_st_suffix:
    ; Check if cfg_model ends with ".safetensors" (len 12)
    mov     rdi, [rel cfg_model]
    xor     ecx, ecx
.sl_lp:
    cmp     byte [rdi + rcx], 0
    je      .sl_end
    inc     rcx
    jmp     .sl_lp
.sl_end:
    cmp     rcx, 12
    jb      .load_gguf
    lea     rdi, [rdi + rcx - 12]
    lea     rsi, [rel m_suf_st]
    call    str_eq
    test    rax, rax
    jz      .load_gguf
.auto_is_diamond:
    mov     rax, [rel cfg_model]
    mov     [rel g_vfp6_dir], rax
.load_diamond:
    ; Default Q8_0_64 KV ON for Diamond unless --kv-fp16 was explicitly passed!
    cmp     dword [rel g_kv_fp16_force], 0
    jne     .dia_kv_ok
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .dia_kv_ok
    mov     dword [rel g_kv_q8], 1
.dia_kv_ok:
    mov     rdi, [rel g_vfp6_dir]
    call    st_vfp6_load_dir
    test    rax, rax
    jns     .vfp6_loaded
    cmp     dword [rel g_vfp6_meta_err], 0
    je      .die
    lea     rdi, [rel m_err_vfp6_meta]
    call    sys_write_str
    jmp     .die
.vfp6_loaded:
    cmp     dword [rel g_vfp6_v3], 0
    je      .vfp6_chk_v2_msg
    lea     rdi, [rel m_info_vfp6_v3]
    call    sys_write_str
    jmp     .vfp6_ver_ok
.vfp6_chk_v2_msg:
    cmp     dword [rel g_vfp6_i8g64_v2], 0
    je      .vfp6_ver_ok
    lea     rdi, [rel m_info_vfp6_v2]
    call    sys_write_str
.vfp6_ver_ok:
    ; Tokenizer: explicit --tokenizer <gguf> override OR native HF vocab.json + merges.txt!
    mov     rdi, [rel g_tok_gguf_path]
    test    rdi, rdi
    jz      .dia_try_hftok
    call    q38_gguf_load
    test    rax, rax
    js      .die
    mov     qword [rel cfg_has_tok], 1
    jmp     .load_done
.dia_try_hftok:
    mov     rdi, [rel g_vfp6_dir]
    call    hf_load_tokenizer
    test    rax, rax
    js      .load_done
    mov     qword [rel cfg_has_tok], 1
    jmp     .load_done

.load_gguf:
    cmp     dword [rel g_tp1_mode], 0
    je      .load_gguf_go
    lea     rdi, [rel m_err_tp1_gguf]
    call    sys_write_str
    jmp     .die
.load_gguf_go:
    mov     rdi, [rel cfg_model]
    call    q38_gguf_load
    test    rax, rax
    js      .die
    mov     qword [rel cfg_has_tok], 1
.load_done:
    cmp     qword [rel cfg_has_tok], 0
    jne     .eos_ok
    lea     rax, [rel g_ctx]
    mov     qword [rax + CTX_EOS_1], -1
.eos_ok:

    ; 1b. Optional DFlash2 load BEFORE engine init (fail closed on GGUF drafter in --single-card TP=1!)
    mov     rdi, [rel cfg_df2_path]
    test    rdi, rdi
    jz      .no_df2_load
    call    df2_gguf_load
    test    rax, rax
    js      .die
    cmp     dword [rel g_tp1_mode], 0
    je      .no_df2_load
    cmp     dword [rel df2_mode], 0
    jne     .no_df2_load
    lea     rdi, [rel m_err_tp1_df2_gguf]
    call    sys_write_str
    jmp     .die
.no_df2_load:

    ; 1c. Early fail-closed /proc/meminfo admission for explicit --prefix-cache before GPU open
    cmp     dword [rel g_pfx_budget_mib], 0
    je      .pfx_early_adm_ok
    sub     rsp, 16
    xor     edi, edi
    mov     rsi, rsp
    call    meminfo_read_avail_mib
    test    eax, eax
    jns     .pfx_early_chk
    add     rsp, 16
    lea     rdi, [rel m_err_ram_mi]
    call    sys_write_str
    jmp     .die
.pfx_early_chk:
    mov     rdi, [rsp]
    mov     esi, [rel g_host_reserve_mib]
    mov     edx, [rel g_pfx_budget_mib]
    add     rdx, 16
    call    mem_admit_host_mib
    test    eax, eax
    jnz     .pfx_early_pass
    mov     r12, [rsp]
    add     rsp, 16
    lea     rdi, [rel m_err_ram_pfx]
    call    sys_write_str
    mov     edi, [rel g_pfx_budget_mib]
    add     rdi, 16
    call    sys_print_u64
    lea     rdi, [rel m_err_ram_av]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_err_ram_rs]
    call    sys_write_str
    mov     edi, [rel g_host_reserve_mib]
    call    sys_print_u64
    lea     rdi, [rel m_err_ram_end]
    call    sys_write_str
    jmp     .die
.pfx_early_pass:
    add     rsp, 16
.pfx_early_adm_ok:

    ; 2. Initialize Dual-V100 TP=2 Engine + Upload Weights + Compile 64-Layer Graph
    ; When --serve-slots 2..4 is enabled, arm g_bench_jspec across q38_engine_init so
    ; q38_pr4_init runs q38_jspec_preflight_init -> q38_batch_init_engine -> q38_jspec_init(U).
    cmp     dword [rel cfg_serve_slots], 2
    jb      .no_ss_js_arm
    mov     eax, [rel cfg_serve_slots]
    mov     [rel g_bench_jspec], eax
.no_ss_js_arm:
    call    q38_engine_init
    cmp     dword [rel cfg_serve_slots], 2
    jb      .no_ss_js_clr
    mov     dword [rel g_bench_jspec], 0
.no_ss_js_clr:
    test    rax, rax
    js      .die

    ; 2a. Branch to --serve (OpenAI HTTP/SSE Server), --bench-batch, or --bench-hgca if requested!
    cmp     dword [rel g_serve_mode], 0
    je      .chk_bench_batch_mode
    cmp     dword [rel cfg_serve_slots], 2
    jae     .run_serve_conc
    call    serve_run_openai_loop
    jmp     .chk_serve_rc
.run_serve_conc:
    call    serve_run_concurrent_loop
.chk_serve_rc:
    test    rax, rax
    js      .die
    jmp     .exit_ok
.chk_bench_batch_mode:
    cmp     dword [rel g_bench_batch], 0
    je      .chk_bench_jspec_mode
    call    q38_run_bench_batch
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_jspec_mode:
    cmp     dword [rel g_bench_jspec], 0
    je      .chk_bench_hgca_mode
    mov     edi, [rel cfg_n_gen]
    mov     rsi, [rel cfg_has_tok]
    call    q38_run_bench_joint_spec
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_hgca_mode:
    cmp     dword [rel g_bench_hgca], 0
    je      .chk_bench_loop_mode
    call    q38_run_bench_hgca
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_loop_mode:
    cmp     dword [rel g_bench_loop], 0
    je      .chk_bench_pr7_mode
    call    q38_run_bench_loop
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_pr7_mode:
    cmp     dword [rel g_bench_pr7], 0
    je      .chk_bench_nvlv_mode
    call    q38_run_bench_pr7
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_nvlv_mode:
    cmp     dword [rel g_bench_nvl_vault], 0
    je      .chk_bench_ssw_mode
    call    q38_run_bench_nvlink_vault
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_ssw_mode:
    cmp     dword [rel g_bench_spec_swap], 0
    je      .chk_bench_ssass_mode
    call    q38_run_bench_spec_swap
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_bench_ssass_mode:
    cmp     dword [rel g_spec_sass_bench], 0
    je      .chk_ss_tune_mode
    call    sse_run_bench_spec_sass
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.chk_ss_tune_mode:
    mov     rdi, [rel g_spec_sass_tune_path]
    test    rdi, rdi
    jz      .no_pr4_modes
    xor     esi, esi                        ; 0 -> default 64 iters/kernel
    call    sse_tune_offline
    push    rax
    call    q38_pr4_shutdown
    pop     rax
    test    eax, eax
    js      .die
    jmp     .exit_ok
.no_pr4_modes:

    ; 2b. Load & smart-resize --image PPM files (no-op when text-only)
    cmp     dword [rel g_vis_n_images], 0
    je      .no_vis_prep
    call    q38_vision_prepare_images
    test    rax, rax
    js      .die
.no_vis_prep:

    ; Branch: --bench-pp B mode vs normal prompt generation mode!
    mov     r15, [rel cfg_bench_pp]
    test    r15, r15
    jnz     .do_bench_pp

    ; --- Normal Prompt + Generation Mode ---
    mov     rsi, [rel g_prompt_ids_str]
    test    rsi, rsi
    jz      .enc_text_prompt
    ; Parse CSV/whitespace-separated token IDs directly into prompt_buf (up to g_max_seq!)
    xor     r12, r12
    mov     ecx, [rel g_max_seq]
.pid_lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .pid_done
    sub     eax, '0'
    cmp     eax, 9
    ja      .pid_skip
    xor     edx, edx
.pid_dig:
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .pid_store
    imul    rdx, rdx, 10
    add     rdx, rax
    inc     rsi
    jmp     .pid_dig
.pid_store:
    cmp     r12, rcx
    jae     .pid_done
    mov     [prompt_buf + r12*4], edx
    inc     r12
    jmp     .pid_lp
.pid_skip:
    inc     rsi
    jmp     .pid_lp
.pid_done:
    test    r12, r12
    jle     .die
    jmp     .enc_done
.enc_text_prompt:
    cmp     qword [rel cfg_has_tok], 0
    je      .die                                ; need --tokenizer <gguf> or --prompt-ids!
    cmp     dword [rel g_vis_n_images], 0
    jne     .enc_vis_prompt
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, [rel g_max_seq]
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d                            ; think = 0
    mov     r9d, 1                              ; is_first_turn = 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax                            ; n_prompt
    jmp     .enc_done
.enc_vis_prompt:
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, [rel g_max_seq]
    mov     rcx, [rel cfg_raw]
    call    encode_multimodal_prompt
    test    rax, rax
    jg      .enc_vis_ok
    ; FIX5 (alesha-pro/llm.asm#151 40eb00d): explicit [ERR] on multimodal prompt overflow
    lea     rdi, [rel m_err_mmov]
    call    sys_write_str
    jmp     .die
.enc_vis_ok:
    mov     r12, rax
.enc_done:

    cmp     qword [rel cfg_tokens], 0
    je      .no_ptok
    lea     rdi, [rel m_ptok]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_ptok2]
    call    sys_write_str
    xor     ebx, ebx
.pt_pr:
    cmp     rbx, r12
    jge     .pt_pr_done
    mov     edi, [prompt_buf + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    inc     rbx
    jmp     .pt_pr
.pt_pr_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_ptok:

%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_path]
    test    rdi, rdi
    jz      .no_dump_open
    call    sys_openat_wr
    test    rax, rax
    js      .die
    mov     [rel cfg_dump_fd], rax
.no_dump_open:
%endif
    mov     qword [rel cur_rep_idx], 0
.rep_lp:
    cmp     qword [rel cur_rep_idx], 0
    je      .rep_no_rst
    call    q38_engine_reset
    cmp     qword [rel cfg_turn2], 0
    je      .rep_no_rst
    cmp     dword [rel g_vis_n_images], 0
    jne     .rep_reenc_vis
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, [rel g_max_seq]
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax
    jmp     .rep_no_rst
.rep_reenc_vis:
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, [rel g_max_seq]
    mov     rcx, [rel cfg_raw]
    call    encode_multimodal_prompt
    test    rax, rax
    jg      .rep_vis_ok
    lea     rdi, [rel m_err_mmov]
    call    sys_write_str
    jmp     .die
.rep_vis_ok:
    mov     r12, rax
.rep_no_rst:
    call    q38_loop_reset_seq_empty
    cmp     dword [rel g_vis_n_images], 0
    je      .rep_no_vis
    call    q38_vision_encode_all
    test    rax, rax
    js      .die
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_vision_setup_mrope
    test    rax, rax
    js      .die
    ; Print [Vision] timing & cache hit summary
    lea     rdi, [rel m_vis_h1]
    call    sys_write_str
    mov     rax, [rel g_vis_last_ns]
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_vis_h2]
    call    sys_write_str
    mov     edi, [rel g_vis_last_hits]
    call    sys_print_u64
    lea     rdi, [rel m_vis_sl]
    call    sys_write_str
    mov     edi, [rel g_vis_n_images]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h3]
    call    sys_write_str
    mov     edi, [rel g_vis_last_patches]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h4]
    call    sys_write_str
    mov     edi, [rel g_vis_last_merged]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h5]
    call    sys_write_str
    mov     eax, [rel g_vis_rope_delta]
    test    eax, eax
    jns     .rep_vrd_pos
    push    rax
    lea     rdi, [rel m_vis_min]
    call    sys_write_str
    pop     rax
    neg     eax
.rep_vrd_pos:
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel m_vis_end]
    call    sys_write_str
.rep_no_vis:
    mov     qword [rel cur_turn_idx], 0
    xor     ebx, ebx                            ; global pos = 0
.turn_entry:
    cmp     qword [rel cur_turn_idx], 0
    jne     .te_no_sam_rst
    call    q38_sam_reset
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_sam_feed_prompt
    jmp     .te_sam_fed
.te_no_sam_rst:
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    cmp     qword [rel cfg_df2_path], 0
    je      .te_feed_go
    ; Turn 2 prompt_buf[0] is Turn 1's last generated token (already fed via q38_sam_record_commit!)
    add     rdi, 4
    dec     esi
.te_feed_go:
    call    q38_sam_feed_prompt
.te_sam_fed:
    ; Initialize CLI sampler if --temp > 0 or --presence-penalty != 0
    mov     dword [rel g_sampling_active], 0
    movss   xmm0, [rel g_cli_temp]
    movss   [rel g_sampler_cfg + SCFG_TEMPERATURE], xmm0
    movss   xmm1, [rel g_cli_top_p]
    movss   [rel g_sampler_cfg + SCFG_TOP_P], xmm1
    mov     eax, [rel g_cli_top_k]
    mov     [rel g_sampler_cfg + SCFG_TOP_K], eax
    movss   xmm2, [rel g_cli_pres_pen]
    movss   [rel g_sampler_cfg + SCFG_PRESENCE_PENALTY], xmm2
    mov     dword [rel g_sampler_cfg + SCFG_FLAGS], 0
    xorps   xmm3, xmm3
    ucomiss xmm0, xmm3
    ja      .cli_samp_init
    ucomiss xmm2, xmm3
    jp      .cli_samp_skip
    je      .cli_samp_skip
.cli_samp_init:
    mov     rsi, [rel g_cli_seed]
    cmp     dword [rel g_cli_has_seed], 0
    jne     .cli_samp_seed
    call    sys_clock_ns
    mov     rsi, rax
.cli_samp_seed:
    mov     [rel g_sampler_cfg + SCFG_SEED], rsi
    lea     rdi, [rel g_req_rng]
    call    pr7_rng_seed
    lea     rdi, [rel g_presence_bitset]
    call    pr7_presence_reset
    mov     dword [rel g_sampling_active], 1
.cli_samp_skip:
    call    sys_clock_ns
    mov     r13, rax                            ; t0_pp
    xor     ebp, ebp                            ; local offset in prompt_buf = 0
    xor     r14d, r14d                          ; last next_tok
.pp_chk:
    mov     rax, r12
    sub     rax, rbp
    jle     .pp_done
    mov     ecx, 512
    cmp     dword [rel g_tp1_mode], 0
    je      .pp_chk_lim
    mov     ecx, 256
.pp_chk_lim:
    cmp     rax, rcx
    jbe     .pp_sz_ok
    mov     rax, rcx
.pp_sz_ok:
    mov     edx, [rel g_max_seq]
    sub     rdx, rbx
    jle     .pp_done
    cmp     rax, rdx
    jbe     .pp_sz2
    mov     rax, rdx
.pp_sz2:
    ; Both --kv-fp4-nope (g_kv_fp4_nope) and --kv-q8 use native B<=512 FA2 across 0..g_max_seq
    ; with full DF2_TAP_OFF[0..B-1] preserved (no B<=8 prefill fallback needed!).
.pp_sz3:
    ; Looped mode: cap chunk <= 8 (exact DFlash2 tap ingest) & honor causal <think>/<\/think> boundaries!
    lea     rdi, [prompt_buf + rbp*4]
    mov     esi, eax
    call    q38_loop_clip_prefill_chunk
    mov     eax, eax
    mov     ecx, [rel g_sampling_active]
    push    rcx
    mov     dword [rel g_pf_skip_tail], 0
    lea     rdx, [rbp + rax]
    cmp     rdx, r12
    jge     .cli_pp_sm_ok
    mov     dword [rel g_sampling_active], 0
    mov     edx, [rel g_max_seq]
    lea     rcx, [rbx + rax]
    cmp     rcx, rdx
    jge     .cli_pp_sm_ok
    mov     dword [rel g_pf_skip_tail], 1
.cli_pp_sm_ok:
    push    rax
    lea     rdi, [prompt_buf + rbp*4]
    mov     esi, eax
    mov     edx, ebx
    call    q38_forward_batch
    pop     rcx
    pop     rdx
    mov     [rel g_sampling_active], edx
    push    rcx
    test    eax, eax
    js      .die
    mov     r14d, eax
    pop     rax
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .pp_no_dump
    push    rax
    mov     rsi, [rel g_tap_dump_va]
    imul    rdx, rax, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
    pop     rax
.pp_no_dump:
%endif
    ; DFlash2 prefill ingest: final <= C prompt tokens (2048 default, 16384/32768 w/ --df2-retrieve)
    cmp     qword [rel cfg_df2_path], 0
    je      .pp_nodf2
    push    rax
    mov     r8d, 2048
    mov     ecx, [rel g_df2_ret_cap]
    test    ecx, ecx
    jz      .wcap_ok
    mov     r8d, ecx
.wcap_ok:
    mov     rcx, r12
    sub     rcx, r8                             ; win_lo = L - win_cap
    jns     .wlo_ok
    xor     ecx, ecx
.wlo_ok:
    lea     rdx, [rbp + rax]                    ; local chunk_end = l0 + B_chunk
    cmp     rdx, rcx
    jle     .pp_df2_skip
    mov     rdi, rcx
    sub     rdi, rbp                            ; t_skip = win_lo - l0
    jns     .tskip_ok
    xor     edi, edi
.tskip_ok:
    mov     rsi, rax
    sub     rsi, rdi                            ; count = B_chunk - t_skip
    lea     rdx, [rbx + rdi]                    ; global_pos0 = global_c0 + t_skip
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .die
.pp_df2_skip:
    pop     rax
.pp_nodf2:
    add     rbp, rax
    add     rbx, rax
    jmp     .pp_chk
.pp_done:
    call    sys_clock_ns
    sub     rax, r13                            ; pp_ns
    mov     r13, rax

    ; Decode cfg_n_gen tokens (first token already in r14d!)
    xor     ebp, ebp                            ; gen_count = 0
    mov     rax, [rel cfg_n_gen]
    test    rax, rax
    jz      .gen_done
    call    sys_clock_ns
    push    rax                                 ; [rsp] = t0_tg
    mov     r15, [rel cfg_n_gen]

    ; Start background SPEC-SASS GPU 1 SYS_clone worker AFTER prefill so real prompt activations exist
    cmp     dword [rel g_spec_sass_enabled], 0
    je      .ss_no_bg_start
    xor     edi, edi
    call    sse_start
    test    rax, rax
    js      .die
.ss_no_bg_start:

    cmp     qword [rel cfg_df2_path], 0
    je      .gen_lp

    ; --- DFlash2 100%-Lossless Speculative Decode Loop ---
    mov     [gen_buf + rbp*4], r14d
    cmp     dword [rel g_sampling_active], 0
    je      .cli_df2_t1_nm
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.cli_df2_t1_nm:
    mov     edi, r14d
    cmp     qword [rel cfg_has_tok], 0
    je      .skip_tws_1
    call    tok_write_stdout
.skip_tws_1:
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end

    mov     edi, r14d
    call    q38_loop_on_token
    mov     edi, r14d
    call    q38_sam_step_anchor
    mov     edi, ebx
    mov     esi, r14d
    call    q38_df2_begin_decode

.df2_lp:
    ; Compute target token count limit (cfg_n_gen, or cfg_flush_at if active)
    mov     rcx, r15
    mov     rax, [rel cfg_flush_at]
    test    rax, rax
    jz      .df2_lim_ok
    cmp     rax, rcx
    jae     .df2_lim_ok
    mov     rcx, rax
.df2_lim_ok:
    mov     rax, rcx
    sub     rax, rbp                            ; rem = limit - gen_cnt
    jle     .df2_lp_end
    mov     edx, [rel g_max_seq]
    sub     rdx, rbx                            ; max_seq_rem = 4096 - pos
    jle     .df2_lp_end
    cmp     rax, rdx
    jbe     .df2_m1
    mov     rax, rdx
.df2_m1:
    cmp     rax, 8
    jbe     .df2_m2
    mov     rax, 8
.df2_m2:
    push    rcx                                 ; [rsp + 8] = limit
    push    rax                                 ; [rsp + 0] = max_b

    mov     edi, ebx
    mov     esi, eax
    lea     rdx, [rel df2_vids]
    lea     rcx, [rel df2_ttoks]
    call    q38_df2_step
    test    rax, rax
    js      .die

    pop     r9                                  ; max_b (1..8)
    pop     r10                                 ; limit
    mov     r9d, [rel g_df2_last_verify_b]      ; actual verify_B (1..max_b, handles SAM/plain!)
    cmp     dword [rel g_sampling_active], 0
    je      .cli_df2_cnt_ok
    mov     r9d, [rel g_df2_last_prob_n_comm]
.cli_df2_cnt_ok:

    ; Exact lossless greedy acceptance loop (j = 0..max_b-1)
    xor     ecx, ecx                            ; j = 0
    xor     r8d, r8d                            ; a = 0
.df2_acc_lp:
    cmp     rcx, r9
    jge     .df2_acc_done
    lea     rax, [rel df2_ttoks]
    mov     r14d, [rax + rcx*4]                 ; t_new = target_tok[j]
    mov     [gen_buf + rbp*4], r14d
    push    rcx
    push    r8
    push    r9
    push    r10
    cmp     dword [rel g_sampling_active], 0
    je      .cli_df2_nomark
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.cli_df2_nomark:
    mov     edi, r14d
    call    q38_loop_on_token
    mov     edi, r14d
    cmp     qword [rel cfg_has_tok], 0
    je      .skip_tws_2
    call    tok_write_stdout
.skip_tws_2:
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    inc     rbp
    lea     r8d, [ecx + 1]                      ; a = j + 1
    cmp     rbp, r10
    jge     .df2_acc_done
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_acc_done
    cmp     dword [rel g_loop_active], 0
    je      .df2_no_thk_brk
    cmp     dword [rel g_loop_cd_mode], 0
    je      .df2_no_thk_brk
    mov     eax, [rel gg_tok_think_open]
    test    eax, eax
    jg      .df2_to_ok
    mov     eax, 248068
.df2_to_ok:
    cmp     r14d, eax
    je      .df2_acc_done
    mov     eax, [rel gg_tok_think_close]
    test    eax, eax
    jg      .df2_tc_ok
    mov     eax, 248069
.df2_tc_ok:
    cmp     r14d, eax
    je      .df2_acc_done
.df2_no_thk_brk:
    lea     rax, [rcx + 1]
    cmp     rax, r9
    jge     .df2_acc_done
    cmp     dword [rel g_sampling_active], 0
    jne     .cli_df2_acc_nx
    lea     rdx, [rel df2_vids]
    cmp     r14d, [rdx + rax*4]                 ; target_tok[j] == verify_ids[j+1]?
    jne     .df2_acc_done
.cli_df2_acc_nx:
    inc     rcx
    jmp     .df2_acc_lp

.df2_acc_done:
    push    r8
    push    r10
    mov     edi, r8d                            ; a
    mov     esi, ebx                            ; old_pos
    mov     edx, r14d                           ; next_anchor
    call    q38_df2_commit_meta
    pop     r10
    pop     r8
    push    r8
    push    r10
    mov     edi, [rel g_df2_last_mode]
    mov     esi, [rel g_df2_last_k]
    mov     edx, r8d                            ; a_committed
    mov     rcx, [rel g_df2_last_draft_ns]
    mov     r8,  [rel g_df2_last_verify_ns]
    call    q38_sam_on_step_done
    pop     r10
    pop     r8
    push    r8
    push    r10
    lea     rdi, [rel df2_ttoks]
    mov     esi, r8d
    call    q38_sam_record_commit
    pop     r10
    pop     r8
    add     rbx, r8                             ; pos += a

    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_lp_end
    cmp     rbp, r10
    jl      .df2_lp

.df2_lp_end:
    call    q38_df2_flush
    test    rax, rax
    js      .die

    ; If --df2-flush-at stopped early, continue remaining tokens seamlessly in pure B=1!
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    mov     eax, [rel g_max_seq]
    cmp     rbx, rax
    jge     .gen_lp_end
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    inc     rbx

.gen_lp:
    mov     [gen_buf + rbp*4], r14d
    cmp     dword [rel g_sampling_active], 0
    je      .cli_gl_nomark
    lea     rdi, [rel g_presence_bitset]
    mov     esi, r14d
    call    pr7_presence_mark
.cli_gl_nomark:
    mov     edi, r14d
    cmp     qword [rel cfg_has_tok], 0
    je      .skip_tws_3
    call    tok_write_stdout
.skip_tws_3:
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    ; Check EOS & MAX_SEQ=4096 guard
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    mov     eax, [rel g_max_seq]
    cmp     rbx, rax
    jge     .gen_lp_end
    mov     edi, r14d
    call    q38_loop_on_token
    ; Speculative SASS step boundary: poll judge, optional M5 drill, pop/swap champion
    cmp     dword [rel g_spec_sass_enabled], 0
    je      .ss_no_hook
    mov     edi, ebp                        ; step
    mov     esi, ebx                        ; pos
    mov     edx, r14d                       ; next_tok to save in Mind-Git vault
    call    sse_live_step_hook
    test    eax, eax
    js      .die
    cmp     eax, 2                          ; 2 = fault caught -> Mind-Git vault restored!
    jne     .ss_no_hook
    mov     edi, [rel g_sse_last_vault_slot]
    call    mg_vault_get_slot
    test    rax, rax
    jz      .ss_no_hook
    mov     ebx, [rax + 4]                  ; MGS_POS: rewind pos
    mov     ebp, [rax + 8]                  ; MGS_STEP: rewind step
    mov     r14d, [rax + 16]                ; MGS_NEXT_TOK: rewind input token
.ss_no_hook:
    ; Forward next 1 token at pos = rbx
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    cmp     dword [rel g_spec_sass_enabled], 0
    je      .ss_no_probe
    mov     edi, ebp                        ; step
    call    sse_live_probe_after_step
.ss_no_probe:
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .tg_no_dump
    mov     rsi, [rel g_tap_dump_va]
    mov     rdx, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
.tg_no_dump:
%endif
    inc     rbx
    jmp     .gen_lp
.gen_lp_end:
    call    sys_clock_ns
    pop     rcx
    sub     rax, rcx                            ; tg_ns
    push    rax

    lea     rdi, [rel m_nl]
    call    sys_write_str

    cmp     qword [rel cfg_tokens], 0
    je      .no_gtok
    lea     rdi, [rel m_gtok]
    call    sys_write_str
    xor     ecx, ecx
.gt_pr:
    cmp     rcx, rbp
    jge     .gt_done
    push    rcx
    mov     edi, [gen_buf + rcx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    pop     rcx
    inc     rcx
    jmp     .gt_pr
.gt_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_gtok:
    pop     r15                                 ; tg_ns

    ; Print prefill timing
    lea     rdi, [rel m_pp_hdr]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r13
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, r12
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print decode timing if > 1 token generated
    cmp     rbp, 2
    jl      .gen_done
    dec     rbp                                 ; decode steps = gen_count - 1
    lea     rdi, [rel m_tg_hdr]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r15
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, rbp
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r15
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print transparent DFlash2 telemetry if active and steps > 0
    cmp     qword [rel cfg_df2_path], 0
    je      .gen_done
    mov     rax, [rel g_df2_steps]
    test    rax, rax
    jz      .gen_done
    lea     rdi, [rel m_df2_h1]
    call    sys_write_str
    mov     rdi, [rel g_df2_acc_total]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h2]
    call    sys_write_str
    mov     rdi, [rel g_df2_steps]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_acc_total]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h4]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_draft_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h5]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_verify_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h6]
    call    sys_write_str
    mov     eax, [rel g_sam_enabled]
    or      eax, [rel g_spec_auto]
    jz      .chk_ev_tau_log
    lea     rdi, [rel m_sam_h1]
    call    sys_write_str
    mov     rdi, [rel g_sam_steps]
    call    sys_print_u64
    lea     rdi, [rel m_sam_h2]
    call    sys_write_str
    mov     rdi, [rel g_sam_acc_total]
    call    sys_print_u64
    lea     rdi, [rel m_sam_h3]
    call    sys_write_str
    mov     rdi, [rel g_sam_draft_toks]
    call    sys_print_u64
    lea     rdi, [rel m_sam_h4]
    call    sys_write_str
    mov     rdi, [rel g_plain_steps]
    call    sys_print_u64
    lea     rdi, [rel m_nl]
    call    sys_write_str
.chk_ev_tau_log:
    mov     rax, [rel g_ev_tau_steps]
    test    rax, rax
    jz      .gen_done
    lea     rdi, [rel m_evt_h1]
    call    sys_write_str
    mov     rdi, [rel g_ev_tau_steps]
    call    sys_print_u64
    lea     rdi, [rel m_evt_h2]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_ev_tau_b_sum]
    cvtsi2sd xmm1, qword [rel g_ev_tau_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_evt_h3]
    call    sys_write_str
    mov     rdi, [rel g_ev_tau_hist + 0]
    call    sys_print_u64
    lea     rdi, [rel m_evt_cm]
    call    sys_write_str
    mov     rdi, [rel g_ev_tau_hist + 8]
    call    sys_print_u64
    lea     rdi, [rel m_evt_cm]
    call    sys_write_str
    mov     rdi, [rel g_ev_tau_hist + 16]
    call    sys_print_u64
    lea     rdi, [rel m_evt_cm]
    call    sys_write_str
    mov     rdi, [rel g_ev_tau_hist + 24]
    call    sys_print_u64
    lea     rdi, [rel m_evt_h4]
    call    sys_write_str

.gen_done:
    cmp     qword [rel cur_turn_idx], 0
    jne     .turn_all_done
    mov     rdi, [rel cfg_turn2]
    test    rdi, rdi
    jz      .turn_all_done
    mov     eax, [rel g_max_seq]
    sub     eax, 2
    cmp     rbx, rax
    jge     .turn_all_done
    mov     qword [rel cur_turn_idx], 1
    mov     [rel prompt_buf], r14d
    lea     rsi, [rel prompt_buf + 4]
    mov     edx, [rel g_max_seq]
    dec     edx
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    lea     r12, [rax + 1]
    call    q38_loop_reset_seq_empty
    jmp     .turn_entry
.turn_all_done:
    call    q38_loop_print_stats
    call    q38_pr4_shutdown
%ifdef DUMP_GDN_STATE
    mov     rdi, [rel cfg_dst_path]
    test    rdi, rdi
    jz      .no_dst_dump
    call    q38_dump_gdn_state
    test    rax, rax
    js      .die
.no_dst_dump:
%endif
    inc     qword [rel cur_rep_idx]
    mov     rax, [rel cur_rep_idx]
    cmp     rax, [rel cfg_repeat]
    jl      .rep_lp
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .no_dump_close
    call    sys_close
.no_dump_close:
%endif
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
    jmp     .exit_ok

; --- Pure Prefill Benchmark Mode (--bench-pp B --bench-warm W --bench-iters N) ---
.do_bench_pp:
    ; Fill prompt_buf[0..B-1] with deterministic valid token sequence
    ; ("The capital of France is" repeated: [760, 6511, 314, 9338, 369])
    xor     ecx, ecx
.fill_bp:
    cmp     rcx, r15
    jge     .fill_done
    mov     rax, rcx
    xor     edx, edx
    mov     r8, 5
    div     r8
    mov     eax, 760
    cmp     edx, 1
    jne     .f1
    mov     eax, 6511
.f1: cmp    edx, 2
    jne     .f2
    mov     eax, 314
.f2: cmp    edx, 3
    jne     .f3
    mov     eax, 9338
.f3: cmp    edx, 4
    jne     .f4
    mov     eax, 369
.f4:
    mov     [prompt_buf + rcx*4], eax
    inc     rcx
    jmp     .fill_bp
.fill_done:

    ; Warmup runs
    mov     rbx, [rel cfg_bench_wm]
.wm_lp:
    test    rbx, rbx
    jz      .wm_done
    call    q38_engine_reset
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    dec     rbx
    jmp     .wm_lp
.wm_done:

    ; Timed runs
    xor     ebx, ebx
    mov     rbp, [rel cfg_bench_it]
.it_lp:
    cmp     rbx, rbp
    jge     .it_done
    call    q38_engine_reset
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    call    sys_clock_ns
    sub     rax, r13
    mov     r12, rax                            ; elapsed ns

    lea     rdi, [rel m_b_sample]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    lea     rdi, [rel m_b_ns]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_b_tok]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [rel m_nl]
    call    sys_write_str

    inc     rbx
    jmp     .it_lp
.it_done:
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
.exit_ok:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .die
    xor     edi, edi
    call    sys_exit_group

.help:
    lea     rdi, [rel m_usage]
    call    sys_write_str
    xor     edi, edi
    call    sys_exit_group

.usage:
    lea     rdi, [rel m_usage]
    call    sys_write_str
.die:
    call    sse_stop
    mov     edi, 1
    call    sys_exit_group


; ----------------------------------------------------------------------------
; Internal helper: find_img_tag(rdi = str) -> rax = ptr to "<image>" or 0
; ----------------------------------------------------------------------------
find_img_tag:
    mov     rax, rdi
.fit_lp:
    mov     dl, [rax]
    test    dl, dl
    jz      .fit_none
    cmp     dl, '<'
    jne     .fit_nxt
    cmp     byte [rax + 1], 'i'
    jne     .fit_nxt
    cmp     byte [rax + 2], 'm'
    jne     .fit_nxt
    cmp     byte [rax + 3], 'a'
    jne     .fit_nxt
    cmp     byte [rax + 4], 'g'
    jne     .fit_nxt
    cmp     byte [rax + 5], 'e'
    jne     .fit_nxt
    cmp     byte [rax + 6], '>'
    je      .fit_hit
.fit_nxt:
    inc     rax
    jmp     .fit_lp
.fit_none:
    xor     eax, eax
.fit_hit:
    ret

; ----------------------------------------------------------------------------
; Internal helper: emit_one_image_span(rdi = out_cur, rsi = rem_toks, edx = img_idx)
;   -> rax = new out_cur (0 on overflow), rdx = new rem_toks
;   Emits: 248053 (<|vision_start|>), N_m x 248056 (<|image_pad|>), 248054 (<|vision_end|>)
; ----------------------------------------------------------------------------
emit_one_image_span:
    lea     r8, [rel g_vis_img_nm]
    mov     ecx, [r8 + rdx*4]                   ; N_m
    lea     r9d, [ecx + 2]                      ; need N_m + 2 tokens
    cmp     rsi, r9
    jb      .eois_ovf
    mov     dword [rdi], 248053
    add     rdi, 4
    test    ecx, ecx
    jz      .eois_end
.eois_lp:
    mov     dword [rdi], 248056
    add     rdi, 4
    dec     ecx
    jnz     .eois_lp
.eois_end:
    mov     dword [rdi], 248054
    add     rdi, 4
    sub     rsi, r9
    mov     rax, rdi
    mov     rdx, rsi
    ret
.eois_ovf:
    xor     eax, eax
    xor     edx, edx
    ret

; ----------------------------------------------------------------------------
; encode_multimodal_prompt(rdi = user_prompt, rsi = out_buf, edx = max_toks, rcx = is_raw)
;   -> rax = total tokens (or -1 on error)
;   Supports BOTH auto-prepend (no "<image>") and in-place "<image>" replacement
;   in chat mode (raw=0) and raw mode (raw=1), multi-image safe!
; ----------------------------------------------------------------------------
encode_multimodal_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0]=user_str, [rsp+8]=out_base, [rsp+16]=n1, [rsp+24]=P(prefix), [rsp+32]=S(suffix), [rsp+40]=img_i
    sub     rsp, 48
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     r12, rsi                            ; out_cur
    mov     r13d, edx                           ; rem_toks
    mov     qword [rsp + 24], 0                 ; P = 0
    mov     qword [rsp + 32], 0                 ; S = 0
    mov     qword [rsp + 40], 0                 ; img_i = 0

    test    rcx, rcx
    jnz     .emp_ps_done

    ; Probe exact chat template prefix & suffix tokens via "X" vs "Y"
    lea     rdi, [rel m_vis_x]
    lea     rsi, [rel vis_tmp_tok1]
    mov     edx, 64
    xor     ecx, ecx                            ; raw = 0
    xor     r8d, r8d                            ; think = 0
    mov     r9d, 1                              ; is_first_turn = 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .emp_fail
    mov     r14, rax                            ; n1
    mov     [rsp + 16], rax

    lea     rdi, [rel m_vis_y]
    lea     rsi, [rel vis_tmp_tok2]
    mov     edx, 64
    xor     ecx, ecx
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .emp_fail
    mov     r15, rax                            ; n2

    ; Common prefix length P
    xor     ebx, ebx
    lea     r8, [rel vis_tmp_tok1]
    lea     r9, [rel vis_tmp_tok2]
.emp_pref:
    cmp     rbx, r14
    jae     .emp_pref_done
    cmp     rbx, r15
    jae     .emp_pref_done
    mov     eax, [r8 + rbx*4]
    cmp     eax, [r9 + rbx*4]
    jne     .emp_pref_done
    inc     rbx
    jmp     .emp_pref
.emp_pref_done:
    mov     [rsp + 24], rbx                     ; P

    ; Common suffix length S
    xor     ebp, ebp
.emp_suf:
    lea     rax, [rbx + rbp]
    cmp     rax, r14
    jae     .emp_suf_done
    cmp     rax, r15
    jae     .emp_suf_done
    mov     rcx, r14
    dec     rcx
    sub     rcx, rbp
    mov     rdx, r15
    dec     rdx
    sub     rdx, rbp
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rdx*4]
    jne     .emp_suf_done
    inc     ebp
    jmp     .emp_suf
.emp_suf_done:
    mov     [rsp + 32], rbp                     ; S

    ; Emit prefix tokens vis_tmp_tok1[0..P-1]
    cmp     r13, rbx
    jb      .emp_fail
    xor     ecx, ecx
.emp_ep:
    cmp     rcx, rbx
    jae     .emp_ep_done
    mov     eax, [r8 + rcx*4]
    mov     [r12], eax
    add     r12, 4
    dec     r13
    inc     rcx
    jmp     .emp_ep
.emp_ep_done:
.emp_ps_done:

    ; Check if user prompt contains "<image>"
    mov     rdi, [rsp + 0]
    call    find_img_tag
    test    rax, rax
    jnz     .emp_has_tags

    ; Case A: No "<image>" -> prepend all images before user text
    xor     ebx, ebx
    mov     ebp, [rel g_vis_n_images]
.emp_pre_img:
    cmp     ebx, ebp
    jae     .emp_pre_txt
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     ebx
    jmp     .emp_pre_img
.emp_pre_txt:
    mov     rdi, [rsp + 0]
    cmp     byte [rdi], 0
    je      .emp_emit_suf
    call    str_len
    mov     rdi, [rsp + 0]
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    jmp     .emp_emit_suf

.emp_has_tags:
    ; Case B: Replace each "<image>" in-place up to g_vis_n_images; keep any extra "<image>" literal!
    mov     r14, [rsp + 0]                      ; cur_str
.emp_tag_lp:
    mov     edx, [rsp + 40]                     ; img_i
    cmp     edx, [rel g_vis_n_images]
    jae     .emp_tag_tail                       ; all images placed -> encode remainder verbatim (literal extra <image>!)
    mov     rdi, r14
    call    find_img_tag
    test    rax, rax
    jz      .emp_tag_tail
    mov     r15, rax                            ; match_ptr
    mov     rbx, r15
    sub     rbx, r14                            ; seg_len
    test    rbx, rbx
    jz      .emp_tag_ins
    mov     rdi, r14
    mov     rsi, rbx
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
.emp_tag_ins:
    mov     edx, [rsp + 40]                     ; img_i
    mov     rdi, r12
    mov     rsi, r13
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     qword [rsp + 40]
    lea     r14, [r15 + 7]                      ; skip "<image>"
    jmp     .emp_tag_lp

.emp_tag_tail:
    cmp     byte [r14], 0
    je      .emp_tag_rem
    mov     rdi, r14
    call    str_len
    mov     rdi, r14
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
.emp_tag_rem:
    ; Append any remaining --image flags not matched by "<image>" tags
    mov     ebx, [rsp + 40]
    mov     ebp, [rel g_vis_n_images]
.emp_rem_lp:
    cmp     ebx, ebp
    jae     .emp_emit_suf
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     ebx
    jmp     .emp_rem_lp

.emp_emit_suf:
    mov     rbp, [rsp + 32]                     ; S
    test    rbp, rbp
    jz      .emp_ok
    cmp     r13, rbp
    jb      .emp_fail
    mov     rcx, [rsp + 16]                     ; n1
    sub     rcx, rbp                            ; n1 - S
    lea     r8, [rel vis_tmp_tok1]
    xor     edx, edx
.emp_es:
    cmp     rdx, rbp
    jae     .emp_ok
    lea     rax, [rcx + rdx]
    mov     eax, [r8 + rax*4]
    mov     [r12], eax
    add     r12, 4
    dec     r13
    inc     rdx
    jmp     .emp_es

.emp_ok:
    mov     rax, r12
    sub     rax, [rsp + 8]
    shr     rax, 2
    jmp     .emp_ret
.emp_fail:
    mov     rax, -1
.emp_ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: find_vis_special(rdi = str) -> rax = ptr to <|vision_*|>/<|image_pad|>/<|video_pad|> or 0
; ----------------------------------------------------------------------------
find_vis_special:
    push    rbx
    push    rsi
    mov     rbx, rdi
.fvs_lp:
    mov     al, [rbx]
    test    al, al
    jz      .fvs_none
    cmp     al, '<'
    jne     .fvs_nxt
    cmp     byte [rbx + 1], '|'
    jne     .fvs_nxt
    lea     rsi, [rel m_vs_ip]
    mov     ecx, 13
    mov     rdi, rbx
    cld
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_st]
    mov     ecx, 16
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_en]
    mov     ecx, 14
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_vp]
    mov     ecx, 13
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
.fvs_nxt:
    inc     rbx
    jmp     .fvs_lp
.fvs_hit:
    mov     rax, rbx
    pop     rsi
    pop     rbx
    ret
.fvs_none:
    xor     eax, eax
    pop     rsi
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_encode_plain_seg(rdi = src, rsi = seg_len, rdx = out_cur, rcx = rem_toks)
;   -> rax = new out_cur (0 on error), rdx = new rem_toks
;   1. Zero-alloc fast path via vis_seg_buf for seg_len <= 65535; dynamic mmap for >65535 (no truncation!).
;   2. Neutralizes literal <|image_pad|>/<|vision_start|>/<|vision_end|>/<|video_pad|> inside plain user
;      text by splitting right after '<' so exact characters are preserved as plain BPE tokens.
; ----------------------------------------------------------------------------
vis_encode_plain_seg:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0]=buf_base, [rsp+8]=mmap_len (0 if static vis_seg_buf)
    sub     rsp, 24
    mov     r12, rdx                            ; out_cur
    mov     r13, rcx                            ; rem_toks
    test    rsi, rsi
    jz      .veps_ok_noop
    mov     r14, rdi                            ; src
    mov     r15, rsi                            ; seg_len
    cmp     r15, 65535
    ja      .veps_mmap
    lea     rbx, [rel vis_seg_buf]
    mov     qword [rsp + 8], 0
    jmp     .veps_copy
.veps_mmap:
    lea     rdi, [r15 + 1]
    mov     [rsp + 8], rdi
    call    sys_mmap_anon
    cmp     rax, -4095
    jae     .veps_fail_nomap
    mov     rbx, rax
.veps_copy:
    mov     [rsp + 0], rbx
    cld
    mov     rdi, rbx
    mov     rsi, r14
    mov     rcx, r15
    rep     movsb
    mov     byte [rdi], 0

    ; Encode [rbx..] splitting right after '<' on any literal vision special token
    mov     rbp, rbx                            ; cur
.veps_lp:
    cmp     byte [rbp], 0
    je      .veps_done
    mov     rdi, rbp
    call    find_vis_special
    test    rax, rax
    jz      .veps_tail
    mov     r14, rax                            ; hit ('<' of <|...|>)
    mov     byte [r14 + 1], 0                   ; terminate right after '<' (prev byte was '|')
    mov     rdi, rbp
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, 1                              ; raw = 1
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    mov     byte [r14 + 1], '|'                 ; restore '|'
    test    rax, rax
    js      .veps_fail
    sub     r13, rax
    shl     rax, 2
    add     r12, rax
    lea     rbp, [r14 + 1]                      ; resume at "|image_pad|>..."
    jmp     .veps_lp
.veps_tail:
    mov     rdi, rbp
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, 1
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    js      .veps_fail
    sub     r13, rax
    shl     rax, 2
    add     r12, rax
.veps_done:
    mov     rsi, [rsp + 8]
    test    rsi, rsi
    jz      .veps_ok
    mov     rdi, [rsp + 0]
    call    sys_munmap
.veps_ok:
    mov     rax, r12
    mov     rdx, r13
    jmp     .veps_ret
.veps_ok_noop:
    mov     rax, r12
    mov     rdx, r13
    jmp     .veps_ret
.veps_fail:
    mov     rsi, [rsp + 8]
    test    rsi, rsi
    jz      .veps_fail_nomap
    mov     rdi, [rsp + 0]
    call    sys_munmap
.veps_fail_nomap:
    xor     eax, eax
    xor     edx, edx
.veps_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; parse_f32_arg(rdi = cstr) -> xmm0 = f32, edx = 1 if valid else 0
parse_f32_arg:
    push    rbx
    xorpd   xmm0, xmm0
    xor     ebx, ebx
    xor     edx, edx
    movzx   eax, byte [rdi]
    cmp     al, '-'
    jne     .pf_int
    mov     ebx, 1
    inc     rdi
.pf_int:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .pf_dot
    inc     edx
    mulsd   xmm0, [rel pf_d_10]
    cvtsi2sd xmm1, eax
    addsd   xmm0, xmm1
    inc     rdi
    jmp     .pf_int
.pf_dot:
    cmp     byte [rdi], '.'
    jne     .pf_fin
    inc     rdi
    movsd   xmm2, [rel pf_d_01]
.pf_frac:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .pf_fin
    inc     edx
    cvtsi2sd xmm1, eax
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1
    mulsd   xmm2, [rel pf_d_01]
    inc     rdi
    jmp     .pf_frac
.pf_fin:
    cmp     byte [rdi], 0
    jne     .pf_bad
    test    edx, edx
    jz      .pf_bad
    test    ebx, ebx
    jz      .pf_ok
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0
    movsd   xmm0, xmm1
.pf_ok:
    cvtsd2ss xmm0, xmm0
    mov     edx, 1
    pop     rbx
    ret
.pf_bad:
    xor     edx, edx
    pop     rbx
    ret
section .rodata
m_err_fp4_loop: db "[ERR] --kv-fp4-nope is not supported with --loop-adapter (use default Q8_0_64 or --kv-fp16).", 10, 0
m_info_vfp6_v2:  db "[INFO] Diamond format: v2 (i8g64 0x4800/-9.0h, scale_shift=128)", 10, 0
m_info_vfp6_v3:  db "[INFO] Diamond format: v3 (hybrid INT3 g=128 + V100-FP6 / INT4 g=64 embed)", 10, 0
m_err_vfp6_meta: db "[ERR] Unsupported or inconsistent diamond-vfp6 __metadata__ (supported: v1 scale_shift=1.0, v2 scale_shift=128.0, v3 hybrid).", 10, 0
align 8
pf_d_10:    dq 10.0
pf_d_01:    dq 0.1
section .text

; Strict unsigned decimal u64 parser: rejects empty strings, non-digits, and u64 overflow.
; Input: rdi = NUL-terminated string. Output: rax = value, edx = 1 ok / 0 invalid.
main_parse_u64_strict:
    xor     eax, eax
    xor     ecx, ecx
    mov     r8d, 10
    test    rdi, rdi
    jz      .bad
.lp:
    movzx   r9d, byte [rdi]
    test    r9b, r9b
    jz      .done
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .bad
    mul     r8
    test    rdx, rdx
    jnz     .bad
    add     rax, r9
    jc      .bad
    inc     ecx
    inc     rdi
    jmp     .lp
.done:
    test    ecx, ecx
    jz      .bad
    mov     edx, 1
    ret
.bad:
    xor     eax, eax
    xor     edx, edx
    ret

%include "hf_tokenizer.inc"
%include "http_openai.inc"
%include "serve_runtime.inc"
%include "serve_concurrent.inc"
