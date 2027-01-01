SHELL := /bin/bash
PYTHON ?= python3
PACK ?= bn

.PHONY: help check fetch dry-run eval-selftest eval cli

help:
	@echo "make check          check Python, Rust, ffmpeg, hf CLI, GPU, disk"
	@echo "make fetch          fetch TinyASR runtime, train scripts, $(PACK) float32 checkpoint"
	@echo "make dry-run        print the isiZulu fine-tune command (trains nothing)"
	@echo "make eval-selftest  test the WER/CER script on fake samples"
	@echo "make eval DIR=...   score a wav/txt folder (needs --hyp-dir or CLI args, see script)"
	@echo "make cli            build rust/tinyasr-cli (needs cargo)"

check:
	bash scripts/check_env.sh

fetch:
	PACK=$(PACK) bash scripts/fetch_upstream.sh

dry-run:
	PACK=$(PACK) bash scripts/dry_run_finetune.sh

eval-selftest:
	$(PYTHON) scripts/make_selftest.py
	$(PYTHON) scripts/eval_wer_cer.py data/selftest --hyp-dir data/selftest/hyp --show-errors 5

eval:
	$(PYTHON) scripts/eval_wer_cer.py $(DIR) $(ARGS)

cli:
	cargo build --release --manifest-path rust/tinyasr-cli/Cargo.toml
