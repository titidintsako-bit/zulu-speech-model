#!/usr/bin/env bash
# Print the documented TinyASR fine-tune command (train/finetune.sh --dry-run).
# Trains nothing and creates no experiment directory.
#
# Paths to the isiZulu data do not need to exist for a dry-run.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UP="$ROOT/upstream"
PACK="${PACK:-bn}"
TRAIN_DIR="$UP/TinyASR/train"
CKPT_DIR="$UP/TinyASR/checkpoints/float32/$PACK"

if [ ! -f "$TRAIN_DIR/finetune.sh" ]; then
  echo "Missing $TRAIN_DIR/finetune.sh. Run: make fetch" >&2
  exit 1
fi
if [ ! -f "$CKPT_DIR/config.json" ]; then
  echo "Missing $CKPT_DIR/config.json. Run: make fetch" >&2
  exit 1
fi

# Where the isiZulu files will live (placeholders for the dry-run).
DATA_DIR="${DATA_DIR:-$ROOT/data/zu}"
TOK_DIR="${TOK_DIR:-$UP/zu-tokenizer/tok_zu}"   # to be built by train_tokenizer.py
INIT_CKPT="${INIT_CKPT:-$CKPT_DIR/model.safetensors}"

case "$INIT_CKPT" in
  *model.dequantized.safetensors) PARTIAL=(--partial-init) ;;
  *) PARTIAL=() ;;
esac

echo "== Dry-run: isiZulu fine-tune command =="
echo "Base pack:  $PACK"
echo "Tokenizer:  $TOK_DIR  (NEW isiZulu tokenizer; see docs/PLAN.md gap 2)"
echo "Note: data files below are placeholders; --dry-run does not open them."
echo

EXP_DIR="$ROOT/exp/zu-finetune" \
INIT_CKPT="$INIT_CKPT" \
TOK_DIR="$TOK_DIR" \
MIX_JSON="$DATA_DIR/mix.json" \
DEV_CUTS="$DATA_DIR/valid.jsonl.gz" \
MODEL_LANGS=zu \
GPUS=0 \
CONFIG="$TRAIN_DIR/recipes/zapformer_c6.json" \
bash "$TRAIN_DIR/finetune.sh" --dry-run "${PARTIAL[@]}" "$@"
