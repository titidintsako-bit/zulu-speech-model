#!/usr/bin/env bash
# Fetch the TinyASR Rust runtime, the Telegram train scripts and one float32
# checkpoint. Nothing is trained or published.
#
# Usage:
#   scripts/fetch_upstream.sh                 # runtime + train + bn checkpoint
#   scripts/fetch_upstream.sh --no-checkpoint # skip the 258 MiB weights file
#   PACK=nl-sv-no-da-is-af scripts/fetch_upstream.sh
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UP="$ROOT/upstream"
PACK="${PACK:-bn}"
WITH_CKPT=1
for arg in "$@"; do
  case "$arg" in
    --no-checkpoint) WITH_CKPT=0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$UP"

# 1. Rust runtime (sparse checkout: skip the 38 model packs, about 1.3 GB).
if [ ! -d "$UP/tinyasr-runtime/.git" ]; then
  echo "== Cloning dkaraush/tinyasr (runtime only) =="
  git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/dkaraush/tinyasr.git "$UP/tinyasr-runtime"
  git -C "$UP/tinyasr-runtime" sparse-checkout set --skip-checks src include Cargo.toml README.md LICENSE
else
  echo "== Runtime already present: $UP/tinyasr-runtime =="
fi

# 2. Telegram train scripts, READMEs and one float32 checkpoint folder.
if command -v hf >/dev/null 2>&1; then HF=(hf); elif command -v huggingface-cli >/dev/null 2>&1; then HF=(huggingface-cli); else
  echo "Need the Hugging Face CLI: pip install 'huggingface_hub[cli]'" >&2
  exit 1
fi

INCLUDE=(
  "train/*"
  "checkpoints/README.md"
  "checkpoints/manifest.json"
  "checkpoints/float32/$PACK/config.json"
  "checkpoints/float32/$PACK/tokens.json"
  "checkpoints/float32/$PACK/model.safetensors"
  "checkpoints/float32/$PACK/model.dequantized.safetensors"
  "checkpoints/float32/$PACK/tokenizer/*"
)
if [ "$WITH_CKPT" -eq 0 ]; then
  # Drop the large weights from the include list.
  KEEP=()
  for p in "${INCLUDE[@]}"; do
    case "$p" in
      *model.safetensors|*model.dequantized.safetensors) ;;
      *) KEEP+=("$p") ;;
    esac
  done
  INCLUDE=("${KEEP[@]}")
fi

ARGS=()
for pattern in "${INCLUDE[@]}"; do ARGS+=(--include "$pattern"); done

echo "== Downloading TinyASR files for pack '$PACK' (checkpoint: $WITH_CKPT) =="
"${HF[@]}" download TelegramMessenger/TinyASR \
  "${ARGS[@]}" \
  --local-dir "$UP/TinyASR"

echo "== Done =="
echo "Runtime:    $UP/tinyasr-runtime"
echo "Train code: $UP/TinyASR/train"
echo "Checkpoint: $UP/TinyASR/checkpoints/float32/$PACK"
