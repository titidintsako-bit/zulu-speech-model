#!/usr/bin/env bash
# Check the tools this project needs. Prints OK / MISSING for each.
set -u

fail=0
ok()   { printf 'OK        %s\n' "$1"; }
miss() { printf 'MISSING   %s\n' "$1"; fail=1; }
warn() { printf 'WARN      %s\n' "$1"; }

echo "== Environment check =="

if command -v python3 >/dev/null 2>&1; then
  ok "python3: $(python3 --version 2>&1)"
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    ok "python3 >= 3.10"
  else
    warn "python3 is older than 3.10"
  fi
  for mod in jiwer soundfile sentencepiece numpy; do
    if python3 -c "import $mod" >/dev/null 2>&1; then
      ok "python module: $mod"
    else
      miss "python module: $mod (pip install jiwer soundfile sentencepiece numpy)"
    fi
  done
else
  miss "python3 (install Python 3.10 or newer)"
fi

if command -v cargo >/dev/null 2>&1; then
  ok "cargo: $(cargo --version)"
  ok "rustc: $(rustc --version)"
else
  miss "Rust toolchain (install from https://rustup.rs)"
fi

if command -v git >/dev/null 2>&1; then
  ok "git: $(git --version)"
else
  miss "git"
fi

if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg: $(ffmpeg -version 2>/dev/null | head -1)"
else
  warn "ffmpeg not found (needed to convert audio to 16 kHz mono WAV)"
fi

if command -v hf >/dev/null 2>&1 || command -v huggingface-cli >/dev/null 2>&1; then
  ok "huggingface hf CLI (or huggingface-cli)"
else
  miss "hf CLI (pip install 'huggingface_hub[cli]')"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  ok "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -2)"
  warn "Training needs PyTorch with CUDA, k2, and icefall (see train/README.md)"
else
  warn "no NVIDIA GPU found (not needed for setup, evaluation or export)"
fi

avail=$(df -Pk . 2>/dev/null | awk 'NR==2 {print int($4/1024/1024)}')
if [ -n "${avail:-}" ]; then
  echo "INFO      free disk next to project: ${avail} GiB"
  if [ "$avail" -lt 10 ]; then warn "less than 10 GiB free; one float32 checkpoint is about 258 MiB"; fi
fi

echo "== Done =="
exit "$fail"
