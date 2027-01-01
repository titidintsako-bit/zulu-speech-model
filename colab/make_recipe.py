#!/usr/bin/env python3
"""Copy the upstream Zapformer recipe and adjust it for a free Colab T4 (16 GB).

Changes from train/recipes/zapformer_c6.json:
  use-bf16: 0, use-fp16: 1   (T4 does not support bfloat16; upstream recipe uses bf16)
  num-workers: 2             (Colab has 2 CPU cores)
Only these keys change. Everything else stays as upstream.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-duration", type=int, default=120,
                   help="max seconds of audio per batch (smaller = less GPU memory)")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    cfg = json.loads(a.src.read_text())
    args = cfg["args"]
    args["use-bf16"] = 0
    args["use-fp16"] = 1
    args["num-workers"] = a.workers
    cfg["t4_max_duration"] = a.max_duration  # passed on the command line by run.py

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {a.out}: use-bf16=0, use-fp16=1, num-workers={a.workers}; "
          f"pass --max-duration {a.max_duration} to finetune.sh")


if __name__ == "__main__":
    main()
