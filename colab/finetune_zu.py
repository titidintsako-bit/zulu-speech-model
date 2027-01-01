#!/usr/bin/env python3
"""Fine-tune the isiZulu pack on Colab, with resume support.

Fresh run: calls upstream train/finetune.sh with the bn float32 checkpoint and
the isiZulu tokenizer in <work>/tokenizers/zu/tokenizer.model.
Resume: if <work>/exp/<name>/ already has checkpoints, it replays the exact
trainer command that run.py saved in launch.json, starting from the newest
checkpoint-<N>.pt (model + optimizer state). It does not redo finished steps.

Usage:
  python3 colab/finetune_zu.py --work /content/drive/MyDrive/tinyasr-zu \
      --steps 200 --max-duration 120 --save-every 25
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zu_colab import latest_checkpoint  # noqa: E402


def env_base(work: Path):
    env = os.environ.copy()
    train = work / "tinyasr-zu/upstream/TinyASR/train"
    env["TRAINING_ROOT"] = str(train / "support")
    paths = [str(train / "support"), str(train / "support" / "tdt")]
    icefall = work / "icefall"
    if icefall.is_dir():
        paths.insert(0, str(icefall))
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(paths + ([old] if old else []))
    env.setdefault("LHOTSE_DUR_TOL", "30.0")
    env.setdefault("NCCL_NVLS_ENABLE", "0")
    env.setdefault("OMP_NUM_THREADS", "1")
    env["CUDA_VISIBLE_DEVICES"] = env.get("GPUS", "0")
    return env


def fresh(work: Path, args):
    repo = work / "tinyasr-zu"
    train = repo / "upstream/TinyASR/train"
    ckpt = repo / f"upstream/TinyASR/checkpoints/float32/{args.pack}/model.safetensors"
    exp = work / "exp" / args.exp_name
    if not ckpt.is_file():
        sys.exit(f"Missing checkpoint {ckpt}. Run colab/01_setup.ipynb (make fetch) first.")
    if not (work / "tokenizers/zu/tokenizer.model").is_file():
        sys.exit("Missing tokenizer. Run colab/02_tokenizer.ipynb first.")
    env = env_base(work)
    env.update({
        "EXP_DIR": str(exp),
        "INIT_CKPT": str(ckpt),
        "TOK_DIR": str(work / "tokenizers"),
        "MIX_JSON": str(work / "data/zu/mix.json"),
        "DEV_CUTS": str(work / "data/zu/valid.jsonl.gz"),
        "MODEL_LANGS": "zu",
        "GPUS": env.get("GPUS", "0"),
        "START_STEP": "1000",
        "END_STEP": str(1000 + args.steps),
        "COOLDOWN_STEPS": str(max(1, min(args.steps, args.cooldown))),
        "CONFIG": str(work / "recipes/zapformer_c6_t4.json"),
    })
    cmd = ["bash", str(train / "finetune.sh"),
           "--max-duration", str(args.max_duration),
           "--save-every", str(args.save_every)]
    print("FRESH RUN")
    print(shlex.join(cmd))
    print("EXP_DIR=" + env["EXP_DIR"])
    if args.print_command:
        return 0
    return subprocess.run(cmd, env=env).returncode


def resume(work: Path, args, ckpt):
    exp = work / "exp" / args.exp_name
    launch = exp / "launch.json"
    if not launch.is_file():
        sys.exit(f"Cannot resume: {launch} is missing. The first run did not start properly.")
    info = json.loads(launch.read_text())
    cmd = list(info["command"])
    step, path = ckpt
    env = env_base(work)
    env.update(info.get("environment", {}))
    env["CUDA_VISIBLE_DEVICES"] = env.get("GPUS", "0")

    end_step = step + args.steps
    cooldown = max(1, min(args.steps, args.cooldown))
    updates = {
        "--start-batch": str(step),
        "--v5-max-steps": str(end_step),
        "--v5-steps-per-epoch": str(end_step),
        "--v5-cooldown": f"{end_step - cooldown},{cooldown},1e-5",
        "--save-every-n": str(args.save_every),
    }
    for key, value in updates.items():
        if key in cmd:
            cmd[cmd.index(key) + 1] = value
        else:
            cmd.extend([key, value])
    print(f"RESUME from {path.name} at step {step}, running {args.steps} more steps to {end_step}")
    print(shlex.join(cmd))
    if args.print_command:
        return 0
    cwd = Path(info.get("command", [None, ""])[1]).resolve().parent
    return subprocess.run(cmd, cwd=str(cwd), env=env).returncode


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path("/content/drive/MyDrive/tinyasr-zu"))
    p.add_argument("--exp-name", default="zu-finetune")
    p.add_argument("--pack", default="bn", help="base float32 checkpoint (fresh runs only)")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--max-duration", type=int, default=120,
                   help="max seconds of audio per batch; 120 is conservative for 16 GB")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--cooldown", type=int, default=50)
    p.add_argument("--print-command", action="store_true")
    args = p.parse_args()

    work = args.work
    exp = work / "exp" / args.exp_name
    ckpt = latest_checkpoint(exp)
    if ckpt is not None:
        return resume(work, args, ckpt)
    if exp.exists() and any(exp.iterdir()):
        sys.exit(f"{exp} is not empty but has no checkpoint-<N>.pt. "
                 f"Check its log or move it away, then retry.")
    return fresh(work, args)


if __name__ == "__main__":
    sys.exit(main())
