#!/usr/bin/env python3
"""Score a folder of isiZulu wav/txt pairs with WER and CER.

Folder layout:
    clips/ID.wav   audio, 16 kHz mono (checked and reported)
    clips/ID.txt   reference transcript (UTF-8)

Where the hypothesis comes from:
  * --hyp-dir DIR   DIR/ID.txt holds the model output (preferred for tests)
  * --cli PATH --model FILE --vad FILE --lang CODE
                    run the Rust CLI on each WAV to get the hypothesis

Normalisation (same as the Swahili reference evaluation):
  Unicode NFC, lowercase, punctuation removed, whitespace collapsed.

Example:
  python3 scripts/eval_wer_cer.py data/eval_fleurs \
      --cli rust/tinyasr-cli/target/release/tinyasr-cli \
      --model exports/zu.tzf --vad upstream/silero_vad.onnx --lang zu
"""
import argparse
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def run_cli(args, wav: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hyp.txt"
        cmd = [args.cli, "--lang", args.lang, "--model", args.model,
               "--vad", args.vad, "--wav", str(wav), "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return out.read_text(encoding="utf-8").strip()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="folder with ID.wav and ID.txt pairs")
    p.add_argument("--hyp-dir", type=Path, help="folder with ID.txt model outputs")
    p.add_argument("--cli", type=Path, help="path to the tinyasr-cli binary")
    p.add_argument("--model", type=Path, help="uncompressed .tzf model file")
    p.add_argument("--vad", type=Path, help="uncompressed silero_vad.onnx file")
    p.add_argument("--lang", default="zu", help="language code in the model pack")
    p.add_argument("--show-errors", type=int, default=10, help="print N worst clips")
    args = p.parse_args()

    try:
        import jiwer
    except ImportError:
        print("Missing jiwer. Run: pip install jiwer soundfile", file=sys.stderr)
        return 1
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    if args.hyp_dir is None:
        missing = [n for n, v in (("--cli", args.cli), ("--model", args.model),
                                  ("--vad", args.vad)) if v is None]
        if missing:
            p.error("give --hyp-dir, or " + ", ".join(missing))
        for name, path in (("--cli", args.cli), ("--model", args.model), ("--vad", args.vad)):
            if not path.exists():
                p.error(f"{name} not found: {path}")

    wavs = sorted(args.folder.glob("*.wav"))
    if not wavs:
        p.error(f"no .wav files in {args.folder}")

    refs, hyps, ids, skipped, bad_audio = [], [], [], [], []
    for wav in wavs:
        clip_id = wav.stem
        ref_path = wav.with_suffix(".txt")
        if not ref_path.exists():
            skipped.append(clip_id)
            continue
        if sf is not None:
            info = sf.info(str(wav))
            if info.samplerate != 16000 or info.channels != 1:
                bad_audio.append(f"{clip_id} ({info.samplerate} Hz, {info.channels} ch)")
        ref = ref_path.read_text(encoding="utf-8").strip()
        if args.hyp_dir is not None:
            hyp_path = args.hyp_dir / f"{clip_id}.txt"
            if not hyp_path.exists():
                skipped.append(clip_id)
                continue
            hyp = hyp_path.read_text(encoding="utf-8").strip()
        else:
            hyp = run_cli(args, wav)
        if not normalize(ref):
            skipped.append(clip_id)
            continue
        refs.append(ref)
        hyps.append(hyp)
        ids.append(clip_id)

    if not refs:
        p.error("no scorable pairs found (each .wav needs a non-empty .txt)")

    # Global WER/CER over all clips (corpus level), and per-clip errors.
    refs_n = [normalize(r) for r in refs]
    hyps_n = [normalize(h) for h in hyps]
    wer = jiwer.wer(refs_n, hyps_n)
    cer = jiwer.cer(refs_n, hyps_n)

    per_clip = []
    for cid, r, h in zip(ids, refs_n, hyps_n):
        per_clip.append((jiwer.wer(r, h) if r else 0.0, cid, r, h))
    per_clip.sort(reverse=True)

    print(f"clips scored : {len(refs)}")
    if skipped:
        print(f"clips skipped: {len(skipped)} (no .txt or empty transcript): {', '.join(skipped[:5])}")
    if bad_audio:
        print(f"WARNING not 16 kHz mono: {len(bad_audio)} clips, e.g. {bad_audio[0]}")
    print(f"WER          : {wer * 100:.2f} %")
    print(f"CER          : {cer * 100:.2f} %")
    if args.show_errors > 0:
        print(f"\nWorst {min(args.show_errors, len(per_clip))} clips:")
        for w, cid, r, h in per_clip[:args.show_errors]:
            print(f"  {w * 100:6.1f}%  {cid}")
            print(f"    ref: {r}")
            print(f"    hyp: {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
