#!/usr/bin/env python3
"""Download a small isiZulu slice of FLEURS (google/fleurs, config zu_za, CC BY 4.0).

FLEURS raw audio is stored in one tar.gz per split. This script streams the tar
and stops as soon as it has the first N usable clips, so only a small part of
the archive is read (the first 40 train clips are about 35 MB of the 2.4 GB
train archive).

Writes 16 kHz mono WAV files plus:
  <out>/wav/<split>/<id>.wav
  <out>/wav/<split>/<id>.txt         (transcription, keeps casing and punctuation)
  <out>/<split>.jsonl                (audio path relative to the jsonl, text, id)
  <out>/train_text.txt               (train transcripts only, one per line)
  <out>/eval_zu/<id>.wav + <id>.txt  (held-out clips for scripts/eval_wer_cer.py)

Run it again with the same arguments: finished clips are skipped.
"""
import argparse
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/zu_za"
SPLIT_TAR = {"train": "train.tar.gz", "validation": "dev.tar.gz", "test": "test.tar.gz"}
SPLIT_DIR = {"train": "train", "validation": "dev", "test": "test"}


def read_tsv(split: str):
    """Return {file_stem: transcription} for a split."""
    url = f"{BASE}/{SPLIT_DIR[split]}.tsv"
    with urllib.request.urlopen(url) as r:
        text = r.read().decode("utf-8")
    rows = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue  # header line
        fname, transcription = parts[1], parts[2].strip()
        if not fname.endswith(".wav") or not transcription:
            continue
        rows[Path(fname).stem] = transcription
    return rows


def stream_clips(split: str, want: int, out: Path, max_sec: float):
    import numpy as np
    import soundfile as sf

    texts = read_tsv(split)
    wav_dir = out / "wav" / split
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    done_rows = []
    if (out / ("valid.jsonl" if split == "validation" else f"{split}.jsonl")).exists():
        name = "valid.jsonl" if split == "validation" else f"{split}.jsonl"
        rows = [json.loads(l) for l in (out / name).open(encoding="utf-8")]
        done_rows = list(rows)

    found = {r["id"]: r for r in rows}
    need = want - len(found)
    if need <= 0:
        print(f"{split}: already have {len(found)} clips, nothing to download")
        return rows

    url = f"{BASE}/audio/{SPLIT_TAR[split]}"
    grabbed = 0
    scanned = 0
    with urllib.request.urlopen(url) as resp:
        tar = tarfile.open(fileobj=resp, mode="r|gz")
        for member in tar:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            scanned += 1
            stem = Path(member.name).stem
            clip_id = f"fleurs_{stem}"
            if clip_id in found or stem not in texts:
                continue
            raw = tar.extractfile(member).read()
            try:
                data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            except Exception as e:
                print(f"WARNING cannot read {member.name}: {e}")
                continue
            if data.ndim > 1:
                data = data.mean(axis=1)
            dur = len(data) / sr
            if sr != 16000 or dur < 0.5 or dur > max_sec:
                continue
            sf.write(str(wav_dir / f"{clip_id}.wav"), np.asarray(data, dtype="float32"),
                     16000, subtype="PCM_16")
            (wav_dir / f"{clip_id}.txt").write_text(texts[stem] + "\n", encoding="utf-8")
            row = {"audio": f"wav/{split}/{clip_id}.wav", "text": texts[stem], "id": clip_id}
            found[clip_id] = row
            grabbed += 1
            if grabbed % 10 == 0:
                print(f"{split}: {len(found)}/{want} clips (scanned {scanned} files)", flush=True)
            if len(found) >= want:
                break
        tar.close()

    # keep the order: earlier rows first, then newly grabbed rows
    ordered = done_rows + [r for k, r in found.items() if r not in done_rows]
    print(f"{split}: {len(ordered)} clips ({grabbed} new, scanned {scanned} tar members)")
    return ordered


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-clips", type=int, default=40)
    p.add_argument("--dev-clips", type=int, default=10)
    p.add_argument("--test-clips", type=int, default=60)
    p.add_argument("--max-sec", type=float, default=29.0)
    args = p.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    for split, want in (("train", args.train_clips), ("validation", args.dev_clips), ("test", args.test_clips)):
        if want <= 0:
            continue
        jsonl_name = "valid.jsonl" if split == "validation" else f"{split}.jsonl"
        rows = stream_clips(split, want, out, args.max_sec)
        (out / jsonl_name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    # Tokenizer training text: all FLEURS zu_za train-split transcripts.
    # 1024 BPE pieces need more text than the small audio slice has, so we use
    # the full train.tsv (only text, about 1.7 MB). Validation and test text is
    # never used for the tokenizer.
    all_train = list(read_tsv("train").values())
    (out / "train_text.txt").write_text("".join(t + "\n" for t in all_train), encoding="utf-8")
    print(f"tokenizer text: {len(all_train)} lines from FLEURS zu_za train.tsv -> train_text.txt")

    eval_dir = out / "eval_zu"
    eval_dir.mkdir(exist_ok=True)
    test_rows = [json.loads(l) for l in (out / "test.jsonl").open(encoding="utf-8")]
    for r in test_rows:
        src_wav = out / r["audio"]
        src_txt = src_wav.with_suffix(".txt")
        dst_wav = eval_dir / src_wav.name
        dst_txt = eval_dir / src_txt.name
        if not dst_wav.exists():
            dst_wav.write_bytes(src_wav.read_bytes())
        if not dst_txt.exists():
            dst_txt.write_bytes(src_txt.read_bytes())
    print(f"eval folder: {len(test_rows)} wav/txt pairs -> {eval_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
