#!/usr/bin/env python3
"""Create two tiny fake wav/txt pairs so `make eval-selftest` can check the scorer."""
import wave
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "data" / "selftest"
out.mkdir(parents=True, exist_ok=True)

for clip_id, ref, hyp in (
    ("demo_0001", "Sawubona, unjani?", "sawubona njani"),
    ("demo_0002", "Ngiyabonga kakhulu.", "ngiyabonga kakhulu"),
):
    wav_path = out / f"{clip_id}.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)  # 1 s of silence
    (out / f"{clip_id}.txt").write_text(ref + "\n", encoding="utf-8")
    hyps = out / "hyp"
    hyps.mkdir(exist_ok=True)
    (hyps / f"{clip_id}.txt").write_text(hyp + "\n", encoding="utf-8")

print(f"wrote {out}")
