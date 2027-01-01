# Data guide: recording and labelling isiZulu clips

Good data matters more than a big model. A few clean hours beat many noisy
ones. Follow these rules for any clip we record ourselves.

## Before you record

- Get **consent** from every speaker. Write it down: full name or ID, date,
  what the audio will be used for (training an isiZulu speech model), and the
  licence the speaker agrees to. Keep the signed form or a recorded "yes".
  A speaker must be an adult, or have a guardian's consent.
- Decide the **spelling standard** first (see `docs/PLAN.md`, stage b). Every
  labeler must use the same rules.
- Give each speaker a **speaker ID** (for example `spk_004`). Never use the
  real name in file names. We need the ID to keep one speaker in only one
  split.

## How to record

- **Quiet room.** No TV, music, fans or traffic. Close the window. Soft
  furniture helps.
- **One speaker per clip.** No second voice, no laughter from others.
- **Microphone**: a phone or USB microphone is fine. Hold it about a hand
  wide from the mouth. Do not touch the microphone during a clip.
- **Format**: 16 kHz, mono, WAV. Most recorders save 44.1 or 48 kHz; convert
  later with ffmpeg:

  ```bash
  ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le output.wav
  ```

- **Clip length**: 5 to 20 seconds. One short phrase or two. Longer clips are
  harder to check and label.
- **Speech**: normal speed and normal volume. Leave about half a second of
  silence at the start and end. Do not cut words at the edges.
- **Content**: cover daily topics (greetings, family, health, money, transport,
  school, humour), and mix read speech with free speech.

## How to label

- Write the **exact words** you hear, in the chosen spelling standard.
- Keep **capitalisation and punctuation** as TinyASR expects them (the
  training transcripts keep both; the evaluation script removes them for
  scoring).
- Write numbers as words if the speaker says them as words.
- Do not "fix" the speaker's grammar or dialect. Write what was said.
- If you cannot hear a word clearly, do not guess. Mark the clip for review
  or throw it away.
- A **first-language isiZulu speaker** must check every transcript. One
  reviewer per project, or a small team that agrees on the rules.

## File naming

Use this pattern, with the speaker ID and a running number:

```
spk_004_0001.wav
spk_004_0001.txt
```

- Lowercase letters, digits and underscores only. No spaces.
- The `.txt` file holds the transcript in UTF-8, one line.
- Keep one `metadata.csv` with: file id, speaker id, duration, topic, read or
  spontaneous, date, labeler, consent reference.
- Keep the folder structure `data/own/<split>/` so a clip never moves between
  train, validation and test.

## Quality checks before using the data

- Every WAV is 16 kHz and mono (`ffprobe file.wav`).
- Duration is 0.5 to 30 s. The training script rejects other lengths.
- Every WAV has a matching TXT, and the TXT is not empty.
- Remove exact duplicates and clips that appear in more than one split.
- Check that split speakers do not overlap (`metadata.csv`).
- Listen to 20 random clips. If more than 1 in 10 has noise or a wrong
  transcript, fix the workflow.
