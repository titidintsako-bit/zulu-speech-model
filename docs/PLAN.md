# Plan: an isiZulu TinyASR pack

## Goal

Build a small isiZulu speech-to-text model that runs offline with the TinyASR
Rust runtime: a `zu.tzf.gz` pack of about 30 to 38 MiB, exported from a
fine-tuned Telegram float32 checkpoint. Score it with WER and CER on public
held-out isiZulu data.

Scope now: setup only. No training, no GPU spend, no publishing.

We follow the base recipe of Lapkei Labs' Swahili model
(`lapkeilabs/tinyasr-sw`, Apache 2.0): same base weights and runtime,
evaluation first, cleaning and deduplication, a fixed spelling standard,
volume augmentation, hotword biasing for names. Later stages: extra data, a
teacher model that labels unlabelled radio and podcast audio, then 4-bit QAT.
We do not copy their Swahili data. We do not promise a leaderboard place:
Swahili had several public evaluation sets; isiZulu may have fewer.

## Stages

GPU = needs an NVIDIA GPU. CPU = can run on a laptop.

### (a) Find isiZulu speech data — CPU

List every candidate with hours, speakers, licence and access. Sources checked
in January 2027:

| Source | Hours (as found) | Licence | Access / notes |
| --- | --- | --- | --- |
| **Swivuriso / ZA-African Next Voices** (`dsfsi-anv/za-african-next-voices`, config `zul`) | isiZulu 502.9 h, 59,115 clips, 482 speakers; scripted + unscripted | CC BY 4.0 | HF, gated (accept conditions). 48 kHz mono WAV. Splits are speaker-disjoint: train 85%, dev 5%, dev_test 5%, test 5% (reserved; locked). Use restriction: no TTS, voice cloning or voice synthesis. Paper: arXiv 2512.02201. |
| **NCHLT isiZulu Speech Corpus** (SADiLaR, hdl 20.500.12185/275) | SADiLaR record: about 56 h, with an 8-speaker test suite. NCHLT paper (2014): isiZulu baseline 157.2 h, 210 speakers (98 M / 112 F). The two figures differ; confirm on download. | CC BY 3.0 | SADiLaR repository. Prompted read speech. |
| **NCHLT isiZulu Auxiliary Speech Corpus** (SADiLaR, hdl 20.500.12185/517) | Files: `zul-aux1.zip` 7.63 GB, `zul-aux2.zip` 2.65 GB. Hours not read. | CC BY 3.0 | SADiLaR repository. XML transcripts. |
| **African Speech Technology isiZulu Speech Corpus** (SADiLaR) | One zip, 569 MB. Hours not read. | CC BY 2.5 ZA | SADiLaR repository. Read speech. |
| **CSIR SAMA Speech Corpus Manual Datasets** (SADiLaR, hdl 20.500.12185/689) | isiZulu included. Podcast MP3s, auto-segmented and auto-transcribed. | Check on the SADiLaR item | Auto transcripts are noisy. Check licence and quality before use. |
| **FLEURS** `zu_za` (`google/fleurs`) | Card: 4.07k rows for `zu_za`; about 10 h train per language. Dev/test speakers differ from train. | CC BY 4.0 | HF, open. Clean read speech. Good as an evaluation set. |
| **Mozilla Common Voice Scripted Speech 27.0, Zulu** (`zu`) | 223 clips, 0.34 h recorded, 0.04 h validated | CC0 | Mozilla Data Collective (email needed). Too small to train; usable as a tiny check only. Do not re-host. |
| **IsiZulu Second Language Learner Speech Corpus** (Mozilla Data Collective) | 2,493 teacher + 9,639 learner recordings | CC BY-SA 4.0 | Learner pronunciation corpus. Not suitable as an ASR training base; it forbids voice cloning and similar use. |
| **AfriSpeech-200** (`intronhealth/afrispeech-200`) | Columns `zulu` (1,794 clips, 52 speakers) and `isizulu` (1,048 clips, 48 speakers). | CC BY-NC-SA 4.0 (per benchmark listing) | **Not isiZulu-language audio.** It is English read by African accents, grouped by speaker accent. Do not use as isiZulu speech without checking the transcripts. |
| **AfriSpeech** `african-speech-public_v1` | 142 languages, 2,267.9 h total | Check dataset card | Whether isiZulu is one of the 142 subsets was not verified. |
| **AfriVoice** (`DigitalUmuganda/AfriVoice`) | Shona, Lingala, Fulani, Malagasy | CC BY 4.0 | No isiZulu. Not usable. |

Open questions for stage (a): exact licence of SAMA, exact hours of NCHLT
auxiliary and AST corpora, and the quality of Swivuriso unscripted transcripts.

### (b) Spelling standard and text normalisation — CPU

Pick one written standard for isiZulu (for example the SADiLaR/NCHLT
orthography, conjunctive writing). Write down the rules: casing, punctuation,
numbers, English loanwords, names. Clean all transcripts with the same script.
Build the training text file for the tokenizer from the training split only.

### (c) Split train / validation / test — CPU

Split by speaker, not by clip. No speaker may appear in two splits. Check for
duplicate audio and duplicate transcripts across splits (deduplicate). Keep a
separate, untouched test set. Prefer using an existing public test split
(FLEURS `zu_za` test, Swivuriso `dev_test`) as a held-out set that training
never sees.

### (d) Fine-tune a starting checkpoint — **GPU**

Start from a Telegram float32 checkpoint (the documented example uses `bn`,
an original float32 Zapformer v10 checkpoint with 1,024-token tokenizer).
Train on the isiZulu train split, watch validation loss, average the last
checkpoints. See "Open gaps" for the tokenizer question.

### (e) Evaluate WER and CER — CPU (GPU optional)

Run the model on held-out 16 kHz mono WAV with reference text. Score with
`jiwer` after the same normalisation: Unicode NFC, lowercase, remove
punctuation, collapse whitespace. Report WER and CER per test set. Use
`scripts/eval_wer_cer.py`.

### (f) Export `.tzf.gz` and run with Rust — CPU for export and run; QAT step is GPU

Export with `train/qat_and_export.sh` (averages checkpoints, short INT4 QAT,
exports with `train/export_tzf_zapformer.py`). Check streaming and full-context
output against the float32 checkpoint. Run the exported file with the Rust
runtime (see `rust/tinyasr-cli/`).

### (g) Later stages — **GPU**

- More data: Swivuriso full set, NCHLT, extra South African sources.
- Volume augmentation (`LogPerturbVolume` style) for quiet and loud microphones.
- Hotword biasing for names (TinyASR `ContextGraph`).
- Teacher-model pseudo-labelling of unlabelled radio and podcast audio, with
  deduplication against the test sets.
- Final 4-bit QAT to reach the 30 to 38 MiB file size.

## What we read from upstream

- `TelegramMessenger/TinyASR` model card (Hugging Face): 38 ASR packs, 75
  languages, Apache 2.0, float32 checkpoints and train scripts listed.
- `train/README.md` on Hugging Face: environment, data JSONL format,
  `prepare_cuts.py`, `train_tokenizer.py`, `train/finetune.sh --dry-run`,
  `train/qat_and_export.sh`, export scripts.
- `checkpoints/README.md`: 40 models with float32 checkpoints, `model.safetensors`
  (original) or `model.dequantized.safetensors` (expanded from INT4),
  `config.json`, `tokens.json`, `tokenizer/`, `manifest.json`.
- `train/finetune.sh`, `train/run.py`, `train/train_tokenizer.py`,
  `train/prepare_cuts.py`, `train/recipes/zapformer_c6.json` (tokenizer_size
  1024), `checkpoints/float32/bn/config.json`.
- `lapkeilabs/tinyasr-sw` model card on Hugging Face: the Swahili recipe.

## Open gaps and findings

1. **No Rust command-line tool upstream.** GitHub
   `TelegramMessenger/TinyASR` returns 404: the repo lives on Hugging Face.
   `dkaraush/tinyasr` is a Rust library with a C API (no `src/main.rs`, no
   `examples/`). There is no upstream CLI. We added a small one in
   `rust/tinyasr-cli/`. The crate `tinyasr` 0.1.0 is on crates.io.
2. **A new language needs a new tokenizer.** `train/README.md` says: when
   fine-tuning an existing pack, keep its exact tokenizer; when training a
   **new model**, train one SentencePiece block per language
   (`train/train_tokenizer.py --text training_text.txt --output-dir tok/zu
   --size 1024`). No released checkpoint has an isiZulu tokenizer. The docs
   also say to copy and edit the recipe JSON if the vocabulary size changes,
   and that `--partial-init` loads matching tensors while new training-only
   heads start fresh. The docs do **not** say how to swap a new tokenizer and
   new language code into an existing checkpoint, or whether the base
   checkpoint must be a multi-language one. This must be tested before stage
   (d). The dry-run uses the `bn` tokenizer path only to show the command
   shape.
   Found in January 2027 by reading `upstream/TinyASR/train/support/v5tok.py`:
   it loads each language block from `{TOK_DIR}/<lang>/tokenizer.model` and
   asserts the piece size equals `V5_TOK_SIZE` (1024). The released `bn`
   checkpoint stores its tokenizer as
   `checkpoints/float32/bn/tokenizer/tok_bn/tokenizer.model`, so its
   directory name does not match its language code (`bn`). To reuse that
   tokenizer you need `V5_TOK_ALIAS="bn:tok_bn"`; a new isiZulu tokenizer
   must sit at `{TOK_DIR}/zu/tokenizer.model`. Multi-language checkpoints
   use language-code folders (`en`, `ru`, `uk`) or `tok_germanic` for
   `nl-sv-no-da-is-af`. The 10-step load test in `colab/02_tokenizer.ipynb`
   tests this open gap on a free Colab T4.
3. **Which starting checkpoint?** The documented example uses `bn` (original
   float32, single language, Zapformer v10). `nl-sv-no-da-is-af` is
   dequantized (needs `--partial-init`). The docs do not say which base
   transfers best to a new language.
4. **Language code for the runtime.** The exported pack must carry the isiZulu
   language tag so `tinyasr` can select it. How the runtime registers a new
   single-language pack tag was not checked yet.
5. **Not opened:** GitHub `lapkeilabs/tinyasr-sw` (404; the model card on
   Hugging Face was read); Common Voice Zulu data (behind Mozilla Data
   Collective, email needed; figures come from the MDC page); SADiLaR corpus
   files (hours come from repository records and the NCHLT paper, not from
   downloaded audio); AfriSpeech `african-speech-public_v1` language list
   (truncated in the page we read).
6. **This sandbox** has Python 3.12 and ffmpeg, but no Rust toolchain and no
   GPU. `make check` reports what a machine has.
7. **Colab notebooks** in `colab/` and `docs/COLAB.md` are written but not
   run end to end: there is no Colab account and no GPU here. Local tests
   cover the helper scripts, tokenizer training, recipe copy and the
   fine-tune command print (fresh and resume). The load test, the T4
   fine-tune, the export and the Rust CLI run are untested.
