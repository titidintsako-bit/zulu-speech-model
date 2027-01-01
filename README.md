# isiZulu speech-to-text with TinyASR

This project builds an isiZulu speech-to-text (STT) model that runs on a normal
computer and on a phone, with no internet connection.

It uses **TinyASR**, a small open-source speech model from Telegram. The runtime
that runs the model is already written in Rust. This project does not rewrite
that runtime. It builds a new isiZulu **model file** for it.

Status: **setup only**. No training has run yet. No GPU has been used yet.

## What is TinyASR?

TinyASR is a family of small speech recognition models. Each model is a file of
about 30 to 38 MiB. The file holds two parts:

- an **encoder** (Zapformer v10) that turns sound into patterns,
- a **decoder** (TDT) that turns patterns into letters and words.

TinyASR ships 38 model packs that cover 75 languages. Each pack is a small file
named like `bn.tzf.gz`. The Rust library `tinyasr` loads that file and prints
text.

isiZulu is **not** in those 38 packs. The only African packs are Amharic and
Afrikaans. So we must make a new pack.

## What does "fine-tune" mean here?

Training a speech model from zero needs thousands of hours of audio and many
GPUs. Fine-tuning is cheaper: we start from a model that already learned to hear
speech, and we train it a little more on isiZulu. Telegram released the full
float32 checkpoints (the full-size weights before compression) for every pack.
We use one of those as the starting point.

After fine-tuning, we compress the model to 4-bit and export it as `zu.tzf.gz`.
Then the normal Rust runtime can load it.

We follow the same recipe that Lapkei Labs used for Swahili
(`lapkeilabs/tinyasr-sw`, Apache 2.0). We do not copy their data.

## The steps in order

1. **Find isiZulu speech data** with text transcripts, and check the licence of
   each source. See `docs/PLAN.md`.
2. **Choose one spelling standard** for the text, and clean the text.
3. **Split the data** into train, validation and test. No speaker and no clip
   may appear in two splits.
4. **Fine-tune** a starting checkpoint. This needs a GPU.
5. **Measure quality** with WER and CER on the test split.
6. **Export** to `.tzf.gz` and run it with the Rust runtime.
7. **Later:** add more data (radio, podcasts, labelled by a teacher model),
   and use quantization-aware training to keep the file small.

## First commands

Run these from the project folder:

```bash
make check        # check Python, Rust, ffmpeg and disk space
make fetch        # download the TinyASR runtime, train scripts and bn checkpoint
make dry-run      # print the exact fine-tune command, train nothing
make eval-selftest  # test the WER/CER script on two fake samples
```

No local GPU? Start on free Google Colab with the notebooks in `colab/`.
Read `docs/COLAB.md` first.

Read `make dry-run` output before any real run. It shows the exact command.
Nothing trains until we remove `--dry-run`.

## Repository layout

| Path | What it is |
| --- | --- |
| `docs/PLAN.md` | Goal, stages, data sources found, what needs a GPU, open gaps |
| `docs/DATA.md` | How to record and label isiZulu clips well |
| `scripts/check_env.sh` | Checks Python, Rust, ffmpeg, GPU |
| `scripts/fetch_upstream.sh` | Fetches TinyASR runtime, train code and a checkpoint |
| `scripts/dry_run_finetune.sh` | Runs the documented fine-tune command with `--dry-run` |
| `scripts/eval_wer_cer.py` | Scores a folder of wav/txt pairs with WER and CER |
| `rust/tinyasr-cli/` | Small Rust command-line tool to run a `.tzf` model |
| `docs/COLAB.md` | How to run the work on free Google Colab (T4, 16 GB) |
| `colab/` | Four Colab notebooks (setup, tokenizer, fine-tune, evaluate/export) and their helper scripts |
| `Makefile` | Short names for the commands above |

## Glossary

- **Model**: here, one `.tzf.gz` file of weights plus its tokenizer. It is what
  the Rust runtime loads to recognize speech.
- **Weights**: the numbers inside the model that were learned during training.
- **Checkpoint**: a saved copy of the weights during training. The "float32
  checkpoints" from Telegram are full-precision copies used to fine-tune or
  re-export. They are about 258 MiB each, not the 30 MiB runtime files.
- **Fine-tune**: continue training an existing model on new data, with a small
  learning rate, instead of training from zero.
- **Tokenizer**: the list of text pieces (about 1,024) the model can output. Each
  language pack has its own tokenizer. The text must be written the same way
  the tokenizer expects.
- **Dataset**: a set of audio clips with matching text transcripts.
- **WER** (word error rate): the percentage of words that are wrong. Lower is
  better. `WER = (substitutions + deletions + insertions) / reference words`.
- **CER** (character error rate): the same measure, counted per character. It is
  useful for isiZulu because one word can be long.
- **Quantization**: storing the weights with fewer bits (4-bit instead of
  32-bit) so the file is small. QAT (quantization-aware training) trains with
  this compression switched on, so quality stays close.
- **Speaker-disjoint split**: train, validation and test use different speakers,
  so the model cannot memorize a person's voice.
- **GPU**: a graphics card used to train models. Fine-tuning and QAT need one.

## Licence

The TinyASR runtime and models are Apache 2.0. Our scripts are for this project.
Check the licence of every dataset before you use it.
