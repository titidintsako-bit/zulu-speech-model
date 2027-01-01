# Run on Google Colab (free T4, 16 GB)

This guide runs the isiZulu work on a free Google Colab GPU. There are four
notebooks in `colab/`. Run them in order. The commands in the notebooks and in
this guide are the same.

## What a free Colab gives you, and what it does not

- **GPU:** usually a T4 with 16 GB. It is not guaranteed. The first cell of
  notebook 01 prints the GPU name. If there is no GPU, use **Runtime > Change
  runtime type > T4 GPU**.
- **Session time:** a session can end at any time, often before 12 hours.
  Google does not publish the limits. When a session ends, the notebook
  disconnects. You must mount Drive and run the cells again.
- **Browser tab:** keep it open while a job runs. If you close it, the job
  stops.
- **Paid units:** this guide uses none. Do not turn on paid Colab units.
- **T4 and precision:** a T4 does not support bfloat16. The upstream recipe uses
  bfloat16, so `colab/make_recipe.py` writes a T4 copy with `use-bf16: 0` and
  `use-fp16: 1`.
- **Where work is saved:** everything that must survive is in Google Drive at
  `/content/drive/MyDrive/tinyasr-zu`, called `WORK` below. A clone of this git
  repo is at `$WORK/tinyasr-zu`.

## One-time setup in Colab

1. **Git repo URL.** The code is in the private repo
   `https://github.com/titidintsako-bit/zulu-speech-model`. Notebook 01 writes
   `$WORK/config.sh` with `OUR_REPO_URL` already set to this URL. You do not
   need to edit it.
2. **GitHub read token (needed to clone the private repo).** Get a token with
   read access to this repo from github.com/settings/tokens. In Colab, click
   the key icon on the left, add a secret named `GH_TOKEN`, and paste the
   token. The notebook reads it from Colab secrets and never prints it. No
   token is written in any file in this repo.
3. **Hugging Face token (optional, for backups).** Get a token with write
   access from huggingface.co/settings/tokens. In Colab, add a secret named
   `HF_TOKEN` and paste the token.
4. **Backup repo name.** In `config.sh`, set `HF_REPO` to
   `<your-hf-account>/tinyasr-zu`. The notebooks create it as a **private**
   repo on the first backup. If you leave the placeholder, backups print
   `SKIPPED: ...` and the rest still runs.

## Notebook order

| Notebook | What it does | Rough time |
| --- | --- | --- |
| `colab/01_setup.ipynb` | Check GPU, mount Drive, clone repo, fetch TinyASR train scripts and the `bn` checkpoint, install packages | 5 to 10 min |
| `colab/02_tokenizer.ipynb` | Download a small FLEURS `zu_za` slice, train the isiZulu tokenizer, build cuts and recipe, run a 10-step load test | 5 to 10 min |
| `colab/03_finetune.ipynb` | Fine-tune 200 steps with resume support | depends on the GPU |
| `colab/04_evaluate_export.ipynb` | Build the Rust tool, export `zu.tzf.gz`, run it, score WER and CER | 5 to 15 min |

Each notebook starts with two cells: mount Drive, then read `HF_TOKEN` and
`GH_TOKEN` from Colab secrets. Run them first after every cut session.

## 01 Setup

Open `colab/01_setup.ipynb`. Run the cells from top to bottom.

1. Check the GPU and mount Drive.
2. Run the config cell. `OUR_REPO_URL` is already set to the repo URL.
3. Clone or update the repo:

```bash
if [ -f /content/.gh_token ]; then
  CLONE_URL="https://x-access-token:$(cat /content/.gh_token)@github.com/titidintsako-bit/zulu-speech-model.git"
else
  CLONE_URL="$OUR_REPO_URL"
fi
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" remote set-url origin "$CLONE_URL"
  git -C "$REPO" pull --ff-only
else
  git clone "$CLONE_URL" "$REPO"
fi
git -C "$REPO" remote set-url origin "$OUR_REPO_URL"
ls "$REPO/colab"
```

4. Fetch the TinyASR train scripts and the `bn` checkpoint (258 MiB):

```bash
cd "$REPO"
bash scripts/fetch_upstream.sh
ls -l "$REPO/upstream/TinyASR/checkpoints/float32/bn"
```

5. Install packages. k2 is not on PyPI; `k2utils install k2` picks a wheel for
   the torch and CUDA in this session. `kaldifeat` is optional.

```bash
WORK=/content/drive/MyDrive/tinyasr-zu
REPO="$WORK/tinyasr-zu"
TRAIN="$REPO/upstream/TinyASR/train"
pip install -q -r "$TRAIN/requirements.txt"
pip install -q jiwer k2utils soundfile
k2utils install k2
k2utils install kaldifeat || echo "kaldifeat install failed (optional, continuing)"
if [ ! -d "$WORK/icefall/.git" ]; then
  git clone --depth 1 https://github.com/k2-fsa/icefall.git "$WORK/icefall"
fi
pip install -q -e "$WORK/icefall" --no-deps
```

The import check at the end of the cell must show `OK` for torch, torchaudio,
k2, lhotse, sentencepiece, safetensors, soundfile and tensorboard.

6. Optional: test the Hugging Face backup with a small text file.

## 02 Tokenizer and load test

Open `colab/02_tokenizer.ipynb`.

### FLEURS slice

```bash
python3 "$REPO/colab/prep_fleurs_zu.py" --out "$WORK/data/zu" --train-clips 40 --dev-clips 10 --test-clips 60
wc -l "$WORK/data/zu/train.jsonl" "$WORK/data/zu/valid.jsonl" "$WORK/data/zu/test.jsonl" "$WORK/data/zu/train_text.txt"
```

FLEURS `zu_za` is CC BY 4.0. The script streams the split tar files and stops
after the first N clips, so it reads about 35 MB of the 2.4 GB train archive.
It writes 16 kHz mono WAV files, JSONL files, `train_text.txt` and the folder
`eval_zu/` with 60 held-out clips for scoring. Run the cell again and it skips
finished clips.

### Train the tokenizer (1,024 pieces)

```bash
TOKENIZER="$WORK/tokenizers/zu/tokenizer.model"
if [ -f "$TOKENIZER" ]; then
  echo "tokenizer already trained: $TOKENIZER"
else
  python3 "$REPO/upstream/TinyASR/train/train_tokenizer.py" --text "$WORK/data/zu/train_text.txt" --output-dir "$WORK/tokenizers/zu" --size 1024
fi
ls -l "$TOKENIZER"
```

The text is the full FLEURS `zu_za` train transcripts (2,858 lines). 40 clips
do not give enough text for 1,024 pieces: the tokenizer script fails with
`Vocabulary size too high (1024)`. Validation and test text is never used.

The next cell encodes all train text and three sample sentences and prints the
number of unknown pieces (`<unk>`).

### Cuts, mix file and T4 recipe

```bash
cd "$DATA"
if [ ! -f train.jsonl.gz ] || [ ! -f mix.json ]; then
  python3 "$TRAIN/prepare_cuts.py" --input train.jsonl --lang zu --out-cuts train.jsonl.gz --out-mix mix.json
else
  echo "train cuts already built: $DATA/train.jsonl.gz"
fi
if [ ! -f valid.jsonl.gz ]; then
  python3 "$TRAIN/prepare_cuts.py" --input valid.jsonl --lang zu --out-cuts valid.jsonl.gz
else
  echo "valid cuts already built: $DATA/valid.jsonl.gz"
fi
python3 "$REPO/colab/make_recipe.py" --in "$TRAIN/recipes/zapformer_c6.json" --out "$WORK/recipes/zapformer_c6_t4.json" --max-duration 120
```

`prepare_cuts.py` refuses to overwrite its output, so the cell checks first.
`make_recipe.py` changes only `use-bf16`, `use-fp16` and `num-workers` in a copy
of the upstream recipe.

### Load test: `bn` float32 checkpoint + new isiZulu tokenizer

```bash
EXP_DIR="$EXP" INIT_CKPT="$UP/checkpoints/float32/bn/model.safetensors" TOK_DIR="$WORK/tokenizers" MIX_JSON="$DATA/mix.json" DEV_CUTS="$DATA/valid.jsonl.gz" MODEL_LANGS=zu GPUS=0 CONFIG="$WORK/recipes/zapformer_c6_t4.json" START_STEP=1000 END_STEP=1010 COOLDOWN_STEPS=5 bash "$UP/train/finetune.sh" --max-duration 60 --save-every 5 2>&1 | tee -a "$LOG"
```

This is the open question from `docs/PLAN.md`: no released checkpoint has an
isiZulu tokenizer, and the docs do not say if a new tokenizer works with the
existing `bn` checkpoint. The test prints exactly what happens. Read the last
line:

- `LOAD TEST OK`: the checkpoint loaded and 10 steps ran.
- `LOAD TEST FAILED`: the error is in `$WORK/logs/zu-loadtest.log`.

The cell does not run the test twice. If `$WORK/exp/zu-loadtest` has a launch
file or a checkpoint, the cell prints the saved log. To run it again from
scratch, delete `$WORK/exp/zu-loadtest` and `$WORK/logs/zu-loadtest.log` first.

## 03 Fine-tune

Open `colab/03_finetune.ipynb`. Run the cells from top to bottom.

```bash
mkdir -p "$WORK/logs"
python3 "$REPO/colab/finetune_zu.py" --work "$WORK" --steps 200 --max-duration 120 --save-every 25 2>&1 | tee -a "$WORK/logs/zu-finetune.log"
```

- **Batch size:** `--max-duration 120` means at most 120 seconds of audio per
  batch. This is conservative for 16 GB. If a run passes with no
  out-of-memory error, you can try `--max-duration 240`.
- **Checkpoints:** every 25 steps, in `$WORK/exp/zu-finetune`.
- **Resume:** run the same cell again after a cut session. The script finds the
  newest `checkpoint-<N>.pt` and continues from step N for the number of steps
  you give. It reuses the trainer command saved in `launch.json` and does not
  redo finished steps.
- **Fresh start:** if the experiment folder is empty, the script starts from
  the `bn` checkpoint at step 1000.
- **Log:** the output is copied to `$WORK/logs/zu-finetune.log`.

## 04 Export, evaluate, run the Rust tool

Open `colab/04_evaluate_export.ipynb`.

1. Install Rust (rustup) and build the CLI:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
fi
cargo build --release --manifest-path "$REPO/rust/tinyasr-cli/Cargo.toml"
```

2. Export the newest checkpoint and get the VAD file:

```bash
python3 "$UP/train/export_tzf_zapformer.py" "$CKPT" "$WORK/tokenizers" "$WORK/exports/zu.tzf" --langs zu --tok-size 1024 --int8 1 --int4 0
gzip -9 -n -k "$WORK/exports/zu.tzf"
hf download TelegramMessenger/TinyASR --include "models/silero_vad.onnx.gz" --local-dir "$WORK/vad/tinyasr-models"
gunzip -c "$WORK/vad/tinyasr-models/models/silero_vad.onnx.gz" > "$WORK/vad/silero_vad.onnx"
```

3. Run the Rust tool on one clip, then score all 60 test clips:

```bash
"$CLI" --lang zu --model "$WORK/exports/zu.tzf" --vad "$WORK/vad/silero_vad.onnx" --wav "$CLIP" --out "$WORK/exports/eval_out/one.txt"
python3 "$REPO/scripts/eval_wer_cer.py" "$WORK/data/zu/eval_zu" --cli "$CLI" --model "$WORK/exports/zu.tzf" --vad "$WORK/vad/silero_vad.onnx" --lang zu --show-errors 5 | tee "$WORK/exports/eval_report.txt"
```

This export is INT8 (`--int8 1 --int4 0`), not the final 4-bit QAT pack. A
model trained on 40 clips for a few hundred steps will have high WER and CER.
The number is a first check.

4. The last cell backs up `zu.tzf.gz`, `eval_report.txt` and the fine-tune log to
   Hugging Face.

The 4-bit QAT command (`train/qat_and_export.sh`) is shown at the end of the
notebook as text. It is not run there. Use it only after the model scores well
on more data.

## What was tested, and what was not

Tested locally in the project sandbox (no GPU, no Colab account):

- `colab/prep_fleurs_zu.py`: downloaded 5 clips, ran again and skipped finished
  clips, wrote JSONL files, `train_text.txt` and `eval_zu/`.
- `colab/make_recipe.py`: wrote the T4 recipe with `use-bf16=0`,
  `use-fp16=1`, `num-workers=2`.
- `colab/finetune_zu.py --print-command`: fresh command and resume command with
  a fake experiment folder and `launch.json`.
- `train_tokenizer.py` with `train_text.txt`: 1,024 pieces, 0 unknown pieces.
- `colab/zu_colab.py`: `latest_checkpoint` on a test folder.

Also read, not run: the upstream `finetune.sh`, `run.py`, `prepare_cuts.py`,
`qat_and_export.sh` and `export_tzf_zapformer.py` source.

**Not tested** (no Colab account, no GPU here):

- All Colab cells as a full run: Drive, git clone, `scripts/fetch_upstream.sh`
  inside Colab, pip and k2 install, the Rust install.
- The 10-step load test. This is the main unknown: whether the `bn` checkpoint
  loads with a new isiZulu tokenizer.
- Fine-tuning on a T4, the GPU memory use of `--max-duration 120`.
- The export, the Rust CLI and the WER/CER run.

## What to send back after the first run

1. From notebook 01: the GPU line and the import check (all `OK`?).
2. From notebook 02: the tokenizer `vocab size` / `unknown pieces` lines, and
   the last line of the load test (`LOAD TEST OK` or `LOAD TEST FAILED`).
   If it failed, send `$WORK/logs/zu-loadtest.log` (it is backed up too).
3. From notebook 03: the newest checkpoint step, and whether a resume worked
   after a cut session.
4. From notebook 04: the `reference` and `model` lines for one clip, the WER and
   CER lines, and any error.
