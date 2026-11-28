# Environment Setup

## 1. Base environment

```bash
conda env create -f environment.yml
conda activate bnasr-moelora
# OR, without conda:
pip install -r requirements.txt --break-system-packages   # if not using a venv
```

**Immediately after installing, verify CUDA is actually available** — a
plain `pip install torch` can silently resolve to a CPU-only build on some
platforms, and you will not want to discover that mid-training:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If `cuda available` prints `False` on a machine that has a GPU, reinstall
torch with the correct CUDA-tagged wheel for your driver (see the comment at
the bottom of `environment.yml`).

## 2. NISQA setup

**Correction to earlier project notes:** `nisqa` *is* pip-installable —
verified in this project's own sandbox (`pip install nisqa` succeeded
cleanly, installing `nisqa==2.0.post2` and pulling in `torch` as a
dependency). What is **not** on PyPI is the pretrained model weights.

```bash
pip install nisqa --break-system-packages   # already in requirements.txt

# pretrained weights are NOT on PyPI -- fetch from the official repo:
git clone https://github.com/gabrielmittag/NISQA.git /tmp/NISQA_repo
# weights live under /tmp/NISQA_repo/weights/ -- copy the one you need
# (nisqa.tar for general speech quality; see the repo README for the other
# variants) somewhere your project config points at, e.g.:
mkdir -p models/nisqa
cp /tmp/NISQA_repo/weights/nisqa.tar models/nisqa/
```

Run scoring via `src/data/audio_quality.py`:

```bash
python src/data/audio_quality.py nisqa \
    --manifest data/manifest_with_splits.csv \
    --pretrained-model models/nisqa/nisqa.tar \
    --output-dir results/nisqa_raw \
    --output data/manifest_with_nisqa.csv
```

**Before trusting this on the real corpus**, confirm two things this
project's sandbox could not verify (no GPU + no weights available there):
1. The exact output filename/column names NISQA writes (`compute_nisqa_scores`
   in `audio_quality.py` currently assumes `NISQA_results.csv` with `deg` and
   `mos_pred` columns — this was inferred from the source, not confirmed by
   an actual run; there's a `TODO` marker at that exact line).
2. Real inference throughput on your 20GB GPU, so you can plan how long
   scoring the full ~34k-clip corpus will take.

If NISQA setup is blocking progress, use the fallback SNR estimator instead
(`python src/data/audio_quality.py snr --manifest ... --output ...`) — fully
implemented and tested with no external weights needed, see
`tests/test_audio_quality.py`. It's a coarser signal than NISQA but unblocks
everything downstream that only needs *some* per-clip quality score (test-set
stratification, candidate ordering for annotation) while NISQA setup is
sorted out in parallel.

## 3. Audio I/O sanity check

```bash
python -c "
import soundfile as sf
import librosa
print('soundfile', sf.__version__)
print('librosa', librosa.__version__)
"
```

## 4. Verify the test suite passes in your environment

```bash
make test
```

All tests in this repo are designed to run without a GPU, real audio data,
or NISQA weights (using synthetic fixtures and mocked models — see
`tests/fixtures/` and the `FakeNisqaModel` pattern in
`tests/test_audio_quality.py`). If `make test` fails on your machine but
passed in the project sandbox, suspect an environment difference (package
version, OS-specific `wave`/audio backend behavior) before suspecting the
code itself.

## 5. GPU memory sanity check (do this before any real training run)

```bash
python scripts/profile_memory.py --selftest
```

See `docs/compute_budget.md` for what this does and does not verify on a
machine without CUDA.
