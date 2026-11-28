# Gold Test-Set Construction Protocol

Formalizes the manual verification process referenced throughout the paper
(Section 4.1's `D_test` with gold labels `y*`, and Section 4.8's evaluation
protocol). Read this before running `src/data/annotate_gold.py`.

## 1. What gets built, and why there are two separate batches

Two distinct annotated sets come out of this protocol — **do not merge them**,
they answer different questions:

| Batch | Purpose | Size target | What's recorded |
|---|---|---|---|
| **Gold test set** | The actual `D_test` used for every WER/CER number in the paper | 2–4 hours | Full corrected transcript (`y*`) per clip |
| **Reliability validation batch** | Sanity-checks that any automatic label-quality signal (e.g. a NISQA-based or alignment-based reliability score, if reintroduced later) actually tracks real label quality | ~200–300 clips | Binary judgment: subtitle is "verbatim" vs. "diverges" from what's said — much faster than full transcription |

Both batches must be **video-disjoint from `D_train`** (Section 4.1's split
constraint) and drawn from clips that were *not* used to fit anything (the
channel-bucketing oracle, any embedding pretraining, etc.).

## 2. Selection procedure

1. Start from the `dev`+`test` portion of a manifest already processed by
   `split_dataset.py` (Step 5) — video-disjointness is already guaranteed at
   that point, don't re-derive it here.
2. Once NISQA scores are populated (Step 9), stratify the candidate pool into
   quality tertiles as in `assign_splits(..., stratify_col="nisqa_score")`
   — but note the *split* was already fixed in Step 5; here we are only
   *choosing which already-test-split clips to annotate first*, in
   proportion roughly balanced across tertiles, not re-splitting anything.
3. Before NISQA scores exist, fall back to uniform random sampling from the
   candidate pool (`--strategy random` in the annotation tool below) — do
   not block annotation on Step 9 finishing first if time is tight; a
   quality-stratified re-check can happen once scores land.

## 3. Annotation guidelines (for whoever does the verification pass)

**For the gold test set (full transcript correction):**
- Listen to the clip once at normal speed. If in doubt, listen again — do not
  guess based on the subtitle text alone; the whole point is that the
  subtitle might be wrong.
- Write the transcript in standard Bengali orthography, matching whatever
  normalization convention the project settles on (numerals, punctuation,
  English-loanword transliteration) — **pick this convention before starting
  and apply it consistently**; retroactively renormalizing 2-4 hours of
  transcripts is expensive.
- If a segment is genuinely inaudible (overwhelmed by noise/music), mark it
  with a consistent placeholder tag (e.g. `<inaudible>`) rather than guessing
  — guessed text under `<inaudible>` conditions silently corrupts the WER
  denominator.

**For the reliability validation batch (binary judgment only):**
- "Verbatim": the subtitle is what was actually said, possibly with trivial
  punctuation/spelling differences that wouldn't matter for ASR training.
- "Diverges": the subtitle paraphrases, shortens (a known property of
  human-authored subtitles optimized for reading speed, not transcription
  fidelity), omits, or otherwise doesn't match what was said.
- This judgment should take seconds per clip, not minutes — if it's taking
  minutes, the clip probably belongs in "diverges" (ambiguity itself is a
  signal) rather than being deliberated over at length.

## 4. Quality control

- A second annotator should independently re-judge a random 10% of each
  batch; report inter-annotator agreement (e.g. WER between the two
  transcriptions for the gold set, Cohen's kappa for the binary batch) in
  the paper's Experimental Setup section — this is a standard, expected
  disclosure for a manually-verified test set and costs little to collect
  if planned for from the start.
- Never let deadline pressure convert an "I'm not sure" judgment into a
  confident one — the annotation tool below has a `skip` option specifically
  so uncertain clips can be revisited later rather than silently guessed at.

## 5. Tooling

`src/data/annotate_gold.py` is a terminal-based, resumable annotation
helper. It does not play audio itself (cross-platform audio playback from a
sandboxed script is unreliable) — it opens the clip in your OS's default
audio player via `subprocess`, falling back to just printing the file path
if that fails on your platform. See the script's `--help` for full usage;
the short version:

```bash
# gold test-set mode: prompts for a corrected transcript per clip
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode gold --target-hours 3.0 --strategy random \
    --progress-file results/gold_annotation_progress.json

# reliability validation batch mode: prompts for verbatim/diverges/skip
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode reliability --target-clips 250 --strategy random \
    --progress-file results/reliability_annotation_progress.json
```

Progress is saved after every single clip (not just on exit), so an
interrupted session never loses completed annotations.
