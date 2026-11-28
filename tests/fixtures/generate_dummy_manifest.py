"""Regenerate tests/fixtures/dummy_manifest.csv.

Synthetic corpus shaped like a miniature version of the real one: several
YouTube "channels" of very different frequency (so channel_bucketing has
something non-trivial to bucket), several "videos" per channel (so
split_dataset has something non-trivial to keep disjoint), and a handful of
clips per video. Deterministic (fixed seed) so the checked-in CSV never
needs to be regenerated unless this script itself changes.

Run: python tests/fixtures/generate_dummy_manifest.py
"""
import random

import pandas as pd

random.seed(0)

# (channel_id, n_videos, clips_per_video_range) -- deliberately skewed
# frequencies: chanA is by far the most common channel, chanE/chanF appear
# only once each, so K-bucketing has a real "long tail" to pool into "other".
CHANNEL_SPEC = [
    ("chan_news_A", 4, (3, 6)),
    ("chan_drama_B", 3, (2, 5)),
    ("chan_comedy_C", 2, (2, 4)),
    ("chan_crimedub_D", 1, (2, 3)),
    ("chan_rare_E", 1, (1, 2)),
    ("chan_rare_F", 1, (1, 2)),
]

rows = []
video_counter = 0
clip_counter = 0
for channel_id, n_videos, clip_range in CHANNEL_SPEC:
    for _ in range(n_videos):
        video_id = f"vid{video_counter:03d}"
        video_counter += 1
        n_clips = random.randint(*clip_range)
        for _ in range(n_clips):
            clip_id = f"{video_id}_clip{clip_counter:04d}"
            clip_counter += 1
            duration = round(random.uniform(4.0, 12.0), 2)  # ~8.5s avg, like the real corpus
            rows.append({
                "clip_id": clip_id,
                "audio_path": f"audio/{clip_id}.wav",  # never a real path; fixture only
                "subtitle_text": f"placeholder bengali subtitle text for {clip_id}",
                "video_id": video_id,
                "channel_id": channel_id,
                "duration_sec": duration,
                "nisqa_score": round(random.uniform(1.0, 5.0), 3),  # populated here for
                                                                      # stratified-split tests;
                                                                      # real pipeline fills this
                                                                      # in Step 9, not this early
                "gold_transcript": "",   # empty = not verified, matches real early-pipeline state
                "split": "",             # empty = not yet assigned
            })

df = pd.DataFrame(rows)
df.to_csv("tests/fixtures/dummy_manifest.csv", index=False)
print(f"Wrote {len(df)} rows across {df['video_id'].nunique()} videos, "
      f"{df['channel_id'].nunique()} channels to tests/fixtures/dummy_manifest.csv")
