"""
Training launch script (roadmap Step 34) -- the actual entry point you run
on your 20GB GPU machine for one cell of the experimental grid.

    python scripts/launch_training.py --config configs/grid/whisper_oracle_K4_r8_seed42.yaml

Two code paths:
  - REAL backbone loading (WhisperBackbone.from_pretrained /
    CTCBackbone.from_pretrained) requires internet access to the HF Hub,
    which this project's development sandbox does not have. This path is
    written carefully and reviewed, but has NOT been executed end-to-end
    anywhere in this project -- run --smoke-test first on your machine
    before trusting it on a real multi-hour run.
  - --smoke-test substitutes the tiny test-scale configs and a small
    synthetic manifest (same fixtures this project's test suite uses),
    fully runnable in ANY environment including this sandbox, and exercises
    every piece of orchestration logic below (config loading, Stage 0
    dispatch, gradient accumulation, checkpointing, logging) for real.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.schema import load_manifest
from src.data.text_vocab import build_char_vocab, encode_text, save_vocab, vocab_from_manifest_column
from src.training.config import ExperimentConfig
from src.training.dataset import ASRDataset, get_collate_fn, whisper_tokenizer_adapter
from src.training.logger import TrainingLogger
from src.training.reproducibility import set_all_seeds
from src.training.train_loop import StagedTrainer, run_stage0_if_needed


def build_backbone_factory(config: ExperimentConfig, *, vocab: dict | None = None):
    """Real-checkpoint backbone factory. NOT executed anywhere in this
    project's sandbox (no HF Hub access) -- reviewed carefully, run
    --smoke-test to exercise everything else first, then this specific
    function on your own machine before a long run.
    """
    if config.backbone == "whisper":
        from src.models.whisper_backbone import WhisperBackbone
        model_name = "openai/whisper-medium"  # switched from whisper-small after real GPU profiling
                                                # showed huge headroom (max 6.92GB/20GB even at batch 32,
                                                # seq_len 850) -- override below if desired
        return lambda: WhisperBackbone.from_pretrained(model_name)
    elif config.backbone == "ctc":
        from src.models.ctc_backbone import CTCBackbone
        # No real IndicConformer checkpoint confirmed yet (see
        # docs/compute_budget.md Table 1's footnote) -- this instantiates a
        # FRESH (randomly-initialized, not pretrained) real-size Conformer
        # with the vocab built from your training data, since
        # Wav2Vec2ConformerForCTC has no off-the-shelf Bengali checkpoint to
        # fall back on the way Whisper does. Swap in
        # CTCBackbone.from_pretrained(real_checkpoint_name) once one is
        # confirmed and reachable.
        from transformers import Wav2Vec2ConformerConfig
        if vocab is None:
            raise ValueError("CTC backbone requires a vocab (build one from D_train via text_vocab.py first)")
        conformer_config = Wav2Vec2ConformerConfig(vocab_size=len(vocab), pad_token_id=vocab["<blank>"])
        return lambda: CTCBackbone.from_config(conformer_config)
    raise ValueError(f"Unknown backbone: {config.backbone!r}")


def _make_smoke_test_manifest(tmp_dir: str, n: int = 8) -> str:
    """Tiny synthetic manifest for --smoke-test -- same pattern this
    project's test suite already uses extensively, not new/unverified logic.

    NOTE: includes a couple of "dev"-split rows (not just "train") so
    --smoke-test actually exercises the validation-loss path added after a
    real user asked for it, rather than silently skipping it every time --
    an earlier version had every row as "train" only, which meant the
    validation code path had literally never been run, smoke-test or
    otherwise, until this fix.
    """
    texts = ["আমি ভাত খাই", "সে বাড়ি যায়", "তুমি কেমন আছ", "আজকে বৃষ্টি হচ্ছে"]
    rows = []
    for i in range(n):
        path = Path(tmp_dir) / f"clip{i}.wav"
        sr = 16000
        duration_s = 0.6
        rng = np.random.default_rng(i)
        samples = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(duration_s * sr)) / sr) + rng.normal(0, 0.02, int(duration_s * sr))).astype(np.float32)
        int16 = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(int16.tobytes())
        split = "dev" if i >= n - 2 else "train"  # last 2 clips are dev, rest are train
        rows.append({
            "clip_id": f"c{i}", "audio_path": str(path), "subtitle_text": texts[i % len(texts)],
            "video_id": f"v{i // 2}", "channel_id": f"ch{i % 3}", "split": split,
            "duration_sec": duration_s, "nisqa_score": 3.0, "gold_transcript": None,
        })
    manifest_path = str(Path(tmp_dir) / "manifest.csv")
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def find_latest_checkpoint(checkpoint_dir: str, experiment_name: str) -> str | None:
    """Finds the highest-step checkpoint already saved for this exact
    experiment_name, if any -- {checkpoint_dir}/{experiment_name}_step<N>.pt
    or ..._final.pt. Returns None if nothing exists yet (fresh start).
    Matches on experiment_name exactly (not a prefix) so two configs that
    happen to share a name prefix can never accidentally resume from each
    other's checkpoint.
    """
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None

    candidates = []
    step_pattern = re.compile(rf"^{re.escape(experiment_name)}_step(\d+)\.pt$")
    for f in ckpt_dir.iterdir():
        m = step_pattern.match(f.name)
        if m:
            candidates.append((int(m.group(1)), f))
    final_path = ckpt_dir / f"{experiment_name}_final.pt"       
    if final_path.exists():
        final_ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
        candidates.append((final_ckpt.get("global_step", float("inf")), final_path))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return str(candidates[-1][1])


def run(config: ExperimentConfig, *, smoke_test: bool = False, micro_batch_size: int | None = None,
        max_steps_override: int | None = None, checkpoint_every: int = 500, eval_every: int = 500,
        eval_batches: int = 20):
    set_all_seeds(config.seed)

    if smoke_test:
        from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing
        from src.models.ctc_backbone import CTCBackbone, tiny_conformer_config_for_testing

        tmp_dir = tempfile.mkdtemp()
        config.manifest_path = _make_smoke_test_manifest(tmp_dir)
        config.checkpoint_dir = str(Path(tmp_dir) / "checkpoints")
        max_steps = max_steps_override or 5
        micro_batch_size = micro_batch_size or 2
        # smoke-test clips are deliberately short (0.6s, to stay within the
        # tiny Whisper config's max_source_positions capacity -- see
        # _make_smoke_test_manifest) -- that's ~60 log-mel frames, less than
        # ExperimentConfig's default phi_ctr_crop_len=100, which silently
        # excluded every single clip from Stage 0 pretraining the first time
        # this was actually run. Override to something smoke-test clips can
        # satisfy; this does NOT affect the real (non-smoke-test) path,
        # which uses the config's real crop_len against real-duration clips.
        if config.gating_condition == "phi_ctr":
            config.phi_ctr_crop_len = 30

        if config.backbone == "whisper":
            backbone_config = tiny_whisper_config_for_testing()
            backbone_factory = lambda: WhisperBackbone.from_config(backbone_config)
            tokenizer = lambda text: [((ord(c) % 50) + 3) for c in text][:6] or [3]
        else:
            backbone_config = tiny_conformer_config_for_testing()
            backbone_factory = lambda: CTCBackbone.from_config(backbone_config)
            manifest_preview = load_manifest(config.manifest_path)
            vocab = build_char_vocab(manifest_preview["subtitle_text"].tolist())
            tokenizer = lambda text: encode_text(text, vocab)
    else:
        max_steps = max_steps_override or config.max_steps
        micro_batch_size = micro_batch_size or config.batch_size
        manifest_preview = load_manifest(config.manifest_path)
        vocab = None
        if config.backbone == "ctc":
            train_texts = manifest_preview[manifest_preview["split"] == "train"]["subtitle_text"]
            vocab = vocab_from_manifest_column(train_texts)
            save_vocab(vocab, f"{config.checkpoint_dir}/{config.experiment_name}_vocab.json")
            tokenizer = lambda text: encode_text(text, vocab)
        else:
            from transformers import WhisperTokenizer
            hf_tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-medium", language="bengali", task="transcribe")
            tokenizer = whisper_tokenizer_adapter(hf_tokenizer)
        backbone_factory = build_backbone_factory(config, vocab=vocab)

    accumulation_steps = max(1, config.batch_size // micro_batch_size)
    print(f"Effective batch size {config.batch_size} = {micro_batch_size} micro-batch x {accumulation_steps} accumulation steps")

    ckpt_path = run_stage0_if_needed(config, log_fn=print)

    manifest = load_manifest(config.manifest_path)
    oracle_channels = manifest[manifest["split"] == "train"]["channel_id"].tolist() if config.gating_condition == "oracle" else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " -- WARNING: no GPU detected, training will be extremely slow"))
    trainer = StagedTrainer(config, backbone_factory, oracle_train_channel_ids=oracle_channels, device=device)

    start_step = 0
    resume_path = find_latest_checkpoint(config.checkpoint_dir, config.experiment_name)
    if resume_path is not None:
        print(f"Found existing checkpoint at {resume_path} -- resuming rather than starting fresh.")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        trainer.backbone.model.load_state_dict(ckpt["backbone_state_dict"])
        if trainer.gate_module is not None and ckpt.get("gate_module_state_dict") is not None:
            trainer.gate_module.load_state_dict(ckpt["gate_module_state_dict"])
        trainer.global_step = ckpt["global_step"]
        start_step = ckpt["global_step"]
        print(f"  resumed at global_step={start_step}")
    else:
        print(f"No existing checkpoint found for {config.experiment_name} -- starting fresh.")

    train_ds = ASRDataset(manifest, backbone_kind=config.backbone, tokenizer=tokenizer, split="train")
    loader = DataLoader(train_ds, batch_size=micro_batch_size, shuffle=True, drop_last=True, collate_fn=get_collate_fn(config.backbone))

    # Validation split -- "dev", matching this project's schema convention
    # (src/data/ingest_raw_corpus.py maps "validation"/"valid" -> "dev" on
    # ingestion). If a config's manifest has no dev-split rows at all
    # (e.g. a tiny smoke-test fixture), validation is skipped with a clear
    # message rather than crashing on an empty DataLoader.
    dev_df = manifest[manifest["split"] == "dev"]
    val_loader = None
    if len(dev_df) > 0:
        val_ds = ASRDataset(manifest, backbone_kind=config.backbone, tokenizer=tokenizer, split="dev")
        val_loader = DataLoader(val_ds, batch_size=micro_batch_size, shuffle=False, drop_last=False, collate_fn=get_collate_fn(config.backbone))
    else:
        print("WARNING: no 'dev' split rows found in the manifest -- validation loss will not be tracked for this run.")

    def run_validation() -> float | None:
        if val_loader is None:
            return None
        losses = []
        val_iter = iter(val_loader)
        for _ in range(eval_batches):
            try:
                vbatch = next(val_iter)
            except StopIteration:
                break
            losses.append(trainer.evaluate_batch(vbatch).loss)
        return sum(losses) / len(losses) if losses else None

    def save_checkpoint(tag: str) -> str:
        ckpt_path = f"{config.checkpoint_dir}/{config.experiment_name}_{tag}.pt"
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "backbone_state_dict": trainer.backbone.model.state_dict(),
            "gate_module_state_dict": (trainer.gate_module.state_dict() if trainer.gate_module else None),
            "config": config,
            "global_step": trainer.global_step,
        }, ckpt_path)
        return ckpt_path


##-----------------------------------------------------------------------------------
    with TrainingLogger(f"results/structured_logs/whisper_phi_pool_K3_r8_seed42_v2/bs8_mbs1/{config.experiment_name}_whisper_phi_pool_K3_r8_seed42_v2_bs8_mbs1") as logger:
        loader_iter = iter(loader)
        step = start_step
        while step < max_steps:
            trainer.zero_grad()
            last_result = None
            for _ in range(accumulation_steps):
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(loader)
                    batch = next(loader_iter)
                last_result = trainer.forward_and_backward(batch, loss_scale=1.0 / accumulation_steps)
            trainer.optimizer_step()
            step += 1

            last_result.global_step = trainer.global_step  # forward_and_backward doesn't know the post-step count; fix up before logging
            logger.log_step(last_result)

            val_loss_str = ""
            # PERIODIC VALIDATION -- every eval_every steps (and always on
            # the very last step, so a run that doesn't land exactly on the
            # interval still gets a final validation number).
            if step % eval_every == 0 or step == max_steps:
                val_loss = run_validation()
                if val_loss is not None:
                    logger.writer.add_scalar("loss/validation", val_loss, trainer.global_step)
                    val_loss_str = f" val_loss={val_loss:.4f}"

            print(f"[step {step}/{max_steps}] loss={last_result.loss:.4f} global_step={trainer.global_step}{val_loss_str}")

            # PERIODIC CHECKPOINTING -- every checkpoint_every steps, not
            # just once at the very end. Added after a real user asked for
            # this: without it, a crash near the end of a multi-hour run
            # loses everything, since the original version only ever wrote
            # one checkpoint, after the final step.
            if step % checkpoint_every == 0 and step != max_steps:  # avoid a redundant duplicate write right before the final save below
                ckpt_path = save_checkpoint(f"step{step}")
                print(f"  [checkpoint saved: {ckpt_path}]")

        final_ckpt = save_checkpoint("final")
        print(f"Saved final checkpoint to {final_ckpt}")

    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to an ExperimentConfig YAML (configs/grid/*.yaml or configs/k_sweep/*.yaml)")
    parser.add_argument("--smoke-test", action="store_true", help="Run with tiny configs + synthetic data -- runs anywhere, proves orchestration logic only")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Per-step batch size that fits your VRAM (see scripts/profile_memory.py); defaults to config.batch_size (no accumulation)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override config.max_steps, e.g. for a quick test run")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Save a checkpoint every N steps, not just at the end")
    parser.add_argument("--eval-every", type=int, default=500, help="Compute validation loss on the dev split every N steps")
    parser.add_argument("--eval-batches", type=int, default=20, help="Number of dev-split micro-batches to average per validation check (not the whole dev set, for speed)")
    args = parser.parse_args()

    exp_config = ExperimentConfig.from_yaml(args.config)
    run(exp_config, smoke_test=args.smoke_test, micro_batch_size=args.micro_batch_size,
        max_steps_override=args.max_steps, checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every, eval_batches=args.eval_batches)
