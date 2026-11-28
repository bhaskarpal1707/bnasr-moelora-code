"""
CTC backbone wrapper -- Section 4.2's L_ASR^{CTC} (forward-backward
marginalization over CTC alignments).

STAND-IN NOTE (read before using this for real experiments): AI4Bharat's
IndicConformer is not a `transformers`-native architecture and its exact
checkpoint isn't reachable from this project's sandbox (no internet access
to model hubs other than PyPI/GitHub here). This wrapper uses
`Wav2Vec2ConformerForCTC` -- a real, HF-native Conformer-encoder + CTC-head
architecture -- as a structurally equivalent stand-in: same role in the
paper's 2x4 backbone-x-gating grid (Section 4.7), same CTC math (Section
4.2), same raw-waveform input convention as most wav2vec2-family models
(including IndicWav2Vec/IndicConformer). Swap in the real IndicConformer
checkpoint once you have GPU + Hub access (Step 13's roadmap entry: "confirm
the exact parameter count against the specific checkpoint you load" --
docs/compute_budget.md Table 1's IndicConformer row is still only an
estimate for this reason).

Unlike Whisper's fixed log-mel front-end, wav2vec2-family models take RAW
WAVEFORM directly and learn their own convolutional feature encoder -- see
src/models/features.py's module docstring for why "shared feature
extraction" means shared utilities, not one shared tensor.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2ConformerConfig, Wav2Vec2ConformerForCTC


def tiny_conformer_config_for_testing(vocab_size: int = 200) -> Wav2Vec2ConformerConfig:
    """Deliberately tiny (hidden_size=32, 2 layers, minimal conv feature
    encoder) -- fast enough for CPU forward+backward in this sandbox.
    """
    return Wav2Vec2ConformerConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16, 16),
        conv_stride=(4, 4),
        conv_kernel=(8, 8),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        pad_token_id=0,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,  # avoids inf loss when a target is longer than the (short, test-scale) input allows
    )


def compute_ctc_loss(
    log_probs: torch.Tensor,      # (T, B, V) -- note: time-major, matching torch.nn.CTCLoss's convention
    targets: torch.Tensor,         # (B, L) or a flat 1-D concatenation, per torch.nn.CTCLoss
    input_lengths: torch.Tensor,   # (B,)
    target_lengths: torch.Tensor,  # (B,)
    blank: int = 0,
) -> torch.Tensor:
    """Explicit standalone implementation of Section 4.2's
        L_ASR^{CTC}(theta; x, y) = -log P_theta(y | x)
                                  = -log sum_{pi in B_ctc^{-1}(y)} prod_t P_theta(pi_t | x)
    computed via the standard forward-backward recursion -- exactly what
    torch.nn.CTCLoss implements natively. This function exists so the
    connection between the paper's math and the code is a literal function
    call, not something buried inside a model class's internals; the CTC
    backbone wrapper below calls this directly (bypassing
    Wav2Vec2ConformerForCTC's *own* internal loss computation) specifically
    so both are exercised and can be cross-checked against each other in
    tests.
    """
    return F.ctc_loss(
        log_probs, targets, input_lengths, target_lengths,
        blank=blank, reduction="mean", zero_infinity=True,
    )


@dataclasses.dataclass
class CTCForwardResult:
    loss: torch.Tensor
    log_probs: torch.Tensor              # (B, T', V) batch-major, as returned by the model
    hidden_states: tuple[torch.Tensor, ...]  # one per encoder layer, for phi^pool (Section 4.3)
    output_lengths: torch.Tensor          # (B,) post-conv-downsampling lengths, needed for CTC and for masked pooling


class CTCBackbone(nn.Module):
    """Wraps Wav2Vec2ConformerForCTC. See module docstring for the
    IndicConformer stand-in caveat.
    """

    def __init__(self, model: Wav2Vec2ConformerForCTC):
        super().__init__()
        self.model = model

    @classmethod
    def from_config(cls, config: Wav2Vec2ConformerConfig) -> "CTCBackbone":
        return cls(Wav2Vec2ConformerForCTC(config))

    @classmethod
    def from_pretrained(cls, model_name: str) -> "CTCBackbone":
        """Real checkpoint -- requires Hub access, not available in this
        sandbox. Pass the actual IndicConformer/IndicWav2Vec checkpoint
        name here once confirmed (roadmap Step 13 follow-up).
        """
        return cls(Wav2Vec2ConformerForCTC.from_pretrained(model_name))

    def _output_length_from_input_length(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Wav2Vec2-family conv feature encoders downsample the raw waveform
        length according to conv_stride -- needed to correctly compute CTC
        input_lengths (NOT the raw waveform length) and to build an
        attention mask over the downsampled sequence for phi^pool.
        """
        return self.model.wav2vec2_conformer._get_feat_extract_output_lengths(input_lengths)

    def forward(
        self,
        input_values: torch.Tensor,     # (B, T_raw) raw waveform, from features.py's raw_waveform collate mode
        targets: torch.Tensor,           # (B, L) target token ids (no -100 padding convention here -- CTC uses explicit target_lengths instead)
        input_lengths: torch.Tensor,     # (B,) true raw-waveform lengths before padding
        target_lengths: torch.Tensor,    # (B,) true target lengths before any padding
    ) -> CTCForwardResult:
        outputs = self.model(input_values=input_values, output_hidden_states=True)
        logits = outputs.logits  # (B, T', V)
        log_probs = F.log_softmax(logits, dim=-1)

        output_lengths = self._output_length_from_input_length(input_lengths)

        # time-major for torch.nn.CTCLoss's expected convention
        loss = compute_ctc_loss(
            log_probs.transpose(0, 1), targets, output_lengths, target_lengths,
            blank=self.model.config.pad_token_id,
        )

        return CTCForwardResult(
            loss=loss, log_probs=log_probs, hidden_states=outputs.hidden_states, output_lengths=output_lengths,
        )

    def freeze_base(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = False

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def lora_target_linear_names(self, layer_indices: Optional[list[int]] = None) -> list[str]:
        """Same role as WhisperBackbone.lora_target_linear_names -- Conformer
        blocks in this architecture use linear_q/linear_k/linear_v/linear_out
        naming (Conformer-specific attention module), not q_proj/k_proj/etc.
        """
        target_suffixes = ("linear_q", "linear_k", "linear_v", "linear_out")
        names = []
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not name.endswith(target_suffixes):
                continue
            if layer_indices is not None:
                parts = name.split(".")
                try:
                    layer_idx = int(parts[parts.index("layers") + 1])
                except (ValueError, IndexError):
                    continue
                if layer_idx not in layer_indices:
                    continue
            names.append(name)
        return names
