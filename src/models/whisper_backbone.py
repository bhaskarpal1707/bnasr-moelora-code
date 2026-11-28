"""
Whisper backbone wrapper -- Section 4.2's L_ASR^{S2S} (seq2seq cross-entropy
over an autoregressive decoder).

Wraps transformers.WhisperForConditionalGeneration, which already computes
exactly this loss internally when `labels` is passed (shifted-right
teacher-forcing cross-entropy). This wrapper exists to: (a) pin down the
exact interface the rest of this project depends on (encoder hidden states
for phi^pool, named linear submodules for LoRA-MoE injection in Step 17+),
and (b) make the connection to the paper's Section 4.2 math explicit rather
than leaving it implicit inside a library call.

Uses a small, randomly-initialized WhisperConfig for all testing in this
project's sandbox (no internet access to huggingface.co to pull real
pretrained weights here) -- swap in a real checkpoint name via
WhisperBackbone.from_pretrained(...) on a machine that can reach the HF Hub.
"""
from __future__ import annotations

import dataclasses
import types
from typing import Optional

import torch
import torch.nn as nn
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


def enable_variable_length_encoder(model: WhisperForConditionalGeneration) -> None:
    """Monkeypatch model.model.encoder.forward to accept input_features
    shorter than the full max_source_positions*conv_stride length.

    WHY THIS EXISTS (a real correction, not a hypothetical): the stock
    transformers WhisperEncoder.forward hard-asserts
    `input_features.shape[-1] == max_source_positions * conv1.stride[0] * conv2.stride[0]`
    and unconditionally adds the FULL positional-embedding table via
    broadcasting -- confirmed directly against the installed transformers
    source (modeling_whisper.py) after this project's own test suite failed
    on exactly this line. docs/compute_budget.md Section 2.1 originally
    assumed dynamic per-batch padding "just works" with Whisper; it does
    NOT, out of the box. This function is the standard, minimal fix (slice
    the fixed/non-trainable positional-embedding table to the actual
    post-conv sequence length instead of requiring an exact match) that
    recovers the intended behavior. Verified in this project's tests to (a)
    produce identical output to the stock forward when the input IS the
    full expected length (regression check), and (b) work correctly for
    shorter input where the stock forward would raise.
    """
    encoder = model.model.encoder

    def patched_forward(
        self, input_features, attention_mask=None, head_mask=None,
        output_attentions=None, output_hidden_states=None, return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        inputs_embeds = nn.functional.gelu(self.conv1(input_features))
        inputs_embeds = nn.functional.gelu(self.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)

        actual_positions = inputs_embeds.shape[1]
        max_positions = self.embed_positions.weight.shape[0]
        if actual_positions > max_positions:
            raise ValueError(
                f"Input produces {actual_positions} encoder positions, exceeding this model's "
                f"max_source_positions={max_positions}. Truncate the clip or use a larger config."
            )
        embed_pos = self.embed_positions.weight[:actual_positions]  # <-- the actual fix: slice, don't assume full table

        hidden_states = inputs_embeds + embed_pos
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        for idx, encoder_layer in enumerate(self.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            layer_outputs = encoder_layer(
                hidden_states, None,
                layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                output_attentions=output_attentions,
            )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions)

    encoder.forward = types.MethodType(patched_forward, encoder)


def tiny_whisper_config_for_testing(vocab_size: int = 200, num_mel_bins: int = 80) -> WhisperConfig:
    """A deliberately tiny config (d_model=64, 2 encoder + 2 decoder layers)
    -- fast enough to forward+backward on a single CPU core in this sandbox
    (no GPU available here), used ONLY for testing this wrapper's plumbing.
    Real training uses a real pretrained checkpoint (Whisper-small/medium
    per docs/compute_budget.md), never this config.
    """
    return WhisperConfig(
        vocab_size=vocab_size,
        num_mel_bins=num_mel_bins,
        encoder_layers=2,
        encoder_attention_heads=2,
        decoder_layers=2,
        decoder_attention_heads=2,
        decoder_ffn_dim=128,
        encoder_ffn_dim=128,
        d_model=64,
        max_source_positions=64,   # short encoder context -- fine for a test-scale config
        max_target_positions=64,
        decoder_start_token_id=1,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


@dataclasses.dataclass
class WhisperForwardResult:
    loss: torch.Tensor
    encoder_hidden_states: tuple[torch.Tensor, ...]  # one per encoder layer, for phi^pool (Section 4.3)
    logits: torch.Tensor


class WhisperBackbone(nn.Module):
    """Thin wrapper around WhisperForConditionalGeneration."""

    def __init__(self, model: WhisperForConditionalGeneration, *, variable_length: bool = True):
        super().__init__()
        self.model = model
        self.variable_length = variable_length
        if variable_length:
            enable_variable_length_encoder(self.model)

    @classmethod
    def from_config(cls, config: WhisperConfig, *, variable_length: bool = True) -> "WhisperBackbone":
        """Randomly-initialized model from a config -- used for testing only."""
        return cls(WhisperForConditionalGeneration(config), variable_length=variable_length)

    @classmethod
    def from_pretrained(cls, model_name: str = "openai/whisper-small", *, variable_length: bool = True) -> "WhisperBackbone":
        """Real checkpoint -- requires internet access to the HF Hub, NOT
        available in this project's sandbox. Run this on your GPU machine.
        variable_length=True (default) applies the Section 2.1 dynamic-length
        fix; set False only if you specifically want the stock, fixed-length
        behavior (e.g. to sanity-check against a reference implementation).
        """
        return cls(WhisperForConditionalGeneration.from_pretrained(model_name), variable_length=variable_length)

    def forward(
        self,
        input_features: torch.Tensor,   # (B, n_mels, T) log-mel, from features.py
        labels: torch.Tensor,            # (B, L) target token ids, -100 at padding positions (HF convention)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> WhisperForwardResult:
        """Computes L_ASR^{S2S}(theta; x, y) = -sum_l log P_theta(y_l | y_<l, h)
        exactly as defined in Section 4.2 -- transformers' internal
        cross-entropy over shifted labels IS this loss; not an
        approximation of it.
        """
        outputs = self.model(
            input_features=input_features,
            labels=labels,
            output_hidden_states=True,
        )
        return WhisperForwardResult(
            loss=outputs.loss,
            encoder_hidden_states=outputs.encoder_hidden_states,
            logits=outputs.logits,
        )

    def lora_target_linear_names(self, layer_indices: Optional[list[int]] = None) -> list[str]:
        """Enumerate the dotted module names of the Q/K/V/O attention
        projections eligible for LoRA-MoE injection (Section 4.4, Step 17).
        Returns names, not modules, so this can run before any PEFT wiring
        exists -- just inspecting architecture.

        layer_indices=None means "all layers"; otherwise restrict to a
        subset (Section 4.4's "gated layer subset" ablation -- encoder-only
        / decoder-only / both, or a specific numeric subset).
        """
        target_suffixes = ("q_proj", "k_proj", "v_proj", "out_proj")
        names = []
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not name.endswith(target_suffixes):
                continue
            if layer_indices is not None:
                # names look like "model.encoder.layers.3.self_attn.q_proj"
                # -- extract the layer index and filter if requested
                parts = name.split(".")
                try:
                    layer_idx = int(parts[parts.index("layers") + 1])
                except (ValueError, IndexError):
                    continue
                if layer_idx not in layer_indices:
                    continue
            names.append(name)
        return names

    def freeze_base(self) -> None:
        """Freeze every parameter -- the base model stays frozen throughout
        (Section 4.6: theta_0 frozen or lightly fine-tuned; frozen is the
        default). LoRA experts added later (Step 17+) are trainable on top.
        """
        for p in self.model.parameters():
            p.requires_grad = False

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
