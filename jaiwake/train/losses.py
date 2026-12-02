"""Asymmetric focal wake-word loss and auxiliary phoneme CTC loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricFocalWakeLoss(nn.Module):
    """Multi-label focal BCE with stronger focus on hard false accepts (confusables).

    Penalizes false-positive spikes aggressively (via neg_weight & gamma_neg) while
    preserving crisp recall on positive wake windows.
    """

    def __init__(
        self,
        gamma_pos: float = 1.0,
        gamma_neg: float = 2.5,
        pos_weight: float = 2.5,
        neg_weight: float = 2.5,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        smooth_targets = (
            targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            if self.label_smoothing > 0.0
            else targets
        )
        bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")
        probs = torch.sigmoid(logits)

        p_t_pos = probs.clamp(min=1e-6, max=1.0 - 1e-6)
        p_t_neg = (1.0 - probs).clamp(min=1e-6, max=1.0 - 1e-6)

        mod_pos = self.pos_weight * torch.pow(1.0 - p_t_pos, self.gamma_pos)
        mod_neg = self.neg_weight * torch.pow(1.0 - p_t_neg, self.gamma_neg)
        loss = torch.where(targets > 0.5, mod_pos * bce, mod_neg * bce)

        if sample_weights is not None:
            # Broadcast [B] across remaining dims
            shape = [sample_weights.shape[0]] + [1] * (loss.ndim - 1)
            loss = loss * sample_weights.view(*shape)

        return loss.mean()


class AuxPhonemeCTCLoss(nn.Module):
    """Training-only phoneme CTC auxiliary supervision for Stage-1 & Stage-2 backbones."""

    def __init__(self, blank_id: int = 0) -> None:
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    def forward(
        self,
        phoneme_logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        # phoneme_logits: [B, T, V] -> [T, B, V]
        log_probs = F.log_softmax(phoneme_logits, dim=-1).transpose(0, 1)
        return self.ctc(log_probs, targets, input_lengths, target_lengths)


class Stage2BgSoftmaxFocalLoss(nn.Module):
    """Hybrid 5-class implicit-background Softmax CE + Asymmetric Focal BCE for Stage-2.

    Fixes background reference logit z_bg = 0.0 so P(kw=k) = exp(z_k) / (1 + sum_j exp(z_j)).
    Enforces crisp separation between every wake word, competing wake words, and 'other speech'
    without changing the 4-output inference head.
    """

    def __init__(
        self,
        pos_weight: float = 2.0,
        neg_weight: float = 2.8,
        gamma_pos: float = 1.0,
        gamma_neg: float = 3.0,
        ce_gamma: float = 2.0,
        ce_mix: float = 0.55,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.focal_bce = AsymmetricFocalWakeLoss(
            gamma_pos=gamma_pos,
            gamma_neg=gamma_neg,
            pos_weight=pos_weight,
            neg_weight=neg_weight,
            label_smoothing=label_smoothing,
        )
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.ce_gamma = ce_gamma
        self.ce_mix = ce_mix
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # logits: [B, 4], targets: [B, 4] one-hot (or all-zero for negative)
        bce_loss = self.focal_bce(logits, targets, sample_weights)

        zeros_bg = torch.zeros(logits.shape[0], 1, device=logits.device, dtype=logits.dtype)
        logits_5 = torch.cat([zeros_bg, logits], dim=1)  # [B, 5]; class 0 = background
        is_pos = targets.amax(dim=1) > 0.5
        cls_idx = torch.where(is_pos, targets.argmax(dim=1) + 1, torch.zeros_like(is_pos, dtype=torch.long))

        ce_raw = F.cross_entropy(
            logits_5, cls_idx, reduction="none", label_smoothing=self.label_smoothing
        )
        probs_5 = torch.softmax(logits_5, dim=1)
        p_t = probs_5.gather(1, cls_idx.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0 - 1e-6)
        focal_mod = torch.pow(1.0 - p_t, self.ce_gamma)
        cls_w = torch.where(
            is_pos,
            torch.full_like(ce_raw, self.pos_weight),
            torch.full_like(ce_raw, self.neg_weight),
        )
        ce_loss = focal_mod * cls_w * ce_raw
        if sample_weights is not None:
            ce_loss = ce_loss * sample_weights
        return (1.0 - self.ce_mix) * bce_loss + self.ce_mix * ce_loss.mean()
