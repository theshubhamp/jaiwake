"""Self-contained QAT fake-quantization primitives and BatchNorm folding."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return _RoundSTE.apply(x)


class FakeQuantAct(nn.Module):
    """Activation observer + STE fake-quantizer matching INT8 [-128, 127]."""

    def __init__(
        self,
        relu6: bool = False,
        fixed_range: Tuple[float, float] | None = None,
        ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        self.relu6 = relu6
        self.fixed_range = fixed_range
        self.ema_decay = ema_decay
        self.qat_enabled = False
        self.observe = True

        init_min = fixed_range[0] if fixed_range is not None else (0.0 if relu6 else -3.0)
        init_max = fixed_range[1] if fixed_range is not None else (6.0 if relu6 else 3.0)
        self.register_buffer("min_val", torch.tensor(float(init_min), dtype=torch.float32))
        self.register_buffer("max_val", torch.tensor(float(init_max), dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(fixed_range is not None, dtype=torch.bool))

    def get_qparams(self) -> Tuple[float, int]:
        mn = float(self.min_val.item())
        mx = float(self.max_val.item())
        if self.relu6:
            mn = 0.0
            mx = max(min(mx, 6.0), 1e-4)
            scale = (mx - mn) / 255.0
            return scale, -128
        if mx - mn < 1e-5:
            mx = mn + 1e-5
        scale = (mx - mn) / 255.0
        zp = int(round(-128.0 - mn / scale))
        zp = max(-128, min(127, zp))
        return scale, zp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.relu6:
            x = F.relu6(x)

        if self.training and self.observe and self.fixed_range is None:
            with torch.no_grad():
                b_min = torch.tensor(0.0, device=x.device) if self.relu6 else x.detach().amin()
                b_max = x.detach().amax()
                if self.relu6:
                    b_max = torch.clamp(b_max, min=1e-4, max=6.0)
                if not bool(self.initialized.item()):
                    self.min_val.copy_(b_min)
                    self.max_val.copy_(b_max)
                    self.initialized.fill_(True)
                else:
                    self.min_val.mul_(self.ema_decay).add_(b_min * (1.0 - self.ema_decay))
                    self.max_val.mul_(self.ema_decay).add_(b_max * (1.0 - self.ema_decay))

        if not self.qat_enabled:
            return x

        scale, zp = self.get_qparams()
        q = torch.clamp(round_ste(x / scale) + zp, -128.0, 127.0)
        return (q - zp) * scale


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 [-127, 127] weight fake-quantization."""
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.clamp(max_abs / 127.0, min=1e-8)
    q = torch.clamp(round_ste(w / scale), -127.0, 127.0)
    return q * scale


def fold_conv1d_bn(
    conv: nn.Conv1d, bn: nn.BatchNorm1d
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm1d into Conv1d weights and bias (exact FP32 equivalence)."""
    w = conv.weight.detach().float()
    b = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float32, device=w.device)
    )
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    eps = float(bn.eps)

    inv_std = gamma / torch.sqrt(var + eps)
    w_folded = w * inv_std.view(-1, 1, 1)
    b_folded = (b - mean) * inv_std + beta
    return w_folded, b_folded


def set_qat_mode(module: nn.Module, enabled: bool) -> None:
    """Enable or disable QAT fake-quantization recursively."""
    for m in module.modules():
        if isinstance(m, FakeQuantAct):
            m.qat_enabled = enabled
        if hasattr(m, "qat_enabled"):
            m.qat_enabled = enabled


def set_observer_mode(module: nn.Module, observe: bool) -> None:
    """Enable or freeze activation range observers recursively."""
    for m in module.modules():
        if isinstance(m, FakeQuantAct):
            m.observe = observe
