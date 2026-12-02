"""Stage 2: Triggered Bidirectional Context Micro-Verifier (1.5 s window)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jaiwake.config import ModelConfig, Stage2BlockConfig
from jaiwake.models.qat import FakeQuantAct, fake_quant_weight_per_channel


class SymConvBNAct(nn.Module):
    """Symmetric-padded (bidirectional) Conv1d + BN + optional FakeQuantAct."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        relu6: bool = True,
        with_act: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.pad = ((kernel_size - 1) * dilation) // 2
        self.qat_enabled = False

        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = FakeQuantAct(relu6=relu6) if with_act else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad), value=0.0)
        if self.qat_enabled:
            mean = self.bn.running_mean
            var = self.bn.running_var
            if self.training:
                y_raw = F.conv1d(
                    x, self.conv.weight, None, self.stride, 0, self.dilation, self.groups
                )
                _ = self.bn(y_raw)
                mean = y_raw.mean(dim=(0, 2))
                var = y_raw.var(dim=(0, 2), unbiased=False)
            inv_std = self.bn.weight / torch.sqrt(var + self.bn.eps)
            w_fold = self.conv.weight * inv_std.view(-1, 1, 1)
            b_fold = -mean * inv_std + self.bn.bias
            w_q = fake_quant_weight_per_channel(w_fold)
            y = F.conv1d(x, w_q, b_fold, self.stride, 0, self.dilation, self.groups)
        else:
            y = self.conv(x)
            y = self.bn(y)

        if self.act is not None:
            y = self.act(y)
        return y


class Stage2Block(nn.Module):
    """Bidirectional Depthwise-Separable Residual Block."""

    def __init__(self, cfg: Stage2BlockConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.dw = SymConvBNAct(
            cfg.in_ch,
            cfg.in_ch,
            kernel_size=cfg.kernel,
            stride=cfg.stride,
            dilation=cfg.dilation,
            groups=cfg.in_ch,
            relu6=True,
            with_act=True,
        )
        self.pw1 = SymConvBNAct(cfg.in_ch, cfg.mid_ch, kernel_size=1, relu6=True, with_act=True)
        self.pw2 = SymConvBNAct(cfg.mid_ch, cfg.out_ch, kernel_size=1, relu6=False, with_act=True)

        self.has_skip_proj = (cfg.in_ch != cfg.out_ch) or (cfg.stride != 1)
        if self.has_skip_proj:
            self.skip_proj = SymConvBNAct(
                cfg.in_ch,
                cfg.out_ch,
                kernel_size=1,
                stride=cfg.stride,
                relu6=False,
                with_act=True,
            )
        else:
            self.skip_proj = None
        self.out_act = FakeQuantAct(relu6=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.pw1(h)
        h = self.pw2(h)
        skip = self.skip_proj(x) if self.skip_proj is not None else x
        return self.out_act(skip + h)


class Stage2VerifierModel(nn.Module):
    """Triggered bidirectional verifier over 1.50 s (150 frames × 40 mels)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.qat_enabled = False

        self.input_quant = FakeQuantAct(
            relu6=False, fixed_range=(cfg.audio.input_min, cfg.audio.input_max)
        )
        self.stem = SymConvBNAct(
            in_ch=cfg.audio.n_mels,
            out_ch=cfg.stage2.stem_channels,
            kernel_size=cfg.stage2.stem_kernel,
            stride=cfg.stage2.stem_stride,
            relu6=True,
            with_act=True,
        )
        self.blocks = nn.ModuleList([Stage2Block(b) for b in cfg.stage2.blocks])
        last_ch = cfg.stage2.blocks[-1].out_ch
        self.temporal_pyramid = bool(cfg.stage2.temporal_pyramid)
        # 3-zone temporal pyramid [0:7, 7:14, 14:19] (avg + max per zone = 6*C) vs global (2*C)
        pool_mult = 6 if self.temporal_pyramid else 2
        self.drop1 = nn.Dropout(p=0.25)
        self.fc1 = nn.Linear(last_ch * pool_mult, cfg.stage2.head_hidden, bias=True)
        self.fc1_act = FakeQuantAct(relu6=True)
        self.drop2 = nn.Dropout(p=0.20)
        self.fc2 = nn.Linear(cfg.stage2.head_hidden, cfg.num_keywords, bias=True)

    @staticmethod
    def temporal_zone_bounds(t_len: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """Deterministic 3-zone split: left context, word body, word tail + right boundary."""
        z1 = (t_len * 7) // 19   # 7 for T=19 -> [0:7]
        z2 = (t_len * 14) // 19  # 14 for T=19 -> [7:14], [14:19]
        return (0, z1), (z1, z2), (z2, t_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward over a 150-frame window.

        Args:
            x: [B, 150, 40] float PCEN features.
        Returns:
            logits: [B, num_keywords]
        """
        h = x.transpose(1, 2)  # [B, 40, 150]
        h = self.input_quant(h)
        h = self.stem(h)
        for blk in self.blocks:
            h = blk(h)

        if self.temporal_pyramid:
            parts = []
            for s, e in self.temporal_zone_bounds(h.shape[-1]):
                seg = h[:, :, s:e]
                parts.append(seg.mean(dim=-1))
                parts.append(seg.amax(dim=-1))
            pooled = self.drop1(torch.cat(parts, dim=1))  # [B, 768]
        else:
            avg_p = h.mean(dim=-1)
            max_p = h.amax(dim=-1)
            pooled = self.drop1(torch.cat([avg_p, max_p], dim=1))  # [B, 256]

        w1 = fake_quant_weight_per_channel(self.fc1.weight) if self.qat_enabled else self.fc1.weight
        h_fc = F.linear(pooled, w1, self.fc1.bias)
        h_fc = self.drop2(self.fc1_act(h_fc))

        w2 = fake_quant_weight_per_channel(self.fc2.weight) if self.qat_enabled else self.fc2.weight
        return F.linear(h_fc, w2, self.fc2.bias)

    def count_inference_params(self) -> int:
        total = 0
        total += self.stem.conv.weight.numel() + self.stem.out_ch
        for blk in self.blocks:
            total += blk.dw.conv.weight.numel() + blk.dw.out_ch
            total += blk.pw1.conv.weight.numel() + blk.pw1.out_ch
            total += blk.pw2.conv.weight.numel() + blk.pw2.out_ch
            if blk.skip_proj is not None:
                total += blk.skip_proj.conv.weight.numel() + blk.skip_proj.out_ch
        total += self.fc1.weight.numel() + self.fc1.bias.numel()
        total += self.fc2.weight.numel() + self.fc2.bias.numel()
        return total
