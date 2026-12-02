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


class SymConv2dBNAct(nn.Module):
    """Symmetric-padded 2D (freq x time) Conv2d + BN + FakeQuantAct for pitch-invariant spectrograms."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        groups: int = 1,
        relu6: bool = True,
        with_act: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.pad_f = (kernel_size[0] - 1) // 2
        self.pad_t = (kernel_size[1] - 1) // 2
        self.qat_enabled = False

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = FakeQuantAct(relu6=relu6) if with_act else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_f > 0 or self.pad_t > 0:
            x = F.pad(x, (self.pad_t, self.pad_t, self.pad_f, self.pad_f), value=0.0)
        if self.qat_enabled:
            mean = self.bn.running_mean
            var = self.bn.running_var
            if self.training:
                y_raw = F.conv2d(x, self.conv.weight, None, self.stride, 0, 1, self.groups)
                _ = self.bn(y_raw)
                mean = y_raw.mean(dim=(0, 2, 3))
                var = y_raw.var(dim=(0, 2, 3), unbiased=False)
            inv_std = self.bn.weight / torch.sqrt(var + self.bn.eps)
            w_fold = self.conv.weight * inv_std.view(-1, 1, 1, 1)
            b_fold = -mean * inv_std + self.bn.bias
            w_q = fake_quant_weight_per_channel(w_fold)
            y = F.conv2d(x, w_q, b_fold, self.stride, 0, 1, self.groups)
        else:
            y = self.bn(self.conv(x))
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
    """Triggered bidirectional verifier over 1.50 s (150 frames × 40, 80, or 120 features; 1D or 2D stem)."""

    def __init__(
        self,
        cfg: ModelConfig,
        in_channels: int | None = None,
        pyramid_zones: int | None = None,
        use_fc1_bn: bool = False,
        use_2d_stem: bool = False,
        stem2d_channels: tuple[int, int, int] = (16, 24, 32),
        teacher_dim: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.qat_enabled = False
        self.in_channels = int(in_channels) if in_channels is not None else int(cfg.audio.n_mels)
        self.use_2d_stem = bool(use_2d_stem)
        self.stem2d_channels = tuple(int(c) for c in stem2d_channels)
        if pyramid_zones is not None:
            self.pyramid_zones = int(pyramid_zones)
        else:
            self.pyramid_zones = 3 if bool(cfg.stage2.temporal_pyramid) else 1
        self.temporal_pyramid = self.pyramid_zones >= 3

        self.input_quant = FakeQuantAct(
            relu6=False, fixed_range=(cfg.audio.input_min, cfg.audio.input_max)
        )
        if self.use_2d_stem:
            n_mels = int(cfg.audio.n_mels)
            assert self.in_channels % n_mels == 0, f"in_channels={self.in_channels} must be multiple of n_mels={n_mels}"
            c2d = self.in_channels // n_mels
            ch1, ch2, ch3 = self.stem2d_channels
            self.stem2d_c1 = SymConv2dBNAct(c2d, ch1, kernel_size=(3, 3), stride=(2, 2))
            self.stem2d_dw2 = SymConv2dBNAct(ch1, ch1, kernel_size=(3, 3), stride=(2, 1), groups=ch1)
            self.stem2d_pw2 = SymConv2dBNAct(ch1, ch2, kernel_size=(1, 1), stride=(1, 1))
            self.stem2d_dw3 = SymConv2dBNAct(ch2, ch2, kernel_size=(3, 3), stride=(2, 1), groups=ch2)
            self.stem2d_pw3 = SymConv2dBNAct(ch2, ch3, kernel_size=(1, 1), stride=(1, 1))
            f_out = (((n_mels + 1) // 2 + 1) // 2 + 1) // 2  # 40 -> 20 -> 10 -> 5
            self.stem = SymConvBNAct(
                in_ch=f_out * ch3,
                out_ch=cfg.stage2.stem_channels,
                kernel_size=1,
                stride=1,
                relu6=True,
                with_act=True,
            )
        else:
            self.stem2d_c1 = None
            self.stem2d_dw2 = None
            self.stem2d_pw2 = None
            self.stem2d_dw3 = None
            self.stem2d_pw3 = None
            self.stem = SymConvBNAct(
                in_ch=self.in_channels,
                out_ch=cfg.stage2.stem_channels,
                kernel_size=cfg.stage2.stem_kernel,
                stride=cfg.stage2.stem_stride,
                relu6=True,
                with_act=True,
            )
        self.blocks = nn.ModuleList([Stage2Block(b) for b in cfg.stage2.blocks])
        last_ch = cfg.stage2.blocks[-1].out_ch
        pool_mult = 2 * self.pyramid_zones
        self.drop1 = nn.Dropout(p=0.25)
        self.fc1 = nn.Linear(last_ch * pool_mult, cfg.stage2.head_hidden, bias=not use_fc1_bn)
        self.fc1_bn = nn.BatchNorm1d(cfg.stage2.head_hidden) if use_fc1_bn else None
        self.fc1_act = FakeQuantAct(relu6=True)
        self.drop2 = nn.Dropout(p=0.20)
        self.fc2 = nn.Linear(cfg.stage2.head_hidden, cfg.num_keywords, bias=True)
        # Training-only auxiliary phoneme CTC head (discarded at .jaiw export -> zero runtime cost)
        self.phoneme_head = nn.Conv1d(last_ch, cfg.num_phonemes, kernel_size=1, bias=True)
        # Training-only ASR-teacher feature distillation projector (discarded at .jaiw export)
        self.teacher_proj = nn.Conv1d(last_ch, int(teacher_dim), kernel_size=1, bias=True) if teacher_dim > 0 else None

    @staticmethod
    def temporal_zone_bounds(t_len: int, n_zones: int = 3) -> tuple[tuple[int, int], ...]:
        """Deterministic temporal pyramid splits (1, 3, 6, or 10 phoneme-order zones)."""
        if n_zones == 10:
            cuts = [
                (t_len * 12) // 50,
                (t_len * 20) // 50,
                (t_len * 24) // 50,
                (t_len * 28) // 50,
                (t_len * 32) // 50,
                (t_len * 36) // 50,
                (t_len * 40) // 50,
                (t_len * 43) // 50,
                (t_len * 46) // 50,
            ]
            bounds = [(0, cuts[0])]
            for i in range(8):
                bounds.append((cuts[i], cuts[i + 1]))
            bounds.append((cuts[8], t_len))
            return tuple(bounds)
        if n_zones == 6:
            z1 = (t_len * 10) // 38
            z2 = (t_len * 18) // 38
            z3 = (t_len * 24) // 38
            z4 = (t_len * 29) // 38
            z5 = (t_len * 34) // 38
            return ((0, z1), (z1, z2), (z2, z3), (z3, z4), (z4, z5), (z5, t_len))
        if n_zones == 3:
            z1 = (t_len * 7) // 19   # 7 for T=19 -> [0:7]
            z2 = (t_len * 14) // 19  # 14 for T=19 -> [7:14], [14:19]
            return ((0, z1), (z1, z2), (z2, t_len))
        return ((0, t_len),)

    def forward(self, x: torch.Tensor, return_phonemes: bool = False, return_teacher_feat: bool = False):
        """Forward over a 150-frame window.

        Args:
            x: [B, 150, C_in] float PCEN (C_in=40) or Dual PCEN+LogMel (C_in=80).
        Returns:
            logits: [B, num_keywords] (or tuple (logits, phoneme_logits [B, T_out, num_phonemes]))
        """
        h = x.transpose(1, 2)  # [B, C_in, 150]
        h = self.input_quant(h)
        if self.use_2d_stem:
            b_sz, _, t_len = h.shape
            n_mels = int(self.cfg.audio.n_mels)
            c2d = self.in_channels // n_mels
            h2 = h.reshape(b_sz, c2d, n_mels, t_len)
            assert self.stem2d_c1 is not None and self.stem2d_dw2 is not None and self.stem2d_pw2 is not None
            assert self.stem2d_dw3 is not None and self.stem2d_pw3 is not None
            h2 = self.stem2d_c1(h2)
            h2 = self.stem2d_pw2(self.stem2d_dw2(h2))
            h2 = self.stem2d_pw3(self.stem2d_dw3(h2))
            # Flatten in (f, c) order -> matches zero-copy C++20 [t][f * 32 + c] layout!
            h = h2.permute(0, 2, 1, 3).reshape(b_sz, h2.shape[2] * h2.shape[1], h2.shape[3])
        h = self.stem(h)
        for blk in self.blocks:
            h = blk(h)

        parts = []
        for s, e in self.temporal_zone_bounds(h.shape[-1], self.pyramid_zones):
            seg = h[:, :, s:e]
            parts.append(seg.mean(dim=-1))
            parts.append(seg.amax(dim=-1))
        pooled = self.drop1(torch.cat(parts, dim=1))

        if self.fc1_bn is not None:
            if self.qat_enabled:
                mean = self.fc1_bn.running_mean
                var = self.fc1_bn.running_var
                if self.training:
                    y_raw = F.linear(pooled, self.fc1.weight, None)
                    _ = self.fc1_bn(y_raw)
                    mean = y_raw.mean(dim=0)
                    var = y_raw.var(dim=0, unbiased=False)
                inv_std = self.fc1_bn.weight / torch.sqrt(var + self.fc1_bn.eps)
                w1_fold = self.fc1.weight * inv_std.view(-1, 1)
                b1_fold = -mean * inv_std + self.fc1_bn.bias
                h_fc = F.linear(pooled, fake_quant_weight_per_channel(w1_fold), b1_fold)
            else:
                h_fc = self.fc1_bn(self.fc1(pooled))
        else:
            w1 = fake_quant_weight_per_channel(self.fc1.weight) if self.qat_enabled else self.fc1.weight
            h_fc = F.linear(pooled, w1, self.fc1.bias)
        h_fc = self.drop2(self.fc1_act(h_fc))

        w2 = fake_quant_weight_per_channel(self.fc2.weight) if self.qat_enabled else self.fc2.weight
        logits = F.linear(h_fc, w2, self.fc2.bias)
        if return_phonemes and return_teacher_feat:
            ph_logits = self.phoneme_head(h).transpose(1, 2)
            t_feat = self.teacher_proj(h).transpose(1, 2) if self.teacher_proj is not None else h.transpose(1, 2)
            return logits, ph_logits, t_feat
        if return_phonemes:
            ph_logits = self.phoneme_head(h).transpose(1, 2)
            return logits, ph_logits
        if return_teacher_feat:
            t_feat = self.teacher_proj(h).transpose(1, 2) if self.teacher_proj is not None else h.transpose(1, 2)
            return logits, t_feat
        return logits

    def count_inference_params(self) -> int:
        total = 0
        if self.use_2d_stem:
            for layer in (self.stem2d_c1, self.stem2d_dw2, self.stem2d_pw2, self.stem2d_dw3, self.stem2d_pw3):
                assert layer is not None
                total += layer.conv.weight.numel() + layer.out_ch
        total += self.stem.conv.weight.numel() + self.stem.out_ch
        for blk in self.blocks:
            total += blk.dw.conv.weight.numel() + blk.dw.out_ch
            total += blk.pw1.conv.weight.numel() + blk.pw1.out_ch
            total += blk.pw2.conv.weight.numel() + blk.pw2.out_ch
            if blk.skip_proj is not None:
                total += blk.skip_proj.conv.weight.numel() + blk.skip_proj.out_ch
        total += self.fc1.weight.numel() + self.fc1.out_features
        total += self.fc2.weight.numel() + self.fc2.bias.numel()
        return total
