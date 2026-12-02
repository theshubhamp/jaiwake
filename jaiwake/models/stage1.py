"""Stage 1: Always-on Causal Streaming Multi-Scale Depthwise-Separable TCN."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from jaiwake.config import ModelConfig, Stage1BlockConfig
from jaiwake.models.qat import FakeQuantAct, fake_quant_weight_per_channel


class CausalConvBNAct(nn.Module):
    """Causal Conv1d + BatchNorm1d + optional FakeQuantAct (supports batch & streaming)."""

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
        self.left_pad = (kernel_size - 1) * dilation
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

    def _conv_bn_forward(self, x_padded: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            # Simulate BN-folded weight quantization during QAT
            mean = self.bn.running_mean
            var = self.bn.running_var
            if self.training:
                # Update BN stats via standard forward on unquantized weight first
                y_raw = F.conv1d(
                    x_padded, self.conv.weight, None, self.stride, 0, self.dilation, self.groups
                )
                _ = self.bn(y_raw)
                mean = y_raw.mean(dim=(0, 2))
                var = y_raw.var(dim=(0, 2), unbiased=False)
            inv_std = self.bn.weight / torch.sqrt(var + self.bn.eps)
            w_fold = self.conv.weight * inv_std.view(-1, 1, 1)
            b_fold = -mean * inv_std + self.bn.bias
            w_q = fake_quant_weight_per_channel(w_fold)
            y = F.conv1d(x_padded, w_q, b_fold, self.stride, 0, self.dilation, self.groups)
        else:
            y = self.conv(x_padded)
            y = self.bn(y)

        if self.act is not None:
            y = self.act(y)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0), value=0.0)
        return self._conv_bn_forward(x)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Buffer of shape [B, in_ch, left_pad + 1]
        return torch.zeros(batch_size, self.in_ch, self.left_pad + 1, device=device, dtype=dtype)

    def step(self, x_frame: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process a single time step [B, in_ch] (stride must be 1)."""
        if self.left_pad == 0:
            y = self._conv_bn_forward(x_frame.unsqueeze(-1)).squeeze(-1)
            return y, state
        new_state = torch.cat([state[:, :, 1:], x_frame.unsqueeze(-1)], dim=-1)
        y = self._conv_bn_forward(new_state).squeeze(-1)
        return y, new_state


class Stage1Block(nn.Module):
    """Causal Depthwise-Separable Residual Block with QAT observers."""

    def __init__(self, cfg: Stage1BlockConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.dw = CausalConvBNAct(
            cfg.in_ch,
            cfg.in_ch,
            kernel_size=cfg.kernel,
            stride=1,
            dilation=cfg.dilation,
            groups=cfg.in_ch,
            relu6=True,
            with_act=True,
        )
        self.pw1 = CausalConvBNAct(
            cfg.in_ch, cfg.mid_ch, kernel_size=1, relu6=True, with_act=True
        )
        self.pw2 = CausalConvBNAct(
            cfg.mid_ch, cfg.out_ch, kernel_size=1, relu6=False, with_act=True
        )
        self.has_skip_proj = cfg.in_ch != cfg.out_ch
        if self.has_skip_proj:
            self.skip_proj = CausalConvBNAct(
                cfg.in_ch, cfg.out_ch, kernel_size=1, relu6=False, with_act=True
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

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.dw.init_state(batch_size, device, dtype)

    def step(self, x_frame: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, new_state = self.dw.step(x_frame, state)
        h, _ = self.pw1.step(h, state)
        h, _ = self.pw2.step(h, state)
        if self.skip_proj is not None:
            skip, _ = self.skip_proj.step(x_frame, state)
        else:
            skip = x_frame
        out = self.out_act(skip + h)
        return out, new_state


class Stage1StreamingModel(nn.Module):
    """Always-on Stage-1 Causal Streaming Hotword Backbone + Aux Phoneme Head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.qat_enabled = False

        self.input_quant = FakeQuantAct(
            relu6=False, fixed_range=(cfg.audio.input_min, cfg.audio.input_max)
        )
        self.stem = CausalConvBNAct(
            in_ch=cfg.audio.n_mels,
            out_ch=cfg.stage1.stem_channels,
            kernel_size=cfg.stage1.stem_kernel,
            stride=cfg.stage1.stem_stride,
            dilation=1,
            groups=1,
            relu6=True,
            with_act=True,
        )
        self.blocks = nn.ModuleList([Stage1Block(b) for b in cfg.stage1.blocks])
        last_ch = cfg.stage1.blocks[-1].out_ch
        self.wake_head = nn.Conv1d(last_ch, cfg.num_keywords, kernel_size=1, bias=True)
        # Training-only auxiliary head (discarded during .jaiw export)
        self.phoneme_head = nn.Conv1d(last_ch, cfg.num_phonemes, kernel_size=1, bias=True)

    def forward(
        self, x: torch.Tensor, return_phonemes: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Batch forward.

        Args:
            x: [B, T, n_mels] float PCEN features.
        Returns:
            wake_logits: [B, T_out, num_keywords] (T_out = ceil(T / 2))
            optional phoneme_logits: [B, T_out, num_phonemes]
        """
        h = x.transpose(1, 2)  # [B, 40, T]
        h = self.input_quant(h)
        h = self.stem(h)
        for blk in self.blocks:
            h = blk(h)

        w_head = (
            fake_quant_weight_per_channel(self.wake_head.weight)
            if self.qat_enabled
            else self.wake_head.weight
        )
        wake_logits = F.conv1d(h, w_head, self.wake_head.bias).transpose(1, 2)
        if return_phonemes:
            ph_logits = self.phoneme_head(h).transpose(1, 2)
            return wake_logits, ph_logits
        return wake_logits

    def init_stream_state(
        self, batch_size: int = 1, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> Dict[str, object]:
        if device is None:
            device = next(self.parameters()).device
        return {
            "frame_idx": 0,
            "stem": self.stem.init_state(batch_size, device, dtype),
            "blocks": [b.init_state(batch_size, device, dtype) for b in self.blocks],
        }

    def step(
        self, frame: torch.Tensor, state: Dict[str, object]
    ) -> Tuple[Optional[torch.Tensor], Dict[str, object]]:
        """Process one 10 ms frame [B, n_mels]. Emits wake logits [B, num_keywords] every 2 frames."""
        frame_q = self.input_quant(frame)
        stem_buf: torch.Tensor = state["stem"]  # type: ignore[assignment]
        stem_buf = torch.cat([stem_buf[:, :, 1:], frame_q.unsqueeze(-1)], dim=-1)
        frame_idx: int = state["frame_idx"]  # type: ignore[assignment]
        state["stem"] = stem_buf
        state["frame_idx"] = frame_idx + 1

        if frame_idx % self.cfg.stage1.stem_stride != 0:
            return None, state

        # Stem conv over full [B, 40, k] window
        h = self.stem._conv_bn_forward(stem_buf).squeeze(-1)
        block_states: List[torch.Tensor] = state["blocks"]  # type: ignore[assignment]
        for i, blk in enumerate(self.blocks):
            h, block_states[i] = blk.step(h, block_states[i])

        w_head = (
            fake_quant_weight_per_channel(self.wake_head.weight)
            if self.qat_enabled
            else self.wake_head.weight
        )
        logits = F.conv1d(h.unsqueeze(-1), w_head, self.wake_head.bias).squeeze(-1)
        return logits, state

    def count_inference_params(self) -> int:
        """Count parameters exported for Pi 5 inference (excluding BN & training phoneme head)."""
        total = 0
        total += self.stem.conv.weight.numel() + self.stem.out_ch
        for blk in self.blocks:
            total += blk.dw.conv.weight.numel() + blk.dw.out_ch
            total += blk.pw1.conv.weight.numel() + blk.pw1.out_ch
            total += blk.pw2.conv.weight.numel() + blk.pw2.out_ch
            if blk.skip_proj is not None:
                total += blk.skip_proj.conv.weight.numel() + blk.skip_proj.out_ch
        total += self.wake_head.weight.numel() + self.wake_head.bias.numel()
        return total
