"""Reproducible two-stage (Stage 1 + Stage 2) FP32 -> QAT trainer & .jaiw exporter.

Supports multi-task auxiliary phoneme CTC supervision for Stage 1, real MUSAN/RIR
augmentation, checkpoint resumption for hard-negative fine-tuning, and
validation monitoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from jaiwake.config import DEFAULT_MODEL_CONFIG, ModelConfig, load_model_config
from jaiwake.data.corpora import load_path_list
from jaiwake.data.dataset import (
    Stage1ManifestDataset,
    Stage2WindowDataset,
    SyntheticSmokeDataset,
    collate_stage1,
    load_manifest,
)
from jaiwake.export import export_jaiw_file, quantize_models_to_bundle
from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel
from jaiwake.models.qat import set_observer_mode, set_qat_mode
from jaiwake.train.losses import AsymmetricFocalWakeLoss, AuxPhonemeCTCLoss, Stage2BgSoftmaxFocalLoss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _unpack_stage1_batch(batch):
    if len(batch) == 5:
        return batch
    feats, targets, weights = batch
    return feats, targets, weights, torch.zeros(0, dtype=torch.long), torch.zeros(
        feats.shape[0], dtype=torch.long
    )


def train_stage1(
    cfg: ModelConfig,
    train_loader: DataLoader,
    device: torch.device,
    fp32_epochs: int = 25,
    qat_epochs: int = 6,
    lr: float = 2e-3,
    aux_ctc_weight: float = 0.15,
    val_loader: Optional[DataLoader] = None,
    init_state_dict: Optional[dict] = None,
    pos_weight: float = 2.4,
    neg_weight: float = 2.4,
    use_amp: bool = True,
) -> Stage1StreamingModel:
    model = Stage1StreamingModel(cfg).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)

    criterion = AsymmetricFocalWakeLoss(
        gamma_pos=1.0, gamma_neg=2.5, pos_weight=pos_weight, neg_weight=neg_weight, label_smoothing=0.02
    )
    ctc_criterion = AuxPhonemeCTCLoss(blank_id=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    total_epochs = max(1, fp32_epochs + qat_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    for epoch in range(total_epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        if epoch == fp32_epochs and qat_epochs > 0:
            set_qat_mode(model, True)
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.25
        if epoch == total_epochs - 1 and qat_epochs > 0:
            set_observer_mode(model, False)

        model.train()
        running_wake = 0.0
        running_ctc = 0.0
        steps = 0
        for batch in train_loader:
            feats, targets, weights, ph_flat, ph_lengths = _unpack_stage1_batch(batch)
            feats = feats.to(device)
            targets = targets.to(device)
            weights = torch.clamp(weights.to(device), max=4.5)

            optimizer.zero_grad(set_to_none=True)
            use_ctc = aux_ctc_weight > 0.0 and int(ph_lengths.sum().item()) > 0
            amp_on = bool(use_amp and epoch < fp32_epochs and device.type in ("mps", "cuda"))
            amp_dtype = torch.bfloat16 if device.type == "mps" else torch.float16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                if use_ctc:
                    wake_logits, ph_logits = model(feats, return_phonemes=True)
                else:
                    wake_logits = model(feats)
                    ph_logits = None
            wake_logits = wake_logits.float()
            if use_ctc and ph_logits is not None:
                ph_logits = ph_logits.float()
                wake_loss = criterion(wake_logits, targets, weights)
                # Compute CTC only over samples in the batch that carry phoneme labels
                valid_mask = ph_lengths > 0
                valid_ph_logits = ph_logits[valid_mask]
                valid_ph_lens = ph_lengths[valid_mask]
                in_lens = torch.full(
                    (valid_ph_logits.shape[0],),
                    valid_ph_logits.shape[1],
                    dtype=torch.long,
                )
                # MPS lacks native CTCLoss -> compute CTC on CPU seamlessly when on MPS
                ctc_loss = ctc_criterion(
                    valid_ph_logits.cpu() if device.type == "mps" else valid_ph_logits,
                    ph_flat.cpu() if device.type == "mps" else ph_flat.to(device),
                    in_lens.cpu() if device.type == "mps" else in_lens.to(device),
                    valid_ph_lens.cpu() if device.type == "mps" else valid_ph_lens.to(device),
                ).to(device)
                loss = wake_loss + aux_ctc_weight * ctc_loss
                running_ctc += float(ctc_loss.item())
            else:
                wake_loss = criterion(wake_logits, targets, weights)
                loss = wake_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_wake += float(wake_loss.item())
            steps += 1
        scheduler.step()

        phase = "QAT" if epoch >= fp32_epochs else "FP32"
        msg = (
            f"[Stage1 {phase}] epoch={epoch + 1}/{total_epochs} "
            f"wake={running_wake / max(steps, 1):.4f} ctc={running_ctc / max(steps, 1):.4f}"
        )
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            v_steps = 0
            with torch.inference_mode():
                for vbatch in val_loader:
                    vf, vt, vw, _, _ = _unpack_stage1_batch(vbatch)
                    vl = model(vf.to(device))
                    val_loss += float(criterion(vl, vt.to(device), vw.to(device)).item())
                    v_steps += 1
            msg += f" val_wake={val_loss / max(v_steps, 1):.4f}"
        print(msg, flush=True)

    model.cpu().eval()
    return model


def train_stage2(
    cfg: ModelConfig,
    train_loader: DataLoader,
    device: torch.device,
    fp32_epochs: int = 20,
    qat_epochs: int = 6,
    lr: float = 1.5e-3,
    val_loader: Optional[DataLoader] = None,
    init_state_dict: Optional[dict] = None,
    pos_weight: float = 2.2,
    neg_weight: float = 2.8,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.02,
    select_best_val: bool = True,
    aux_ctc_weight: float = 0.15,
    use_bg_softmax: bool = True,
    ce_mix: float = 0.55,
    in_channels: Optional[int] = None,
    pyramid_zones: Optional[int] = None,
    use_fc1_bn: bool = False,
    use_2d_stem: bool = False,
    stem2d_channels: tuple[int, int, int] = (16, 24, 32),
    full_kd_teachers: Optional[list[torch.nn.Module]] = None,
    full_kd_weight: float = 0.0,
    full_kd_temp: float = 1.5,
    full_kd_pos_only: bool = False,
    fp32_ckpt_path: Optional[Path] = None,
    use_amp: bool = True,
) -> Stage2VerifierModel:
    model = Stage2VerifierModel(
        cfg,
        in_channels=in_channels,
        pyramid_zones=pyramid_zones,
        use_fc1_bn=use_fc1_bn,
        use_2d_stem=use_2d_stem,
        stem2d_channels=stem2d_channels,
    ).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)
    kd_teachers: list[torch.nn.Module] = []
    if full_kd_teachers:
        for t in full_kd_teachers:
            t = t.to(device).eval()
            for p in t.parameters():
                p.requires_grad_(False)
            kd_teachers.append(t)

    if use_bg_softmax:
        criterion: torch.nn.Module = Stage2BgSoftmaxFocalLoss(
            pos_weight=pos_weight,
            neg_weight=neg_weight,
            gamma_pos=1.0,
            gamma_neg=3.0,
            ce_gamma=2.0,
            ce_mix=ce_mix,
            label_smoothing=label_smoothing,
        )
    else:
        criterion = AsymmetricFocalWakeLoss(
            gamma_pos=1.0,
            gamma_neg=3.0,
            pos_weight=pos_weight,
            neg_weight=neg_weight,
            label_smoothing=label_smoothing,
        )
    ctc_criterion = AuxPhonemeCTCLoss(blank_id=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = max(1, fp32_epochs + qat_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    best_val_loss = float("inf")
    best_fp32_state: Optional[dict] = None
    best_qat_val = float("inf")
    best_qat_state: Optional[dict] = None

    for epoch in range(total_epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        if epoch == fp32_epochs and qat_epochs > 0:
            if select_best_val and best_fp32_state is not None:
                model.load_state_dict(best_fp32_state, strict=True)
                print(f"[Stage2] Restored best FP32 checkpoint (val_loss={best_val_loss:.4f}) for QAT", flush=True)
            if fp32_ckpt_path is not None:
                fp32_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, fp32_ckpt_path)
            set_qat_mode(model, True)
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.25
        if epoch == total_epochs - 1 and qat_epochs > 0:
            set_observer_mode(model, False)

        model.train()
        running = 0.0
        running_ctc = 0.0
        steps = 0
        for batch in train_loader:
            feats, targets, weights, ph_flat, ph_lengths = _unpack_stage1_batch(batch)
            feats = feats.to(device)
            targets = targets.to(device)
            weights = torch.clamp(weights.to(device), max=4.5)

            optimizer.zero_grad(set_to_none=True)
            use_ctc = aux_ctc_weight > 0.0 and int(ph_lengths.sum().item()) > 0
            amp_on = bool(use_amp and epoch < fp32_epochs and device.type in ("mps", "cuda"))
            amp_dtype = torch.bfloat16 if device.type == "mps" else torch.float16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                if use_ctc:
                    logits, ph_logits = model(feats, return_phonemes=True)
                else:
                    logits = model(feats)
                    ph_logits = None
            logits = logits.float()
            if use_ctc and ph_logits is not None:
                ph_logits = ph_logits.float()
                wake_loss = criterion(logits, targets, weights)
                valid_mask = ph_lengths > 0
                valid_ph_logits = ph_logits[valid_mask]
                valid_ph_lens = ph_lengths[valid_mask]
                in_lens = torch.full(
                    (valid_ph_logits.shape[0],),
                    valid_ph_logits.shape[1],
                    dtype=torch.long,
                )
                ctc_loss = ctc_criterion(
                    valid_ph_logits.cpu() if device.type == "mps" else valid_ph_logits,
                    ph_flat.cpu() if device.type == "mps" else ph_flat.to(device),
                    in_lens.cpu() if device.type == "mps" else in_lens.to(device),
                    valid_ph_lens.cpu() if device.type == "mps" else valid_ph_lens.to(device),
                ).to(device)
                loss = wake_loss + aux_ctc_weight * ctc_loss
                running_ctc += float(ctc_loss.item())
            else:
                wake_loss = criterion(logits, targets, weights)
                loss = wake_loss

            if kd_teachers and full_kd_weight > 0.0:
                with torch.inference_mode():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        t_sum = None
                        for t_mod in kd_teachers:
                            tl = t_mod(feats).float()
                            t_sum = tl if t_sum is None else (t_sum + tl)
                        t_logits = t_sum / float(len(kd_teachers))
                temp = float(max(full_kd_temp, 0.5))
                if full_kd_pos_only:
                    pos_rows = targets.sum(dim=1) > 0.5
                    if bool(pos_rows.any().item()):
                        sl = logits[pos_rows]
                        tl = t_logits[pos_rows]
                        zeros = torch.zeros((sl.shape[0], 1), device=sl.device, dtype=sl.dtype)
                        t_p5 = torch.softmax(torch.cat([zeros, tl / temp], dim=1), dim=1)
                        s_lp5 = torch.log_softmax(torch.cat([zeros, sl / temp], dim=1), dim=1)
                        kl_5 = torch.nn.functional.kl_div(s_lp5, t_p5, reduction="batchmean") * (temp * temp)
                        t_sig = torch.sigmoid(tl / temp)
                        bce_sig = torch.nn.functional.binary_cross_entropy_with_logits(
                            sl / temp, t_sig, reduction="mean"
                        ) * (temp * temp)
                        loss = loss + full_kd_weight * (0.65 * kl_5 + 0.35 * bce_sig)
                else:
                    zeros = torch.zeros((logits.shape[0], 1), device=logits.device, dtype=logits.dtype)
                    t_5 = torch.cat([zeros, t_logits / temp], dim=1)
                    s_5 = torch.cat([zeros, logits / temp], dim=1)
                    t_p5 = torch.softmax(t_5, dim=1)
                    s_lp5 = torch.log_softmax(s_5, dim=1)
                    kl_5 = torch.nn.functional.kl_div(s_lp5, t_p5, reduction="batchmean") * (temp * temp)
                    t_sig = torch.sigmoid(t_logits / temp)
                    bce_sig = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits / temp, t_sig, reduction="mean"
                    ) * (temp * temp)
                    loss = loss + full_kd_weight * (0.65 * kl_5 + 0.35 * bce_sig)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running += float(wake_loss.item())
            steps += 1
        scheduler.step()

        phase = "QAT" if epoch >= fp32_epochs else "FP32"
        msg = f"[Stage2 {phase}] epoch={epoch + 1}/{total_epochs} loss={running / max(steps, 1):.4f}"
        if running_ctc > 0.0:
            msg += f" ctc={running_ctc / max(steps, 1):.4f}"
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            v_steps = 0
            with torch.inference_mode():
                for vbatch in val_loader:
                    vf, vt, vw, _, _ = _unpack_stage1_batch(vbatch)
                    vl = model(vf.to(device))
                    val_loss += float(criterion(vl, vt.to(device), vw.to(device)).item())
                    v_steps += 1
            mean_val = val_loss / max(v_steps, 1)
            msg += f" val_loss={mean_val:.4f}"
            if select_best_val:
                if epoch < fp32_epochs and mean_val < best_val_loss:
                    best_val_loss = mean_val
                    best_fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                elif epoch >= fp32_epochs and mean_val < best_qat_val:
                    best_qat_val = mean_val
                    best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(msg, flush=True)

    if select_best_val:
        if qat_epochs > 0 and best_qat_state is not None:
            model.load_state_dict(best_qat_state, strict=True)
        elif qat_epochs == 0 and best_fp32_state is not None:
            model.load_state_dict(best_fp32_state, strict=True)

    model.cpu().eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train jaiwake Stage-1 + Stage-2 and export .jaiw")
    parser.add_argument("--config", type=str, default=str(DEFAULT_MODEL_CONFIG))
    parser.add_argument("--manifest", type=str, default="", help="JSONL training manifest")
    parser.add_argument("--val-manifest", type=str, default="", help="Optional JSONL val manifest")
    parser.add_argument("--noise-manifest", type=str, default="", help="MUSAN/SLR28 noise JSONL")
    parser.add_argument("--rir-manifest", type=str, default="", help="SLR28 RIR JSONL")
    parser.add_argument("--resume-ckpt", type=str, default="", help="Optional Round-N checkpoint")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Fast synthetic smoke train")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--s1-fp32-epochs", type=int, default=25)
    parser.add_argument("--s1-qat-epochs", type=int, default=6)
    parser.add_argument("--s2-fp32-epochs", type=int, default=20)
    parser.add_argument("--s2-qat-epochs", type=int, default=6)
    parser.add_argument("--aux-ctc-weight", type=float, default=0.15)
    parser.add_argument("--out-jaiw", type=str, default="artifacts/jaiwake_v1.jaiw")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/jaiwake_v1.pt")
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    seed_everything(cfg.seed)
    device = select_device(args.device)
    print(f"Training on device={device} (seed={cfg.seed})")

    noise_paths = load_path_list(args.noise_manifest)
    rir_paths = load_path_list(args.rir_manifest)
    val_dl1 = None
    val_dl2 = None

    if args.smoke_synthetic:
        ds1 = SyntheticSmokeDataset(cfg, stage=1, num_samples=64, seed=cfg.seed)
        ds2 = SyntheticSmokeDataset(cfg, stage=2, num_samples=64, seed=cfg.seed + 1)
    else:
        if not args.manifest:
            raise SystemExit("Provide --manifest <train.jsonl> or pass --smoke-synthetic")
        records = load_manifest(args.manifest)
        ds1 = Stage1ManifestDataset(
            records, cfg, augment=True, noise_paths=noise_paths, rir_paths=rir_paths, seed=cfg.seed
        )
        ds2 = Stage2WindowDataset(
            records, cfg, augment=True, noise_paths=noise_paths, rir_paths=rir_paths, seed=cfg.seed + 1
        )
        if args.val_manifest:
            val_records = load_manifest(args.val_manifest)
            val_dl1 = DataLoader(
                Stage1ManifestDataset(val_records, cfg, augment=False, seed=cfg.seed + 99),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collate_stage1,
            )
            val_dl2 = DataLoader(
                Stage2WindowDataset(val_records, cfg, augment=False, seed=cfg.seed + 100),
                batch_size=args.batch_size,
                shuffle=False,
            )

    dl1 = DataLoader(
        ds1,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_stage1,
    )
    dl2 = DataLoader(ds2, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    init_s1 = None
    init_s2 = None
    if args.resume_ckpt:
        ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        init_s1 = ckpt.get("stage1")
        init_s2 = ckpt.get("stage2")

    s1 = train_stage1(
        cfg,
        dl1,
        device,
        fp32_epochs=args.s1_fp32_epochs,
        qat_epochs=args.s1_qat_epochs,
        aux_ctc_weight=args.aux_ctc_weight,
        val_loader=val_dl1,
        init_state_dict=init_s1,
    )
    s2 = train_stage2(
        cfg,
        dl2,
        device,
        fp32_epochs=args.s2_fp32_epochs,
        qat_epochs=args.s2_qat_epochs,
        val_loader=val_dl2,
        init_state_dict=init_s2,
    )

    ckpt_path = Path(args.out_ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stage1": s1.state_dict(), "stage2": s2.state_dict()}, ckpt_path)

    bundle = quantize_models_to_bundle(cfg, s1, s2)
    nbytes = export_jaiw_file(bundle, args.out_jaiw)
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Exported Pi 5 binary -> {args.out_jaiw} ({nbytes / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
