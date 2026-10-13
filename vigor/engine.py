"""Reusable training and evaluation helpers for GeoFlow experiments."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from .losses import AngularDirectionLoss
except ImportError:  # pragma: no cover - standalone execution fallback
    from losses import AngularDirectionLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def build_parameter_groups(model: torch.nn.Module):
    backbone_params = []
    other_params = []
    for name, param in unwrap_model(model).named_parameters():
        if "extractor" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    return backbone_params, other_params


def create_optimizer(model: torch.nn.Module, lr: float, backbone_lr: float, weight_decay: float):
    backbone_params, other_params = build_parameter_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": other_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    return optimizer


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, scheduler: Optional[Any] = None, epoch: Optional[int] = None, best_metric: Optional[float] = None, args: Optional[Any] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload: Dict[str, Any] = {"model": unwrap_model(model).state_dict()}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    if best_metric is not None:
        payload["best_metric"] = best_metric
    if args is not None:
        payload["args"] = dict(vars(args))
    torch.save(payload, path)


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, scheduler: Optional[Any] = None, device: str | torch.device = "cpu"):
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    state_dict = {key: value for key, value in state_dict.items() if not key.endswith("pos_embed.pe")}
    unwrap_model(model).load_state_dict(state_dict)
    if optimizer is not None and isinstance(checkpoint, dict) and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and isinstance(checkpoint, dict) and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def train_one_epoch(model: torch.nn.Module, dataloader, optimizer, device, lambda_r: float, max_grad_norm: float, direction_loss_fn: Optional[AngularDirectionLoss] = None):
    model.train()
    direction_loss_fn = direction_loss_fn or AngularDirectionLoss()
    loss_r_fn = torch.nn.GaussianNLLLoss()

    total_losses = 0.0
    theta_losses = 0.0
    r_losses = 0.0

    for sat_map, grd_img, gt_coord, _ in tqdm(dataloader, total=len(dataloader), desc="Training", unit="batch"):
        sat_img = sat_map.to(device, non_blocking=True)
        grd_img = grd_img.to(device, non_blocking=True)
        gt_coord = gt_coord.to(device, non_blocking=True)
        init_coord = torch.rand_like(gt_coord) * 2 - 1

        pred_mu_r, pred_var, pred_mu_vec, pred_kappa = model(sat_img, grd_img, coord=init_coord)

        gt_flow = gt_coord - init_coord
        gt_r = torch.norm(gt_flow, p=2, dim=1)
        gt_direction = F.normalize(gt_flow, p=2, dim=1)

        loss_theta = direction_loss_fn(pred_mu_vec, pred_kappa, gt_direction)
        gt_log_r = torch.log(gt_r + 1e-6)
        loss_r = loss_r_fn(input=pred_mu_r.squeeze(-1), target=gt_log_r, var=pred_var.squeeze(-1))
        total_loss = loss_theta + (lambda_r * loss_r)

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        total_losses += total_loss.item()
        theta_losses += loss_theta.item()
        r_losses += loss_r.item()

    num_batches = max(1, len(dataloader))
    return {
        "total": total_losses / num_batches,
        "theta": theta_losses / num_batches,
        "r": r_losses / num_batches,
    }


@torch.inference_mode()
def evaluate_localization(model: torch.nn.Module, loader, device: str, num_iterations: int = 1, num_random_starts: int = 10, max_batches: Optional[int] = None):
    model.eval()
    net = unwrap_model(model)

    pixels_per_unit = (loader.dataset.sat_size - 1.0) / 2.0
    all_errors_m = []

    total = len(loader) if max_batches is None else min(max_batches, len(loader))
    for batch_idx, (sat_map, grd_img, gt_coord, meter_per_pixel) in enumerate(tqdm(loader, total=total, desc="Evaluating", unit="batch")):
        if batch_idx >= total:
            break
        sat_img = sat_map.to(device, non_blocking=True)
        grd_img = grd_img.to(device, non_blocking=True)
        gt_coord = gt_coord.to(device, non_blocking=True)
        meter_per_pixel = meter_per_pixel.to(device, non_blocking=True)

        fused_vec = net.encode(sat_img, grd_img).repeat_interleave(num_random_starts, dim=0)
        current_coords = torch.rand(fused_vec.shape[0], 2, device=device) * 2 - 1

        for _ in range(num_iterations):
            pred_mu_r, _, pred_mu_vec, _ = net.decode(fused_vec, current_coords)
            pred_direction = F.normalize(pred_mu_vec, p=2, dim=1)
            pred_distance = torch.exp(pred_mu_r)
            current_coords = torch.clamp(current_coords + pred_direction * pred_distance, -1.0, 1.0)

        final_candidates = current_coords.view(sat_img.shape[0], num_random_starts, 2)
        final_prediction = torch.mean(final_candidates, dim=1)

        error_pixels = torch.norm(final_prediction - gt_coord, p=2, dim=1) * pixels_per_unit
        all_errors_m.extend((error_pixels * meter_per_pixel).cpu().numpy())

    all_errors_m = np.asarray(all_errors_m)

    return {
        "mean_error": float(np.mean(all_errors_m)),
        "median_error": float(np.median(all_errors_m)),
        "r1": float(np.mean(all_errors_m <= 1.0) * 100),
        "r5": float(np.mean(all_errors_m <= 5.0) * 100),
        "num_samples": int(all_errors_m.size),
    }
