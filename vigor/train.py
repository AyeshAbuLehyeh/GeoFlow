from __future__ import annotations

import argparse
import os
import time

import torch

try:
    from .data import ROOT_DIR, load_test_data, load_train_data
    from .engine import create_optimizer, evaluate_localization, save_checkpoint, set_seed, train_one_epoch, write_json
    from .losses import AngularDirectionLoss
    from .models import GeoFlowVIGOR
except ImportError:  # pragma: no cover - standalone execution fallback
    from data import ROOT_DIR, load_test_data, load_train_data
    from engine import create_optimizer, evaluate_localization, save_checkpoint, set_seed, train_one_epoch, write_json
    from losses import AngularDirectionLoss
    from models import GeoFlowVIGOR


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train GeoFlow on VIGOR (known orientation)")
    parser.add_argument("--area", default="same", choices=["same", "cross"])
    parser.add_argument("--root-dir", default=ROOT_DIR, type=str)
    parser.add_argument("--use-augmentation", action="store_true")
    parser.add_argument("--use-corrected-labels", action="store_true")
    parser.add_argument("--batch-size", default=80, type=int)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--backbone-lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-2, type=float)
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--lambda-r", default=1.0, type=float)
    parser.add_argument("--backbone", default="efficientnet_b0", type=str)
    parser.add_argument("--d-model", default=128, type=int)
    parser.add_argument("--sat-size", default=512, type=int)
    parser.add_argument("--grd-size", default=[256, 1024], type=int, nargs=2)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", default=8, type=int)
    parser.add_argument("--checkpoint-dir", default="checkpoints", type=str)
    parser.add_argument("--save-every", default=5, type=int)
    parser.add_argument("--eval-every", default=0, type=int)
    parser.add_argument("--eval-batches", default=50, type=int)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"vigor_{args.area}_{args.backbone.replace('_', '')}_d{args.d_model}_{timestamp}"
    run_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    data_kwargs = dict(area=args.area, root=args.root_dir, corrected_labels=args.use_corrected_labels, sat_size=args.sat_size, grd_size=tuple(args.grd_size), num_workers=args.num_workers)
    train_loader = load_train_data(batch_size=args.batch_size, use_augmentation=args.use_augmentation, **data_kwargs)
    eval_loader = load_test_data(batch_size=args.batch_size, **data_kwargs) if args.eval_every > 0 else None
    print(f"Training on {len(train_loader.dataset)} samples on {device}.")

    model = GeoFlowVIGOR(d_model=args.d_model, backbone=args.backbone, sat_size=args.sat_size, grd_size=tuple(args.grd_size), pretrained=not args.no_pretrained).to(device)
    optimizer = create_optimizer(model, lr=args.lr, backbone_lr=args.backbone_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    direction_loss_fn = AngularDirectionLoss()

    write_json(os.path.join(run_dir, "config.json"), vars(args))
    log_path = os.path.join(run_dir, "train_log.txt")

    best_train_loss = float("inf")
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("GeoFlow VIGOR training run\n")
        log_file.write(f"Device: {device}\n")
        log_file.write(f"Area: {args.area}\n")
        log_file.write(f"Backbone: {args.backbone}\n")
        log_file.write(f"Batch size: {args.batch_size}\n")
        log_file.write(f"Learning rates: main={args.lr}, backbone={args.backbone_lr}\n")
        log_file.write(f"Weight decay: {args.weight_decay}\n")
        log_file.write(f"Lambda_R: {args.lambda_r}\n\n")

        for epoch_idx in range(args.epochs):
            print(f"\n----- Epoch {epoch_idx + 1}/{args.epochs} -----")
            metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                lambda_r=args.lambda_r,
                max_grad_norm=args.max_grad_norm,
                direction_loss_fn=direction_loss_fn,
            )
            scheduler.step()

            log_message = (
                f"Epoch {epoch_idx + 1:03d} | total={metrics['total']:.6f} | theta={metrics['theta']:.6f} | "
                f"r={metrics['r']:.6f} | lr_main={optimizer.param_groups[1]['lr']:.3e} | "
                f"lr_backbone={optimizer.param_groups[0]['lr']:.3e}"
            )
            if eval_loader is not None and (epoch_idx + 1) % args.eval_every == 0:
                results = evaluate_localization(model=model, loader=eval_loader, device=device, max_batches=args.eval_batches)
                log_message += f" | test_mean={results['mean_error']:.3f}m | test_median={results['median_error']:.3f}m"
            print(log_message)
            log_file.write(log_message + "\n")
            log_file.flush()

            state_path = os.path.join(run_dir, "last.pth")
            save_checkpoint(state_path, model, optimizer=optimizer, scheduler=scheduler, epoch=epoch_idx + 1, best_metric=best_train_loss, args=args)

            if metrics["total"] < best_train_loss:
                best_train_loss = metrics["total"]
                best_path = os.path.join(run_dir, "best.pth")
                save_checkpoint(best_path, model, optimizer=optimizer, scheduler=scheduler, epoch=epoch_idx + 1, best_metric=best_train_loss, args=args)
                print(f"-> New best checkpoint saved: {best_path}")

            if args.save_every > 0 and (epoch_idx + 1) % args.save_every == 0:
                periodic_path = os.path.join(run_dir, f"epoch_{epoch_idx + 1:03d}.pth")
                save_checkpoint(periodic_path, model, optimizer=optimizer, scheduler=scheduler, epoch=epoch_idx + 1, best_metric=best_train_loss, args=args)
                print(f"-> Saved periodic checkpoint: {periodic_path}")

    print(f"Training complete.. Outputs saved to {run_dir}.")
    return run_dir


if __name__ == "__main__":
    main()
