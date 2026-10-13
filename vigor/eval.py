from __future__ import annotations

import argparse
import os
import time

import torch

try:
    from .data import ROOT_DIR, load_test_data
    from .engine import evaluate_localization, load_checkpoint, set_seed, write_json
    from .models import GeoFlowVIGOR
except ImportError:  # pragma: no cover - standalone execution fallback
    from data import ROOT_DIR, load_test_data
    from engine import evaluate_localization, load_checkpoint, set_seed, write_json
    from models import GeoFlowVIGOR


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate GeoFlow on VIGOR")
    parser.add_argument("--model-path", required=True, type=str)
    parser.add_argument("--area", default="same", choices=["same", "cross"])
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--num-iterations", default=1, type=int)
    parser.add_argument("--num-random-starts", default=10, type=int)
    parser.add_argument("--backbone", default="efficientnet_b0", type=str)
    parser.add_argument("--d-model", default=128, type=int)
    parser.add_argument("--sat-size", default=512, type=int)
    parser.add_argument("--grd-size", default=[256, 1024], type=int, nargs=2)
    parser.add_argument("--root-dir", default=ROOT_DIR, type=str)
    parser.add_argument("--use-corrected-labels", action="store_true")
    parser.add_argument("--num-workers", default=8, type=int)
    parser.add_argument("--output-dir", default="inference_outputs", type=str)
    parser.add_argument("--seed", default=2022, type=int)
    return parser.parse_args(argv)


def _format_results(results: dict, area: str) -> list[str]:
    return [
        f"----- FINAL AGGREGATE RESULTS (VIGOR {area}-area, {results['num_samples']} samples) -----",
        "Metric       | Mean (m)   | Median (m) | R@1m    | R@5m",
        f"Localization | {results['mean_error']:<10.3f} | {results['median_error']:<10.3f} | {results['r1']:<7.2f} | {results['r5']:<7.2f}",
    ]


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    loader = load_test_data(
        batch_size=args.batch_size,
        area=args.area,
        root=args.root_dir,
        corrected_labels=args.use_corrected_labels,
        sat_size=args.sat_size,
        grd_size=tuple(args.grd_size),
        num_workers=args.num_workers,
    )

    model = GeoFlowVIGOR(d_model=args.d_model, backbone=args.backbone, sat_size=args.sat_size, grd_size=tuple(args.grd_size), pretrained=False).to(device)
    load_checkpoint(args.model_path, model, device=device)
    model.eval()

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    results = evaluate_localization(
        model=model,
        loader=loader,
        device=device,
        num_iterations=args.num_iterations,
        num_random_starts=args.num_random_starts,
    )

    report_path = os.path.join(args.output_dir, f"vigor_{args.area}_results_{timestamp}.txt")
    json_path = os.path.join(args.output_dir, f"vigor_{args.area}_results_{timestamp}.json")

    final_lines = _format_results(results, args.area)
    with open(report_path, "w", encoding="utf-8") as log_file:
        for line in final_lines:
            print(line)
            log_file.write(line + "\n")

    write_json(json_path, {"args": vars(args), "results": results})
    print(f"Saved evaluation report to {report_path}")
    print(f"Saved evaluation JSON to {json_path}")
    return results


if __name__ == "__main__":
    main()
