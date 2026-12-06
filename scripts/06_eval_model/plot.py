#!/usr/bin/env python3
"""Stage 06: Evaluate a trained model (or precomputed Stage 05 predictions) and draw official CMS plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from studies.config import load_config
from studies.eval_model import evaluate_and_plot_model, evaluate_predictions
from studies.paths import CONFIGS, DEFAULT_TEST_H5, STAGE_DIRS, resolve_run_root, run_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path, help="Trained model run directory or checkpoints/best.pt")
    group.add_argument("--pred-dir", type=Path, help="Precomputed Stage 05 score directory (contains val.h5 & test.h5)")
    parser.add_argument("--run-tag", default=None, help="Run label stored in metrics.json (for --pred-dir mode)")
    parser.add_argument("--dataset", default=None, help="Dataset config under configs/datasets/ (default: inferred)")
    parser.add_argument("--h5", type=Path, default=None, help="Explicit test.h5 path")
    parser.add_argument("--working-points", type=Path, default=None,
                        help="Optional metrics.json / onnx_meta.json providing calibrated thresholds (cross-sample eval)")
    parser.add_argument("--local-cache", type=Path, default=None,
                        help="Optional local NVMe cache dir (e.g. /tmp/$USER/h5_cache) for fast EOS reads")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: output/06_eval_model/<dataset>/<model>)")
    args = parser.parse_args()

    inferred_ds = args.dataset
    if inferred_ds is None and args.h5 is None and args.model is not None:
        train_ds = run_key(resolve_run_root(args.model)).parts[0]
        if (CONFIGS / "datasets" / f"{train_ds}.yaml").is_file():
            inferred_ds = train_ds

    if args.h5 is not None:
        test_h5 = args.h5
    elif inferred_ds is not None:
        cfg = load_config(dataset=inferred_ds)
        test_h5 = STAGE_DIRS["02_dataset"] / cfg["DMR_DATASET_TAG"] / "test.h5"
    else:
        test_h5 = DEFAULT_TEST_H5

    if args.pred_dir is not None:
        if args.output is None:
            parser.error("--output is required when using --pred-dir")
        evaluate_predictions(
            run_tag=args.run_tag or str(args.pred_dir),
            pred_dir=args.pred_dir,
            test_h5=test_h5,
            dataset_name=inferred_ds,
            wp_file=args.working_points,
            output_dir=args.output,
            cms_label=args.cms_label,
            local_cache=args.local_cache,
        )
        return

    evaluate_and_plot_model(
        model=args.model,
        test_h5=test_h5,
        dataset_name=inferred_ds,
        wp_file=args.working_points,
        output_dir=args.output,
        cms_label=args.cms_label,
        local_cache=args.local_cache,
    )


if __name__ == "__main__":
    main()
