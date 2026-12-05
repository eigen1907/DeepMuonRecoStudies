#!/usr/bin/env python3
"""Stage 06: Evaluate a trained model on test.h5 and draw slide-style plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from studies.config import load_config
from studies.eval_model import evaluate_and_plot_model
from studies.paths import DEFAULT_TEST_H5, STAGE_DIRS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Trained model run directory or checkpoints/best.pt")
    parser.add_argument("--dataset", default=None,
                        help="Dataset config under configs/datasets/ (phase2-mc, run3-mc, run3-data)")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Explicit test.h5 path (default: output/02_dataset/<dataset>/test.h5)")
    parser.add_argument("--working-points", type=Path, default=None,
                        help="Optional metrics.json / onnx_meta.json providing calibrated thresholds (for cross-sample eval)")
    parser.add_argument("--local-cache", type=Path, default=None,
                        help="Optional local NVMe cache dir (e.g. /tmp/$USER/h5_cache) for fast EOS reads")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: output/06_eval_model/<exp>/<run>/<eval_dataset>)")
    args = parser.parse_args()

    if args.h5 is not None:
        test_h5 = args.h5
    elif args.dataset is not None:
        cfg = load_config(dataset=args.dataset)
        test_h5 = STAGE_DIRS["02_dataset"] / cfg["DMR_DATASET_TAG"] / "test.h5"
    else:
        test_h5 = DEFAULT_TEST_H5

    evaluate_and_plot_model(
        model=args.model,
        test_h5=test_h5,
        dataset_name=args.dataset,
        wp_file=args.working_points,
        output_dir=args.output,
        cms_label=args.cms_label,
        local_cache=args.local_cache,
    )


if __name__ == "__main__":
    main()
