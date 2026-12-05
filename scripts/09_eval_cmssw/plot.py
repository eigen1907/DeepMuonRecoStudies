#!/usr/bin/env python3
"""Stage 09: Draw Muon ID timing ratios, time distributions, and module-time sunburst."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.benchmark import plot_benchmark_suite
from studies.paths import DEFAULT_DATASET_TAG, STAGE_DIRS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="phase2-mc/baseline-01",
                        help="Model run key (<train_dataset>/<run>) under output/09_eval_cmssw/")
    parser.add_argument("--dataset", default=None,
                        help="Eval dataset label under output/09_eval_cmssw/<train_dataset>/<run>/ (default: <train_dataset>)")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_path = Path(args.run)
    eval_dataset = args.dataset or (run_path.parts[0] if len(run_path.parts) >= 2 else DEFAULT_DATASET_TAG)
    input_dir = args.input or (STAGE_DIRS["09_eval_cmssw"] / run_path / eval_dataset / "runs")
    output_dir = args.output or (STAGE_DIRS["09_eval_cmssw"] / run_path / eval_dataset / "plots")
    try:
        plot_benchmark_suite(input_dir, output_dir, cms_label=args.cms_label)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
