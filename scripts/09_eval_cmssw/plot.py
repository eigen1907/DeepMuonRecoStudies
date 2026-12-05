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
    parser.add_argument("--run", default="baseline-01",
                        help="Run label under output/09_eval_cmssw/ (used when --input/--output omitted)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_TAG,
                        help="Eval dataset label under output/09_eval_cmssw/<run>/")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    input_dir = args.input or (STAGE_DIRS["09_eval_cmssw"] / args.run / args.dataset / "runs")
    output_dir = args.output or (STAGE_DIRS["09_eval_cmssw"] / args.run / args.dataset / "plots")
    try:
        plot_benchmark_suite(input_dir, output_dir, cms_label=args.cms_label)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
