#!/usr/bin/env python3
"""Stage 08: Draw Muon ID timing ratios, time distributions, and module-time sunburst."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.benchmark import plot_benchmark_suite
from studies.config import load_yaml_config
from studies.paths import CONFIGS, DEFAULT_DATASET_TAG, stage_run_dir
from studies.plot_style import format_cms_llabel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="phase2-mc/lca",
                        help="Model run key (<train_dataset>/<model>) under output/08_eval_cmssw/")
    parser.add_argument("--dataset", default=None,
                        help="Eval dataset label (default: <train_dataset>)")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_path = Path(args.run)
    eval_dataset = args.dataset or (run_path.parts[0] if len(run_path.parts) >= 2 else DEFAULT_DATASET_TAG)
    base_dir = stage_run_dir("08_eval_cmssw", run_path, eval_dataset)
    input_dir = args.input or (base_dir / "runs")
    output_dir = args.output or (base_dir / "plots")
    com, is_data = 14.0, False
    if (CONFIGS / "datasets" / f"{eval_dataset}.yaml").is_file():
        ds_cfg = load_yaml_config(dataset=eval_dataset)["dataset"]
        com = float(ds_cfg.get("com_energy", 14.0))
        is_data = bool(ds_cfg.get("is_data", False))
    resolved_cms = format_cms_llabel(args.cms_label, data=is_data, phase2=eval_dataset.startswith("phase2"))
    try:
        plot_benchmark_suite(
            input_dir, output_dir, cms_label=resolved_cms, com=com, is_data=is_data,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
