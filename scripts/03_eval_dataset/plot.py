#!/usr/bin/env python3
"""Stage 03: Draw dataset distribution and 2D (pT, eta) plots from an H5 file."""

from __future__ import annotations

import argparse
from pathlib import Path

from studies.config import infer_dataset_name, load_config
from studies.eval_dataset import load_cmssw_inner_tracks, plot_dataset_sample, plot_prop_targets, read_sample
from studies.h5_io import stage_h5_to_local
from studies.paths import DEFAULT_TEST_H5, STAGE_DIRS
from studies.plot_style import format_cms_llabel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None,
                        help="Dataset config under configs/datasets/ (phase2-mc, run3-mc, run3-data)")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Explicit H5 path (default: output/02_dataset/<dataset>/test.h5)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: output/03_eval_dataset/<dataset_tag>)")
    parser.add_argument("--local-cache", type=Path, default=None,
                        help="Optional local NVMe cache dir (e.g. /tmp/$USER/h5_cache) for fast EOS reads")
    parser.add_argument("--cms-label", default="Private Work",
                        help="CMS plot label (e.g. 'Private Work', 'Simulation Preliminary')")
    parser.add_argument("--prop-only", action="store_true",
                        help="Only draw 03_prop_targets/ plots without re-scanning full counts/kinematics")
    parser.add_argument("--skip-prop", action="store_true",
                        help="Skip 03_prop_targets/ plots (only draw 01_counts/ and 02_kinematics/)")
    parser.add_argument("--prop-max-events", type=int, default=3000,
                        help="Max events sampled for 03_prop_targets/ plots")
    args = parser.parse_args()

    if args.h5 is not None:
        h5_path = args.h5.resolve()
        dataset_name = args.dataset or infer_dataset_name(h5_path)
        cfg = load_config(dataset=dataset_name)
    elif args.dataset is not None:
        cfg = load_config(dataset=args.dataset)
        h5_path = (STAGE_DIRS["02_dataset"] / cfg["DMR_DATASET_TAG"] / "test.h5").resolve()
    else:
        h5_path = DEFAULT_TEST_H5.resolve()
        cfg = load_config(dataset=infer_dataset_name(h5_path))

    tag = h5_path.parent.name
    output_dir = args.output or (STAGE_DIRS["03_eval_dataset"] / tag)
    staged_h5 = stage_h5_to_local(h5_path, args.local_cache)
    is_data = cfg.get("DMR_IS_DATA", "0") == "1"
    is_phase2 = cfg.get("DMR_SAMPLE_FAMILY", "") == "phase2" or tag.startswith("phase2")
    cms_label = format_cms_llabel(args.cms_label, data=is_data, phase2=is_phase2)
    title = cfg.get("DMR_SAMPLE_LABEL", tag)
    com = float(cfg.get("DMR_COM_ENERGY", "14.0"))

    if not args.prop_only:
        counts, maps, truth = read_sample(staged_h5)
        if len(counts.get("inner_tracks", ())) == 0:
            cmssw_inner = load_cmssw_inner_tracks(tag)
            if len(cmssw_inner) > 0:
                print(f"Loaded {len(cmssw_inner):,} unfiltered Inner Track event counts from Stage 08 CMSSW log ({tag})")
                counts["inner_tracks"] = cmssw_inner
        plot_dataset_sample(
            counts=counts,
            maps=maps,
            truth=truth,
            output_dir=output_dir,
            data=is_data,
            title=title,
            com=com,
            cms_label=cms_label,
        )
    if not args.skip_prop:
        plot_prop_targets(
            staged_h5,
            output_dir,
            data=is_data,
            title=title,
            com=com,
            cms_label=cms_label,
            max_events=args.prop_max_events,
        )


if __name__ == "__main__":
    main()
