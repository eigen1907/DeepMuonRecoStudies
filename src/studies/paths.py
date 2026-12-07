"""Standard repository, metadata, and stage-numbered output paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
MODEL_REPO = WORKSPACE / "DeepMuonReco"
NTUPLIZER_REPO = WORKSPACE / "DeepMuonRecoNtuplizer"
CMSSW_DIR = WORKSPACE / "cmssw"

CONFIGS = ROOT / "configs"
METADATA = ROOT / "metadata"
OUTPUT = ROOT / "output"

STAGE_DIRS = {
    "01_sample": OUTPUT / "01_sample",
    "02_dataset": OUTPUT / "02_dataset",
    "03_eval_dataset": OUTPUT / "03_eval_dataset",
    "04_model": OUTPUT / "04_model",
    "05_predict": OUTPUT / "05_predict",
    "06_eval_model": OUTPUT / "06_eval_model",
    "06_eval_prop_model": OUTPUT / "06_eval_prop_model",
    "07_onnx": OUTPUT / "07_onnx",
    "08_eval_cmssw": OUTPUT / "08_eval_cmssw",
}

DEFAULT_DATASET_TAG = "phase2-mc"
DEFAULT_TEST_H5 = STAGE_DIRS["02_dataset"] / DEFAULT_DATASET_TAG / "test.h5"


def resolve_run_root(model_path: Path) -> Path:
    """Return the <exp>/<run> directory for a run dir or checkpoint path."""
    path = Path(model_path).resolve()
    return path.parents[1] if path.is_file() else path


def run_key(run_root: Path) -> Path:
    """Return the relative <exp>/<run> path key."""
    return Path(run_root.parent.name) / run_root.name


def stage_run_dir(stage: str, run_ref: str | Path, eval_dataset: str | None = None) -> Path:
    """Return output/<stage>/<dataset>/<model> (adds on_<eval_dataset>/ only for cross-dataset eval)."""
    rel = Path(run_ref)
    base = STAGE_DIRS[stage] / rel
    train_ds = rel.parts[0] if len(rel.parts) >= 2 else None
    if eval_dataset and train_ds and eval_dataset != train_ds:
        return base / f"on_{eval_dataset}"
    return base


def load_working_point(
    run_ref: str | Path,
    eval_dataset: str = DEFAULT_DATASET_TAG,
    tpr: float = 0.999,
    model_path: Path | None = None,
) -> float | None:
    """Look up a calibrated probability threshold from working_points.json, onnx_meta.json, or metrics.json."""
    rel = Path(run_ref)
    candidates: list[Path] = []
    if model_path is not None:
        candidates.append(Path(model_path).with_name("working_points.json"))
        candidates.append(Path(model_path).with_name("onnx_meta.json"))
    candidates.extend([
        STAGE_DIRS["07_onnx"] / rel / "working_points.json",
        STAGE_DIRS["07_onnx"] / rel / "onnx_meta.json",
        stage_run_dir("06_eval_model", rel, eval_dataset) / "metrics.json",
        STAGE_DIRS["06_eval_model"] / rel / "metrics.json",
        STAGE_DIRS["06_eval_model"] / rel / eval_dataset / "metrics.json",
    ])
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        for wp in payload.get("working_points", []):
            if abs(float(wp.get("tpr_requested", -1)) - tpr) < 1e-6:
                return float(wp["threshold"])
    return None


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Path and working-point lookup helper.")
    parser.add_argument("--working-point", dest="run_ref", default=None,
                        help="Model run key (e.g. phase2-mc/lca)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_TAG)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--tpr", type=float, default=0.999)
    parser.add_argument("--fallback", default="0.38735")
    args = parser.parse_args()
    if args.run_ref is not None:
        val = load_working_point(args.run_ref, eval_dataset=args.dataset, tpr=args.tpr, model_path=args.model_path)
        print(f"{val:.8g}" if val is not None else args.fallback)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
