"""Stage 07a: Export a trained model with its preprocessing as a single ONNX model."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from muonly.utils.onnx import Phase2NoHitModelWrapper


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "output/04_model/phase2-mc/lca"
OBJECTS = ("tracker_track", "dt_segment", "csc_segment", "gem_segment")
INPUT_NAMES = [key for name in OBJECTS for key in (name, f"{name}_data_mask")]


class TrackLog(torch.nn.Module):
    """Equivalent to baseline's SignedLog1p(index=0..5), without indexed writes."""

    def forward(self, tracks):
        values = tracks[..., :6]
        return torch.cat((values.sign() * values.abs().log1p(), tracks[..., 6:]), dim=-1)


class FloatMaskModel(Phase2NoHitModelWrapper):
    """CMSSW's FloatArrays carries masks as 0/1 float32 tensors."""

    def forward(self, *inputs):
        masks = [value.bool() if i % 2 else value for i, value in enumerate(inputs)]
        logits = super().forward(*masks)
        return logits.masked_fill(~masks[1], 0)


def resolve_checkpoint(model_path: Path) -> tuple[Path, Path]:
    path = Path(model_path).resolve()
    checkpoint_path = path if path.is_file() else path / "checkpoints/best.pt"
    run_root = checkpoint_path.parents[1]
    return run_root, checkpoint_path


def load_model(run_dir: Path = RUN):
    run_root, checkpoint_path = resolve_checkpoint(run_dir)
    config = OmegaConf.load(run_root / "config.yaml")
    model = instantiate(config.model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    preprocessing = [torch.nn.Sequential(*instantiate(config.data[name].preprocessing)) for name in OBJECTS]
    # PyTorch's legacy exporter cannot export SignedLog1p's indexed assignment.
    preprocessing[0][0] = TrackLog()
    return FloatMaskModel(model, *preprocessing).eval(), config


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RUN,
                        help="Model run directory (muonly or propagator) or checkpoint path")
    parser.add_argument("--matcher", default=None,
                        help="For propagator runs: matcher name (e.g. h128x4_pw50_g2, topk_2d; default: best in summary.json)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory or .onnx file path (default: output/07_onnx/<exp>/<run>/model.onnx)")
    args = parser.parse_args()

    # Auto-detect Physics-informed Surrogate Propagator + Matcher runs (propagator.pt present)
    model_dir = args.model.resolve()
    if model_dir.is_dir() and (model_dir / "propagator.pt").is_file():
        from studies.propagator.export_onnx import export_and_verify

        prop_ckpt = model_dir / "propagator.pt"
        summary = json.loads((model_dir / "summary.json").read_text()) if (model_dir / "summary.json").is_file() else {}
        arch = summary.get("arch") or torch.load(prop_ckpt, map_location="cpu", weights_only=True)["arch"]
        matcher_name = args.matcher or summary.get("best_matcher_999") or "topk_2d"
        matcher_ckpt = None if matcher_name == "topk_2d" else (model_dir / f"matcher_{matcher_name}.pt")
        if matcher_ckpt is not None and not matcher_ckpt.is_file():
            raise FileNotFoundError(f"Matcher checkpoint not found: {matcher_ckpt}")
        rel_name = f"{model_dir.name}__{matcher_name}"
        if args.output is None:
            out_onnx = ROOT / "output/07_onnx" / model_dir.parent.name / rel_name / "model.onnx"
        elif args.output.suffix == ".onnx":
            out_onnx = args.output
        else:
            out_onnx = args.output / "model.onnx"
        info = export_and_verify(arch=arch, prop_ckpt=prop_ckpt, matcher_ckpt=matcher_ckpt, output_path=out_onnx)
        print(json.dumps(info, indent=2))
        return

    torch.set_num_threads(1)
    run_root, checkpoint_path = resolve_checkpoint(args.model)
    wrapper, config = load_model(args.model)

    rel = Path(run_root.parent.name) / run_root.name
    if args.output is None:
        model_path = ROOT / "output/07_onnx" / rel / "model.onnx"
    elif args.output.suffix == ".onnx":
        model_path = args.output
    else:
        model_path = args.output / "model.onnx"

    # Dummy shapes are enough for export; preprocessing is part of the graph.
    inputs = tuple(value for name in OBJECTS for value in
                   (torch.zeros(1, 2, config.data[name].dim), torch.ones(1, 2)))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = {name: {0: "batch", 1: obj} for obj in OBJECTS
                    for name in (obj, f"{obj}_data_mask")}
    dynamic_axes["logits"] = {0: "batch", 1: "tracker_track"}
    torch.onnx.export(
        wrapper, inputs, model_path,
        input_names=INPUT_NAMES, output_names=["logits"],
        dynamic_axes=dynamic_axes, opset_version=17, dynamo=False,
    )

    graph = onnx.load(model_path)
    onnx.checker.check_model(graph)
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    meta = {
        "run_key": str(rel),
        "model_run": str(run_root),
        "checkpoint": str(checkpoint_path),
        "onnx_file": str(model_path),
        "sha256": sha256,
        "opset_version": 17,
        "ir_version": int(graph.ir_version),
        "objects": list(OBJECTS),
    }
    metrics_candidates = [
        ROOT / "output/06_eval_model" / rel / rel.parts[0] / "metrics.json",
        ROOT / "output/06_eval_model" / rel / "metrics.json",
        *sorted((ROOT / "output/06_eval_model" / rel).glob("*/metrics.json")),
    ]
    metrics_path = next((p for p in metrics_candidates if p.is_file()), None)
    if metrics_path is not None:
        metrics = json.loads(metrics_path.read_text())
        if "working_points" in metrics:
            meta["working_points"] = metrics["working_points"]
        if "auroc" in metrics:
            meta["auroc"] = metrics["auroc"]

    meta_path = model_path.with_name("onnx_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {model_path} (IR={graph.ir_version}, sha256={sha256[:12]}...)")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
