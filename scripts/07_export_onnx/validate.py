"""Stage 07b: Compare PyTorch and ONNXRuntime outputs and save CMSSW check fixture."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from muonly.data.datasets import TrackerTrackSelectionDataset
from export import INPUT_NAMES, ROOT, RUN, load_model, resolve_checkpoint


DATA = ROOT / "output/02_dataset/phase2-mc/test.h5"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RUN,
                        help="Model run directory or checkpoints/best.pt path")
    parser.add_argument("--onnx", type=Path, default=None,
                        help="ONNX model path (default: output/07_onnx/<train_dataset>/<run>/model.onnx)")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Test HDF5 dataset path (default: output/02_dataset/<train_dataset>/test.h5)")
    parser.add_argument("--events", type=int, default=3,
                        help="Number of events to validate and dump")
    args = parser.parse_args()

    run_root, _ = resolve_checkpoint(args.model)
    rel = Path(run_root.parent.name) / run_root.name
    model_path = args.onnx or (ROOT / "output/07_onnx" / rel / "model.onnx")
    inferred_h5 = ROOT / "output/02_dataset" / rel.parts[0] / "test.h5"
    h5_path = args.h5 or (inferred_h5 if inferred_h5.is_file() else DATA)

    torch.set_num_threads(1)
    wrapper, config = load_model(args.model)
    graph = onnx.load(model_path)
    onnx.checker.check_model(graph)
    assert graph.ir_version <= 8, "CMSSW ONNXRuntime 1.14 requires ONNX IR <= 8"
    dataset = TrackerTrackSelectionDataset(h5_path, config.data, max_events=args.events)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options,
                                   providers=["CPUExecutionProvider"])
    validation = model_path.parent / "validation"
    validation.mkdir(parents=True, exist_ok=True)
    with (validation / "events.txt").open("w") as fixture:
        fixture.write(f"{len(dataset)}\n")
        for index, event in enumerate(dataset):
            batch = dataset.collate([event])
            inputs = tuple(batch[name].float() for name in INPUT_NAMES)
            expected = wrapper(*inputs).numpy()
            actual = session.run(["logits"], dict(zip(INPUT_NAMES, [x.numpy() for x in inputs])))[0]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
            counts = [x.shape[1] for x in inputs[::2]]
            fixture.write(" ".join(map(str, counts)) + "\n")
            for values in (*inputs[::2], expected):
                np.savetxt(fixture, np.asarray(values).reshape(1, -1), fmt="%.9g")
            print(f"event {index}: counts={counts}, max |PyTorch - ONNX|={np.max(np.abs(actual - expected)):.3g}")
    print(f"Wrote {validation / 'events.txt'}")


if __name__ == "__main__":
    main()
