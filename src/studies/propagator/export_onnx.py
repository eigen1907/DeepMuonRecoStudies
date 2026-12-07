#!/usr/bin/env python3
"""Export End-to-End Propagator + DeepSets Segment Matcher to CMSSW-compatible ONNX (opset 17, IR <= 8).

Reuses the exact same cylindrical physics transforms, `build_seg_topk_candidates`, and
`DeepSetsStationMatcher` as PyTorch training (zero duplicated math, zero custom ops).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from studies.propagator.matchers import (
    DeepSetsStationMatcher,
    build_seg_topk_candidates,
    compute_pair_geometry,
    compute_track_ctx,
    score_topk_matcher,
)
from studies.propagator.models import build_propagator
from studies.propagator.physics import cartesian_to_cyl_track

OBJECTS = ("tracker_track", "dt_segment", "csc_segment", "gem_segment")
INPUT_NAMES = [name for obj in OBJECTS for name in (obj, f"{obj}_data_mask")]


class EndToEndPropagatorONNX(nn.Module):
    """Single-pass ONNX opset-17 wrapper combining ResMLPPropagator + DeepSetsStationMatcher (or Top-K)."""

    def __init__(self, prop_model: nn.Module, matcher: DeepSetsStationMatcher | None = None):
        super().__init__()
        self.prop = prop_model
        self.matcher = matcher

    def forward(
        self,
        tracker_track: torch.Tensor,
        tracker_track_data_mask: torch.Tensor,
        dt_segment: torch.Tensor,
        dt_segment_data_mask: torch.Tensor,
        csc_segment: torch.Tensor,
        csc_segment_data_mask: torch.Tensor,
        gem_segment: torch.Tensor,
        gem_segment_data_mask: torch.Tensor,
    ) -> torch.Tensor:
        # CMSSW invokes with B = 1; squeeze batch dim for contiguous 2D [N_seg, N_trk] ops
        trk7 = tracker_track[0]
        trk_mask = tracker_track_data_mask[0] > 0.5

        dt_seg, csc_seg, gem_seg = dt_segment[0], csc_segment[0], gem_segment[0]
        seg = torch.cat([dt_seg, csc_seg, gem_seg], dim=0)
        seg_mask = torch.cat(
            [dt_segment_data_mask[0] > 0.5, csc_segment_data_mask[0] > 0.5, gem_segment_data_mask[0] > 0.5],
            dim=0,
        )
        seg_subdet = torch.cat(
            [
                torch.zeros(dt_seg.shape[0], device=trk7.device, dtype=torch.long),
                torch.ones(csc_seg.shape[0], device=trk7.device, dtype=torch.long),
                torch.full((gem_seg.shape[0],), 2, device=trk7.device, dtype=torch.long),
            ],
            dim=0,
        )

        ocyl7 = cartesian_to_cyl_track(trk7)
        pout = self.prop(ocyl7, include_cartesian=(self.matcher is None))

        if self.matcher is None:
            pair = compute_pair_geometry(pout, seg[:, :3], seg[:, 3:6], seg_subdet, trk_mask=trk_mask, seg_mask=seg_mask)
            logits = score_topk_matcher(pair, as_logit=True)
        else:
            cand_feats, cand_trk, cand_ok, seg_surf = build_seg_topk_candidates(
                pout,
                seg[:, :3],
                seg[:, 3:6],
                seg_subdet,
                k_cand=self.matcher.k_cand,
                trk_mask=trk_mask,
                seg_mask=seg_mask,
            )
            trk_ctx = compute_track_ctx(ocyl7) if self.matcher.use_station_mlp else None
            logits = self.matcher(cand_feats, cand_trk, cand_ok, seg_surf, pout["p_reach"], trk_ctx, False)

        logits = torch.where(trk_mask, logits, torch.zeros_like(logits))
        return logits.unsqueeze(0)


@torch.inference_mode()
def export_and_verify(
    arch: str,
    prop_ckpt: Path,
    matcher_ckpt: Path | None,
    output_path: Path,
    prop_kwargs: dict | None = None,
    matcher_kwargs: dict | None = None,
) -> dict:
    torch.set_num_threads(1)
    p_raw = torch.load(prop_ckpt, map_location="cpu", weights_only=True)
    eff_prop_kwargs = dict(p_raw.get("model_kwargs") or {})
    if prop_kwargs:
        eff_prop_kwargs.update(prop_kwargs)
    prop = build_propagator(arch, **eff_prop_kwargs)
    prop.load_state_dict(p_raw["state_dict"])
    prop.eval()

    matcher: DeepSetsStationMatcher | None = None
    eff_m_kwargs: dict = {}
    if matcher_ckpt is not None:
        m_raw = torch.load(matcher_ckpt, map_location="cpu", weights_only=True)
        sd = m_raw["state_dict"] if isinstance(m_raw, dict) and "state_dict" in m_raw else m_raw
        eff_m_kwargs = dict(m_raw.get("model_kwargs") or {"k_cand": 64, "emb_dim": 64, "hidden_dim": 64})
        if "use_station_mlp" not in eff_m_kwargs:
            eff_m_kwargs["use_station_mlp"] = any(k.startswith("station_mlp.") for k in sd)
        if matcher_kwargs:
            eff_m_kwargs.update(matcher_kwargs)
        matcher = DeepSetsStationMatcher(**eff_m_kwargs)
        matcher.load_state_dict(sd)
        matcher.eval()

    wrapper = EndToEndPropagatorONNX(prop, matcher).eval()

    n_trk_dummy = max((matcher.k_cand if matcher is not None else 16) + 8, 32)
    dummy_inputs = (
        torch.randn(1, n_trk_dummy, 7), torch.ones(1, n_trk_dummy),
        torch.randn(1, 4, 6),           torch.ones(1, 4),
        torch.randn(1, 8, 6),           torch.ones(1, 8),
        torch.randn(1, 3, 6),           torch.ones(1, 3),
    )
    dynamic_axes = {name: {0: "batch", 1: obj} for obj in OBJECTS for name in (obj, f"{obj}_data_mask")}
    dynamic_axes["logits"] = {0: "batch", 1: "tracker_track"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy_inputs,
        output_path,
        input_names=INPUT_NAMES,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    ir_ver = int(graph.ir_version)
    opset_ver = int(graph.opset_import[0].version)
    if ir_ver > 8:
        raise RuntimeError(f"ONNX IR version {ir_ver} exceeds CMSSW limit (IR <= 8)")
    if opset_ver != 17:
        raise RuntimeError(f"ONNX opset {opset_ver} != 17")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(output_path), sess_options=so, providers=["CPUExecutionProvider"])

    test_cases = [
        ("typical_1350", 1350, 10, 60, 20, (True, True, True)),
        ("small_empty_dt", 120, 1, 15, 5, (False, True, True)),
        ("all_empty_segs", 80, 1, 1, 1, (False, False, False)),
        ("single_track", 1, 3, 1, 1, (True, False, False)),
    ]
    max_diff = 0.0
    rng = np.random.default_rng(123)
    for cname, nt, nd, nc, ng, flags in test_cases:
        trk = rng.normal(0, 3, size=(1, nt, 7)).astype(np.float32)
        trk[..., 6] = np.where(trk[..., 6] >= 0, 1.0, -1.0)
        tm = np.ones((1, nt), dtype=np.float32)
        dt = rng.normal(0, 300, size=(1, nd, 6)).astype(np.float32) if flags[0] else np.zeros((1, 1, 6), np.float32)
        dm = np.ones((1, nd), dtype=np.float32) if flags[0] else np.zeros((1, 1), np.float32)
        csc = rng.normal(0, 400, size=(1, nc, 6)).astype(np.float32) if flags[1] else np.zeros((1, 1, 6), np.float32)
        cm = np.ones((1, nc), dtype=np.float32) if flags[1] else np.zeros((1, 1), np.float32)
        gem = rng.normal(0, 200, size=(1, ng, 6)).astype(np.float32) if flags[2] else np.zeros((1, 1, 6), np.float32)
        gm = np.ones((1, ng), dtype=np.float32) if flags[2] else np.zeros((1, 1), np.float32)

        t_in = [torch.from_numpy(a) for a in (trk, tm, dt, dm, csc, cm, gem, gm)]
        pt_out = wrapper(*t_in).numpy()
        ort_out = sess.run(["logits"], dict(zip(INPUT_NAMES, (trk, tm, dt, dm, csc, cm, gem, gm))))[0]
        if not np.all(np.isfinite(ort_out)):
            raise RuntimeError(f"Non-finite ORT output on test case {cname}")
        diff = float(np.max(np.abs(pt_out - ort_out)))
        if diff > 1e-3:
            raise RuntimeError(f"PT vs ORT parity mismatch on test case {cname}: max_diff={diff:.3e}")
        max_diff = max(max_diff, diff)

    trk = rng.normal(0, 3, size=(1, 1350, 7)).astype(np.float32)
    trk[..., 6] = 1.0
    feed = {
        "tracker_track": trk, "tracker_track_data_mask": np.ones((1, 1350), np.float32),
        "dt_segment": rng.normal(0, 450, size=(1, 10, 6)).astype(np.float32), "dt_segment_data_mask": np.ones((1, 10), np.float32),
        "csc_segment": rng.normal(0, 500, size=(1, 60, 6)).astype(np.float32), "csc_segment_data_mask": np.ones((1, 60), np.float32),
        "gem_segment": rng.normal(0, 200, size=(1, 20, 6)).astype(np.float32), "gem_segment_data_mask": np.ones((1, 20), np.float32),
    }
    for _ in range(5):
        sess.run(["logits"], feed)
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(["logits"], feed)
    ort_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    meta = {
        "arch": arch,
        "track_state": "outer",
        "matcher": (
            ("deepsets_station" if matcher.use_station_mlp else "deepsets_max")
            if matcher is not None
            else "topk_2d"
        ),
        "matcher_kwargs": eff_m_kwargs if matcher is not None else {},
        "onnx_file": str(output_path),
        "sha256": sha256,
        "opset_version": opset_ver,
        "ir_version": ir_ver,
        "size_kb": round(output_path.stat().st_size / 1024.0, 1),
        "max_parity_diff": max_diff,
        "ort_cpu_ms_1thread_1350trk": round(ort_cpu_ms, 2),
        "objects": list(OBJECTS),
    }
    output_path.with_name("onnx_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"EXPORTED {output_path.name}: IR={ir_ver}, opset={opset_ver}, size={meta['size_kb']} KB, "
        f"max|PT-ORT|={max_diff:.2e}, ORT_CPU_1thread={ort_cpu_ms:.2f} ms/evt",
        flush=True,
    )
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="resmlp", choices=("resmlp",))
    ap.add_argument("--prop-ckpt", type=Path, required=True)
    ap.add_argument("--matcher-ckpt", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    export_and_verify(args.arch, args.prop_ckpt, args.matcher_ckpt, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
