"""Dataset distribution aggregation and slide-style plotting from H5 ntuples."""

from __future__ import annotations

from pathlib import Path

import h5py
import hist
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from studies.plot_style import color_scale


plt.style.use(hep.style.CMS)

PRIMITIVES = {
    "dt": "dt_seg_pos_x",
    "csc": "csc_seg_pos_x",
    "gem_seg": "gem_seg_pos_x",
    "rpc": "rpc_hit_pos_x",
    "gem_hit": "gem_hit_pos_x",
}
PT_EDGES = np.linspace(0, 10, 101)
ETA_EDGES = np.linspace(-3, 3, 61)
CHUNK_EVENTS = 128


def _read_sample_csr(file: h5py.File, path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], bool]:
    """Fast contiguous aggregation for Flat CSR HDF5 files."""
    trk_offs = np.asarray(file["track_offsets"][:], dtype=np.int64)
    total = int(len(trk_offs) - 1)
    has_kinematics = "track_pt" in file and "track_eta" in file
    has_good = "track_is_good_track" in file
    has_matched = "track_is_matched_muon" in file
    if has_matched and total > 0:
        t_probe = int(trk_offs[min(total, 8)])
        has_matched = bool(np.any(np.asarray(file["track_is_matched_muon"][:t_probe]) >= 0))
    has_tp = has_matched and all(k in file for k in ("tp_pdg_id", "tp_status", "tp_offsets"))
    truth = has_tp

    offset_map = {
        "dt": "dt_seg_offsets",
        "csc": "csc_seg_offsets",
        "gem_seg": "gem_seg_offsets",
        "rpc": "rpc_hit_offsets",
        "gem_hit": "gem_hit_offsets",
    }
    arr_counts: dict[str, np.ndarray] = {}
    for name, okey in offset_map.items():
        if okey in file:
            arr_counts[name] = np.diff(np.asarray(file[okey][:], dtype=np.int64))
        else:
            arr_counts[name] = np.zeros(total, dtype=np.int64)

    arr_counts["tracks"] = np.zeros(total, dtype=np.int64)
    arr_counts["tracker_muons"] = np.zeros(total, dtype=np.int64)
    arr_counts["matched_muons"] = np.zeros(total, dtype=np.int64) if has_matched else np.array([], dtype=np.int64)
    arr_counts["truth_muons"] = np.zeros(total, dtype=np.int64) if has_tp else np.array([], dtype=np.int64)

    maps = (
        {
            key: np.zeros((100, 60), dtype=np.float64)
            for key in ("tracks", "tracker_muons", "truth_matched")
        }
        if has_kinematics
        else {}
    )
    tp_offs = np.asarray(file["tp_offsets"][:], dtype=np.int64) if has_tp else None

    csr_chunk = 2048
    for start in range(0, total, csr_chunk):
        end = min(total, start + csr_chunk)
        o = trk_offs[start : end + 1]
        t0, t1 = int(o[0]), int(o[-1])
        rel = o - t0

        sel = np.asarray(file["track_is_good_track"][t0:t1]) == 1 if has_good else np.ones(t1 - t0, dtype=bool)
        muon = (np.asarray(file["track_is_trk_muon"][t0:t1]) == 1) & sel

        def per_event_count(flags: np.ndarray) -> np.ndarray:
            c = np.empty(flags.size + 1, dtype=np.int64)
            c[0] = 0
            np.cumsum(flags, dtype=np.int64, out=c[1:])
            return np.diff(c[rel])

        arr_counts["tracks"][start:end] = per_event_count(sel)
        arr_counts["tracker_muons"][start:end] = per_event_count(muon)

        matched = None
        if has_matched:
            matched = (np.asarray(file["track_is_matched_muon"][t0:t1]) == 1) & sel
            arr_counts["matched_muons"][start:end] = per_event_count(matched)
        if has_tp and tp_offs is not None:
            to = tp_offs[start : end + 1]
            p0, p1 = int(to[0]), int(to[-1])
            pdg = np.asarray(file["tp_pdg_id"][p0:p1])
            status = np.asarray(file["tp_status"][p0:p1])
            tp_mu = (np.abs(pdg) == 13) & (status == 1)
            c = np.empty(tp_mu.size + 1, dtype=np.int64)
            c[0] = 0
            np.cumsum(tp_mu, dtype=np.int64, out=c[1:])
            arr_counts["truth_muons"][start:end] = np.diff(c[to - p0])

        if has_kinematics:
            pt = np.asarray(file["track_pt"][t0:t1])
            eta = np.asarray(file["track_eta"][t0:t1])
            valid = sel & np.isfinite(pt) & np.isfinite(eta)
            cats = {"tracks": valid, "tracker_muons": valid & muon}
            if matched is not None:
                cats["truth_matched"] = valid & matched
            for name, m in cats.items():
                if np.any(m):
                    maps[name] += np.histogram2d(pt[m], eta[m], bins=(PT_EDGES, ETA_EDGES))[0]

    print(
        f"{path.name} (CSR): {total:,} events, truth={'available' if truth else ('track-only' if has_matched else 'unavailable')}, "
        f"2D={'yes' if has_kinematics else 'no'}"
    )
    arr_counts["dt_csc"] = arr_counts["dt"] + arr_counts["csc"]
    arr_counts["segments"] = arr_counts["dt_csc"] + arr_counts["gem_seg"]
    arr_counts["hits"] = arr_counts["rpc"] + arr_counts["gem_hit"]
    arr_counts["primitives"] = arr_counts["dt_csc"] + arr_counts["hits"]
    return arr_counts, maps, truth


def read_sample(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], bool]:
    """Read needed branches in event chunks; retain counts and 2D (pT, eta) bin sums."""
    with h5py.File(path, "r") as file:
        if "track_offsets" in file:
            return _read_sample_csr(file, path)
        total = len(file["track_is_trk_muon"])
        has_kinematics = "track_pt" in file and "track_eta" in file
        truth = all(k in file for k in ("track_is_matched_muon", "tp_pdg_id", "tp_status"))
        if truth:
            probe = slice(0, min(total, 8))
            truth = any(len(x) for x in file["tp_pdg_id"][probe]) and any(
                np.any(x >= 0) for x in file["track_is_matched_muon"][probe]
            )

        keys = {"track_is_trk_muon", "track_is_good_track", *PRIMITIVES.values()}
        if has_kinematics:
            keys.update(("track_pt", "track_eta"))
        if truth:
            keys.update(("track_is_matched_muon", "tp_pdg_id", "tp_status"))

        counts = {key: [] for key in ("tracks", "tracker_muons", "matched_muons", "truth_muons", *PRIMITIVES)}
        maps = (
            {
                key: np.zeros((100, 60), dtype=np.float64)
                for key in ("tracks", "tracker_muons", "truth_matched")
            }
            if has_kinematics
            else {}
        )

        for start in range(0, total, CHUNK_EVENTS):
            end = min(total, start + CHUNK_EVENTS)
            chunk = {key: file[key][start:end] for key in keys}
            points = {key: ([], []) for key in maps}
            for i in range(end - start):
                muon = chunk["track_is_trk_muon"][i] == 1
                selected = chunk["track_is_good_track"][i] == 1
                counts["tracks"].append(int(np.count_nonzero(selected)))
                counts["tracker_muons"].append(int(np.count_nonzero(selected & muon)))
                for name, branch in PRIMITIVES.items():
                    counts[name].append(len(chunk[branch][i]))
                if truth:
                    matched = chunk["track_is_matched_muon"][i] == 1
                    pdg, status = chunk["tp_pdg_id"][i], chunk["tp_status"][i]
                    counts["matched_muons"].append(int(np.count_nonzero(selected & matched)))
                    counts["truth_muons"].append(int(np.count_nonzero((np.abs(pdg) == 13) & (status == 1))))
                if has_kinematics:
                    pt, eta = chunk["track_pt"][i], chunk["track_eta"][i]
                    valid = selected & np.isfinite(pt) & np.isfinite(eta)
                    categories = {"tracks": valid, "tracker_muons": valid & muon}
                    if truth:
                        categories["truth_matched"] = valid & matched
                    for name, mask in categories.items():
                        points[name][0].append(pt[mask])
                        points[name][1].append(eta[mask])
            for name, (pt_parts, eta_parts) in points.items():
                if pt_parts:
                    maps[name] += np.histogram2d(
                        np.concatenate(pt_parts),
                        np.concatenate(eta_parts),
                        bins=(PT_EDGES, ETA_EDGES),
                    )[0]
        print(f"{path.name}: {total:,} events, truth={'available' if truth else 'unavailable'}, 2D={'yes' if has_kinematics else 'no'}")

    arr_counts = {name: np.asarray(values) for name, values in counts.items()}
    arr_counts["dt_csc"] = arr_counts["dt"] + arr_counts["csc"]
    arr_counts["segments"] = arr_counts["dt_csc"] + arr_counts["gem_seg"]
    arr_counts["hits"] = arr_counts["rpc"] + arr_counts["gem_hit"]
    arr_counts["primitives"] = arr_counts["dt_csc"] + arr_counts["hits"]
    return arr_counts, maps, truth


def bins_for(*arrays: np.ndarray) -> tuple[int, float, float]:
    top = float(np.percentile(np.concatenate(arrays), 99.5)) * 1.05
    if top <= 0:
        return 25, 0, 1
    scale = 10 ** np.floor(np.log10(top))
    edge = next(x for x in (1, 2, 2.5, 5, 10) if top <= x * scale)
    return 25, 0, edge * scale


def save_hist(output: Path, items, xlabel: str, title: str, com: float, data: bool,
              bins=None, cms_label: str = "Private Work") -> None:
    bins = bins or bins_for(*(values for values, _, _ in items))
    fig, ax = plt.subplots(figsize=(10, 8))
    for values, label, color in items:
        h = hist.Hist(hist.axis.Regular(*bins))
        h.fill(values)
        h.plot(ax=ax, density=True, yerr=True, histtype="step", linewidth=2.5,
               label=f"{label}\n<N>: {np.mean(values):.1f}", color=color)
    ax.set(xlim=(bins[1], bins[2]), ylim=(0, None), xlabel=xlabel, ylabel="Normalized")
    ax.legend(title=title)
    fig.tight_layout()
    hep.cms.label(cms_label, ax=ax, data=data, com=com, fontsize=24)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(output)


def save_map(output: Path, counts: np.ndarray, com: float, kind: str,
             data: bool = False, cms_label: str = "Private Work") -> None:
    if counts.sum() == 0:
        return
    density = counts / (counts.sum() * np.diff(PT_EDGES)[0] * np.diff(ETA_EDGES)[0])
    maximum = float(density.max())
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.pcolormesh(PT_EDGES, ETA_EDGES, np.ma.masked_equal(density.T, 0),
                          cmap="viridis", vmin=0, vmax=maximum, shading="auto")
    label = {
        "tracks": "Tracker Track",
        "tracker_muons": "Tracker Muon",
        "truth_matched": "Truth-Matched Track",
    }[kind]
    ax.set(xlim=(0, 10), ylim=(-3, 3), xlabel=rf"{label} $p_T$ [GeV]", ylabel=rf"{label} $\eta$")
    fig.subplots_adjust(left=0.12, right=0.76, bottom=0.12, top=0.88)
    hep.cms.label(cms_label, ax=ax, data=data, com=com, fontsize=24)
    color_scale(ax, image, "Normalized")
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(output)


def plot_dataset_sample(
    counts: dict[str, np.ndarray],
    maps: dict[str, np.ndarray],
    truth: bool,
    output_dir: Path,
    *,
    data: bool,
    title: str,
    com: float,
    cms_label: str = "Private Work",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    red = "#e43d42"
    objects = [("tracks", "Tracker Tracks", "C0"), ("tracker_muons", "Tracker Muons", red)]
    has_matched = len(counts.get("matched_muons", ())) > 0
    has_tp = len(counts.get("truth_muons", ())) > 0
    if has_matched:
        objects.append(("matched_muons", "Matched Muons", "C2"))
    if has_tp:
        objects.append(("truth_muons", "Truth Muons", red))
    for key, label, color in objects:
        bins = (3, -0.5, 2.5) if key in ("matched_muons", "truth_muons") else None
        save_hist(output_dir / f"{key}.png", [(counts[key], label, color)],
                  "Number of Objects", title, com, data, bins, cms_label=cms_label)
    for filename, xlabel, items in (
        ("segments", "Number of Segments", [("dt", "DT", "C0"), ("csc", "CSC", "C1"),
                                            ("gem_seg", "GEM", "C2"), ("segments", "All Segments", "C3")]),
        ("hits", "Number of Hits", [("rpc", "RPC", "C0"), ("gem_hit", "GE1/1 & GE2/1", "C1"),
                                     ("hits", "All Hits", "C2")]),
        ("primitives", "Number of Objects", [("dt_csc", "DT & CSC Segments", "C0"),
                                              ("hits", "RPC & GEM Hits", "C1"),
                                              ("primitives", "All Muon Detector Primitives", red)]),
    ):
        save_hist(output_dir / f"{filename}.png",
                  [(counts[key], label, color) for key, label, color in items],
                  xlabel, title, com, data, cms_label=cms_label)
    for key, image in maps.items():
        if key != "truth_matched" or has_matched or truth:
            save_map(output_dir / f"{key}_pt_eta.png", image, com, key,
                     data=data, cms_label=cms_label)
