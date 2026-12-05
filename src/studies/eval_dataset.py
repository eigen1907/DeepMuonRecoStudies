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


def read_sample(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], bool]:
    """Read needed branches in event chunks; retain counts and 2D (pT, eta) bin sums."""
    with h5py.File(path, "r") as file:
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
    prefix: str,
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
    if truth:
        objects += [("matched_muons", "Matched Muons", "C2"), ("truth_muons", "Truth Muons", red)]
    for key, label, color in objects:
        bins = (3, -0.5, 2.5) if key in ("matched_muons", "truth_muons") else None
        save_hist(output_dir / f"{prefix}_{key}.png", [(counts[key], label, color)],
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
        save_hist(output_dir / f"{prefix}_{filename}.png",
                  [(counts[key], label, color) for key, label, color in items],
                  xlabel, title, com, data, cms_label=cms_label)
    for key, image in maps.items():
        if key != "truth_matched" or truth:
            save_map(output_dir / f"{prefix}_{key}_pt_eta.png", image, com, key,
                     data=data, cms_label=cms_label)
