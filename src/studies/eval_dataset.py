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
    counts_dir = output_dir / "01_counts"
    kin_dir = output_dir / "02_kinematics"
    counts_dir.mkdir(parents=True, exist_ok=True)
    kin_dir.mkdir(parents=True, exist_ok=True)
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
        save_hist(counts_dir / f"{key}.png", [(counts[key], label, color)],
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
        save_hist(counts_dir / f"{filename}.png",
                  [(counts[key], label, color) for key, label, color in items],
                  xlabel, title, com, data, cms_label=cms_label)
    for key, image in maps.items():
        if key != "truth_matched" or has_matched or truth:
            save_map(kin_dir / f"{key}_pt_eta.png", image, com, key,
                     data=data, cms_label=cms_label)


def plot_prop_targets(
    h5_path: Path,
    output_dir: Path,
    *,
    data: bool,
    title: str,
    com: float,
    cms_label: str = "Private Work",
    max_events: int = 300,
) -> None:
    """Plot CMSSW SteppingHelix propagator target distributions (10 variables + Oracle seg distance)."""
    import torch
    from studies.propagator.matchers import compute_pair_geometry
    from studies.propagator.physics import (
        BARREL_Z_SCALE,
        ENDCAP_R_SCALE,
        N_BARREL,
        N_SURFACES,
        SURFACE_NAMES,
        build_oracle_prop_outputs,
        encode_prop_targets,
        prop_h5_prefix,
    )

    with h5py.File(h5_path, "r") as f:
        if "track_offsets" not in f:
            print(f"Skipping prop_targets for non-CSR file: {h5_path}")
            return
        if "track_prop_valid" not in f and "prop_valid" not in f:
            print(f"Skipping prop_targets (no prop_valid dataset): {h5_path}")
            return

        p_pref, pos_s = prop_h5_prefix(f)
        to = np.asarray(f["track_offsets"][:], dtype=np.int64)
        do = np.asarray(f["dt_seg_offsets"][:], dtype=np.int64)
        co = np.asarray(f["csc_seg_offsets"][:], dtype=np.int64)
        go = np.asarray(f["gem_seg_offsets"][:], dtype=np.int64)
        n_ev = min(len(to) - 1, max_events) if max_events > 0 else len(to) - 1
        t_end = int(to[n_ev])
        if t_end == 0:
            return

        trk7 = np.stack(
            [
                f["track_px"][:t_end],
                f["track_py"][:t_end],
                f["track_pz"][:t_end],
                f["track_vx"][:t_end],
                f["track_vy"][:t_end],
                f["track_vz"][:t_end],
                np.asarray(f["track_charge"][:t_end], dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        y_trk_mu = np.asarray(f["track_is_trk_muon"][:t_end], dtype=bool)
        has_truth = "track_is_matched_muon" in f and not data
        y_truth = (np.asarray(f["track_is_matched_muon"][:t_end], dtype=np.int8) == 1) if has_truth else np.zeros(t_end, dtype=bool)
        if not np.any(y_truth):
            has_truth = False

        pv = np.asarray(f[f"{p_pref}valid"][:t_end], dtype=bool)
        px = np.asarray(f[f"{p_pref}{pos_s}x"][:t_end], dtype=np.float32)
        py = np.asarray(f[f"{p_pref}{pos_s}y"][:t_end], dtype=np.float32)
        pz = np.asarray(f[f"{p_pref}{pos_s}z"][:t_end], dtype=np.float32)
        ppx = np.asarray(f[f"{p_pref}px"][:t_end], dtype=np.float32)
        ppy = np.asarray(f[f"{p_pref}py"][:t_end], dtype=np.float32)
        ppz = np.asarray(f[f"{p_pref}pz"][:t_end], dtype=np.float32)
        ex = np.asarray(f[f"{p_pref}err_x"][:t_end], dtype=np.float32)
        ey = np.asarray(f[f"{p_pref}err_y"][:t_end], dtype=np.float32)
        cxy = np.asarray(f[f"{p_pref}cov_xy"][:t_end], dtype=np.float32)

        def _seg(pref: str, offs: np.ndarray):
            n = int(offs[n_ev])
            if n == 0:
                return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
            pos = np.stack([f[f"{pref}_pos_x"][:n], f[f"{pref}_pos_y"][:n], f[f"{pref}_pos_z"][:n]], -1).astype(np.float32)
            dr = np.stack([f[f"{pref}_dir_x"][:n], f[f"{pref}_dir_y"][:n], f[f"{pref}_dir_z"][:n]], -1).astype(np.float32)
            return pos, dr

        dt_p, dt_d = _seg("dt_seg", do)
        csc_p, csc_d = _seg("csc_seg", co)
        gem_p, gem_d = _seg("gem_seg", go)

    out_dir = output_dir / "03_prop_targets"
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        trk_t = torch.from_numpy(trk7)
        tgt = encode_prop_targets(
            trk_t,
            torch.from_numpy(pv),
            torch.from_numpy(px),
            torch.from_numpy(py),
            torch.from_numpy(pz),
            torch.from_numpy(ppx),
            torch.from_numpy(ppy),
            torch.from_numpy(ppz),
            torch.from_numpy(ex),
            torch.from_numpy(ey),
            torch.from_numpy(cxy),
        )
        ora = build_oracle_prop_outputs(
            trk_t,
            torch.from_numpy(pv),
            torch.from_numpy(px),
            torch.from_numpy(py),
            torch.from_numpy(pz),
            torch.from_numpy(ppx),
            torch.from_numpy(ppy),
            torch.from_numpy(ppz),
            torch.from_numpy(ex),
            torch.from_numpy(ey),
            torch.from_numpy(cxy),
        )

        # Compute Oracle min_d2d per track on up to 100 events
        n_ev_seg = min(n_ev, 100)
        min_d2d_mu: list[np.ndarray] = []
        min_d2d_bg: list[np.ndarray] = []
        for ev in range(n_ev_seg):
            ta, tb = int(to[ev]), int(to[ev + 1])
            if tb <= ta:
                continue
            da, db = int(do[ev]), int(do[ev + 1])
            ca, cb = int(co[ev]), int(co[ev + 1])
            ga, gb = int(go[ev]), int(go[ev + 1])
            if (db - da) + (cb - ca) + (gb - ga) == 0:
                continue
            pos_e = torch.from_numpy(np.concatenate([dt_p[da:db], csc_p[ca:cb], gem_p[ga:gb]], axis=0))
            dir_e = torch.from_numpy(np.concatenate([dt_d[da:db], csc_d[ca:cb], gem_d[ga:gb]], axis=0))
            sub_e = torch.from_numpy(np.concatenate([
                np.zeros(db - da, np.int64), np.ones(cb - ca, np.int64), np.full(gb - ga, 2, np.int64)
            ]))
            sub_ora = {k: v[ta:tb] for k, v in ora.items()}
            pair = compute_pair_geometry(sub_ora, pos_e, dir_e, sub_e)
            d2d = torch.where(pair["ok"], pair["d_2d"], torch.full_like(pair["d_2d"], 250.0))
            md = d2d.min(dim=0).values.numpy()
            ev_mu = y_trk_mu[ta:tb]
            if np.any(ev_mu):
                min_d2d_mu.append(md[ev_mu])
            if np.any(~ev_mu):
                min_d2d_bg.append(md[~ev_mu])

    pt = np.hypot(trk7[:, 0], trk7[:, 1])
    dphi = np.arctan2(tgt["sin_dphi"].numpy(), tgt["cos_dphi"].numpy())
    coord2 = tgt["coord2"].numpy()
    u_r = tgt["u_r"].numpy()
    u_phi = tgt["u_phi"].numpy()
    u_z = tgt["u_z"].numpy()
    eloss = tgt["log_p_ratio"].numpy()
    err1 = np.exp(tgt["log_err1"].numpy())
    err2 = np.exp(tgt["log_err2"].numpy())
    corr12 = tgt["corr12"].numpy()

    cms_blue, cms_red, cms_orange, cms_green, cms_gray = "#5790fc", "#e42536", "#f89c20", "#2f855a", "#9c9ca1"

    def _finish(ax, path: Path) -> None:
        hep.cms.label(cms_label, ax=ax, data=data, com=com, fontsize=24)
        ax.figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(ax.figure)

    x = np.arange(N_SURFACES)
    vb = pv[:, :N_BARREL]
    ve = pv[:, N_BARREL:]

    # 1. reach_by_station.png
    fig, ax = plt.subplots(figsize=(10, 8))
    r_all = 100.0 * pv.mean(axis=0)
    r_mu = 100.0 * pv[y_trk_mu].mean(axis=0) if np.any(y_trk_mu) else np.zeros(N_SURFACES)
    w = 0.27 if has_truth else 0.36
    ax.bar(x - w, r_all, width=w, color=cms_gray, alpha=0.85, label="All tracks")
    ax.bar(x, r_mu, width=w, color=cms_blue, label="Tracker Muons")
    if has_truth:
        r_tr = 100.0 * pv[y_truth].mean(axis=0)
        ax.bar(x + w, r_tr, width=w, color=cms_red, label="Truth Muons")
    ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right")
    ax.set_ylim(0, 132)
    ax.set_ylabel("Reachable Fraction (prop_valid = 1) [%]")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=17, title=title, title_fontsize=18)
    _finish(ax, out_dir / "reach_by_station.png")

    # 2. bending_dphi.png
    fig, ax = plt.subplots(figsize=(10, 8))
    lo_pt = pv & (pt < 5.0)[:, None]
    hi_pt = pv & (pt >= 5.0)[:, None]
    bins_p = np.linspace(-1.8, 1.8, 73)
    ymax = 1e-2
    for mask_p, lbl, col in ((lo_pt, r"$p_T < 5$ GeV", cms_orange), (hi_pt, r"$p_T \geq 5$ GeV", cms_blue)):
        if np.any(mask_p):
            h, _ = np.histogram(dphi[mask_p], bins=bins_p, range=(-1.8, 1.8), density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_p, color=col, lw=2.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(ymax * 1e-4, ymax * 35.0)
    ax.set_xlabel(r"Magnetic Bending Angle $\Delta\phi = \phi_{\mathrm{surf}} - \phi_0$ [rad]")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=17, title=title, title_fontsize=18)
    _finish(ax, out_dir / "bending_dphi.png")

    # 3a. barrel_z.png (separate clean axis!)
    if np.any(vb):
        fig, ax = plt.subplots(figsize=(10, 8))
        bins_z = np.linspace(-750, 750, 61)
        h, _ = np.histogram(coord2[:, :N_BARREL][vb] * BARREL_Z_SCALE, bins=bins_z, density=True)
        ax.stairs(h, bins_z, color=cms_blue, lw=2.5, label="Barrel (MB1–MB4)")
        ax.axvline(-650, color="0.4", ls=":", lw=1.3, label=r"Norm. scale ($\pm 650$ cm)")
        ax.axvline(650, color="0.4", ls=":", lw=1.3)
        ax.set_xlim(-750, 750)
        ax.set_ylim(0, float(h.max()) * 1.45)
        ax.set_xlabel("Propagated Barrel z [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper center", frameon=False, fontsize=17, title=title, title_fontsize=18)
        _finish(ax, out_dir / "barrel_z.png")

    # 3b. endcap_r.png (separate clean axis!)
    if np.any(ve):
        fig, ax = plt.subplots(figsize=(10, 8))
        bins_r = np.linspace(0, 500, 61)
        h, _ = np.histogram(coord2[:, N_BARREL:][ve] * ENDCAP_R_SCALE, bins=bins_r, density=True)
        ax.stairs(h, bins_r, color=cms_green, lw=2.5, label="Endcap (ME0–ME4)")
        ax.axvline(400, color="0.4", ls=":", lw=1.3, label="Norm. scale (400 cm)")
        ax.set_xlim(0, 500)
        ax.set_ylim(0, float(h.max()) * 1.40)
        ax.set_xlabel("Propagated Endcap r [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=17, title=title, title_fontsize=18)
        _finish(ax, out_dir / "endcap_r.png")

    # 4. direction_local.png
    fig, ax = plt.subplots(figsize=(10, 8))
    bins_u = np.linspace(-1.0, 1.0, 81)
    ymax = 1e-2
    if np.any(pv):
        for arr_u, lbl, col in (
            (u_r[pv], r"$u_r$ (radial)", cms_blue),
            (u_phi[pv], r"$u_\phi$ (azimuthal)", cms_orange),
            (u_z[pv], r"$u_z$ (longitudinal)", cms_green),
        ):
            h, _ = np.histogram(arr_u, bins=bins_u, density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_u, color=col, lw=2.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(ymax * 1e-4, ymax * 40.0)
    ax.set_xlabel("Local Surface Direction Component")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper center", frameon=False, fontsize=17, title=title, title_fontsize=18)
    _finish(ax, out_dir / "direction_local.png")

    # 5. energy_loss.png
    fig, ax = plt.subplots(figsize=(10, 8))
    bins_e = np.linspace(-3.0, 0.25, 66)
    ymax = 1e-2
    for mask_e, lbl, col in (
        (vb, "Barrel (MB1–MB4)", cms_blue),
        (ve, "Endcap (ME0–ME4)", cms_green),
    ):
        if np.any(mask_e):
            sub_e = eloss[:, :N_BARREL][mask_e] if mask_e is vb else eloss[:, N_BARREL:][mask_e]
            h, _ = np.histogram(sub_e, bins=bins_e, range=(-3.0, 0.25), density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_e, color=col, lw=2.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-3.0, 0.25)
    ax.set_ylim(ymax * 1e-4, ymax * 35.0)
    ax.set_xlabel(r"Energy Loss $\log(p_{\mathrm{surf}} / p_0)$")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=17, title=title, title_fontsize=18)
    _finish(ax, out_dir / "energy_loss.png")

    # 6. uncertainty_err.png
    fig, ax = plt.subplots(figsize=(10, 8))
    bins_err = np.logspace(-0.8, 2.2, 61)
    ymax = 1e-2
    for vals, lbl, col, ls in (
        (err1[:, :N_BARREL][vb] if np.any(vb) else np.empty(0), r"Barrel $\sigma_1$ (bending)", cms_blue, "-"),
        (err2[:, :N_BARREL][vb] if np.any(vb) else np.empty(0), r"Barrel $\sigma_2$ (z)", cms_blue, "--"),
        (err1[:, N_BARREL:][ve] if np.any(ve) else np.empty(0), r"Endcap $\sigma_1$ (bending)", cms_green, "-"),
        (err2[:, N_BARREL:][ve] if np.any(ve) else np.empty(0), r"Endcap $\sigma_2$ (r)", cms_green, "--"),
    ):
        if len(vals):
            h, _ = np.histogram(vals, bins=bins_err, density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_err, color=col, lw=2.3, ls=ls, label=lbl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(bins_err[0], bins_err[-1])
    ax.set_ylim(ymax * 1e-5, ymax * 45.0)
    ax.set_xlabel("Propagated Position Uncertainty [cm]")
    ax.set_ylabel("Normalized")
    ax.grid(True, which="both", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=15, title=title, title_fontsize=17)
    _finish(ax, out_dir / "uncertainty_err.png")

    # 7. uncertainty_corr12.png
    fig, ax = plt.subplots(figsize=(10, 8))
    bins_c = np.linspace(-1.0, 1.0, 61)
    ymax = 1e-2
    if np.any(vb):
        h, _ = np.histogram(corr12[:, :N_BARREL][vb], bins=bins_c, density=True)
        ymax = max(ymax, float(h.max()))
        ax.stairs(h, bins_c, color=cms_blue, lw=2.5, label="Barrel (MB1–MB4)")
    if np.any(ve):
        h, _ = np.histogram(corr12[:, N_BARREL:][ve], bins=bins_c, density=True)
        ymax = max(ymax, float(h.max()))
        ax.stairs(h, bins_c, color=cms_green, lw=2.5, label="Endcap (ME0–ME4)")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0, ymax * 1.40)
    ax.set_xlabel(r"Local Covariance Correlation $\rho_{12}$")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=17, title=title, title_fontsize=18)
    _finish(ax, out_dir / "uncertainty_corr12.png")

    # 8. oracle_seg_distance.png (NO np.clip spike at right boundary!)
    if min_d2d_mu and min_d2d_bg:
        d_mu = np.concatenate(min_d2d_mu)
        d_bg = np.concatenate(min_d2d_bg)
        fig, ax = plt.subplots(figsize=(10, 8))
        bins_d = np.linspace(0.0, 120.0, 61)
        h_bg, _ = np.histogram(d_bg, bins=bins_d, range=(0.0, 120.0), density=True)
        h_mu, _ = np.histogram(d_mu, bins=bins_d, range=(0.0, 120.0), density=True)
        ymax = max(float(h_bg.max()), float(h_mu.max()), 1e-2)
        ax.stairs(h_bg, bins_d, fill=True, color=cms_gray, alpha=0.28, edgecolor="0.45", lw=1.5,
                  label=f"Background (median = {np.median(d_bg):.1f} cm)")
        ax.stairs(h_mu, bins_d, color=cms_red, lw=2.5,
                  label=f"Tracker Muons (median = {np.median(d_mu):.1f} cm)")
        ax.set_yscale("log")
        ax.set_xlim(0.0, 120.0)
        ax.set_ylim(ymax * 1e-4, ymax * 35.0)
        ax.set_xlabel(r"Min Track–Segment Distance $\min\, d_{2\mathrm{D}}$ [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=16, title=title, title_fontsize=18)
        _finish(ax, out_dir / "oracle_seg_distance.png")

    print(f"Saved CMS-style propagator target plots -> {out_dir}")
