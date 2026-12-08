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

from studies.plot_style import apply_cms_label, color_scale, new_figure, save_figure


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
    arr_counts["good_tracks"] = arr_counts["tracks"]
    arr_counts["tracker_muons"] = np.zeros(total, dtype=np.int64)
    arr_counts["matched_muons"] = np.zeros(total, dtype=np.int64) if has_matched else np.array([], dtype=np.int64)
    arr_counts["truth_muons"] = np.zeros(total, dtype=np.int64) if has_tp else np.array([], dtype=np.int64)
    if "evt_n_all_tracks" in file:
        arr_counts["inner_tracks"] = np.asarray(file["evt_n_all_tracks"][:], dtype=np.int64)
    elif "event_n_tracks" in file:
        arr_counts["inner_tracks"] = np.asarray(file["event_n_tracks"][:], dtype=np.int64)
    else:
        arr_counts["inner_tracks"] = np.array([], dtype=np.int64)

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

    arr_counts["good_tracks"] = arr_counts["tracks"]
    if len(arr_counts["inner_tracks"]) == 0:
        all_trks = np.diff(trk_offs)
        if np.any(all_trks > arr_counts["good_tracks"]):
            arr_counts["inner_tracks"] = all_trks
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

        counts = {key: [] for key in ("tracks", "inner_tracks", "tracker_muons", "matched_muons", "truth_muons", *PRIMITIVES)}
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
                counts["inner_tracks"].append(int(len(selected)))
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
    arr_counts["good_tracks"] = arr_counts["tracks"]
    if not np.any(arr_counts["inner_tracks"] > arr_counts["good_tracks"]):
        arr_counts["inner_tracks"] = np.array([], dtype=np.int64)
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
    edge = next(x for x in (1, 1.2, 1.5, 2, 2.5, 5, 10) if top <= x * scale)
    return 25, 0, edge * scale


def save_hist(output: Path, items, xlabel: str, title: str, com: float, data: bool,
              bins=None, cms_label: str = "Private Work") -> None:
    bins = bins or bins_for(*(values for values, _, _ in items))
    fig, ax = new_figure("single")
    for values, label, color in items:
        h = hist.Hist(hist.axis.Regular(*bins))
        h.fill(values)
        h.plot(ax=ax, density=True, yerr=True, histtype="step", linewidth=2.5,
               label=f"{label}\n<N>: {np.mean(values):.1f}", color=color)
    ax.set(xlim=(bins[1], bins[2]), ylim=(0, None), xlabel=xlabel, ylabel="Normalized")
    ax.legend(title=title)
    apply_cms_label(ax, cms_label, data=data, com=com)
    save_figure(fig, output)
    print(output)


def load_cmssw_inner_tracks(dataset_tag: str) -> np.ndarray:
    """Fallback loader for unfiltered generalTracks counts from Stage 08 CMSSW run logs."""
    from studies.benchmark import read_event_tracks
    from studies.paths import STAGE_DIRS

    ds_dir = STAGE_DIRS["08_eval_cmssw"] / dataset_tag
    if not ds_dir.is_dir():
        return np.array([], dtype=np.int64)
    best: np.ndarray = np.array([], dtype=np.int64)
    for log_path in sorted(ds_dir.glob("*/runs/cpu_filter/run.log")):
        tot, _ = read_event_tracks(log_path)
        if len(tot) > len(best):
            best = np.asarray(list(tot.values()), dtype=np.int64)
    return best


def save_map(output: Path, counts: np.ndarray, com: float, kind: str,
             data: bool = False, cms_label: str = "Private Work") -> None:
    if counts.sum() == 0:
        return
    density = counts / (counts.sum() * np.diff(PT_EDGES)[0] * np.diff(ETA_EDGES)[0])
    maximum = float(density.max())
    fig, ax = new_figure("single_cbar")
    # counts/density has shape (n_pt, n_eta) -> x = eta (ETA_EDGES), y = pT (PT_EDGES)
    image = ax.pcolormesh(ETA_EDGES, PT_EDGES, np.ma.masked_equal(density, 0),
                          cmap="viridis", vmin=0, vmax=maximum, shading="auto")
    label = {
        "tracks": "Good Track",
        "good_tracks": "Good Track",
        "tracker_muons": "Tracker Muon",
        "truth_matched": "Truth-Matched Track",
    }[kind]
    ax.set(xlim=(-3, 3), ylim=(0, 10), xlabel=rf"{label} $\eta$", ylabel=rf"{label} $p_T$ [GeV]")
    apply_cms_label(ax, cms_label, data=data, com=com)
    color_scale(ax, image, "Normalized")
    save_figure(fig, output)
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
    good_key = "good_tracks" if "good_tracks" in counts else "tracks"
    objects: list[tuple[str, str, str, str]] = [
        (good_key, "good_tracks", "Good Tracks", "C0"),
        ("tracker_muons", "tracker_muons", "Tracker Muons", red),
    ]
    if len(counts.get("inner_tracks", ())) > 0:
        objects.insert(0, ("inner_tracks", "inner_tracks", "Inner Tracks", "C0"))
    has_matched = len(counts.get("matched_muons", ())) > 0
    has_tp = len(counts.get("truth_muons", ())) > 0
    if has_matched:
        objects.append(("matched_muons", "matched_muons", "Matched Muons", "C2"))
    if has_tp:
        objects.append(("truth_muons", "truth_muons", "Truth Muons", red))
    for src_key, fname, label, color in objects:
        bins = (3, -0.5, 2.5) if src_key in ("matched_muons", "truth_muons") else None
        save_hist(counts_dir / f"{fname}.png", [(counts[src_key], label, color)],
                  "Number of Objects", title, com, data, bins, cms_label=cms_label)
    (counts_dir / "tracks.png").unlink(missing_ok=True)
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
    kin_name = {"tracks": "good_tracks", "good_tracks": "good_tracks",
                "tracker_muons": "tracker_muons", "truth_matched": "truth_matched"}
    for key, image in maps.items():
        if key != "truth_matched" or has_matched or truth:
            save_map(kin_dir / f"{kin_name[key]}_eta_pt.png", image, com, key,
                     data=data, cms_label=cms_label)
    for stale in ("tracks_pt_eta.png", "tracker_muons_pt_eta.png", "truth_matched_pt_eta.png"):
        (kin_dir / stale).unlink(missing_ok=True)


def plot_prop_targets(
    h5_path: Path,
    output_dir: Path,
    *,
    data: bool,
    title: str,
    com: float,
    cms_label: str = "Private Work",
    max_events: int = 3000,
    max_seg_events: int = 1500,
) -> None:
    """Plot CMSSW SteppingHelix propagator target distributions aligned with Split 2-Head cylindrical schema."""
    import torch
    from studies.propagator.matchers import compute_pair_geometry
    from studies.propagator.physics import (
        N_BARREL,
        N_SURFACES,
        SURFACE_NAMES,
        build_oracle_prop_outputs,
        encode_prop_targets,
        load_track_outer_cyl_np,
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

        ocyl7 = load_track_outer_cyl_np(f, 0, t_end)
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

        n_ev_seg = min(n_ev, max_seg_events) if max_seg_events > 0 else n_ev

        def _seg(pref: str, offs: np.ndarray):
            n = int(offs[n_ev_seg])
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
    for stale in out_dir.glob("*.png"):
        stale.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        # Chunked target encoding so 3,000+ events (~4.2M tracks) stay fast & low-RAM
        n_trk = len(ocyl7)
        dphi = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        r_hit = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        z_hit = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        d_r = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        d_phi = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        d_z = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        err_phi = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        err_r = np.empty((n_trk, N_SURFACES), dtype=np.float32)
        err_z = np.empty((n_trk, N_SURFACES), dtype=np.float32)

        for s in range(0, n_trk, 262144):
            e = min(s + 262144, n_trk)
            tgt = encode_prop_targets(
                torch.from_numpy(ocyl7[s:e]).to(device),
                torch.from_numpy(pv[s:e]).to(device),
                torch.from_numpy(px[s:e]).to(device),
                torch.from_numpy(py[s:e]).to(device),
                torch.from_numpy(pz[s:e]).to(device),
                torch.from_numpy(ppx[s:e]).to(device),
                torch.from_numpy(ppy[s:e]).to(device),
                torch.from_numpy(ppz[s:e]).to(device),
                torch.from_numpy(ex[s:e]).to(device),
                torch.from_numpy(ey[s:e]).to(device),
                torch.from_numpy(cxy[s:e]).to(device),
            )
            dphi[s:e] = tgt["dphi"].cpu().numpy()
            r_hit[s:e] = tgt["r"].cpu().numpy()
            z_hit[s:e] = tgt["z"].cpu().numpy()
            d_r[s:e] = tgt["d_r"].cpu().numpy()
            d_phi[s:e] = tgt["d_phi"].cpu().numpy()
            d_z[s:e] = tgt["d_z"].cpu().numpy()
            err_phi[s:e] = tgt["err_phi"].cpu().numpy()
            err_r[s:e] = tgt["err_r"].cpu().numpy()
            err_z[s:e] = tgt["err_z"].cpu().numpy()

        # Oracle track-to-segment min d_2D on n_ev_seg events (GPU-accelerated if available)
        t_seg_end = int(to[n_ev_seg])
        ora = build_oracle_prop_outputs(
            torch.from_numpy(ocyl7[:t_seg_end]).to(device),
            torch.from_numpy(pv[:t_seg_end]).to(device),
            torch.from_numpy(px[:t_seg_end]).to(device),
            torch.from_numpy(py[:t_seg_end]).to(device),
            torch.from_numpy(pz[:t_seg_end]).to(device),
            torch.from_numpy(ppx[:t_seg_end]).to(device),
            torch.from_numpy(ppy[:t_seg_end]).to(device),
            torch.from_numpy(ppz[:t_seg_end]).to(device),
            torch.from_numpy(ex[:t_seg_end]).to(device),
            torch.from_numpy(ey[:t_seg_end]).to(device),
            torch.from_numpy(cxy[:t_seg_end]).to(device),
        )
        dt_p_g, dt_d_g = torch.from_numpy(dt_p).to(device), torch.from_numpy(dt_d).to(device)
        csc_p_g, csc_d_g = torch.from_numpy(csc_p).to(device), torch.from_numpy(csc_d).to(device)
        gem_p_g, gem_d_g = torch.from_numpy(gem_p).to(device), torch.from_numpy(gem_d).to(device)

        min_d2d_mu: list[np.ndarray] = []
        min_d2d_bg: list[np.ndarray] = []
        min_d2d_truth: list[np.ndarray] = []
        for ev in range(n_ev_seg):
            ta, tb = int(to[ev]), int(to[ev + 1])
            if tb <= ta:
                continue
            da, db = int(do[ev]), int(do[ev + 1])
            ca, cb = int(co[ev]), int(co[ev + 1])
            ga, gb = int(go[ev]), int(go[ev + 1])
            if (db - da) + (cb - ca) + (gb - ga) == 0:
                continue
            pos_e = torch.cat([dt_p_g[da:db], csc_p_g[ca:cb], gem_p_g[ga:gb]], dim=0)
            dir_e = torch.cat([dt_d_g[da:db], csc_d_g[ca:cb], gem_d_g[ga:gb]], dim=0)
            sub_e = torch.cat([
                torch.zeros(db - da, device=device, dtype=torch.long),
                torch.ones(cb - ca, device=device, dtype=torch.long),
                torch.full((gb - ga,), 2, device=device, dtype=torch.long),
            ])
            sub_ora = {k: v[ta:tb] for k, v in ora.items()}
            pair = compute_pair_geometry(sub_ora, pos_e, dir_e, sub_e)
            d2d = torch.where(pair["ok"], pair["d_2d"], torch.full_like(pair["d_2d"], 250.0))
            md = d2d.min(dim=0).values.cpu().numpy()
            ev_mu = y_trk_mu[ta:tb]
            if np.any(ev_mu):
                min_d2d_mu.append(md[ev_mu])
            if np.any(~ev_mu):
                min_d2d_bg.append(md[~ev_mu])
            if has_truth:
                ev_tr = y_truth[ta:tb]
                if np.any(ev_tr):
                    min_d2d_truth.append(md[ev_tr])
        del ora, dt_p_g, dt_d_g, csc_p_g, csc_d_g, gem_p_g, gem_d_g
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pt = np.hypot(ocyl7[:, 3], ocyl7[:, 4])
    q_sign = np.where(ocyl7[:, 6] >= 0.0, 1.0, -1.0).astype(np.float32)
    q_dphi = q_sign[:, None] * dphi

    cms_blue, cms_red, cms_orange, cms_green, cms_gray = "#5790fc", "#e42536", "#f89c20", "#2f855a", "#9c9ca1"

    def _finish(ax, path: Path) -> None:
        apply_cms_label(ax, cms_label, data=data, com=com)
        save_figure(ax.figure, path)

    x = np.arange(N_SURFACES)
    vb = pv[:, :N_BARREL]
    ve = pv[:, N_BARREL:]

    # 1. reach_by_station.png (clean 0..100% ticks + Barrel/Endcap labels + readable Barrel values)
    fig, ax = new_figure("single")
    r_all = 100.0 * pv.mean(axis=0)
    r_mu = 100.0 * pv[y_trk_mu].mean(axis=0) if np.any(y_trk_mu) else np.zeros(N_SURFACES)
    w = 0.27 if has_truth else 0.36
    b_all = ax.bar(x - w, r_all, width=w, color=cms_gray, alpha=0.85, label="All tracks")
    b_mu = ax.bar(x, r_mu, width=w, color=cms_blue, label="Tracker Muons")
    if has_truth:
        r_tr = 100.0 * pv[y_truth].mean(axis=0)
        b_tr = ax.bar(x + w, r_tr, width=w, color=cms_red, label="Truth Muons")
    else:
        b_tr = None
    # Annotate very small Barrel bars so 1-3% values are clearly readable
    for s in range(N_BARREL):
        if r_all[s] < 8.0:
            ax.text(x[s] - w, r_all[s] + 1.2, f"{r_all[s]:.1f}", ha="center", va="bottom", fontsize=10, color="0.35")
        if r_mu[s] < 8.0:
            ax.text(x[s], r_mu[s] + 1.2, f"{r_mu[s]:.1f}", ha="center", va="bottom", fontsize=10, color=cms_blue)
    ax.axvline(N_BARREL - 0.5, color="0.45", ls="--", lw=1.4)
    ax.text(1.5, 64.0, "Barrel (DT)", ha="center", va="bottom", fontsize=16, color="0.35")
    ax.text(6.5, 105.0, "Endcap (GEM / CSC)", ha="center", va="bottom", fontsize=16, color="0.35")
    ax.set_xticks(x)
    ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 128)
    ax.set_ylabel("Reachable Fraction (prop_valid = 1) [%]")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=16, title=title, title_fontsize=17)
    _finish(ax, out_dir / "reach_by_station.png")

    # 2. bending_dphi.png (charge-signed q * dphi = q * (phi_surf - phi_mom) across 3 pT bins)
    fig, ax = new_figure("single")
    bins_p = np.linspace(-1.35, 0.35, 86)
    ymax = 1e-2
    pt_slices = (
        (pv & (pt < 5.0)[:, None], r"$p_T < 5$ GeV", cms_orange),
        (pv & ((pt >= 5.0) & (pt < 20.0))[:, None], r"$5 \leq p_T < 20$ GeV", cms_blue),
        (pv & (pt >= 20.0)[:, None], r"$p_T \geq 20$ GeV", cms_green),
    )
    for mask_p, lbl, col in pt_slices:
        if np.any(mask_p):
            h, _ = np.histogram(q_dphi[mask_p], bins=bins_p, range=(-1.35, 0.35), density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_p, color=col, lw=2.5, label=lbl)
    ax.axvline(0.0, color="0.5", ls=":", lw=1.2)
    ax.set_yscale("log")
    ax.set_xlim(-1.35, 0.35)
    ax.set_ylim(ymax * 1e-4, ymax * 35.0)
    ax.set_xlabel(r"Charge-Signed Bending $q\cdot\Delta\phi = q(\phi_{\mathrm{surf}} - \phi_{\mathrm{mom}})$ [rad]")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=16, title=title, title_fontsize=17)
    _finish(ax, out_dir / "bending_dphi.png")

    # 3a. barrel_z.png (All reachable vs Truth Muons, smooth 3k-event stats)
    if np.any(vb):
        fig, ax = new_figure("single")
        bins_z = np.linspace(-750, 750, 61)
        h_all, _ = np.histogram(z_hit[:, :N_BARREL][vb], bins=bins_z, density=True)
        ymax = float(h_all.max())
        ax.stairs(h_all, bins_z, fill=True, color=cms_blue, alpha=0.22, edgecolor=cms_blue, lw=2.2, label="All reachable tracks")
        if has_truth and np.any(vb[y_truth]):
            h_tr, _ = np.histogram(z_hit[y_truth, :N_BARREL][vb[y_truth]], bins=bins_z, density=True)
            ymax = max(ymax, float(h_tr.max()))
            ax.stairs(h_tr, bins_z, color=cms_red, lw=2.5, label="Truth Muons")
        ax.set_xlim(-750, 750)
        ax.set_ylim(0, ymax * 1.42)
        ax.set_xlabel("Propagated Barrel z (MB1–MB4) [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=16, title=title, title_fontsize=17)
        _finish(ax, out_dir / "barrel_z.png")

    # 3b. endcap_r.png (Full 0..700 cm disk span: All reachable PU vs Truth Muons)
    if np.any(ve):
        fig, ax = new_figure("single")
        bins_r = np.linspace(0, 700, 71)
        h_all, _ = np.histogram(r_hit[:, N_BARREL:][ve], bins=bins_r, density=True)
        ymax = float(h_all.max())
        ax.stairs(h_all, bins_r, fill=True, color=cms_green, alpha=0.22, edgecolor=cms_green, lw=2.2, label="All reachable tracks")
        if has_truth and np.any(ve[y_truth]):
            h_tr, _ = np.histogram(r_hit[y_truth, N_BARREL:][ve[y_truth]], bins=bins_r, density=True)
            ymax = max(ymax, float(h_tr.max()))
            ax.stairs(h_tr, bins_r, color=cms_red, lw=2.5, label="Truth Muons")
        ax.set_xlim(0, 700)
        ax.set_ylim(0, ymax * 1.40)
        ax.set_xlabel("Propagated Endcap r (ME0–ME4) [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=16, title=title, title_fontsize=17)
        _finish(ax, out_dir / "endcap_r.png")

    # 4a & 4b. Split barrel_direction.png & endcap_direction.png (matches Split 2-Head!)
    bins_u = np.linspace(-1.0, 1.0, 81)
    for region, sl, vmask, fname, xlabel in (
        ("Barrel (MB1–MB4)", slice(0, N_BARREL), vb, "barrel_direction.png", "Barrel Cylindrical Direction Component"),
        ("Endcap (ME0–ME4)", slice(N_BARREL, N_SURFACES), ve, "endcap_direction.png", "Endcap Cylindrical Direction Component"),
    ):
        if not np.any(vmask):
            continue
        fig, ax = new_figure("single")
        ymax = 1e-2
        for arr_u, lbl, col in (
            (d_r[:, sl][vmask], r"$\mathrm{dir}_r$ (radial)", cms_blue),
            (d_phi[:, sl][vmask], r"$\mathrm{dir}_\phi$ (azimuthal)", cms_orange),
            (d_z[:, sl][vmask], r"$\mathrm{dir}_z$ (longitudinal)", cms_green),
        ):
            h, _ = np.histogram(arr_u, bins=bins_u, density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_u, color=col, lw=2.5, label=lbl)
        ax.set_yscale("log")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(ymax * 1e-4, ymax * 45.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left" if sl.start == 0 else "upper center", frameon=False, fontsize=16, title=f"{title}\n{region}", title_fontsize=16)
        _finish(ax, out_dir / fname)

    # 5. uncertainty_err.png (Fraction per log-bin so visual area = true probability, zero holes!)
    fig, ax = new_figure("single")
    bins_err = np.logspace(-0.7, 2.2, 59)  # 0.2 .. 158 cm
    ymax = 1e-3
    for vals, lbl, col, ls in (
        (err_phi[:, :N_BARREL][vb] if np.any(vb) else np.empty(0), r"Barrel $\mathrm{err}_\phi$", cms_blue, "-"),
        (err_z[:, :N_BARREL][vb] if np.any(vb) else np.empty(0), r"Barrel $\mathrm{err}_z$", cms_blue, "--"),
        (err_phi[:, N_BARREL:][ve] if np.any(ve) else np.empty(0), r"Endcap $\mathrm{err}_\phi$", cms_green, "-"),
        (err_r[:, N_BARREL:][ve] if np.any(ve) else np.empty(0), r"Endcap $\mathrm{err}_r$", cms_green, "--"),
    ):
        if len(vals):
            h, _ = np.histogram(vals, bins=bins_err)
            frac = h.astype(np.float64) / max(len(vals), 1)
            ymax = max(ymax, float(frac.max()))
            ax.stairs(frac, bins_err, color=col, lw=2.4, ls=ls, label=f"{lbl} (med={np.median(vals):.1f} cm)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(bins_err[0], bins_err[-1])
    ax.set_ylim(max(ymax * 1e-4, 1e-5), ymax * 25.0)
    ax.set_xlabel("Propagated Position Uncertainty [cm]")
    ax.set_ylabel("Fraction per log-bin")
    ax.grid(True, which="both", alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=14, title=title, title_fontsize=16)
    _finish(ax, out_dir / "uncertainty_err.png")

    # 6. oracle_seg_distance.png (500-event smooth curve, Background vs Tracker Muons vs Truth Muons)
    if min_d2d_mu and min_d2d_bg:
        d_mu = np.concatenate(min_d2d_mu)
        d_bg = np.concatenate(min_d2d_bg)
        fig, ax = new_figure("single")
        bins_d = np.linspace(0.0, 100.0, 51)
        h_bg, _ = np.histogram(d_bg, bins=bins_d, range=(0.0, 100.0), density=True)
        h_mu, _ = np.histogram(d_mu, bins=bins_d, range=(0.0, 100.0), density=True)
        ymax = max(float(h_bg.max()), float(h_mu.max()), 1e-2)
        ax.stairs(h_bg, bins_d, fill=True, color=cms_gray, alpha=0.28, edgecolor="0.45", lw=1.5,
                  label=f"Background (median = {np.median(d_bg):.1f} cm)")
        ax.stairs(h_mu, bins_d, color=cms_red, lw=2.5,
                  label=f"Tracker Muons (median = {np.median(d_mu):.1f} cm)")
        if min_d2d_truth:
            d_tr = np.concatenate(min_d2d_truth)
            h_tr, _ = np.histogram(d_tr, bins=bins_d, range=(0.0, 100.0), density=True)
            ymax = max(ymax, float(h_tr.max()))
            ax.stairs(h_tr, bins_d, color=cms_blue, lw=2.3, ls="--",
                      label=f"Truth Muons (median = {np.median(d_tr):.1f} cm)")
        ax.set_yscale("log")
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(ymax * 1e-4, ymax * 40.0)
        ax.set_xlabel(r"Min Track–Segment Distance $\min\, d_{2\mathrm{D}}$ [cm]")
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=15, title=title, title_fontsize=17)
        _finish(ax, out_dir / "oracle_seg_distance.png")

    print(f"Saved CMS-style propagator target plots ({n_ev} evts, {n_ev_seg} seg evts) -> {out_dir}")
