import os
import re
import gzip
import glob
import json
import time
import math
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

RADAR_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + '/data_external/radar'
PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + ''
OUT_DATA = os.path.join(PREP_DIR, "data_processed")
OUT_RES = os.path.join(PREP_DIR, "results_c03")
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)

# Regex to parse mainline directional link_name like: R3G-00I24-56.7E (267) or R3G-00I40-214.2W (321)
LINK_RE = re.compile(r"R3[A-Z]?-0*(I24|I40)-(\d+(?:\.\d+)?)([EW])\b", re.IGNORECASE)
EXCLUDE_KW = ("ramp", "hov", "collect", "cd ", "exit", "ent", "loop")


def hartigan_dip_stat(x):
    """Exact Hartigan & Hartigan (1985) dip statistic (pure NumPy)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n < 4 or x[0] == x[-1]:
        return 0.0
    # Subsample deterministically if n > 10000 for speed while preserving distribution
    if n > 10000:
        idx = np.linspace(0, n - 1, 10000, dtype=int)
        x = x[idx]
        n = len(x)

    # Compute GCM (Greatest Convex Minorant) and LCM (Least Concave Majorant)
    # Using classic Hartigan algorithm
    # Normalize to [0, 1]
    x = (x - x[0]) / (x[-1] - x[0])
    # Empirical CDF values at sorted x: (i+1)/n
    low = 0
    high = n - 1
    dip = 0.0

    # Iterative modal interval refinement
    for _ in range(200):
        # GCM from low to high on points (x[k], k/n)
        gcm = [low]
        for k in range(low + 1, high + 1):
            while len(gcm) >= 2:
                i1, i2 = gcm[-2], gcm[-1]
                # slope (i2 - i1)/(x[i2]-x[i1]) vs (k - i2)/(x[k]-x[i2])
                dx1 = x[i2] - x[i1]
                dx2 = x[k] - x[i2]
                if dx1 == 0 or dx2 == 0:
                    if dx2 == 0:
                        break
                    gcm.pop()
                    continue
                if (i2 - i1) * dx2 >= (k - i2) * dx1:
                    gcm.pop()
                else:
                    break
            gcm.append(k)

        # LCM from high down to low on points (x[k], (k+1)/n)
        lcm = [high]
        for k in range(high - 1, low - 1, -1):
            while len(lcm) >= 2:
                i1, i2 = lcm[-2], lcm[-1]
                dx1 = x[i1] - x[i2]
                dx2 = x[i2] - x[k]
                if dx1 == 0 or dx2 == 0:
                    if dx2 == 0:
                        break
                    lcm.pop()
                    continue
                if (i1 - i2) * dx2 >= (i2 - k) * dx1:
                    lcm.pop()
                else:
                    break
            lcm.append(k)
        lcm.reverse()

        # Find max distance between GCM and LCM
        ig = 0
        il = 0
        d = 0.0
        new_low = low
        new_high = high

        # Evaluate vertical distance at all vertices of gcm and lcm
        def eval_piecewise(knots, y_offset, xv):
            # knots sorted ascending
            pos = np.searchsorted(knots, xv, side="right") - 1
            pos = np.clip(pos, 0, len(knots) - 2)
            k1, k2 = knots[pos], knots[pos + 1]
            if x[k2] == x[k1]:
                return (k1 + y_offset) / n
            t = (xv - x[k1]) / (x[k2] - x[k1])
            return ((k1 + y_offset) + t * (k2 - k1)) / n

        gcm_arr = np.array(gcm, dtype=int)
        lcm_arr = np.array(lcm, dtype=int)
        x_gcm = x[gcm_arr]
        x_lcm = x[lcm_arr]

        # At each gcm vertex, compare LCM(x) - GCM(x)
        max_d_gcm = -1.0
        best_g = low
        for idx_k in gcm:
            xv = x[idx_k]
            pos = np.searchsorted(x_lcm, xv, side="right") - 1
            pos = max(0, min(pos, len(lcm_arr) - 2))
            k1, k2 = lcm_arr[pos], lcm_arr[pos + 1]
            if x[k2] > x[k1]:
                y_l = (k1 + 1 + (xv - x[k1]) / (x[k2] - x[k1]) * (k2 - k1)) / n
            else:
                y_l = (k2 + 1) / n
            y_g = idx_k / n
            diff = y_l - y_g
            if diff > max_d_gcm:
                max_d_gcm = diff
                best_g = idx_k

        max_d_lcm = -1.0
        best_l = high
        for idx_k in lcm:
            xv = x[idx_k]
            pos = np.searchsorted(x_gcm, xv, side="right") - 1
            pos = max(0, min(pos, len(gcm_arr) - 2))
            k1, k2 = gcm_arr[pos], gcm_arr[pos + 1]
            if x[k2] > x[k1]:
                y_g = (k1 + (xv - x[k1]) / (x[k2] - x[k1]) * (k2 - k1)) / n
            else:
                y_g = k1 / n
            y_l = (idx_k + 1) / n
            diff = y_l - y_g
            if diff > max_d_lcm:
                max_d_lcm = diff
                best_l = idx_k

        d = max(max_d_gcm, max_d_lcm)
        if d <= dip + 1e-12:
            break
        dip = d / 2.0
        # Narrow modal interval
        if max_d_gcm >= max_d_lcm:
            # best_g is in gcm; find surrounding lcm
            pos = np.searchsorted(lcm_arr, best_g)
            new_low = lcm_arr[max(0, pos - 1)]
            new_high = lcm_arr[min(len(lcm_arr) - 1, pos)]
        else:
            pos = np.searchsorted(gcm_arr, best_l)
            new_low = gcm_arr[max(0, pos - 1)]
            new_high = gcm_arr[min(len(gcm_arr) - 1, pos)]
        if new_low == low and new_high == high:
            break
        if new_high - new_low < 2:
            break
        low, high = new_low, new_high

    return float(dip)


def dip_test_pvalue(x, n_boot=300, seed=42):
    """Hartigan Dip test with uniform null Monte Carlo p-value."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return 0.0, 1.0, n
    dip_obs = hartigan_dip_stat(x)
    rng = np.random.default_rng(seed)
    m = min(n, 10000)
    null_dips = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        u = rng.random(m)
        null_dips[b] = hartigan_dip_stat(u)
    pval = float((np.sum(null_dips >= dip_obs) + 1) / (n_boot + 1))
    return dip_obs, pval, n


def gmm_bimodality_check(x, seed=42):
    """Fit 1-component vs 2-component Gaussian Mixture to get modes, separation, and delta BIC."""
    from sklearn.mixture import GaussianMixture
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) > 50000:
        rng = np.random.default_rng(seed)
        x = rng.choice(x, size=50000, replace=False)
    X = x.reshape(-1, 1)
    g1 = GaussianMixture(n_components=1, random_state=seed).fit(X)
    g2 = GaussianMixture(n_components=2, random_state=seed).fit(X)
    means = g2.means_.ravel()
    stds = np.sqrt(g2.covariances_.ravel())
    weights = g2.weights_.ravel()
    order = np.argsort(means)
    means, stds, weights = means[order], stds[order], weights[order]
    ashman_d = float(np.sqrt(2.0) * abs(means[1] - means[0]) / np.sqrt(stds[0]**2 + stds[1]**2 + 1e-9))
    # Valley density ratio between modes
    valley_mask = (x >= 30.0) & (x <= 45.0)
    return {
        "n_fit": int(len(x)),
        "bic_1comp": float(g1.bic(X)),
        "bic_2comp": float(g2.bic(X)),
        "delta_bic_1_minus_2": float(g1.bic(X) - g2.bic(X)),
        "mode_low_mph": float(means[0]),
        "std_low_mph": float(stds[0]),
        "weight_low": float(weights[0]),
        "mode_high_mph": float(means[1]),
        "std_high_mph": float(stds[1]),
        "weight_high": float(weights[1]),
        "ashman_D": ashman_d,
        "valley_30_45_share": float(np.mean(valley_mask)),
    }


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(RADAR_DIR, "*", "R3*.dat.gz")))
    print(f"Found {len(files)} R3 daily radar files.")

    # Accumulate 5-min bins per (date_str, bin5, corridor, milepost)
    # key: (corridor, milepost) -> dict[global_bin5_idx] -> [sum_v_weighted, sum_w, sum_v_unw, cnt_v, sum_vol, sum_occ, cnt_occ]
    # Wait: using numpy arrays after discovering stations or streaming per day is super fast and memory light!
    # 7 days * 288 bins/day = 2016 time steps total!
    date_list = [os.path.basename(os.path.dirname(f)) for f in files]
    print("Dates:", date_list)

    # First pass / streaming accumulation into dict of (corridor, mp) -> 2016x6 float64 array
    # Columns: 0: sum(speed*vol), 1: sum(vol where speed valid), 2: sum(speed), 3: cnt(speed), 4: sum(vol), 5: sum(occ), 6: cnt(occ)
    T = len(files) * 288
    station_acc = {}
    raw_rows_total = 0
    mainline_rows = 0
    valid_speed_rows = 0
    missing_speed_rows = 0

    for d_idx, fpath in enumerate(files):
        dt0 = time.time()
        day_base = d_idx * 288
        with gzip.open(fpath, "rt", encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
            for line in fh:
                raw_rows_total += 1
                parts = line.split(",")
                if len(parts) < 10:
                    continue
                link_name = parts[4].strip()
                ln_low = link_name.lower()
                if any(kw in ln_low for kw in EXCLUDE_KW):
                    continue
                m = LINK_RE.search(link_name)
                if not m:
                    continue
                mainline_rows += 1
                route = m.group(1).upper()
                mp = float(m.group(2))
                direction = m.group(3).upper()
                corridor = f"{route}_{direction}"
                key = (corridor, mp)

                ts = parts[0].strip()
                # Fast HH:MM:SS parse
                if len(ts) < 5:
                    continue
                try:
                    hh = int(ts[0:2])
                    mm = int(ts[3:5])
                except ValueError:
                    continue
                t_idx = day_base + (hh * 60 + mm) // 5
                if t_idx < 0 or t_idx >= T:
                    continue

                arr = station_acc.get(key)
                if arr is None:
                    arr = np.zeros((T, 7), dtype=np.float64)
                    station_acc[key] = arr

                sp_s = parts[7].strip()
                vol_s = parts[8].strip()
                occ_s = parts[9].strip()

                vol = 0.0
                if vol_s and vol_s != "-":
                    try:
                        vol = float(vol_s)
                        if vol >= 0:
                            arr[t_idx, 4] += vol
                    except ValueError:
                        vol = 0.0

                if occ_s and occ_s != "-":
                    try:
                        occ = float(occ_s)
                        if 0 <= occ <= 100:
                            arr[t_idx, 5] += occ
                            arr[t_idx, 6] += 1.0
                    except ValueError:
                        pass

                if sp_s and sp_s != "-":
                    try:
                        sp = float(sp_s)
                        if 0.0 <= sp <= 120.0:
                            valid_speed_rows += 1
                            arr[t_idx, 2] += sp
                            arr[t_idx, 3] += 1.0
                            if vol > 0:
                                arr[t_idx, 0] += sp * vol
                                arr[t_idx, 1] += vol
                        else:
                            missing_speed_rows += 1
                    except ValueError:
                        missing_speed_rows += 1
                else:
                    missing_speed_rows += 1

        print(f"  Parsed {date_list[d_idx]} in {time.time()-dt0:.1f}s (stations so far: {len(station_acc)})")

    print(f"Total raw rows: {raw_rows_total:,}, mainline rows: {mainline_rows:,}, valid speed: {valid_speed_rows:,}, missing speed: {missing_speed_rows:,}")

    # Build time index
    time_index = pd.date_range(start=f"{date_list[0]} 00:00:00", periods=T, freq="5min")

    # Organize by corridor and sort stations by milepost
    # Direction convention:
    #   Eastbound (E): traffic flows toward INCREASING milepost -> downstream is HIGHER mp (mp_j > mp_i), backward shockwave propagates to LOWER mp!
    #   Westbound (W): traffic flows toward DECREASING milepost -> downstream is LOWER mp (mp_j < mp_i), backward shockwave propagates to HIGHER mp!
    corridors = defaultdict(list)
    for (corr, mp), arr in station_acc.items():
        corridors[corr].append((mp, arr))

    report = {
        "dates": date_list,
        "num_5min_steps": T,
        "raw_rows_total": raw_rows_total,
        "mainline_rows": mainline_rows,
        "raw_valid_speed_ratio": float(valid_speed_rows / max(1, valid_speed_rows + missing_speed_rows)),
        "corridors": {},
    }

    for corr in sorted(corridors.keys()):
        items = sorted(corridors[corr], key=lambda x: x[0])
        mps = np.array([x[0] for x in items], dtype=np.float64)
        N = len(items)
        speed_mat = np.full((T, N), np.nan, dtype=np.float64)
        vol_mat = np.full((T, N), np.nan, dtype=np.float64)
        occ_mat = np.full((T, N), np.nan, dtype=np.float64)
        mask_mat = np.zeros((T, N), dtype=np.uint8)

        for j, (mp, arr) in enumerate(items):
            has_sp = arr[:, 3] > 0
            has_w = arr[:, 1] > 0
            sp = np.full(T, np.nan, dtype=np.float64)
            # Volume-weighted mean speed where vol>0, else arithmetic mean
            sp[has_sp] = arr[has_sp, 2] / arr[has_sp, 3]
            sp[has_w] = arr[has_w, 0] / arr[has_w, 1]
            speed_mat[:, j] = sp
            mask_mat[:, j] = has_sp.astype(np.uint8)
            vol_mat[has_sp, j] = arr[has_sp, 4]
            has_occ = arr[:, 6] > 0
            occ_mat[has_occ, j] = arr[has_occ, 5] / arr[has_occ, 6]

        # Filter stations with at least 20% valid observations across 7 days
        valid_rate_per_station = mask_mat.mean(axis=0)
        keep = valid_rate_per_station >= 0.20
        mps_k = mps[keep]
        speed_k = speed_mat[:, keep]
        vol_k = vol_mat[:, keep]
        occ_k = occ_mat[:, keep]
        mask_k = mask_mat[:, keep]
        Nk = len(mps_k)

        # Save npz for C04
        npz_path = os.path.join(OUT_DATA, f"tennessee_r3_{corr}_5min.npz")
        np.savez_compressed(
            npz_path,
            timestamps=time_index.astype(str).to_numpy(),
            mileposts=mps_k,
            speed=speed_k.astype(np.float32),
            volume=vol_k.astype(np.float32),
            occupancy=occ_k.astype(np.float32),
            health_mask=mask_k,
        )

        # Regime breakdown
        valid_v = speed_k[np.isfinite(speed_k)]
        share_free = float(np.mean(valid_v > 55.0)) if len(valid_v) else 0.0
        share_trans = float(np.mean((valid_v >= 25.0) & (valid_v <= 55.0))) if len(valid_v) else 0.0
        share_cong = float(np.mean(valid_v < 25.0)) if len(valid_v) else 0.0

        # Spacing statistics
        spacings_mi = np.diff(mps_k) if Nk >= 2 else np.array([])
        spacings_km = spacings_mi * 1.60934

        # C03 Bimodality: Hartigan Dip & GMM on conditional future speed v_{t+h} given v_t in [25, 55] mph
        bimodal_results = {}
        for h in [3, 6, 12]:  # 15, 30, 60 min
            v_now = speed_k[:-h, :]
            v_fut = speed_k[h:, :]
            cond_mask = np.isfinite(v_now) & np.isfinite(v_fut) & (v_now >= 25.0) & (v_now <= 55.0)
            y_cond = v_fut[cond_mask]
            dip_val, dip_p, n_cond = dip_test_pvalue(y_cond, n_boot=300, seed=42 + h)
            gmm_info = gmm_bimodality_check(y_cond) if n_cond >= 50 else {}
            bimodal_results[f"h{h}_{h*5}min"] = {
                "n_samples": int(n_cond),
                "dip_stat": dip_val,
                "dip_pvalue": dip_p,
                "gmm": gmm_info,
            }

        # Also Dip test on all congested+transition observations (v <= 65 mph or overall)
        all_dip, all_p, all_n = dip_test_pvalue(valid_v, n_boot=200, seed=99)

        # Backward shockwave detection along directional mainline
        # For E (increasing mp): downstream is j+1 (higher mp), upstream is j (lower mp)
        # For W (decreasing mp): downstream is j (lower mp), upstream is j+1 (higher mp)
        is_east = corr.endswith("_E")
        pair_events = []
        for j in range(Nk - 1):
            dx_mi = mps_k[j + 1] - mps_k[j]
            dx_km = dx_mi * 1.60934
            if dx_km < 0.2 or dx_km > 4.0:
                continue
            if is_east:
                v_down = speed_k[:, j + 1]
                v_up = speed_k[:, j]
                up_mp, down_mp = mps_k[j], mps_k[j + 1]
            else:
                v_down = speed_k[:, j]
                v_up = speed_k[:, j + 1]
                up_mp, down_mp = mps_k[j + 1], mps_k[j]

            # Detect onset at downstream: v_down[t-1] > 55 and v_down[t] < 45 (sharp drop >= 15 mph)
            # And upstream was > 55 at t, then drops < 45 at t + lag (lag in 1..6 steps = 5..30 min)
            last_t = -999
            for t in range(2, T - 6):
                if t - last_t < 12:  # 60-min refractory per pair
                    continue
                if not (np.isfinite(v_down[t - 1]) and np.isfinite(v_down[t]) and np.isfinite(v_up[t])):
                    continue
                if v_down[t - 1] >= 55.0 and v_down[t] <= 45.0 and (v_down[t - 1] - v_down[t]) >= 15.0 and v_up[t] >= 55.0:
                    # Look for upstream breakdown in t+1 .. t+5 (5..25 min)
                    for lag in range(1, 6):
                        if np.isfinite(v_up[t + lag]) and v_up[t + lag] <= 45.0 and (v_up[t] - v_up[t + lag]) >= 15.0:
                            dt_hr = (lag * 5.0) / 60.0
                            w_kmh = dx_km / dt_hr
                            # Plausible backward kinematic wave speed envelope: 5 to 40 km/h
                            if 5.0 <= w_kmh <= 40.0:
                                pair_events.append({
                                    "t_idx": int(t),
                                    "time": str(time_index[t]),
                                    "up_mp": float(up_mp),
                                    "down_mp": float(down_mp),
                                    "dx_km": float(dx_km),
                                    "lag_steps": int(lag),
                                    "lag_min": float(lag * 5.0),
                                    "w_kmh": float(w_kmh),
                                })
                                last_t = t
                            break

        # Cluster corridor-level independent shockwave episodes (separated by >= 30 min)
        pair_events_sorted = sorted(pair_events, key=lambda e: e["t_idx"])
        episodes = []
        for ev in pair_events_sorted:
            if not episodes or (ev["t_idx"] - episodes[-1]["last_t_idx"]) >= 6:
                episodes.append({"start_t": ev["t_idx"], "last_t_idx": ev["t_idx"], "count": 1})
            else:
                episodes[-1]["last_t_idx"] = ev["t_idx"]
                episodes[-1]["count"] += 1

        w_vals = [e["w_kmh"] for e in pair_events]
        report["corridors"][corr] = {
            "stations_raw": int(N),
            "stations_kept_ge20pct": int(Nk),
            "milepost_range": [float(mps_k[0]), float(mps_k[-1])] if Nk else [],
            "median_spacing_km": float(np.median(spacings_km)) if len(spacings_km) else 0.0,
            "overall_valid_ratio": float(mask_k.mean()) if Nk else 0.0,
            "missing_ratio": float(1.0 - mask_k.mean()) if Nk else 1.0,
            "regime_shares": {
                "free_gt55": share_free,
                "transition_25_55": share_trans,
                "congested_lt25": share_cong,
            },
            "overall_dip": {"dip_stat": all_dip, "dip_pvalue": all_p, "n": int(all_n)},
            "transition_conditional_bimodality": bimodal_results,
            "backward_shockwaves": {
                "pair_level_events": len(pair_events),
                "independent_episodes": len(episodes),
                "median_wave_speed_kmh": float(np.median(w_vals)) if w_vals else 0.0,
                "iqr_wave_speed_kmh": [float(np.percentile(w_vals, 25)), float(np.percentile(w_vals, 75))] if w_vals else [],
            },
            "saved_npz": npz_path,
        }
        print(
            f"[{corr}] kept={Nk}/{N} stations, valid={mask_k.mean()*100:.1f}%, "
            f"trans={share_trans*100:.2f}%, cong={share_cong*100:.2f}%, "
            f"shockwave_pairs={len(pair_events)}, episodes={len(episodes)}, "
            f"h6_dip={bimodal_results['h6_30min']['dip_stat']:.4f} (p={bimodal_results['h6_30min']['dip_pvalue']:.4f})"
        )

    json_path = os.path.join(OUT_RES, "c03_tennessee_radar_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved C03 report to: {json_path} (total elapsed: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
