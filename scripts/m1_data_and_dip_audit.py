import os
import re
import gzip
import glob
import json
import time
import inspect
from collections import defaultdict
import numpy as np
import pandas as pd
import diptest

RADAR_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + '/data_external/radar'
PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + ''
ROOT_OUT = os.path.join(PREP_DIR, "results_step3_falsification")
DATA_M1 = os.path.join(ROOT_OUT, "data_m1")
LOGS_M1 = os.path.join(ROOT_OUT, "m1_logs")
os.makedirs(DATA_M1, exist_ok=True)
os.makedirs(LOGS_M1, exist_ok=True)

LINK_RE = re.compile(r"R3[A-Z]?-0*(I24|I40)-(\d+(?:\.\d+)?)([EW])\b", re.IGNORECASE)
EXCLUDE_KW = ("ramp", "hov", "collect", "cd ", "exit", "ent", "loop")

# Inspect official diptest signature
DIP_SIG = inspect.signature(diptest.diptest)
HAS_BOOT_KWARG = "boot_pval" in DIP_SIG.parameters


def official_dip_test(x, n_boot=2000, seed=42):
    """Official diptest package wrapper with n_boot >= 2000."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20 or np.std(x) < 1e-6:
        return 0.0, 1.0, n
    if HAS_BOOT_KWARG:
        dip_val, pval = diptest.diptest(x, boot_pval=True, n_boot=n_boot)
        return float(dip_val), float(pval), n
    # Otherwise use official diptest.dipstat + 2000 uniform null bootstrap
    dip_obs = float(diptest.dipstat(x))
    rng = np.random.default_rng(seed)
    m = min(n, 5000)
    ge = 0
    for _ in range(n_boot):
        if float(diptest.dipstat(rng.random(m))) >= dip_obs:
            ge += 1
    pval = float((ge + 1) / (n_boot + 1))
    return dip_obs, pval, n


def valley_depth_30_45(x):
    """Compute 30-45 mph valley share and valley-to-peak density ratio (lower = deeper valley)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return {"valley_share": np.nan, "valley_to_peak_ratio": np.nan}
    hist, edges = np.histogram(x, bins=np.arange(0, 86, 2.5), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    low_pk = hist[(centers >= 5.0) & (centers < 30.0)].max() if np.any((centers >= 5.0) & (centers < 30.0)) else 0.0
    val_min = hist[(centers >= 30.0) & (centers <= 45.0)].min() if np.any((centers >= 30.0) & (centers <= 45.0)) else 0.0
    high_pk = hist[(centers > 45.0) & (centers <= 80.0)].max() if np.any((centers > 45.0) & (centers <= 80.0)) else 0.0
    geom_pk = np.sqrt(max(low_pk, 1e-9) * max(high_pk, 1e-9))
    ratio = float(val_min / geom_pk) if geom_pk > 1e-6 else np.nan
    return {
        "valley_share_30_45": float(np.mean((x >= 30.0) & (x <= 45.0))),
        "valley_min_density": float(val_min),
        "low_peak_density": float(low_pk),
        "high_peak_density": float(high_pk),
        "valley_to_peak_ratio": ratio,
    }


def aggregate_tennessee_1min():
    """Aggregate 7 days of R3 radar files into 1-minute matrices (zero offline pre-imputation)."""
    files = sorted(glob.glob(os.path.join(RADAR_DIR, "*", "R3*.dat.gz")))
    dates = [os.path.basename(os.path.dirname(f)) for f in files]
    T = len(files) * 1440  # 10,080 1-min bins
    # Check if already aggregated
    expected = [os.path.join(DATA_M1, f"tennessee_r3_{c}_1min.npz") for c in ["I24_E", "I24_W", "I40_E", "I40_W"]]
    if all(os.path.exists(p) for p in expected):
        print("1-min Tennessee Radar matrices already exist in data_m1/, reusing.")
        return dates

    print(f"Aggregating {len(files)} days of Tennessee Radar R3 to 1-min resolution (T={T})...")
    station_acc = {}
    for d_idx, fpath in enumerate(files):
        dt0 = time.time()
        day_base = d_idx * 1440
        with gzip.open(fpath, "rt", encoding="utf-8", errors="replace") as fh:
            fh.readline()
            for line in fh:
                parts = line.split(",")
                if len(parts) < 10:
                    continue
                ln = parts[4].strip()
                ln_low = ln.lower()
                if any(kw in ln_low for kw in EXCLUDE_KW):
                    continue
                m = LINK_RE.search(ln)
                if not m:
                    continue
                corr = f"{m.group(1).upper()}_{m.group(3).upper()}"
                mp = float(m.group(2))
                ts = parts[0].strip()
                if len(ts) < 5:
                    continue
                try:
                    t_idx = day_base + int(ts[0:2]) * 60 + int(ts[3:5])
                except ValueError:
                    continue
                if t_idx < 0 or t_idx >= T:
                    continue
                key = (corr, mp)
                arr = station_acc.get(key)
                if arr is None:
                    arr = np.zeros((T, 7), dtype=np.float32)
                    station_acc[key] = arr

                vol = 0.0
                vs = parts[8].strip()
                if vs and vs != "-":
                    try:
                        vol = float(vs)
                        if vol >= 0:
                            arr[t_idx, 4] += vol
                    except ValueError:
                        vol = 0.0
                os_s = parts[9].strip()
                if os_s and os_s != "-":
                    try:
                        occ = float(os_s)
                        if 0 <= occ <= 100:
                            arr[t_idx, 5] += occ
                            arr[t_idx, 6] += 1.0
                    except ValueError:
                        pass
                sp_s = parts[7].strip()
                if sp_s and sp_s != "-":
                    try:
                        sp = float(sp_s)
                        if 0.0 <= sp <= 120.0:
                            arr[t_idx, 2] += sp
                            arr[t_idx, 3] += 1.0
                            if vol > 0:
                                arr[t_idx, 0] += sp * vol
                                arr[t_idx, 1] += vol
                    except ValueError:
                        pass
        print(f"  [1-min] Parsed {dates[d_idx]} in {time.time()-dt0:.1f}s")

    time_index = pd.date_range(start=f"{dates[0]} 00:00:00", periods=T, freq="1min")
    corridors = defaultdict(list)
    for (corr, mp), arr in station_acc.items():
        corridors[corr].append((mp, arr))

    for corr, items in sorted(corridors.items()):
        items = sorted(items, key=lambda x: x[0])
        mps = np.array([x[0] for x in items], dtype=np.float64)
        N = len(items)
        sp_m = np.full((T, N), np.nan, dtype=np.float32)
        vol_m = np.full((T, N), np.nan, dtype=np.float32)
        occ_m = np.full((T, N), np.nan, dtype=np.float32)
        msk_m = np.zeros((T, N), dtype=np.uint8)
        for j, (mp, arr) in enumerate(items):
            hs = arr[:, 3] > 0
            hw = arr[:, 1] > 0
            sp = np.full(T, np.nan, dtype=np.float32)
            sp[hs] = arr[hs, 2] / arr[hs, 3]
            sp[hw] = arr[hw, 0] / arr[hw, 1]
            sp_m[:, j] = sp
            msk_m[:, j] = hs.astype(np.uint8)
            vol_m[hs, j] = arr[hs, 4]
            ho = arr[:, 6] > 0
            occ_m[ho, j] = arr[ho, 5] / arr[ho, 6]
        keep = msk_m.mean(axis=0) >= 0.20
        out_p = os.path.join(DATA_M1, f"tennessee_r3_{corr}_1min.npz")
        np.savez_compressed(
            out_p,
            timestamps=time_index.astype(str).to_numpy(),
            mileposts=mps[keep],
            speed=sp_m[:, keep],
            volume=vol_m[:, keep],
            occupancy=occ_m[:, keep],
            health_mask=msk_m[:, keep],
        )
        print(f"  Saved 1-min {corr}: shape={sp_m[:, keep].shape}, valid={msk_m[:, keep].mean()*100:.2f}%")
    return dates


def detect_1min_shockwaves(speed, mps, is_east):
    """Detect real backward-propagating shockwaves at 1-min resolution along directed mileposts."""
    T, N = speed.shape
    events = []
    for j in range(N - 1):
        dx_km = (mps[j + 1] - mps[j]) * 1.60934
        if dx_km < 0.2 or dx_km > 3.0:
            continue
        v_down = speed[:, j + 1] if is_east else speed[:, j]
        v_up = speed[:, j] if is_east else speed[:, j + 1]
        last_t = -999
        for t in range(3, T - 20):
            if t - last_t < 60:  # 60-min refractory per pair
                continue
            if not (np.isfinite(v_down[t - 2]) and np.isfinite(v_down[t]) and np.isfinite(v_up[t])):
                continue
            if v_down[t - 2] >= 55.0 and v_down[t] <= 40.0 and (v_down[t - 2] - v_down[t]) >= 15.0 and v_up[t] >= 55.0:
                for lag in range(1, 16):  # 1..15 min
                    if np.isfinite(v_up[t + lag]) and v_up[t + lag] <= 40.0 and (v_up[t] - v_up[t + lag]) >= 15.0:
                        w_kmh = dx_km / (lag / 60.0)
                        if 5.0 <= w_kmh <= 35.0:
                            events.append({"t": int(t), "dx_km": float(dx_km), "lag_min": int(lag), "w_kmh": float(w_kmh)})
                            last_t = t
                        break
    events_s = sorted(events, key=lambda e: e["t"])
    episodes = []
    for ev in events_s:
        if not episodes or (ev["t"] - episodes[-1]["last_t"]) >= 60:
            episodes.append({"start_t": ev["t"], "last_t": ev["t"], "cnt": 1})
        else:
            episodes[-1]["last_t"] = ev["t"]
            episodes[-1]["cnt"] += 1
    ws = [e["w_kmh"] for e in events]
    lags = [e["lag_min"] for e in events]
    return {
        "pair_events_1min": len(events),
        "independent_episodes_60min": len(episodes),
        "median_wave_speed_kmh": float(np.median(ws)) if ws else None,
        "iqr_wave_speed_kmh": [float(np.percentile(ws, 25)), float(np.percentile(ws, 75))] if ws else [],
        "median_lag_min": float(np.median(lags)) if lags else None,
    }


def station_wise_dip_audit(speed, horizons_steps, step_min, n_boot=2000):
    """Run official diptest station-by-station on ex-ante conditional future speed v_{t+h} | v_t in [25, 55]."""
    T, N = speed.shape
    out = {}
    for h in horizons_steps:
        v_now = speed[:-h, :]
        v_fut = speed[h:, :]
        # Pooled conditional check
        pooled_m = np.isfinite(v_now) & np.isfinite(v_fut) & (v_now >= 25.0) & (v_now <= 55.0)
        y_pool = v_fut[pooled_m]
        if len(y_pool) > 20000:
            rng = np.random.default_rng(42 + h)
            y_pool_sub = rng.choice(y_pool, size=20000, replace=False)
        else:
            y_pool_sub = y_pool
        p_dip, p_pval, _ = official_dip_test(y_pool_sub, n_boot=n_boot, seed=42 + h)
        v_depth = valley_depth_30_45(y_pool)

        # Station-wise check (all stations with >= 30 conditional transition samples)
        tested = 0
        sig_05 = 0
        sig_01 = 0
        dips = []
        val_ratios = []
        for j in range(N):
            mj = np.isfinite(v_now[:, j]) & np.isfinite(v_fut[:, j]) & (v_now[:, j] >= 25.0) & (v_now[:, j] <= 55.0)
            yj = v_fut[mj, j]
            if len(yj) < 30:
                continue
            tested += 1
            dj, pj, _ = official_dip_test(yj, n_boot=n_boot, seed=100 + j)
            dips.append(dj)
            if pj < 0.05:
                sig_05 += 1
            if pj < 0.01:
                sig_01 += 1
            vr = valley_depth_30_45(yj).get("valley_to_peak_ratio", np.nan)
            if np.isfinite(vr):
                val_ratios.append(vr)

        out[f"h{h}_{h*step_min}min"] = {
            "pooled_n": int(len(y_pool)),
            "pooled_dip": round(p_dip, 5),
            "pooled_pval": round(p_pval, 5),
            "pooled_valley": v_depth,
            "stations_tested_ge30": int(tested),
            "stations_total": int(N),
            "station_sig_p05_count": int(sig_05),
            "station_sig_p05_ratio": round(sig_05 / max(1, tested), 4),
            "station_sig_p01_count": int(sig_01),
            "station_sig_p01_ratio": round(sig_01 / max(1, tested), 4),
            "station_median_dip": round(float(np.median(dips)), 5) if dips else None,
            "station_median_valley_to_peak_ratio": round(float(np.median(val_ratios)), 4) if val_ratios else None,
        }
    return out


def main():
    t0 = time.time()
    print(f"Official diptest signature: {DIP_SIG} (boot_pval kwarg: {HAS_BOOT_KWARG})")
    aggregate_tennessee_1min()

    report = {
        "official_diptest_used": True,
        "n_boot": 2000,
        "physical_field_audit": [],
        "tennessee_1min_shockwaves": {},
        "station_wise_bimodality": {},
    }

    # 1. Audit Tennessee 1-min shockwaves & physical fields
    for corr in ["I24_E", "I24_W", "I40_E", "I40_W"]:
        p1 = os.path.join(DATA_M1, f"tennessee_r3_{corr}_1min.npz")
        d1 = np.load(p1, allow_pickle=True)
        sp1 = d1["speed"].astype(np.float32)
        mps1 = d1["mileposts"].astype(np.float64)
        sw1 = detect_1min_shockwaves(sp1, mps1, is_east=corr.endswith("_E"))
        report["tennessee_1min_shockwaves"][corr] = sw1
        print(f"[1-min Shockwave {corr}] pairs={sw1['pair_events_1min']}, episodes={sw1['independent_episodes_60min']}, median_w={sw1['median_wave_speed_kmh']} km/h, iqr={sw1['iqr_wave_speed_kmh']}")

    # 2. Station-wise official diptest on Tennessee 5-min (I24_W, I24_E) + 1-min (I24_W) + METR-LA + PEMS-BAY
    datasets_to_audit = [
        ("Tennessee_I24_W_5min", os.path.join(PREP_DIR, "data_processed", "tennessee_r3_I24_W_5min.npz"), "npz", 5, [3, 6, 12], True, "v, q, o + milepost + direction (Full LWR Corridor)"),
        ("Tennessee_I24_E_5min", os.path.join(PREP_DIR, "data_processed", "tennessee_r3_I24_E_5min.npz"), "npz", 5, [3, 6, 12], True, "v, q, o + milepost + direction (Full LWR Corridor)"),
        ("Tennessee_I24_W_1min", os.path.join(DATA_M1, "tennessee_r3_I24_W_1min.npz"), "npz", 1, [15, 30, 60], True, "v, q, o + milepost + direction (Full LWR Corridor, 1-min)"),
        ("METR-LA_5min", os.path.join(PREP_DIR, "data_external", "METR_LA_PEMS_BAY", "METR-LA.csv"), "csv", 5, [3, 6, 12], False, "v ONLY + graph adjacency (Empirical Propagation Benchmark; NO q/o)"),
        ("PEMS-BAY_5min", os.path.join(PREP_DIR, "data_external", "METR_LA_PEMS_BAY", "PEMS-BAY.csv"), "csv", 5, [3, 6, 12], False, "v ONLY + graph adjacency (Empirical Propagation Benchmark; NO q/o)"),
    ]

    for name, path, kind, step_min, horizons, full_lwr, fields_desc in datasets_to_audit:
        dt = time.time()
        if kind == "npz":
            d = np.load(path, allow_pickle=True)
            sp = d["speed"].astype(np.float32)
            msk = (d["health_mask"] > 0) & np.isfinite(sp)
            sp = np.where(msk, sp, np.nan)
        else:
            df = pd.read_csv(path, index_col=0)
            # Use last 8064 steps (28 days) consistent with C04/M2
            if len(df) > 8064:
                df = df.iloc[-8064:]
            sp = df.to_numpy(dtype=np.float32)
            msk = np.isfinite(sp) & (sp > 0.0)
            sp = np.where(msk, sp, np.nan)

        valid_ratio = float(msk.mean())
        report["physical_field_audit"].append({
            "dataset": name,
            "shape_T_N": [int(sp.shape[0]), int(sp.shape[1])],
            "step_min": step_min,
            "valid_ratio": round(valid_ratio, 4),
            "missing_ratio": round(1.0 - valid_ratio, 4),
            "full_lwr_capable": full_lwr,
            "fields": fields_desc,
        })

        res_dip = station_wise_dip_audit(sp, horizons, step_min, n_boot=2000)
        report["station_wise_bimodality"][name] = res_dip
        h_last = f"h{horizons[-1]}_{horizons[-1]*step_min}min"
        r60 = res_dip[h_last]
        print(
            f"[Dip {name}] tested={r60['stations_tested_ge30']}/{r60['stations_total']} stations | "
            f"p<0.05: {r60['station_sig_p05_ratio']*100:.1f}% | p<0.01: {r60['station_sig_p01_ratio']*100:.1f}% | "
            f"valley_share={r60['pooled_valley']['valley_share_30_45']*100:.1f}% | "
            f"valley/peak={r60['pooled_valley']['valley_to_peak_ratio']:.3f} ({time.time()-dt:.1f}s)"
        )

    out_json = os.path.join(LOGS_M1, "m1_data_and_dip_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved M1-1 audit to: {out_json} (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
