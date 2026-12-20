from pathlib import Path
import os
import sys
import json
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = str(Path(__file__).resolve().parents[1]) + '/scripts'
sys.path.insert(0, SCRIPT_DIR)

from c04_stgnn_regime_collapse_gate import (
    PREP_DIR, DEVICE, HORIZONS, L_IN, ALPHA,
    set_seed, norm_adj, load_tennessee, load_zenodo_csv, train_and_predict
)
from c05_c07_kw_bcrc_attribution import (
    V_CRIT, fit_wave_prior, predict_wave_prior, eval_kw_bcrc_variant, eval_baselines
)

OUT_DIR = os.path.join(PREP_DIR, "results_c07_stress")
os.makedirs(OUT_DIR, exist_ok=True)


def build_lwr_corridor_matrix(mps, is_east, h_steps, reverse_space=False):
    """Build exact LWR distance-cone weight matrix for horizon h_steps (5-min bins)."""
    N = len(mps)
    dt_hr = (h_steps * 5.0) / 60.0
    # LWR backward wave envelope: |w| in [8, 25] km/h -> reach [0.4*8*dt, 1.2*25*dt]
    d_min = max(0.3, 0.4 * 8.0 * dt_hr)
    d_max = max(2.5, 1.2 * 25.0 * dt_hr)
    d_mid = 0.5 * (d_min + d_max)
    d_sig = max(0.5, 0.35 * (d_max - d_min))

    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dx_km = (mps[j] - mps[i]) * 1.60934
            # Normal downstream: +dx if eastbound, -dx if westbound
            signed_d = dx_km if is_east else -dx_km
            if reverse_space:
                signed_d = -signed_d
            if d_min <= signed_d <= d_max:
                A[i, j] = np.exp(-0.5 * ((signed_d - d_mid) / d_sig) ** 2)
    rs = A.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return A / rs


def build_multihop_graph_matrix(supports, h_steps, reverse_space=False):
    """Build K-hop directed graph diffusion matrix matching horizon h_steps."""
    A_base = supports[1] if reverse_space else supports[0]
    A_nb = A_base.copy()
    np.fill_diagonal(A_nb, 0.0)
    K = 2 if h_steps <= 3 else (4 if h_steps <= 6 else 6)
    A_acc = np.zeros_like(A_nb)
    A_pow = A_nb.copy()
    for k in range(1, K + 1):
        A_acc += (0.7 ** (k - 1)) * A_pow
        A_pow = A_pow @ A_nb
    np.fill_diagonal(A_acc, 0.0)
    rs = A_acc.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return A_acc / rs


def extract_cone_features(speed, mask, A_cone, t_indices):
    s_clean = np.where(mask > 0.5, speed, 0.0).astype(np.float32)
    m_clean = (mask > 0.5).astype(np.float32)
    has_nb = (A_cone.sum(axis=1) > 1e-6)
    N = speed.shape[1]
    feats = np.zeros((len(t_indices), N, 5), dtype=np.float32)
    for idx, t in enumerate(t_indices):
        num = s_clean[t] @ A_cone.T
        den = m_clean[t] @ A_cone.T
        down_v = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.where(m_clean[t] > 0.5, s_clean[t], 60.0))
        down_miss = np.where(has_nb, 1.0 - den, 0.0)

        t_prev = max(0, t - 1)
        num_p = s_clean[t_prev] @ A_cone.T
        den_p = m_clean[t_prev] @ A_cone.T
        down_vp = np.where(den_p > 1e-6, num_p / np.maximum(den_p, 1e-6), down_v)
        down_drop = np.maximum(0.0, down_vp - down_v)

        loc_v = np.where(m_clean[t] > 0.5, s_clean[t], 60.0)
        loc_vp = np.where(m_clean[t_prev] > 0.5, s_clean[t_prev], loc_v)
        loc_drop = np.maximum(0.0, loc_vp - loc_v)

        feats[idx, :, 0] = down_v
        feats[idx, :, 1] = down_drop
        feats[idx, :, 2] = down_miss
        feats[idx, :, 3] = loc_v
        feats[idx, :, 4] = loc_drop
    return feats


def wave_only_auc(feats_ca, y_ca, m_ca, feats_te, y_te, m_te):
    """Evaluate downstream-only (cols 0,1) congestion prediction AUC to isolate pure physical directionality."""
    from sklearn.linear_model import LogisticRegression
    vc = m_ca > 0.5
    vt = m_te > 0.5
    yc = (y_ca[vc] < V_CRIT).astype(np.int32)
    yt = (y_te[vt] < V_CRIT).astype(np.int32)
    if len(np.unique(yc)) < 2 or len(np.unique(yt)) < 2:
        return 0.5
    clf = LogisticRegression(max_iter=200)
    clf.fit(feats_ca[vc][:, :2], yc)
    prob = clf.predict_proba(feats_te[vt][:, :2])[:, 1]
    return float(roc_auc_score(yt, prob))


def main():
    set_seed(42)
    report = {"multi_horizon_counterfactual": {}, "degradation_stress_test": {}}

    # Load Tennessee I24_W mileposts too
    tenn_npz = np.load(os.path.join(PREP_DIR, "data_processed", "tennessee_r3_I24_W_5min.npz"), allow_pickle=True)
    tenn_mps = tenn_npz["mileposts"].astype(np.float64)

    datasets = [
        ("Tennessee_I24_W", lambda: load_tennessee("I24_W"), 25, True),
        ("METR-LA", lambda: load_zenodo_csv("METR-LA", max_steps=8064), 15, False),
        ("PEMS-BAY", lambda: load_zenodo_csv("PEMS-BAY", max_steps=8064), 15, False),
    ]

    for name, loader, epochs, is_tenn in datasets:
        t0 = time.time()
        print(f"\n================ [{name}] Multi-Horizon (h=3,6,12) ================")
        speed, mask, supports = loader()
        T, N = speed.shape
        max_h = max(HORIZONS)
        t_ca_start = int(T * 0.70) + max_h
        t_ca_end = int(T * 0.80)
        t_te_start = t_ca_end + max_h
        t_te_end = T

        res = train_and_predict(name, speed, mask, supports, epochs=epochs, batch_size=32)
        t_idx_ca = list(range(t_ca_start + L_IN - 1, t_ca_end - max_h))
        t_idx_te = list(range(t_te_start + L_IN - 1, t_te_end - max_h))

        ds_out = {}
        for hi, h in enumerate(HORIZONS):
            P_ca, Y_ca, M_ca = res["P_ca"][:, hi, :], res["Y_ca"][:, hi, :], res["M_ca"][:, hi, :]
            P_te, Y_te, M_te, C_te = res["P_te"][:, hi, :], res["Y_te"][:, hi, :], res["M_te"][:, hi, :], res["C_te"]

            if is_tenn:
                A_norm = build_lwr_corridor_matrix(tenn_mps, is_east=False, h_steps=h, reverse_space=False)
                A_rev = build_lwr_corridor_matrix(tenn_mps, is_east=False, h_steps=h, reverse_space=True)
            else:
                A_norm = build_multihop_graph_matrix(supports, h_steps=h, reverse_space=False)
                A_rev = build_multihop_graph_matrix(supports, h_steps=h, reverse_space=True)

            f_ca = extract_cone_features(speed, mask, A_norm, t_idx_ca)
            f_te = extract_cone_features(speed, mask, A_norm, t_idx_te)
            f_ca_rev = extract_cone_features(speed, mask, A_rev, t_idx_ca)
            f_te_rev = extract_cone_features(speed, mask, A_rev, t_idx_te)

            auc_down = wave_only_auc(f_ca, Y_ca, M_ca, f_te, Y_te, M_te)
            auc_up = wave_only_auc(f_ca_rev, Y_ca, M_ca, f_te_rev, Y_te, M_te)

            clf_n = fit_wave_prior(f_ca, Y_ca, M_ca, use_wave=True)
            pi_ca = predict_wave_prior(clf_n, f_ca, use_wave=True)
            pi_te = predict_wave_prior(clf_n, f_te, use_wave=True)

            clf_r = fit_wave_prior(f_ca_rev, Y_ca, M_ca, use_wave=True)
            pi_ca_r = predict_wave_prior(clf_r, f_ca_rev, use_wave=True)
            pi_te_r = predict_wave_prior(clf_r, f_te_rev, use_wave=True)

            base = eval_baselines(P_ca, Y_ca, M_ca, P_te, Y_te, M_te, C_te, h=h)
            kw_norm = eval_kw_bcrc_variant(
                P_ca, Y_ca, M_ca, pi_ca, f_ca, P_te, Y_te, M_te, C_te, pi_te, f_te,
                h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=True
            )
            kw_rev = eval_kw_bcrc_variant(
                P_ca, Y_ca, M_ca, pi_ca_r, f_ca_rev, P_te, Y_te, M_te, C_te, pi_te_r, f_te_rev,
                h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=True
            )
            ds_out[f"h{h}_{h*5}min"] = {
                "wave_only_auc_downstream": round(auc_down, 4),
                "wave_only_auc_upstream_rev": round(auc_up, 4),
                "auc_gain_down_minus_up": round(auc_down - auc_up, 4),
                "Conformal_PID": base["Conformal_PID"],
                "KW_BCRC_MultiHop": kw_norm,
                "CF_Spatial_Reversal": kw_rev,
            }
            print(
                f"  [h={h:2d} ({h*5:2d}m)] WaveAUC(Down vs Up): {auc_down:.4f} vs {auc_up:.4f} (d={auc_down-auc_up:+.4f}) | "
                f"OpLoss: PID={base['Conformal_PID']['op_loss_10to1']:.4f}, KW={kw_norm['op_loss_10to1']:.4f}, Rev={kw_rev['op_loss_10to1']:.4f} | "
                f"TrCov: PID={base['Conformal_PID']['transition_cov']*100:.1f}%, KW={kw_norm['transition_cov']*100:.1f}%"
            )

            # Run E09 Degradation Stress Test on Tennessee_I24_W at h=6 (30 min)
            if is_tenn and h == 6:
                print("\n--- [E09 Degradation Stress Test on Tennessee_I24_W, h=6 (30m)] ---")
                rng = np.random.default_rng(123)
                stress_out = {}
                for drop_rate in [0.0, 0.10, 0.20, 0.40]:
                    # Inject sensor failure/Autofail mask into downstream observations on Test
                    mask_deg = mask.copy()
                    if drop_rate > 0:
                        drop_m = rng.random(mask_deg[t_te_start:].shape) < drop_rate
                        mask_deg[t_te_start:] = np.where(drop_m, 0.0, mask_deg[t_te_start:])
                    f_te_deg = extract_cone_features(speed, mask_deg, A_norm, t_idx_te)
                    pi_te_deg = predict_wave_prior(clf_n, f_te_deg, use_wave=True)
                    kw_deg = eval_kw_bcrc_variant(
                        P_ca, Y_ca, M_ca, pi_ca, f_ca, P_te, Y_te, M_te, C_te, pi_te_deg, f_te_deg,
                        h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=True
                    )
                    stress_out[f"drop_{int(drop_rate*100)}pct"] = kw_deg
                    print(
                        f"  Drop {int(drop_rate*100):2d}% -> TrCov={kw_deg['transition_cov']*100:5.1f}%, "
                        f"OpLoss={kw_deg['op_loss_10to1']:.4f}, EffW={kw_deg['eff_width_mph']:.2f}, "
                        f"Abstain={kw_deg['abstention_rate']*100:4.1f}%"
                    )
                report["degradation_stress_test"]["Tennessee_I24_W_h6"] = stress_out

        report["multi_horizon_counterfactual"][name] = ds_out
        print(f"Done [{name}] in {time.time()-t0:.1f}s")

    out_path = os.path.join(OUT_DIR, "c07_multihop_stress_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved multi-horizon & stress-test results to: {out_path}")


if __name__ == "__main__":
    main()
