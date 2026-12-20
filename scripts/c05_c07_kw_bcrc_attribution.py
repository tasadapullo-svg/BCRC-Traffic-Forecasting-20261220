from pathlib import Path
import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

# Reuse GraphWaveNet and loaders from c04
import sys
SCRIPT_DIR = str(Path(__file__).resolve().parents[1]) + '/scripts'
sys.path.insert(0, SCRIPT_DIR)
from c04_stgnn_regime_collapse_gate import (
    PREP_DIR, DEVICE, HORIZONS, L_IN, ALPHA,
    set_seed, norm_adj, load_tennessee, load_zenodo_csv, train_and_predict
)

OUT_DIR = os.path.join(PREP_DIR, "results_c05_c07")
os.makedirs(OUT_DIR, exist_ok=True)

V_GRID = np.linspace(0.0, 80.0, 81, dtype=np.float32)  # 1 mph resolution
V_CRIT = 50.0  # critical congestion/transition threshold (mph)
C_MISS = 10.0
C_FA = 1.0


def extract_wave_features(speed, mask, supports, t_indices, reverse_space=False):
    """
    Compute causal downstream kinematic-wave features at each time t in t_indices:
      - down_min_v: weighted downstream speed (A_fwd if normal, A_bwd if reversed)
      - down_drop:  1-step downstream speed drop
      - down_miss:  downstream sensor missingness ratio
      - loc_v:      local current speed
      - loc_drop:   local 1-step speed drop
    Strictly causal: uses only <= t.
    """
    # supports[0] = A_fwd (downstream), supports[1] = A_bwd (upstream)
    A_down = supports[1] if reverse_space else supports[0]
    # Zero out self-loop so downstream feature is strictly from neighbors
    A_nb = A_down.copy()
    np.fill_diagonal(A_nb, 0.0)
    rs = A_nb.sum(axis=1, keepdims=True)
    has_nb = (rs.ravel() > 1e-6)
    rs[rs == 0] = 1.0
    A_nb = A_nb / rs

    T_all, N = speed.shape
    s_clean = np.where(mask > 0.5, speed, 0.0).astype(np.float32)
    m_clean = (mask > 0.5).astype(np.float32)

    feats = np.zeros((len(t_indices), N, 5), dtype=np.float32)
    for idx, t in enumerate(t_indices):
        # Weighted average downstream speed among valid neighbors
        num = s_clean[t] @ A_nb.T
        den = m_clean[t] @ A_nb.T
        down_v = np.where(den > 1e-6, num / np.maximum(den, 1e-6), s_clean[t])
        down_miss = np.where(has_nb, 1.0 - den, 0.0)

        t_prev = max(0, t - 1)
        num_p = s_clean[t_prev] @ A_nb.T
        den_p = m_clean[t_prev] @ A_nb.T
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


def fit_wave_prior(feats_ca, y_ca, m_ca, use_wave=True):
    """Fit lightweight causal logistic calibrator on Calib split ONLY."""
    valid = m_ca > 0.5
    X = feats_ca[valid]
    if not use_wave:
        # Local-only ablation: zero out downstream features (cols 0, 1, 2)
        X = X.copy()
        X[:, :3] = 0.0
    y_bin = (y_ca[valid] < V_CRIT).astype(np.int32)
    if len(np.unique(y_bin)) < 2:
        return None
    clf = LogisticRegression(C=1.0, max_iter=200)
    clf.fit(X, y_bin)
    return clf


def predict_wave_prior(clf, feats, use_wave=True):
    T_s, N, F = feats.shape
    if clf is None:
        return np.full((T_s, N), 0.1, dtype=np.float32)
    X = feats.reshape(-1, F)
    if not use_wave:
        X = X.copy()
        X[:, :3] = 0.0
    probs = clf.predict_proba(X)[:, 1].reshape(T_s, N).astype(np.float32)
    return np.clip(probs, 0.01, 0.99)


def compute_op_loss(cov_bool, y_true):
    """Asymmetric operational loss in [0, 1] (10:1 miss-to-FA ratio)."""
    miss_cong = (~cov_bool) & (y_true < V_CRIT)
    miss_free = (~cov_bool) & (y_true >= V_CRIT)
    return (C_MISS * miss_cong.astype(np.float32) + C_FA * miss_free.astype(np.float32)) / (C_MISS + C_FA)


def eval_kw_bcrc_variant(
    P_ca, Y_ca, M_ca, pi_ca, feats_ca,
    P_te, Y_te, M_te, C_te, pi_te, feats_te,
    h=12,
    use_bimodal_hpd=True,
    use_wave_ff=True,
    use_asym_crc=True,
    use_abstention=True,
    beta_abs=0.05,
):
    """
    Vectorized KW-BCRC evaluation on Test split with strict t-h delayed feedback.
    """
    # Estimate branch scales strictly on Calib split
    mc = M_ca > 0.5
    free_c = mc & (Y_ca >= V_CRIT)
    cong_c = mc & (Y_ca < V_CRIT)
    sigma_F = float(np.std(Y_ca[free_c] - P_ca[free_c]) + 1.0) if free_c.sum() > 20 else 5.0
    mu_C = float(np.median(Y_ca[cong_c])) if cong_c.sum() > 20 else 32.0
    sigma_C = float(np.std(Y_ca[cong_c]) + 2.0) if cong_c.sum() > 20 else 10.0

    kappa = 2.5 if use_asym_crc else 0.0
    w_risk = (1.0 + kappa * (V_GRID < V_CRIT).astype(np.float32))  # [G]

    def score_grid(P, pi):
        # P, pi: [T, N] -> scores: [T, N, G]
        mu_F = np.maximum(P, 52.0)[..., None]  # [T, N, 1]
        mu_c_arr = np.minimum(P, mu_C + 5.0)[..., None]
        g = V_GRID[None, None, :]  # [1, 1, G]
        pF = np.exp(-0.5 * ((g - mu_F) / sigma_F) ** 2) / (sigma_F * np.sqrt(2.0 * np.pi))
        pC = np.exp(-0.5 * ((g - mu_c_arr) / sigma_C) ** 2) / (sigma_C * np.sqrt(2.0 * np.pi))
        mix = (1.0 - pi[..., None]) * pF + pi[..., None] * pC
        scores = -np.log(w_risk[None, None, :] * mix + 1e-8)
        return scores

    # Calibrate initial threshold lambda_0 on Calib
    S_ca = score_grid(P_ca, pi_ca)
    y_idx_ca = np.clip(np.rint(Y_ca).astype(np.int32), 0, len(V_GRID) - 1)
    # Gather score at true y
    t_idx_ca, n_idx_ca = np.indices(Y_ca.shape)
    true_s_ca = S_ca[t_idx_ca, n_idx_ca, y_idx_ca]
    lam0 = float(np.quantile(true_s_ca[mc], 1.0 - ALPHA))

    # Calibrate abstention threshold tau_beta on Calib (budget = beta_abs)
    def ident_uncertainty(pi, feats):
        ent = -(pi * np.log(pi + 1e-6) + (1.0 - pi) * np.log(1.0 - pi + 1e-6))
        return 0.6 * ent + 0.4 * feats[:, :, 2]  # entropy + downstream missingness

    u_ca = ident_uncertainty(pi_ca, feats_ca)
    tau_abs = float(np.quantile(u_ca[mc], 1.0 - beta_abs))
    u_te = ident_uncertainty(pi_te, feats_te)
    abstain_te = (u_te > tau_abs) if use_abstention else np.zeros_like(u_te, dtype=bool)

    # Evaluate on Test with strict t-h delayed online CRC + bounded wave feedforward
    T_te, N = Y_te.shape
    S_te = score_grid(P_te, pi_te)
    y_idx_te = np.clip(np.rint(Y_te).astype(np.int32), 0, len(V_GRID) - 1)
    t_idx_te, n_idx_te = np.indices(Y_te.shape)
    true_s_te = S_te[t_idx_te, n_idx_te, y_idx_te]

    lam_cur = np.full(N, lam0, dtype=np.float32)
    lam_hist = np.zeros((T_te, N), dtype=np.float32)
    eta = 0.15
    gamma_ff = 1.2 if use_wave_ff else 0.0
    delta_max = 0.8

    # Target risk level
    alpha_risk = ALPHA * (1.0 if not use_asym_crc else (C_FA / (C_MISS + C_FA) * 1.5))

    for t in range(T_te):
        # Bounded wave feedforward term
        if t > 0 and gamma_ff > 0.0:
            d_pi = np.maximum(0.0, pi_te[t] - pi_te[t - 1])
            ff = np.clip(gamma_ff * d_pi, 0.0, delta_max)
        else:
            ff = 0.0
        lam_eff = lam_cur + ff
        lam_hist[t] = lam_eff

        # Delayed feedback ONLY from t - h
        t_fb = t - h
        if t_fb >= 0:
            valid_fb = M_te[t_fb] > 0.5
            cov_fb = true_s_te[t_fb] <= lam_hist[t_fb]
            if use_asym_crc:
                loss_fb = compute_op_loss(cov_fb, Y_te[t_fb])
            else:
                loss_fb = (~cov_fb).astype(np.float32)
            lam_cur = np.where(valid_fb, np.clip(lam_cur + eta * (loss_fb - alpha_risk), 0.5, 12.0), lam_cur)

    # Compute set membership & effective Lebesgue width vs hull width
    in_set = S_te <= lam_hist[..., None]  # [T_te, N, G]
    # Ensure at least 1 grid point (argmin) is included
    empty = ~in_set.any(axis=2)
    if empty.any():
        best_g = np.argmin(S_te, axis=2)
        et, en = np.where(empty)
        in_set[et, en, best_g[et, en]] = True

    if not use_bimodal_hpd:
        # Single-interval ablation: take convex hull [min_v, max_v] of in_set
        idx_grid = np.arange(len(V_GRID))[None, None, :]
        min_idx = np.where(in_set, idx_grid, len(V_GRID)).min(axis=2, keepdims=True)
        max_idx = np.where(in_set, idx_grid, -1).max(axis=2, keepdims=True)
        in_set = (idx_grid >= min_idx) & (idx_grid <= max_idx)

    cov_te = in_set[t_idx_te, n_idx_te, y_idx_te]
    eff_width = in_set.sum(axis=2).astype(np.float32)  # 1 mph per grid bin

    # Compute metrics (on non-abstained valid points; abstained points escalated to TMC -> 0 miss risk)
    m = M_te > 0.5
    eval_m = m & (~abstain_te)
    trans_m = eval_m & (Y_te >= 25.0) & (Y_te <= 55.0)
    shock_m = eval_m & np.isfinite(C_te) & (C_te > 55.0) & (Y_te < 45.0) & ((C_te - Y_te) >= 15.0)

    op_loss_all = compute_op_loss(cov_te, Y_te)
    # Abstained points incur small escalation cost (0.05) instead of crash miss
    op_loss_with_abs = np.where(abstain_te, 0.05, op_loss_all)

    return {
        "overall_cov": float(cov_te[eval_m].mean()) if eval_m.sum() else 0.0,
        "transition_cov": float(cov_te[trans_m].mean()) if trans_m.sum() else 0.0,
        "shock_onset_cov": float(cov_te[shock_m].mean()) if shock_m.sum() else 0.0,
        "eff_width_mph": float(eff_width[eval_m].mean()) if eval_m.sum() else 0.0,
        "op_loss_10to1": float(op_loss_with_abs[m].mean()) if m.sum() else 0.0,
        "abstention_rate": float(abstain_te[m].mean()) if m.sum() else 0.0,
    }


def eval_baselines(P_ca, Y_ca, M_ca, P_te, Y_te, M_te, C_te, h=12):
    """Evaluate Split CP and Conformal PID (strict t-h delayed) on exact same predictions."""
    mc = M_ca > 0.5
    rc = np.abs(Y_ca - P_ca)
    q_split = float(np.quantile(rc[mc], 1.0 - ALPHA))

    m = M_te > 0.5
    err = np.abs(Y_te - P_te)
    cov_split = err <= q_split

    T_te, N = Y_te.shape
    eta = 0.05 * q_split
    q_pid = np.full((T_te, N), q_split, dtype=np.float32)
    q_cur = np.full(N, q_split, dtype=np.float32)
    for t in range(T_te):
        q_pid[t] = q_cur
        t_fb = t - h
        if t_fb >= 0:
            v_fb = m[t_fb]
            miss_fb = (err[t_fb] > q_pid[t_fb]).astype(np.float32)
            q_cur = np.where(v_fb, np.maximum(0.5, q_cur + eta * (miss_fb - ALPHA)), q_cur)
    cov_pid = err <= q_pid

    trans_m = m & (Y_te >= 25.0) & (Y_te <= 55.0)
    shock_m = m & np.isfinite(C_te) & (C_te > 55.0) & (Y_te < 45.0) & ((C_te - Y_te) >= 15.0)

    def pack(cov, w_arr):
        return {
            "overall_cov": float(cov[m].mean()),
            "transition_cov": float(cov[trans_m].mean()) if trans_m.sum() else 0.0,
            "shock_onset_cov": float(cov[shock_m].mean()) if shock_m.sum() else 0.0,
            "eff_width_mph": float(w_arr[m].mean()) if isinstance(w_arr, np.ndarray) else float(w_arr),
            "op_loss_10to1": float(compute_op_loss(cov, Y_te)[m].mean()),
            "abstention_rate": 0.0,
        }

    return {
        "Split_CP": pack(cov_split, 2.0 * q_split),
        "Conformal_PID": pack(cov_pid, 2.0 * q_pid),
    }


def main():
    set_seed(42)
    h = 12  # 60-min flagship horizon
    hi = HORIZONS.index(h)

    datasets = [
        ("Tennessee_I24_W", lambda: load_tennessee("I24_W"), 25),
        ("METR-LA", lambda: load_zenodo_csv("METR-LA", max_steps=8064), 15),
        ("PEMS-BAY", lambda: load_zenodo_csv("PEMS-BAY", max_steps=8064), 15),
    ]

    full_report = {"horizon_steps": h, "horizon_min": h * 5, "datasets": {}}

    for name, loader, epochs in datasets:
        t0 = time.time()
        print(f"\n================ [{name}] ================")
        speed, mask, supports = loader()
        T, N = speed.shape
        max_h = max(HORIZONS)
        t_ca_start = int(T * 0.70) + max_h
        t_ca_end = int(T * 0.80)
        t_te_start = t_ca_end + max_h
        t_te_end = T

        res = train_and_predict(name, speed, mask, supports, epochs=epochs, batch_size=32)
        P_ca, Y_ca, M_ca = res["P_ca"][:, hi, :], res["Y_ca"][:, hi, :], res["M_ca"][:, hi, :]
        P_te, Y_te, M_te, C_te = res["P_te"][:, hi, :], res["Y_te"][:, hi, :], res["M_te"][:, hi, :], res["C_te"]

        t_idx_ca = list(range(t_ca_start + L_IN - 1, t_ca_end - max_h))
        t_idx_te = list(range(t_te_start + L_IN - 1, t_te_end - max_h))

        # Causal physical wave features (normal vs spatial-reversal counterfactual)
        feats_ca = extract_wave_features(speed, mask, supports, t_idx_ca, reverse_space=False)
        feats_te = extract_wave_features(speed, mask, supports, t_idx_te, reverse_space=False)
        feats_ca_rev = extract_wave_features(speed, mask, supports, t_idx_ca, reverse_space=True)
        feats_te_rev = extract_wave_features(speed, mask, supports, t_idx_te, reverse_space=True)

        clf_wave = fit_wave_prior(feats_ca, Y_ca, M_ca, use_wave=True)
        pi_ca = predict_wave_prior(clf_wave, feats_ca, use_wave=True)
        pi_te = predict_wave_prior(clf_wave, feats_te, use_wave=True)

        clf_loc = fit_wave_prior(feats_ca, Y_ca, M_ca, use_wave=False)
        pi_ca_loc = predict_wave_prior(clf_loc, feats_ca, use_wave=False)
        pi_te_loc = predict_wave_prior(clf_loc, feats_te, use_wave=False)

        clf_rev = fit_wave_prior(feats_ca_rev, Y_ca, M_ca, use_wave=True)
        pi_ca_rev = predict_wave_prior(clf_rev, feats_ca_rev, use_wave=True)
        pi_te_rev = predict_wave_prior(clf_rev, feats_te_rev, use_wave=True)

        methods = eval_baselines(P_ca, Y_ca, M_ca, P_te, Y_te, M_te, C_te, h=h)
        methods["KW_BCRC_Full"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca, feats_ca, P_te, Y_te, M_te, C_te, pi_te, feats_te,
            h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=True
        )
        methods["Abl_No_WaveFF"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca_loc, feats_ca, P_te, Y_te, M_te, C_te, pi_te_loc, feats_te,
            h=h, use_bimodal_hpd=True, use_wave_ff=False, use_asym_crc=True, use_abstention=True
        )
        methods["Abl_Single_Interval"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca, feats_ca, P_te, Y_te, M_te, C_te, pi_te, feats_te,
            h=h, use_bimodal_hpd=False, use_wave_ff=True, use_asym_crc=True, use_abstention=True
        )
        methods["Abl_Symmetric_Loss"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca, feats_ca, P_te, Y_te, M_te, C_te, pi_te, feats_te,
            h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=False, use_abstention=True
        )
        methods["Abl_No_Abstention"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca, feats_ca, P_te, Y_te, M_te, C_te, pi_te, feats_te,
            h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=False
        )
        methods["CF_Spatial_Reversal"] = eval_kw_bcrc_variant(
            P_ca, Y_ca, M_ca, pi_ca_rev, feats_ca_rev, P_te, Y_te, M_te, C_te, pi_te_rev, feats_te_rev,
            h=h, use_bimodal_hpd=True, use_wave_ff=True, use_asym_crc=True, use_abstention=True
        )

        full_report["datasets"][name] = methods
        print(f"Method                  | OvCov | TrCov | ShkCov | EffW(mph) | OpLoss(10:1) | Abs%")
        print("-" * 82)
        for mname, md in methods.items():
            print(
                f"{mname:23s} | {md['overall_cov']*100:5.1f} | {md['transition_cov']*100:5.1f} | "
                f"{md['shock_onset_cov']*100:6.1f} | {md['eff_width_mph']:9.2f} | "
                f"{md['op_loss_10to1']:12.4f} | {md['abstention_rate']*100:4.1f}"
            )
        print(f"Done [{name}] in {time.time()-t0:.1f}s")

    json_path = os.path.join(OUT_DIR, "c05_c07_attribution_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full C05-C07 attribution report to: {json_path}")


if __name__ == "__main__":
    main()
