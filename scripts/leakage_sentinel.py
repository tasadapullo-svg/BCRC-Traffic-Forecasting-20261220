from pathlib import Path
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = str(Path(__file__).resolve().parents[1]) + '/scripts'
sys.path.insert(0, SCRIPT_DIR)
from c04_stgnn_regime_collapse_gate import (
    PREP_DIR, DEVICE, HORIZONS, L_IN, ALPHA,
    set_seed, load_tennessee, load_zenodo_csv, build_samples, GraphWaveNet
)

ROOT_OUT = os.path.join(PREP_DIR, "results_step3_falsification")
LOGS_M1 = os.path.join(ROOT_OUT, "m1_logs")
os.makedirs(LOGS_M1, exist_ok=True)


def run_aci_delayed(err, mask, q0, h, alpha=0.10, eta_ratio=0.05):
    """
    Strictly delayed Adaptive Conformal Inference (ACI_Delayed):
      q_{t+1} = q_t + eta * (1{err_{t-h} > q_{t-h}} - alpha)
    Uses ONLY realized feedback at t - h (zero future leakage).
    """
    T_te, N = err.shape
    eta = eta_ratio * q0
    q_hist = np.zeros((T_te, N), dtype=np.float64)
    q_cur = np.full(N, float(q0), dtype=np.float64)
    for t in range(T_te):
        q_hist[t] = q_cur
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss = (err[t_fb] > q_hist[t_fb]).astype(np.float64)
            q_cur = np.where(v_fb, np.maximum(0.5, q_cur + eta * (miss - alpha)), q_cur)
    return q_hist


def run_conformal_pid_full(err, mask, q0, h, alpha=0.10, eta_ratio=0.05, c_sat=1.5, k_i=0.25, gamma_d=0.1):
    """
    Full Conformal PID (Angelopoulos et al., NeurIPS 2023) with:
      - P term: delayed quantile tracker q_cur
      - I term: saturating integrator r_t(sum_{tau<=t-h} (err_tau - alpha)) via bounded tanh saturator
      - D term: causal EWMA residual scorecaster (strictly <= t-h)
    """
    T_te, N = err.shape
    eta = eta_ratio * q0
    q_hist = np.zeros((T_te, N), dtype=np.float64)
    q_p = np.full(N, float(q0), dtype=np.float64)
    integ = np.zeros(N, dtype=np.float64)
    ewma_err = np.full(N, float(q0), dtype=np.float64)
    csat_scale = c_sat * q0

    for t in range(T_te):
        # Saturating integrator: csat_scale * tanh(k_i * integ)
        r_i = csat_scale * np.tanh(k_i * integ)
        q_eff = np.maximum(0.5, q_p + r_i + gamma_d * (ewma_err - q0))
        q_hist[t] = q_eff

        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss = (err[t_fb] > q_hist[t_fb]).astype(np.float64)
            diff = miss - alpha
            q_p = np.where(v_fb, np.maximum(0.5, q_p + eta * diff), q_p)
            integ = np.where(v_fb, np.clip(integ + diff, -50.0, 50.0), integ)
            ewma_err = np.where(v_fb, 0.9 * ewma_err + 0.1 * err[t_fb], ewma_err)
    return q_hist


def run_leakage_sentinel(speed, mask, supports, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end):
    """
    Automated Causal Leakage Sentinel:
    For multiple arbitrary decision times t_check in Test, replace ALL future data (t_check+1 .. T-1)
    with (a) NaN and (b) extreme perturbation (+9999.0), and verify bit-for-bit identical outputs
    (max_abs_diff == 0.0) at decision time t_check for:
      1) Causal input tensor construction
      2) Graph WaveNet model prediction at t_check
      3) ACI_Delayed & Conformal_PID calibrator threshold at t_check
    """
    max_h = max(HORIZONS)
    h = 12
    hi = HORIZONS.index(h)

    # Baseline full-array run
    X_ca, Y_ca, M_ca, _ = build_samples(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
    X_te, Y_te, M_te, _ = build_samples(speed, mask, t_te_start, t_te_end, mean_s, std_s)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model.eval()
    def pred_batch(X):
        # Strict online batch_size=1 inference for bit-exact causal determinism
        outs = []
        with torch.no_grad():
            for i in range(len(X)):
                xb = torch.from_numpy(X[i:i+1]).to(DEVICE)
                outs.append((model(xb) * std_s + mean_s).cpu().numpy())
        return np.concatenate(outs, axis=0)

    P_ca = pred_batch(X_ca)
    P_te_base = pred_batch(X_te)
    mc = M_ca[:, hi, :] > 0.5
    q0 = float(np.quantile(np.abs(Y_ca[:, hi, :] - P_ca[:, hi, :])[mc], 1.0 - ALPHA))

    err_base = np.abs(Y_te[:, hi, :] - P_te_base[:, hi, :])
    q_aci_base = run_aci_delayed(err_base, M_te[:, hi, :], q0, h, alpha=ALPHA)
    q_pid_base = run_conformal_pid_full(err_base, M_te[:, hi, :], q0, h, alpha=ALPHA)

    # Pick 5 arbitrary decision indices inside Test (after warmup >= 20 steps)
    T_te = len(X_te)
    check_local_indices = [
        int(T_te * 0.15),
        int(T_te * 0.35),
        int(T_te * 0.55),
        int(T_te * 0.75),
        int(T_te * 0.90),
    ]
    # Note: local test index k corresponds to decision timestamp t_raw = t_te_start + L_IN - 1 + k
    results = []
    overall_max_diff = 0.0

    for mode in ["FUTURE_NAN", "FUTURE_EXTREME_9999"]:
        for k in check_local_indices:
            t_raw = t_te_start + L_IN - 1 + k
            sp_pert = speed.copy()
            mk_pert = mask.copy()
            if mode == "FUTURE_NAN":
                sp_pert[t_raw + 1:] = np.nan
                mk_pert[t_raw + 1:] = 0.0
            else:
                sp_pert[t_raw + 1:] = 9999.0
                mk_pert[t_raw + 1:] = 1.0

            X_te_p, Y_te_p, M_te_p, _ = build_samples(sp_pert, mk_pert, t_te_start, t_te_end, mean_s, std_s)
            # 1) Input tensor diff at k
            x_diff = float(np.max(np.abs(X_te[k] - X_te_p[k])))
            # 2) Model prediction diff at k (and for all <= k needed for delayed feedback)
            P_te_p = pred_batch(X_te_p[:k + 1])
            p_diff = float(np.max(np.abs(P_te_base[k] - P_te_p[k])))
            # 3) Calibrator threshold diff at k (strictly delayed t - h <= t_raw - h < t_raw)
            # Notice: Y_te_p at index tau <= k - h reads sp_pert[t_raw_tau + h] <= sp_pert[t_raw], which is UNPERTURBED!
            err_p = np.abs(Y_te_p[:k + 1, hi, :] - P_te_p[:, hi, :])
            q_aci_p = run_aci_delayed(err_p, M_te_p[:k + 1, hi, :], q0, h, alpha=ALPHA)
            q_pid_p = run_conformal_pid_full(err_p, M_te_p[:k + 1, hi, :], q0, h, alpha=ALPHA)

            aci_diff = float(np.max(np.abs(q_aci_base[k] - q_aci_p[k])))
            pid_diff = float(np.max(np.abs(q_pid_base[k] - q_pid_p[k])))
            step_max = max(x_diff, p_diff, aci_diff, pid_diff)
            overall_max_diff = max(overall_max_diff, step_max)
            results.append({
                "mode": mode,
                "test_local_k": k,
                "t_raw": t_raw,
                "x_max_abs_diff": x_diff,
                "model_pred_max_abs_diff": p_diff,
                "aci_delayed_max_abs_diff": aci_diff,
                "conformal_pid_max_abs_diff": pid_diff,
                "pass_zero_diff": bool(step_max == 0.0),
            })

    return {
        "overall_max_abs_diff": overall_max_diff,
        "ALL_CHECKS_ZERO_LEAKAGE": bool(overall_max_diff == 0.0),
        "checks": results,
        "P_te_base": P_te_base,
        "Y_te": Y_te,
        "M_te": M_te,
        "q_aci_base": q_aci_base,
        "q_pid_base": q_pid_base,
        "q0": q0,
    }


def main():
    set_seed(42)
    print(f"Running M1-2 (ACI_Delayed vs Conformal_PID split + Parquet log) & M1-3 (leakage_sentinel) on {DEVICE}...")
    speed, mask, supports = load_tennessee("I24_W")
    T, N = speed.shape
    max_h = max(HORIZONS)
    t_tr_end = int(T * 0.60)
    t_va_start = t_tr_end + max_h
    t_va_end = int(T * 0.70)
    t_ca_start = t_va_end + max_h
    t_ca_end = int(T * 0.80)
    t_te_start = t_ca_end + max_h
    t_te_end = T

    # Train stats strictly on Train split
    tr_valid = speed[:t_tr_end][mask[:t_tr_end] > 0.5]
    mean_s = float(np.mean(tr_valid))
    std_s = float(np.std(tr_valid) + 1e-6)

    X_tr, Y_tr, M_tr, _ = build_samples(speed, mask, 0, t_tr_end, mean_s, std_s)
    sup_t = [torch.tensor(A, dtype=torch.float32, device=DEVICE) for A in supports]
    model = GraphWaveNet(N, in_dim=4, out_horizons=len(HORIZONS), channels=32, num_layers=4, supports=sup_t).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    for ep in range(15):
        model.train()
        perm = np.random.permutation(len(X_tr))
        for i in range(0, len(X_tr), 32):
            idx = perm[i:i+32]
            xb = torch.from_numpy(X_tr[idx]).to(DEVICE)
            yb = torch.from_numpy(Y_tr[idx]).to(DEVICE)
            mb = torch.from_numpy(M_tr[idx]).to(DEVICE)
            pred = model(xb) * std_s + mean_s
            loss = (torch.abs(pred - yb) * mb).sum() / (mb.sum() + 1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    sent = run_leakage_sentinel(speed, mask, supports, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end)
    print(f"LEAKAGE SENTINEL overall_max_abs_diff = {sent['overall_max_abs_diff']} | PASS = {sent['ALL_CHECKS_ZERO_LEAKAGE']}")

    # Save leakage sentinel report
    sent_save = {
        "dataset": "Tennessee_I24_W",
        "overall_max_abs_diff": sent["overall_max_abs_diff"],
        "ALL_CHECKS_ZERO_LEAKAGE": sent["ALL_CHECKS_ZERO_LEAKAGE"],
        "checks": sent["checks"],
    }
    sent_path = os.path.join(LOGS_M1, "leakage_sentinel_report.json")
    with open(sent_path, "w", encoding="utf-8") as f:
        json.dump(sent_save, f, indent=2, ensure_ascii=False)

    # Save per-sample predictions, targets, residuals, ACI_Delayed & Conformal_PID intervals to Parquet
    hi = HORIZONS.index(12)
    P_te = sent["P_te_base"][:, hi, :]
    Y_te = sent["Y_te"][:, hi, :]
    M_te = sent["M_te"][:, hi, :]
    q_aci = sent["q_aci_base"]
    q_pid = sent["q_pid_base"]
    T_te, N_s = P_te.shape

    t_grid, n_grid = np.indices((T_te, N_s))
    df_log = pd.DataFrame({
        "test_step": t_grid.ravel().astype(np.int32),
        "station_idx": n_grid.ravel().astype(np.int32),
        "y_true_mph": Y_te.ravel().astype(np.float32),
        "y_pred_mph": P_te.ravel().astype(np.float32),
        "valid_mask": M_te.ravel().astype(np.uint8),
        "abs_residual_mph": np.abs(Y_te - P_te).ravel().astype(np.float32),
        "q_split_cp": np.full(T_te * N_s, sent["q0"], dtype=np.float32),
        "q_aci_delayed": q_aci.ravel().astype(np.float32),
        "q_conformal_pid": q_pid.ravel().astype(np.float32),
    })
    pq_path = os.path.join(LOGS_M1, "m1_tennessee_i24w_h12_predictions_residuals.parquet")
    df_log.to_parquet(pq_path, index=False)

    # Print quick comparison of ACI_Delayed vs full Conformal_PID (ex-post transition vs ex-ante high-risk)
    m = M_te > 0.5
    err = np.abs(Y_te - P_te)
    expost_trans = m & (Y_te >= 25.0) & (Y_te <= 55.0)
    exante_hr = m & (P_te <= 55.0)
    aci_cov = err <= q_aci
    pid_cov = err <= q_pid
    # Downside hazardous miscoverage: y_true < y_pred - q (failed to anticipate severe congestion)
    aci_down_miss = Y_te < (P_te - q_aci)
    pid_down_miss = Y_te < (P_te - q_pid)

    summary_m1_2 = {
        "parquet_path": pq_path,
        "parquet_rows": int(len(df_log)),
        "ACI_Delayed": {
            "overall_cov": round(float(aci_cov[m].mean()), 4),
            "expost_transition_cov": round(float(aci_cov[expost_trans].mean()), 4),
            "exante_highrisk_cov": round(float(aci_cov[exante_hr].mean()), 4) if exante_hr.sum() else None,
            "downside_miss_rate_all": round(float(aci_down_miss[m].mean()), 4),
            "downside_miss_rate_expost_trans": round(float(aci_down_miss[expost_trans].mean()), 4),
            "mean_width_mph": round(float(2.0 * q_aci[m].mean()), 3),
        },
        "Conformal_PID_Full": {
            "overall_cov": round(float(pid_cov[m].mean()), 4),
            "expost_transition_cov": round(float(pid_cov[expost_trans].mean()), 4),
            "exante_highrisk_cov": round(float(pid_cov[exante_hr].mean()), 4) if exante_hr.sum() else None,
            "downside_miss_rate_all": round(float(pid_down_miss[m].mean()), 4),
            "downside_miss_rate_expost_trans": round(float(pid_down_miss[expost_trans].mean()), 4),
            "mean_width_mph": round(float(2.0 * q_pid[m].mean()), 3),
        },
    }
    sum_path = os.path.join(LOGS_M1, "m1_aci_vs_pid_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary_m1_2, f, indent=2, ensure_ascii=False)
    print("Saved Parquet:", pq_path, f"({len(df_log):,} rows)")
    print("Saved ACI vs PID summary:", json.dumps(summary_m1_2, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
