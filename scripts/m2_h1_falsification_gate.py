from pathlib import Path
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = str(Path(__file__).resolve().parents[1]) + '/scripts'
sys.path.insert(0, SCRIPT_DIR)
from c04_stgnn_regime_collapse_gate import (
    PREP_DIR, DEVICE, HORIZONS, L_IN, ALPHA,
    set_seed, load_tennessee, load_zenodo_csv, build_samples
)

ROOT_OUT = os.path.join(PREP_DIR, "results_step3_falsification")
LOGS_M2 = os.path.join(ROOT_OUT, "m2_logs")
os.makedirs(LOGS_M2, exist_ok=True)

# Enforce deterministic CUDA inference for bit-exact leakage sentinel
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class QuantileGraphWaveNet(nn.Module):
    """
    Multivariate Graph WaveNet outputting 3 quantiles (q05, q50/median, q95) per horizon
    so Split CP, CQR, ACI_Delayed, Conformal_PID, and Asymmetric_PID share the EXACT same backbone.
    """
    def __init__(self, num_nodes, in_dim=4, out_horizons=3, channels=32, num_layers=4, supports=None):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_horizons = out_horizons
        self.supports = supports if supports is not None else []
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes) * 0.1)
        self.start_conv = nn.Conv2d(in_dim, channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.gconvs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.skips = nn.ModuleList()

        num_supports = len(self.supports) + 1
        for i in range(num_layers):
            dil = 2 ** (i % 3)
            self.filter_convs.append(nn.Conv2d(channels, channels, kernel_size=(1, 2), dilation=(1, dil)))
            self.gate_convs.append(nn.Conv2d(channels, channels, kernel_size=(1, 2), dilation=(1, dil)))
            self.gconvs.append(nn.Conv2d(channels * (num_supports + 1), channels, kernel_size=(1, 1)))
            self.bns.append(nn.BatchNorm2d(channels))
            self.skips.append(nn.Conv2d(channels, channels, kernel_size=(1, 1)))

        self.end_conv1 = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        # Output 3 quantiles (q05, q50, q95) for each horizon -> 3 * H channels
        self.end_conv2 = nn.Conv2d(channels, out_horizons * 3, kernel_size=(1, 1))

    def forward(self, x):
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        all_supports = self.supports + [adp]
        h = self.start_conv(x)
        skip_sum = 0
        for fconv, gconv, gc, bn, sk in zip(self.filter_convs, self.gate_convs, self.gconvs, self.bns, self.skips):
            pad = fconv.dilation[1]
            h_pad = F.pad(h, (pad, 0, 0, 0))
            z = torch.tanh(fconv(h_pad)) * torch.sigmoid(gconv(h_pad))
            skip_sum = skip_sum + sk(z)
            out_list = [z]
            for A in all_supports:
                out_list.append(torch.einsum("bcnl,nm->bcml", z, A))
            z_g = gc(torch.cat(out_list, dim=1))
            h = bn(h + z_g)
        out = F.relu(skip_sum[:, :, :, -1:])
        out = F.relu(self.end_conv1(out))
        out = self.end_conv2(out).squeeze(-1)  # [B, 3*H, N]
        return out.view(x.size(0), self.out_horizons, 3, self.num_nodes)


def pinball_loss(pred, target, mask, weight, tau):
    diff = target - pred
    loss = torch.maximum(tau * diff, (tau - 1.0) * diff)
    w = mask * weight
    return (loss * w).sum() / (w.sum() + 1e-6)


def train_q_gwnet(X_tr, Y_tr, M_tr, X_va, Y_va, M_va, supports, mean_s, std_s, reweight_trans=1.0, epochs=15, batch_size=32):
    N = X_tr.shape[2]
    sup_t = [torch.tensor(A, dtype=torch.float32, device=DEVICE) for A in supports]
    model = QuantileGraphWaveNet(N, in_dim=4, out_horizons=len(HORIZONS), channels=32, num_layers=4, supports=sup_t).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_val = float("inf")
    best_state = None
    n_tr = len(X_tr)

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(DEVICE)
            yb = torch.from_numpy(Y_tr[idx]).to(DEVICE)
            mb = torch.from_numpy(M_tr[idx]).to(DEVICE)

            if reweight_trans > 1.0:
                is_tr = ((yb >= 25.0) & (yb <= 55.0)).float()
                wb = 1.0 + (reweight_trans - 1.0) * is_tr
            else:
                wb = torch.ones_like(yb)

            out = model(xb) * std_s + mean_s  # [B, H, 3, N]
            q05, q50, q95 = out[:, :, 0, :], out[:, :, 1, :], out[:, :, 2, :]
            loss = (
                pinball_loss(q50, yb, mb, wb, 0.50)
                + 0.5 * pinball_loss(q05, yb, mb, wb, 0.05)
                + 0.5 * pinball_loss(q95, yb, mb, wb, 0.95)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vl_sum, vl_cnt = 0.0, 0.0
            for i in range(0, len(X_va), batch_size):
                xb = torch.from_numpy(X_va[i:i + batch_size]).to(DEVICE)
                yb = torch.from_numpy(Y_va[i:i + batch_size]).to(DEVICE)
                mb = torch.from_numpy(M_va[i:i + batch_size]).to(DEVICE)
                out = model(xb) * std_s + mean_s
                q50 = out[:, :, 1, :]
                vl_sum += float((torch.abs(q50 - yb) * mb).sum().item())
                vl_cnt += float(mb.sum().item())
            vmae = vl_sum / max(1.0, vl_cnt)
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def predict_quantiles(model, X, mean_s, std_s, batch_size=64):
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
            outs.append((model(xb) * std_s + mean_s).cpu().numpy())
    return np.concatenate(outs, axis=0)  # [T_s, H, 3, N]


# ==================== CALIBRATORS (STRICT t-h DELAYED) ====================

def run_aci_delayed_bounds(y_true, y_pred, mask, q0, h, alpha=0.10, eta_ratio=0.03):
    T_s, N = y_true.shape
    err = np.abs(y_true - y_pred)
    eta = eta_ratio * q0
    q_hist = np.zeros((T_s, N), dtype=np.float64)
    q_cur = np.full(N, float(q0), dtype=np.float64)
    for t in range(T_s):
        q_hist[t] = q_cur
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss = (err[t_fb] > q_hist[t_fb]).astype(np.float64)
            q_cur = np.where(v_fb, np.maximum(0.5, q_cur + eta * (miss - alpha)), q_cur)
    return y_pred - q_hist, y_pred + q_hist


def run_conformal_pid_bounds(y_true, y_pred, mask, q0, h, alpha=0.10, eta_ratio=0.03, c_sat=0.35, k_i=0.08, gamma_d=0.0):
    """Fixed Conformal PID with damped saturating integrator (eliminates M1 oscillation)."""
    T_s, N = y_true.shape
    err = np.abs(y_true - y_pred)
    eta = eta_ratio * q0
    q_hist = np.zeros((T_s, N), dtype=np.float64)
    q_p = np.full(N, float(q0), dtype=np.float64)
    integ = np.zeros(N, dtype=np.float64)
    ewma_err = np.full(N, float(q0), dtype=np.float64)
    csat_scale = c_sat * q0

    for t in range(T_s):
        r_i = csat_scale * np.tanh(k_i * integ)
        q_eff = np.maximum(0.5, q_p + r_i + gamma_d * (ewma_err - q0))
        q_hist[t] = q_eff
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss = (err[t_fb] > q_hist[t_fb]).astype(np.float64)
            diff = miss - alpha
            q_p = np.where(v_fb, np.maximum(0.5, q_p + eta * diff), q_p)
            # Damped integral state to prevent windup oscillation
            integ = np.where(v_fb, np.clip(0.98 * integ + diff, -20.0, 20.0), integ)
            ewma_err = np.where(v_fb, 0.9 * ewma_err + 0.1 * err[t_fb], ewma_err)
    return y_pred - q_hist, y_pred + q_hist


def run_asymmetric_pid_bounds(y_true, y_pred, mask, q_lo0, q_hi0, h, alpha=0.10, eta_ratio=0.05, c_sat=0.35, k_i=0.08):
    """
    10:1 Asymmetric PID: allocates lower-tail miscoverage budget alpha_lo = alpha * (1/11) ~= 0.0091
    and upper-tail budget alpha_hi = alpha * (10/11) ~= 0.0909 (exact 10:1 asymmetric risk split!),
    with separate delayed t-h damped saturating PID trackers for lower and upper half-widths.
    """
    T_s, N = y_true.shape
    alpha_lo = alpha * (1.0 / 11.0)   # 10x penalty on downside misses (unexpected congestion)
    alpha_hi = alpha * (10.0 / 11.0)  # 1x penalty on upside misses
    eta_lo = eta_ratio * max(q_lo0, 2.0)
    eta_hi = eta_ratio * max(q_hi0, 2.0)

    lo_hist = np.zeros((T_s, N), dtype=np.float64)
    hi_hist = np.zeros((T_s, N), dtype=np.float64)
    q_lo = np.full(N, float(q_lo0), dtype=np.float64)
    q_hi = np.full(N, float(q_hi0), dtype=np.float64)
    int_lo = np.zeros(N, dtype=np.float64)
    int_hi = np.zeros(N, dtype=np.float64)

    for t in range(T_s):
        eff_lo = np.maximum(0.5, q_lo + c_sat * q_lo0 * np.tanh(k_i * int_lo))
        eff_hi = np.maximum(0.5, q_hi + c_sat * q_hi0 * np.tanh(k_i * int_hi))
        lo_hist[t] = eff_lo
        hi_hist[t] = eff_hi
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss_lo = (y_true[t_fb] < (y_pred[t_fb] - lo_hist[t_fb])).astype(np.float64)
            miss_hi = (y_true[t_fb] > (y_pred[t_fb] + hi_hist[t_fb])).astype(np.float64)
            d_lo = miss_lo - alpha_lo
            d_hi = miss_hi - alpha_hi
            q_lo = np.where(v_fb, np.maximum(0.5, q_lo + eta_lo * d_lo), q_lo)
            q_hi = np.where(v_fb, np.maximum(0.5, q_hi + eta_hi * d_hi), q_hi)
            int_lo = np.where(v_fb, np.clip(0.98 * int_lo + d_lo, -20.0, 20.0), int_lo)
            int_hi = np.where(v_fb, np.clip(0.98 * int_hi + d_hi, -20.0, 20.0), int_hi)
    return y_pred - lo_hist, y_pred + hi_hist


def tune_calibrators_on_calib(Y_ca, P_ca, M_ca, h):
    """Equal-budget hyperparameter grid search strictly on Calib split (NEVER sees Test)."""
    mc = M_ca > 0.5
    rc = np.abs(Y_ca - P_ca)
    q0 = float(np.quantile(rc[mc], 1.0 - ALPHA))

    # Asymmetric initial quantiles on Calib
    res_signed = Y_ca - P_ca  # negative when true < pred (downside)
    q_lo0 = float(max(1.0, np.quantile(-res_signed[mc], 1.0 - ALPHA * (1.0 / 11.0))))
    q_hi0 = float(max(1.0, np.quantile(res_signed[mc], 1.0 - ALPHA * (10.0 / 11.0))))

    # 1. Tune ACI_Delayed eta_ratio on Calib
    best_aci = (0.03,)
    best_aci_obj = float("inf")
    for eta_r in [0.01, 0.03, 0.05]:
        lo, hi = run_aci_delayed_bounds(Y_ca, P_ca, M_ca, q0, h, alpha=ALPHA, eta_ratio=eta_r)
        cov = float(((Y_ca >= lo) & (Y_ca <= hi))[mc].mean())
        w = float((hi - lo)[mc].mean())
        obj = abs(cov - (1.0 - ALPHA)) * 100.0 + 0.05 * w
        if obj < best_aci_obj:
            best_aci_obj = obj
            best_aci = (eta_r,)

    # 2. Tune Conformal_PID (eta_ratio, c_sat, k_i) on Calib (fixes M1 oscillation!)
    best_pid = (0.03, 0.25, 0.08)
    best_pid_obj = float("inf")
    for eta_r in [0.02, 0.04]:
        for c_sat in [0.15, 0.30, 0.50]:
            for k_i in [0.05, 0.12]:
                lo, hi = run_conformal_pid_bounds(Y_ca, P_ca, M_ca, q0, h, alpha=ALPHA, eta_ratio=eta_r, c_sat=c_sat, k_i=k_i)
                cov = float(((Y_ca >= lo) & (Y_ca <= hi))[mc].mean())
                w = float((hi - lo)[mc].mean())
                # Penalize both undercoverage and width inflation
                obj = abs(cov - (1.0 - ALPHA)) * 100.0 + 0.08 * w
                if obj < best_pid_obj:
                    best_pid_obj = obj
                    best_pid = (eta_r, c_sat, k_i)

    # 3. Tune Asymmetric_PID (eta_ratio, c_sat) on Calib
    best_apid = (0.04, 0.25)
    best_apid_obj = float("inf")
    for eta_r in [0.02, 0.05]:
        for c_sat in [0.15, 0.30]:
            lo, hi = run_asymmetric_pid_bounds(Y_ca, P_ca, M_ca, q_lo0, q_hi0, h, alpha=ALPHA, eta_ratio=eta_r, c_sat=c_sat)
            cov = float(((Y_ca >= lo) & (Y_ca <= hi))[mc].mean())
            dmiss = float((Y_ca < lo)[mc].mean())
            w = float((hi - lo)[mc].mean())
            obj = 10.0 * dmiss * 100.0 + abs(cov - (1.0 - ALPHA)) * 50.0 + 0.05 * w
            if obj < best_apid_obj:
                best_apid_obj = obj
                best_apid = (eta_r, c_sat)

    return {
        "q0": q0, "q_lo0": q_lo0, "q_hi0": q_hi0,
        "aci_eta": best_aci[0],
        "pid_params": best_pid,
        "apid_params": best_apid,
    }


def block_bootstrap_ci(metric_per_block, n_boot=1000, seed=42):
    """Block bootstrap 95% CI over calendar-day / 288-step blocks (ignoring empty blocks)."""
    vals = np.array([v for v in metric_per_block if np.isfinite(v)], dtype=np.float64)
    if len(vals) < 2:
        m = float(vals[0]) if len(vals) == 1 else np.nan
        return [m, m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def evaluate_bounds_with_ci(Y_te, P_te, M_te, C_te, lo, hi, block_size=288):
    """Compute all 7 mandatory M2 metrics + block-bootstrap 95% CIs."""
    m = M_te > 0.5
    cov = (Y_te >= lo) & (Y_te <= hi)
    dmiss = Y_te < lo
    width = np.maximum(0.0, hi - lo)

    expost_trans = m & (Y_te >= 25.0) & (Y_te <= 55.0)
    exante_hr = m & (P_te <= 55.0)
    shock_m = m & np.isfinite(C_te) & (C_te > 55.0) & (Y_te < 45.0) & ((C_te - Y_te) >= 15.0)

    T_te = Y_te.shape[0]
    # Use 6-hour (72-step) blocks if Test < 3 days (e.g., Tennessee 7-day -> 1.4-day Test), else 1-day (288-step) blocks
    bsize = 72 if T_te < 864 else block_size
    n_blocks = max(2, int(np.ceil(T_te / bsize)))

    def metric_and_ci(arr_bool_or_float, mask_r):
        cnt = int(mask_r.sum())
        if cnt == 0:
            return {"val": None, "ci95": [None, None], "n": 0}
        val = round(float(arr_bool_or_float[mask_r].mean()), 4)
        b_vals = []
        for b in range(n_blocks):
            s0, s1 = b * bsize, min(T_te, (b + 1) * bsize)
            mb = mask_r[s0:s1]
            if mb.sum() > 0:
                b_vals.append(float(arr_bool_or_float[s0:s1][mb].mean()))
        return {"val": val, "ci95": block_bootstrap_ci(b_vals, n_boot=1000, seed=42), "n": cnt}

    return {
        "block_steps": bsize,
        "n_blocks": n_blocks,
        "overall_cov": metric_and_ci(cov, m),
        "expost_transition_cov": metric_and_ci(cov, expost_trans),
        "exante_highrisk_cov": metric_and_ci(cov, exante_hr),
        "downside_miss_rate_expost_trans": metric_and_ci(dmiss, expost_trans),
        "downside_miss_rate_exante_highrisk": metric_and_ci(dmiss, exante_hr),
        "shock_onset_cov": metric_and_ci(cov, shock_m),
        "mean_width_mph": metric_and_ci(width, m),
    }


def verify_dataset_leakage_sentinel(ds_name, speed, mask, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end, tuned):
    """Bit-exact leakage sentinel (FUTURE_NAN & FUTURE_EXTREME_9999) for any dataset."""
    h = 12
    hi = HORIZONS.index(h)
    X_te, Y_te, M_te, _ = build_samples(speed, mask, t_te_start, t_te_end, mean_s, std_s)
    T_te = len(X_te)
    check_ks = [int(T_te * 0.25), int(T_te * 0.60), int(T_te * 0.85)]

    # Online batch_size=1 inference for bit-exact determinism
    def pred_online(X_sub):
        outs = []
        model.eval()
        with torch.no_grad():
            for i in range(len(X_sub)):
                xb = torch.from_numpy(X_sub[i:i+1]).to(DEVICE)
                outs.append((model(xb) * std_s + mean_s).cpu().numpy())
        return np.concatenate(outs, axis=0)[:, hi, 1, :]  # q50

    P_base = pred_online(X_te)
    eta_r, c_sat, k_i = tuned["pid_params"]
    lo_base, hi_base = run_conformal_pid_bounds(Y_te[:, hi, :], P_base, M_te[:, hi, :], tuned["q0"], h, alpha=ALPHA, eta_ratio=eta_r, c_sat=c_sat, k_i=k_i)

    max_diff = 0.0
    for mode in ["FUTURE_NAN", "FUTURE_EXTREME_9999"]:
        for k in check_ks:
            t_raw = t_te_start + L_IN - 1 + k
            sp_p = speed.copy()
            mk_p = mask.copy()
            if mode == "FUTURE_NAN":
                sp_p[t_raw + 1:] = np.nan
                mk_p[t_raw + 1:] = 0.0
            else:
                sp_p[t_raw + 1:] = 9999.0
                mk_p[t_raw + 1:] = 1.0
            X_p, Y_p, M_p, _ = build_samples(sp_p, mk_p, t_te_start, t_te_end, mean_s, std_s)
            P_p = pred_online(X_p[:k + 1])
            lo_p, hi_p = run_conformal_pid_bounds(Y_p[:k + 1, hi, :], P_p, M_p[:k + 1, hi, :], tuned["q0"], h, alpha=ALPHA, eta_ratio=eta_r, c_sat=c_sat, k_i=k_i)
            d_x = float(np.max(np.abs(X_te[k] - X_p[k])))
            d_p = float(np.max(np.abs(P_base[k] - P_p[k])))
            d_lo = float(np.max(np.abs(lo_base[k] - lo_p[k])))
            d_hi = float(np.max(np.abs(hi_base[k] - hi_p[k])))
            max_diff = max(max_diff, d_x, d_p, d_lo, d_hi)
    return {"dataset": ds_name, "max_abs_diff": max_diff, "PASS_ZERO_LEAKAGE": bool(max_diff == 0.0)}


def main():
    set_seed(42)
    t_all = time.time()
    print(f"=== Phase M2 (H1 Gate) running on {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

    datasets = [
        ("Tennessee_I24_W", lambda: load_tennessee("I24_W"), 20),
        ("METR-LA", lambda: load_zenodo_csv("METR-LA", max_steps=8064), 15),
        ("PEMS-BAY", lambda: load_zenodo_csv("PEMS-BAY", max_steps=8064), 15),
    ]

    full_m2 = {"leakage_sentinel_3datasets": [], "results": {}}

    for ds_name, loader, epochs in datasets:
        t0 = time.time()
        print(f"\n==================== [{ds_name}] ====================")
        speed, mask, supports = loader()
        T, N = speed.shape
        max_h = max(HORIZONS)
        t_tr_end = int(T * 0.60)
        t_va_start = t_tr_end + max_h
        t_va_end = int(T * 0.70)
        t_ca_start = t_va_end + max_h
        t_ca_end = int(T * 0.80)
        t_te_start = t_ca_end + max_h
        t_te_end = T

        tr_valid = speed[:t_tr_end][mask[:t_tr_end] > 0.5]
        mean_s = float(np.mean(tr_valid))
        std_s = float(np.std(tr_valid) + 1e-6)

        X_tr, Y_tr, M_tr, _ = build_samples(speed, mask, 0, t_tr_end, mean_s, std_s)
        X_va, Y_va, M_va, _ = build_samples(speed, mask, t_va_start, t_va_end, mean_s, std_s)
        X_ca, Y_ca, M_ca, C_ca = build_samples(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
        X_te, Y_te, M_te, C_te = build_samples(speed, mask, t_te_start, t_te_end, mean_s, std_s)

        ds_res = {}
        for model_tag, rew in [("GWNet_Std", 1.0), ("GWNet_5xTrans", 5.0)]:
            set_seed(42)
            model, val_mae = train_q_gwnet(X_tr, Y_tr, M_tr, X_va, Y_va, M_va, supports, mean_s, std_s, reweight_trans=rew, epochs=epochs)
            Q_ca = predict_quantiles(model, X_ca, mean_s, std_s)  # [T_ca, H, 3, N]
            Q_te = predict_quantiles(model, X_te, mean_s, std_s)  # [T_te, H, 3, N]
            print(f"  [{ds_name} | {model_tag}] Val MAE = {val_mae:.2f} mph")

            model_res = {"val_mae_mph": round(val_mae, 3), "horizons": {}}

            for hi, h in enumerate(HORIZONS):
                q05_ca, p_ca, q95_ca = Q_ca[:, hi, 0, :], Q_ca[:, hi, 1, :], Q_ca[:, hi, 2, :]
                q05_te, p_te, q95_te = Q_te[:, hi, 0, :], Q_te[:, hi, 1, :], Q_te[:, hi, 2, :]
                y_ca, m_ca = Y_ca[:, hi, :], M_ca[:, hi, :]
                y_te, m_te = Y_te[:, hi, :], M_te[:, hi, :]

                tuned = tune_calibrators_on_calib(y_ca, p_ca, m_ca, h)

                # Run 3-dataset leakage sentinel on GWNet_Std h=12
                if model_tag == "GWNet_Std" and h == 12:
                    sent = verify_dataset_leakage_sentinel(ds_name, speed, mask, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end, tuned)
                    full_m2["leakage_sentinel_3datasets"].append(sent)
                    print(f"  [Leakage Sentinel {ds_name}] max_abs_diff = {sent['max_abs_diff']} | PASS = {sent['PASS_ZERO_LEAKAGE']}")

                # 1. Split CP
                lo_scp, hi_scp = p_te - tuned["q0"], p_te + tuned["q0"]
                # 2. CQR (Romano et al.)
                e_cqr = np.maximum(q05_ca - y_ca, y_ca - q95_ca)
                q_cqr = float(np.quantile(e_cqr[m_ca > 0.5], 1.0 - ALPHA))
                lo_cqr, hi_cqr = q05_te - q_cqr, q95_te + q_cqr
                # 3. ACI_Delayed
                lo_aci, hi_aci = run_aci_delayed_bounds(y_te, p_te, m_te, tuned["q0"], h, alpha=ALPHA, eta_ratio=tuned["aci_eta"])
                # 4. Conformal_PID (fixed damped saturating integrator)
                p_eta, p_csat, p_ki = tuned["pid_params"]
                lo_pid, hi_pid = run_conformal_pid_bounds(y_te, p_te, m_te, tuned["q0"], h, alpha=ALPHA, eta_ratio=p_eta, c_sat=p_csat, k_i=p_ki)
                # 5. Asymmetric_PID (10:1 asymmetric risk)
                ap_eta, ap_csat = tuned["apid_params"]
                lo_apid, hi_apid = run_asymmetric_pid_bounds(y_te, p_te, m_te, tuned["q_lo0"], tuned["q_hi0"], h, alpha=ALPHA, eta_ratio=ap_eta, c_sat=ap_csat)

                h_dict = {"calib_tuned_params": tuned, "calibrators": {}}
                for cname, (lo_a, hi_a) in [
                    ("Split_CP", (lo_scp, hi_scp)),
                    ("CQR", (lo_cqr, hi_cqr)),
                    ("ACI_Delayed", (lo_aci, hi_aci)),
                    ("Conformal_PID", (lo_pid, hi_pid)),
                    ("Asymmetric_PID", (lo_apid, hi_apid)),
                ]:
                    ev = evaluate_bounds_with_ci(y_te, p_te, m_te, C_te, lo_a, hi_a)
                    h_dict["calibrators"][cname] = ev

                model_res["horizons"][f"h{h}_{h*5}min"] = h_dict

                # Print compact line for h=12
                if h == 12:
                    print(f"    [{model_tag} h=12] Calibrator     | OvCov | ExPostTr | ExAnteHR | DnMissTr | DnMissHR | ShkCov | Width")
                    for cname, ev in h_dict["calibrators"].items():
                        def fv(k):
                            v = ev[k]["val"]
                            return f"{v*100:5.1f}" if v is not None else "  N/A"
                        w_v = ev["mean_width_mph"]["val"]
                        print(f"    {'':18s} {cname:14s} | {fv('overall_cov')} | {fv('expost_transition_cov'):>8s} | {fv('exante_highrisk_cov'):>8s} | {fv('downside_miss_rate_expost_trans'):>8s} | {fv('downside_miss_rate_exante_highrisk'):>8s} | {fv('shock_onset_cov'):>6s} | {w_v:5.2f}")

                # Save per-sample Parquet for h=12 (with v_now_mph and exante_highrisk_flag!)
                if h == 12:
                    T_te_s, N_s = y_te.shape
                    tg, ng = np.indices((T_te_s, N_s))
                    df_pq = pd.DataFrame({
                        "test_step": tg.ravel().astype(np.int32),
                        "station_idx": ng.ravel().astype(np.int32),
                        "v_now_mph": C_te.ravel().astype(np.float32),
                        "y_true_mph": y_te.ravel().astype(np.float32),
                        "y_pred_mph": p_te.ravel().astype(np.float32),
                        "valid_mask": m_te.ravel().astype(np.uint8),
                        "exante_highrisk_flag": (p_te.ravel() <= 55.0).astype(np.uint8),
                        "lo_split_cp": lo_scp.ravel().astype(np.float32),
                        "hi_split_cp": hi_scp.ravel().astype(np.float32),
                        "lo_cqr": lo_cqr.ravel().astype(np.float32),
                        "hi_cqr": hi_cqr.ravel().astype(np.float32),
                        "lo_aci_delayed": lo_aci.ravel().astype(np.float32),
                        "hi_aci_delayed": hi_aci.ravel().astype(np.float32),
                        "lo_conformal_pid": lo_pid.ravel().astype(np.float32),
                        "hi_conformal_pid": hi_pid.ravel().astype(np.float32),
                        "lo_asymmetric_pid": lo_apid.ravel().astype(np.float32),
                        "hi_asymmetric_pid": hi_apid.ravel().astype(np.float32),
                    })
                    pq_name = f"m2_{ds_name}_{model_tag}_h12_samples.parquet"
                    df_pq.to_parquet(os.path.join(LOGS_M2, pq_name), index=False)

            ds_res[model_tag] = model_res
        full_m2["results"][ds_name] = ds_res
        print(f"Done [{ds_name}] in {time.time()-t0:.1f}s")

    out_json = os.path.join(LOGS_M2, "m2_h1_gate_full_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_m2, f, indent=2, ensure_ascii=False)
    print(f"\n=== Phase M2 DONE in {time.time()-t_all:.1f}s | Saved: {out_json} ===")


if __name__ == "__main__":
    main()
