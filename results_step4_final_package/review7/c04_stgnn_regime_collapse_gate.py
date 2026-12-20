import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + ''
OUT_DIR = os.path.join(PREP_DIR, "results_c04")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HORIZONS = [3, 6, 12]  # 15, 30, 60 min
L_IN = 12              # 60 min history
ALPHA = 0.10           # 90% nominal coverage


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_adj(A):
    A = np.asarray(A, dtype=np.float32)
    A = np.maximum(A, 0.0)
    np.fill_diagonal(A, 1.0)
    row_sum = A.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return A / row_sum


class GraphWaveNet(nn.Module):
    """Compact, strong supervised multivariate Graph WaveNet for multi-horizon speed forecasting."""
    def __init__(self, num_nodes, in_dim=4, out_horizons=3, channels=32, num_layers=4, supports=None):
        super().__init__()
        self.num_nodes = num_nodes
        self.supports = supports if supports is not None else []
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes) * 0.1)
        self.start_conv = nn.Conv2d(in_dim, channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.gconvs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.skips = nn.ModuleList()

        num_supports = len(self.supports) + 1  # physical supports + adaptive
        for i in range(num_layers):
            dil = 2 ** (i % 3)
            self.filter_convs.append(nn.Conv2d(channels, channels, kernel_size=(1, 2), dilation=(1, dil)))
            self.gate_convs.append(nn.Conv2d(channels, channels, kernel_size=(1, 2), dilation=(1, dil)))
            self.gconvs.append(nn.Conv2d(channels * (num_supports + 1), channels, kernel_size=(1, 1)))
            self.bns.append(nn.BatchNorm2d(channels))
            self.skips.append(nn.Conv2d(channels, channels, kernel_size=(1, 1)))

        self.end_conv1 = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        self.end_conv2 = nn.Conv2d(channels, out_horizons, kernel_size=(1, 1))

    def forward(self, x):
        # x: [B, C, N, L]
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        all_supports = self.supports + [adp]

        h = self.start_conv(x)
        skip_sum = 0
        for fconv, gconv, gc, bn, sk in zip(self.filter_convs, self.gate_convs, self.gconvs, self.bns, self.skips):
            # Causal left padding
            pad = fconv.dilation[1]
            h_pad = F.pad(h, (pad, 0, 0, 0))
            z = torch.tanh(fconv(h_pad)) * torch.sigmoid(gconv(h_pad))
            skip_sum = skip_sum + sk(z)

            # Graph diffusion: [B, C, N, L]
            out_list = [z]
            for A in all_supports:
                out_list.append(torch.einsum("bcnl,nm->bcml", z, A))
            z_g = gc(torch.cat(out_list, dim=1))
            h = bn(h + z_g)

        out = F.relu(skip_sum[:, :, :, -1:])  # last time step [B, C, N, 1]
        out = F.relu(self.end_conv1(out))
        out = self.end_conv2(out).squeeze(-1)  # [B, H, N]
        return out


def load_tennessee(corr="I24_W"):
    p = os.path.join(PREP_DIR, "data_processed", f"tennessee_r3_{corr}_5min.npz")
    d = np.load(p, allow_pickle=True)
    speed = d["speed"].astype(np.float32)  # [T, N] with NaN
    mask = (d["health_mask"] > 0) & np.isfinite(speed)
    mps = d["mileposts"].astype(np.float64)
    N = len(mps)
    # Build directed physical adjacency along corridor (distance-weighted within 3 km)
    A_fwd = np.zeros((N, N), dtype=np.float32)
    A_bwd = np.zeros((N, N), dtype=np.float32)
    is_east = corr.endswith("_E")
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dx_km = abs(mps[j] - mps[i]) * 1.60934
            if dx_km <= 3.0:
                w = np.exp(-dx_km / 1.0)
                if (is_east and mps[j] > mps[i]) or ((not is_east) and mps[j] < mps[i]):
                    A_fwd[i, j] = w
                else:
                    A_bwd[i, j] = w
    return speed, mask.astype(np.float32), [norm_adj(A_fwd), norm_adj(A_bwd)]


def load_zenodo_csv(name, max_steps=8064):
    base = os.path.join(PREP_DIR, "data_external", "METR_LA_PEMS_BAY")
    df = pd.read_csv(os.path.join(base, f"{name}.csv"), index_col=0)
    if len(df) > max_steps:
        df = df.iloc[-max_steps:]
    speed = df.to_numpy(dtype=np.float32)
    # In METR-LA / PEMS-BAY, 0.0 represents missing sensor reading
    mask = np.isfinite(speed) & (speed > 0.0)
    speed = np.where(mask, speed, np.nan)
    with open(os.path.join(base, f"adj_mx_{name}.pkl"), "rb") as f:
        try:
            adj_data = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            adj_data = pickle.load(f, encoding="latin1")
    A = adj_data[2] if isinstance(adj_data, (list, tuple)) and len(adj_data) >= 3 else adj_data
    A = np.asarray(A, dtype=np.float32)
    return speed, mask.astype(np.float32), [norm_adj(A), norm_adj(A.T)]


def build_samples(speed, mask, t_start, t_end, mean_s, std_s):
    """Build causal sliding windows [L_IN -> HORIZONS] without leakage."""
    T, N = speed.shape
    tod = (np.arange(T) % 288) / 288.0 * 2.0 * np.pi
    sin_t = np.sin(tod).astype(np.float32)
    cos_t = np.cos(tod).astype(np.float32)

    s_norm = np.where(mask > 0.5, (speed - mean_s) / std_s, 0.0).astype(np.float32)
    xs, ys, yms, cur_vs = [], [], [], []
    max_h = max(HORIZONS)
    for t in range(t_start + L_IN - 1, t_end - max_h):
        # Input: t-L_IN+1 .. t
        sl = slice(t - L_IN + 1, t + 1)
        x = np.stack([
            s_norm[sl].T,
            mask[sl].T,
            np.broadcast_to(sin_t[sl], (N, L_IN)),
            np.broadcast_to(cos_t[sl], (N, L_IN)),
        ], axis=0)  # [4, N, L_IN]
        y = np.stack([speed[t + h] for h in HORIZONS], axis=0)  # [H, N]
        ym = np.stack([mask[t + h] for h in HORIZONS], axis=0)  # [H, N]
        xs.append(x)
        ys.append(np.nan_to_num(y, nan=0.0))
        yms.append(ym)
        cur_vs.append(speed[t])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(yms, dtype=np.float32),
        np.asarray(cur_vs, dtype=np.float32),
    )


def train_and_predict(name, speed, mask, supports, epochs=20, batch_size=32):
    T, N = speed.shape
    max_h = max(HORIZONS)
    # Strict chronological split with h-step buffer: 60% train, 10% val, 10% calib, 20% test
    t_tr_end = int(T * 0.60)
    t_va_start = t_tr_end + max_h
    t_va_end = int(T * 0.70)
    t_ca_start = t_va_end + max_h
    t_ca_end = int(T * 0.80)
    t_te_start = t_ca_end + max_h
    t_te_end = T

    # Normalization stats strictly on TRAIN split only
    tr_valid = speed[:t_tr_end][mask[:t_tr_end] > 0.5]
    mean_s = float(np.mean(tr_valid))
    std_s = float(np.std(tr_valid) + 1e-6)

    X_tr, Y_tr, M_tr, _ = build_samples(speed, mask, 0, t_tr_end, mean_s, std_s)
    X_va, Y_va, M_va, _ = build_samples(speed, mask, t_va_start, t_va_end, mean_s, std_s)
    X_ca, Y_ca, M_ca, C_ca = build_samples(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
    X_te, Y_te, M_te, C_te = build_samples(speed, mask, t_te_start, t_te_end, mean_s, std_s)

    sup_t = [torch.tensor(A, dtype=torch.float32, device=DEVICE) for A in supports]
    model = GraphWaveNet(N, in_dim=4, out_horizons=len(HORIZONS), channels=32, num_layers=4, supports=sup_t).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_val = float("inf")
    best_state = None
    n_tr = len(X_tr)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(DEVICE)
            yb = torch.from_numpy(Y_tr[idx]).to(DEVICE)
            mb = torch.from_numpy(M_tr[idx]).to(DEVICE)
            pred = model(xb) * std_s + mean_s
            loss = (torch.abs(pred - yb) * mb).sum() / (mb.sum() + 1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss_sum, val_cnt = 0.0, 0.0
            for i in range(0, len(X_va), batch_size):
                xb = torch.from_numpy(X_va[i:i + batch_size]).to(DEVICE)
                yb = torch.from_numpy(Y_va[i:i + batch_size]).to(DEVICE)
                mb = torch.from_numpy(M_va[i:i + batch_size]).to(DEVICE)
                pred = model(xb) * std_s + mean_s
                val_loss_sum += float((torch.abs(pred - yb) * mb).sum().item())
                val_cnt += float(mb.sum().item())
            val_mae = val_loss_sum / max(1.0, val_cnt)
            if val_mae < best_val:
                best_val = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    train_sec = time.time() - t0

    def predict_all(X):
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
                p = (model(xb) * std_s + mean_s).cpu().numpy()
                preds.append(p)
        return np.concatenate(preds, axis=0)

    P_ca = predict_all(X_ca)
    P_te = predict_all(X_te)
    return {
        "train_sec": train_sec,
        "best_val_mae": best_val,
        "P_ca": P_ca, "Y_ca": Y_ca, "M_ca": M_ca, "C_ca": C_ca,
        "P_te": P_te, "Y_te": Y_te, "M_te": M_te, "C_te": C_te,
    }


def eval_conformal_regimes(res):
    """Evaluate Split CP and strict t-h delayed Conformal PID across traffic regimes."""
    P_ca, Y_ca, M_ca = res["P_ca"], res["Y_ca"], res["M_ca"]
    P_te, Y_te, M_te, C_te = res["P_te"], res["Y_te"], res["M_te"], res["C_te"]
    T_te, H, N = P_te.shape

    out = {}
    for hi, h in enumerate(HORIZONS):
        # Residuals on Calib
        rc = np.abs(Y_ca[:, hi, :] - P_ca[:, hi, :])
        mc = M_ca[:, hi, :] > 0.5
        q_split = float(np.quantile(rc[mc], 1.0 - ALPHA))

        # Test residuals
        y = Y_te[:, hi, :]
        p = P_te[:, hi, :]
        m = M_te[:, hi, :] > 0.5
        err = np.abs(y - p)

        # Split CP coverage
        cov_split = (err <= q_split)

        # Strict t-h delayed Conformal PID (Angelopoulos et al., NeurIPS 2023)
        # Per-node online quantile tracker with delayed feedback at t - h
        eta = 0.05 * q_split  # standard learning rate scaled to residual magnitude
        q_pid = np.full((T_te, N), q_split, dtype=np.float32)
        q_cur = np.full(N, q_split, dtype=np.float32)
        for t in range(T_te):
            q_pid[t] = q_cur
            # Realize feedback ONLY from t - h (strict causal boundary!)
            t_fb = t - h
            if t_fb >= 0:
                valid_fb = m[t_fb]
                miss_fb = (err[t_fb] > q_pid[t_fb]).astype(np.float32)
                q_cur = np.where(valid_fb, np.maximum(0.5, q_cur + eta * (miss_fb - ALPHA)), q_cur)

        cov_pid = (err <= q_pid)

        # Regime masks on valid test targets
        free_m = m & (y > 55.0)
        trans_m = m & (y >= 25.0) & (y <= 55.0)
        cong_m = m & (y < 25.0)
        # Shockwave onset: currently free-flow (>55), drops to <45 with drop >= 15 mph
        shock_m = m & np.isfinite(C_te) & (C_te > 55.0) & (y < 45.0) & ((C_te - y) >= 15.0)

        def metrics_for(mask_r):
            cnt = int(mask_r.sum())
            if cnt == 0:
                return {"n": 0}
            return {
                "n": cnt,
                "mae_mph": float(err[mask_r].mean()),
                "split_cp_cov": float(cov_split[mask_r].mean()),
                "split_cp_width": float(2.0 * q_split),
                "pid_cov": float(cov_pid[mask_r].mean()),
                "pid_width": float(2.0 * q_pid[mask_r].mean()),
            }

        out[f"h{h}_{h*5}min"] = {
            "overall": metrics_for(m),
            "free_gt55": metrics_for(free_m),
            "transition_25_55": metrics_for(trans_m),
            "congested_lt25": metrics_for(cong_m),
            "shockwave_onset": metrics_for(shock_m),
        }
    return out


def main():
    set_seed(42)
    print(f"Running C04 Gate on device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    datasets = [
        ("Tennessee_I24_W", lambda: load_tennessee("I24_W"), 25),
        ("METR-LA", lambda: load_zenodo_csv("METR-LA", max_steps=8064), 15),
        ("PEMS-BAY", lambda: load_zenodo_csv("PEMS-BAY", max_steps=8064), 15),
    ]

    all_results = {"device": str(DEVICE), "datasets": {}}
    collapse_count = 0

    for name, loader, epochs in datasets:
        print(f"\n=== [{name}] Loading & Training Graph WaveNet ({epochs} epochs) ===")
        speed, mask, supports = loader()
        print(f"  Shape: T={speed.shape[0]}, N={speed.shape[1]}, valid={mask.mean()*100:.2f}%")
        res = train_and_predict(name, speed, mask, supports, epochs=epochs, batch_size=32)
        eval_res = eval_conformal_regimes(res)
        all_results["datasets"][name] = {
            "T": int(speed.shape[0]),
            "N": int(speed.shape[1]),
            "train_sec": round(res["train_sec"], 1),
            "best_val_mae": round(res["best_val_mae"], 3),
            "horizons": eval_res,
        }
        h12 = eval_res["h12_60min"]
        ov = h12["overall"]
        tr = h12["transition_25_55"]
        sh = h12["shockwave_onset"]
        print(f"  Trained in {res['train_sec']:.1f}s | Val MAE={res['best_val_mae']:.2f} mph")
        print(f"  [h=12, 60min] Overall:    MAE={ov['mae_mph']:.2f}, SplitCP={ov['split_cp_cov']*100:.1f}%, PID={ov['pid_cov']*100:.1f}% (W={ov['pid_width']:.1f})")
        print(f"  [h=12, 60min] Transition: MAE={tr['mae_mph']:.2f}, SplitCP={tr['split_cp_cov']*100:.1f}%, PID={tr['pid_cov']*100:.1f}% (n={tr['n']})")
        if sh["n"] > 0:
            print(f"  [h=12, 60min] ShockOnset: MAE={sh['mae_mph']:.2f}, SplitCP={sh['split_cp_cov']*100:.1f}%, PID={sh['pid_cov']*100:.1f}% (n={sh['n']})")
        if tr.get("pid_cov", 1.0) < 0.87:
            collapse_count += 1

    gate_verdict = "PASS_TO_C05_KW_BCRC" if collapse_count >= 2 else "STOP_H1_FALSIFIED"
    all_results["c04_gate_verdict"] = gate_verdict
    all_results["corridors_with_transition_collapse_lt87pct"] = collapse_count

    json_path = os.path.join(OUT_DIR, "c04_gate_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n=== C04 GATE VERDICT: {gate_verdict} ({collapse_count}/3 datasets < 87% PID coverage in Transition Regime) ===")
    print(f"Saved results to: {json_path}")


if __name__ == "__main__":
    main()
