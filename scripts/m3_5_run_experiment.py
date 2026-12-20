import os
import sys
import json
import time
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + ''
SCRIPT_DIR = os.path.join(PREP_DIR, "scripts")
M3_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_logs")
M35_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_5_logs")
os.makedirs(M35_LOGS, exist_ok=True)

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, M3_LOGS)
sys.path.insert(0, M35_LOGS)

from c04_stgnn_regime_collapse_gate import DEVICE, HORIZONS, L_IN, ALPHA, set_seed, norm_adj, load_tennessee
from m2_h1_falsification_gate import QuantileGraphWaveNet, pinball_loss
from m3_kw_bcrc_core import (
    run_split_cp, run_cqr, run_asymmetric_cqr, run_aci_delayed, run_conformal_pid,
    run_asymmetric_pid, run_asymmetric_cqr_pid, run_contina_adapted, run_cptc_adapted,
    run_corel_adapted, run_lwr_queue_warning, paired_block_test, holm_bonferroni
)
from m3_5_obs_aware_core import (
    compute_event_lwr_signals, run_obs_aware_bcrc, tune_human_threshold_on_calib,
    evaluate_m35, detect_test_shockwave_episodes
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class LazyTrafficDataset(Dataset):
    """Memory-efficient lazy sliding window dataset for full-length METR-LA (34k) and PEMS-BAY (52k)."""
    def __init__(self, speed, mask, t_start, t_end, mean_s, std_s):
        self.speed = speed
        self.mask = mask
        self.s_norm = np.where(mask > 0.5, (speed - mean_s) / std_s, 0.0).astype(np.float32)
        T, self.N = speed.shape
        tod = (np.arange(T) % 288) / 288.0 * 2.0 * np.pi
        self.sin_t = np.sin(tod).astype(np.float32)
        self.cos_t = np.cos(tod).astype(np.float32)
        max_h = max(HORIZONS)
        self.t_indices = np.arange(t_start + L_IN - 1, t_end - max_h, dtype=np.int32)

    def __len__(self):
        return len(self.t_indices)

    def __getitem__(self, idx):
        t = int(self.t_indices[idx])
        sl = slice(t - L_IN + 1, t + 1)
        x = np.stack([
            self.s_norm[sl].T,
            self.mask[sl].T,
            np.broadcast_to(self.sin_t[sl], (self.N, L_IN)),
            np.broadcast_to(self.cos_t[sl], (self.N, L_IN)),
        ], axis=0).astype(np.float32)
        y = np.nan_to_num(np.stack([self.speed[t + h] for h in HORIZONS], axis=0), nan=0.0).astype(np.float32)
        ym = np.stack([self.mask[t + h] for h in HORIZONS], axis=0).astype(np.float32)
        return x, y, ym


def load_full_dataset(ds_name):
    if ds_name.startswith("Tennessee_"):
        corr = ds_name.replace("Tennessee_", "")
        p = os.path.join(PREP_DIR, "data_processed", f"tennessee_r3_{corr}_5min.npz")
        d = np.load(p, allow_pickle=True)
        speed = d["speed"].astype(np.float32)
        volume = d["volume"].astype(np.float32)
        occupancy = d["occupancy"].astype(np.float32)
        mask = ((d["health_mask"] > 0) & np.isfinite(speed)).astype(np.float32)
        mps = d["mileposts"].astype(np.float64)
        _, _, supports = load_tennessee(corr)
        return {
            "speed": speed, "volume": volume, "occupancy": occupancy,
            "mask": mask, "mps": mps, "is_east": corr.endswith("_E"),
            "supports": supports, "full_lwr": True,
        }
    else:
        # FULL LENGTH (NO 8064 truncation!) -> >= 24 days Test for METR-LA, >= 36 days Test for PEMS-BAY!
        base = os.path.join(PREP_DIR, "data_external", "METR_LA_PEMS_BAY")
        df = pd.read_csv(os.path.join(base, f"{ds_name}.csv"), index_col=0)
        speed = df.to_numpy(dtype=np.float32)
        mask = (np.isfinite(speed) & (speed > 0.0)).astype(np.float32)
        speed = np.where(mask > 0.5, speed, np.nan).astype(np.float32)
        with open(os.path.join(base, f"adj_mx_{ds_name}.pkl"), "rb") as f:
            try:
                adj_data = pickle.load(f)
            except UnicodeDecodeError:
                f.seek(0)
                adj_data = pickle.load(f, encoding="latin1")
        A = np.asarray(adj_data[2] if isinstance(adj_data, (list, tuple)) and len(adj_data) >= 3 else adj_data, dtype=np.float32)
        return {
            "speed": speed, "volume": None, "occupancy": None,
            "mask": mask, "mps": None, "is_east": False,
            "supports": [norm_adj(A), norm_adj(A.T)], "full_lwr": False,
        }


def train_and_infer_lazy(speed, mask, supports, t_tr_end, t_va_start, t_va_end, t_ca_start, t_ca_end, t_te_start, t_te_end, mean_s, std_s, reweight_trans=1.0, epochs=12, batch_size=64):
    N = speed.shape[1]
    ds_tr = LazyTrafficDataset(speed, mask, 0, t_tr_end, mean_s, std_s)
    ds_va = LazyTrafficDataset(speed, mask, t_va_start, t_va_end, mean_s, std_s)
    ds_ca = LazyTrafficDataset(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
    ds_te = LazyTrafficDataset(speed, mask, t_te_start, t_te_end, mean_s, std_s)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)
    dl_ca = DataLoader(ds_ca, batch_size=batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0)

    sup_t = [torch.tensor(A, dtype=torch.float32, device=DEVICE) for A in supports]
    model = QuantileGraphWaveNet(N, in_dim=4, out_horizons=len(HORIZONS), channels=32, num_layers=4, supports=sup_t).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_val = float("inf")
    best_state = None
    for ep in range(epochs):
        model.train()
        for xb, yb, mb in dl_tr:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            wb = (1.0 + (reweight_trans - 1.0) * ((yb >= 25.0) & (yb <= 55.0)).float()) if reweight_trans > 1.0 else torch.ones_like(yb)
            out = model(xb) * std_s + mean_s
            q05, q50, q95 = out[:, :, 0, :], out[:, :, 1, :], out[:, :, 2, :]
            loss = pinball_loss(q50, yb, mb, wb, 0.50) + 0.5 * pinball_loss(q05, yb, mb, wb, 0.05) + 0.5 * pinball_loss(q95, yb, mb, wb, 0.95)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        vl_sum, vl_cnt = 0.0, 0.0
        with torch.no_grad():
            for xb, yb, mb in dl_va:
                xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
                q50 = (model(xb) * std_s + mean_s)[:, :, 1, :]
                vl_sum += float((torch.abs(q50 - yb) * mb).sum().item())
                vl_cnt += float(mb.sum().item())
        vmae = vl_sum / max(1.0, vl_cnt)
        if vmae < best_val:
            best_val = vmae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def infer_dl(dl, ds):
        qs, ys, ms = [], [], []
        with torch.no_grad():
            for xb, yb, mb in dl:
                xb = xb.to(DEVICE)
                qs.append((model(xb) * std_s + mean_s).cpu().numpy())
                ys.append(yb.numpy())
                ms.append(mb.numpy())
        return (
            np.concatenate(qs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(ms, axis=0),
            speed[ds.t_indices],
            ds.t_indices,
        )

    Q_ca, Y_ca, M_ca, C_ca, t_idx_ca = infer_dl(dl_ca, ds_ca)
    Q_te, Y_te, M_te, C_te, t_idx_te = infer_dl(dl_te, ds_te)
    return model, best_val, (Q_ca, Y_ca, M_ca, C_ca, t_idx_ca), (Q_te, Y_te, M_te, C_te, t_idx_te)


def calib_obj_leng(y_ca, m_ca, lo, hi, w_ref):
    mc = m_ca > 0.5
    mlo = (y_ca < lo).astype(np.float64)
    mhi = (y_ca > hi).astype(np.float64)
    w = np.maximum(0.0, hi - lo)
    alert = (lo < 45.0).astype(np.float64)
    churn = np.zeros_like(alert)
    churn[1:] = np.abs(alert[1:] - alert[:-1])
    return float((10.0 * mlo + 1.0 * mhi + 0.5 * (w / max(w_ref, 1.0)) + 0.3 * churn)[mc].mean())


def equal_budget_tune_m35(Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, A_sym, h, full_lwr):
    mc = M_ca > 0.5
    rc = np.abs(Y_ca - p_ca)
    q0 = float(np.quantile(rc[mc], 1.0 - ALPHA))
    w_ref = max(2.0 * q0, 1.0)

    e_cqr = np.maximum(q05_ca - Y_ca, Y_ca - q95_ca)
    q_cqr = float(np.quantile(e_cqr[mc], 1.0 - ALPHA))
    q_lo_cqr = float(np.quantile((q05_ca - Y_ca)[mc], 1.0 - ALPHA * (1.0 / 11.0)))
    q_hi_cqr = float(np.quantile((Y_ca - q95_ca)[mc], 1.0 - ALPHA * (10.0 / 11.0)))

    res_s = Y_ca - p_ca
    q_lo_pt = float(max(1.0, np.quantile(-res_s[mc], 1.0 - ALPHA * (1.0 / 11.0))))
    q_hi_pt = float(max(1.0, np.quantile(res_s[mc], 1.0 - ALPHA * (10.0 / 11.0))))
    q_calm = float(np.quantile(rc[mc], 0.75))
    q_vol = float(np.quantile(rc[mc], 0.95))

    best_aci = min([0.01, 0.025, 0.04, 0.06], key=lambda e: calib_obj_leng(Y_ca, M_ca, *run_aci_delayed(Y_ca, p_ca, M_ca, q0, h, eta_ratio=e), w_ref))
    pid_grid = [(0.02, 0.20, 0.05), (0.03, 0.30, 0.05), (0.03, 0.30, 0.12), (0.04, 0.45, 0.10)]
    best_pid = min(pid_grid, key=lambda pr: calib_obj_leng(Y_ca, M_ca, *run_conformal_pid(Y_ca, p_ca, M_ca, q0, h, eta_ratio=pr[0], c_sat=pr[1], gamma_d=pr[2]), w_ref))
    apid_grid = [(0.02, 0.15), (0.03, 0.25), (0.04, 0.25), (0.05, 0.35)]
    best_apid = min(apid_grid, key=lambda pr: calib_obj_leng(Y_ca, M_ca, *run_asymmetric_pid(Y_ca, p_ca, M_ca, q_lo_pt, q_hi_pt, h, eta_ratio=pr[0], c_sat=pr[1]), w_ref))
    acqr_pid_grid = [(0.02, 0.15), (0.03, 0.25), (0.04, 0.25), (0.05, 0.35)]
    best_acqr_pid = min(acqr_pid_grid, key=lambda pr: calib_obj_leng(Y_ca, M_ca, *run_asymmetric_cqr_pid(Y_ca, q05_ca, q95_ca, M_ca, q_lo_cqr, q_hi_cqr, h, eta_ratio=pr[0], c_sat=pr[1]), w_ref))

    best_contina = min([0.01, 0.025, 0.04, 0.06], key=lambda e: calib_obj_leng(Y_ca, M_ca, *run_contina_adapted(Y_ca, p_ca, M_ca, q0, h, eta_ratio=e), w_ref))
    best_cptc = min([0.01, 0.025, 0.04, 0.06], key=lambda e: calib_obj_leng(Y_ca, M_ca, *run_cptc_adapted(Y_ca, p_ca, M_ca, q_calm, q_vol, h, eta_ratio=e), w_ref))
    best_corel = min([0.01, 0.025, 0.04, 0.06], key=lambda e: calib_obj_leng(Y_ca, M_ca, *run_corel_adapted(Y_ca, p_ca, M_ca, A_sym, q0, h, eta_ratio=e), w_ref))

    # Equal-budget (4 configs) for Obs_Aware_BCRC event feedforward on Full-LWR; on v-Only uses base Asymmetric_CQR_PID!
    base_e, base_c = best_acqr_pid
    if full_lwr:
        ev_grid = [(4.0, 0.20), (8.0, 0.35), (12.0, 0.50), (16.0, 0.65)]
        def ev_obj(cfg):
            lo, hi, _ = run_obs_aware_bcrc(Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, q_lo_cqr, q_hi_cqr, h, eta_ratio=base_e, c_sat=base_c, gamma_event=cfg[0], gamma_drop=cfg[1], use_event_ff=True)
            return calib_obj_leng(Y_ca, M_ca, lo, hi, w_ref)
        best_ev = min(ev_grid, key=ev_obj)
    else:
        best_ev = (0.0, 0.0)

    # Tune threshold-triggered human gate strictly on Calib!
    lo_ca_obs, hi_ca_obs, rs_ca_obs = run_obs_aware_bcrc(
        Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, q_lo_cqr, q_hi_cqr, h,
        eta_ratio=base_e, c_sat=base_c, gamma_event=best_ev[0], gamma_drop=best_ev[1], use_event_ff=full_lwr
    )
    theta_hum = tune_human_threshold_on_calib(Y_ca, M_ca, lo_ca_obs, hi_ca_obs, rs_ca_obs, w_ref)

    return {
        "q0": q0, "w_ref": w_ref, "q_cqr": q_cqr,
        "q_lo_cqr": q_lo_cqr, "q_hi_cqr": q_hi_cqr,
        "q_lo_pt": q_lo_pt, "q_hi_pt": q_hi_pt,
        "q_calm": q_calm, "q_vol": q_vol,
        "aci_eta": best_aci, "pid_cfg": best_pid, "apid_cfg": best_apid,
        "acqr_pid_cfg": best_acqr_pid, "contina_eta": best_contina,
        "cptc_eta": best_cptc, "corel_eta": best_corel,
        "obs_ev_cfg": best_ev, "theta_hum": theta_hum,
    }


def run_m35_leakage_sentinel(ds_name, pkg, model, mean_s, std_s, t_te_start, t_te_end, tuned):
    """Bit-exact FUTURE_NAN & FUTURE_EXTREME_9999 sentinel on Obs_Aware_BCRC (and CF2_ReverseDir on Full-LWR)."""
    h = 12
    hi = HORIZONS.index(h)
    ds_base = LazyTrafficDataset(pkg["speed"], pkg["mask"], t_te_start, t_te_end, mean_s, std_s)
    # Check 2 arbitrary test steps (at step 100 and 250 within Test, fast online batch_size=1)
    check_ks = [min(80, len(ds_base) - 5), min(200, len(ds_base) - 2)]
    max_k = max(check_ks)

    def pred_prefix(ds_obj, upto_k):
        qs, ys, ms = [], [], []
        model.eval()
        with torch.no_grad():
            for i in range(upto_k + 1):
                x, y, m = ds_obj[i]
                xb = torch.from_numpy(x[None, ...]).to(DEVICE)
                qs.append((model(xb) * std_s + mean_s).cpu().numpy()[0, hi])
                ys.append(y[hi])
                ms.append(m[hi])
        return np.stack(qs, axis=0), np.stack(ys, axis=0), np.stack(ms, axis=0)

    Q_b, Y_b, M_b = pred_prefix(ds_base, max_k)
    t_idx_sub = ds_base.t_indices[:max_k + 1]
    if pkg["full_lwr"]:
        se, dd, dm = compute_event_lwr_signals(pkg["speed"], pkg["volume"], pkg["occupancy"], pkg["mask"], pkg["mps"], pkg["is_east"], h, mode="full_lwr")
        se_b, dd_b, dm_b = se[t_idx_sub], dd[t_idx_sub], dm[t_idx_sub]
    else:
        se_b, dd_b, dm_b = None, None, None

    base_e, base_c = tuned["acqr_pid_cfg"]
    ev_g, ev_d = tuned["obs_ev_cfg"]
    lo_b, hi_b, rs_b = run_obs_aware_bcrc(Y_b, Q_b[:, 0], Q_b[:, 1], Q_b[:, 2], M_b, se_b, dd_b, dm_b, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"])

    max_diff = 0.0
    for pert_mode in ["FUTURE_NAN", "FUTURE_EXTREME_9999"]:
        for k in check_ks:
            t_raw = int(ds_base.t_indices[k])
            sp_p = pkg["speed"].copy()
            mk_p = pkg["mask"].copy()
            if pert_mode == "FUTURE_NAN":
                sp_p[t_raw + 1:] = np.nan
                mk_p[t_raw + 1:] = 0.0
            else:
                sp_p[t_raw + 1:] = 9999.0
                mk_p[t_raw + 1:] = 1.0

            ds_p = LazyTrafficDataset(sp_p, mk_p, t_te_start, t_te_end, mean_s, std_s)
            Q_p, Y_p, M_p = pred_prefix(ds_p, k)
            if pkg["full_lwr"]:
                vp = pkg["volume"].copy()
                op = pkg["occupancy"].copy()
                vp[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                op[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                sep, ddp, dmp = compute_event_lwr_signals(sp_p, vp, op, mk_p, pkg["mps"], pkg["is_east"], h, mode="full_lwr")
                se_p, dd_p, dm_p = sep[ds_p.t_indices[:k + 1]], ddp[ds_p.t_indices[:k + 1]], dmp[ds_p.t_indices[:k + 1]]
            else:
                se_p, dd_p, dm_p = None, None, None

            lo_p, hi_p, rs_p = run_obs_aware_bcrc(Y_p, Q_p[:, 0], Q_p[:, 1], Q_p[:, 2], M_p, se_p, dd_p, dm_p, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"])
            max_diff = max(
                max_diff,
                float(np.max(np.abs(lo_b[k] - lo_p[k]))),
                float(np.max(np.abs(hi_b[k] - hi_p[k]))),
                float(np.max(np.abs(rs_b[k] - rs_p[k]))),
            )
    return {"dataset": ds_name, "overall_max_abs_diff": max_diff, "PASS_ZERO_LEAKAGE": bool(max_diff == 0.0)}


def main():
    set_seed(42)
    t_all = time.time()
    print(f"=== Phase M3.5 (Obs-Aware BCRC + Full-Length Multi-Day Blocks) on {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

    dataset_specs = [
        ("Tennessee_I24_W", 20, 32),
        ("Tennessee_I24_E", 20, 32),
        ("METR-LA", 10, 64),
        ("PEMS-BAY", 10, 64),
    ]

    sentinel_all = []
    main_comp = {}
    abl_cf_all = {}
    # Store I24_W + I24_E episode vectors for merged 37-episode (test-split) shockwave analysis
    i24_merged_ep = {"GWNet_Std": {}, "GWNet_5xTrans": {}}

    for ds_name, epochs, bsz in dataset_specs:
        t0 = time.time()
        pkg = load_full_dataset(ds_name)
        speed, mask, supports = pkg["speed"], pkg["mask"], pkg["supports"]
        T, N = speed.shape
        max_h = max(HORIZONS)
        t_tr_end = int(T * 0.60)
        t_va_start = t_tr_end + max_h
        t_va_end = int(T * 0.70)
        t_ca_start = t_va_end + max_h
        t_ca_end = int(T * 0.80)
        t_te_start = t_ca_end + max_h
        t_te_end = T

        print(f"\n==================== [{ds_name}] T={T} ({T/288:.1f} days), N={N}, Test={(t_te_end-t_te_start)/288:.1f} days ====================")
        tr_valid = speed[:t_tr_end][mask[:t_tr_end] > 0.5]
        mean_s = float(np.mean(tr_valid))
        std_s = float(np.std(tr_valid) + 1e-6)
        A_sym = norm_adj(0.5 * (supports[0] + supports[1]))

        main_comp[ds_name] = {}
        abl_cf_all[ds_name] = {}

        for mtag, rew in [("GWNet_Std", 1.0), ("GWNet_5xTrans", 5.0)]:
            set_seed(42)
            model, vmae, ca_pack, te_pack = train_and_infer_lazy(
                speed, mask, supports, t_tr_end, t_va_start, t_va_end, t_ca_start, t_ca_end, t_te_start, t_te_end,
                mean_s, std_s, reweight_trans=rew, epochs=epochs, batch_size=bsz
            )
            Q_ca, Y_ca, M_ca, C_ca, t_idx_ca = ca_pack
            Q_te, Y_te, M_te, C_te, t_idx_te = te_pack
            print(f"  [{ds_name} | {mtag}] Val MAE = {vmae:.3f} mph")

            main_comp[ds_name][mtag] = {"val_mae_mph": round(vmae, 4), "horizons": {}}
            abl_cf_all[ds_name][mtag] = {"horizons": {}}

            for hi, h in enumerate(HORIZONS):
                q05_ca, p_ca, q95_ca = Q_ca[:, hi, 0, :], Q_ca[:, hi, 1, :], Q_ca[:, hi, 2, :]
                q05_te, p_te, q95_te = Q_te[:, hi, 0, :], Q_te[:, hi, 1, :], Q_te[:, hi, 2, :]
                y_ca, m_ca = Y_ca[:, hi, :], M_ca[:, hi, :]
                y_te, m_te = Y_te[:, hi, :], M_te[:, hi, :]

                if pkg["full_lwr"]:
                    se_all, dd_all, dm_all = compute_event_lwr_signals(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h, mode="full_lwr")
                    se_ca, dd_ca, dm_ca = se_all[t_idx_ca], dd_all[t_idx_ca], dm_all[t_idx_ca]
                    se_te, dd_te, dm_te = se_all[t_idx_te], dd_all[t_idx_te], dm_all[t_idx_te]
                    ep_masks = detect_test_shockwave_episodes(y_te, C_te, m_te, min_sep_steps=12)
                else:
                    se_ca = dd_ca = dm_ca = se_te = dd_te = dm_te = None
                    ep_masks = None

                tuned = equal_budget_tune_m35(y_ca, q05_ca, p_ca, q95_ca, m_ca, se_ca, dd_ca, dm_ca, A_sym, h, pkg["full_lwr"])
                w_ref = tuned["w_ref"]

                if mtag == "GWNet_Std" and h == 12:
                    sent = run_m35_leakage_sentinel(ds_name, pkg, model, mean_s, std_s, t_te_start, t_te_end, tuned)
                    sentinel_all.append(sent)
                    print(f"  [M3.5 Sentinel {ds_name}] max_abs_diff={sent['overall_max_abs_diff']} | PASS={sent['PASS_ZERO_LEAKAGE']}")

                # Run all 12 methods
                base_e, base_c = tuned["acqr_pid_cfg"]
                ev_g, ev_d = tuned["obs_ev_cfg"]
                lo_obs, hi_obs, rs_obs = run_obs_aware_bcrc(
                    y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h,
                    eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"]
                )

                p_e, p_c, p_g = tuned["pid_cfg"]
                m_outs = {
                    "Split_CP": (*run_split_cp(p_te, tuned["q0"]), None, "none"),
                    "CQR": (*run_cqr(q05_te, q95_te, tuned["q_cqr"]), None, "none"),
                    "ACI_Delayed": (*run_aci_delayed(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=tuned["aci_eta"]), None, "none"),
                    "Conformal_PID": (*run_conformal_pid(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=p_e, c_sat=p_c, gamma_d=p_g), None, "none"),
                    "Asymmetric_PID": (*run_asymmetric_pid(y_te, p_te, m_te, tuned["q_lo_pt"], tuned["q_hi_pt"], h, eta_ratio=tuned["apid_cfg"][0], c_sat=tuned["apid_cfg"][1]), None, "none"),
                    "Asymmetric_CQR": (*run_asymmetric_cqr(q05_te, q95_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"]), None, "none"),
                    "Asymmetric_CQR_PID": (*run_asymmetric_cqr_pid(y_te, q05_te, q95_te, m_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c), None, "none"),
                    "CONTINA": (*run_contina_adapted(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=tuned["contina_eta"]), None, "none"),
                    "CPTC": (*run_cptc_adapted(y_te, p_te, m_te, tuned["q_calm"], tuned["q_vol"], h, eta_ratio=tuned["cptc_eta"]), None, "none"),
                    "CoRel": (*run_corel_adapted(y_te, p_te, m_te, A_sym, tuned["q0"], h, eta_ratio=tuned["corel_eta"]), None, "none"),
                    "Obs_Aware_BCRC": (lo_obs, hi_obs, rs_obs, "threshold"),
                }
                if pkg["full_lwr"]:
                    m_outs["LWR_Queue_Warning"] = (*run_lwr_queue_warning(C_te, se_te, tuned["q0"]), se_te, "none")

                evals, bvecs = {}, {}
                for mname, (lo_a, hi_a, rs_a, gm) in m_outs.items():
                    ev, bv = evaluate_m35(y_te, p_te, m_te, C_te, lo_a, hi_a, w_ref, risk_score=rs_a, gate_mode=gm, theta_hum=tuned["theta_hum"], episode_masks=ep_masks)
                    evals[mname] = ev
                    bvecs[mname] = bv
                if not pkg["full_lwr"]:
                    evals["LWR_Queue_Warning"] = {"status": "N/A (no q/o)"}

                raw_p, deltas = {}, {}
                obs_bv = bvecs["Obs_Aware_BCRC"]["L_eng_net"]
                for mname in m_outs:
                    if mname == "Obs_Aware_BCRC":
                        continue
                    pv, dl = paired_block_test(obs_bv, bvecs[mname]["L_eng_net"])
                    raw_p[mname] = pv
                    deltas[mname] = round(dl, 4)
                adj_p = holm_bonferroni(raw_p)

                main_comp[ds_name][mtag]["horizons"][f"h{h}_{h*5}min"] = {
                    "w_ref_split_cp": round(w_ref, 3),
                    "n_test_blocks": evals["Obs_Aware_BCRC"]["n_blocks"],
                    "theta_hum": round(float(tuned["theta_hum"]), 4),
                    "methods": evals,
                    "stats_ObsAware_vs_baselines_L_eng_net": {
                        k: {"p_raw": round(raw_p[k], 5), "p_holm": adj_p[k], "cliffs_delta": deltas[k]} for k in raw_p
                    },
                }

                # H3 Ablations (Abl1-Abl5) & H4 Counterfactuals (CF1/CF2/CF3/CF5/CF6 on Full-LWR) for h=6, 12
                if h in (6, 12):
                    ab_ev = {"Obs_Aware_BCRC": evals["Obs_Aware_BCRC"]}
                    ab_bv = {"Obs_Aware_BCRC": bvecs["Obs_Aware_BCRC"]}

                    # Abl1: no EventShockFF (pure base + threshold gate)
                    lo1, hi1, rs1 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, use_event_ff=False)
                    ab_ev["Abl1_no_EventShockFF"], ab_bv["Abl1_no_EventShockFF"] = evaluate_m35(y_te, p_te, m_te, C_te, lo1, hi1, w_ref, risk_score=rs1, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    # Abl2: Symmetric split
                    lo2, hi2, rs2 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_cqr"], tuned["q_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"], use_asymmetric=False)
                    ab_ev["Abl2_SymmetricSplit"], ab_bv["Abl2_SymmetricSplit"] = evaluate_m35(y_te, p_te, m_te, C_te, lo2, hi2, w_ref, risk_score=rs2, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    # Abl3: Static Calib (no online t-h updates)
                    lo3, hi3, rs3 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"], use_online_calib=False)
                    ab_ev["Abl3_StaticCalib"], ab_bv["Abl3_StaticCalib"] = evaluate_m35(y_te, p_te, m_te, C_te, lo3, hi3, w_ref, risk_score=rs3, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    # Abl4: no Human Gate
                    ab_ev["Abl4_no_HumanGate"], ab_bv["Abl4_no_HumanGate"] = evaluate_m35(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="none", episode_masks=ep_masks)

                    # Abl5: M3 legacy Unconditional Top-5%
                    ab_ev["Abl5_UnconditionalTop5"], ab_bv["Abl5_UnconditionalTop5"] = evaluate_m35(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="unconditional5", episode_masks=ep_masks)

                    # H4 Counterfactuals on Full-LWR corridors (I24_W, I24_E)
                    if pkg["full_lwr"]:
                        for cf_m in ["CF1_RemoveShock", "CF2_ReverseDir", "CF3_ShuffleDist", "CF5_FixedWaveSpeed", "CF6_DataDrivenLag"]:
                            sec, ddc, dmc = compute_event_lwr_signals(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h, mode=cf_m)
                            loc, hic, rsc = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, sec[t_idx_te], ddc[t_idx_te], dmc[t_idx_te], tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=True)
                            ab_ev[cf_m], ab_bv[cf_m] = evaluate_m35(y_te, p_te, m_te, C_te, loc, hic, w_ref, risk_score=rsc, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                        # Accumulate episode vectors for merged I24_W + I24_E analysis
                        hk = f"h{h}_{h*5}min"
                        if hk not in i24_merged_ep[mtag]:
                            i24_merged_ep[mtag][hk] = {}
                        for kname, bv in ab_bv.items():
                            if kname not in i24_merged_ep[mtag][hk]:
                                i24_merged_ep[mtag][hk][kname] = {"ep_L_eng_net": [], "ep_shock_cov": []}
                            i24_merged_ep[mtag][hk][kname]["ep_L_eng_net"].extend(bv["ep_L_eng_net"].tolist())
                            i24_merged_ep[mtag][hk][kname]["ep_shock_cov"].extend(bv["ep_shock_cov"].tolist())

                    rp_l, dl_l, rp_s, dl_s = {}, {}, {}, {}
                    for kname in ab_ev:
                        if kname == "Obs_Aware_BCRC":
                            continue
                        p1, d1 = paired_block_test(ab_bv["Obs_Aware_BCRC"]["L_eng_net"], ab_bv[kname]["L_eng_net"])
                        p2, d2 = paired_block_test(ab_bv["Obs_Aware_BCRC"]["shock_cov"], ab_bv[kname]["shock_cov"])
                        rp_l[kname], dl_l[kname] = p1, round(d1, 4)
                        rp_s[kname], dl_s[kname] = p2, round(d2, 4)
                    adj_l = holm_bonferroni(rp_l)
                    adj_s = holm_bonferroni(rp_s)

                    abl_cf_all[ds_name][mtag]["horizons"][f"h{h}_{h*5}min"] = {
                        "variants": ab_ev,
                        "stats_vs_ObsAware_L_eng_net": {k: {"p_raw": round(rp_l[k], 5), "p_holm": adj_l[k], "cliffs_delta": dl_l[k]} for k in rp_l},
                        "stats_vs_ObsAware_shock_cov": {k: {"p_raw": round(rp_s[k], 5), "p_holm": adj_s[k], "cliffs_delta": dl_s[k]} for k in rp_s},
                    }

                if h == 12:
                    o_m = evals["Obs_Aware_BCRC"]
                    a_m = evals["Asymmetric_CQR_PID"]
                    c_m = evals["CQR"]
                    ap_m = evals["Asymmetric_PID"]
                    a4_m = abl_cf_all[ds_name][mtag]["horizons"]["h12_60min"]["variants"]["Abl4_no_HumanGate"]
                    a5_m = abl_cf_all[ds_name][mtag]["horizons"]["h12_60min"]["variants"]["Abl5_UnconditionalTop5"]
                    print(
                        f"    [{mtag} h=12 | {o_m['n_blocks']} blk] L_eng_net: ObsAware={o_m['L_eng_net']['val']:.4f} (util={o_m['human_budget_util']*100:.2f}%, ROI={o_m['review_roi']:.2f}) | "
                        f"AsymCQR_PID={a_m['L_eng_net']['val']:.4f} (p_holm={adj_p['Asymmetric_CQR_PID']}, d={deltas['Asymmetric_CQR_PID']}) | "
                        f"Abl4={a4_m['L_eng_net']['val']:.4f} | Abl5={a5_m['L_eng_net']['val']:.4f} | "
                        f"ShkCov: Obs={o_m['shock_onset_cov']['val']*100:.1f}% vs CQR={c_m['shock_onset_cov']['val']*100:.1f}% | W: Obs={o_m['mean_width_mph']['val']:.2f} vs AsymPID={ap_m['mean_width_mph']['val']:.2f}"
                    )

        print(f"Done [{ds_name}] in {time.time()-t0:.1f}s")

    # Compute Merged I24_W + I24_E Shockwave-Episode-Level Tests
    i24_ep_summary = {}
    for mtag in ("GWNet_Std", "GWNet_5xTrans"):
        i24_ep_summary[mtag] = {}
        for hk, vmap in i24_merged_ep[mtag].items():
            full_l = np.array(vmap["Obs_Aware_BCRC"]["ep_L_eng_net"], dtype=np.float64)
            full_s = np.array(vmap["Obs_Aware_BCRC"]["ep_shock_cov"], dtype=np.float64)
            n_ep = int(np.isfinite(full_l).sum())
            rp_l, dl_l, rp_s, dl_s, means = {}, {}, {}, {}, {}
            for kname, dvec in vmap.items():
                vl = np.array(dvec["ep_L_eng_net"], dtype=np.float64)
                vs = np.array(dvec["ep_shock_cov"], dtype=np.float64)
                means[kname] = {
                    "ep_L_eng_net_mean": round(float(np.nanmean(vl)), 4) if np.any(np.isfinite(vl)) else None,
                    "ep_shock_cov_mean": round(float(np.nanmean(vs)), 4) if np.any(np.isfinite(vs)) else None,
                }
                if kname != "Obs_Aware_BCRC":
                    p1, d1 = paired_block_test(full_l, vl)
                    p2, d2 = paired_block_test(full_s, vs)
                    rp_l[kname], dl_l[kname] = p1, round(d1, 4)
                    rp_s[kname], dl_s[kname] = p2, round(d2, 4)
            adj_l = holm_bonferroni(rp_l)
            adj_s = holm_bonferroni(rp_s)
            i24_ep_summary[mtag][hk] = {
                "n_independent_test_episodes": n_ep,
                "means": means,
                "stats_ep_L_eng_net": {k: {"p_raw": round(rp_l[k], 5), "p_holm": adj_l[k], "cliffs_delta": dl_l[k]} for k in rp_l},
                "stats_ep_shock_cov": {k: {"p_raw": round(rp_s[k], 5), "p_holm": adj_s[k], "cliffs_delta": dl_s[k]} for k in rp_s},
            }

    # Save Deliverables 1, 2, 3
    with open(os.path.join(M35_LOGS, "m3_5_leakage_sentinel.json"), "w", encoding="utf-8") as f:
        json.dump({"ALL_DATASETS_PASS": all(s["PASS_ZERO_LEAKAGE"] for s in sentinel_all), "datasets": sentinel_all}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M35_LOGS, "m3_5_main_comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"datasets": main_comp, "i24_merged_shockwave_episodes": i24_ep_summary}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M35_LOGS, "m3_5_ablation_counterfactual.json"), "w", encoding="utf-8") as f:
        json.dump({"datasets": abl_cf_all, "i24_merged_shockwave_episodes": i24_ep_summary}, f, indent=2, ensure_ascii=False)

    # Write clean m3_5_summary_report.md
    md = ["# Phase M3.5（Obs-Aware BCRC 最小收口重构与可观测性边界定稿实验）原始结果报告", ""]
    md.append("## 一、全数据集位级防泄漏哨兵（`m3_5_leakage_sentinel.json`）")
    for s in sentinel_all:
        md.append(f"- `{s['dataset']}`: `overall_max_abs_diff = {s['overall_max_abs_diff']}` | `PASS = {s['PASS_ZERO_LEAKAGE']}`")
    md.append("")
    md.append("## 二、主对照表（$h=12$ = 60 min；全长多日分块，完整 $h=3,6,12$ 见 `m3_5_main_comparison.json`）")
    for ds_name, dm in main_comp.items():
        for mtag, mv in dm.items():
            hv = mv["horizons"]["h12_60min"]
            md.append(f"### {ds_name} | {mtag} ($n_{{\\text{{blocks}}}}={hv['n_test_blocks']}$, $W_{{\\text{{ref}}}}={hv['w_ref_split_cp']}$ mph)")
            md.append("| 方法 | OvCov | ExPostTr | ExAnteHR | DnMissTr | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ [95% CI] | $p_{\\text{holm}}$ / Cliff $\\delta$ | 核验率 / ROI |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            st_map = hv["stats_ObsAware_vs_baselines_L_eng_net"]
            for mname, ev in hv["methods"].items():
                if "status" in ev:
                    md.append(f"| `{mname}` | N/A | N/A | N/A | N/A | N/A | N/A | {ev['status']} | — | — |")
                    continue
                def f1(k):
                    v = ev[k]["val"]
                    return f"{v*100:.1f}%" if v is not None else "N/A"
                ln = ev["L_eng_net"]
                ln_s = f"{ln['val']:.4f} [{ln['ci95'][0]:.4f},{ln['ci95'][1]:.4f}]"
                st_s = "—" if mname == "Obs_Aware_BCRC" else f"{st_map[mname]['p_holm']:.4f} / {st_map[mname]['cliffs_delta']:+.2f}"
                md.append(f"| `{mname}` | {f1('overall_cov')} | {f1('expost_transition_cov')} | {f1('exante_highrisk_cov')} | {f1('downside_miss_rate_expost_trans')} | {f1('shock_onset_cov')} | {ev['mean_width_mph']['val']:.2f} | {ln_s} | {st_s} | {ev['human_budget_util']*100:.2f}% / {ev['review_roi']:.2f} |")
            md.append("")

    md.append("## 三、H3 消融（Abl1–Abl5）与 H4 物理反事实（CF1–CF6）（`GWNet_Std`, $h=12$）")
    for ds_name, dm in abl_cf_all.items():
        hv = dm["GWNet_Std"]["horizons"]["h12_60min"]
        md.append(f"### {ds_name} | GWNet_Std ($h=12$)")
        md.append("| 变体 | ExPostTr | ExAnteHR | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ | $p_{\\text{holm}}$ / $\\delta$ ($\\mathcal{L}_{\\text{eng}}$) | $p_{\\text{holm}}$ / $\\delta$ (ShkCov) | 核验率 / ROI |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        sl = hv["stats_vs_ObsAware_L_eng_net"]
        ss = hv["stats_vs_ObsAware_shock_cov"]
        for vname, ev in hv["variants"].items():
            def f1(k):
                v = ev[k]["val"]
                return f"{v*100:.1f}%" if v is not None else "N/A"
            s1 = "—" if vname == "Obs_Aware_BCRC" else f"{sl[vname]['p_holm']:.4f} / {sl[vname]['cliffs_delta']:+.2f}"
            s2 = "—" if vname == "Obs_Aware_BCRC" else f"{ss[vname]['p_holm']:.4f} / {ss[vname]['cliffs_delta']:+.2f}"
            md.append(f"| `{vname}` | {f1('expost_transition_cov')} | {f1('exante_highrisk_cov')} | {f1('shock_onset_cov')} | {ev['mean_width_mph']['val']:.2f} | {ev['L_eng_net']['val']:.4f} | {s1} | {s2} | {ev['human_budget_util']*100:.2f}% / {ev['review_roi']:.2f} |")
        md.append("")

    md.append("## 四、I-24 双走廊（I24_W + I24_E）合并独立激波回合级检验表")
    for mtag in ("GWNet_Std", "GWNet_5xTrans"):
        for hk in ("h6_30min", "h12_60min"):
            ep = i24_ep_summary[mtag][hk]
            md.append(f"### I24_W+E Merged | {mtag} | {hk} ($n_{{\\text{{episodes}}}}={ep['n_independent_test_episodes']}$)")
            md.append("| 变体 | 回合均值 $\\mathcal{L}_{\\text{eng,net}}$ | 回合均值 ShkCov | $p_{\\text{raw}}$ / $p_{\\text{holm}}$ / $\\delta$ ($\\mathcal{L}_{\\text{eng}}$) | $p_{\\text{raw}}$ / $p_{\\text{holm}}$ / $\\delta$ (ShkCov) |")
            md.append("| :--- | :---: | :---: | :---: | :---: |")
            for kname, mn in ep["means"].items():
                sc_s = f"{mn['ep_shock_cov_mean']*100:.1f}%" if mn["ep_shock_cov_mean"] is not None else "N/A"
                if kname == "Obs_Aware_BCRC":
                    s1, s2 = "—", "—"
                else:
                    a = ep["stats_ep_L_eng_net"][kname]
                    b = ep["stats_ep_shock_cov"][kname]
                    s1 = f"{a['p_raw']:.4f} / {a['p_holm']:.4f} / {a['cliffs_delta']:+.2f}"
                    s2 = f"{b['p_raw']:.4f} / {b['p_holm']:.4f} / {b['cliffs_delta']:+.2f}"
                md.append(f"| `{kname}` | {mn['ep_L_eng_net_mean']:.4f} | {sc_s} | {s1} | {s2} |")
            md.append("")

    with open(os.path.join(M35_LOGS, "m3_5_summary_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\n=== Phase M3.5 ALL DONE in {time.time()-t_all:.1f}s | Outputs in: {M35_LOGS} ===")


if __name__ == "__main__":
    main()
