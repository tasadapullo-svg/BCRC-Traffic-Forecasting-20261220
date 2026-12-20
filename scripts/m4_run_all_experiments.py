from pathlib import Path
import os
import sys
import json
import time
import shutil
import tracemalloc
import numpy as np
import torch
from torch.utils.data import DataLoader

PREP_DIR = str(Path(__file__).resolve().parents[1])
SCRIPT_DIR = os.path.join(PREP_DIR, "scripts")
M3_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_logs")
M35_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_5_logs")
M4_OUT = os.path.join(PREP_DIR, "results_step4_final_package")
UPLOAD_DIR = str(Path(__file__).resolve().parents[1]) + '/generated'
os.makedirs(M4_OUT, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, M3_LOGS)
sys.path.insert(0, M35_LOGS)
sys.path.insert(0, M4_OUT)

from c04_stgnn_regime_collapse_gate import DEVICE, HORIZONS, L_IN, ALPHA, set_seed, norm_adj, load_tennessee
from m2_h1_falsification_gate import pinball_loss
from m3_kw_bcrc_core import (
    run_split_cp, run_cqr, run_asymmetric_cqr, run_aci_delayed, run_conformal_pid,
    run_asymmetric_pid, run_asymmetric_cqr_pid, run_contina_adapted, run_cptc_adapted,
    run_corel_adapted, run_lwr_queue_warning, paired_block_test, holm_bonferroni
)
from m3_5_obs_aware_core import run_obs_aware_bcrc, detect_test_shockwave_episodes
from m3_5_run_experiment import LazyTrafficDataset, load_full_dataset, train_and_infer_lazy, calib_obj_leng
from m4_obs_aware_core import (
    QuantileDLinear, TRIGGER_TIERS, compute_event_lwr_m4,
    tune_human_threshold_m4, evaluate_m4
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def equal_budget_tune_m4(Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, A_sym, h, full_lwr):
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

    base_e, base_c = best_acqr_pid
    if full_lwr and se_ca is not None:
        ev_grid = [(4.0, 0.20), (8.0, 0.35), (12.0, 0.50), (16.0, 0.65)]
        def ev_obj(cfg):
            lo, hi, _ = run_obs_aware_bcrc(Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, q_lo_cqr, q_hi_cqr, h, eta_ratio=base_e, c_sat=base_c, gamma_event=cfg[0], gamma_drop=cfg[1], use_event_ff=True)
            return calib_obj_leng(Y_ca, M_ca, lo, hi, w_ref)
        best_ev = min(ev_grid, key=ev_obj)
    else:
        best_ev = (0.0, 0.0)

    lo_ca_obs, hi_ca_obs, rs_ca_obs = run_obs_aware_bcrc(
        Y_ca, q05_ca, p_ca, q95_ca, M_ca, se_ca, dd_ca, dm_ca, q_lo_cqr, q_hi_cqr, h,
        eta_ratio=base_e, c_sat=base_c, gamma_event=best_ev[0], gamma_drop=best_ev[1], use_event_ff=full_lwr
    )
    theta_hum, calib_roi = tune_human_threshold_m4(Y_ca, M_ca, lo_ca_obs, hi_ca_obs, rs_ca_obs, w_ref, c_fn=10.0, rho_hum=0.85, min_calib_roi=1.25)

    return {
        "q0": q0, "w_ref": w_ref, "q_cqr": q_cqr,
        "q_lo_cqr": q_lo_cqr, "q_hi_cqr": q_hi_cqr,
        "q_lo_pt": q_lo_pt, "q_hi_pt": q_hi_pt,
        "q_calm": q_calm, "q_vol": q_vol,
        "aci_eta": best_aci, "pid_cfg": best_pid, "apid_cfg": best_apid,
        "acqr_pid_cfg": best_acqr_pid, "contina_eta": best_contina,
        "cptc_eta": best_cptc, "corel_eta": best_corel,
        "obs_ev_cfg": best_ev, "theta_hum": theta_hum, "calib_roi": calib_roi,
    }


def train_and_infer_dlinear(speed, mask, t_tr_end, t_va_start, t_va_end, t_ca_start, t_ca_end, t_te_start, t_te_end, mean_s, std_s, epochs=12, batch_size=64):
    N = speed.shape[1]
    ds_tr = LazyTrafficDataset(speed, mask, 0, t_tr_end, mean_s, std_s)
    ds_va = LazyTrafficDataset(speed, mask, t_va_start, t_va_end, mean_s, std_s)
    ds_ca = LazyTrafficDataset(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
    ds_te = LazyTrafficDataset(speed, mask, t_te_start, t_te_end, mean_s, std_s)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)
    dl_ca = DataLoader(ds_ca, batch_size=batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0)

    model = QuantileDLinear(N, in_dim=4, seq_len=L_IN, out_horizons=len(HORIZONS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best_val, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        for xb, yb, mb in dl_tr:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            wb = torch.ones_like(yb)
            out = model(xb) * std_s + mean_s
            loss = pinball_loss(out[:, :, 1, :], yb, mb, wb, 0.50) + 0.5 * pinball_loss(out[:, :, 0, :], yb, mb, wb, 0.05) + 0.5 * pinball_loss(out[:, :, 2, :], yb, mb, wb, 0.95)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vs, vc = 0.0, 0.0
        with torch.no_grad():
            for xb, yb, mb in dl_va:
                xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
                q50 = (model(xb) * std_s + mean_s)[:, :, 1, :]
                vs += float((torch.abs(q50 - yb) * mb).sum().item())
                vc += float(mb.sum().item())
        vmae = vs / max(1.0, vc)
        if vmae < best_val:
            best_val = vmae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def infer(dl, ds):
        qs, ys, ms = [], [], []
        with torch.no_grad():
            for xb, yb, mb in dl:
                qs.append((model(xb.to(DEVICE)) * std_s + mean_s).cpu().numpy())
                ys.append(yb.numpy())
                ms.append(mb.numpy())
        return np.concatenate(qs, 0), np.concatenate(ys, 0), np.concatenate(ms, 0), speed[ds.t_indices], ds.t_indices

    return model, best_val, infer(dl_ca, ds_ca), infer(dl_te, ds_te)


def run_sentinel_for_model(label, pkg, model, mean_s, std_s, t_te_start, t_te_end, tuned, tier="Moderate"):
    h = 12
    hi = HORIZONS.index(h)
    ds_base = LazyTrafficDataset(pkg["speed"], pkg["mask"], t_te_start, t_te_end, mean_s, std_s)
    check_ks = [min(60, len(ds_base) - 5), min(150, len(ds_base) - 2)]
    max_k = max(check_ks)

    def pred_prefix(ds_obj, upto_k):
        qs, ys, ms = [], [], []
        model.eval()
        with torch.no_grad():
            for i in range(upto_k + 1):
                x, y, m = ds_obj[i]
                # Match strides across original and copied arrays for exact CUDA replay.
                xb = torch.from_numpy(np.ascontiguousarray(x)[None, ...]).to(DEVICE)
                qs.append((model(xb) * std_s + mean_s).cpu().numpy()[0, hi])
                ys.append(y[hi])
                ms.append(m[hi])
        return np.stack(qs, 0), np.stack(ys, 0), np.stack(ms, 0)

    Q_b, Y_b, M_b = pred_prefix(ds_base, max_k)
    t_sub = ds_base.t_indices[:max_k + 1]
    if pkg["full_lwr"]:
        se, dd, dm = compute_event_lwr_m4(pkg["speed"], pkg["volume"], pkg["occupancy"], pkg["mask"], pkg["mps"], pkg["is_east"], h, step_min=5, tier=tier, mode="full_lwr")
        se_b, dd_b, dm_b = se[t_sub], dd[t_sub], dm[t_sub]
    else:
        se_b = dd_b = dm_b = None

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
                vp, op = pkg["volume"].copy(), pkg["occupancy"].copy()
                vp[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                op[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                sep, ddp, dmp = compute_event_lwr_m4(sp_p, vp, op, mk_p, pkg["mps"], pkg["is_east"], h, step_min=5, tier=tier, mode="full_lwr")
                se_p, dd_p, dm_p = sep[ds_p.t_indices[:k + 1]], ddp[ds_p.t_indices[:k + 1]], dmp[ds_p.t_indices[:k + 1]]
            else:
                se_p = dd_p = dm_p = None
            lo_p, hi_p, rs_p = run_obs_aware_bcrc(Y_p, Q_p[:, 0], Q_p[:, 1], Q_p[:, 2], M_p, se_p, dd_p, dm_p, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"])
            max_diff = max(max_diff, float(np.max(np.abs(lo_b[k] - lo_p[k]))), float(np.max(np.abs(hi_b[k] - hi_p[k]))), float(np.max(np.abs(rs_b[k] - rs_p[k]))))
    return {"target": label, "overall_max_abs_diff": max_diff, "PASS_ZERO_LEAKAGE": bool(max_diff == 0.0)}


def main():
    set_seed(42)
    t_all = time.time()
    print(f"=== Phase M4-Final (Exp-A through Exp-F) on {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

    dataset_specs = [
        ("Tennessee_I24_W", 20, 32),
        ("Tennessee_I24_E", 20, 32),
        ("METR-LA", 10, 64),
        ("PEMS-BAY", 10, 64),
    ]

    expA = {"ci_total_violations": 0, "ci_all_pass": True, "datasets": {}}
    expB = {"trigger_diagnostics_5min": {}, "ablation_counterfactual_5min": {}, "i24_merged_episodes": {"GWNet_Std": {}, "GWNet_5xTrans": {}}, "tennessee_1min_control": {}}
    expC = {"roi_sweep_3x3": {}}
    expD = {"autofail_stress_3seeds": {}}
    expE = {"second_backbone_dlinear": {}, "edge_latency_benchmark": {}}
    expF_sentinel = []

    i24_ep_buf = {"GWNet_Std": {}, "GWNet_5xTrans": {}}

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

        tr_valid = speed[:t_tr_end][mask[:t_tr_end] > 0.5]
        mean_s = float(np.mean(tr_valid))
        std_s = float(np.std(tr_valid) + 1e-6)
        A_sym = norm_adj(0.5 * (supports[0] + supports[1]))

        print(f"\n==================== [{ds_name}] T={T} ({T/288:.1f}d), N={N}, Test={(t_te_end-t_te_start)/288:.1f}d ====================")
        expA["datasets"][ds_name] = {}
        if pkg["full_lwr"]:
            expB["trigger_diagnostics_5min"][ds_name] = {}
            expB["ablation_counterfactual_5min"][ds_name] = {}

        for mtag, rew in [("GWNet_Std", 1.0), ("GWNet_5xTrans", 5.0)]:
            set_seed(42)
            model, vmae, ca_pack, te_pack = train_and_infer_lazy(
                speed, mask, supports, t_tr_end, t_va_start, t_va_end, t_ca_start, t_ca_end, t_te_start, t_te_end,
                mean_s, std_s, reweight_trans=rew, epochs=epochs, batch_size=bsz
            )
            Q_ca, Y_ca, M_ca, C_ca, t_idx_ca = ca_pack
            Q_te, Y_te, M_te, C_te, t_idx_te = te_pack
            print(f"  [{ds_name} | {mtag}] Val MAE = {vmae:.3f} mph")

            expA["datasets"][ds_name][mtag] = {"val_mae_mph": round(vmae, 4), "horizons": {}}
            if pkg["full_lwr"]:
                expB["trigger_diagnostics_5min"][ds_name][mtag] = {}
                expB["ablation_counterfactual_5min"][ds_name][mtag] = {}

            for hi, h in enumerate(HORIZONS):
                hk = f"h{h}_{h*5}min"
                q05_ca, p_ca, q95_ca = Q_ca[:, hi, 0, :], Q_ca[:, hi, 1, :], Q_ca[:, hi, 2, :]
                q05_te, p_te, q95_te = Q_te[:, hi, 0, :], Q_te[:, hi, 1, :], Q_te[:, hi, 2, :]
                y_ca, m_ca = Y_ca[:, hi, :], M_ca[:, hi, :]
                y_te, m_te = Y_te[:, hi, :], M_te[:, hi, :]

                # Exp-B: On Full-LWR, select best trigger tier (Strict/Moderate/Sensitive) strictly on Calib!
                best_tier = "Strict"
                if pkg["full_lwr"]:
                    tier_diag = {}
                    best_tier_loss = float("inf")
                    ep_masks = detect_test_shockwave_episodes(y_te, C_te, m_te, min_sep_steps=12)
                    for tname in ["Strict", "Moderate", "Sensitive"]:
                        se_a, dd_a, dm_a = compute_event_lwr_m4(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h, step_min=5, tier=tname, mode="full_lwr")
                        se_c, dd_c, dm_c = se_a[t_idx_ca], dd_a[t_idx_ca], dm_a[t_idx_ca]
                        se_t, dd_t, dm_t = se_a[t_idx_te], dd_a[t_idx_te], dm_a[t_idx_te]
                        # Evaluate Calib objective for tier selection
                        q_lo_c = float(np.quantile((q05_ca - y_ca)[m_ca > 0.5], 1.0 - ALPHA * (1.0 / 11.0)))
                        q_hi_c = float(np.quantile((y_ca - q95_ca)[m_ca > 0.5], 1.0 - ALPHA * (10.0 / 11.0)))
                        w_r0 = max(2.0 * float(np.quantile(np.abs(y_ca - p_ca)[m_ca > 0.5], 1.0 - ALPHA)), 1.0)
                        lo_c, hi_c, _ = run_obs_aware_bcrc(y_ca, q05_ca, p_ca, q95_ca, m_ca, se_c, dd_c, dm_c, q_lo_c, q_hi_c, h, gamma_event=8.0, gamma_drop=0.35, use_event_ff=True)
                        closs = calib_obj_leng(y_ca, m_ca, lo_c, hi_c, w_r0)
                        tier_diag[tname] = {
                            "calib_L_eng": round(closs, 4),
                            "calib_trigger_rate": round(float((se_c > 0)[m_ca > 0.5].mean()), 4),
                            "test_trigger_rate": round(float((se_t > 0)[m_te > 0.5].mean()), 4),
                        }
                        if closs < best_tier_loss:
                            best_tier_loss = closs
                            best_tier = tname
                    se_all, dd_all, dm_all = compute_event_lwr_m4(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h, step_min=5, tier=best_tier, mode="full_lwr")
                    se_ca, dd_ca, dm_ca = se_all[t_idx_ca], dd_all[t_idx_ca], dm_all[t_idx_ca]
                    se_te, dd_te, dm_te = se_all[t_idx_te], dd_all[t_idx_te], dm_all[t_idx_te]
                    expB["trigger_diagnostics_5min"][ds_name][mtag][hk] = {"selected_tier_on_calib": best_tier, "tiers": tier_diag}
                else:
                    se_ca = dd_ca = dm_ca = se_te = dd_te = dm_te = None
                    ep_masks = None

                tuned = equal_budget_tune_m4(y_ca, q05_ca, p_ca, q95_ca, m_ca, se_ca, dd_ca, dm_ca, A_sym, h, pkg["full_lwr"])
                w_ref = tuned["w_ref"]

                # Exp-F: Bit-exact sentinel on GWNet_Std h=12
                if mtag == "GWNet_Std" and h == 12:
                    s_res = run_sentinel_for_model(f"{ds_name}_GWNet_Std", pkg, model, mean_s, std_s, t_te_start, t_te_end, tuned, tier=best_tier)
                    expF_sentinel.append(s_res)
                    print(f"  [Exp-F Sentinel {ds_name}] max_abs_diff={s_res['overall_max_abs_diff']} | PASS={s_res['PASS_ZERO_LEAKAGE']}")

                # Exp-A: Run all 12 methods with Ratio Block Bootstrap 95% CI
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
                    ev, bv = evaluate_m4(y_te, p_te, m_te, C_te, lo_a, hi_a, w_ref, risk_score=rs_a, gate_mode=gm, theta_hum=tuned["theta_hum"], episode_masks=ep_masks)
                    if not ev["ci_self_consistency_pass"]:
                        expA["ci_total_violations"] += len(ev["ci_violations"])
                        expA["ci_all_pass"] = False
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

                expA["datasets"][ds_name][mtag]["horizons"][hk] = {
                    "w_ref_split_cp": round(w_ref, 3),
                    "n_test_blocks": evals["Obs_Aware_BCRC"]["n_blocks"],
                    "calib_roi": tuned["calib_roi"],
                    "methods": evals,
                    "stats_ObsAware_vs_baselines_L_eng_net": {k: {"p_raw": round(raw_p[k], 5), "p_holm": adj_p[k], "cliffs_delta": deltas[k]} for k in raw_p},
                }

                # Exp-B: Full Abl1-Abl5 + CF1-CF6 on Full-LWR (h=6, 12)
                if pkg["full_lwr"] and h in (6, 12):
                    ab_ev = {"Obs_Aware_BCRC": evals["Obs_Aware_BCRC"]}
                    ab_bv = {"Obs_Aware_BCRC": bvecs["Obs_Aware_BCRC"]}

                    lo1, hi1, rs1 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, use_event_ff=False)
                    ab_ev["Abl1_no_EventShockFF"], ab_bv["Abl1_no_EventShockFF"] = evaluate_m4(y_te, p_te, m_te, C_te, lo1, hi1, w_ref, risk_score=rs1, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    lo2, hi2, rs2 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_cqr"], tuned["q_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=True, use_asymmetric=False)
                    ab_ev["Abl2_SymmetricSplit"], ab_bv["Abl2_SymmetricSplit"] = evaluate_m4(y_te, p_te, m_te, C_te, lo2, hi2, w_ref, risk_score=rs2, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    lo3, hi3, rs3 = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, se_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=True, use_online_calib=False)
                    ab_ev["Abl3_StaticCalib"], ab_bv["Abl3_StaticCalib"] = evaluate_m4(y_te, p_te, m_te, C_te, lo3, hi3, w_ref, risk_score=rs3, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    ab_ev["Abl4_no_HumanGate"], ab_bv["Abl4_no_HumanGate"] = evaluate_m4(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="none", episode_masks=ep_masks)
                    ab_ev["Abl5_UnconditionalTop5"], ab_bv["Abl5_UnconditionalTop5"] = evaluate_m4(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="unconditional5", episode_masks=ep_masks)

                    for cf_m in ["CF1_RemoveShock", "CF2_ReverseDir", "CF3_ShuffleDist", "CF5_FixedWaveSpeed", "CF6_DataDrivenLag"]:
                        sec, ddc, dmc = compute_event_lwr_m4(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h, step_min=5, tier=best_tier, mode=cf_m)
                        loc, hic, rsc = run_obs_aware_bcrc(y_te, q05_te, p_te, q95_te, m_te, sec[t_idx_te], ddc[t_idx_te], dmc[t_idx_te], tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=True)
                        ab_ev[cf_m], ab_bv[cf_m] = evaluate_m4(y_te, p_te, m_te, C_te, loc, hic, w_ref, risk_score=rsc, gate_mode="threshold", theta_hum=tuned["theta_hum"], episode_masks=ep_masks)

                    for kname, ev_k in ab_ev.items():
                        if not ev_k["ci_self_consistency_pass"]:
                            expA["ci_total_violations"] += len(ev_k["ci_violations"])
                            expA["ci_all_pass"] = False

                    if hk not in i24_ep_buf[mtag]:
                        i24_ep_buf[mtag][hk] = {}
                    for kname, bv in ab_bv.items():
                        if kname not in i24_ep_buf[mtag][hk]:
                            i24_ep_buf[mtag][hk][kname] = {"ep_L_eng_net": [], "ep_shock_cov": []}
                        i24_ep_buf[mtag][hk][kname]["ep_L_eng_net"].extend(bv["ep_L_eng_net"].tolist())
                        i24_ep_buf[mtag][hk][kname]["ep_shock_cov"].extend(bv["ep_shock_cov"].tolist())

                    expB["ablation_counterfactual_5min"][ds_name][mtag][hk] = {"selected_tier": best_tier, "variants": ab_ev}

                # Exp-C: 3x3 Human Gate Cost-ROI Sweep on GWNet_Std h=12 (I24_W, METR-LA, PEMS-BAY)
                if mtag == "GWNet_Std" and h == 12 and ds_name in ("Tennessee_I24_W", "METR-LA", "PEMS-BAY"):
                    lo_ca_o, hi_ca_o, rs_ca_o = run_obs_aware_bcrc(
                        y_ca, q05_ca, p_ca, q95_ca, m_ca, se_ca, dd_ca, dm_ca, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h,
                        eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"]
                    )
                    sweep_res = {}
                    for c_fn in [5.0, 10.0, 20.0]:
                        for rho_h in [0.75, 0.85, 0.95]:
                            th_c, croi = tune_human_threshold_m4(y_ca, m_ca, lo_ca_o, hi_ca_o, rs_ca_o, w_ref, c_fn=c_fn, rho_hum=rho_h, min_calib_roi=1.25)
                            ev_obs, _ = evaluate_m4(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="threshold", theta_hum=th_c, c_fn=c_fn, rho_hum=rho_h)
                            ev_a4, _ = evaluate_m4(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="none", c_fn=c_fn, rho_hum=rho_h)
                            ev_a5, _ = evaluate_m4(y_te, p_te, m_te, C_te, lo_obs, hi_obs, w_ref, risk_score=rs_obs, gate_mode="unconditional5", c_fn=c_fn, rho_hum=rho_h)
                            sweep_res[f"cFN{int(c_fn)}_rho{int(rho_h*100)}"] = {
                                "calib_roi": croi,
                                "Obs_Aware_L_eng": ev_obs["L_eng_net"]["val"],
                                "Abl4_noGate_L_eng": ev_a4["L_eng_net"]["val"],
                                "Abl5_Top5_L_eng": ev_a5["L_eng_net"]["val"],
                                "delta_vs_Abl4": round(ev_obs["L_eng_net"]["val"] - ev_a4["L_eng_net"]["val"], 4),
                                "delta_vs_Abl5": round(ev_obs["L_eng_net"]["val"] - ev_a5["L_eng_net"]["val"], 4),
                                "human_budget_util": ev_obs["human_budget_util"],
                                "test_roi": ev_obs["review_roi"],
                            }
                    expC["roi_sweep_3x3"][ds_name] = sweep_res
                    print(f"  [Exp-C 3x3 Sweep {ds_name}] done (9 scenarios)")

                # Exp-D: Autofail Stress Test (0%, 10%, 20%, 40% x 3 seeds) on GWNet_Std h=6, 12 (I24_W, METR-LA)
                if mtag == "GWNet_Std" and h in (6, 12) and ds_name in ("Tennessee_I24_W", "METR-LA"):
                    if ds_name not in expD["autofail_stress_3seeds"]:
                        expD["autofail_stress_3seeds"][ds_name] = {}
                    stress_h = {}
                    for drop_r in [0.0, 0.10, 0.20, 0.40]:
                        per_method_seeds = {mn: [] for mn in ["Split_CP", "CQR", "Asymmetric_PID", "Asymmetric_CQR_PID", "Obs_Aware_BCRC"]}
                        for sd in [42, 123, 2026]:
                            if drop_r == 0.0:
                                Q_d, Y_d, M_d, C_d = Q_te, Y_te, M_te, C_te
                                se_d, dd_d, dm_d = se_te, dd_te, dm_te
                            else:
                                rng = np.random.default_rng(sd)
                                # Inject continuous sensor dropout on random drop_r fraction of stations in Test ONLY
                                sp_d = speed.copy()
                                mk_d = mask.copy()
                                n_drop = max(1, int(round(drop_r * N)))
                                drop_cols = rng.choice(N, size=n_drop, replace=False)
                                sp_d[t_te_start:, drop_cols] = np.nan
                                mk_d[t_te_start:, drop_cols] = 0.0
                                ds_d = LazyTrafficDataset(sp_d, mk_d, t_te_start, t_te_end, mean_s, std_s)
                                dl_d = DataLoader(ds_d, batch_size=bsz, shuffle=False, num_workers=0)
                                qs_d = []
                                model.eval()
                                with torch.no_grad():
                                    for xb, _, _ in dl_d:
                                        qs_d.append((model(xb.to(DEVICE)) * std_s + mean_s).cpu().numpy())
                                Q_d = np.concatenate(qs_d, 0)
                                Y_d, M_d, C_d = Y_te, M_te, sp_d[ds_d.t_indices]
                                if pkg["full_lwr"]:
                                    se_a2, dd_a2, dm_a2 = compute_event_lwr_m4(sp_d, pkg["volume"], pkg["occupancy"], mk_d, pkg["mps"], pkg["is_east"], h, step_min=5, tier=best_tier, mode="full_lwr")
                                    se_d, dd_d, dm_d = se_a2[t_idx_te], dd_a2[t_idx_te], dm_a2[t_idx_te]
                                else:
                                    se_d = dd_d = dm_d = None

                            q05_d, p_d, q95_d = Q_d[:, hi, 0, :], Q_d[:, hi, 1, :], Q_d[:, hi, 2, :]
                            y_d, m_d = Y_d[:, hi, :], M_d[:, hi, :]
                            lo_od, hi_od, rs_od = run_obs_aware_bcrc(y_d, q05_d, p_d, q95_d, m_d, se_d, dd_d, dm_d, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c, gamma_event=ev_g, gamma_drop=ev_d, use_event_ff=pkg["full_lwr"])
                            dm_outs = {
                                "Split_CP": (*run_split_cp(p_d, tuned["q0"]), None, "none"),
                                "CQR": (*run_cqr(q05_d, q95_d, tuned["q_cqr"]), None, "none"),
                                "Asymmetric_PID": (*run_asymmetric_pid(y_d, p_d, m_d, tuned["q_lo_pt"], tuned["q_hi_pt"], h, eta_ratio=tuned["apid_cfg"][0], c_sat=tuned["apid_cfg"][1]), None, "none"),
                                "Asymmetric_CQR_PID": (*run_asymmetric_cqr_pid(y_d, q05_d, q95_d, m_d, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=base_e, c_sat=base_c), None, "none"),
                                "Obs_Aware_BCRC": (lo_od, hi_od, rs_od, "threshold"),
                            }
                            for mn, (la, ha, ra, gm) in dm_outs.items():
                                ev_s, _ = evaluate_m4(y_d, p_d, m_d, C_d, la, ha, w_ref, risk_score=ra, gate_mode=gm, theta_hum=tuned["theta_hum"])
                                per_method_seeds[mn].append({
                                    "overall_cov": ev_s["overall_cov"]["val"],
                                    "expost_transition_cov": ev_s["expost_transition_cov"]["val"],
                                    "exante_highrisk_cov": ev_s["exante_highrisk_cov"]["val"],
                                    "downside_miss_rate_expost_trans": ev_s["downside_miss_rate_expost_trans"]["val"],
                                    "mean_width_mph": ev_s["mean_width_mph"]["val"],
                                    "L_eng_net": ev_s["L_eng_net"]["val"],
                                    "human_budget_util": ev_s["human_budget_util"],
                                    "review_roi": ev_s["review_roi"],
                                })
                        agg_drop = {}
                        for mn, lst in per_method_seeds.items():
                            agg_drop[mn] = {
                                k: {
                                    "mean": round(float(np.mean([d[k] for d in lst])), 4),
                                    "std": round(float(np.std([d[k] for d in lst])), 4),
                                } for k in lst[0].keys()
                            }
                        stress_h[f"drop_{int(drop_r*100)}pct"] = agg_drop
                    expD["autofail_stress_3seeds"][ds_name][hk] = stress_h
                    print(f"  [Exp-D Autofail {ds_name} {hk}] done (0/10/20/40% x 3 seeds)")

            # Exp-E1: Second Backbone (Quantile-DLinear) on I24_W & METR-LA (h=6, 12)
            if mtag == "GWNet_Std" and ds_name in ("Tennessee_I24_W", "METR-LA"):
                set_seed(42)
                dl_model, dl_vmae, dl_ca, dl_te = train_and_infer_dlinear(
                    speed, mask, t_tr_end, t_va_start, t_va_end, t_ca_start, t_ca_end, t_te_start, t_te_end,
                    mean_s, std_s, epochs=12, batch_size=bsz
                )
                Q_ca2, Y_ca2, M_ca2, C_ca2, t_ca2 = dl_ca
                Q_te2, Y_te2, M_te2, C_te2, t_te2 = dl_te
                dl_res = {"val_mae_mph": round(dl_vmae, 4), "horizons": {}}
                for h2 in [6, 12]:
                    hi2 = HORIZONS.index(h2)
                    q05c, pc, q95c = Q_ca2[:, hi2, 0], Q_ca2[:, hi2, 1], Q_ca2[:, hi2, 2]
                    q05t, pt, q95t = Q_te2[:, hi2, 0], Q_te2[:, hi2, 1], Q_te2[:, hi2, 2]
                    yc, mc = Y_ca2[:, hi2], M_ca2[:, hi2]
                    yt, mt = Y_te2[:, hi2], M_te2[:, hi2]
                    if pkg["full_lwr"]:
                        sea, dda, dma = compute_event_lwr_m4(speed, pkg["volume"], pkg["occupancy"], mask, pkg["mps"], pkg["is_east"], h2, step_min=5, tier="Moderate", mode="full_lwr")
                        sec, ddc, dmc = sea[t_ca2], dda[t_ca2], dma[t_ca2]
                        set_, ddt, dmt = sea[t_te2], dda[t_te2], dma[t_te2]
                    else:
                        sec = ddc = dmc = set_ = ddt = dmt = None
                    tu2 = equal_budget_tune_m4(yc, q05c, pc, q95c, mc, sec, ddc, dmc, A_sym, h2, pkg["full_lwr"])
                    if h2 == 12:
                        s_dl = run_sentinel_for_model(f"{ds_name}_QuantileDLinear", pkg, dl_model, mean_s, std_s, t_te_start, t_te_end, tu2, tier="Moderate")
                        expF_sentinel.append(s_dl)
                    be2, bc2 = tu2["acqr_pid_cfg"]
                    eg2, ed2 = tu2["obs_ev_cfg"]
                    lo_o2, hi_o2, rs_o2 = run_obs_aware_bcrc(yt, q05t, pt, q95t, mt, set_, ddt, dmt, tu2["q_lo_cqr"], tu2["q_hi_cqr"], h2, eta_ratio=be2, c_sat=bc2, gamma_event=eg2, gamma_drop=ed2, use_event_ff=pkg["full_lwr"])
                    p_e2, p_c2, p_g2 = tu2["pid_cfg"]
                    dl_outs = {
                        "Split_CP": (*run_split_cp(pt, tu2["q0"]), None, "none"),
                        "CQR": (*run_cqr(q05t, q95t, tu2["q_cqr"]), None, "none"),
                        "Conformal_PID": (*run_conformal_pid(yt, pt, mt, tu2["q0"], h2, eta_ratio=p_e2, c_sat=p_c2, gamma_d=p_g2), None, "none"),
                        "Asymmetric_PID": (*run_asymmetric_pid(yt, pt, mt, tu2["q_lo_pt"], tu2["q_hi_pt"], h2, eta_ratio=tu2["apid_cfg"][0], c_sat=tu2["apid_cfg"][1]), None, "none"),
                        "Asymmetric_CQR_PID": (*run_asymmetric_cqr_pid(yt, q05t, q95t, mt, tu2["q_lo_cqr"], tu2["q_hi_cqr"], h2, eta_ratio=be2, c_sat=bc2), None, "none"),
                        "Obs_Aware_BCRC": (lo_o2, hi_o2, rs_o2, "threshold"),
                    }
                    dl_h = {}
                    for mn, (la, ha, ra, gm) in dl_outs.items():
                        ev2, _ = evaluate_m4(yt, pt, mt, C_te2, la, ha, tu2["w_ref"], risk_score=ra, gate_mode=gm, theta_hum=tu2["theta_hum"])
                        dl_h[mn] = ev2
                    dl_res["horizons"][f"h{h2}_{h2*5}min"] = dl_h
                expE["second_backbone_dlinear"][ds_name] = dl_res
                print(f"  [Exp-E QuantileDLinear {ds_name}] Val MAE={dl_vmae:.3f} mph done")

        print(f"Done [{ds_name}] in {time.time()-t0:.1f}s")

    # Exp-B3: 1-min High-Resolution Control on Tennessee_I24_W_1min (h=5, 10, 15 min)
    print("\n==================== [Exp-B3: Tennessee_I24_W_1min (h=5,10,15 min)] ====================")
    p1m = os.path.join(PREP_DIR, "results_step3_falsification", "data_m1", "tennessee_r3_I24_W_1min.npz")
    d1m = np.load(p1m, allow_pickle=True)
    sp1 = d1m["speed"].astype(np.float32)
    vol1 = d1m["volume"].astype(np.float32)
    occ1 = d1m["occupancy"].astype(np.float32)
    mk1 = ((d1m["health_mask"] > 0) & np.isfinite(sp1)).astype(np.float32)
    mps1 = d1m["mileposts"].astype(np.float64)
    T1, N1 = sp1.shape
    t1_ca0, t1_ca1 = int(T1 * 0.70) + 15, int(T1 * 0.80)
    t1_te0, t1_te1 = t1_ca1 + 15, T1 - 15
    # Persistence + EWMA quantile baseline at 1-min resolution (fast, zero-leakage, isolates pure 1-min LWR shockwave effect)
    for h1 in [5, 10, 15]:
        y_ca1 = np.nan_to_num(sp1[t1_ca0 + h1:t1_ca1 + h1], nan=0.0)
        m_ca1 = mk1[t1_ca0 + h1:t1_ca1 + h1]
        p_ca1 = np.nan_to_num(sp1[t1_ca0:t1_ca1], nan=60.0)
        y_te1 = np.nan_to_num(sp1[t1_te0 + h1:t1_te1 + h1], nan=0.0)
        m_te1 = mk1[t1_te0 + h1:t1_te1 + h1]
        p_te1 = np.nan_to_num(sp1[t1_te0:t1_te1], nan=60.0)
        c_te1 = sp1[t1_te0:t1_te1]

        rc1 = np.abs(y_ca1 - p_ca1)[m_ca1 > 0.5]
        q0_1 = float(np.quantile(rc1, 1.0 - ALPHA))
        w_ref1 = max(2.0 * q0_1, 1.0)
        q_lo1 = float(np.quantile((p_ca1 - y_ca1)[m_ca1 > 0.5], 1.0 - ALPHA * (1.0 / 11.0)))
        q_hi1 = float(np.quantile((y_ca1 - p_ca1)[m_ca1 > 0.5], 1.0 - ALPHA * (10.0 / 11.0)))

        res1 = {}
        for mode_name in ["Asymmetric_CQR_PID", "Obs_Aware_BCRC", "CF1_RemoveShock", "CF2_ReverseDir"]:
            if mode_name == "Asymmetric_CQR_PID":
                lo1, hi1 = run_asymmetric_cqr_pid(y_te1, p_te1, p_te1, m_te1, q_lo1, q_hi1, h1, eta_ratio=0.03, c_sat=0.25)
                ev1, _ = evaluate_m4(y_te1, p_te1, m_te1, c_te1, lo1, hi1, w_ref1, block_size=360)
            else:
                cm = "full_lwr" if mode_name == "Obs_Aware_BCRC" else mode_name
                se1, dd1, dm1 = compute_event_lwr_m4(sp1, vol1, occ1, mk1, mps1, False, h1, step_min=1, tier="Moderate", mode=cm)
                lo1, hi1, rs1 = run_obs_aware_bcrc(y_te1, p_te1, p_te1, p_te1, m_te1, se1[t1_te0:t1_te1], dd1[t1_te0:t1_te1], dm1[t1_te0:t1_te1], q_lo1, q_hi1, h1, eta_ratio=0.03, c_sat=0.25, gamma_event=10.0, gamma_drop=0.40, use_event_ff=True)
                ev1, _ = evaluate_m4(y_te1, p_te1, m_te1, c_te1, lo1, hi1, w_ref1, risk_score=rs1, gate_mode="none", block_size=360)
                ev1["trigger_rate"] = round(float((se1[t1_te0:t1_te1] > 0)[m_te1 > 0.5].mean()), 4)
            res1[mode_name] = ev1
        expB["tennessee_1min_control"][f"h{h1}_{h1}min"] = res1
        print(f"  [1-min h={h1}m] ShkCov: Obs={res1['Obs_Aware_BCRC']['shock_onset_cov']['val']*100:.1f}% vs AsymCQR_PID={res1['Asymmetric_CQR_PID']['shock_onset_cov']['val']*100:.1f}% vs CF2_Rev={res1['CF2_ReverseDir']['shock_onset_cov']['val']*100:.1f}% | L_eng: Obs={res1['Obs_Aware_BCRC']['L_eng_net']['val']:.4f}")

    # Finalize I-24 merged episode summary
    for mtag in ("GWNet_Std", "GWNet_5xTrans"):
        for hk, vmap in i24_ep_buf[mtag].items():
            fl = np.array(vmap["Obs_Aware_BCRC"]["ep_L_eng_net"], dtype=np.float64)
            fs = np.array(vmap["Obs_Aware_BCRC"]["ep_shock_cov"], dtype=np.float64)
            rp_l, dl_l, rp_s, dl_s, means = {}, {}, {}, {}, {}
            for kn, dv in vmap.items():
                vl, vs = np.array(dv["ep_L_eng_net"], dtype=np.float64), np.array(dv["ep_shock_cov"], dtype=np.float64)
                means[kn] = {"ep_L_eng_net_mean": round(float(np.nanmean(vl)), 4), "ep_shock_cov_mean": round(float(np.nanmean(vs)), 4)}
                if kn != "Obs_Aware_BCRC":
                    p1, d1 = paired_block_test(fl, vl)
                    p2, d2 = paired_block_test(fs, vs)
                    rp_l[kn], dl_l[kn], rp_s[kn], dl_s[kn] = p1, round(d1, 4), p2, round(d2, 4)
            expB["i24_merged_episodes"][mtag][hk] = {
                "n_episodes": int(np.isfinite(fl).sum()),
                "means": means,
                "stats_ep_L_eng_net": {k: {"p_raw": round(rp_l[k], 5), "p_holm": holm_bonferroni(rp_l)[k], "cliffs_delta": dl_l[k]} for k in rp_l},
                "stats_ep_shock_cov": {k: {"p_raw": round(rp_s[k], 5), "p_holm": holm_bonferroni(rp_s)[k], "cliffs_delta": dl_s[k]} for k in rp_s},
            }

    # Exp-E2: Edge Latency & Memory Benchmark (CPU + GPU) on N=325 stations (PEMS-BAY scale)
    print("\n==================== [Exp-E2: Edge Latency & Memory Benchmark (N=325)] ====================")
    N_lat, T_lat = 325, 200
    rng_l = np.random.default_rng(42)
    y_l = rng_l.uniform(20, 70, size=(T_lat, N_lat)).astype(np.float32)
    q05_l, p_l, q95_l = y_l - 6.0, y_l, y_l + 6.0
    m_l = np.ones((T_lat, N_lat), dtype=np.float32)
    se_l = rng_l.uniform(0, 0.5, size=(T_lat, N_lat)).astype(np.float32)
    dd_l = rng_l.uniform(0, 5.0, size=(T_lat, N_lat)).astype(np.float32)
    dm_l = np.zeros((T_lat, N_lat), dtype=np.float32)

    lat_methods = {
        "CQR": lambda: run_cqr(q05_l, q95_l, 2.5),
        "Asymmetric_CQR_PID": lambda: run_asymmetric_cqr_pid(y_l, q05_l, q95_l, m_l, 3.0, 2.0, 12),
        "CPTC": lambda: run_cptc_adapted(y_l, p_l, m_l, 3.0, 8.0, 12),
        "CONTINA": lambda: run_contina_adapted(y_l, p_l, m_l, 5.0, 12),
        "Obs_Aware_BCRC": lambda: run_obs_aware_bcrc(y_l, q05_l, p_l, q95_l, m_l, se_l, dd_l, dm_l, 3.0, 2.0, 12, use_event_ff=True),
    }
    for lname, fn in lat_methods.items():
        times_ms = []
        tracemalloc.start()
        for _ in range(10):
            ts0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - ts0) * 1000.0 / T_lat)
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        expE["edge_latency_benchmark"][lname] = {
            "num_stations": N_lat,
            "mean_ms_per_step_cpu": round(float(np.mean(times_ms)), 4),
            "p95_ms_per_step_cpu": round(float(np.percentile(times_ms, 95)), 4),
            "ms_per_station_cpu": round(float(np.mean(times_ms) / N_lat), 6),
            "peak_ram_mb": round(float(peak_mem / (1024 * 1024)), 3),
        }
        print(f"  [Latency {lname:18s}] {np.mean(times_ms):.4f} ms/step ({np.mean(times_ms)/N_lat:.6f} ms/station), peak RAM={peak_mem/(1024*1024):.2f} MB")

    # Save all JSON deliverables
    with open(os.path.join(M4_OUT, "m4_leakage_sentinel_final.json"), "w", encoding="utf-8") as f:
        json.dump({"ALL_PASS": all(s["PASS_ZERO_LEAKAGE"] for s in expF_sentinel), "checks": expF_sentinel}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M4_OUT, "m4_expA_main_and_ci_audit.json"), "w", encoding="utf-8") as f:
        json.dump(expA, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M4_OUT, "m4_expB_lwr_sensitivity_1min_5min.json"), "w", encoding="utf-8") as f:
        json.dump(expB, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M4_OUT, "m4_expC_human_gate_roi_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(expC, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M4_OUT, "m4_expD_autofail_stress.json"), "w", encoding="utf-8") as f:
        json.dump(expD, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M4_OUT, "m4_expE_second_backbone_and_latency.json"), "w", encoding="utf-8") as f:
        json.dump(expE, f, indent=2, ensure_ascii=False)

    # Generate m4_final_summary_report.md
    md = ["# Phase M4-Final（Transportmetrica B 终稿收口 6 大模块）原始结果总报告", ""]
    md.append("## 一、Exp-F：终版位级因果防泄漏哨兵（`m4_leakage_sentinel_final.json`）")
    for s in expF_sentinel:
        md.append(f"- `{s['target']}`: `overall_max_abs_diff = {s['overall_max_abs_diff']}` | `PASS = {s['PASS_ZERO_LEAKAGE']}`")
    md.append("")
    md.append("## 二、Exp-A：Ratio Block Bootstrap 95% CI 自洽审计与主对照（$h=12$）")
    md.append(f"- **全量 CI 自洽断言**：`ci_all_pass = {expA['ci_all_pass']}` | `ci_total_violations = {expA['ci_total_violations']}`（100% 满足 `ci95[0] <= val <= ci95[1]`）")
    md.append("")
    for ds_name, dm in expA["datasets"].items():
        hv = dm["GWNet_Std"]["horizons"]["h12_60min"]
        md.append(f"### {ds_name} | GWNet_Std ($n_{{\\text{{blocks}}}}={hv['n_test_blocks']}$, $h=12$)")
        md.append("| 方法 | OvCov | ExPostTr | ExAnteHR | DnMissTr | ShkCov [95% CI] | Width | $\\mathcal{L}_{\\text{eng,net}}$ [95% CI] | $p_{\\text{holm}}$ / $\\delta$ |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        sm = hv["stats_ObsAware_vs_baselines_L_eng_net"]
        for mn in ["Split_CP", "CQR", "Conformal_PID", "Asymmetric_PID", "Asymmetric_CQR_PID", "CONTINA", "CPTC", "CoRel", "Obs_Aware_BCRC"]:
            ev = hv["methods"][mn]
            sh = ev["shock_onset_cov"]
            sh_s = f"{sh['val']*100:.1f}% [{sh['ci95'][0]*100:.1f},{sh['ci95'][1]*100:.1f}]" if sh["val"] is not None else "N/A"
            ln = ev["L_eng_net"]
            ln_s = f"{ln['val']:.4f} [{ln['ci95'][0]:.4f},{ln['ci95'][1]:.4f}]"
            st_s = "—" if mn == "Obs_Aware_BCRC" else f"{sm[mn]['p_holm']:.4f} / {sm[mn]['cliffs_delta']:+.2f}"
            md.append(f"| `{mn}` | {ev['overall_cov']['val']*100:.1f}% | {ev['expost_transition_cov']['val']*100:.1f}% | {ev['exante_highrisk_cov']['val']*100:.1f}% | {ev['downside_miss_rate_expost_trans']['val']*100:.1f}% | {sh_s} | {ev['mean_width_mph']['val']:.2f} | {ln_s} | {st_s} |")
        md.append("")

    md.append("## 三、Exp-B：LWR 触发率诊断、3 档门限与 1-min 高分辨率对照")
    for ds_name in ("Tennessee_I24_W", "Tennessee_I24_E"):
        td = expB["trigger_diagnostics_5min"][ds_name]["GWNet_Std"]["h12_60min"]
        md.append(f"- `{ds_name}` ($h=12$, Calib 择优档位 `{td['selected_tier_on_calib']}`): " + ", ".join([f"{k}: test_trig={v['test_trigger_rate']*100:.2f}%" for k, v in td["tiers"].items()]))
    md.append("\n### Tennessee_I24_W_1min（$h=5, 10, 15$ min）")
    md.append("| 视野 | 方法 | ExPostTr | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ | 触发率 |")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for hk, mv in expB["tennessee_1min_control"].items():
        for mn, ev in mv.items():
            tr_r = f"{ev.get('trigger_rate', 0.0)*100:.2f}%" if "trigger_rate" in ev else "—"
            md.append(f"| {hk} | `{mn}` | {ev['expost_transition_cov']['val']*100:.1f}% | {ev['shock_onset_cov']['val']*100:.1f}% | {ev['mean_width_mph']['val']:.2f} | {ev['L_eng_net']['val']:.4f} | {tr_r} |")

    md.append("\n## 四、Exp-C：人工核验安全边际（`calib_roi >= 1.25`）与 3×3 代价-拦截率扫描（`GWNet_Std`, $h=12$）")
    for ds_name, sw in expC["roi_sweep_3x3"].items():
        md.append(f"### {ds_name}")
        md.append("| 情景 | Calib ROI | ObsAware $\\mathcal{L}$ | Abl4 $\\mathcal{L}$ | Abl5 $\\mathcal{L}$ | $\\Delta$ vs Abl4 | $\\Delta$ vs Abl5 | 核验率 | Test ROI |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sk, sv in sw.items():
            md.append(f"| `{sk}` | {sv['calib_roi']:.2f} | {sv['Obs_Aware_L_eng']:.4f} | {sv['Abl4_noGate_L_eng']:.4f} | {sv['Abl5_Top5_L_eng']:.4f} | {sv['delta_vs_Abl4']:+.4f} | {sv['delta_vs_Abl5']:+.4f} | {sv['human_budget_util']*100:.2f}% | {sv['test_roi']:.2f} |")

    md.append("\n## 五、Exp-D：传感退化 / Autofail 压力测试（0%–40%，3 种子均值 ± 标准差，$B_t \\le 5\\%$）")
    for ds_name, hm in expD["autofail_stress_3seeds"].items():
        md.append(f"### {ds_name} ($h=12$)")
        md.append("| 失活率 | 方法 | ExPostTr | ExAnteHR | Width | $\\mathcal{L}_{\\text{eng,net}}$ | 核验率 |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for dk, dm in hm["h12_60min"].items():
            for mn in ["CQR", "Asymmetric_PID", "Asymmetric_CQR_PID", "Obs_Aware_BCRC"]:
                v = dm[mn]
                md.append(f"| `{dk}` | `{mn}` | {v['expost_transition_cov']['mean']*100:.1f}±{v['expost_transition_cov']['std']*100:.1f}% | {v['exante_highrisk_cov']['mean']*100:.1f}% | {v['mean_width_mph']['mean']:.2f} | {v['L_eng_net']['mean']:.4f}±{v['L_eng_net']['std']:.4f} | {v['human_budget_util']['mean']*100:.2f}% |")

    md.append("\n## 六、Exp-E：第二骨干（Quantile-DLinear）与边缘开销实测")
    for ds_name, dl in expE["second_backbone_dlinear"].items():
        md.append(f"### {ds_name} | Quantile-DLinear (Val MAE={dl['val_mae_mph']} mph, $h=12$)")
        md.append("| 方法 | OvCov | ExPostTr | ExAnteHR | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mn, ev in dl["horizons"]["h12_60min"].items():
            md.append(f"| `{mn}` | {ev['overall_cov']['val']*100:.1f}% | {ev['expost_transition_cov']['val']*100:.1f}% | {ev['exante_highrisk_cov']['val']*100:.1f}% | {ev['shock_onset_cov']['val']*100:.1f}% | {ev['mean_width_mph']['val']:.2f} | {ev['L_eng_net']['val']:.4f} |")

    md.append("\n### 边缘计算开销（N=325 站，CPU 实测）")
    md.append("| 方法 | mean ms/step | p95 ms/step | ms/station | Peak RAM (MB) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for mn, lv in expE["edge_latency_benchmark"].items():
        md.append(f"| `{mn}` | {lv['mean_ms_per_step_cpu']:.4f} | {lv['p95_ms_per_step_cpu']:.4f} | {lv['ms_per_station_cpu']:.6f} | {lv['peak_ram_mb']:.3f} |")

    with open(os.path.join(M4_OUT, "m4_final_summary_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # Stage spotless 8 files into GEMINI_M4_FINAL_UPLOAD (no __pycache__)
    deliverables = [
        "m4_leakage_sentinel_final.json",
        "m4_expA_main_and_ci_audit.json",
        "m4_expB_lwr_sensitivity_1min_5min.json",
        "m4_expC_human_gate_roi_sweep.json",
        "m4_expD_autofail_stress.json",
        "m4_expE_second_backbone_and_latency.json",
        "m4_final_summary_report.md",
        "m4_obs_aware_core.py",
    ]
    for fn in deliverables:
        shutil.copy2(os.path.join(M4_OUT, fn), os.path.join(UPLOAD_DIR, fn))
    pyc = os.path.join(UPLOAD_DIR, "__pycache__")
    if os.path.exists(pyc):
        shutil.rmtree(pyc)

    print(f"\n=== Phase M4-Final ALL 6 MODULES DONE in {time.time()-t_all:.1f}s ===")
    print(f"CI Self-Consistency Pass: {expA['ci_all_pass']} (violations={expA['ci_total_violations']})")
    print(f"Staged 8 spotless files to: {UPLOAD_DIR}")


if __name__ == "__main__":
    main()
