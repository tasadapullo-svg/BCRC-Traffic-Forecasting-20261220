import os
import sys
import json
import time
import shutil
import tracemalloc
import numpy as np
import torch
from torch.utils.data import DataLoader

PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + ''
SCRIPT_DIR = os.path.join(PREP_DIR, "scripts")
M3_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_logs")
M35_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_5_logs")
M4_OUT = os.path.join(PREP_DIR, "results_step4_final_package")
UPLOAD_DIR = os.getcwd()
os.makedirs(M4_OUT, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

sys.path.insert(0, os.getcwd())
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
        model.cpu().eval()
        with torch.no_grad():
            for i in range(upto_k + 1):
                x, y, m = ds_obj[i]
                xb = torch.from_numpy(x[None, ...]).cpu()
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
            assert all(np.array_equal(ds_p[i][0],ds_base[i][0]) for i in range(k+1))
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
            print(label,k,pert_mode,"Q diff",np.max(np.abs(Q_b[:k+1]-Q_p)), "bounds",np.max(abs(lo_b[k]-lo_p[k])),np.max(abs(hi_b[k]-hi_p[k])), "risk", np.max(abs(rs_b[k]-rs_p[k])))
            if pkg['full_lwr']:print('event',np.max(abs(se_b[:k+1]-se_p)),np.max(abs(dd_b[:k+1]-dd_p)),np.max(abs(dm_b[:k+1]-dm_p)))
            max_diff = max(max_diff, float(np.max(np.abs(lo_b[k] - lo_p[k]))), float(np.max(np.abs(hi_b[k] - hi_p[k]))), float(np.max(np.abs(rs_b[k] - rs_p[k]))))
    return {"target": label, "overall_max_abs_diff": max_diff, "PASS_ZERO_LEAKAGE": bool(max_diff == 0.0)}


def main():
    set_seed(42)
    t_all = time.time()
    print(f"=== Phase M4-Final (Exp-A through Exp-F) on {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

    dataset_specs = [("Tennessee_I24_W",20,32)]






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

        for mtag, rew in [("GWNet_Std", 1.0),]:
            set_seed(42)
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
                        if False: np.savez_compressed(f"dl_{ds_name}_{h2}_{mn}.npz",y=yt,p=pt,m=mt,c=C_te2,l=la,u=ha,w=tu2["w_ref"])
                        dl_h[mn] = ev2
                    dl_res["horizons"][f"h{h2}_{h2*5}min"] = dl_h
                expE["second_backbone_dlinear"][ds_name] = dl_res
                print(f"  [Exp-E QuantileDLinear {ds_name}] Val MAE={dl_vmae:.3f} mph done")

        json.dump([expA,expB,expC,expD,expE,expF_sentinel],open("control.json","w"))
main()