import os
import sys
import json
import time
import numpy as np
import torch

PREP_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + ''
SCRIPT_DIR = os.path.join(PREP_DIR, "scripts")
M3_LOGS = os.path.join(PREP_DIR, "results_step3_falsification", "m3_logs")
os.makedirs(M3_LOGS, exist_ok=True)

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, M3_LOGS)

from c04_stgnn_regime_collapse_gate import (
    DEVICE, HORIZONS, L_IN, ALPHA, set_seed, norm_adj, load_tennessee, load_zenodo_csv, build_samples
)
from m2_h1_falsification_gate import QuantileGraphWaveNet, pinball_loss, predict_quantiles
from m3_kw_bcrc_core import (
    compute_local_lwr_wave_speed, compute_graph_wave_proxy,
    run_split_cp, run_cqr, run_asymmetric_cqr, run_aci_delayed, run_conformal_pid,
    run_asymmetric_pid, run_asymmetric_cqr_pid, run_contina_adapted, run_cptc_adapted,
    run_corel_adapted, run_cost_sensitive_classifier, run_lwr_queue_warning, run_kw_bcrc,
    compute_unified_eval, paired_block_test, holm_bonferroni
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def load_tennessee_full_lwr(corr):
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


def load_vonly_benchmark(name):
    speed, mask, supports = load_zenodo_csv(name, max_steps=8064)
    return {
        "speed": speed, "volume": None, "occupancy": None,
        "mask": mask, "mps": None, "is_east": False,
        "supports": supports, "full_lwr": False,
    }


def train_backbone(X_tr, Y_tr, M_tr, X_va, Y_va, M_va, supports, mean_s, std_s, reweight_trans=1.0, es_metric="mae", epochs=15, batch_size=32):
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
            wb = (1.0 + (reweight_trans - 1.0) * ((yb >= 25.0) & (yb <= 55.0)).float()) if reweight_trans > 1.0 else torch.ones_like(yb)
            out = model(xb) * std_s + mean_s
            q05, q50, q95 = out[:, :, 0, :], out[:, :, 1, :], out[:, :, 2, :]
            loss = pinball_loss(q50, yb, mb, wb, 0.50) + 0.5 * pinball_loss(q05, yb, mb, wb, 0.05) + 0.5 * pinball_loss(q95, yb, mb, wb, 0.95)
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
                q05, q50, q95 = out[:, :, 0, :], out[:, :, 1, :], out[:, :, 2, :]
                if es_metric == "pinball":
                    wb1 = torch.ones_like(yb)
                    v_b = pinball_loss(q50, yb, mb, wb1, 0.50) + 0.5 * pinball_loss(q05, yb, mb, wb1, 0.05) + 0.5 * pinball_loss(q95, yb, mb, wb1, 0.95)
                    vl_sum += float(v_b.item()) * float(mb.sum().item())
                else:
                    vl_sum += float((torch.abs(q50 - yb) * mb).sum().item())
                vl_cnt += float(mb.sum().item())
            vscore = vl_sum / max(1.0, vl_cnt)
            if vscore < best_val:
                best_val = vscore
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def calib_obj_leng(y_ca, m_ca, lo, hi, w_ref):
    """Equal-budget Calib objective aligned with unified engineering loss (10:1:0.5:0.3)."""
    mc = m_ca > 0.5
    mlo = (y_ca < lo).astype(np.float64)
    mhi = (y_ca > hi).astype(np.float64)
    w = np.maximum(0.0, hi - lo)
    alert = (lo < 45.0).astype(np.float64)
    churn = np.zeros_like(alert)
    churn[1:] = np.abs(alert[1:] - alert[:-1])
    cell = 10.0 * mlo + 1.0 * mhi + 0.5 * (w / max(w_ref, 1.0)) + 0.3 * churn
    return float(cell[mc].mean())


def equal_budget_tune_all(Y_ca, q05_ca, p_ca, q95_ca, M_ca, wr_ca, dd_ca, dm_ca, A_sym, h):
    """
    STRICT equal-budget (4 candidates per online method) Calib-only hyperparameter tuning.
    Never touches Test split.
    """
    mc = M_ca > 0.5
    rc = np.abs(Y_ca - p_ca)
    q0 = float(np.quantile(rc[mc], 1.0 - ALPHA))
    w_ref = max(2.0 * q0, 1.0)

    # CQR & Asymmetric CQR static quantiles on Calib
    e_cqr = np.maximum(q05_ca - Y_ca, Y_ca - q95_ca)
    q_cqr = float(np.quantile(e_cqr[mc], 1.0 - ALPHA))
    q_lo_cqr = float(np.quantile((q05_ca - Y_ca)[mc], 1.0 - ALPHA * (1.0 / 11.0)))
    q_hi_cqr = float(np.quantile((Y_ca - q95_ca)[mc], 1.0 - ALPHA * (10.0 / 11.0)))

    # Point residual asymmetric quantiles for Asymmetric_PID
    res_s = Y_ca - p_ca
    q_lo_pt = float(max(1.0, np.quantile(-res_s[mc], 1.0 - ALPHA * (1.0 / 11.0))))
    q_hi_pt = float(max(1.0, np.quantile(res_s[mc], 1.0 - ALPHA * (10.0 / 11.0))))

    # CPTC calm/volatile quantiles
    q_calm = float(np.quantile(rc[mc], 0.75))
    q_vol = float(np.quantile(rc[mc], 0.95))

    # 4-config equal budget for each online method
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

    # 4-config equal budget for KW-BCRC
    kw_grid = [(6.0, 0.30, 0.03), (10.0, 0.45, 0.03), (14.0, 0.60, 0.04), (18.0, 0.75, 0.04)]
    def eval_kw_cfg(cfg):
        lo, hi, _ = run_kw_bcrc(Y_ca, q05_ca, p_ca, q95_ca, M_ca, wr_ca, dd_ca, dm_ca, q_lo_cqr, q_hi_cqr, h, eta_ratio=cfg[2], c_sat=0.25, gamma_wave=cfg[0], gamma_drop=cfg[1])
        return calib_obj_leng(Y_ca, M_ca, lo, hi, w_ref)
    best_kw = min(kw_grid, key=eval_kw_cfg)

    return {
        "q0": q0, "w_ref": w_ref, "q_cqr": q_cqr,
        "q_lo_cqr": q_lo_cqr, "q_hi_cqr": q_hi_cqr,
        "q_lo_pt": q_lo_pt, "q_hi_pt": q_hi_pt,
        "q_calm": q_calm, "q_vol": q_vol,
        "aci_eta": best_aci, "pid_cfg": best_pid, "apid_cfg": best_apid,
        "acqr_pid_cfg": best_acqr_pid, "contina_eta": best_contina,
        "cptc_eta": best_cptc, "corel_eta": best_corel, "kw_cfg": best_kw,
    }


def get_wave_slices(ds_pkg, h, mode, t_idx_ca, t_idx_te):
    if ds_pkg["full_lwr"]:
        wr, dd, dm = compute_local_lwr_wave_speed(
            ds_pkg["speed"], ds_pkg["volume"], ds_pkg["occupancy"], ds_pkg["mask"],
            ds_pkg["mps"], ds_pkg["is_east"], h, mode=mode
        )
    else:
        wr, dd, dm = compute_graph_wave_proxy(
            ds_pkg["speed"], ds_pkg["mask"], ds_pkg["supports"], h, mode=mode
        )
    return (wr[t_idx_ca], dd[t_idx_ca], dm[t_idx_ca]), (wr[t_idx_te], dd[t_idx_te], dm[t_idx_te])


def run_m3_leakage_sentinel_all(ds_name, ds_pkg, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end, tuned, A_sym):
    """Verify bit-exact max_abs_diff == 0.0 across ALL new M3 methods under FUTURE_NAN & FUTURE_EXTREME_9999."""
    h = 12
    hi = HORIZONS.index(h)
    max_h = max(HORIZONS)
    t_idx_te = list(range(t_te_start + L_IN - 1, t_te_end - max_h))

    X_te, Y_te, M_te, C_te = build_samples(ds_pkg["speed"], ds_pkg["mask"], t_te_start, t_te_end, mean_s, std_s)
    T_te = len(X_te)
    check_ks = [int(T_te * 0.30), int(T_te * 0.70)]

    def pred_online(X_sub):
        outs = []
        model.eval()
        with torch.no_grad():
            for i in range(len(X_sub)):
                xb = torch.from_numpy(X_sub[i:i + 1]).to(DEVICE)
                outs.append((model(xb) * std_s + mean_s).cpu().numpy())
        return np.concatenate(outs, axis=0)[:, hi, :, :]  # [T_sub, 3, N]

    Q_base = pred_online(X_te)
    q05_b, p_b, q95_b = Q_base[:, 0, :], Q_base[:, 1, :], Q_base[:, 2, :]
    y_b, m_b = Y_te[:, hi, :], M_te[:, hi, :]
    base_mode = "full_lwr" if ds_pkg["full_lwr"] else "v_only_proxy"
    _, (wr_b, dd_b, dm_b) = get_wave_slices(ds_pkg, h, base_mode, [0], t_idx_te)
    _, (wr_r_b, dd_r_b, dm_r_b) = get_wave_slices(ds_pkg, h, "CF2_reverse", [0], t_idx_te)

    def eval_all_methods(y, q05, p, q95, m, v_now, wr, dd, dm, wr_r, dd_r, dm_r):
        out = {}
        out["Asymmetric_CQR"] = run_asymmetric_cqr(q05, q95, tuned["q_lo_cqr"], tuned["q_hi_cqr"])
        out["Asymmetric_CQR_PID"] = run_asymmetric_cqr_pid(y, q05, q95, m, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=tuned["acqr_pid_cfg"][0], c_sat=tuned["acqr_pid_cfg"][1])
        out["CONTINA"] = run_contina_adapted(y, p, m, tuned["q0"], h, eta_ratio=tuned["contina_eta"])
        out["CPTC"] = run_cptc_adapted(y, p, m, tuned["q_calm"], tuned["q_vol"], h, eta_ratio=tuned["cptc_eta"])
        out["CoRel"] = run_corel_adapted(y, p, m, A_sym, tuned["q0"], h, eta_ratio=tuned["corel_eta"])
        out["LWR_Queue_Warning"] = run_lwr_queue_warning(v_now, wr, tuned["q0"])
        lo_kw, hi_kw, rs_kw = run_kw_bcrc(y, q05, p, q95, m, wr, dd, dm, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=tuned["kw_cfg"][2], gamma_wave=tuned["kw_cfg"][0], gamma_drop=tuned["kw_cfg"][1])
        out["KW_BCRC"] = (lo_kw, hi_kw)
        lo_cf2, hi_cf2, _ = run_kw_bcrc(y, q05, p, q95, m, wr_r, dd_r, dm_r, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=tuned["kw_cfg"][2], gamma_wave=tuned["kw_cfg"][0], gamma_drop=tuned["kw_cfg"][1])
        out["CF2_Reverse"] = (lo_cf2, hi_cf2)
        return out

    base_out = eval_all_methods(y_b, q05_b, p_b, q95_b, m_b, C_te, wr_b, dd_b, dm_b, wr_r_b, dd_r_b, dm_r_b)
    method_max = {k: 0.0 for k in base_out.keys()}

    for pert_mode in ["FUTURE_NAN", "FUTURE_EXTREME_9999"]:
        for k in check_ks:
            t_raw = t_te_start + L_IN - 1 + k
            pkg_p = dict(ds_pkg)
            sp_p = ds_pkg["speed"].copy()
            mk_p = ds_pkg["mask"].copy()
            if pert_mode == "FUTURE_NAN":
                sp_p[t_raw + 1:] = np.nan
                mk_p[t_raw + 1:] = 0.0
            else:
                sp_p[t_raw + 1:] = 9999.0
                mk_p[t_raw + 1:] = 1.0
            pkg_p["speed"] = sp_p
            pkg_p["mask"] = mk_p
            if ds_pkg["volume"] is not None:
                vp = ds_pkg["volume"].copy()
                op = ds_pkg["occupancy"].copy()
                vp[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                op[t_raw + 1:] = np.nan if pert_mode == "FUTURE_NAN" else 9999.0
                pkg_p["volume"] = vp
                pkg_p["occupancy"] = op

            X_p, Y_p, M_p, C_p = build_samples(sp_p, mk_p, t_te_start, t_te_end, mean_s, std_s)
            Q_p = pred_online(X_p[:k + 1])
            _, (wr_p, dd_p, dm_p) = get_wave_slices(pkg_p, h, base_mode, [0], t_idx_te[:k + 1])
            _, (wr_rp, dd_rp, dm_rp) = get_wave_slices(pkg_p, h, "CF2_reverse", [0], t_idx_te[:k + 1])
            pert_out = eval_all_methods(Y_p[:k + 1, hi, :], Q_p[:, 0, :], Q_p[:, 1, :], Q_p[:, 2, :], M_p[:k + 1, hi, :], C_p[:k + 1], wr_p, dd_p, dm_p, wr_rp, dd_rp, dm_rp)
            for mname in base_out:
                d_lo = float(np.max(np.abs(base_out[mname][0][k] - pert_out[mname][0][k])))
                d_hi = float(np.max(np.abs(base_out[mname][1][k] - pert_out[mname][1][k])))
                method_max[mname] = max(method_max[mname], d_lo, d_hi)

    overall_max = max(method_max.values())
    return {
        "dataset": ds_name,
        "overall_max_abs_diff": overall_max,
        "PASS_ZERO_LEAKAGE": bool(overall_max == 0.0),
        "per_method_max_abs_diff": method_max,
    }


def main():
    set_seed(42)
    t_all = time.time()
    print(f"=== Phase M3 (H2/H3/H4 Falsification) on {DEVICE} ({torch.cuda.get_device_name(0)}) ===")

    dataset_specs = [
        ("Tennessee_I24_W", lambda: load_tennessee_full_lwr("I24_W"), 20),
        ("Tennessee_I24_E", lambda: load_tennessee_full_lwr("I24_E"), 20),
        ("METR-LA", lambda: load_vonly_benchmark("METR-LA"), 15),
        ("PEMS-BAY", lambda: load_vonly_benchmark("PEMS-BAY"), 15),
    ]

    sentinel_all = []
    h2_results = {}
    h3_h4_results = {}

    for ds_name, loader, epochs in dataset_specs:
        t0 = time.time()
        print(f"\n==================== [{ds_name}] ====================")
        pkg = loader()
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

        X_tr, Y_tr, M_tr, _ = build_samples(speed, mask, 0, t_tr_end, mean_s, std_s)
        X_va, Y_va, M_va, _ = build_samples(speed, mask, t_va_start, t_va_end, mean_s, std_s)
        X_ca, Y_ca, M_ca, C_ca = build_samples(speed, mask, t_ca_start, t_ca_end, mean_s, std_s)
        X_te, Y_te, M_te, C_te = build_samples(speed, mask, t_te_start, t_te_end, mean_s, std_s)

        t_idx_ca = list(range(t_ca_start + L_IN - 1, t_ca_end - max_h))
        t_idx_te = list(range(t_te_start + L_IN - 1, t_te_end - max_h))
        A_sym = norm_adj(0.5 * (supports[0] + supports[1]))

        backbones = [("GWNet_Std", 1.0, "mae"), ("GWNet_5xTrans", 5.0, "mae")]
        if ds_name == "METR-LA":
            backbones.append(("GWNet_Std_PinballES", 1.0, "pinball"))

        h2_results[ds_name] = {}
        h3_h4_results[ds_name] = {}

        for mtag, rew, es_m in backbones:
            set_seed(42)
            model, vscore = train_backbone(X_tr, Y_tr, M_tr, X_va, Y_va, M_va, supports, mean_s, std_s, reweight_trans=rew, es_metric=es_m, epochs=epochs)
            Q_ca = predict_quantiles(model, X_ca, mean_s, std_s)
            Q_te = predict_quantiles(model, X_te, mean_s, std_s)
            print(f"  [{ds_name} | {mtag}] Val {es_m}={vscore:.3f}")

            h2_results[ds_name][mtag] = {"val_score": round(vscore, 4), "horizons": {}}
            if mtag in ("GWNet_Std", "GWNet_5xTrans"):
                h3_h4_results[ds_name][mtag] = {"horizons": {}}

            horizons_to_run = [12] if es_m == "pinball" else HORIZONS
            for h in horizons_to_run:
                hi = HORIZONS.index(h)
                q05_ca, p_ca, q95_ca = Q_ca[:, hi, 0, :], Q_ca[:, hi, 1, :], Q_ca[:, hi, 2, :]
                q05_te, p_te, q95_te = Q_te[:, hi, 0, :], Q_te[:, hi, 1, :], Q_te[:, hi, 2, :]
                y_ca, m_ca = Y_ca[:, hi, :], M_ca[:, hi, :]
                y_te, m_te = Y_te[:, hi, :], M_te[:, hi, :]

                base_mode = "full_lwr" if pkg["full_lwr"] else "v_only_proxy"
                (wr_ca, dd_ca, dm_ca), (wr_te, dd_te, dm_te) = get_wave_slices(pkg, h, base_mode, t_idx_ca, t_idx_te)
                tuned = equal_budget_tune_all(y_ca, q05_ca, p_ca, q95_ca, m_ca, wr_ca, dd_ca, dm_ca, A_sym, h)
                w_ref = tuned["w_ref"]

                # Bit-exact leakage sentinel on GWNet_Std h=12 for all 4 datasets
                if mtag == "GWNet_Std" and h == 12:
                    sent = run_m3_leakage_sentinel_all(ds_name, pkg, model, mean_s, std_s, t_ca_start, t_ca_end, t_te_start, t_te_end, tuned, A_sym)
                    sentinel_all.append(sent)
                    print(f"  [M3 Sentinel {ds_name}] max_abs_diff={sent['overall_max_abs_diff']} | PASS={sent['PASS_ZERO_LEAKAGE']}")

                # Run all 13 H2 methods
                method_outputs = {}
                method_outputs["Split_CP"] = (*run_split_cp(p_te, tuned["q0"]), None, False)
                method_outputs["CQR"] = (*run_cqr(q05_te, q95_te, tuned["q_cqr"]), None, False)
                method_outputs["ACI_Delayed"] = (*run_aci_delayed(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=tuned["aci_eta"]), None, False)
                p_e, p_c, p_g = tuned["pid_cfg"]
                method_outputs["Conformal_PID"] = (*run_conformal_pid(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=p_e, c_sat=p_c, gamma_d=p_g), None, False)
                method_outputs["Asymmetric_PID"] = (*run_asymmetric_pid(y_te, p_te, m_te, tuned["q_lo_pt"], tuned["q_hi_pt"], h, eta_ratio=tuned["apid_cfg"][0], c_sat=tuned["apid_cfg"][1]), None, False)
                method_outputs["Asymmetric_CQR"] = (*run_asymmetric_cqr(q05_te, q95_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"]), None, False)
                method_outputs["Asymmetric_CQR_PID"] = (*run_asymmetric_cqr_pid(y_te, q05_te, q95_te, m_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=tuned["acqr_pid_cfg"][0], c_sat=tuned["acqr_pid_cfg"][1]), None, False)
                method_outputs["CONTINA"] = (*run_contina_adapted(y_te, p_te, m_te, tuned["q0"], h, eta_ratio=tuned["contina_eta"]), None, False)
                method_outputs["CPTC"] = (*run_cptc_adapted(y_te, p_te, m_te, tuned["q_calm"], tuned["q_vol"], h, eta_ratio=tuned["cptc_eta"]), None, False)
                method_outputs["CoRel"] = (*run_corel_adapted(y_te, p_te, m_te, A_sym, tuned["q0"], h, eta_ratio=tuned["corel_eta"]), None, False)
                lo_cs, hi_cs, prob_cs = run_cost_sensitive_classifier(y_ca, p_ca, m_ca, y_te, p_te, tuned["q0"])
                method_outputs["CostSensitive_Classifier"] = (lo_cs, hi_cs, prob_cs, False)
                if pkg["full_lwr"]:
                    method_outputs["LWR_Queue_Warning"] = (*run_lwr_queue_warning(C_te, wr_te, tuned["q0"]), wr_te, False)

                gw_w, gw_d, gw_e = tuned["kw_cfg"]
                lo_kw, hi_kw, rs_kw = run_kw_bcrc(y_te, q05_te, p_te, q95_te, m_te, wr_te, dd_te, dm_te, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=gw_e, gamma_wave=gw_w, gamma_drop=gw_d)
                method_outputs["KW_BCRC"] = (lo_kw, hi_kw, rs_kw, True)

                evals = {}
                bvecs = {}
                for mname, (lo_a, hi_a, r_a, use_h) in method_outputs.items():
                    ev, bv = compute_unified_eval(y_te, p_te, m_te, C_te, lo_a, hi_a, w_ref, risk_score=r_a, use_human_gate=use_h)
                    evals[mname] = ev
                    bvecs[mname] = bv
                if not pkg["full_lwr"]:
                    evals["LWR_Queue_Warning"] = {"status": "N/A (no q/o)"}

                # Paired statistical tests: KW_BCRC vs every baseline on L_eng_net
                raw_p = {}
                deltas = {}
                kw_bv = bvecs["KW_BCRC"]["L_eng_net"]
                for mname in method_outputs:
                    if mname == "KW_BCRC":
                        continue
                    pv, dl = paired_block_test(kw_bv, bvecs[mname]["L_eng_net"])
                    raw_p[mname] = pv
                    deltas[mname] = round(dl, 4)
                adj_p = holm_bonferroni(raw_p)

                h2_results[ds_name][mtag]["horizons"][f"h{h}_{h*5}min"] = {
                    "w_ref_split_cp": round(w_ref, 3),
                    "methods": evals,
                    "stats_KW_vs_baselines_L_eng_net": {
                        k: {"p_raw": round(raw_p[k], 5), "p_holm": adj_p[k], "cliffs_delta": deltas[k]}
                        for k in raw_p
                    },
                }

                if h == 12:
                    kw_m = evals["KW_BCRC"]
                    acqr_m = evals["Asymmetric_CQR_PID"]
                    cqr_m = evals["CQR"]
                    apid_m = evals["Asymmetric_PID"]
                    print(
                        f"    [{mtag} h=12] L_eng_net: KW={kw_m['L_eng_net_after_human']['val']:.4f} | "
                        f"AsymCQR_PID={acqr_m['L_eng_net_after_human']['val']:.4f} (p_holm={adj_p['Asymmetric_CQR_PID']}, d={deltas['Asymmetric_CQR_PID']}) | "
                        f"CQR={cqr_m['L_eng_net_after_human']['val']:.4f} | AsymPID={apid_m['L_eng_net_after_human']['val']:.4f} | "
                        f"ShkCov: KW={kw_m['shock_onset_cov']['val']*100:.1f}% vs CQR={cqr_m['shock_onset_cov']['val']*100:.1f}% | "
                        f"W: KW={kw_m['mean_width_mph']['val']:.2f} vs AsymPID={apid_m['mean_width_mph']['val']:.2f}"
                    )

                # H3 Ablations & H4 Physical Counterfactuals (for h=6 and h=12 on Std & 5xTrans)
                if mtag in ("GWNet_Std", "GWNet_5xTrans") and h in (6, 12):
                    ab_cf_evals = {"KW_BCRC_Full": evals["KW_BCRC"]}
                    ab_cf_bvecs = {"KW_BCRC_Full": bvecs["KW_BCRC"]}

                    # H3 Ablations
                    abl_specs = [
                        ("Abl1_no_WavePrior", dict(use_wave_prior=False, use_asymmetric=True, use_online_calib=True), True),
                        ("Abl2_no_AsymSplit", dict(use_wave_prior=True, use_asymmetric=False, use_online_calib=True), True),
                        ("Abl3_no_OnlineCalib", dict(use_wave_prior=True, use_asymmetric=True, use_online_calib=False), True),
                        ("Abl4_no_HumanGate", dict(use_wave_prior=True, use_asymmetric=True, use_online_calib=True), False),
                    ]
                    for aname, akw, a_hum in abl_specs:
                        q_lo_use = tuned["q_cqr"] if not akw["use_asymmetric"] else tuned["q_lo_cqr"]
                        q_hi_use = tuned["q_cqr"] if not akw["use_asymmetric"] else tuned["q_hi_cqr"]
                        lo_a, hi_a, rs_a = run_kw_bcrc(y_te, q05_te, p_te, q95_te, m_te, wr_te, dd_te, dm_te, q_lo_use, q_hi_use, h, eta_ratio=gw_e, gamma_wave=gw_w, gamma_drop=gw_d, **akw)
                        ev_a, bv_a = compute_unified_eval(y_te, p_te, m_te, C_te, lo_a, hi_a, w_ref, risk_score=rs_a, use_human_gate=a_hum)
                        ab_cf_evals[aname] = ev_a
                        ab_cf_bvecs[aname] = bv_a

                    # H4 Physical Counterfactuals
                    cf_modes = ["CF1_remove", "CF2_reverse", "CF3_shuffle_dx", "CF6_data_lag"]
                    if pkg["full_lwr"]:
                        cf_modes.insert(3, "CF5_fixed_w")
                    for cf_m in cf_modes:
                        _, (wr_c, dd_c, dm_c) = get_wave_slices(pkg, h, cf_m, [0], t_idx_te)
                        lo_c, hi_c, rs_c = run_kw_bcrc(y_te, q05_te, p_te, q95_te, m_te, wr_c, dd_c, dm_c, tuned["q_lo_cqr"], tuned["q_hi_cqr"], h, eta_ratio=gw_e, gamma_wave=gw_w, gamma_drop=gw_d)
                        ev_c, bv_c = compute_unified_eval(y_te, p_te, m_te, C_te, lo_c, hi_c, w_ref, risk_score=rs_c, use_human_gate=True)
                        ab_cf_evals[cf_m] = ev_c
                        ab_cf_bvecs[cf_m] = bv_c

                    # Paired tests KW_BCRC_Full vs each Ablation & Counterfactual on L_eng_net and shock_cov
                    rp_l, dl_l, rp_s, dl_s = {}, {}, {}, {}
                    for kname in ab_cf_evals:
                        if kname == "KW_BCRC_Full":
                            continue
                        p1, d1 = paired_block_test(ab_cf_bvecs["KW_BCRC_Full"]["L_eng_net"], ab_cf_bvecs[kname]["L_eng_net"])
                        p2, d2 = paired_block_test(ab_cf_bvecs["KW_BCRC_Full"]["shock_cov"], ab_cf_bvecs[kname]["shock_cov"])
                        rp_l[kname], dl_l[kname] = p1, round(d1, 4)
                        rp_s[kname], dl_s[kname] = p2, round(d2, 4)
                    adj_l = holm_bonferroni(rp_l)
                    adj_s = holm_bonferroni(rp_s)

                    h3_h4_results[ds_name][mtag]["horizons"][f"h{h}_{h*5}min"] = {
                        "variants": ab_cf_evals,
                        "stats_vs_full_L_eng_net": {k: {"p_raw": round(rp_l[k], 5), "p_holm": adj_l[k], "cliffs_delta": dl_l[k]} for k in rp_l},
                        "stats_vs_full_shock_cov": {k: {"p_raw": round(rp_s[k], 5), "p_holm": adj_s[k], "cliffs_delta": dl_s[k]} for k in rp_s},
                    }

        print(f"Done [{ds_name}] in {time.time()-t0:.1f}s")

    # Save Deliverables 1, 2, 3
    with open(os.path.join(M3_LOGS, "m3_leakage_sentinel_all.json"), "w", encoding="utf-8") as f:
        json.dump({"ALL_DATASETS_PASS": all(s["PASS_ZERO_LEAKAGE"] for s in sentinel_all), "datasets": sentinel_all}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M3_LOGS, "m3_h2_main_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(h2_results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(M3_LOGS, "m3_h3_h4_ablation_counterfactual.json"), "w", encoding="utf-8") as f:
        json.dump(h3_h4_results, f, indent=2, ensure_ascii=False)

    # Generate Deliverable 2b: m3_summary_report.md
    md = ["# Phase M3（H2 / H3 / H4 核心归因与反事实证伪）完整原始结果汇总", ""]
    md.append("## 一、全方法位级因果防泄漏哨兵（`m3_leakage_sentinel_all.json`）")
    for s in sentinel_all:
        md.append(f"- `{s['dataset']}`: `overall_max_abs_diff = {s['overall_max_abs_diff']}` | `PASS = {s['PASS_ZERO_LEAKAGE']}`")
    md.append("")
    md.append("## 二、H2 主对照表（$h=12$ = 60 min；完整 $h=3,6,12$ 见 `m3_h2_main_comparison.json`）")
    for ds_name, dm in h2_results.items():
        for mtag, mv in dm.items():
            hv = mv["horizons"].get("h12_60min")
            if not hv:
                continue
            md.append(f"### {ds_name} | {mtag} ($W_{{\\text{{ref}}}} = {hv['w_ref_split_cp']}$ mph)")
            md.append("| 方法 | OvCov | ExPostTr | ExAnteHR | DnMissTr | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ [95% CI] | $p_{\\text{holm}}$ / Cliff $\\delta$ (KW vs Base) | 人工利用率 |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            st_map = hv["stats_KW_vs_baselines_L_eng_net"]
            for mname, ev in hv["methods"].items():
                if "status" in ev:
                    md.append(f"| `{mname}` | N/A | N/A | N/A | N/A | N/A | N/A | {ev['status']} | — | — |")
                    continue
                def f1(k):
                    v = ev[k]["val"]
                    return f"{v*100:.1f}%" if v is not None else "N/A"
                ln = ev["L_eng_net_after_human"]
                ln_s = f"{ln['val']:.4f} [{ln['ci95'][0]:.4f},{ln['ci95'][1]:.4f}]" if ln["val"] is not None else "N/A"
                st_s = "—" if mname == "KW_BCRC" else f"{st_map[mname]['p_holm']:.4f} / {st_map[mname]['cliffs_delta']:+.2f}"
                md.append(f"| `{mname}` | {f1('overall_cov')} | {f1('expost_transition_cov')} | {f1('exante_highrisk_cov')} | {f1('downside_miss_rate_expost_trans')} | {f1('shock_onset_cov')} | {ev['mean_width_mph']['val']:.2f} | {ln_s} | {st_s} | {ev['human_budget_util']*100:.1f}% |")
            md.append("")

    md.append("## 三、H3 消融与 H4 物理反事实对照表（`GWNet_Std`, $h=12$）")
    for ds_name, dm in h3_h4_results.items():
        hv = dm["GWNet_Std"]["horizons"].get("h12_60min")
        if not hv:
            continue
        md.append(f"### {ds_name} | GWNet_Std ($h=12$)")
        md.append("| 变体 | ExPostTr | ExAnteHR | ShkCov | Width | $\\mathcal{L}_{\\text{eng,net}}$ | $p_{\\text{holm}}$ / Cliff $\\delta$ ($\\mathcal{L}_{\\text{eng}}$) | $p_{\\text{holm}}$ / Cliff $\\delta$ (ShkCov) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        sl = hv["stats_vs_full_L_eng_net"]
        ss = hv["stats_vs_full_shock_cov"]
        for vname, ev in hv["variants"].items():
            def f1(k):
                v = ev[k]["val"]
                return f"{v*100:.1f}%" if v is not None else "N/A"
            s1 = "—" if vname == "KW_BCRC_Full" else f"{sl[vname]['p_holm']:.4f} / {sl[vname]['cliffs_delta']:+.2f}"
            s2 = "—" if vname == "KW_BCRC_Full" else f"{ss[vname]['p_holm']:.4f} / {ss[vname]['cliffs_delta']:+.2f}"
            md.append(f"| `{vname}` | {f1('expost_transition_cov')} | {f1('exante_highrisk_cov')} | {f1('shock_onset_cov')} | {ev['mean_width_mph']['val']:.2f} | {ev['L_eng_net_after_human']['val']:.4f} | {s1} | {s2} |")
        md.append("")

    with open(os.path.join(M3_LOGS, "m3_summary_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\n=== Phase M3 ALL DONE in {time.time()-t_all:.1f}s | Outputs in: {M3_LOGS} ===")


if __name__ == "__main__":
    main()
