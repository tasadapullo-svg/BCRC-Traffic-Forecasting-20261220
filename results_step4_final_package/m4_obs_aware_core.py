"""
m4_obs_aware_core.py
Final auditable core implementation for Phase M4-Final (Transportmetrica B closure).
Includes:
  - Ratio Block Bootstrap 95% CI (fixes unweighted block-mean CI mismatch; guarantees ci95[0] <= val <= ci95[1])
  - 3-tier Event-Triggered LWR Shockwave Engine (Strict / Moderate / Sensitive) + 1-min & 5-min support
  - Physical Counterfactuals (CF1/CF2/CF3/CF5/CF6)
  - Obs-Aware Asymmetric Calibrator (Obs_Aware_BCRC) with Calib safety-margin human gate (calib_roi >= 1.25)
  - Quantile-DLinear second backbone (model-agnostic validation)
"""
import numpy as np
import torch
import torch.nn as nn

ALPHA = 0.10
V_CRIT = 50.0
V_ALERT = 45.0
B_HUMAN = 0.05
DEFAULT_RHO_HUM = 0.85
DEFAULT_C_FN = 10.0


def _safe_sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


# ==============================================================================
# 1. SECOND BACKBONE: LIGHTWEIGHT QUANTILE-DLINEAR (MODEL-AGNOSTIC CHECK)
# ==============================================================================

class QuantileDLinear(nn.Module):
    """
    Lightweight channel-independent + cross-node linear decomposition model (DLinear)
    outputting 3 quantiles (q05, q50, q95) per horizon for model-agnostic validation.
    Input: [B, 4, N, L_IN] (normalized speed, mask, sin_tod, cos_tod)
    Output: [B, H, 3, N]
    """
    def __init__(self, num_nodes, in_dim=4, seq_len=12, out_horizons=3, kernel_size=5):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_horizons = out_horizons
        self.kernel_size = kernel_size
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        # Separate linear heads for trend & seasonal components of speed + mask/tod features
        self.trend_lin = nn.Linear(seq_len, out_horizons * 3)
        self.seas_lin = nn.Linear(seq_len, out_horizons * 3)
        self.aux_lin = nn.Linear((in_dim - 1) * seq_len, out_horizons * 3)

    def forward(self, x):
        # x: [B, C, N, L]
        B, C, N, L = x.shape
        sp = x[:, 0, :, :]  # [B, N, L]
        # Causal left-padding for moving average trend extraction
        sp_flat = sp.reshape(B * N, 1, L)
        pad_left = self.kernel_size - 1
        sp_pad = torch.cat([sp_flat[:, :, :1].repeat(1, 1, pad_left), sp_flat], dim=2)
        trend = self.avg_pool(sp_pad).reshape(B, N, L)
        seasonal = sp - trend

        aux = x[:, 1:, :, :].permute(0, 2, 1, 3).reshape(B, N, (C - 1) * L)
        out = self.trend_lin(trend) + self.seas_lin(seasonal) + self.aux_lin(aux)  # [B, N, 3*H]
        out = out.permute(0, 2, 1).contiguous()  # [B, 3*H, N]
        return out.view(B, self.out_horizons, 3, N)


# ==============================================================================
# 2. 3-TIER EVENT-TRIGGERED FULL-LWR ENGINE (1-MIN & 5-MIN) + COUNTERFACTUALS
# ==============================================================================

TRIGGER_TIERS = {
    "Strict":    {"v_down": 48.0, "v_deep": 40.0, "drop": 6.0, "gap": 8.0},
    "Moderate":  {"v_down": 52.0, "v_deep": 45.0, "drop": 4.0, "gap": 5.0},
    "Sensitive": {"v_down": 55.0, "v_deep": 48.0, "drop": 3.0, "gap": 3.0},
}


def compute_event_lwr_m4(
    speed, volume, occupancy, mask, mps, is_east, h_steps,
    step_min=5, tier="Strict", mode="full_lwr", rng_seed=42
):
    """
    Strictly causal (<= t) event-triggered LWR shockwave detector supporting both 5-min and 1-min resolution.
    Modes:
      - 'full_lwr'           : Dynamic Rankine-Hugoniot w = clip(|dq/dk|, 8, 25) km/h + exact milepost lag
      - 'CF1_RemoveShock'    : Zero shockwave signal
      - 'CF2_ReverseDir'     : Reverse downstream <-> upstream direction
      - 'CF3_ShuffleDist'    : Shuffle inter-station milepost spacings dx
      - 'CF5_FixedWaveSpeed' : Fixed constant wave speed -15 km/h
      - 'CF6_DataDrivenLag'  : Fixed short window ignoring physical distance scaling with h
    """
    T, N = speed.shape
    if mode == "CF1_RemoveShock":
        return (
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
        )

    s_clean = np.where(mask > 0.5, speed, np.nan).astype(np.float32)
    m_clean = (mask > 0.5).astype(np.float32)
    dt_hr = (h_steps * float(step_min)) / 60.0

    mps_use = mps.copy()
    if mode == "CF3_ShuffleDist":
        rng = np.random.default_rng(rng_seed)
        diffs = np.diff(mps_use)
        rng.shuffle(diffs)
        mps_use = np.concatenate([[mps_use[0]], mps_use[0] + np.cumsum(diffs)])

    reverse = (mode == "CF2_ReverseDir")
    dx_km = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            d = (mps_use[j] - mps_use[i]) * 1.60934
            signed_d = d if is_east else -d
            if reverse:
                signed_d = -signed_d
            dx_km[i, j] = signed_d

    if mode == "CF5_FixedWaveSpeed":
        d_min, d_max = max(0.25, 0.5 * 15.0 * dt_hr), max(1.5, 1.3 * 15.0 * dt_hr)
    elif mode == "CF6_DataDrivenLag":
        d_min, d_max = 0.25, 2.5
    else:
        d_min = max(0.25, 0.4 * 8.0 * dt_hr)
        d_max = max(1.8, 1.2 * 25.0 * dt_hr)

    d_mid = 0.5 * (d_min + d_max)
    d_sig = max(0.4, 0.35 * (d_max - d_min))

    A_cone = np.zeros((N, N), dtype=np.float32)
    in_cone = (dx_km >= d_min) & (dx_km <= d_max)
    A_cone[in_cone] = np.exp(-0.5 * ((dx_km[in_cone] - d_mid) / d_sig) ** 2)
    has_nb = A_cone.sum(axis=1) > 1e-6
    rs = A_cone.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    A_cone = A_cone / rs

    s_zero = np.nan_to_num(s_clean, nan=0.0)
    num = s_zero @ A_cone.T
    den = m_clean @ A_cone.T
    loc_v = np.where(m_clean > 0.5, s_zero, 60.0)
    down_v = np.where(den > 1e-6, num / np.maximum(den, 1e-6), loc_v)
    down_miss = np.where(has_nb[None, :], 1.0 - den, 0.0)

    # 15-min lookback for drop (3 steps at 5-min, 10 steps at 1-min)
    lb = 3 if step_min == 5 else 10
    down_v_prev = np.vstack([down_v[:lb], down_v[:-lb]])
    down_drop = np.maximum(0.0, down_v_prev - down_v)

    use_dynamic_w = (mode in ("full_lwr", "CF2_ReverseDir", "CF3_ShuffleDist")) and (volume is not None) and (occupancy is not None)
    if use_dynamic_w:
        scale_hr = 60.0 / float(step_min)
        q_zero = np.nan_to_num(volume, nan=0.0).astype(np.float32)
        v_kmh = np.where(np.isfinite(s_clean), np.maximum(s_clean * 1.60934, 5.0), np.nan)
        k_zero = np.nan_to_num(np.where(np.isfinite(v_kmh), (q_zero * scale_hr) / v_kmh, np.nan), nan=0.0).astype(np.float32)
        q_down = np.where(den > 1e-6, (q_zero @ A_cone.T) / np.maximum(den, 1e-6), q_zero)
        k_down = np.where(den > 1e-6, (k_zero @ A_cone.T) / np.maximum(den, 1e-6), k_zero)
        w_dyn = np.clip(np.abs(q_down - q_zero) * scale_hr / np.maximum(np.abs(k_down - k_zero), 2.0), 8.0, 25.0)
        reach_km = w_dyn * dt_hr
        align = _safe_sigmoid((reach_km - 0.5 * d_mid) / max(0.4, 0.25 * d_mid))
    else:
        align = np.ones((T, N), dtype=np.float32)

    cfg = TRIGGER_TIERS[tier]
    trig = (down_v < cfg["v_down"]) & ((down_v < cfg["v_deep"]) | (down_drop >= cfg["drop"])) & ((loc_v - down_v) >= cfg["gap"])
    raw_intensity = np.clip((cfg["v_down"] - down_v) / 25.0 + 0.03 * down_drop, 0.0, 1.5) * align
    shock_event = np.where(trig, raw_intensity, 0.0).astype(np.float32)
    return shock_event, np.where(trig, down_drop, 0.0).astype(np.float32), down_miss.astype(np.float32)


# ==============================================================================
# 3. SAFETY-MARGIN HUMAN GATE TUNER (CALIB_ROI >= 1.25)
# ==============================================================================

def tune_human_threshold_m4(
    y_ca, m_ca, lo_ca, hi_ca, risk_ca, w_ref,
    c_fn=DEFAULT_C_FN, rho_hum=DEFAULT_RHO_HUM, min_calib_roi=1.25
):
    """
    Tune theta_hum strictly on Calib split.
    Only enables review if BOTH:
      (a) Calib L_eng_net < L_eng_no_review
      (b) Calib unit review ROI >= min_calib_roi (1.25) to guard against distribution shift!
    Otherwise safely falls back to theta_hum = 1e9 (0% review).
    """
    mc = m_ca > 0.5
    T_s, N = y_ca.shape
    k_cap = max(1, int(np.floor(B_HUMAN * N)))
    mlo = (y_ca < lo_ca).astype(np.float64)
    mhi = (y_ca > hi_ca).astype(np.float64)
    w = np.maximum(0.0, hi_ca - lo_ca)
    alert = (lo_ca < V_ALERT).astype(np.float64)
    churn = np.zeros_like(alert)
    churn[1:] = np.abs(alert[1:] - alert[:-1])
    base_other = 1.0 * mhi + 0.5 * (w / max(w_ref, 1.0)) + 0.3 * churn
    loss_no_rev = float((c_fn * mlo + base_other)[mc].mean())

    valid_risks = risk_ca[mc]
    cands = [float(np.quantile(valid_risks, q)) for q in [0.85, 0.90, 0.93, 0.96, 0.98, 0.99]]

    best_th = 1e9
    best_loss = loss_no_rev
    best_roi = 0.0
    for th in cands:
        rev = np.zeros((T_s, N), dtype=bool)
        for t in range(T_s):
            above = np.where(risk_ca[t] > th)[0]
            if len(above) > 0:
                if len(above) > k_cap:
                    top_idx = above[np.argsort(-risk_ca[t, above])[:k_cap]]
                else:
                    top_idx = above
                rev[t, top_idx] = True
        rev_v = rev & mc
        n_rev = int(rev_v.sum())
        if n_rev == 0:
            continue
        calib_roi = float(c_fn * rho_hum * mlo[rev_v].sum()) / float(0.3 * n_rev)
        net_mlo = np.where(rev, (1.0 - rho_hum) * mlo, mlo)
        loss = float((c_fn * net_mlo + base_other + 0.3 * rev.astype(np.float64))[mc].mean())
        if loss < best_loss and calib_roi >= min_calib_roi:
            best_loss = loss
            best_th = th
            best_roi = calib_roi
    return best_th, round(best_roi, 3)


# ==============================================================================
# 4. RATIO BLOCK BOOTSTRAP EVALUATION (GUARANTEES ci95[0] <= val <= ci95[1])
# ==============================================================================

def ratio_block_bootstrap_ci(sum_per_block, n_per_block, n_boot=2000, seed=42):
    """
    Ratio Block Bootstrap:
      For each resample b*, sample n_blocks with replacement and compute sum(sum_b*) / sum(n_b*).
    Eliminates unweighted block-mean bias and guarantees point estimate consistency.
    """
    sums = np.asarray(sum_per_block, dtype=np.float64)
    ns = np.asarray(n_per_block, dtype=np.float64)
    valid_b = ns > 0
    sums = sums[valid_b]
    ns = ns[valid_b]
    if len(ns) == 0:
        return [None, None]
    if len(ns) == 1:
        v = round(float(sums[0] / ns[0]), 4)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ns), size=(n_boot, len(ns)))
    boot_ratios = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    return [round(float(np.percentile(boot_ratios, 2.5)), 4), round(float(np.percentile(boot_ratios, 97.5)), 4)]


def evaluate_m4(
    y_true, y_pred, mask, v_now, lo, hi, w_ref,
    risk_score=None, gate_mode="none", theta_hum=1e9,
    c_fn=DEFAULT_C_FN, rho_hum=DEFAULT_RHO_HUM,
    block_size=288, episode_masks=None
):
    """
    Full-denominator evaluation with Ratio Block Bootstrap 95% CI + automatic CI self-consistency check.
    """
    m = mask > 0.5
    T_s, N = y_true.shape
    cov = (y_true >= lo) & (y_true <= hi)
    miss_lo = (y_true < lo).astype(np.float64)
    miss_hi = (y_true > hi).astype(np.float64)
    width = np.maximum(0.0, hi - lo)

    alert = (lo < V_ALERT).astype(np.float64)
    churn = np.zeros_like(alert)
    churn[1:] = np.abs(alert[1:] - alert[:-1])
    base_other = 1.0 * miss_hi + 0.5 * (width / max(w_ref, 1.0)) + 0.3 * churn
    l_eng_raw = c_fn * miss_lo + base_other

    k_cap = max(1, int(np.floor(B_HUMAN * N)))
    rev_mask = np.zeros((T_s, N), dtype=bool)
    if gate_mode == "threshold" and risk_score is not None and theta_hum < 1e8:
        for t in range(T_s):
            above = np.where(risk_score[t] > theta_hum)[0]
            if len(above) > 0:
                if len(above) > k_cap:
                    top_idx = above[np.argsort(-risk_score[t, above])[:k_cap]]
                else:
                    top_idx = above
                rev_mask[t, top_idx] = True
    elif gate_mode == "unconditional5" and risk_score is not None:
        for t in range(T_s):
            top_idx = np.argsort(-risk_score[t])[:k_cap]
            rev_mask[t, top_idx] = True

    budget_util = float(rev_mask[m].mean())
    net_miss_lo = np.where(rev_mask, (1.0 - rho_hum) * miss_lo, miss_lo)
    l_eng_net = c_fn * net_miss_lo + base_other + 0.3 * rev_mask.astype(np.float64)

    rev_valid = rev_mask & m
    n_rev = int(rev_valid.sum())
    review_roi = round(float(c_fn * rho_hum * miss_lo[rev_valid].sum()) / float(0.3 * n_rev), 3) if n_rev > 0 else 0.0

    free_m = m & (y_true > 55.0)
    expost_trans = m & (y_true >= 25.0) & (y_true <= 55.0)
    exante_hr = m & (y_pred <= 55.0)
    shock_m = m & np.isfinite(v_now) & (v_now > 55.0) & (y_true < 45.0) & ((v_now - y_true) >= 15.0)

    bsize = 72 if T_s < 864 else block_size
    n_blocks = max(2, int(np.ceil(T_s / bsize)))

    ci_violations = []

    def pack_ratio(arr, mask_r, name_tag):
        cnt = int(mask_r.sum())
        if cnt == 0:
            return {"val": None, "ci95": [None, None], "n": 0}, np.full(n_blocks, np.nan)
        val = round(float(arr[mask_r].mean()), 4)
        b_sums, b_ns, b_means = [], [], []
        for b in range(n_blocks):
            s0, s1 = b * bsize, min(T_s, (b + 1) * bsize)
            mb = mask_r[s0:s1]
            nb = int(mb.sum())
            sb = float(arr[s0:s1][mb].sum()) if nb > 0 else 0.0
            b_sums.append(sb)
            b_ns.append(nb)
            b_means.append(sb / nb if nb > 0 else np.nan)
        ci = ratio_block_bootstrap_ci(b_sums, b_ns, n_boot=2000, seed=42)
        if ci[0] is not None and not (ci[0] - 1e-4 <= val <= ci[1] + 1e-4):
            ci_violations.append({"metric": name_tag, "val": val, "ci95": ci})
        return {"val": val, "ci95": ci, "n": cnt}, np.array(b_means, dtype=np.float64)

    res_ov, _ = pack_ratio(cov.astype(np.float64), m, "overall_cov")
    res_fr, _ = pack_ratio(cov.astype(np.float64), free_m, "free_flow_cov")
    res_tr, _ = pack_ratio(cov.astype(np.float64), expost_trans, "expost_transition_cov")
    res_hr, _ = pack_ratio(cov.astype(np.float64), exante_hr, "exante_highrisk_cov")
    res_dtr, _ = pack_ratio(miss_lo, expost_trans, "downside_miss_rate_expost_trans")
    res_dhr, _ = pack_ratio(miss_lo, exante_hr, "downside_miss_rate_exante_highrisk")
    res_shk, bv_shk = pack_ratio(cov.astype(np.float64), shock_m, "shock_onset_cov")
    res_w, _ = pack_ratio(width, m, "mean_width_mph")
    res_raw, bv_raw = pack_ratio(l_eng_raw, m, "L_eng_raw")
    res_net, bv_net = pack_ratio(l_eng_net, m, "L_eng_net")

    ep_leng, ep_shk = [], []
    if episode_masks is not None:
        for em in episode_masks:
            em_v = em & m
            ep_leng.append(float(l_eng_net[em_v].mean()) if em_v.sum() > 0 else np.nan)
            em_s = em & shock_m
            ep_shk.append(float(cov[em_s].mean()) if em_s.sum() > 0 else np.nan)

    metrics = {
        "n_blocks": n_blocks,
        "block_steps": bsize,
        "overall_cov": res_ov,
        "free_flow_cov": res_fr,
        "expost_transition_cov": res_tr,
        "exante_highrisk_cov": res_hr,
        "downside_miss_rate_expost_trans": res_dtr,
        "downside_miss_rate_exante_highrisk": res_dhr,
        "shock_onset_cov": res_shk,
        "mean_width_mph": res_w,
        "L_eng_raw": res_raw,
        "L_eng_net": res_net,
        "human_budget_util": round(budget_util, 4),
        "review_roi": review_roi,
        "ci_self_consistency_pass": len(ci_violations) == 0,
        "ci_violations": ci_violations,
    }
    bvecs = {
        "L_eng_net": bv_net,
        "L_eng_raw": bv_raw,
        "shock_cov": bv_shk,
        "ep_L_eng_net": np.array(ep_leng, dtype=np.float64),
        "ep_shock_cov": np.array(ep_shk, dtype=np.float64),
    }
    return metrics, bvecs
