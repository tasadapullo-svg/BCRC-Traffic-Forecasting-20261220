"""
m3_5_obs_aware_core.py
Phase M3.5 Core Implementation: Obs-Aware Asymmetric Calibrator (Obs_Aware_BCRC)
Surgical upgrades over M3:
  1. Unified Base: Asymmetric_CQR_PID (heteroscedastic quantiles + 10:1 delayed damped PID).
  2. Full-LWR Mode (Tennessee I24_W / I24_E): Event-Triggered LWR Feedforward — activates ONLY when
     downstream stations in the physical LWR arrival cone (tau = dx/|w|) exhibit shockwave formation
     while target station is still upstream free-flow/transition; zero width penalty in calm periods.
  3. v-Only Degradation Mode (METR-LA / PEMS-BAY): Cleanly degrades to Asymmetric_CQR_PID base +
     Threshold-Triggered Human Gate without fabricating LWR wave speed.
  4. Threshold-Triggered Human Verification Gate (B_t <= 5.0%, rho_hum = 0.85, full denominator):
     Calib-tuned risk threshold theta_hum allows 0% escalation in calm periods and selective
     high-ROI escalation during genuine high-risk events.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

ALPHA = 0.10
V_CRIT = 50.0
V_ALERT = 45.0
B_HUMAN = 0.05
RHO_HUM = 0.85


def _safe_sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


# ==============================================================================
# 1. EVENT-TRIGGERED FULL-LWR WAVE ENGINE & PHYSICAL COUNTERFACTUALS
# ==============================================================================

def compute_event_lwr_signals(speed, volume, occupancy, mask, mps, is_east, h_steps, mode="full_lwr", rng_seed=42):
    """
    Strictly causal (<= t) event-triggered LWR shockwave detector for Full-LWR corridors (v, q, o + mileposts).
    Modes:
      - 'full_lwr'        : Dynamic Rankine-Hugoniot wave speed w = clip(|dq/dk|, 8, 25) km/h + exact milepost lag
      - 'CF1_RemoveShock' : Zero shockwave signal
      - 'CF2_ReverseDir'  : Reverse downstream <-> upstream direction
      - 'CF3_ShuffleDist' : Shuffle inter-station milepost spacings dx
      - 'CF5_FixedWaveSpeed' : Fixed constant wave speed -15 km/h
      - 'CF6_DataDrivenLag'  : Fixed 1-hop/short window ignoring physical distance scaling with h
    Returns:
      shock_event [T, N] in [0, 1] : sparse event-triggered shockwave intensity (0 in calm free-flow!)
      down_drop   [T, N] >= 0      : causal downstream speed drop (mph)
      down_miss   [T, N] in [0, 1] : downstream missingness ratio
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
    dt_hr = (h_steps * 5.0) / 60.0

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
        d_min, d_max = max(0.3, 0.5 * 15.0 * dt_hr), max(2.0, 1.3 * 15.0 * dt_hr)
    elif mode == "CF6_DataDrivenLag":
        d_min, d_max = 0.3, 2.5
    else:
        d_min = max(0.3, 0.4 * 8.0 * dt_hr)
        d_max = max(2.5, 1.2 * 25.0 * dt_hr)

    d_mid = 0.5 * (d_min + d_max)
    d_sig = max(0.5, 0.35 * (d_max - d_min))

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

    # 3-step (15-min) downstream drop captures genuine shockwave onset cleanly
    down_v_prev3 = np.vstack([down_v[:3], down_v[:-3]])
    down_drop = np.maximum(0.0, down_v_prev3 - down_v)

    use_dynamic_w = (mode in ("full_lwr", "CF2_ReverseDir", "CF3_ShuffleDist")) and (volume is not None) and (occupancy is not None)
    if use_dynamic_w:
        q_zero = np.nan_to_num(volume, nan=0.0).astype(np.float32)
        v_kmh = np.where(np.isfinite(s_clean), np.maximum(s_clean * 1.60934, 5.0), np.nan)
        k_zero = np.nan_to_num(np.where(np.isfinite(v_kmh), (q_zero * 12.0) / v_kmh, np.nan), nan=0.0).astype(np.float32)
        q_down = np.where(den > 1e-6, (q_zero @ A_cone.T) / np.maximum(den, 1e-6), q_zero)
        k_down = np.where(den > 1e-6, (k_zero @ A_cone.T) / np.maximum(den, 1e-6), k_zero)
        w_dyn = np.clip(np.abs(q_down - q_zero) * 12.0 / np.maximum(np.abs(k_down - k_zero), 2.0), 8.0, 25.0)
        reach_km = w_dyn * dt_hr
        align = _safe_sigmoid((reach_km - 0.5 * d_mid) / max(0.5, 0.25 * d_mid))
    else:
        align = np.ones((T, N), dtype=np.float32)

    # EVENT-TRIGGERED CRITERION:
    # Fire ONLY when downstream is congested/slowing (down_v < 48 and (down_v < 40 or down_drop >= 6))
    # AND target station is still upstream faster than downstream (loc_v - down_v >= 8 mph).
    # In calm free-flow or steady congestion, shock_event == 0.0 (zero width penalty!).
    trig = (down_v < 48.0) & ((down_v < 40.0) | (down_drop >= 6.0)) & ((loc_v - down_v) >= 8.0)
    raw_intensity = np.clip((48.0 - down_v) / 25.0 + 0.03 * down_drop, 0.0, 1.5) * align
    shock_event = np.where(trig, raw_intensity, 0.0).astype(np.float32)
    return shock_event, np.where(trig, down_drop, 0.0).astype(np.float32), down_miss.astype(np.float32)


# ==============================================================================
# 2. OBS-AWARE ASYMMETRIC CALIBRATOR (Obs_Aware_BCRC) & BASELINES
# ==============================================================================

def run_obs_aware_bcrc(
    y_true, q05, q50, q95, mask,
    shock_event, down_drop, down_miss,
    q_lo0, q_hi0, h,
    alpha=ALPHA,
    eta_ratio=0.03, c_sat=0.25, k_i=0.08,
    gamma_event=10.0, gamma_drop=0.40,
    use_event_ff=True,
    use_asymmetric=True,
    use_online_calib=True,
):
    """
    Obs-Aware Asymmetric Calibrator:
      - Unified base: Asymmetric_CQR_PID (identical when shock_event == 0!)
      - Full-LWR mode: sparse event-triggered lower-bound feedforward ff_lo when shock_event > 0
      - v-Only mode: pass shock_event = zeros -> cleanly degrades to Asymmetric_CQR_PID + risk_score
      - Returns (lo_b, hi_b, risk_score) for the threshold-triggered human verification gate.
    """
    T_s, N = y_true.shape
    if use_asymmetric:
        alpha_lo = alpha * (1.0 / 11.0)
        alpha_hi = alpha * (10.0 / 11.0)
    else:
        alpha_lo = alpha * 0.5
        alpha_hi = alpha * 0.5

    scale_lo = max(abs(q_lo0), 2.0)
    scale_hi = max(abs(q_hi0), 2.0)
    eta_lo = eta_ratio * scale_lo
    eta_hi = eta_ratio * scale_hi

    lo_b = np.zeros((T_s, N), dtype=np.float64)
    hi_b = np.zeros((T_s, N), dtype=np.float64)
    risk_score = np.zeros((T_s, N), dtype=np.float64)

    q_lo = np.full(N, float(q_lo0), dtype=np.float64)
    q_hi = np.full(N, float(q_hi0), dtype=np.float64)
    int_lo = np.zeros(N, dtype=np.float64)
    int_hi = np.zeros(N, dtype=np.float64)

    for t in range(T_s):
        if use_event_ff and shock_event is not None:
            ff_lo = np.clip(gamma_event * shock_event[t] + gamma_drop * down_drop[t], 0.0, 24.0)
        else:
            ff_lo = 0.0

        if use_online_calib:
            eff_lo = q_lo + c_sat * scale_lo * np.tanh(k_i * int_lo) + ff_lo
            eff_hi = q_hi + c_sat * scale_hi * np.tanh(k_i * int_hi)
        else:
            eff_lo = q_lo0 + ff_lo
            eff_hi = q_hi0

        lo_t = np.maximum(0.0, q05[t] - eff_lo)
        hi_t = np.minimum(85.0, q95[t] + eff_hi)
        inv = lo_t > hi_t
        if np.any(inv):
            mid = 0.5 * (lo_t[inv] + hi_t[inv])
            lo_t[inv] = mid - 0.5
            hi_t[inv] = mid + 0.5
        lo_b[t] = lo_t
        hi_b[t] = hi_t

        # Causal downside-miss risk score for threshold-triggered human gate:
        # High when (a) quantile spread is wide (regime bifurcation), (b) q50 is near transition, or (c) shock_event fired
        spread = np.clip((q95[t] - q05[t]) / 25.0, 0.0, 2.0)
        trans_prox = _safe_sigmoid((52.0 - q50[t]) / 6.0) * _safe_sigmoid((q50[t] - 20.0) / 6.0)
        ev_s = shock_event[t] if (use_event_ff and shock_event is not None) else 0.0
        dm_s = down_miss[t] if down_miss is not None else 0.0
        risk_score[t] = 0.45 * spread + 0.35 * trans_prox + 0.35 * ev_s + 0.15 * dm_s

        if use_online_calib:
            t_fb = t - h
            if t_fb >= 0:
                v_fb = mask[t_fb] > 0.5
                mlo = (y_true[t_fb] < lo_b[t_fb]).astype(np.float64)
                mhi = (y_true[t_fb] > hi_b[t_fb]).astype(np.float64)
                q_lo = np.where(v_fb, np.clip(q_lo + eta_lo * (mlo - alpha_lo), -15.0, 35.0), q_lo)
                q_hi = np.where(v_fb, np.clip(q_hi + eta_hi * (mhi - alpha_hi), -15.0, 35.0), q_hi)
                int_lo = np.where(v_fb, np.clip(0.98 * int_lo + (mlo - alpha_lo), -20.0, 20.0), int_lo)
                int_hi = np.where(v_fb, np.clip(0.98 * int_hi + (mhi - alpha_hi), -20.0, 20.0), int_hi)

    return lo_b, hi_b, risk_score


def tune_human_threshold_on_calib(y_ca, m_ca, lo_ca, hi_ca, risk_ca, w_ref):
    """
    Tune risk threshold theta_hum strictly on Calib split to minimize L_eng_net under B_t <= 5.0%.
    Allows 0% review in calm periods (eliminates M3 Abl4 inversion!).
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

    valid_risks = risk_ca[mc]
    # Candidate thresholds from moderate to very selective + inf (no review)
    cands = [float(np.quantile(valid_risks, q)) for q in [0.85, 0.90, 0.93, 0.96, 0.98, 0.99]] + [1e9]

    best_th = 1e9
    best_loss = float("inf")
    for th in cands:
        rev = np.zeros((T_s, N), dtype=bool)
        if th < 1e8:
            for t in range(T_s):
                above = np.where(risk_ca[t] > th)[0]
                if len(above) > 0:
                    if len(above) > k_cap:
                        top_idx = above[np.argsort(-risk_ca[t, above])[:k_cap]]
                    else:
                        top_idx = above
                    rev[t, top_idx] = True
        net_mlo = np.where(rev, (1.0 - RHO_HUM) * mlo, mlo)
        loss = float((10.0 * net_mlo + base_other + 0.3 * rev.astype(np.float64))[mc].mean())
        if loss < best_loss:
            best_loss = loss
            best_th = th
    return best_th


# ==============================================================================
# 3. EVALUATION WITH THRESHOLD GATE, ROI, EPISODE-LEVEL & BLOCK-LEVEL STATS
# ==============================================================================

def evaluate_m35(
    y_true, y_pred, mask, v_now, lo, hi, w_ref,
    risk_score=None, gate_mode="none", theta_hum=1e9, block_size=288, episode_masks=None
):
    """
    gate_mode:
      - 'none'            : no human verification (Abl4 / baselines)
      - 'threshold'       : threshold-triggered B_t <= 5.0% (Obs_Aware_BCRC)
      - 'unconditional5'  : M3 legacy unconditional Top-5% (Abl5)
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
    l_eng_raw = 10.0 * miss_lo + base_other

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
    net_miss_lo = np.where(rev_mask, (1.0 - RHO_HUM) * miss_lo, miss_lo)
    l_eng_net = 10.0 * net_miss_lo + base_other + 0.3 * rev_mask.astype(np.float64)

    # Unit review ROI: prevented downside penalty (10 * 0.85 * miss_lo on reviewed) / review cost (0.3 * reviewed)
    rev_valid = rev_mask & m
    n_rev = int(rev_valid.sum())
    if n_rev > 0:
        prevented_pen = float(10.0 * RHO_HUM * miss_lo[rev_valid].sum())
        rev_cost = float(0.3 * n_rev)
        review_roi = round(prevented_pen / rev_cost, 3)
    else:
        review_roi = 0.0

    expost_trans = m & (y_true >= 25.0) & (y_true <= 55.0)
    exante_hr = m & (y_pred <= 55.0)
    shock_m = m & np.isfinite(v_now) & (v_now > 55.0) & (y_true < 45.0) & ((v_now - y_true) >= 15.0)

    bsize = 72 if T_s < 864 else block_size
    n_blocks = max(2, int(np.ceil(T_s / bsize)))

    def block_series(arr, mask_r):
        vals = []
        for b in range(n_blocks):
            s0, s1 = b * bsize, min(T_s, (b + 1) * bsize)
            mb = mask_r[s0:s1]
            vals.append(float(arr[s0:s1][mb].mean()) if mb.sum() > 0 else np.nan)
        return np.array(vals, dtype=np.float64)

    def boot_ci(bvals, n_boot=2000, seed=42):
        v = bvals[np.isfinite(bvals)]
        if len(v) < 2:
            m0 = float(v[0]) if len(v) == 1 else np.nan
            return [round(m0, 4), round(m0, 4)] if np.isfinite(m0) else [None, None]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        bs = v[idx].mean(axis=1)
        return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

    def pack(arr, mask_r):
        cnt = int(mask_r.sum())
        if cnt == 0:
            return {"val": None, "ci95": [None, None], "n": 0}, np.full(n_blocks, np.nan)
        val = round(float(arr[mask_r].mean()), 4)
        bv = block_series(arr, mask_r)
        return {"val": val, "ci95": boot_ci(bv), "n": cnt}, bv

    res_ov, _ = pack(cov.astype(np.float64), m)
    res_tr, _ = pack(cov.astype(np.float64), expost_trans)
    res_hr, _ = pack(cov.astype(np.float64), exante_hr)
    res_dtr, _ = pack(miss_lo, expost_trans)
    res_dhr, _ = pack(miss_lo, exante_hr)
    res_shk, bv_shk = pack(cov.astype(np.float64), shock_m)
    res_w, _ = pack(width, m)
    res_leng_raw, bv_raw = pack(l_eng_raw, m)
    res_leng_net, bv_net = pack(l_eng_net, m)

    # Episode-level metrics for independent shockwave episodes (I24_W / I24_E)
    ep_leng = []
    ep_shk = []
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
        "expost_transition_cov": res_tr,
        "exante_highrisk_cov": res_hr,
        "downside_miss_rate_expost_trans": res_dtr,
        "downside_miss_rate_exante_highrisk": res_dhr,
        "shock_onset_cov": res_shk,
        "mean_width_mph": res_w,
        "L_eng_raw": res_leng_raw,
        "L_eng_net": res_leng_net,
        "human_budget_util": round(budget_util, 4),
        "review_roi": review_roi,
    }
    bvecs = {
        "L_eng_net": bv_net,
        "L_eng_raw": bv_raw,
        "shock_cov": bv_shk,
        "ep_L_eng_net": np.array(ep_leng, dtype=np.float64),
        "ep_shock_cov": np.array(ep_shk, dtype=np.float64),
    }
    return metrics, bvecs


def detect_test_shockwave_episodes(y_true, v_now, mask, min_sep_steps=12):
    """
    Partition Test shockwave occurrences into independent 60-min (12-step) corridor-level shockwave episodes
    for high-power episode-level paired permutation tests on I24_W + I24_E.
    """
    T_s, N = y_true.shape
    shock_m = (mask > 0.5) & np.isfinite(v_now) & (v_now > 55.0) & (y_true < 45.0) & ((v_now - y_true) >= 15.0)
    active_ts = np.where(shock_m.any(axis=1))[0]
    episodes = []
    for t in active_ts:
        if not episodes or (t - episodes[-1][1]) >= min_sep_steps:
            episodes.append([int(t), int(t)])
        else:
            episodes[-1][1] = int(t)
    ep_masks = []
    for s0, s1 in episodes:
        em = np.zeros((T_s, N), dtype=bool)
        em[max(0, s0 - 1):min(T_s, s1 + 2), :] = True
        ep_masks.append(em)
    return ep_masks
