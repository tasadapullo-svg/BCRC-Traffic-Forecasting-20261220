"""
m3_kw_bcrc_core.py
Core implementation of KW-BCRC (Kinematic-Wave Backward-Coupled Risk Calibration),
all M3 comparison baselines (Asymmetric_CQR, Asymmetric_CQR_PID, CONTINA, CPTC, CoRel,
CostSensitive_Classifier, LWR_Queue_Warning), H3 ablations, H4 physical counterfactuals,
unified engineering loss (10:1:0.5:0.3), B_t=5% human budget gate (rho_hum=0.85, full denominator),
and block-bootstrap / Holm-Bonferroni / Cliff's delta statistical tests.

Strict causal guarantees:
  - All online updates use strictly delayed feedback at t_fb = t - h (zero future leakage).
  - All hyperparameters are tuned strictly on Calib split (equal-budget grid search).
  - Full-LWR wave speed w = dq/dk is ONLY computed on corridors with (v, q, o) (Tennessee I24_W/E);
    speed-only networks (METR-LA, PEMS-BAY) strictly use empirical v-only propagation proxy.
"""
import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression


ALPHA = 0.10
V_CRIT = 50.0
V_ALERT = 45.0
B_HUMAN = 0.05     # Hard per-step TMC human verification budget <= 5%
RHO_HUM = 0.85     # Human verification interception accuracy (never assumed 100%)


# ==============================================================================
# 1. PHYSICAL KINEMATIC-WAVE ENGINE (FULL-LWR vs. V-ONLY PROXY + COUNTERFACTUALS)
# ==============================================================================

def compute_local_lwr_wave_speed(speed, volume, occupancy, mask, mps, is_east, h_steps, mode="full_lwr", rng_seed=42):
    """
    Compute strictly causal downstream kinematic-wave features at every time t for horizon h_steps.
    Modes:
      - 'full_lwr'       : Local Rankine-Hugoniot wave speed w = (q_d - q_u)/(k_d - k_u) from (v, q, o)
                           on Tennessee I24_W/E, matching exact physical travel lag tau = dx / |w|.
      - 'v_only_proxy'   : Speed-only empirical multi-hop backward propagation proxy (METR-LA / PEMS-BAY).
      - 'CF1_remove'     : Zero/constant wave signal (same dimensionality).
      - 'CF2_reverse'    : Reverse downstream <-> upstream direction.
      - 'CF3_shuffle_dx' : Randomly shuffle station distances dx preserving topology degree.
      - 'CF5_fixed_w'    : Replace dynamic local LWR wave speed with fixed -15 km/h.
      - 'CF6_data_lag'   : Replace physical lag tau = dx/|w| with fixed empirical correlation lag.
    Returns:
      wave_risk [T, N] in [0, 1] : causal probability/intensity of incoming congestion shockwave
      down_drop [T, N] >= 0      : causal downstream speed drop magnitude (mph)
      down_miss [T, N] in [0, 1] : downstream sensor missingness ratio
    """
    T, N = speed.shape
    s_clean = np.where(mask > 0.5, speed, np.nan).astype(np.float32)
    m_clean = (mask > 0.5).astype(np.float32)
    dt_hr = (h_steps * 5.0) / 60.0

    # CF1: Remove shockwave information completely (constant baseline)
    if mode == "CF1_remove":
        return (
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
        )

    # Full-LWR corridor with exact mileposts (Tennessee I24_W / I24_E)
    if mps is not None:
        mps_use = mps.copy()
        if mode == "CF3_shuffle_dx":
            # Shuffle inter-station spacings while preserving node ordering/degree
            rng = np.random.default_rng(rng_seed)
            diffs = np.diff(mps_use)
            rng.shuffle(diffs)
            mps_use = np.concatenate([[mps_use[0]], mps_use[0] + np.cumsum(diffs)])

        # Estimate local dynamic wave speed |w| in [8, 25] km/h using (v, q, o) on Full-LWR
        # k_proxy = occupancy (or flow/speed); Rankine-Hugoniot |w| ~ clip(|dq/dk|, 8, 25) km/h
        use_dynamic_w = (mode in ("full_lwr", "CF2_reverse", "CF3_shuffle_dx")) and (volume is not None) and (occupancy is not None)
        if use_dynamic_w:
            q_mat = np.where(np.isfinite(volume), volume, 0.0).astype(np.float32)
            # Density proxy k (veh/km) = flow (veh/5min * 12) / max(speed_kmh, 5)
            v_kmh = np.where(np.isfinite(s_clean), np.maximum(s_clean * 1.60934, 5.0), np.nan)
            k_mat = np.where(np.isfinite(v_kmh), (q_mat * 12.0) / v_kmh, np.nan)
        else:
            q_mat = None
            k_mat = None

        # Precompute directed distance matrix (km): signed_d > 0 means downstream
        reverse = (mode == "CF2_reverse")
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

        # Nominal LWR distance reach for horizon h_steps
        if mode == "CF5_fixed_w":
            w_fixed = 15.0  # km/h
            d_min, d_max = max(0.3, 0.5 * w_fixed * dt_hr), max(2.0, 1.3 * w_fixed * dt_hr)
        elif mode == "CF6_data_lag":
            # Pure data-driven uniform lag window (ignores physical distance scaling with h)
            d_min, d_max = 0.3, 3.0
        else:
            d_min = max(0.3, 0.4 * 8.0 * dt_hr)
            d_max = max(2.5, 1.2 * 25.0 * dt_hr)

        d_mid = 0.5 * (d_min + d_max)
        d_sig = max(0.5, 0.35 * (d_max - d_min))

        # Static base kernel for candidate downstream stations in cone
        A_cone = np.zeros((N, N), dtype=np.float32)
        in_cone = (dx_km >= d_min) & (dx_km <= d_max)
        A_cone[in_cone] = np.exp(-0.5 * ((dx_km[in_cone] - d_mid) / d_sig) ** 2)
        has_nb = A_cone.sum(axis=1) > 1e-6
        rs = A_cone.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        A_cone = A_cone / rs

        s_zero = np.nan_to_num(s_clean, nan=0.0)
        # Vectorized downstream speed, drop, missingness
        num = s_zero @ A_cone.T
        den = m_clean @ A_cone.T
        down_v = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.where(m_clean > 0.5, s_zero, 60.0))
        down_miss = np.where(has_nb[None, :], 1.0 - den, 0.0)

        down_v_prev = np.vstack([down_v[:1], down_v[:-1]])
        down_drop = np.maximum(0.0, down_v_prev - down_v)

        # Dynamic Rankine-Hugoniot shockwave arrival modulation (strictly causal <= t)
        if use_dynamic_w:
            # Estimate local congestion intensity from downstream (v < 50) & density gradient
            q_zero = np.nan_to_num(q_mat, nan=0.0)
            k_zero = np.nan_to_num(k_mat, nan=0.0)
            q_down = np.where(den > 1e-6, (q_zero @ A_cone.T) / np.maximum(den, 1e-6), q_zero)
            k_down = np.where(den > 1e-6, (k_zero @ A_cone.T) / np.maximum(den, 1e-6), k_zero)
            dq = np.abs(q_down - q_zero) * 12.0  # veh/hr
            dk = np.maximum(np.abs(k_down - k_zero), 2.0)  # veh/km
            w_dyn = np.clip(dq / dk, 8.0, 25.0)  # km/h
            # Arrival alignment factor: higher when dynamic wave can traverse d_mid within dt_hr
            reach_km = w_dyn * dt_hr
            align = 1.0 / (1.0 + np.exp(-(reach_km - 0.5 * d_mid) / max(0.5, 0.25 * d_mid)))
        else:
            align = np.ones((T, N), dtype=np.float32)

        # Smooth causal wave risk score in [0, 1]
        cong_sig = 1.0 / (1.0 + np.exp((down_v - V_CRIT) / 6.0))
        drop_sig = np.clip(down_drop / 20.0, 0.0, 1.0)
        wave_risk = np.clip(align * (0.75 * cong_sig + 0.25 * drop_sig), 0.0, 1.0).astype(np.float32)
        return wave_risk, down_drop.astype(np.float32), down_miss.astype(np.float32)

    raise ValueError("mps must be provided for corridor mode; use compute_graph_wave_proxy for graph datasets.")


def compute_graph_wave_proxy(speed, mask, supports, h_steps, mode="v_only_proxy", rng_seed=42):
    """
    Speed-only empirical multi-hop propagation proxy for METR-LA / PEMS-BAY (NO q/o fabricated).
    supports[0] = A_fwd (downstream), supports[1] = A_bwd (upstream).
    """
    T, N = speed.shape
    if mode == "CF1_remove":
        return (
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
            np.zeros((T, N), dtype=np.float32),
        )

    A_base = supports[1].copy() if mode == "CF2_reverse" else supports[0].copy()
    np.fill_diagonal(A_base, 0.0)

    if mode == "CF3_shuffle_dx":
        # Shuffle non-zero edge weights within each row (destroys distance weighting while keeping degree)
        rng = np.random.default_rng(rng_seed)
        for i in range(N):
            nz = np.where(A_base[i] > 0)[0]
            if len(nz) > 1:
                vals = A_base[i, nz].copy()
                rng.shuffle(vals)
                A_base[i, nz] = vals

    if mode == "CF6_data_lag":
        K = 1  # Ignores multi-hop horizon scaling
    else:
        K = 2 if h_steps <= 3 else (4 if h_steps <= 6 else 6)

    A_acc = np.zeros_like(A_base)
    A_pow = A_base.copy()
    for k in range(1, K + 1):
        A_acc += (0.7 ** (k - 1)) * A_pow
        A_pow = A_pow @ A_base
    np.fill_diagonal(A_acc, 0.0)
    has_nb = A_acc.sum(axis=1) > 1e-6
    rs = A_acc.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    A_cone = A_acc / rs

    s_clean = np.where(mask > 0.5, speed, 0.0).astype(np.float32)
    m_clean = (mask > 0.5).astype(np.float32)
    num = s_clean @ A_cone.T
    den = m_clean @ A_cone.T
    down_v = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.where(m_clean > 0.5, s_clean, 60.0))
    down_miss = np.where(has_nb[None, :], 1.0 - den, 0.0)
    down_v_prev = np.vstack([down_v[:1], down_v[:-1]])
    down_drop = np.maximum(0.0, down_v_prev - down_v)

    cong_sig = 1.0 / (1.0 + np.exp((down_v - V_CRIT) / 6.0))
    drop_sig = np.clip(down_drop / 20.0, 0.0, 1.0)
    wave_risk = np.clip(0.75 * cong_sig + 0.25 * drop_sig, 0.0, 1.0).astype(np.float32)
    return wave_risk, down_drop.astype(np.float32), down_miss.astype(np.float32)


# ==============================================================================
# 2. ALL CALIBRATORS & BASELINES (STRICT t-h DELAYED, CALIB-ONLY TUNED)
# ==============================================================================

def run_split_cp(y_pred, q0):
    return y_pred - q0, y_pred + q0


def run_cqr(q05, q95, q_cqr):
    return q05 - q_cqr, q95 + q_cqr


def run_asymmetric_cqr(q05, q95, q_lo_cqr, q_hi_cqr):
    """10:1 Asymmetric CQR: separate lower/upper quantile-residual offsets calibrated on Calib."""
    return q05 - q_lo_cqr, q95 + q_hi_cqr


def run_aci_delayed(y_true, y_pred, mask, q0, h, alpha=ALPHA, eta_ratio=0.03):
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


def run_conformal_pid(y_true, y_pred, mask, q0, h, alpha=ALPHA, eta_ratio=0.03, c_sat=0.30, k_i=0.08, gamma_d=0.05):
    """Full Conformal PID with P + damped saturating I + causal EWMA D scorecaster."""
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
            integ = np.where(v_fb, np.clip(0.98 * integ + diff, -20.0, 20.0), integ)
            ewma_err = np.where(v_fb, 0.9 * ewma_err + 0.1 * err[t_fb], ewma_err)
    return y_pred - q_hist, y_pred + q_hist


def run_asymmetric_pid(y_true, y_pred, mask, q_lo0, q_hi0, h, alpha=ALPHA, eta_ratio=0.04, c_sat=0.25, k_i=0.08):
    """10:1 Asymmetric PID on point residuals."""
    T_s, N = y_true.shape
    alpha_lo = alpha * (1.0 / 11.0)
    alpha_hi = alpha * (10.0 / 11.0)
    eta_lo = eta_ratio * max(q_lo0, 2.0)
    eta_hi = eta_ratio * max(q_hi0, 2.0)

    lo_h = np.zeros((T_s, N), dtype=np.float64)
    hi_h = np.zeros((T_s, N), dtype=np.float64)
    q_lo = np.full(N, float(q_lo0), dtype=np.float64)
    q_hi = np.full(N, float(q_hi0), dtype=np.float64)
    int_lo = np.zeros(N, dtype=np.float64)
    int_hi = np.zeros(N, dtype=np.float64)

    for t in range(T_s):
        eff_lo = np.maximum(0.5, q_lo + c_sat * q_lo0 * np.tanh(k_i * int_lo))
        eff_hi = np.maximum(0.5, q_hi + c_sat * q_hi0 * np.tanh(k_i * int_hi))
        lo_h[t] = eff_lo
        hi_h[t] = eff_hi
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            mlo = (y_true[t_fb] < (y_pred[t_fb] - lo_h[t_fb])).astype(np.float64)
            mhi = (y_true[t_fb] > (y_pred[t_fb] + hi_h[t_fb])).astype(np.float64)
            q_lo = np.where(v_fb, np.maximum(0.5, q_lo + eta_lo * (mlo - alpha_lo)), q_lo)
            q_hi = np.where(v_fb, np.maximum(0.5, q_hi + eta_hi * (mhi - alpha_hi)), q_hi)
            int_lo = np.where(v_fb, np.clip(0.98 * int_lo + (mlo - alpha_lo), -20.0, 20.0), int_lo)
            int_hi = np.where(v_fb, np.clip(0.98 * int_hi + (mhi - alpha_hi), -20.0, 20.0), int_hi)
    return y_pred - lo_h, y_pred + hi_h


def run_asymmetric_cqr_pid(y_true, q05, q95, mask, q_lo0, q_hi0, h, alpha=ALPHA, eta_ratio=0.04, c_sat=0.25, k_i=0.08):
    """
    Killer non-physics competitor: Heteroscedastic CQR quantiles + 10:1 asymmetric delayed PID.
    """
    T_s, N = y_true.shape
    alpha_lo = alpha * (1.0 / 11.0)
    alpha_hi = alpha * (10.0 / 11.0)
    scale_lo = max(abs(q_lo0), 2.0)
    scale_hi = max(abs(q_hi0), 2.0)
    eta_lo = eta_ratio * scale_lo
    eta_hi = eta_ratio * scale_hi

    lo_b = np.zeros((T_s, N), dtype=np.float64)
    hi_b = np.zeros((T_s, N), dtype=np.float64)
    q_lo = np.full(N, float(q_lo0), dtype=np.float64)
    q_hi = np.full(N, float(q_hi0), dtype=np.float64)
    int_lo = np.zeros(N, dtype=np.float64)
    int_hi = np.zeros(N, dtype=np.float64)

    for t in range(T_s):
        eff_lo = q_lo + c_sat * scale_lo * np.tanh(k_i * int_lo)
        eff_hi = q_hi + c_sat * scale_hi * np.tanh(k_i * int_hi)
        lo_b[t] = q05[t] - eff_lo
        hi_b[t] = q95[t] + eff_hi
        # Ensure lo <= hi
        mid = 0.5 * (lo_b[t] + hi_b[t])
        inv = lo_b[t] > hi_b[t]
        if np.any(inv):
            lo_b[t, inv] = mid[inv] - 0.5
            hi_b[t, inv] = mid[inv] + 0.5
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            mlo = (y_true[t_fb] < lo_b[t_fb]).astype(np.float64)
            mhi = (y_true[t_fb] > hi_b[t_fb]).astype(np.float64)
            q_lo = np.where(v_fb, np.clip(q_lo + eta_lo * (mlo - alpha_lo), -15.0, 40.0), q_lo)
            q_hi = np.where(v_fb, np.clip(q_hi + eta_hi * (mhi - alpha_hi), -15.0, 40.0), q_hi)
            int_lo = np.where(v_fb, np.clip(0.98 * int_lo + (mlo - alpha_lo), -20.0, 20.0), int_lo)
            int_hi = np.where(v_fb, np.clip(0.98 * int_hi + (mhi - alpha_hi), -20.0, 20.0), int_hi)
    return lo_b, hi_b


def run_contina_adapted(y_true, y_pred, mask, q0, h, alpha=ALPHA, eta_ratio=0.04):
    """Adapted CONTINA: Volatility-scaled residual nonconformity score with delayed online quantile."""
    T_s, N = y_true.shape
    err = np.abs(y_true - y_pred)
    ewma_vol = np.full(N, max(q0 / 1.64, 1.0), dtype=np.float64)
    z_cur = np.full(N, 1.64, dtype=np.float64)
    lo_b = np.zeros((T_s, N), dtype=np.float64)
    hi_b = np.zeros((T_s, N), dtype=np.float64)
    for t in range(T_s):
        rad = np.maximum(0.5, z_cur * ewma_vol)
        lo_b[t] = y_pred[t] - rad
        hi_b[t] = y_pred[t] + rad
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            miss = (err[t_fb] > (hi_b[t_fb] - y_pred[t_fb])).astype(np.float64)
            z_cur = np.where(v_fb, np.clip(z_cur + eta_ratio * 2.0 * (miss - alpha), 0.3, 6.0), z_cur)
            ewma_vol = np.where(v_fb, np.maximum(0.5, 0.85 * ewma_vol + 0.15 * err[t_fb]), ewma_vol)
    return lo_b, hi_b


def run_cptc_adapted(y_true, y_pred, mask, q_calm, q_vol, h, alpha=ALPHA, eta_ratio=0.04):
    """Adapted CPTC: 2-state regime-switching online conformal tracker (calm vs volatile state)."""
    T_s, N = y_true.shape
    err = np.abs(y_true - y_pred)
    p_vol = np.full(N, 0.2, dtype=np.float64)
    qc = np.full(N, float(q_calm), dtype=np.float64)
    qv = np.full(N, float(q_vol), dtype=np.float64)
    lo_b = np.zeros((T_s, N), dtype=np.float64)
    hi_b = np.zeros((T_s, N), dtype=np.float64)
    for t in range(T_s):
        rad = np.maximum(0.5, (1.0 - p_vol) * qc + p_vol * qv)
        lo_b[t] = y_pred[t] - rad
        hi_b[t] = y_pred[t] + rad
        t_fb = t - h
        if t_fb >= 0:
            v_fb = mask[t_fb] > 0.5
            # State belief update based on realized error spike
            is_spike = (err[t_fb] > qc).astype(np.float64)
            p_vol = np.where(v_fb, np.clip(0.8 * p_vol + 0.2 * is_spike, 0.05, 0.95), p_vol)
            miss = (err[t_fb] > (hi_b[t_fb] - y_pred[t_fb])).astype(np.float64)
            qc = np.where(v_fb, np.maximum(0.5, qc + eta_ratio * q_calm * (1.0 - p_vol) * (miss - alpha)), qc)
            qv = np.where(v_fb, np.maximum(1.0, qv + eta_ratio * q_vol * p_vol * (miss - alpha)), qv)
    return lo_b, hi_b


def run_corel_adapted(y_true, y_pred, mask, A_sym, q0, h, alpha=ALPHA, eta_ratio=0.04):
    """Adapted CoRel: Spatially correlated online conformal sharing delayed neighbor residuals."""
    T_s, N = y_true.shape
    err = np.abs(y_true - y_pred)
    q_cur = np.full(N, float(q0), dtype=np.float64)
    lo_b = np.zeros((T_s, N), dtype=np.float64)
    hi_b = np.zeros((T_s, N), dtype=np.float64)
    for t in range(T_s):
        lo_b[t] = y_pred[t] - q_cur
        hi_b[t] = y_pred[t] + q_cur
        t_fb = t - h
        if t_fb >= 0:
            v_fb = (mask[t_fb] > 0.5).astype(np.float64)
            miss = ((err[t_fb] > (hi_b[t_fb] - y_pred[t_fb])).astype(np.float64) - alpha) * v_fb
            # Spatial diffusion of miscoverage signal
            nb_miss = miss @ A_sym.T
            comb = 0.65 * miss + 0.35 * nb_miss
            q_cur = np.where(v_fb > 0.5, np.maximum(0.5, q_cur + eta_ratio * q0 * comb), q_cur)
    return lo_b, hi_b


def run_cost_sensitive_classifier(y_ca, p_ca, m_ca, y_te, p_te, q0):
    """10:1 Cost-sensitive congestion classifier mapping predicted risk to asymmetric lower bound."""
    vc = m_ca > 0.5
    yc_bin = (y_ca[vc] < V_CRIT).astype(np.int32)
    X_ca = np.column_stack([p_ca[vc], np.maximum(0.0, 60.0 - p_ca[vc])])
    if len(np.unique(yc_bin)) < 2:
        prob_te = np.full_like(p_te, 0.1)
    else:
        clf = LogisticRegression(class_weight={0: 1.0, 1: 10.0}, max_iter=200)
        clf.fit(X_ca, yc_bin)
        X_te = np.column_stack([p_te.ravel(), np.maximum(0.0, 60.0 - p_te.ravel())])
        prob_te = clf.predict_proba(X_te)[:, 1].reshape(p_te.shape)
    lo_b = p_te - (0.6 * q0 + 1.8 * q0 * prob_te)
    hi_b = p_te + (0.8 * q0)
    return lo_b, hi_b, prob_te


def run_lwr_queue_warning(v_now, wave_risk, q0):
    """Traditional LWR analytical queue warning baseline (uses v_now & downstream LWR wave risk)."""
    # When downstream shockwave is detected (wave_risk > 0.35), drop lower speed bound toward congested queue (~25 mph)
    v_cur = np.where(np.isfinite(v_now), v_now, 60.0)
    lo_b = np.where(wave_risk > 0.35, np.minimum(v_cur - q0, 28.0), v_cur - q0)
    hi_b = v_cur + q0
    return lo_b, hi_b


def run_kw_bcrc(
    y_true, q05, q50, q95, mask,
    wave_risk, down_drop, down_miss,
    q_lo0, q_hi0, h,
    alpha=ALPHA,
    eta_ratio=0.04, c_sat=0.25, k_i=0.08,
    gamma_wave=8.0, gamma_drop=0.45,
    use_wave_prior=True,
    use_asymmetric=True,
    use_online_calib=True,
):
    """
    KW-BCRC (Kinematic-Wave Backward-Coupled Risk Calibration):
      - Anchored on heteroscedastic quantile backbone (q05, q50, q95)
      - Direct physical shockwave arrival feedforward on lower tail:
            ff_lo(t,i) = clip(gamma_wave * wave_risk + gamma_drop * down_drop, 0, 28.0)
        so approaching shockwaves preemptively protect the lower bound WITHOUT inflating calm free-flow width!
      - 10:1 asymmetric risk split (alpha_lo = alpha/11, alpha_hi = 10*alpha/11)
      - Strict t-h delayed damped saturating PID online calibration
      - Returns (lo_b, hi_b, risk_score) where risk_score drives the B_t=5% TMC human budget gate.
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
        if use_wave_prior:
            # Physical shockwave feedforward activates ONLY when downstream wave is approaching
            ff_lo = np.clip(gamma_wave * wave_risk[t] + gamma_drop * down_drop[t], 0.0, 28.0)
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
        # Ensure lo <= hi
        inv = lo_t > hi_t
        if np.any(inv):
            mid = 0.5 * (lo_t[inv] + hi_t[inv])
            lo_t[inv] = mid - 0.5
            hi_t[inv] = mid + 0.5
        lo_b[t] = lo_t
        hi_b[t] = hi_t

        # Causal risk score for B_t=5% human review gate: combines wave arrival, predicted proximity to V_CRIT, and sensor missingness
        pred_risk = 1.0 / (1.0 + np.exp((q50[t] - V_CRIT) / 6.0))
        w_sig = wave_risk[t] if use_wave_prior else 0.0
        risk_score[t] = 0.50 * w_sig + 0.35 * pred_risk + 0.15 * down_miss[t]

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


# ==============================================================================
# 3. UNIFIED ENGINEERING LOSS, HUMAN BUDGET GATE & STATISTICAL TESTS
# ==============================================================================

def compute_unified_eval(
    y_true, y_pred, mask, v_now, lo, hi, w_ref,
    risk_score=None, use_human_gate=False, block_size=288
):
    """
    Compute:
      - All 7 M2 metrics
      - Unified engineering loss L_eng (10 : 1 : 0.5 : 0.3) on FULL denominator |M|
      - Post-human-review net L_eng & net downside miss under B_t <= 5% and rho_hum = 0.85 (FULL denominator!)
      - Per-block vectors for paired Holm-Bonferroni & Cliff's delta tests
    """
    m = mask > 0.5
    T_s, N = y_true.shape
    cov = (y_true >= lo) & (y_true <= hi)
    miss_lo = (y_true < lo).astype(np.float64)
    miss_hi = (y_true > hi).astype(np.float64)
    width = np.maximum(0.0, hi - lo)

    # Alert / churn indicator: alert active when lower bound drops below V_ALERT (45 mph)
    alert = (lo < V_ALERT).astype(np.float64)
    churn = np.zeros_like(alert)
    churn[1:] = np.abs(alert[1:] - alert[:-1])

    # Raw unified engineering loss per cell
    l_eng_cell = 10.0 * miss_lo + 1.0 * miss_hi + 0.5 * (width / max(w_ref, 1.0)) + 0.3 * churn

    # Human verification gate: strictly <= B_HUMAN (5%) per time step, rho_hum = 0.85, FULL denominator!
    if use_human_gate and risk_score is not None:
        k_cap = max(1, int(np.floor(B_HUMAN * N)))
        rev_mask = np.zeros((T_s, N), dtype=bool)
        for t in range(T_s):
            # Only rank valid/observed stations (or all stations causally)
            order = np.argsort(-risk_score[t])[:k_cap]
            rev_mask[t, order] = True
        budget_util = float(rev_mask[m].mean())
        # Reviewed stations intercept 85% of downside misses (residual 15% miss), plus small review cost 0.3
        net_miss_lo = np.where(rev_mask, (1.0 - RHO_HUM) * miss_lo, miss_lo)
        l_eng_net_cell = 10.0 * net_miss_lo + 1.0 * miss_hi + 0.5 * (width / max(w_ref, 1.0)) + 0.3 * (churn + rev_mask.astype(np.float64))
    else:
        budget_util = 0.0
        net_miss_lo = miss_lo
        l_eng_net_cell = l_eng_cell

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
    res_leng, bv_leng = pack(l_eng_cell, m)
    res_leng_net, bv_leng_net = pack(l_eng_net_cell, m)
    res_net_dmiss, _ = pack(net_miss_lo, m)

    metrics = {
        "overall_cov": res_ov,
        "expost_transition_cov": res_tr,
        "exante_highrisk_cov": res_hr,
        "downside_miss_rate_expost_trans": res_dtr,
        "downside_miss_rate_exante_highrisk": res_dhr,
        "shock_onset_cov": res_shk,
        "mean_width_mph": res_w,
        "L_eng_raw": res_leng,
        "L_eng_net_after_human": res_leng_net,
        "net_downside_miss_all": res_net_dmiss,
        "human_budget_util": round(budget_util, 4),
    }
    block_vecs = {"L_eng_net": bv_leng_net, "L_eng_raw": bv_leng, "shock_cov": bv_shk}
    return metrics, block_vecs


def cliffs_delta(x, y):
    """Cliff's delta effect size (positive means x > y; for loss, negative means x < y = better)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return 0.0
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def paired_block_test(x_blocks, y_blocks, n_perm=2000, seed=42):
    """Paired exact/Monte-Carlo permutation test on block differences (works cleanly even for 6-12 blocks)."""
    x = np.asarray(x_blocks, dtype=np.float64)
    y = np.asarray(y_blocks, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    d = x[valid] - y[valid]
    if len(d) < 2 or np.all(np.abs(d) < 1e-12):
        return 1.0, cliffs_delta(x[valid], y[valid])
    obs = abs(float(np.mean(d)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm_means = np.abs((signs * d[None, :]).mean(axis=1))
    pval = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))
    return pval, cliffs_delta(x[valid], y[valid])


def holm_bonferroni(pvals_dict):
    """Apply Holm-Bonferroni FWER correction across a dict of {name: raw_p}."""
    items = sorted(pvals_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        p_corr = min(1.0, p * (m - idx))
        running_max = max(running_max, p_corr)
        adj[k] = round(float(running_max), 5)
    return adj
