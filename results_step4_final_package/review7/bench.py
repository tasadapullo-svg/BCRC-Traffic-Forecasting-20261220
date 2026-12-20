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
def bench():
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
        for i in range(5):fn()
        times=[]
        for i in range(100):
            start=time.perf_counter_ns();fn();times.append((time.perf_counter_ns()-start)/T_lat/1e6)
        traced=[]
        for i in range(5):
            tracemalloc.start();fn();traced.append(tracemalloc.get_traced_memory()[1]/2**20);tracemalloc.stop()
        print(lname,np.mean(times),np.percentile(times,95),np.max(traced))
        np.savez('bench_'+lname+'.npz',ms=times,mem=traced)
bench()