import hashlib,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
paths=[p for pt in ['scripts/m5*.py','scripts/m6*.py','scripts/c04_stgnn_regime_collapse_gate.py','results_m5/*','paper/SCI_M6/*','results_step3_falsification/m3_5_logs/m3_5_obs_aware_core.py','results_step4_final_package/m4_obs_aware_core.py','results_m5_1/i24w*.npz','results_m5_1/events.csv','results_m5_1/station_quality.csv','results_m5_1/crossings.csv','paper/audit/kde.csv','paper/audit/stations.csv','paper/audit/summary.csv'] for p in root.glob(pt) if p.is_file() and p.name not in ['SHA256SUMS','m51.py']]
def sha(b):return hashlib.sha256(b).hexdigest()
manifest=root/'results_m5/SHA256SUMS'
manifest.write_bytes(''.join(f'{sha(p.read_bytes())}  {p.relative_to(root).as_posix()}\n' for p in sorted(paths)).encode())
dest=root/'generated/M5_M6.zip'
dest.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in paths+[manifest]:z.write(p,p.relative_to(root))
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for row in z.read('results_m5/SHA256SUMS').decode().splitlines():
        h,n=row.split('  ');assert h==sha(z.read(n))
    print(len(z.namelist()),dest.stat().st_size,sha(dest.read_bytes()))
