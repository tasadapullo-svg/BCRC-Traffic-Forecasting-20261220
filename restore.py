"""Restore the original NPZ files from shared ZIP records, checking each SHA-256."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent
src=root/'samples'
out=root/'results_step4_final_package/review7'
items=json.loads((src/'index.json').read_text())
for name,(expected,keys) in items.items():
    dest=out/name
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:
            sys.exit(f'Existing file differs: {dest}')
        continue
    buf=bytearray()
    for key in keys:
        part=(src/key[:2]/key).read_bytes()
        if hashlib.sha256(part).hexdigest()!=key:
            sys.exit(f'Corrupt sample record: {key}')
        buf.extend(part)
    if hashlib.sha256(buf).hexdigest()!=expected:
        sys.exit(f'Failed reconstruction: {name}')
    dest.write_bytes(buf)
print(f'Checked {len(items)} NPZ files.')
