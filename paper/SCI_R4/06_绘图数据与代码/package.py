from common import *
import zipfile
files=[p for p in sorted(D.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS' and not p.name.startswith('~$')]
manifest=U/'SHA256SUMS'
manifest.write_text(''.join(sha(p)+'  '+p.relative_to(D).as_posix()+'\n' for p in files),encoding='utf8')
dest=D.with_suffix('.zip')
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for p in files+[manifest]:z.write(p,p.relative_to(D.parent))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 for p in files+[manifest]:assert z.read(p.relative_to(D.parent).as_posix())==p.read_bytes()
 print(len(z.namelist()),dest.stat().st_size)
