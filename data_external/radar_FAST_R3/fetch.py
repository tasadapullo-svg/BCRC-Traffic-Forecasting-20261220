import requests,concurrent.futures as cf,re,json,time,datetime as dt,hashlib,os,threading
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
share="w0x5qxua9u8b6hi225w8xn2l5gm36upf"
base="https://vanderbilt.app.box.com"
folder=base+"/s/"+share+"/folder/334090660405"
tls=threading.local()
def get(url,**kw):
    if not hasattr(tls,'s'):tls.s=requests.Session()
    r=tls.s.get(url,timeout=(15,70),**kw)
    r.raise_for_status()
    return r
def page(n):
    for attempt in range(4):
        try:
            s=get(folder+'?page='+str(n)).text
            rows=re.findall(r'"typedID":"f_(\d+)".{0,240}?"name":"(\d{4}-\d\d-\d\d).csv","itemSize":(\d+)',s)
            assert rows
            return rows
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
if not Path('index.json').exists():
    with cf.ThreadPoolExecutor(6) as pool:
        files={d:[i,int(b)] for rows in pool.map(page,range(1,39)) for i,d,b in rows}
    Path('index.json').write_text(json.dumps(files,indent=1))
files=json.loads(Path('index.json').read_text())
runs=[]
for d in sorted(map(dt.date.fromisoformat,files)):
    if not runs or (d-runs[-1][-1]).days>1:runs.append([])
    runs[-1].append(d)
print(len(files),[(str(a[0]),str(a[-1]),len(a)) for a in runs if len(a)>=28],flush=True)
start=dt.date(2023,9,11)
days=[str(start+dt.timedelta(days=i)) for i in range(49)]+['2023-11-13']
def fetch(d):
    i,b=files[d]
    p=Path(d+'.csv')
    tmp=p.with_suffix('.part')
    if p.exists() and p.stat().st_size==b:return
    for attempt in range(6):
        try:
            url=base+'/index.php?rm=box_download_shared_file&shared_name='+share+'&file_id=f_'+i
            with get(url,stream=True) as r,tmp.open('wb') as f:
                for chunk in r.iter_content(262144):f.write(chunk)
            assert tmp.stat().st_size==b,(tmp.stat().st_size,b)
            assert b'speed,occupancy,volume' in tmp.open('rb').readline()
            tmp.replace(p)
            print(d,b,flush=True)
            return
        except Exception as e:
            print('retry',d,type(e).__name__,str(e)[:45],flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(d)
if __name__=='__main__':
    with cf.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,days))
