from fetch import *
import pandas as pd,numpy as np
def audit(d):
    p=Path(d+'.csv')
    i,b=files[d]
    assert p.stat().st_size==b
    a=pd.read_csv(p)
    assert list(a)==['link_update_time','speed','occupancy','volume','smooth_speed','smooth_occupancy','milemarker','lane_dict_text']
    t=a.link_update_time
    direction=a.lane_dict_text.str.extract(r'R3G-00I24-[\d.]+([EW])',expand=False)
    valid=a[['speed','volume','occupancy']].notna().all(axis=1)
    return dict(date=d,role='overlap' if d==days[-1] else 'main',url=base+'/s/'+share+'/file/'+i,bytes=b,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(a),west=(direction=='W').sum(),east=(direction=='E').sum(),unknown=direction.isna().sum(),first=t.min(),last=t.max(),outside_day=(~t.str.startswith(d)).sum(),stations=a.milemarker.nunique(),miles='|'.join(map(str,sorted(a.milemarker.unique()))),valid_vqo=valid.sum(),missing_speed=a.speed.isna().sum(),missing_volume=a.volume.isna().sum(),missing_occupancy=a.occupancy.isna().sum(),minutes=t.str[:16].nunique())
if __name__=='__main__':
    with cf.ThreadPoolExecutor(3) as pool: df=pd.DataFrame(pool.map(audit,days))
    df.to_csv('manifest.csv',index=False,encoding='utf-8-sig')
    x=df.iloc[:-1]
    print(x[['bytes','rows','west','east','unknown','outside_day','valid_vqo']].sum(),x[['stations','minutes']].agg(['min','max']),x.miles.nunique(),x.sha256.nunique())
    import gzip
    old=next(Path('../radar').rglob('R3_TSS-11132023--1.dat.gz'))
    records={}
    with gzip.open(old,'rt') as f:
        for line in f:
            if 'R3G-00I24-' not in line:continue
            r=line.split(', ')
            if not re.search(r'00I24-[\d.]+W',r[6]):continue
            records[r[0],r[5].split(':')[0]]=tuple(r[7:10])
    from collections import Counter
    cnt=Counter()
    def norm(x):
        return None if x in ('-','None','') else float(x)
    for t,lanes in pd.read_csv('2023-11-13.csv',usecols=['link_update_time','lane_dict_text']).itertuples(index=False,name=None):
        for lane,v,q,o in re.findall(r"'(\d+)': \['[^']+', ([^,]+), ([^,]+), ([^\]]+)\]",lanes):
            cnt['parsed']+=1
            raw=records.get((t[11:19],lane))
            if raw is None:continue
            cnt['matched']+=1
            vals=tuple(map(norm,raw))
            if vals==tuple(map(norm,(v,q,o))):cnt['vqo_equal']+=1
            if vals==tuple(map(norm,(v,o,q))):cnt['voq_equal']+=1
    cnt['missing_corridor_minutes']=int((1440-x.minutes).sum())
    print(cnt)
    Path('overlap.json').write_text(json.dumps(cnt,indent=2))
