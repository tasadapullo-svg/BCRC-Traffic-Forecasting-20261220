from base import *
import zipfile
old=load('A')['datasets'];rr=[]
for ds in [la,bay,w,ea]:
 for k in old[ds]['GWNet_Std']['horizons']['h12_60min']['methods']:
  r=old[ds]['GWNet_Std']['horizons']['h12_60min']['methods'][k]
  if loss not in r:continue
  for m in [loss,sh,wi]:
   before=val(r,m);after=val(md(ds)[k],m)
   rr.append([ds,k,m,before,after,after-before])
pd.DataFrame(rr,columns='dataset method metric previous rerun change'.split()).to_csv(Q/'prior_vs_rerun.csv',index=False)
with zipfile.ZipFile(O/'Fig1-7_SCI_PNG.zip','w',compression=zipfile.ZIP_STORED) as archive:
 for i in range(1,8):archive.write(O/f'Fig{i}_SCI.png',f'Fig{i}_SCI.png')
with zipfile.ZipFile(O/'Fig1-7_SCI_PNG.zip') as archive:assert not archive.testzip() and len(archive.namelist())==7
print('verified')
