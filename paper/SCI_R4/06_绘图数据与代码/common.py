from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,json,shutil
C=Path(__file__).resolve().parent
D=C.parent
R=D.parent/'BCRC-Traffic-Forecasting-20261220'
sys.path.insert(0,str(R/'scripts'))
F,V,M,S,E,U=[D/x for x in ['01_正文图片_PNG','02_正文图片_PDF','03_正文三线表','04_补充材料','05_英文图题与表注','07_数值一致性核查']]
for p in [F,V,M,S,E,U]:p.mkdir(exist_ok=True)
Z=R/'results_m5_1';A=R/'results_m5';B=R/'paper/SCI_R3';H=R/'results_step4_final_package/review7';N=R/'generated/m5'
def rd(n,p=A):return pd.read_csv(p/(n+'.csv'))
def store(d,n):d.to_csv(C/(n+'.csv'),index=False)
def read(n):return rd(n,C)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(x,y):
 i=np.random.default_rng(42).integers(len(x),size=(2000,len(x)))
 return np.quantile(np.asarray(x)[i].sum(1)/np.asarray(y)[i].sum(1),[.025,.975])
def close(x,y,t=1e-9):np.testing.assert_allclose(x,y,atol=t,rtol=0)
def load(g=1):return dict(np.load(Z/f'i24w_{g}min.npz'))
def target():return dict(np.load(N/'GW1h5.npz'))
models=['Obs_Aware_BCRC','Asymmetric_CQR_PID','Asymmetric_PID','CQR','Split_CP','Conformal_PID','CONTINA','CPTC','CoRel','ACI_Delayed','Asymmetric_CQR']
labels=['BCRC','Asym. CQR-PID','Asym. PID','CQR','Split CP','Conformal PID','CONTINA','CPTC','CoRel','Delayed ACI','Asym. CQR']
ds=['METR-LA','PEMS-BAY']
arms=['Base','Speed','Full','Fixed','NoOcc','Reverse','Shuffle','Roll']
lab=dict(zip(arms+['Forced'],['No shift','Speed only','Physical','Fixed speed','No occ. test','Reversed','Shuffled','Displaced','Fixed gain']))
def primary():return rd('real').query("net=='GW' and g==1 and h==5").set_index('method')
def holm(p):
 o=np.argsort(p);return np.minimum(1,np.maximum.accumulate(np.array(p)[o]*np.arange(len(o),0,-1))[np.argsort(o)])
