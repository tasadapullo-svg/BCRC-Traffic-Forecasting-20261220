from pathlib import Path
import json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
for f in Path('C:/Windows/Fonts').glob('times*.ttf'):font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold','mathtext.bfit':'Times New Roman:italic:bold','mathtext.cal':'Times New Roman','mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman','mathtext.fallback':None,'axes.linewidth':.75,'font.size':8})
D=Path.home()/'Desktop/fig';M=Path('..')
def load(l):return json.loads(next(M.glob('m4_exp'+l+'*.json')).read_text('utf8'))
a=json.load(open('run.json'))[0]['datasets']['METR-LA']['GWNet_Std']['horizons']['h12_60min']['methods']
b=json.load(open('short.json'))['tennessee_1min_control']['h5_5min']
z=np.load('../../results_step3_falsification/data_m1/tennessee_r3_I24_W_1min.npz',allow_pickle=True)
mp=z['mileposts'];dt=z['timestamps'].astype('datetime64[m]');i=(dt>=np.datetime64('2023-11-15T06:30'))&(dt<np.datetime64('2023-11-15T09:30'));j=(mp>=52)&(mp<=72)
v=np.where(z['health_mask']>0,z['speed'],np.nan)[i][:,j].T;mp=mp[j];assert v.shape==(55,180) and np.all(np.diff(mp)>0)
W,H=496,438
fig=plt.figure(figsize=(4134.1/600,4134.1/600*H/W),dpi=150)
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));ax.axis('off')
K='#15191a';T='#285f69';R='#a11f22';G='#444e51';B='#849296'
def t(x,y,s,n=8,c=K,bold=False,h='center',it=False,**kw):
 return ax.text(x,y,s,fontsize=n,color=('#000000' if c in (K,G,B) else c),weight='bold' if bold else 'normal',ha=h,va='center',style='italic' if it else 'normal',linespacing=1.05,**kw)
def hd(x,y,s,n=10,c=K):t(x,y,s,n,c,True,'left')
def l(p,c=B,w=.75,d=False):ax.plot(*zip(*p),color=c,lw=w,ls=(0,(4,3)) if d else '-',solid_capstyle='butt')
def rule(x,X,y,c=K,w=1):l([(x,y),(X,y)],c,w)
def ar(p,c=T,d=False):
 x,y=p[-1];u,v=p[-2];r=np.arctan2(y-v,x-u);l(p[:-1]+[(x-2*np.cos(r),y-2*np.sin(r))],c,.95,d)
 ax.add_patch(Polygon([(x,y)]+[(x-4.3*np.cos(r)+q*np.sin(r),y-4.3*np.sin(r)-q*np.cos(r)) for q in [-1.85,1.85]],color=c,lw=0))
def rect(x,y,w,h,c=B):ax.add_patch(Rectangle((x,y),w,h,fill=False,ec=c,lw=.8))
for x,X,c in [(7,128,K),(141,386,R),(398,490,K)]:rule(x,X,5,c,1.2)
hd(7,17,'1. Traffic sensing and\nobservability')
rect(7,32,121,58)
hd(12,40,'1.1 Full-LWR',9)
for y,s in [(51,'Speed, flow and occupancy'),(61,'Mileposts and direction'),(72,'I-24W: 83 stations'),(82,'I-24E: 77 stations')]:t(12,y,s,8.2,K,False,'left')
t(67,97,'Traffic flow',8.5,T,True);ar([(15,103),(120,103)])
for y in [108,118,128]:l([(9,y),(126,y)],B,.75,y==118)
for x in [15,41,67,93,119]:
 l([(x,107),(x,129)],T);ax.add_patch(Circle((x,118),1.75,color=T,lw=0))
for x,y in [(28,113),(80,113),(54,123),(106,123)]:
 l([(x-8,y+1.5),(x-8,y-1.5),(x-6,y-1.7),(x-4,y-3.6),(x+1,y-3.6),(x+4,y-1.4),(x+7,y-1),(x+8,y+1.5),(x-8,y+1.5)],K,.9)
 l([(x-6,y-1.7),(x+4,y-1.4)],K);l([(x-1.5,y-3.6),(x-1.5,y-1.5)],K)
 for q in [-5,5]:ax.add_patch(Circle((x+q,y+1.6),1.6,color=K,lw=0))
ar([(120,133),(15,133)],R,True);t(67,139,'Backward wave',8.5,R,True)
rect(7,146,121,46);hd(12,153,'1.2 Speed-only',9)
for y,s in [(164,'Speed and graph adjacency'),(175,'METR-LA: 207 stations'),(185,'PEMS-BAY: 325 stations')]:t(12,y,s,8.2,K,False,'left')
l([(7,62),(2,62),(2,169),(7,169)],T,.9);ar([(2,169),(2,197),(67,197),(67,201)]);l([(67,192),(67,197)],T,.9)
rule(7,128,202);hd(7,210,'2. Frozen backbone')
rect(7,218,121,24);hd(12,225,'2.1 Graph WaveNet',8.8);t(12,235,'Standard or transition-weighted',7.9,G,False,'left',True)
rect(7,246,121,16);hd(12,254,'2.2 Quantile-DLinear',8.8)
rect(7,266,121,48);hd(12,273,'2.3 Forecast quantiles',8.8)
x=np.linspace(13,95,100)
for k,q in enumerate(['0.95','0.50','0.05']):
 y=281+k*8.4+9/(1+np.exp(-(x-61)/12))-.9*np.sin(x/16)
 l(list(zip(x,y)),K if k==1 else T,1.25 if k==1 else .9)
 t(109,y[-1],r'$\hat{q}_{'+q+'}$',8.7,K if k==1 else T)
ar([(128,293),(134,293),(134,189),(141,189)])
hd(141,14,'3. Event-triggered LWR feedforward',10.3,R)
hd(141,27,'3.1 Observability',8.8);hd(216,27,'3.2 Wave propagation',8.8)
ar([(128,61),(142,61)]);l([(142,61),(175,40),(208,61),(175,82),(142,61)],T,.9);t(175,61,'Full-LWR\navailable?',8,K,True)
ar([(208,61),(219,61)]);t(211,53,'Yes',7.5,T,True)
ar([(175,82),(175,94)],G,True);t(183,88,'No',7.5,G)
rect(142,95,66,22);t(175,101,'Speed-only bypass',7.5,G,True);t(175,111,r'$f_t=0$',9,G)
ar([(128,163),(134,163),(134,106),(142,106)],G,True);ar([(175,117),(175,126)],G,True)
t(265,39,'Flow (veh/h), speed (km/h)',7.6,G);t(265,54,r'$k=q/\max(v,5)$',9.5)
t(265,71,r'$\hat{w}=\mathrm{clip}\!\left(\frac{|\Delta q|}{\max(|\Delta k|,2)},8,25\right)$',9.2)
ar([(247,108),(247,84)],G);ar([(247,108),(307,108)],G);ar([(251,104),(298,87)])
t(230,96,'Upstream\ndistance',7.5,G);t(278,115,'Time',7.5,G)
rect(320,25,66,92,R);ar([(308,61),(320,61)])
t(353,42,'3.3 Lower-bound\nadjustment',8.1,R,True)
t(353,63,r'$0\leq f_t\leq 24$',9.5,R)
t(353,80,'Triggered shift\n(mph)',7.8)
t(353,103,'Thresholds set\nat calibration',7.6,G,False,'center',True)
ar([(353,117),(353,126)],R)
rect(141,126,245,89,R);hd(146,135,'4. Asymmetric online calibration',10.3,R)
l([(242,143),(242,211)])
hd(146,149,'4.1 Delayed feedback',8.8,R)
ar([(157,174),(157,161),(191,161),(191,173)],R,True)
l([(148,176),(191,176)],K,1);l([(191,176),(224,176)],B,.8,True)
for x,s,u,c in [(157,'t-h','Forecast\nissued',R),(191,'t','Outcome\nobserved',T),(226,'t+h','Future\noutcome',G)]:
 ax.add_patch(Circle((x,176),2.1,ec=c,fc=c if x!=226 else 'none',lw=.8,zorder=4));t(x,185,'$'+s+'$',9,c);t(x,201,u,7.5,G)
hd(247,149,'4.2 Asymmetric CQR-PID',9)
t(247,161,r'$\alpha=0.10,\quad \alpha_L=\alpha/11,\quad \alpha_U=10\alpha/11$',8.8,K,False,'left')
t(247,172,'Baseline cost ratio: 10:1',8,G,False,'left')
t(247,187,r'$L_t=\max(0,\hat{q}_{0.05,t}-\Delta_{L,t}-f_t)$',9.1,R,False,'left')
t(247,203,r'$U_t=\min(85,\hat{q}_{0.95,t}+\Delta_{U,t})$',9.1,K,False,'left')
ar([(182,215),(182,226)]);rule(141,386,227)
hd(141,236,'5. Budget-constrained verification',9.6);t(386,236,'Offline simulation',7.8,G,False,'right',True)
for x,w in [(141,82),(231,81),(320,66)]:rect(x,246,w,68)
ar([(223,280),(231,280)]);ar([(312,280),(320,280)])
t(182,255,'5.1 Risk scoring',8.6,K,True)
for k,s in enumerate(['Quantile spread','Transition proximity','Shock intensity','Downstream data gaps']):t(145,268+12*k,s,7.8,G,False,'left')
t(271.5,255,'5.2 Economic gate',8.5,K,True);t(271.5,268,'Calib. ROI ≥ 1.25',8.5,R,True)
t(271.5,280,'Lower calibration loss',7.7);rule(237,306,287,B,.75);t(271.5,295,r'$r_t>\theta$',10);t(271.5,306,'Threshold set offline',7.6,G,False,'center',True)
t(353,255,'5.3 Review cap',8.6,K,True);t(353,270,r'$B_t\leq 5\%$',10,R);rule(326,380,280,B,.75);t(353,296,'Highest risk\nfirst',8,T,True)
hd(398,17,'6. Prediction and\ndecision outputs',9.6)
rect(398,34,92,72)
t(444,44,'6.1 Prediction interval',8.6,K,True)
ar([(386,164),(392,164),(392,65),(398,65)]);t(444,63,r'$[L_t,\,U_t]$',13,T)
rule(419,469,80,T,1.3)
for x,s in [(419,'L'),(469,'U')]:
 l([(x,76),(x,84)],T,1);t(x,94,'$'+s+'_t$',9,T)
ar([(444,106),(444,118)])
rect(398,118,92,93);t(451,129,'6.2 Queue warning',8.8,K,True)
t(444,148,'Lower bound at forecast\nhorizon h',8,G)
rule(405,483,161,B,.75)
t(403,175,r'$L_t < 45$ mph',8.5,K,False,'left');t(485,175,'Alert',8.4,T,True,'right')
t(403,196,r'$L_t \geq 45$ mph',8.5,K,False,'left');t(485,196,'No alert',8.4,G,True,'right')
rect(398,225,92,89);t(452,236,'6.3 Review decision',8.6,K,True)
t(444,254,'Risk threshold and\ncapacity constraint',8,G);ar([(386,280),(398,280)])
rule(405,483,269,B,.75);t(444,282,'Review / No review',8.6,T,True)
t(444,300,'Per station and step',7.8,G,False,'center',True)
rule(6,490,321,T,1.2);hd(7,330,'7. Empirical validation',9.4)
t(490,330,'95% block bootstrap intervals',7.5,G,False,'right',True)
def axes(x,y,w,h):
 p=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H]);p.tick_params(labelsize=7.5,length=2,pad=2,width=.75);return p
for X,w in [(6,180),(191,147),(343,147)]:rect(X,337,w,96)
hd(11,345,'7.1 Observed traffic dynamics',8.2);t(11,355,'I-24W, 15 Nov 2023, 1 min, 55 stations',7.5,G,False,'left',True)
p=axes(33,364,117,47)
p.pcolormesh(np.arange(181),np.r_[mp[0]-.05,(mp[:-1]+mp[1:])/2,mp[-1]+.3],v,cmap=LinearSegmentedColormap.from_list('speed',[R,'#ce7562','#f4efe2','#8ab5b6',T]),vmin=10,vmax=70)
p.set_xticks([0,60,120,180],['06:30','07:30','08:30','09:30']);p.set_yticks([52,62,72])
t(14,387.5,'Milepost',7.5,rotation=90);t(91,427,'Time',7.5)
cb=fig.colorbar(p.collections[0],cax=axes(156,364,4,47),ticks=[10,40,70]);cb.ax.tick_params(labelsize=7.5,length=2,pad=1);t(179,387.5,'Speed (mph)',7.5,rotation=90)
for idx,(x,name,sub,methods,start,end,lim,ticks,xlab) in enumerate([
 (196,'7.2 Shock-onset coverage','I-24W, 1-min data, h = 5 min (n = 153)',[('Asym. CQR-PID','Asymmetric_CQR_PID'),('CF1: No shock','CF1_RemoveShock'),('CF2: Reversed','CF2_ReverseDir'),('Obs-Aware BCRC','Obs_Aware_BCRC')],260,328,(0,28),[0,5,10,15,20,25],'Coverage (%)'),
 (348,'7.3 Engineering loss','METR-LA, GWNet, h = 12',[('Asym. PID','Asymmetric_PID'),('Asym. CQR-PID','Asymmetric_CQR_PID'),('Obs-Aware BCRC','Obs_Aware_BCRC')],413,482,(.9,1.34),[.9,1.1,1.3],'Net engineering loss')]):
 hd(x,345,name,8.2);t(x,355,sub,7.5,G,False,'left',True)
 p=axes(start,364,end-start,47);p.patch.set_visible(False);p.set_xlim(*lim);p.set_ylim(0,50);p.set_yticks([]);p.set_xticks(ticks);p.spines[['top','right']].set_visible(False)
 for k,(label,m) in enumerate(methods):
  rec=a[m]['L_eng_net'] if idx else b[m]['shock_onset_cov']
  if not idx:assert rec['n']==153
  val,lo,hi=np.array([rec['val'],*rec['ci95']])*(1 if idx else 100)
  print(m,val,lo,hi);assert lo<=val<=hi
  y=44-k*38/(len(methods)-1);ours=m=='Obs_Aware_BCRC';co=T if ours or (idx and k==1) else '#788589'
  p.errorbar(val,y,xerr=[[val-lo],[hi-val]],fmt='o' if ours else ('s' if m.startswith('Asymmetric_CQR') else '^' if k==2 else 'o'),color=co,mfc='none' if idx and k==1 else co,ms=3.7 if ours else 3.2,lw=.9,capsize=1.8,capthick=.85,clip_on=False)
  t(start-4,411-.94*y,label,7.5,K if ours else G,ours,'right')
  left=idx and k==0
  pos=start+((lo if left else hi)-lim[0])/(lim[1]-lim[0])*(end-start)+(-4 if left else 3)
  t(pos,411-.94*y,f'{val:.4f}' if idx else f'{val:.2f}%',7.5,R if ours else K,ours,'right' if left else 'left')
 t((start+end)/2,427,xlab,7.5)
dest=D/'Fig1_SCI.png'

from matplotlib.patches import Arc
def ring(x,y,r,c=T,solid=False):
 ax.add_patch(Circle((x,y),r,ec=c,fc=c if solid else 'white',lw=.83,zorder=5))
def pen(pts,c=T,w=.86):
 ax.plot(*zip(*pts),color=c,lw=w,solid_capstyle='round',solid_joinstyle='round',zorder=6)
# Roadside sensor
x,y=115,40
for r in [3.6,6.2]:
 for ang in [-45,135]:ax.add_patch(Arc((x,y),2*r,2*r,theta1=ang,theta2=ang+90,ec=T,lw=.87))
ring(x,y,1.15,T,True);pen([(x,y+1),(x,y+6)]);pen([(x-2.7,y+6),(x+2.7,y+6)])
# Detector graph
pts=[(109,155),(113,149.5),(116,154),(121,150),(120,159)]
for i,j in [(0,1),(1,2),(2,3),(2,4),(0,2),(3,4)]:l([pts[i],pts[j]],T,.8)
for x,y in pts:ring(x,y,1.35,T,x==116)
# Delay clock
ring(234,149,4.5,R);pen([(234,145.8),(234,149),(236.4,150.5)],R,.93)
# Queue warning
pen([(402,133.6),(407.5,123.3),(413,133.6),(404,133.6)],R,.95)
pen([(407.5,126.9),(407.5,129.6)],R,1.1);ring(407.5,131.5,.32,R,True)
# Review checklist
rect(405,231.5,9.5,11,T);rect(407.6,230,4.3,2.6,T)
pen([(407,235.5),(412.5,235.5)]);pen([(407,238.8),(408.8,240.2),(412.4,237.5)],T,1)
mpl.rcParams['svg.fonttype']='path'

fig.savefig(dest,dpi=600,transparent=False,facecolor='white')
from PIL import Image
im=Image.open(dest);print(im.size,im.info['dpi'],im.getextrema()[3],im.getbbox());assert im.width==4134
fig.savefig('p1.png',dpi=137,facecolor='white')

for ext in ['pdf','svg']:fig.savefig(D/'Fig1-7_核查与矢量'/('Fig1.'+ext))
