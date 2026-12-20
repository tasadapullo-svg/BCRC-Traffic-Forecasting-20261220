from pathlib import Path
import json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
for f in Path('C:/Windows/Fonts').glob('times*.ttf'):font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold','mathtext.bfit':'Times New Roman:italic:bold','mathtext.cal':'Times New Roman','mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman','mathtext.fallback':None,'axes.linewidth':.75,'font.size':8})
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import theilslopes
from pathlib import Path
P=Path('../..');O=P/'generated';Q=O/'Fig1-7_核查与矢量';Q.mkdir(exist_ok=True,parents=True);(O/'SCI_R2/audit').mkdir(exist_ok=True,parents=True)
C='#155f68';R='#ad3927';B='#465a86';G='#70777b';K='#22282b';L='#cfdbdd';A='#9b671b'
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8,'axes.labelpad':3,'axes.titlesize':9.2,'axes.titleweight':'bold','xtick.labelsize':7.4,'ytick.labelsize':7.4,'xtick.direction':'in','ytick.direction':'in','lines.linewidth':.85,'lines.markersize':4,'legend.fontsize':7.4,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'path','axes.axisbelow':True,'xtick.major.pad':4,'ytick.major.pad':4})
def load(k):return json.loads(next(Path('..').glob('m4_exp'+k+'*.json')).read_text('utf8'))
a,b,c,d,e=[load(k) for k in 'ABCDE']
la,bay,w,ea='METR-LA','PEMS-BAY','Tennessee_I24_W','Tennessee_I24_E'
obs,ac,ap,cq,sp='Obs_Aware_BCRC','Asymmetric_CQR_PID','Asymmetric_PID','CQR','Split_CP'
loss,sh,wi='L_eng_net','shock_onset_cov','mean_width_mph'
def rec(ds,h=12):return a['datasets'][ds]['GWNet_Std']['horizons'][f'h{h}_{h*5}min']
def md(ds,h=12):return rec(ds,h)['methods']
def val(r,k):return r[k]['val']
methods=[obs,ac,ap,cq,sp,'Conformal_PID','CONTINA','CPTC','CoRel']
names=dict(zip(methods,['Obs-Aware BCRC','Asym. CQR-PID','Asym. PID','CQR','Split CP','Conformal PID','CONTINA','CPTC','CoRel']))
cols=dict(zip(methods,[C,B,R,A,G,'#393e40','#79566b','#62774c','#685544']))
mk=dict(zip(methods,'os^DvP<X>'))
def canvas(h):
 global f,H
 H=h; f=plt.figure(figsize=(4134.2/600,h/25.4),dpi=165)
def panel(x,y,width,height,title='',grid=''):
 ax=f.add_axes([x/175,1-(y+height)/H,width/175,height/H])
 if title: ax.set_title(title,loc='left',pad=6)
 if grid:ax.grid(axis=grid,color='#dce3e4',lw=.45,ls=':')
 return ax
def txt(x,y,s,size=7.6,bold=False,ha='left',color='black'):
 return f.text(x/175,1-y/H,s,ha=ha,va='center',fontsize=size,weight='bold' if bold else 'normal',color=color)
def rule(x,x2,y,col=L):f.add_artist(Line2D([x/175,x2/175],[1-y/H]*2,transform=f.transFigure,color=col,lw=.65))
def point(ax,x,y,m,**kw):ax.plot(x,y,marker=mk[m],ls='none',mec=cols[m],mfc='white' if m==ac else cols[m],zorder=4,**kw)
def legend(ms,y):
 f.legend([Line2D([],[],marker=mk[m],color=cols[m],ls='none',mfc='white' if m==ac else cols[m]) for m in ms],[names[m] for m in ms],loc='center',bbox_to_anchor=(.5,1-y/H),ncol=len(ms),handletextpad=.25,columnspacing=1.4)
def err(ax,r,key,y,m,scale=1):
 v=r[key];x=v['val']*scale;lo,hi=np.array(v['ci95'])*scale
 ax.hlines(y,lo,hi,color=cols[m],lw=.85);point(ax,x,y,m)
def save(n):
 f.canvas.draw();ren=f.canvas.get_renderer()
 for t in f.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  bb=t.get_window_extent(ren)
  if bb.width and (bb.x0<0 or bb.y0<0 or bb.x1>f.bbox.x1 or bb.y1>f.bbox.y1):print('outside',n,t.get_text(),bb.bounds)
 f.savefig(O/f'Fig{n}_SCI.png',dpi=600,facecolor='white')
 for ext in ['pdf','svg']:f.savefig(Q/f'Fig{n}.{ext}',dpi=450)
 f.savefig(f'p{n}.png',dpi=137);plt.close(f)

a,b,c,d,e,sentinel=json.load(open('run.json'))
b['tennessee_1min_control']=json.load(open('short.json'))['tennessee_1min_control']
