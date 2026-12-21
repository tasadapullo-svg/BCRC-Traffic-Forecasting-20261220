from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Polygon,Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy.stats import theilslopes
mpl.rcParams.update({'font.family':'Times New Roman','font.size':7.6,'mathtext.fontset':'stix','axes.linewidth':.75,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8,'axes.labelpad':3,'axes.titlesize':9.2,'axes.titleweight':'bold','xtick.labelsize':7.4,'ytick.labelsize':7.4,'xtick.direction':'in','ytick.direction':'in','lines.linewidth':.85,'lines.markersize':4,'legend.fontsize':7.3,'legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True,'xtick.major.pad':4,'ytick.major.pad':4,'axes.titlelocation':'left'})
T,Rd,Blu,G,K,L,O,P='#11616d','#ae3924','#455981','#70777b','#22282b','#cfdbdd','#a26a1b','#79566b'
def start(h):
 global f,Ht
 Ht=h;f=plt.figure(figsize=(4134.2/600,h/25.4),dpi=130)
def panel(x,y,w,h,title='',grid='y'):
 b=f.add_axes([x/175,1-(y+h)/Ht,w/175,h/Ht])
 if title:b.set_title(title,pad=6)
 if grid:b.grid(axis=grid,color='#dce3e4',lw=.48,ls=':')
 return b
def tx(x,y,s,n=7.4,b=False,ha='left',c='black'):return f.text(x/175,1-y/Ht,s,ha=ha,va='center',fontsize=n,weight='bold' if b else 'normal',color=c)
def rule(x,X,y):f.add_artist(Line2D([x/175,X/175],[1-y/Ht]*2,transform=f.transFigure,color=L,lw=.65))
def note(y,s):tx(87.5,y,s,7.1,False,'center')
def symbol(c,m,s=4):return Line2D([],[],marker=m,color=c,ls='none',mfc='white' if m in 'sDd' and c in (Blu,P) else c,ms=s)
def leg(y,h,l):f.legend(h,l,loc='center',bbox_to_anchor=(.5,1-y/Ht),ncol=len(l),handletextpad=.3,columnspacing=1.5)
def save(i):
 f.canvas.draw();ren=f.canvas.get_renderer()
 for t in f.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  bb=t.get_window_extent(ren)
  if bb.x0<0 or bb.x1>f.bbox.x1 or bb.y0<0 or bb.y1>f.bbox.y1:print('margin',i,t.get_text())
 f.savefig(V/f'Fig{i}.pdf',dpi=600);f.savefig(F/f'Fig{i}.png',dpi=600);plt.close(f)
def three():
 start(171);df=read('bounded')
 cols=[T,Rd,O,G,'#393e40',P,'#62774c','#685544','#666184','#755e48'];marks='o^DvP<X>hp'
 labs=labels[:1]+labels[2:];names=['BCRC / bounded Asym. CQR-PID']+labs[1:]
 for i,site in enumerate(ds):
  a=df[df.site==site];z=a[a.h==60].set_index('method').loc[labs];off=i*85
  b=panel(15+off,10,69,34,f'({"ab"[i]}) {site}   •   60 min')
  for j in reversed(range(10)):
   r=z.iloc[j];c=cols[j];b.hlines(r.on,r.widthL,r.widthU,color=c,lw=.65);b.vlines(r.width,r.onL,r.onU,color=c,lw=.65);b.plot(r.width,r.on,marks[j],color=c,ms=4.4)
  b.set(ylim=(8,96),yticks=[20,40,60,80],xlabel='Mean interval width (mph)',ylabel='Onset coverage (%)',xlim=(12,35) if not i else (6,22))
  b.text(.965,.37,f'BCRC and bounded baseline\n{z.iloc[0].width:.2f} mph, {z.iloc[0].on:.2f}% coverage',transform=b.transAxes,ha='right',va='top',fontsize=7,color=T)
  b=panel(15+off,63,69,27,f'({"cd"[i]}) {site}   •   horizon response')
  for j in [3,2,1,0]:
   p=a[a.method==labs[j]];c=cols[j]
   b.plot(p.h,p.loss,ls=['-','-.',':','--'][j],marker=marks[j],c=c)
   if j<2:b.fill_between(p.h,p.lossL,p.lossU,color=c,alpha=.10,lw=0)
   if j==0:
    for r in p.itertuples():b.annotate(f'{r.loss:.4f}',(r.h,r.loss),xytext=(0,-10 if i and r.h==60 else 6),textcoords='offset points',ha='center',fontsize=7)
  b.set(xlim=(11,64),xticks=[15,30,60],xlabel='Forecast horizon (min)',ylabel='Mean loss')
  tx(3.6+off,104,f'({"ef"[i]}) {site}   •   loss at 60 min',9.2,True)
  b=panel(25+off,112,23,32,grid='x')
  b.axvline(z.iloc[0].loss,c=T,ls=':')
  for j,r in enumerate(z.itertuples()):
   b.plot([r.lossL,r.lossU],[j,j],color=cols[j]);b.plot(r.loss,j,marks[j],color=cols[j])
   for xx,label in zip([53,67,81],[f'{r.loss:.4f}',f'{r.lossL:.3f}–{r.lossU:.3f}','Ref.' if j==0 else '<0.001' if r.adj<.001 else f'{r.adj:.3f}']):tx(xx+off,113.6+3.2*j,label,6.65,j==0,'center')
  b.set(ylim=(9.5,-.5),yticks=range(10),yticklabels=labs);b.tick_params(axis='y',length=0,labelsize=7,pad=2);b.xaxis.set_major_locator(MaxNLocator(3))
  for xx,l in zip([53,67,81],['Loss','95% CI','Holm p']):tx(xx+off,109,l,7,True,'center')
  rule(3.5+off,85+off,110.8)
 for y,ix in [(152,range(5)),(157.5,range(5,10))]:leg(y,[symbol(cols[j],marks[j]) for j in ix],[names[j] for j in ix])
 note(163,'Intervals use 2,000 block resamples. Shading in (c–d) shows BCRC and Asym. PID. All bounds are clipped to 0–85 mph.')
 note(167.5,'BCRC and bounded Asym. CQR-PID coincide. Holm adjustment covers nine distinct comparisons per dataset at 60 min.')
 save(3)
def four():
 start(159);df=read('groups')
 for i in range(2):
  b=panel(15+85*i,10,69,37,['(a) Calibration-selected intervals','(b) Fixed gain at five minutes'][i])
  b.axhline(90,c=K,ls=':')
  for j,m in enumerate(arms[:3] if i else ['Base']):
   for r in df[df.method==m].itertuples():
    x=r.group+(.21*(j-1) if i else 0);c=[Blu,P,T][j] if i else T
    b.plot([x,x],[r.lo,r.hi],color=c,lw=.9);b.plot(x,r.cov,['s','D','o'][j] if i else 'o',color=c,mfc='white' if i and j<2 else c,ms=4)
    if not i or r.group==3:b.text(x+([0,-.06,.06][j] if i else 0),r.hi+1.3,f'{r.cov:.1f}',ha='center',fontsize=6.8)
  b.set(ylim=(45,100),yticks=[50,60,70,80,90,100],ylabel='Coverage (%)',xlim=(-.5,3.55))
  b.set_xticks(range(4),[s+'\n'+f'{n:,}' for s,n in zip(['All','>55 mph','25–55 mph','Onset'],df.n[:4])]);b.tick_params(axis='x',length=0)
  b.text(.03,.13,'All three arms coincide' if not i else 'No shift vs. two active arms',fontsize=7.3,transform=b.transAxes)
 leg(59,[symbol(Blu,'s'),symbol(P,'D'),symbol(T,'o')],['No shift','Speed only','Physical'])
 a=read('case');b=panel(15,70,154,31,'(c) Prediction interval during congestion onset')
 tx(169,65.4,'I-24W   /   MP 63.6   /   16 Oct 2023   /   +5 min',7.6,False,'right')
 b.axvspan(-10,10,color='#f5f0e4');b.fill_between(a.x,a.Base,a.u,color=T,alpha=.14);b.plot(a.x,a.u,c=T)
 def clock(t):return f'{(358+t)//60:02d}:{(358+t)%60:02d}'
 for j,p in enumerate([b,panel(15,118,65,24,'(d) Lower bound near onset')]):
  p.plot(a.x,a.Base,c=T);p.plot(a.x,a.y,c='k');p.axvline(0,ls=':',color=Rd);p.axhline(45,ls=':',color=G)
  bad=a[a.y<a.Base];p.plot(bad.x,bad.y,'x',color=Rd,ms=5)
  s=10 if j else 30;xx=np.arange(-s,s+1,5 if j else 10)
  p.set(ylim=(5,83),xlim=(-s,s),ylabel='Speed (mph)');p.set_xticks(xx,[clock(t) for t in xx])
 b.text(.51,.905,'Confirmed low-speed sequence starts at 05:58',fontsize=7.3,transform=b.transAxes)
 b.text(29,55,'45 mph',ha='right',fontsize=7)
 tx(88,113.5,'(e) Calibrated intervals along the front',9.1,True)
 for x,s in zip([92,116,137,150,165],['MP','Width (mph)','Y < L','Y > U','Covered']):tx(x,118,s,7.15,True,'center')
 rule(88,169,120.2)
 for i,r in enumerate(read('chain').itertuples()):
  y=123+i*4.36;tx(92,y,f'{r.mp:.1f}',7.2,i==1,'center')
  f.add_artist(Rectangle((99/175,1-(y+.88)/Ht),r.width*.82/175,1.76/Ht,transform=f.transFigure,fc=T if i==1 else '#91b6b8'))
  tx(100+r.width*.82,y,f'{r.width:.1f}',7)
  for x,s in zip([137,150,165],[r.low,r.high,f'{r.cov:.1f}%']):tx(x,y,s,7.2,i==1,'center')
 rule(88,169,143)
 note(151.3,'(a–b) Bars show 95% day-bootstrap intervals. Groups overlap. (c–d) Black shows speed, teal the shared bounds and × a lower miss.')
 note(155.6,'Time is local. The corridor episode starts at 05:54. The dotted vertical line marks the local onset. Each site contributes 61 targets.')
 save(4)

def five():
 start(176)
 z=load();mp=z['mileposts'];v=z['speed'][(z['end_local']>=np.datetime64('2023-10-16T05:20'))&(z['end_local']<np.datetime64('2023-10-16T07:20'))].T
 a=rd('crossings',Z).query('event_id==69 and in_chain')
 b=panel(14,11,62,36,'(a) I-24W on 16 Oct 2023','')
 cm=LinearSegmentedColormap.from_list('speed',[Rd,'#d28b61','#f3e8c8','#8ab5b6',T]);cm.set_bad('#bbb')
 im=b.pcolormesh(np.arange(120),mp,v,cmap=cm,vmin=10,vmax=70,shading='nearest',rasterized=True)
 b.set_xticks([0,40,80,120],['05:20','06:00','06:40','07:20']);b.set(xlabel='Local time (1-min grid)',ylabel='Milepost',yticks=[54,58,62,66,70])
 b.add_patch(Rectangle((30,62.7),16,2.3,ec='black',fc='none',lw=1))
 b.annotate('',(43,64.65),(32,63),arrowprops=dict(arrowstyle='->',lw=1))
 cb=f.colorbar(im,cax=panel(79,11,2,36,grid=''),ticks=[10,40,70],extend='both');cb.ax.set_title('mph',loc='center',fontsize=7.3,weight='normal',pad=7)
 b=panel(104,11,65,36,'(b) First sustained drop below 40 mph')
 slope=theilslopes(a.relative_min,a.mp).slope;inter=np.median(a.relative_min-slope*a.mp);xx=np.array([63.1,64.5])
 b.plot(slope*xx+inter,xx,'--',c=Rd);b.plot(a.relative_min,a.mp,'o',c=T)
 for i,r in enumerate(a.itertuples()):
  b.annotate(r.first_low[-5:],(r.relative_min,r.mp),xytext=[(2,-10),(3,-9),(-20,4),(-18,5),(1,-10)][i],textcoords='offset points',fontsize=6.8)
 b.text(.025,.95,'Theil–Sen fit, 5 sites\n16.11 km/h upstream',transform=b.transAxes,va='top',fontsize=7.1)
 b.set(xlim=(-3,11),ylim=(62.85,64.85),ylabel='Milepost',xlabel='Local time on 16 Oct 2023');b.set_xticks([-2,1,4,7,10],['05:52','05:55','05:58','06:01','06:04'])
 b=panel(14,66,62,35,'(c) Pooled flow and density','')
 q=np.load(C/'flow.npz');k=q['k'];st=q['states'];q=q['q']
 im=b.hexbin(k,q,bins='log',gridsize=55,mincnt=1,cmap=LinearSegmentedColormap.from_list('hex',['#eff4f1','#9dc6bc',T,'#092e39']),linewidths=.05,rasterized=True)
 b.plot(*st.T,'o--',color=Rd);b.set(xlim=(0,220),ylim=(0,7500),ylabel='Flow (veh/h)',xlabel='Estimated density (veh/km)')
 for j,(x,y) in enumerate(st):b.annotate(f'{"AB"[j]}  ({x:.1f}, {y:.0f})',(x,y),xytext=[(28,6950),(146,1400)][j],ha=['left','center'][j],fontsize=7,arrowprops=dict(arrowstyle='-',lw=.65))
 b.text(.97,.94,f'n = {len(k):,}\nSecant {np.diff(st[:,1])[0]/np.diff(st[:,0])[0]:.1f} km/h',transform=b.transAxes,ha='right',va='top',fontsize=7)
 f.colorbar(im,cax=panel(79,66,2,35,grid='')).ax.set_title('Count',loc='center',fontsize=7.3,weight='normal',pad=6)
 b=panel(104,66,65,35,'(d) Direction of information flow','');b.set(xlim=(0,100),ylim=(0,50));b.axis('off')
 for y in [18,26,34]:b.plot([2,98],[y,y],color=G,ls='--' if y==26 else '-')
 for i in [17,83]:b.plot([i,i],[32,37],c=T);b.plot(i,34,'o',c=T)
 for i in [8,29,49,61,70,81,90]:
  c=Rd if i>50 else T
  b.add_patch(Polygon([(i-3,28),(i-3,30),(i-2,30),(i-1,32),(i+1,32),(i+2,30),(i+3,30),(i+3,28)],fc='white',ec=c,lw=.75))
  b.plot([i-2,i+2],[28,28],'o',ms=2.5,c=c)
 for y,l,r,col in [(40,5,95,T),(13,95,5,Rd)]:b.annotate('',(r,y),(l,y),arrowprops=dict(arrowstyle='->',color=col,lw=.9))
 for x,y,s in [(50,46,'Westbound traffic'),(17,22,'Upstream'),(83,22,'Downstream'),(50,8,'Backward wave'),(50,1,'A downstream drop may lower the upstream bound')]:b.text(x,y,s,fontsize=7.3,ha='center',va='center')
 tx(4,116,'(e) CTM forecasts at five minutes',9.2,True)
 rows=rd('ctm').set_index('method').loc[['Full','Speed','Base','Fixed','Reverse','Shuffle']]
 b=panel(23,125,65,33,grid='');vals=rows[['onset_cov','width','loss']].values.copy();vals[:,0]*=100
 b.imshow((vals-vals.min(0))/np.ptp(vals,0),cmap=LinearSegmentedColormap.from_list('m',['#f0f6f5','#93c3bf']),aspect='auto')
 for i in range(6):
  for j in range(3):b.text(j,i,f'{vals[i,j]:.4f}' if j==2 else f'{vals[i,j]:.2f}',ha='center',va='center',weight='bold' if i==0 else 'normal')
 b.set_yticks(range(6),[lab[m] for m in rows.index]);b.set_xticks(range(3),['Onset (%)','Width (mph)','Loss']);b.xaxis.tick_top();b.tick_params(length=0);b.spines[:].set_visible(False)
 b=panel(108,121,61,34,'(f) Arrival-time error',grid='x');z=rd('errors')
 for j,col in enumerate(['Physical','Constant']):
  x=z[col];c=[T,P][j];y=1-j
  b.plot(x,y+np.random.default_rng(42).uniform(-.15,.15,len(x)),'.',color=c,ms=3,alpha=.38)
  b.plot([0,x.mean()],[y,y],c=c);b.plot(x.mean(),y,['o','D'][j],color=c)
  b.text(x.mean(),y+.31,f'{x.mean():.2f} min',ha='center',weight='bold',color=c)
 b.set(ylim=(-.45,1.68),xlim=(-.1,11),xlabel='Mean absolute error (min)');b.set_yticks([0,1],['15 km/h','Signed wave']);b.tick_params(axis='y',length=0)
 note(168.3,'(a–b) The box marks the observed front. (c) The secant joins two median traffic states. (e) Darker cells indicate larger values within columns.')
 note(173,'(e) All 60 test scenarios. (f) Small dots show the 35 scenarios with eligible pairs. Large symbols mark equally weighted means.')
 save(5)
def six():
 start(146);a=rd('review')
 for j,cost in enumerate([5,10,20]):
  d=a[a.cost==cost];b=panel(14+56*j,11,46,32,f'({"abc"[j]}) Miss cost {cost}')
  for col,c,m,ls in [('gate',T,'o','-'),('fixed',P,'D','--')]:
   y=(d.vs_none if col=='gate' else d.vs_none-d.vs_fixed)*1000
   if not y.any():continue
   b.plot(d.accuracy,y,ls,marker=m,c=c,mfc='white' if c==P else c)
   for x,v in zip(d.accuracy,y):b.annotate(f'{v:.2f}',(x,v),xytext=(0,6 if col=='fixed' else -11),textcoords='offset points',ha='center',fontsize=7)
  b.axhline(0,c=G,ls=':');b.set(ylim=(-14,13),yticks=[-10,-5,0,5,10],xlim=(.71,.99),xticks=[.75,.85,.95],xlabel='Review accuracy')
  if not j:b.set_ylabel('Loss change × 1,000');b.text(.5,.34,'Gate closed',ha='center',transform=b.transAxes,c=T)
 leg(56,[Line2D([],[],color=T,marker='o'),Line2D([],[],color=P,ls='--',marker='D',mfc='white')],['Economic gate','Fixed top two'])
 note(61,'Changes are relative to no review. At most two of 50 sites are reviewed at any issue time. Review accuracy is assumed.')
 rule(4,171,65);tx(4,71,'(d) Sensor outages on I-24W at a five-minute horizon',9.4,True)
 d=read('out').query('rate<100')
 for i,key in enumerate(['loss','low']):
  b=panel(16+i*85,82,68,26,['Mean loss','Lower-tail misses'][i]);p=panel(16+i*85,111,68,13)
  a=d.pivot(index=['rate','seed'],columns='method',values=key)
  for j,m in enumerate(['Full','Forced']):
   c=[T,Rd][j];y=a[m].values.reshape(4,3);x=np.arange(4)+(j-.5)*.15
   b.scatter((x[:,None]+np.array([-.035,0,.035])).flatten(),y.flatten(),s=5,color=c,alpha=.6)
   b.plot(x,y.mean(1),color=c,marker=['o','^'][j],ms=4.5,lw=.65)
  b.set(xlim=(-.35,3.35),xticks=[],ylabel=['Loss','Miss rate (%)'][i]);b.margins(y=.18)
  delta=(a.Forced-a.Full).values.reshape(4,3)*(1000 if not i else 1)
  p.axhline(0,ls=':',color=K);p.set(xlim=(-.35,3.35),ylabel=['Δ × 1,000','Δ (pp)'][i],xlabel='Removed stations (%)');p.set_xticks(range(4),['0','10','20','40'])
  for j,r in enumerate(delta):
   p.plot([j,j],[0,r.mean()],c=T);p.plot(j,r.mean(),'o',c=T);p.plot(j+np.array([-.07,0,.07]),r,'|',c=K,ms=3)
   p.text(j+(.12 if j<3 else -.12),r.mean(),f'{r.mean():+.2f}' if not i else f'{r.mean():+.3f}',va='center',ha='left' if j<3 else 'right',fontsize=6.9)
  p.margins(y=.24)
 leg(137,[symbol(T,'o'),symbol(Rd,'^')],['Calibration-selected','Physical, gain 1'])
 note(142.3,'Small points show three masks. Lower panels give fixed gain minus calibration-selected results. pp = percentage points.')
 save(6)
def seven():
 start(87)
 df=read('backbone').query("method=='Full'")
 horizons=[5,10,15,30,60]
 x=np.arange(5)
 for i,g in enumerate([1,5]):
  b=panel(15+85*i,12,70,54,f'({"ab"[i]}) I-24W   •   {g}-min grid')
  a=df.query('g==@g').set_index(['net','h'])
  gw,dl=[a.loc[n].loc[horizons] for n in ('GW','DL')]
  handles=[]
  for j,(r,col,m,ls) in enumerate([(gw,T,'o','-'),(dl,Blu,'D','--')]):
   pos=x+(2*j-1)*.065
   line=b.errorbar(pos,r.loss,yerr=[r.loss-r.lo,r.hi-r.loss],color=col,fmt=m,ls=ls,
              mfc='white' if j else col,lw=1.15,ms=4.8 if not j else 4.3,elinewidth=.8,capsize=2.25,mew=.95)
   handles.append(line.lines[0])
   for k,t in enumerate(r.itertuples()):
    above=t.loss>(gw if j else dl).loss.iloc[k]
    b.annotate(f'{t.loss:.4f}',(pos[k],t.hi if above else t.lo),xytext=(0,3 if above else -3),
      textcoords='offset points',ha='center',va='bottom' if above else 'top',color=col,fontsize=7.7)
  b.set(xlim=(-.52,4.52),ylim=(.69,1.65),yticks=[.8,1,1.2,1.4,1.6],ylabel='Mean loss',xlabel='Forecast horizon (min)')
  b.set_xticks(x,horizons);b.tick_params(axis='x',length=0)
 err=Line2D([],[],ls='none',marker=mpl.path.Path([(-.46,1),(.46,1),(0,1),(0,-1),(-.46,-1),(.46,-1)],[1,2,1,2,1,2]),mec=K,mew=.9,ms=9,mfc='none')
 f.legend(handles+[err],['Graph WaveNet','Quantile-DLinear','95% day-bootstrap interval'],loc='center',
          bbox_to_anchor=(.5,1-81.7/Ht),ncol=3,handlelength=3.2,handletextpad=.65,columnspacing=2.1,fontsize=8.2)
 save(7)
if __name__=='__main__':
 for fn in [three,four,five,six,seven]:fn()

