import base as bb,sys,shutil
from base import *
O=bb.O/'SCI_R2';Q=O/'audit';bb.O=O;bb.Q=Q
def run(file,edits=[]):
 s=Path(file+'.py').read_text('utf-8-sig')
 for old,new in edits:
  assert old in s,old
  s=s.replace(old,new)
 exec(s,globals().copy())
if 'check' in sys.argv:
 run('extra')
 run('verify',[("Path('problems.txt')","(Q/'problems.txt')")])
if 'data' in sys.argv:
 run('data',[('1e-9','0.'),("to_csv('","to_csv(Q/'")])
 print(pd.read_csv(Q/'stations.csv').groupby('id').vpr.describe().to_string())

def draw(n,s):
 if str(n) in sys.argv:exec(s.replace("from base import *",""),globals().copy())
def part(file,start='',stop=''):
 s=Path(file+'.py').read_text('utf-8-sig')
 return s[s.index(start):s.index(stop) if stop else None]
def note(y,s,size=7):txt(87.5,y,s,size,ha='center')
def legkey(y,handles,labels):
 bb.f.legend(handles,labels,loc='center',bbox_to_anchor=(.5,1-y/bb.H),ncol=len(labels),columnspacing=1.1,handletextpad=.4,fontsize=7)
def mark(ax,x,y,s,dx=0,dy=5):
 ax.annotate(s,(x,y),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',fontsize=6.7,zorder=12,bbox=dict(fc='white',ec='none',alpha=.85,pad=.35))
if '1' in sys.argv:
 run('one',[("D=Path.home()/'Desktop/fig'","D=O"),("D/'Fig1-7_核查与矢量'","Q"),("'p1.png'","Q/'p1.png'")])
def save(n):
 bb.f.canvas.draw();ren=bb.f.canvas.get_renderer()
 for t in bb.f.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  box=t.get_window_extent(ren)
  if box.width and (box.x0<0 or box.y0<0 or box.x1>bb.f.bbox.x1 or box.y1>bb.f.bbox.y1):print('outside',n,t.get_text())
 bb.f.savefig(Q/f'p{n}.png',dpi=142)
 if 'final' in sys.argv:
  bb.f.savefig(O/f'Fig{n}_SCI.png',dpi=600,facecolor='white')
  bb.f.savefig(Q/f'Fig{n}.pdf',dpi=450)
 plt.close(bb.f)

draw(2,part('two','','x.set(ylabel').replace("read_csv('","read_csv(Q/'").replace('132','151').replace('I-24W station densities','I-24W station densities (5 min)')+r'''
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
x.set(ylabel='Density (1/mph)',ylim=(0,.053))
for i,dx,dy in [(0,-21,-9),(1,12,8),(2,0,8)]:
 z=g[str(i)];j=z.idxmax();mark(x,g.x[j],z[j],f'{g.x[j]:.2f} / {z[j]:.3f}',dx,dy)
x.text(37.5,.005,'30–45',ha='center',fontsize=7)
legkey(68,x.lines,[l.get_label() for l in x.lines])
for idx,mp in enumerate([63.6,56.3,53.6,47.0]):
 b0=3-idx;h=g[str(mp)]*11;row=v[(v.id==2)&(v.mp==mp)].iloc[0]
 y.fill_between(g.x,b0,b0+h,color=C,alpha=.13);y.plot(g.x,h+b0,color=C)
 y.text(2,b0+.78,f'n = {int(row.n)}     VPR = {row.vpr:.3f}',fontsize=6.8)
 jj=find_peaks(h,prominence=.04)[0]
 for j in sorted(jj,key=lambda j:-h[j])[:2]:
  y.vlines(g.x[j],b0,h[j]+b0,color=C,ls=':',lw=.55)
  mark(y,g.x[j],h[j]+b0,f'{g.x[j]:.2f}',0,4)
y.set(yticks=range(4),yticklabels=['MP 47.0','MP 53.6','MP 56.3','MP 63.6'],ylim=(0,4.1));y.tick_params(axis='y',length=0)
txt(4,76,'(c) Station and pooled valley-to-peak ratios',9,True)
txt(101,76,'(d) Rejection of unimodality',9,True)
x=panel(23,84,54,43,grid='x');y=panel(107,84,38,43,grid='x')
sens=pd.read_csv(Q/'Fig2_sensitivity.csv');rng=np.random.default_rng(14)
T=lambda z:np.arcsinh(np.array(z)*10)
x.axvline(T(1),ls=':',lw=.65,color=R)
for i,r in s.iterrows():
 z=v[v.id==i].vpr.dropna().values;p=T(z[z>0]);u=np.linspace(0,p.max(),240)
 kde=gaussian_kde(p);h=kde(u)+kde(-u);h=h/h.max()*.35
 x.fill_between(u,i,i-h,fc='#afcfcd',ec=C,lw=.55)
 x.scatter(T(z),i+rng.uniform(.09,.29,len(z)),color=C,alpha=.45,s=1.35,lw=0)
 q=T(np.percentile(z,[25,50,75]));x.plot(q[[0,2]],[i]*2,c=K,lw=2);x.plot(q[1],i,'o',mfc='white',mec=K,ms=2.6)
 group=sens.iloc[4*i:4*i+4].VPR
 x.plot(T([group.min(),group.max()]),[i]*2,c=B,marker='|',ms=3);x.plot(T(r.pooled),i,'D',color=R,ms=3.3)
 mark(x,T(r.pooled),i,f'{r.pooled:.3f}',0,6)
 txt(82,88.3+i*8.6,str(len(z)),7,ha='center');txt(93,88.3+i*8.6,f'{(z==0).mean():.0%}',7,ha='center')
 l,h=r.p01/r.tested*100,r.p05/r.tested*100
 y.plot([l,h],[i-.12,i+.12],c=G);y.plot(l,i-.12,'o',mec=C,mfc='white');y.plot(h,i+.12,'D',color=R,ms=3.2)
 mark(y,l,i-.12,f'{l:.1f}',-11,1);mark(y,h,i+.12,f'{h:.1f}',11,-1)
 txt(154,88.3+i*8.6,f'{int(r.p01)} / {int(r.p05)}',7,ha='center');txt(168,88.3+i*8.6,str(int(r.tested)),7,ha='center')
for pos,lab in [(82,'Valid'),(93,'Zero'),(154,'Counts'),(168,'Tested')]:txt(pos,81,lab,7,True,'center')
for ax in [x,y]:ax.set(yticks=range(5),ylim=(4.5,-.5));ax.tick_params(axis='y',length=0,labelsize=7)
ticks=[0,.1,.2,.5,1,2,4,7];x.set(yticklabels=labels,xticks=T(ticks),xticklabels=ticks,xlabel='VPR (asinh scale)',xlim=(-.12,5.13))
y.set(yticklabels=[],xticks=[40,50,60,70,80],xlabel='Tested stations (%)',xlim=(35,90))
legkey(140,[Line2D([],[],color=C,lw=3),Line2D([],[],marker='o',mfc='white',color=K),x.lines[-1],x.lines[-2],y.lines[-2],y.lines[-1]],['Positive VPR','Median and IQR','Pooled','Bin sensitivity','p < 0.01','p < 0.05'])
note(145,'Current speed 25–55 mph. (a) Peak speed / density. (b) Peaks in mph. VPR uses 2.5 mph bins with sensitivity over 1–5 mph.')
note(149,'Rows in (c) and (d) match. Zero shares use valid ratios. Dip tests use nominal p values and 2,000 resamples.')
save(2)
''')


draw(3,part('three','',' ins=x.').replace('canvas(160)','canvas(171)').replace('legend(ms,5)','').replace('off,18,69,30','off,10,69,36')+r'''
 p,q=[val(data[m],wi) for m in (obs,ac)]
 ins=x.inset_axes([.61,.19,.345,.26]);ins.spines[['top','right']].set_visible(True)
 yy=np.array([val(data[m],sh)*100 for m in (obs,ac)])
 for j,m in enumerate([obs,ac]):point(ins,[p,q][j],yy[j],m,ms=3.2)
 ins.set(xlim=(p-.4*(q-p),q+.4*(q-p)),ylim=(min(yy)-.03,max(yy)+.03),xticks=[p,q],xticklabels=[f'{p:.3f}',f'{q:.3f}'],yticks=[yy.mean()],yticklabels=[f'{yy.mean():.2f}'])
 ins.tick_params(labelsize=6.3,pad=2,length=2);ins.set_title(f'ΔW = {p-q:.3f} mph',fontsize=7.1,pad=2)
 x.annotate('',(p,yy[0]),(.62,.45),textcoords='axes fraction',arrowprops=dict(arrowstyle='-',lw=.55,color=G))
'''+part('three',' x=panel(15+off,66','txt(87.5,156').replace('off,66,69,26','off,63,69,29').replace('  if m in (obs,ap)',"""  if m==obs:
   for xi,yi in zip(xt,y):mark(x,xi,yi,f'{yi:.4f}',0,8)
  if m in (obs,ap)""")+r'''
legend(ms,155);legend(allm[5:],160)
note(165,'95% block intervals cover both axes in (a–b), BCRC and Asym. PID in (c–d), and all methods in (e–f). Insets show point estimates.')
note(169,'ΔW compares BCRC with Asym. CQR-PID. Holm p values use paired block losses. Negative Cliff’s δ favors BCRC.')
save(3)
''')
draw(4,part('four','','x=panel(15,70').replace('canvas(151)','canvas(158)').replace(';legend(ms,5)','').replace('85*i,18,69,32','85*i,10,69,38').replace('ylim=(10,102)','ylim=(8,110)').replace('*.15','*.176').replace('ms=3.6)',"""ms=3.2)
   mark(x,xx,r['val']*100,f"{r['val']*100:.1f}",0,([[7,-8,7,-8,7],[8,-12,-15,8,-8],[7,-8,7,-8,-8],[11,-9,-9,12,7]] if i==0 else [[7,-8,7,-8,7],[8,-9,-14,-15,7],[7,-8,-12,6,-8],[8,-9,-9,8,7]])[j][l])""")+r'''
note(59,'Groups overlap. Counts refer to station–time observations. Vertical lines give 95% block intervals. The dotted line marks 90%.')
x=panel(15,70,154,30,'(c) Prediction intervals during congestion onset','y')
txt(169,65.8,f'METR-LA   /   {df.columns[98]}   /   {dt[0]:%d %b %Y}   /   60 min',7.1,ha='right')
'''+part('four','tt=np.arange','txt(94,113').replace("12.35,75,'First qualifying observation'","12.35,72,f'First qualifying target at 07:00  ·  {y[12]:.1f} mph'").replace('71,24','65,24')+r'''
txt(88,113,'(e) Interval performance over 36 forecasts',8.8,True)
bar=panel(108,118,26,23);bar.set(xlim=(0,46),ylim=(3.5,-.5));bar.axis('off')
for pos,label in [(119,'Width (mph)'),(142,'Y < L'),(153,'Y > U'),(165,'Covered')]:txt(pos,117,label,6.9,True,'center')
'''+part('four','for j,m in enumerate(rms)',' yy=124')+r'''
 yy=120.875+5.75*j;txt(88,yy,['BCRC','CQR','Asym. PID','Split CP'][j],7)
 width=np.maximum(0,hi-lo).mean();bar.barh(j,width,color=cols[m],height=.33);bar.text(width+1,j,f'{width:.1f}',fontsize=7,va='center')
 for pos,num in zip([142,153,165],[sum(y<lo),sum(y>hi),f'{np.mean((y>=lo)&(y<=hi)):.1%}']):txt(pos,yy,str(num),7,ha='center')
 if m==cq:
  k=np.flatnonzero(y<lo)[0];mark(x,k,y[k],f'Minimum / CQR miss  ·  {y[k]:.1f} mph',0,-12)
 mark(xx,12,lo[12],f'{lo[12]:.1f}',[-12,0,12,0][j],[-6,6,5,6][j])
'''+part('four','for ax in [x,xx]:ax.plot(tt,y','rule(94,172,141)').replace('lw=1,','lw=.8,')+r'''
rule(88,172,141)
legend(ms,149)
note(154,'Target times are local. Black shows measured speed. The band is the BCRC interval. Other curves show lower bounds. × marks a CQR miss.')
pd.DataFrame(out).to_csv(Q/'Fig4_event.csv',index=False)
save(4)
''')

draw(5,part('five','','x.text(.04').replace('canvas(167)','canvas(176)').replace('im=x.pcolormesh',"cm.set_bad('#b4b4b4');im=x.pcolormesh").replace('ticks=[10,40,70]','extend="both",ticks=[10,40,70]').replace('53.1,55.6','52.95,55.6')+r'''
assert (mat[j]<40).any(1).all()
r2=1-np.sum((pos-inter-slope*t)**2)/np.sum((pos-pos.mean())**2)
for i,(ti,mi) in enumerate(zip(t,pos)):
 mark(x,ti,mi,f'{(390+ti)//60:02}:{(390+ti)%60:02}',9 if i<6 else -11,-7 if i<6 else 6)
x.text(.035,.96,f'Theil–Sen    MP = {inter:.2f} + {slope:.4f}t\nR² = {r2:.3f}    n = {len(pos)}\n{factor*slope:.2f} km/h   [{low*factor:.2f}, {high*factor:.2f}]',transform=x.transAxes,va='top',fontsize=7)
x.text(.97,.06,'t in minutes from 06:30',transform=x.transAxes,ha='right',fontsize=6.9)
x0=bb.f.axes[0];x0.annotate('',(89,55.16),(56,53.3),arrowprops=dict(arrowstyle='->',lw=1,color='black'))
'''+part('five','x=panel(14,67','x.text(ka')+r'''
for lab,v1,v2 in [('A',ka,qa),('B',kb,qb)]:mark(x,v1,v2,f'{lab}  ({v1:.1f}, {v2:.0f})',12,9)
'''+part('five','x.text(.96',' x.add_patch(Rectangle((i-2.8')+r'''
 col=C if i<60 else R
 x.add_patch(Polygon([(i-3,28),(i-3,30),(i-2,30),(i-1,31.3),(i+1,31.3),(i+2,30),(i+3,29.7),(i+3,28)],fc='white',ec=col,lw=.65))
 for dx in [-1.9,1.9]:x.add_patch(Circle((i+dx,28),.55,color=col))
'''+part('five','for y,l,r,col','x=panel(14,121')+r'''
txt(4,116,'(e) Shock coverage on the 1-min grid (%)',8.9,True)
x=panel(23,121,63,33)
ls=[obs,ac,'CF1_RemoveShock','CF2_ReverseDir'];labs=['BCRC','Asym.\nCQR-PID','No shock','Reversed']
mat=np.array([[r[m][sh]['val']*100 for r in short.values()] for m in ls])
x.imshow(mat,aspect='auto',vmin=0,vmax=15,cmap=LinearSegmentedColormap.from_list('coverage',['#f8faf8','#8bc1bd']))
for (i,j),v0 in np.ndenumerate(mat):
 l,h=np.array(list(short.values())[j][ls[i]][sh]['ci95'])*100
 x.text(j,i-.18,f'{v0:.2f}',ha='center',va='center',fontsize=7.4,weight='bold')
 x.text(j,i+.20,f'[{l:.1f}, {h:.1f}]',ha='center',va='center',fontsize=6.5)
x.set(yticks=range(4),yticklabels=labs,xticks=range(3),xticklabels=[f'{i} min\n(n = {r[obs][sh]["n"]})' for i,r in zip([5,10,15],short.values())])
x.tick_params(length=0,labelsize=7);x.spines[:].set_visible(False)
'''+part('five','x=panel(109,121','txt(87.5,164').replace('61,31','61,33')+r'''
ins=x.inset_axes([.54,.64,.42,.33])
rates=b['trigger_diagnostics_5min'][ea]['GWNet_Std']['h12_60min']['tiers']
vs=[rates[k]['test_trigger_rate']*100 for k in ['Strict','Moderate','Sensitive']]
ins.plot(vs,[2,1,0],'D',color=R,ms=2.6);ins.set(xlim=(-.004,.06),yticks=[2,1,0],yticklabels=['S','M','Sen'],xticks=[0,.025,.05],xticklabels=['0','.025','.05'],ylim=(-.45,2.45));ins.tick_params(labelsize=6.2,pad=1,length=1.5)
ins.text(.5,.87,'East (%)',ha='center',transform=ins.transAxes,fontsize=6.5)
legkey(165,[Line2D([],[],ls='',marker='o',color=C),Line2D([],[],ls='--',color=R),Line2D([],[],ls='',marker='D',color=R),Rectangle((0,0),1,1,color='#b4b4b4')],['(b) Crossing / (f) West','(b) Front fit','(f) East','(a) Missing'])
note(170,'(b) Upstream speed and 95% slope interval. (c) The pooled secant uses two median states. (e) Darker cells indicate higher coverage.')
note(174,'(e) Persistence forecasts with 95% block intervals. (f) Graph WaveNet at 60 min. *Selected during calibration.')
save(5)
''')

draw(6,r'''
canvas(147)
layer=[C,B,'#ad562f'];rows=[]
for i,ds in enumerate([la,bay,w]):
 off=56*i
 txt(5+off,5,f'({"abc"[i]}) {[la,bay,"I-24W"][i]}',9,True)
 x=panel(4+off,10,54,48);x.axis('off');x.set(xlim=(-.55,3.25),ylim=(-19,12))
 proj=lambda a,j,h:(np.asarray(a)+.36*j,np.asarray(h)+4.9*j)
 for j in [2,1,0]:
  cost=[5,10,20][j];vs=[]
  for acc in [75,85,95]:
   z=c['roi_sweep_3x3'][ds][f'cFN{cost}_rho{acc}'];assert z['human_budget_util']==z['delta_vs_Abl4']==0
   assert abs(z['Obs_Aware_L_eng']-z['Abl5_Top5_L_eng']-z['delta_vs_Abl5'])<.00011
   vs.append(1000*z['delta_vs_Abl5']);rows.append([ds,cost,acc,*z.values()])
  for k in range(3):x.plot(*proj(k+np.zeros(2),j,[-16,0]),color=L,lw=.45,zorder=0)
  for z in [-15,-10,-5,0]:x.plot(*proj([0,2],j,z+np.zeros(2)),c=L,lw=.45,zorder=0)
  xx,yy=proj(np.arange(3),j,vs)
  x.fill_between(xx,yy,4.9*j,fc=layer[j],alpha=.15,edgecolor='none')
  x.plot(xx,yy,marker='o',ms=3,c=layer[j])
  for k in range(3):mark(x,xx[k],yy[k],f'{vs[k]:.1f}'.replace('-','−'),7 if k==0 else 0,6 if j==0 else -6)
  x.plot([xx[-1],2.87],[4.9*j]*2,c=layer[j],lw=.55);x.text(2.92,4.9*j,str(cost),va='center',fontsize=7.4,weight='bold')
 for z in [0,-5,-10,-15]:
  x.plot(*proj([0,.72],0,[z,z+9.8]),color='#aabdbf',lw=.5,zorder=0)
  x.text(-.09,z,str(z).replace('-','−'),va='center',ha='right',fontsize=7)
 x.plot([0,0,2,2.72],[0,-16,-16,-6.2],c=K,lw=.65)
 for k,lab in enumerate(['0.75','0.85','0.95']):x.text(k,-18,lab,ha='center',fontsize=7)
 x.text(1.95,11,'Miss cost',fontsize=7);x.text(-.48,2,'10³ ΔL',fontsize=7)
 txt(26+off,60,'Human accuracy',7.6,ha='center')
pd.DataFrame(rows,columns=['dataset','cost','accuracy_pct',*c['roi_sweep_3x3'][la]['cFN5_rho75']]).to_csv(Q/'gate.csv',index=False)
note(66,'ΔL = gate loss − fixed top-5% review loss. All 27 settings used 0% of cases for review and matched the no-review loss.',7.2)
rule(5,170,70)
txt(5,75,'(d) Sensor outages at a 60-minute forecast horizon',9,True)
ms=[obs,ac,ap,cq,sp]
for i,ds in enumerate([la,w]):
 off=85*i
 txt(16+off,81,['METR-LA','I-24W'][i],8,True)
 x=panel(16+off,85,67,23,grid='y');z=panel(16+off,111,67,12,grid='y')
 z.axhline(0,c=G,ls=':',lw=.65)
 xx=np.arange(4);seed={}
'''+part('panel6',' for j,m in enumerate(ms):','  x.plot(xx,aver')+r'''
  xp=xx+(j-2)*.15
  x.plot(xp,aver,color=cols[m],lw=.5,alpha=.48)
  for k in range(4):
   vals=arr[k] if k else arr[k,:1]
   x.scatter(xp[k]+np.linspace(-.045,.045,3)[:len(vals)]*(k!=0),vals,color=cols[m],s=3,lw=0,alpha=.8)
  point(x,xp,aver,m,ms=3.3)
  if m==obs:mark(x,xp[-1],aver[-1],f'{aver[-1]:.4f}',-8,-7 if i==0 else 8)
 delta=(seed[obs]-seed[ac])*1000
 for j,row in enumerate(delta):
  z.plot([j,j],[0,row.mean()],color=C,lw=.7)
  z.scatter(j+np.arange(-1,2)*.075,row,marker='|',c=K,s=13,lw=.55)
  z.plot(j,row.mean(),'o',color=C,ms=3.2);mark(z,j,row.mean(),f'{row.mean():+.2f}',13,0)
 x.set(ylabel='Net loss',xticks=[],xlim=(-.48,3.5))
 z.set(ylabel='10³ ΔL',xticks=xx,xticklabels=[0,10,20,40],xlabel='Stations removed (%)',xlim=(-.48,3.5),ylim=(-3.6,.6) if i==0 else (-.6,3.2))
 z.yaxis.set_major_locator(MaxNLocator(3,integer=True))
legkey(135,[Rectangle((0,0),1,1,fc=k) for k in layer],['Miss cost 5','Miss cost 10','Miss cost 20'])
legend(ms,140)
note(145,'(d) Symbols show means over three masks. Lower panels compare BCRC with Asym. CQR-PID. Ticks show paired differences.')
save(6)
''')

draw(7,r'''
canvas(112)
ms=[obs,ac,ap,cq,sp];rows=[]
'''+part('seven','for i,ds','txt(5,64').replace('off,12','off,6').replace('off,19,35,36','off,15,24,34').replace('69+off+l*11,22.6+j*7.2','57+off+l*12,18.4+j*6.8').replace(':.3f}',':.4f}').replace("7.1,m==obs","6.9,rr['val']==min(val(r[k],loss) for k in ms)").replace("['GWNet','DLin']","['GWNet','DLin','Δ']").replace('69+off+l*11,17','57+off+l*12,12').replace('  x.plot([v,u]',"""  txt(81+off,18.4+j*6.8,f'{u-v:+.4f}',6.8,ha='center')
  x.plot([v,u]""").replace("MaxNLocator(4)",'MaxNLocator(3)')+part('seven','for j,(key',' txt(5,y,')+r'''
 rows.append(['METR-LA' if ds==la else 'I-24W','GWNet' if gw else 'Quantile-DLinear',f'{item["val_mae_mph"]:.3f}',f'{val(r,wi):.3f}',f'{val(r,sh)*100:.2f}%',str(r['n_blocks']),'Pass' if passed else 'Fail*'])
pd.DataFrame(rows,columns=['Dataset','Backbone','Val. MAE (mph)','Width (mph)','Shock coverage','Blocks','Zero check']).to_csv(Q/'table.csv',index=False)
'''+part('seven','x=panel(28,103','txt(87.5,134').replace('103','63').replace('(d) CPU time per step (ms)','(c) CPU time per step (µs)').replace('(e) Peak','(d) Peak').replace("ms=z['ms']","ms=z['ms']*1000").replace("f'{av:.5f}' if av<.001 else f'{av:.3f}'","f'{av:.3f} / {p95:.3f}' if av<1 else f'{av:.1f} / {p95:.1f}'").replace('.00001,1.8','.01,1500').replace("point(y,max(mem),j,m)","y.plot(max(mem),j,'o',color=cols[m])")+r'''
legkey(94,[Line2D([],[],ls='',marker='o',color=K),Line2D([],[],ls='',marker='D',mfc='white',color=K),Line2D([],[],color=K),Line2D([],[],marker='|',color=R,ls='')],['(a–b) Graph WaveNet','Quantile-DLinear','95% block interval','(c) P95'])
note(99,'Δ = DLinear − GWNet. Bold entries indicate column minima. I-24W used Strict for GWNet and Moderate for DLinear.')
note(104,'(c–d) Calibration only, 325 simulated stations, 100 runs of 200 steps. CPU labels give mean / P95 of run means.')
legkey(109,[Rectangle((0,0),1,1,fc=cols[m]) for m in [obs,ac,ap,cq,sp,'CONTINA','CPTC']],[names[m] for m in [obs,ac,ap,cq,sp,'CONTINA','CPTC']])
save(7)
''')

