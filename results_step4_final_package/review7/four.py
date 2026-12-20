from base import *
canvas(151)
ms=[obs,ac,cq,ap,sp];legend(ms,5)
for i,ds in enumerate([la,bay]):
 x=panel(15+85*i,18,69,32,f'({"ab"[i]}) {ds}   •   coverage at 60 min','y')
 x.axhline(90,ls=':',color=K);lbl=[]
 for j,(k,name) in enumerate(zip(['free_flow_cov','expost_transition_cov','exante_highrisk_cov',sh],['Free flow','Transition','High risk','Shock onset'])):
  lbl.append(f'{name}\n{md(ds)[obs][k]["n"]:,}')
  for l,m in enumerate(ms):
   r=md(ds)[m][k];xx=j+(l-2)*.15
   x.vlines(xx,*np.multiply(r['ci95'],100),color=cols[m],lw=.9);point(x,xx,r['val']*100,m,ms=3.6)
 x.set(xticks=range(4),xticklabels=lbl,ylim=(10,102),yticks=[20,40,60,80,90,100],ylabel='Coverage (%)')
 x.tick_params(axis='x',length=0,labelsize=7)
df=pd.read_csv(P/'data_external/METR_LA_PEMS_BAY/METR-LA.csv',index_col=0)
z=np.load('raw_METR-LA_12_Obs_Aware_BCRC.npz')
v=z['c'][:,98];y=z['y'][:,98];mask=z['m'][:,98]>0
shock=(v>55)&(y<45)&(v-y>=15)&mask
i=next(i for i in np.where(shock)[0] if i>=12 and mask[i-12:i+24].all() and not shock[i-12:i].any())
ix=slice(i-12,i+24);y=y[ix];T=z['t'][ix]+12;dt=pd.to_datetime(df.index[T]);assert np.allclose(df.iloc[T,98],y)
x=panel(15,70,154,29,f'(c) METR-LA   •   sensor {df.columns[98]}   •   {dt[0]:%d %b %Y}   •   rolling 60-min forecasts','y')
tt=np.arange(36);rms=[obs,cq,ap,sp];out={'time':dt,'current':v[ix],'target':y,'shock':shock[ix]}
x.axvspan(8,20,color='#f6f1e6');x.axvline(12,ls=':',color=R)
x.text(12.35,75,'First qualifying observation',fontsize=7.3)
x.axhline(45,ls=':',color=G);x.text(34.8,46,'45 mph',ha='right',fontsize=7)
xx=panel(15,117,71,24,'(d) Lower bounds near onset','y')
txt(94,113,'(e) Same 36 observations',9.2,True)
for j,(pos,label) in enumerate(zip([94,131,146,163],['Method','Width','Y < L','Covered'])):txt(pos,119,label,7.3,True,'left' if not j else 'center')
rule(94,172,121)
for j,m in enumerate(rms):
 r=np.load(f'raw_METR-LA_12_{m}.npz');lo=r['l'][ix,98];hi=r['u'][ix,98];out[m+'_L']=lo;out[m+'_U']=hi
 if not j:x.fill_between(tt,lo,hi,color=C,alpha=.12,lw=0);x.plot(tt,hi,color=C)
 for ax in [x,xx]:ax.plot(tt,lo,color=cols[m],ls=['-',':','-.','--'][j])
 if m==cq:x.scatter(tt[y<lo],y[y<lo],c=R,marker='x',lw=.9,s=19,zorder=8)
 yy=124+4.6*j;txt(94,yy,names[m],7.1,j==0)
 for pos,num in zip([131,146,163],[f'{np.maximum(0,hi-lo).mean():.1f}',str(sum(y<lo)),f'{sum((y>=lo)&(y<=hi))}/36']):txt(pos,yy,num,7.4,j==0,'center')
for ax in [x,xx]:ax.plot(tt,y,c='black',lw=1,zorder=6);ax.set(ylabel='Speed (mph)')
x.set(xlim=(0,35),ylim=(0,81),xticks=tt[::4],xticklabels=dt[::4].strftime('%H:%M'))
xx.set(xlim=(8,20),ylim=(0,65),xticks=tt[8:21:3],xticklabels=dt[8:21:3].strftime('%H:%M'));xx.axvline(12,ls=':',color=R)
rule(94,172,141)
txt(94,144,'Width in mph.  Y < L counts lower misses.',7)
txt(87.5,62,'Counts are station–time observations. Groups can overlap. Whiskers show 95% block intervals. Dotted line at 90%.',7.3,ha='center')
txt(87.5,149,'Black: observed speed.   Teal band: BCRC.   Upper teal edge: upper bound. Other lines: lower bounds.   Red crosses: CQR lower misses.',7.0,ha='center')
pd.DataFrame(out).to_csv(Q/'Fig4_event.csv',index=False)
save(4)
