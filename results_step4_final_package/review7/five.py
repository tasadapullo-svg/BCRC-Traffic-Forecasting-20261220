from base import *
z=np.load(P/'results_step3_falsification/data_m1/tennessee_r3_I24_W_1min.npz',allow_pickle=True)
m=z['mileposts'];v=np.where(z['health_mask']>0,z['speed'],np.nan).astype(float);u=z['volume'].astype(float)
assert str(z['timestamps'][3270]).startswith('2023-11-15 06:30')
r=(m>=52)&(m<=72);mp=m[r];mat=v[3270:3450,r].T
j=(mp>=53.3)&(mp<=55.3);pos=mp[j];t=(mat[j]<40).argmax(axis=1)
slope,inter,low,high=theilslopes(pos,t,method='joint');factor=60*1.60934
print('wave',slope*factor,low*factor,high*factor)
pd.DataFrame({'MP':pos,'min_from_0630':t}).to_csv(Q/'Fig5_front.csv',index=False)
canvas(167)
x=panel(14,12,63,36,'(a) I-24W speeds on 15 Nov 2023')
cm=LinearSegmentedColormap.from_list('speed',[R,'#d28b61','#f3e8c8','#8ab5b6',C])
im=x.pcolormesh(np.arange(181),np.r_[mp[0]-.05,(mp[:-1]+mp[1:])/2,mp[-1]+.3],mat,cmap=cm,vmin=10,vmax=70,rasterized=True)
x.set(xticks=[0,60,120,180],xticklabels=['06:30','07:30','08:30','09:30'],yticks=[54,58,62,66,70],ylabel='Milepost',xlabel='Local time (1-min grid)')
x.add_patch(Rectangle((50,53.1),47,2.5,ec='black',fc='none',lw=.85))
x.figure.colorbar(im,cax=panel(80,12,2,36),ticks=[10,40,70]);txt(81,9,'mph',7,ha='center')
x=panel(105,12,65,36,'(b) First crossing below 40 mph','y')
xx=np.array([min(t),max(t)]);x.plot(xx,inter+slope*xx,color=R,ls='--');x.scatter(t,pos,s=17,c=C,zorder=4)
x.set(xlim=(50,97),ylim=(53.1,55.6),xticks=[50,60,70,80,90],xticklabels=['07:20','07:30','07:40','07:50','08:00'],ylabel='Milepost',xlabel='Local time • selected segment')
x.text(.04,.93,'Upstream front\n'+f'{slope*factor:.2f} km/h   (n = {len(t)})',va='top',transform=x.transAxes,fontsize=7.4)
x=panel(14,67,63,35,'(c) Pooled flow and density')
ok=(u>2)&np.isfinite(u)&(v>4)&(v<=85);q=u[ok]*60;vv=1.60934*v[ok];k=q/vv;good=(k>1)&(k<=220)&(q<=6500);q,k,vv=q[good],k[good],vv[good]
h=x.hexbin(k,q,bins='log',gridsize=55,mincnt=1,cmap=LinearSegmentedColormap.from_list('hex',['#eff4f1','#9dc6bc',C,'#092e39']),linewidths=.05,rasterized=True)
assert h.get_array().sum()==len(k)
x.figure.colorbar(h,cax=panel(80,67,2,35));txt(81,64,'Count',7,ha='center')
ia=(vv>=80)&(vv<=100);lo,hi=np.percentile(q[ia],[65,85]);ia&=(q>=lo)&(q<=hi);ib=(vv>=10)&(vv<=24)&(k>=125)
ka,kb=[np.median(k[i]) for i in [ia,ib]];qa,qb=[np.median(q[i]) for i in [ia,ib]]
x.plot([ka,kb],[qa,qb],'o--',color=R);x.set(xlim=(0,220),ylim=(0,7300),ylabel='Flow (veh/h)',xlabel='Estimated density (veh/km)')
x.text(ka+6,qa+100,'A',weight='bold');x.text(kb+5,qb,'B',weight='bold')
x.text(.96,.96,f'n = {len(k):,}\nSecant {(qb-qa)/(kb-ka):.1f} km/h',transform=x.transAxes,va='top',ha='right',fontsize=7.2)
print('AB',ka,qa,kb,qb,len(k))
x=panel(105,67,65,35,'(d) Direction of information flow');x.axis('off');x.set(xlim=(0,100),ylim=(0,50))
for y in [19,26,33]:x.plot([2,98],[y,y],color=G,ls='--' if y==26 else '-')
for i in [17,83]:
 x.plot([i,i],[31,36],color=C);x.plot(i,33,'o',color=C)
for i in [9,31,55,66,74,85,93]:
 x.add_patch(Rectangle((i-2.8,28),5.6,2.7,ec=C if i<60 else R,fc='white',lw=.75))
for y,l,r,col in [(38,5,95,C),(14,95,5,R)]:x.annotate('',(r,y),(l,y),arrowprops=dict(arrowstyle='->',color=col,lw=.9))
for xx,yy,s in [(50,44,'Westbound traffic'),(17,22,'Upstream'),(83,22,'Downstream'),(50,9,'Backward wave'),(50,1,'A downstream trigger can reduce the lower bound')]:x.text(xx,yy,s,fontsize=7.5,ha='center',va='center')
short=json.load(open('short.json'))['tennessee_1min_control']
x=panel(14,121,68,31,'(e) I-24W coverage on the 1-min grid','y')
for i,(method,label,col,marker,ls) in enumerate([(obs,'BCRC',C,'o','-'),(ac,'Asym. CQR-PID',B,'s','--'),('CF1_RemoveShock','No shock',G,'v',':'),('CF2_ReverseDir','Reversed',R,'^','-.')]):
 rr=[s[method][sh] for s in short.values()];vs=np.array([r['val'] for r in rr])*100;bounds=np.array([r['ci95'] for r in rr])*100
 xt=np.arange(3)+(i-1.5)*.068
 x.vlines(xt,bounds[:,0],bounds[:,1],color=col,lw=.65)
 x.plot(xt,vs,marker=marker,ls=ls,label=label,color=col,ms=3.6)
x.set(xticks=range(3),xticklabels=[f'{i} min\n(n = {r[obs][sh]["n"]})' for i,r in zip([5,10,15],short.values())],ylim=(-.5,23),ylabel='Shock coverage (%)')
x.legend(loc='upper right',ncol=2,fontsize=7,columnspacing=.7,handlelength=1.5)
x=panel(109,121,61,31,'(f) Test triggers on the 5-min grid','x')
for i,ds in enumerate([w,ea]):
 rr=b['trigger_diagnostics_5min'][ds]['GWNet_Std']['h12_60min'];assert rr['selected_tier_on_calib']=='Strict'
 for j,tier in enumerate(['Strict','Moderate','Sensitive']):
  y=j+i*.32;v=rr['tiers'][tier]['test_trigger_rate']*100;col=[C,R][i]
  x.plot([0,v],[y,y],color=col);x.plot(v,y,['o','D'][i],color=col,ms=3.5);x.text(v+.15,y,f'{"W" if i==0 else "E"}  {v:.2f}%',va='center',fontsize=7.1)
x.set(xticks=[0,2,4,6],ylim=(2.62,-.31),yticks=[.16,1.16,2.16],yticklabels=['Strict*','Moderate','Sensitive'],xlim=(-.13,6.5),xlabel='Trigger rate at +60 min (%)')
txt(87.5,164,'(e) Persistence forecast, 95% block intervals.    (f) W / E indicate travel direction.   *Selected on calibration data.',7.3,ha='center')
save(5)
