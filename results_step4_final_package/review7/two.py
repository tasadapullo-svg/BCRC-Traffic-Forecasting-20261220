from base import *
s=pd.read_csv('summary.csv');v=pd.read_csv('stations.csv');g=pd.read_csv('kde.csv')
canvas(132)
labels=[la,bay,'I-24W (5 min)','I-24W (1 min)','I-24E (5 min)']
x=panel(15,11,64,44,'(a) Pooled future speeds','y')
y=panel(101,11,70,44,'(b) I-24W station densities')
for ax in [x,y]:
 ax.axvspan(30,45,color='#ece9dd',zorder=-2);ax.set(xlim=(0,85),xticks=[0,15,30,45,60,75],xlabel='Speed at +60 min (mph)')
for i,col,ls in [(2,R,'-'),(0,C,'--'),(1,B,'-.')]:x.plot(g.x,g[str(i)],color=col,ls=ls,label=labels[i])
x.set(ylabel='Density (1/mph)',ylim=(0,.062));x.legend(loc='upper left',ncol=2,columnspacing=.65,fontsize=7);x.text(37.5,.048,'30–45',ha='center',fontsize=7)
for idx,mp in enumerate([63.6,56.3,53.6,47.0]):
 b0=3-idx;h=g[str(mp)]*15
 y.fill_between(g.x,b0,b0+h,color=C,alpha=.12);y.plot(g.x,h+b0,color=C)
 y.text(2,b0+.68,f'n = {int(v[(v.id==2)&(v.mp==mp)].n.iloc[0])}',fontsize=7)
y.set(yticks=range(4),yticklabels=['MP 47.0','MP 53.6','MP 56.3','MP 63.6'],ylim=(0,4.1));y.tick_params(axis='y',length=0)
txt(4,72,'(c) Station and pooled valley-to-peak ratios',9.1,True)
txt(94,72,'(d) Rejection of unimodality',9.1,True)
x=panel(22,83,60,32,grid='x');y=panel(112,83,35,32,grid='x')
x.axvline(1,c=R,ls=':',lw=.8)
sens=pd.read_csv(Q/'Fig2_sensitivity.csv')
for i,r in s.iterrows():
 group=sens.iloc[4*i:4*i+4].VPR
 x.plot([group.min(),group.max()],[i+.30,i+.30],color=B,lw=.8,marker='|',ms=3.5)
 for ax,l,h in [(x,r['median'],r.pooled),(y,r.p01/r.tested*100,r.p05/r.tested*100)]:
  ax.plot([l,h],[i,i],color=G);ax.plot(l,i,'o',mec=C,mfc='white',ms=5);ax.plot(h,i,'D',color=R,ms=3.5)
 x.text(r.pooled+.06,i,f'{r.pooled:.3f}',va='center',fontsize=7.2)
 txt(151,86.2+i*6.4,f'{int(r.p01)} / {int(r.p05)}',7.2,ha='center');txt(166,86.2+i*6.4,str(int(r.tested)),7.2,ha='center')
for ax in [x,y]:
 ax.set(yticks=range(5),yticklabels=labels,ylim=(4.5,-.5));ax.tick_params(axis='y',length=0,labelsize=7)
x.set(xlim=(-.06,1.92),xlabel='Valley-to-peak ratio',xticks=[0,.5,1,1.5]);y.set(xlim=(36,84),xticks=[40,50,60,70,80],xlabel='Tested stations (%)')
for ax,ll in [(x,['Station median','Pooled']),(y,['p < 0.01','p < 0.05'])]:
 ax.legend([ax.lines[-2],ax.lines[-1]],ll,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),borderaxespad=0,handletextpad=.1,columnspacing=.7)
txt(151,79,'0.01 / 0.05',7,True,'center');txt(166,79,'Tested',7,True,'center')
txt(87.5,129,'VPR uses 2.5 mph bins. Blue bars span four bin widths (1–5 mph). Dip tests use nominal p values and 2,000 resamples.',7.4,ha='center')
save(2)
