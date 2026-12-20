from base import *
canvas(144)
cmap=LinearSegmentedColormap.from_list('gate',['#78afb0','#c0dada','#faf9f3'])
for i,ds in enumerate([la,bay,w]):
 x=panel(13+i*51,11,43,32,f'({"abc"[i]}) {[la,bay,"I-24W"][i]}')
 r=c['roi_sweep_3x3'][ds];mat=np.array([[r[f'cFN{j}_rho{k}']['delta_vs_Abl5']*1000 for k in (75,85,95)] for j in [5,10,20]])
 im=x.imshow(mat,aspect='auto',cmap=cmap,vmin=-15,vmax=0)
 for (j,k),t in np.ndenumerate(mat):x.text(k,j,f'{t:.1f}'.replace('-','−'),ha='center',va='center',fontsize=8.2)
 x.set(xticks=[0,1,2],xticklabels=['0.75','0.85','0.95'],yticks=[0,1,2],yticklabels=['5','10','20'],xlabel='Human accuracy')
 if i==0:x.set_ylabel('Miss cost')
 x.tick_params(length=0);x.spines[:].set_visible(False)
x.figure.colorbar(im,cax=panel(161,11,2,32),ticks=[-15,-10,-5,0]);txt(164,7,'10³ ΔL',7.5,True,'center')
txt(87.5,57,'Loss difference from unconditional top-5% review. Negative values favor the calibrated gate.',7.7,ha='center')
rule(5,170,61);txt(5,65,'(d) Review decisions across 27 settings',9,True)
for i,(label,value) in enumerate([('Budget cap','5%'),('Review use','0%'),('ΔL vs. no review','0.0000')]):
 txt(90+i*30,65,label,7.5,True,'center');txt(90+i*30,70,value,8,False,'center')
txt(5,70,'Three miss costs × three accuracies × three datasets',7.4);rule(5,170,74)
ms=[obs,ac,ap,cq,sp];legend(ms,80)
for i,ds in enumerate([la,w]):
 x=panel(15+i*85,92,68,25,f'({"ef"[i]}) {[la,"I-24W"][i]}   •   outage stress','y')
 z=panel(15+i*85,121,68,10,grid='y')
 z.axhline(0,c=G,ls=':',lw=.65)
 xx=np.array([0,10,20,40]);seed={}
 for j,m in enumerate(ms):
  arr=np.array([[v[loss] for v in json.load(open(f'seed_{ds}_12_{r}.json'))[m]] for r in [0.,.1,.2,.4]])
  seed[m]=arr;aver=arr.mean(axis=1);sd=arr.std(axis=1)
  x.plot(xx,aver,color=cols[m],ls=['-','--','-.',':','--'][j],marker=mk[m],mfc='white' if m==ac else cols[m],ms=3.7)
  x.fill_between(xx,aver-sd,aver+sd,color=cols[m],alpha=.10,lw=0)
  x.scatter(np.repeat(xx[1:],3),arr[1:].ravel(),s=6,color=cols[m],marker='.',zorder=5)
 delta=(seed[obs]-seed[ac])*1000
 z.plot(xx,delta.mean(1),color=C,marker='o',ms=3)
 z.scatter(np.repeat(xx,3),delta.ravel(),marker='|',s=15,color=K,lw=.6)
 z.set_ylim(min(-.5,delta.min()-.5),max(.5,delta.max()+.5));z.yaxis.set_major_locator(MaxNLocator(3,integer=True))
 x.set(ylabel='Net loss',xticks=xx,xticklabels=[],xlim=(-2,42))
 z.set(ylabel='10³ ΔL',xticks=xx,xlabel='Stations removed (%)',xlim=(-2,42))
txt(87.5,142,'Means ± 1 SD over three masks. Lower strips show BCRC minus Asym. CQR-PID for the same dropout masks.',7.3,ha='center')
save(6)
