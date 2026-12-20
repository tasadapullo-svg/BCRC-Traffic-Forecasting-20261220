from base import *
canvas(137)
ms=[obs,ac,ap,cq,sp];txt(87.5,5,'Circles: Graph WaveNet       Open diamonds: Quantile-DLinear       Lines: 95% block bootstrap intervals',7.8,ha='center')
for i,ds in enumerate([la,w]):
 off=85*i
 txt(4+off,12,f'({"ab"[i]}) {[la,"I-24W"][i]}   •   net loss at 60 min',9.2,True)
 x=panel(28+off,19,35,36,grid='x')
 gw=md(ds);dl=e['second_backbone_dlinear'][ds]['horizons']['h12_60min']
 for j,m in enumerate(ms):
  v,u=[val(r[m],loss) for r in [gw,dl]]
  x.plot([v,u],[j-.14,j+.14],color='#bfc6c7',lw=.7)
  for l,r in enumerate([gw,dl]):
   y=j-.14+l*.28;rr=r[m][loss];x.hlines(y,*rr['ci95'],color=cols[m]);x.plot(rr['val'],y,['o','D'][l],mfc='white' if l else cols[m],mec=cols[m],ms=3.6)
   txt(69+off+l*11,22.6+j*7.2,f'{rr["val"]:.3f}',7.1,m==obs,'center')
 for l,h in enumerate(['GWNet','DLin']):txt(69+off+l*11,17,h,7,True,'center')
 x.set(yticks=range(5),yticklabels=[names[m] for m in ms],ylim=(4.5,-.5),xlim=(.85,1.5) if not i else (.3,2.5))
 x.tick_params(axis='y',length=0,labelsize=7.2,pad=2);x.xaxis.set_major_locator(MaxNLocator(4))
txt(5,64,'(c) BCRC by backbone',9,True)
for j,(xx,lab) in enumerate(zip([53,83,109,138,160],['Val. MAE (mph)','Width (mph)','Shock cov.','Test blocks','Zero check'])):txt(xx,64,lab,7.5,True,'center')
rule(5,170,67)
for j,(key,ds) in enumerate([(k,s) for s in [la,w] for k in ['GWNet_Std','QuantileDLinear']]):
 gw=key=='GWNet_Std';y=70+4.6*j;item=a['datasets'][ds][key] if gw else e['second_backbone_dlinear'][ds];r=md(ds)[obs] if gw else item['horizons']['h12_60min'][obs]
 passed=next(z['PASS_ZERO_LEAKAGE'] for z in sentinel if z['target']==ds+'_'+key)
 txt(5,y,('METR-LA' if ds==la else 'I-24W')+'   /   '+('GWNet' if gw else 'DLin'),7.5)
 for xx,label in zip([53,83,109,138,160],[f'{item["val_mae_mph"]:.3f}',f'{val(r,wi):.2f}',f'{val(r,sh)*100:.1f}%',r['n_blocks'],'Pass' if passed else 'Fail*']):txt(xx,y,label,7.5,not passed and xx==160,'center')
rule(5,170,87)
txt(87.5,90,'*I-24W DLinear exceeded the exact-zero criterion on GPU (maximum difference 7.63 × $10^{-6}$). CPU recheck: 0.',7.3,ha='center')
x=panel(28,103,58,22,'(d) CPU time per step (ms)','x');x.set_xscale('log')
y=panel(111,103,56,22,'(e) Peak traced memory (MiB)','x')
mbench=[cq,'CONTINA','CPTC',ac,obs]
for j,m in enumerate(mbench):
 z=np.load(f'bench_{m}.npz');ms=z['ms'];mem=z['mem'];av=ms.mean();p95=np.percentile(ms,95)
 x.plot([av,p95],[j,j],color=K);x.plot(p95,j,'|',c=R,ms=6);x.plot(av,j,'o',c=cols[m],ms=3.6)
 x.annotate(f'{av:.5f}' if av<.001 else f'{av:.3f}',(max(av,p95),j),xytext=(4,0),textcoords='offset points',va='center',fontsize=7)
 y.hlines(j,0,max(mem),color=cols[m]);point(y,max(mem),j,m);y.text(max(mem)+.06,j,f'{max(mem):.3f}',fontsize=7,va='center')
x.set_xlim(.00001,1.8);y.set_xlim(0,2)
for ax in [x,y]:ax.set(ylim=(4.6,-.6),yticks=range(5),yticklabels=[names[m] for m in mbench]);ax.tick_params(axis='y',length=0,pad=2,labelsize=7)
txt(87.5,134,'325 simulated stations, 100 runs of 200 steps. Dots in (d) show means. Red ticks show the 95th percentile of run means.',7.2,ha='center')
save(7)
