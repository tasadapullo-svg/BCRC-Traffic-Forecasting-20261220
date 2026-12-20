from base import *
canvas(160)
ms=[obs,ac,cq,ap,sp]
legend(ms,5)
allm=methods+['ACI_Delayed','Asymmetric_CQR'];names.update(ACI_Delayed='Delayed ACI',Asymmetric_CQR='Asym. CQR')
for m,col,sym in zip(allm[-2:],['#666184','#755e48'],['h','p']):cols[m]=col;mk[m]=sym
for i,ds in enumerate([la,bay]):
 data=md(ds);off=i*85
 x=panel(15+off,18,69,30,f'({"ab"[i]}) {ds}   •   60 min','y')
 for m in reversed(allm):
  r=data[m];mx=val(r,wi);my=val(r,sh)*100
  x.hlines(my,*r[wi]['ci95'],color=cols[m],lw=.7);x.vlines(mx,*np.multiply(r[sh]['ci95'],100),color=cols[m],lw=.7)
  point(x,mx,my,m,ms=5.2 if m==ac else 3 if m==obs else 3.8)
 x.set(ylim=(8,96),yticks=[20,40,60,80],xlabel='Mean interval width (mph)',ylabel='Shock coverage (%)',xlim=(12,36) if i==0 else (6,22))
 ins=x.inset_axes([.58,.06,.39,.32]);ins.spines[['top','right']].set_visible(True)
 for j,m in enumerate([obs,ac]):
  xx=val(data[m],wi);point(ins,xx,j,m,ms=3.1)
  ins.text(.95,.25+.5*j,f'{xx:.3f}',ha='right',va='center',transform=ins.transAxes,fontsize=7)
 ins.set(xlim=(val(data[obs],wi)-.024,val(data[ac],wi)+.135),ylim=(-.5,1.5),xticks=[],yticks=[])
 ins.set_title('Width detail (mph)',fontsize=7.2,pad=2)
 x=panel(15+off,66,69,26,f'({"cd"[i]}) {ds}   •   horizon response','y')
 for n,m in enumerate(ms):
  rr=[md(ds,h)[m][loss] for h in [3,6,12]];y=[r['val'] for r in rr];lo,hi=np.array([r['ci95'] for r in rr]).T
  xt=np.array([15,30,60]);x.plot(xt,y,color=cols[m],ls=['-','--',':','-.','--'][n],marker=mk[m],mfc='white' if m==ac else cols[m],ms=5 if m==ac else 3.3,zorder=5 if m==obs else 3)
  if m in (obs,ap):x.fill_between(xt,lo,hi,color=cols[m],alpha=.10,lw=0)
 x.set(xlim=(11,64),xticks=xt,xlabel='Forecast horizon (min)',ylabel='Net loss')
 txt(4+off,106,f'({"ef"[i]}) {ds}   •   net loss at 60 min',9.2,True)
 x=panel(28+off,114,29,33,grid='x')
 x.axvline(val(data[obs],loss),ls=':',color=C)
 stats=rec(ds)['stats_ObsAware_vs_baselines_L_eng_net']
 for j,m in enumerate(allm):
  err(x,data[m],loss,j,m)
  for xx,label in zip([63,73,82],[f'{val(data[m],loss):.4f}',f'{stats[m]["p_holm"]:.3f}' if m!=obs else 'Ref.',f'{stats[m]["cliffs_delta"]:.2f}' if m!=obs else '—']):
   txt(xx+off,115.5+3*j,label,7,m==obs,'center')
 x.set(ylim=(10.5,-.5),yticks=range(11),yticklabels=[names[m] for m in allm]);x.tick_params(axis='y',length=0,labelsize=7,pad=2)
 x.xaxis.set_major_locator(MaxNLocator(3))
 for xx,label in zip([63,73,82],['Loss','Holm p','δ']):txt(xx+off,111,label,7,True,'center')
 rule(4+off,85+off,113)
txt(87.5,156.7,'Symbols follow (e–f). 95% block intervals on both axes in (a–b), for BCRC and Asym. PID in (c–d), and all methods in (e–f).',7.1,ha='center')
save(3)
