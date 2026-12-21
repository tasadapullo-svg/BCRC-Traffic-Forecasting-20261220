from common import *
from common import R as root
src=(H/'one.py').read_text('utf8')
s=src[:src.index('D=Path.home')]+'\n'+src[src.index('W,H=496'):src.index('for idx,(x,name')]+src[src.index('from matplotlib.patches import Arc'):src.index("fig.savefig(dest")]
z=load();mp=z['mileposts'];v=z['speed'][(z['end_local']>=np.datetime64('2023-10-16T05:20'))&(z['end_local']<np.datetime64('2023-10-16T07:20'))].T
for a,b in [('I-24W: 83 stations','I-24W: 50 sites, 49 days'),('I-24E: 77 stations','1- and 5-min grids'),('Standard or transition-weighted','12 input steps, five horizons'),('Full-LWR\\navailable?','Valid station\\npair?'),('Speed-only bypass','No physical shift'),('Thresholds set\\nat calibration','Gain selected\\non calibration'),('Triggered shift\\n(mph)','Arrival-weighted\\nshift (mph)'),('Baseline cost ratio: 10:1','Shared feedback state, cost ratio 10:1'),("'Shock intensity','Downstream data gaps'","'Rank sites by risk','Compare with cutoff'"),(r'B_t\leq 5\%','2/50 = 4'+r'\%'),(r'r_t>\theta',r'r_t\geq\theta'),('7. Empirical validation','7. Observed and simulated outcomes'),('95% block bootstrap intervals','95% bootstrap intervals'),('15 Nov 2023, 1 min, 55 stations','16 Oct 2023, 1 min, 50 sites'),('np.arange(181)','np.arange(121)'),("[0,60,120,180],['06:30','07:30','08:30','09:30']","[0,40,80,120],['05:20','06:00','06:40','07:20']"),('[52,62,72]','[53,61,70]'),('1.2 Speed-only','1.2 Speed-only archives'),('1.1 Full-LWR','1.1 Full observations')]:s=s.replace(a,b)
s=s.replace("1.2 Speed-only archives','","1.2 Speed-only archives','").replace('1.2 Speed-only archives\',9','1.2 Speed-only\',9').replace('Speed and graph adjacency','Historical speed and graph')
s=s[:s.index('t(265,39')]+r"""t(265,38,r'$k=q/\max(v,5),\quad w=\Delta q/\Delta k$',8.1)
t(265,50,r'$\Delta k>2,\quad w<0,\quad\Delta o>0$',8.2)
t(265,65,r'$\tau=60d/\mathrm{clip}(-w,8,25)$',8.2)
t(265,77,'Speed control: 15 km/h',7.4,T,True)
"""+s[s.index('ar([(247,108)'):]
s=s.replace("t(247,187,r'$L_t=\\max(0,\\hat{q}_{0.05,t}-\\Delta_{L,t}-f_t)$'","t(247,187,r'$L_t=\\max(0,L_{0,t}-f_t)$'").replace("t(247,203,r'$U_t=\\min(85,\\hat{q}_{0.95,t}+\\Delta_{U,t})$'","t(247,203,r'$U_t=U_{0,t},\\quad 0\\leq L_t\\leq U_t\\leq85$'")
s=s.replace("hd(12,40,'1.1 Full observations',9)","hd(12,40,'1.1 Full observations',8.7)")
exec(s)
mpl.rcParams['pdf.fonttype']=42
hd(196,345,'7.2 Onset coverage',8.3);t(196,355,'I-24W, gain 1 vs. no shift, +5 min',7.5,G,False,'left',True)
hd(348,345,'7.3 CTM loss difference',8.2);t(348,355,'Physical minus control, +5 min',7.5,G,False,'left',True)
df=read('groups').query('group==3').set_index('method');r=rd('ctm').set_index('method').loc['Full']
for j,(st,wd,xlim,ticks,title) in enumerate([(243,89,(39,101),[40,60,80,100],'Coverage (%)'),(393,90,(-.24,.03),[-.2,-.1,0],'Loss difference')]):
 p=axes(st,365,wd,45);p.set(xlim=xlim,ylim=(0,3),yticks=[],xticks=ticks);p.spines[['top','right']].set_visible(False)
 if j:p.axvline(0,color=B,lw=.75,ls=':')
 for i,m in enumerate(['Base','Speed'] if j else ['Base','Speed','Full']):
  yy=[2.15,.85][i] if j else 2.5-i
  col=[G,'#79566b',T][i]
  val,lo,hi=[r['d'+m],r['lo'+m],r['hi'+m]] if j else df.loc[m,['cov','lo','hi']]
  t(st-3,410-15*yy,lab[m],7.35,K,m=='Full','right')
  p.plot([lo,hi],[yy,yy],color=col,marker='|',ms=4)
  p.plot(val,yy,'o',c=col,ms=3.7)
  p.text((hi+.012 if i==0 else lo-.012) if j else hi+3,yy,f'{val:.4f}' if j else f'{val:.2f}',ha='right' if j and i else 'left',va='center',fontsize=7.35,color=col,weight='bold')
 t(st+wd/2,427,title,7.5)
fig.savefig(V/'Fig1.pdf');fig.savefig(F/'Fig1.png',dpi=600)


