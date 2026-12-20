from m5 import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages


P=R/'paper/SCI_M6';P.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.right':False,'axes.spines.top':False,'xtick.direction':'in','ytick.direction':'in','mathtext.fontset':'stix','legend.frameon':False,'pdf.fonttype':42,'lines.linewidth':1.25,'lines.markersize':4,'axes.labelsize':8.5})
T,B,A,G,K='#11616d','#455981','#ae3924','#a26a1b','#65767b'
names=['Base','Speed','Full','Forced']
styles=dict(zip(names,[(K,'v','--'),(B,'s','-.'),(T,'o','-'),(A,'^',':')]))
def read(n):return pd.read_csv(D/(n+'.csv'))
real,ctm,force,rev,cpu=map(read,['real','ctm','forced','review','cpu'])
gw=real.query("net=='GW'")
main=gw.query('g==1 and h==5').set_index('method').loc[names]
z=data(1);a=dict(np.load(C/'GW1h5.npz'))
ev=pd.read_csv(R/'results_m5_1/events.csv')
cr=pd.read_csv(R/'results_m5_1/crossings.csv').query('event_id==69 and in_chain')
def panels(n,h=5.1):
    f,ax=plt.subplots(n,2,figsize=(6.89,h))
    f.subplots_adjust(left=.092,right=.975,top=.925,bottom=.16,wspace=.32,hspace=.53)
    for b in ax.flat:b.set_axisbelow(True);b.grid(axis='y',ls=':',color='#dae3e4',lw=.65)
    return f,ax.flatten()
def save(i,note):
    f=plt.gcf()
    f.text(.5,.016,note,ha='center',va='bottom',fontsize=7.4)
    f.savefig(P/f'Fig{i}.pdf')
    f.savefig(P/f'Fig{i}.png',dpi=600)
    plt.close(f)
def line(b,x,y,m):
    c,s,ls=styles[m];b.plot(x,y,ls,marker=s,c=c,mfc='white' if m=='Speed' else c,label=m)
def legend(f,b,y=.068):f.legend(*b.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,y),ncol=5)
def titles(ax,labels):
    for b,j,h in zip(ax,'abcdef',labels):b.set_title(f'({j}) {h}',pad=6)
def forest(b,d,names):
    for i,m in enumerate(names):
        r=d.set_index('method').loc[m];c=styles.get(m,(G,))[0]
        b.plot([r.loBase,r.hiBase],[i,i],c=c,marker='|')
        b.scatter(r.dBase,i,color=c,s=18,zorder=3)
    b.axvline(0,c=K,ls=':',lw=.8);b.set_yticks(range(len(names)),names);b.invert_yaxis();b.set_xlabel('Loss difference from Base')
def fig1():
    f=plt.figure(figsize=(6.89,5.65));b=f.add_axes([0,0,1,1]);b.axis('off');b.set(xlim=(0,100),ylim=(0,100))
    def box(x,y,w,h,title,txt,c=K):
        b.add_patch(Rectangle((x,y),w,h,fill=False,ec=c,lw=.95))
        b.text(x+1.3,y+h-1.6,title,va='top',fontsize=9.1,weight='bold',color=A if c==A else 'black')
        b.text(x+1.3,y+h-6,txt,va='top',linespacing=1.32,fontsize=8.1)
    def arr(x,y,u,v):b.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.15,shrinkA=0,shrinkB=0))
    for x,w,h in [(2,27,'1. Observations'),(32,37,'2. Downstream information'),(72,26,'3. Decisions')]:
        b.plot([x,x+w],[98,98],c=A if x==32 else 'k')
        b.text(x,94,h,weight='bold',fontsize=10.6,color=A if x==32 else 'black')
    box(2,71,27,20,'1.1  I-24 westbound','50 sites over 49 days\nSpeed, flow, occupancy\nMileposts and report masks\n1- and 5-min grids')
    box(2,48,27,19,'1.2  Frozen forecasts','Graph WaveNet or DLinear\n12 past steps, five horizons\n'+r'$\hat q_{.05},\ \hat q_{.50},\ \hat q_{.95}$')
    box(32,71,37,20,'2.1  Signed wave speed',r'$k=q/\max(v,5),\quad w=\Delta q/\Delta k$'+'\n'+r'$w<0,\quad \Delta k>2,\quad \Delta o>0$'+'\n'+r'$\tau=60d/\mathrm{clip}(-w,8,25)$'+'\nIncomplete pair → no physical shift',A)
    box(32,48,37,19,'2.2  Lower-bound correction','Weight the gap by arrival time.\nSelect gain on calibration data.\n'+r'$L=\max(0,L_0-f),\quad 0\leq f\leq24$'+'\nUpper bound unchanged',A)
    box(2,26,27,18,'1.3  Delayed feedback','Asymmetric CQR-PID\n'+r'$\alpha_L=.10/11,\ \alpha_U=1/11$'+'\nShared state for all arms')
    box(32,26,37,18,'2.3  Paired comparisons','Base     No correction\nSpeed   Speed gap at 15 km/h\nFull       Signed wave and occupancy')
    box(72,71,26,20,'3.1  Interval','Speed limits for clipping\n0 to 85 mph\n\nQueue alert if L < 45 mph')
    box(72,48,26,19,'3.2  Offline review','Rank by forecast risk.\nRequire ROI ≥ 1.25.\nReview at most two sites\nper issue time.')
    box(72,26,26,18,'3.3  Evaluation','All observed targets\nLoss and onset coverage\nPaired resampling')
    for ar in [(29,81,32,81),(15,71,15,67),(15,48,15,44),(50,71,50,67),(50,48,50,44),(69,35,72,35),(85,71,85,67),(85,48,85,44)]:arr(*ar)
    b.plot([29,30.5,30.5],[35,35,57],color=T);arr(30.5,57,32,57)
    b.plot([69,70.5,70.5],[57,57,81],color=T);arr(70.5,81,72,81)
    b.plot([2,98],[23,23],c=T);b.text(2,19,'4. Primary comparison at five minutes',weight='bold',fontsize=10.6)
    for x,df,title in [(2,main,'I-24W  ·  Graph WaveNet'),(51,ctm.set_index('method'),'Cell transmission model  ·  Persistence')]:
        b.text(x,15,title,weight='bold',fontsize=9)
        for i,m in enumerate(names[:3]):
            y=12-3*i;b.text(x,y,m,va='center');b.plot([x+8,x+8+19*df.loc[m,'loss']],[y,y],lw=3,c=styles[m][0]);b.text(x+36,y,f"{df.loc[m,'loss']:.5f}",va='center')
    save(1,'Bars show mean loss on the 1-min grid. Lower values are better. Review is evaluated separately.')
def fig2():
    f,ax=panels(2,5.3);b,c,d,e=ax
    titles(ax,['Pooled speeds at +60 min','I-24W station densities at +60 min','Station and pooled VPR','Rejection of unimodality'])
    old=R/'paper/audit';k=pd.read_csv(old/'kde.csv');s=pd.read_csv(old/'summary.csv');v=pd.read_csv(old/'stations.csv')
    for i,(col,n,ls) in enumerate([(T,'METR-LA','--'),(B,'PEMS-BAY','-.'),(A,'I-24W (5 min)','-')]):b.plot(k.x,k[str(i)],ls,c=col,label=n)
    b.set_ylabel('Density (1/mph)');b.legend(fontsize=7,loc='upper left',handlelength=1.6)
    for i,mp in enumerate(['47.0','53.6','56.3','63.6']):
        y=k[mp]/k[mp].max()*.78;c.fill_between(k.x,i,i+y,color=T,alpha=.14);c.plot(k.x,i+y,c=T)
    c.set_yticks(range(4),['MP '+x for x in ['47.0','53.6','56.3','63.6']])
    for p in [b,c]:p.axvspan(30,45,color='#ece7d9',zorder=-1);p.set(xlabel='Speed (mph)',xlim=(0,85))
    for i,r in s.iterrows():
        y=v.loc[v.id==i,'vpr'].dropna().values
        d.scatter(np.arcsinh(y*10),np.random.default_rng(i).uniform(i+.08,i+.32,len(y)),s=2,color=T,alpha=.4)
        q=np.arcsinh(np.quantile(y,[.25,.5,.75])*10)
        d.plot(q[[0,2]],[i,i],lw=2.6,c='k');d.plot(q[1],i,'o',mfc='w',mec='k');d.plot(np.arcsinh(r.pooled*10),i,'D',color=A)
        x=np.array([r.p01,r.p05])*100/r.tested
        e.plot(x,[i-.09,i+.09],color=K);e.plot(x[0],i-.09,'o',mfc='w',mec=T);e.plot(x[1],i+.09,'D',c=A)
        for j,xx in enumerate(x):e.text(xx+(-2 if not j else 2),i-.09+j*.18,f'{xx:.1f}',ha='left' if j else 'right',va='center',fontsize=7)
    d.axvline(np.arcsinh(10),ls=':',c=A);ticks=[0,.1,.2,.5,1,2,4,7];d.set_xticks(np.arcsinh(np.array(ticks)*10),ticks)
    d.set_yticks(range(5),['LA','BAY','W5','W1','E5']);d.set_xlabel('Valley-to-peak ratio (asinh scale)')
    e.set(yticks=range(5),yticklabels=[],xlim=(37,89),xlabel='Tested stations (%)')
    for p in [d,e]:p.set_ylim(4.55,-.55)
    save(2,'Historical samples only. Current speed 25–55 mph. W5, W1 and E5 denote I-24 direction and grid in minutes.\n(c) Dots show sites, circles the median, bars the IQR and diamonds the pooled ratio. (d) Circles p < .01, diamonds p < .05.')
def fig3():
    f,ax=panels(3,6.8);f.subplots_adjust(top=.91,hspace=.65,bottom=.14)
    titles(ax,['Width and onset coverage','Width and onset coverage','Loss by horizon','Loss by horizon','Paired loss at +5 min','Paired loss at +5 min'])
    for i,g in enumerate([1,5]):
        df=gw[gw.g==g]
        for m in names:
            r=df[df.method==m];line(ax[i],r.width,r.onset_cov*100,m);line(ax[i+2],r.h,r.loss,m)
        ax[i].set(xlabel='Mean width (mph)',ylabel='Onset coverage (%)');ax[i+2].set(xlabel='Horizon (min)',ylabel='Mean loss',xticks=H)
        forest(ax[i+4],df[df.h==5],names[1:])
    f.text(.28,.971,'1-min grid',ha='center',weight='bold',fontsize=11);f.text(.75,.971,'5-min grid',ha='center',weight='bold',fontsize=11)
    legend(f,ax[0],.047)
    save(3,'I-24W, Graph WaveNet. Lines connect increasing horizons. Coincident estimates overlap.\nForced uses gain 1. Bars show 95% paired day-bootstrap intervals. Zero indicates equality with Base.')
def fig4():
    f,ax=panels(2,5.55);f.subplots_adjust(bottom=.19);b,c,d,e=ax
    titles(ax,['Coverage by traffic state','Five-minute forecasts at MP 63.6','Lower bounds near onset','Fixed-gain loss differences'])
    y,v=a['y'],a['v'];masks=[np.isfinite(y),v>55,(v>=25)&(v<=55),(v>55)&(y<45)&(v-y>=15)]
    rows=[]
    for i,m in enumerate(names):
        vals=[]
        for j,mask in enumerate(masks):
            valid=mask&np.isfinite(y);hits=valid&(a[m]<=y)&(a['u']>=y)
            vals.append(100*hits.sum()/valid.sum());rows.append([m,j,valid.sum(),hits.sum()])
        col,mark,_=styles[m];b.plot(np.arange(4)+(i-1.5)*.15,vals,mark,c=col,label=m)
    pd.DataFrame(rows,columns=['method','group','n','covered']).to_csv(D/'groups.csv',index=False)
    b.axhline(90,ls=':',color='k');b.set_xticks(range(4),['All','>55','25–55','Onset']);b.set(ylabel='Coverage (%)',xlabel='Current speed (mph) or onset',ylim=(48,99))
    j=np.argmin(abs(z['mileposts']-63.6))
    x=(z['end_local'][a['t']+5]-np.datetime64('2023-10-16T05:58'))/np.timedelta64(1,'m')
    for p,w in [(c,30),(d,12)]:
        ix=abs(x)<=w;xx=x[ix]
        if p==c:p.fill_between(xx,a['Full'][ix,j],a['u'][ix,j],color=T,alpha=.15);p.plot(xx,a['u'][ix,j],color=T)
        p.plot(xx,a['Full'][ix,j],c=T);p.plot(xx,a['Forced'][ix,j],'--',c=A);p.plot(xx,y[ix,j],c='k')
        p.axvline(0,ls=':',color=K);p.set(xlabel='Minutes from 05:58 local time',ylabel='Speed (mph)',xlim=(-w,w))
    forest(e,force,['Full','Speed','Fixed','Reverse','Shuffle','Roll'])
    legend(f,b,.062)
    save(4,'I-24W, 16 Oct 2023 in (b–c). Black shows observed speed, teal the selected interval and red the forced lower bound.\n(d) All active arms use gain 1. Horizontal bars show 95% paired day-bootstrap intervals.')
def fig5():
    f,ax=panels(3,6.95);f.subplots_adjust(hspace=.67,bottom=.123)
    titles(ax,['I-24W on 16 Oct 2023','First passage below 40 mph','Simulated speed, seed 30','Arrival errors by scenario','Onset coverage','CTM loss relative to Base'])
    b,c,d,e,j,k=ax
    cm=mpl.colors.LinearSegmentedColormap.from_list('traffic',[A,'#faf0d7',T]);cm.set_bad('#bbb')
    ix=(z['end_local']>=np.datetime64('2023-10-16T05:20'))&(z['end_local']<np.datetime64('2023-10-16T07:20'))
    im=b.pcolormesh(np.arange(ix.sum()),z['mileposts'],z['speed'][ix].T,cmap=cm,vmin=10,vmax=70,shading='nearest',rasterized=True)
    b.plot(cr.relative_min+34,cr.mp,'wo',mec='k',ms=3)
    b.set(xlabel='Minutes from 05:20',ylabel='Milepost')
    c.plot(cr.relative_min,cr.mp,'o',c=T);c.set(xlabel='Minutes from 05:54',ylabel='Milepost')
    for r in cr.itertuples():c.annotate(r.first_low[-5:],(r.relative_min,r.mp),xytext=(-5 if r.mp==64.3 else 5 if r.mp==64.5 else 0,5),textcoords='offset points',ha='center',fontsize=7)
    c.margins(x=.18,y=.22)
    v=np.load(C/'ctm.npz')['true']
    d.imshow(v.T,origin='lower',aspect='auto',cmap=cm,vmin=10,vmax=70,extent=(0,120,0,25))
    d.set(xlabel='Simulation time (min)',ylabel='Upstream distance (km)')
    for m in [b,d]:f.colorbar(im,ax=m,pad=.02,ticks=[10,40,70],aspect=17)
    ar=read('arrival');err=ar.arrival-ar.start
    r=ar.assign(Physical=abs(ar.estimated-err),Constant=abs(ar.fixed-err)).groupby('seed')[['Physical','Constant']].mean()
    r.to_csv(D/'errors.csv')
    for i,col in enumerate(r):
        e.plot(np.sort(r[col]),np.arange(1,len(r)+1)/len(r),color=[T,B][i],ls=['-','--'][i],label=['Signed wave','15 km/h'][i])
    e.legend(loc='lower right',fontsize=7);e.set(xlabel='Mean absolute error (min)',ylabel='Scenario fraction')
    for i,df in enumerate([main,ctm.set_index('method')]):
        for p,m in enumerate(names):
            val=df.loc[m,'onset_cov']*100
            j.plot(i+(p-1.5)*.19,val,styles[m][1],color=styles[m][0],label=m if not i else None)
    j.set_xticks([0,1],['I-24W','CTM']);j.set(ylabel='Onset coverage (%)',ylim=(0,105),xlim=(-.5,1.5))
    forest(k,ctm,['Full','Speed','Fixed','Reverse','Shuffle','Roll'])
    legend(f,j,.044)
    save(5,'Heatmaps show 10–70 mph. Grey indicates missing values. (d) Eligible crossings below 45 mph in 35 of 60 scenarios.\n(e–f) Five-minute forecasts. CTM uses persistence. Intervals resample whole scenarios.')
out=read('outages').groupby(['seed','rate','method'],as_index=False).sum(numeric_only=True)
out['mean_loss']=out.loss/out.n
def fig6():
    f,ax=panels(2,5.55);f.subplots_adjust(hspace=.75)
    titles(ax,['Review vs no review','Review vs fixed top two','Sensor removal','Extra loss with forced correction'])
    for i,b in enumerate(ax[:2]):
        for (cost,df),m in zip(rev.groupby('cost'),['Full','Speed','Forced']):
            line(b,df.accuracy,df[['vs_none','vs_fixed'][i]]*1000,m)
            b.lines[-1].set_label('Miss cost '+str(cost))
        b.axhline(0,c=K,lw=.8,ls=':');b.set(xlabel='Assumed review accuracy',ylabel='Loss difference × 1000',xticks=[.75,.85,.95])
    legend(f,ax[0],.509)
    for i,b in enumerate(ax[2:]):
        df=out.pivot(index=['rate','seed'],columns='method',values='mean_loss')
        for m in (['Full','Forced'] if not i else ['Forced']):
            v=df[m]-(df.Full if i else 0)
            b.scatter(v.index.get_level_values(0),v,s=10,color=styles[m][0],alpha=.45)
            y=v.groupby(level=0).mean();line(b,y.index,y,m)
        b.set(xlabel='Removed stations (%)',ylabel=['Mean loss','Forced minus Full'][i],xticks=[0,10,20,40,100])
    ax[2].legend(fontsize=7)
    save(6,'I-24W, Graph WaveNet at +5 min. Review is simulated. Capacity is two of 50 sites per step.\nSmall points show three masks. Removed sites provide no speed inputs or feedback.')
def fig7():
    f,ax=panels(3,6.6);f.subplots_adjust(hspace=.68,bottom=.135)
    titles(ax,['Graph WaveNet','Quantile-DLinear','Graph WaveNet','Quantile-DLinear','CPU replay time','Future perturbation checks'])
    for i,net in enumerate(['GW','DL']):
        for g,m in [(1,'Full'),(5,'Speed')]:
            df=real.query("net==@net and g==@g and method=='Full'")
            for p,d in enumerate(['Base','Speed']):
                b=ax[i+2*p];b.axhline(0,c=K,lw=.6,ls=':')
                line(b,df.h,df['d'+d]*1000,m);b.lines[-1].set_label(f'{g}-min grid')
                b.fill_between(df.h,df['lo'+d]*1000,df['hi'+d]*1000,color=styles[m][0],alpha=.12)
                b.set(xlabel='Horizon (min)',xticks=H,ylabel='Δ vs '+d+' (× 1000)')
    b,c=ax[4:];b.plot(cpu.trial+1,cpu.ms*1000,'o-',c=T);b.set(xlabel='Replay number',ylabel='Microseconds per step',xticks=np.arange(1,7));b.margins(y=.32)
    ch=read('causality')
    for i,(key,df) in enumerate(ch.groupby(['net','g'])):
        c.plot(i+np.array([-.09,.09]),df.bounds,'o',c=T);c.text(i,.1,'0 / 0',ha='center')
    c.set_xticks(range(4),['DL1','DL5','GW1','GW5']);c.set(xlabel='Backbone and grid (min)',ylabel='Max. change (mph)',ylim=(-.25,.55),yticks=[0])
    legend(f,ax[0],.04)
    save(7,'Full minus comparator. Shading shows 95% paired day-bootstrap intervals. Negative values favor Full.\n(e) CPU calibration and correction only. (f) Later inputs set to zero or missing at separate cutoffs.')
if __name__=='__main__':
    for i in range(1,8):
        print(i,flush=True);globals()[f'fig{i}']()
