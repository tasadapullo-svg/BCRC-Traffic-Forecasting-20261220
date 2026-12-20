from m6 import *
def table(i,title,data,foot):
    data.to_csv(P/f'T{i}.csv',index=False)
    f,b=plt.subplots(figsize=(7.2,1.65+.255*len(data)));f.subplots_adjust(left=.025,right=.975,bottom=0,top=1)
    b.set(xlim=(0,1),ylim=(-3.2,len(data)+3.4));b.axis('off')
    n=len(data);b.text(0,n+2.3,f'Table {i}. {title}',weight='bold',fontsize=11)
    def string(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:.5f}' if x!=0 and abs(x)<.001 else f'{x:.4f}'
        return str(x)
    rows=[list(data)]+[[string(x) for x in row] for row in data.itertuples(index=False,name=None)]
    weights=np.array([max(map(len,col))+2 for col in zip(*rows)])
    centers=(weights.cumsum()-weights*.5)/weights.sum()
    texts=[]
    for j,row in enumerate(rows):
        for x,label in zip(centers,row):
            texts.append(b.text(x,n+1-j,label,ha='center',va='center',fontsize=8.25,weight='bold' if not j else 'normal'))
    for y in (n+1.55,n+.48,.43):b.axhline(y,lw=.55 if y==n+.48 else 1,c='k')
    b.text(0,-.05,foot,va='top',fontsize=8,linespacing=1.32)
    f.canvas.draw()
    for j,t in enumerate(texts):
        if j%len(data.columns):assert not t.get_window_extent().overlaps(texts[j-1].get_window_extent()),(i,t)
    pdf.savefig(f);plt.close(f)
with PdfPages(P/'Tables.pdf') as pdf:
    sq=pd.read_csv(R/'results_m5_1/station_quality.csv')
    df=sq.groupby(['grid_min','split'])[['total','speed_n','full_n']].sum().reset_index()
    df['Speed %']=100*df.speed_n/df.total;df['Full %']=100*df.full_n/df.total
    df['Events']=df.split.map(ev.split.value_counts());df['Fronts']=df.split.map(ev[ev.status=='upstream'].split.value_counts())
    df.loc[df.split=='all',['Events','Fronts']]=[len(ev),(ev.status=='upstream').sum()]
    df[['Events','Fronts']]=df[['Events','Fronts']].astype(int)
    df['split']=pd.Categorical(df.split,['train','validation','calibration','test','all'],ordered=True)
    df=df.sort_values(['grid_min','split'])
    df.columns=['Grid','Split','Slots','Speed','Complete','Speed %','Full %','Events','Fronts']
    table(1,'I-24 westbound observations at 50 mileposts',df,'Grid in minutes. Slots count station–time pairs before forming forecast windows.\nEvents and upstream fronts come from the same 1-min catalogue for both grids. Do not add across grids.')
    df=pd.concat([main.reset_index(),ctm.set_index('method').loc[names].reset_index()])
    df=df[['net','method','N','gain','loss','covered','width','low','onsets','onset_cov']].copy()
    df.columns=['Model','Arm','N','Gain','Loss','Cov.','Width','Low','Onsets','Onset cov.']
    table(2,'Five-minute forecasts on the one-minute grid',df,'GW uses I-24W. CTM uses persistence. Width is in mph. Coverage and lower-tail misses are fractions.\nForced fixes the gain at one. Onset requires current speed >55, target <45 and a drop of ≥15 mph.')
    df=pd.concat([gw,ctm]).query("method=='Full'")[['net','g','h','gain','dBase','holmBase','dSpeed','holmSpeed','changed']].copy()
    df.columns=['Model','Grid','Horizon','Gain','Δ Base','Adj. p','Δ Speed','Adj. p (S)','Changed']
    table(3,'Paired loss differences for the calibrated physical correction',df,'Differences equal Full minus comparator. Changed is the fraction of valid targets with a shifted lower bound.\nHolm adjustment covers 20 GW contrasts and a separate family of two CTM contrasts. Time is in minutes.')
    df=force[['method','loss','onset_cov','width','low','changed','dBase','loBase','hiBase']].copy()
    df.columns=['Arm','Loss','Onset cov.','Width','Low','Changed','Δ Base','2.5%','97.5%']
    table(4,'Fixed-gain diagnostics on I-24W at five minutes',df,'All active arms use gain one on Graph WaveNet. Intervals use 2,000 paired day resamples.\nRoll shifts the offered correction by 11 stations. Shuffle permutes gaps. Fixed substitutes 15 km/h.')
    df=out.groupby(['rate','method']).mean(numeric_only=True).reset_index()
    df=df.pivot(index='rate',columns='method',values='mean_loss').reset_index()
    df['Δ forced']=df.Forced-df.Full
    table(5,'Loss under simulated sensor outages',df.rename(columns={'rate':'Removed (%)'}),'Mean over three nested random masks per removal level. All observed targets remain in the denominator.\nMissing sites supply no speed feedback. Δ forced equals Forced minus Full. The 100% case is a stress test.')
