from common import *
from docx import Document
from docx.shared import Pt,Mm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
import csv
def start():
 global doc,allrows
 doc=Document();allrows=[]
 s=doc.sections[0];s.page_width=Mm(210);s.page_height=Mm(297);s.left_margin=s.right_margin=Mm(17.5);s.top_margin=Mm(18);s.bottom_margin=Mm(17)
 st=doc.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(10)
 st.paragraph_format.space_after=Pt(0);st.paragraph_format.line_spacing=1.06
def para(s,n=10,b=False,after=3,before=0,new=False,it=False):
 p=doc.add_paragraph();p.paragraph_format.space_before=Pt(before);p.paragraph_format.space_after=Pt(after);p.paragraph_format.page_break_before=new
 r=p.add_run(s);r.bold=b;r.italic=it;r.font.size=Pt(n)
def title(i,s,page=False):
 global key,sec
 key=str(i);sec=0;para('Table '+key+'. '+s,12,True,8,0 if page or not allrows else 19,page)
def sub(s):para(s,10,True,4,7)
def note(s):para(s,9,False,2,5)
def cellrule(c,side,size):
 b=c._tc.get_or_add_tcPr()
 borders=b.find(qn('w:tcBorders'))
 if borders is None:borders=OxmlElement('w:tcBorders');b.append(borders)
 x=OxmlElement('w:'+side)
 for k,v in [('val','single'),('sz',str(size)),('color','000000')]:x.set(qn('w:'+k),v)
 borders.append(x)
def table(head,rows,widths,fs=9.5,pad=3,left=[0],bold=[],bands=[]):
 global sec
 sec+=1;head=head.split('|');rows=[list(map(str,r)) for r in rows];assert len(head)==len(widths)
 assert all(len(row)==len(head) for row in rows)
 t=doc.add_table(rows=len(rows)+1,cols=len(head));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 for j,w in enumerate(widths):t.columns[j].width=Mm(175*w/sum(widths))
 for i,(row,vals) in enumerate(zip(t.rows,[head]+rows)):
  for j,(c,s) in enumerate(zip(row.cells,vals)):
   c.width=Mm(175*widths[j]/sum(widths));c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   p=c.paragraphs[0];p.alignment=0 if j in left else 2
   pf=p.paragraph_format;pf.space_before=pf.space_after=Pt(pad);pf.line_spacing=1.03
   r=p.add_run(s);r.font.size=Pt(fs if i else min(fs,9.3));r.bold=i==0 or i in bold
   if i==0:cellrule(c,'top',10);cellrule(c,'bottom',5)
   if i==len(rows):cellrule(c,'bottom',10)
   if i in bands:cellrule(c,'top',4)
 allrows.append([key,sec,[head]+rows])
 with (C/f'T{key}_{sec}.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([head]+rows)
def finish(folder,n):
 doc.save(folder/(n+'.docx'));(C/(n+'.json')).write_text(json.dumps(allrows,ensure_ascii=False),encoding='utf8')
def fmt(v,k=5):return f'{v:.{k}f}'.replace('-','−')
def pct(v):return fmt(100*v,2)
def ci95(l,h,k=5):return '['+fmt(l,k)+', '+fmt(h,k)+']'
def pv(v):return '—' if pd.isna(v) else '<0.001' if v<.001 else fmt(v,3)
def num(v):return f'{int(v):,}'
def ratio(x):return f'{x:g}'
def delta(v):return ('+' if v>0 else '')+fmt(v)
start()
title(1,'Observation availability and congestion episodes on I-24W')
rows=[]
for s,lab1,dates in zip(['train','validation','calibration','test','all'],['Training','Validation','Calibration','Test','All'],['11 Sep–1 Oct','2–8 Oct','9–15 Oct','16–29 Oct','11 Sep–29 Oct']):
 r=read('sample')
 if s!='all':r=r[r.split==s]
 d=r.groupby('g').sum(numeric_only=True)
 rows.append([lab1,dates,int(d.days[1]),*[pct(d.loc[g,k]/d.slots[g]) for g in [1,5] for k in ['speed','full']],int(d.events[1]),int(d.fronts[1])])
table('Split|Dates in 2023|Days|1 min\nSpeed %|1 min\nFull %|5 min\nSpeed %|5 min\nFull %|Events|Fronts',rows,[23,29,12,20,18,20,18,17,17],9.2,3.4,[0,1],[5],[5])
note('The 50 sites provide 3,528,000 one-minute and 705,600 five-minute slots. Full availability requires valid speed, flow, occupancy and complete sensor reporting. The two grids share one event catalogue. Fronts are upstream episodes with an identifiable propagation speed.')
title(2,'Five-minute prediction intervals on the one-minute grid')
base=primary();forced=rd('forced').set_index('method');gr=read('groups')
for i,df in enumerate([base,forced]):
 sub(['A. Gains selected on the calibration period','B. Unit gains for the two active methods'][i])
 rows=[]
 for m in arms[:3]:
  r=df.loc[m];z=gr[(gr.method==(m if i else 'Base'))&(gr.group==3)].iloc[0]
  rows.append([lab[m],ratio(r.gain),pct(r.covered),num(z.hit),pct(r.onset_cov),fmt(r.width,2),fmt(r.low*100,3),fmt(z.switch,3),fmt(r.loss)])
 table('Method|Gain|Overall\n%|Onset\nhits|Onset\n%|Width\nmph|Below L\n%|Switch\n%|Loss',rows,[26,13,17,17,17,19,20,18,22],9.4,3)
note('Graph WaveNet yielded 995,952 valid station–time targets, including 3,437 onsets. An onset requires current speed above 55 mph, target speed below 45 mph and a drop of at least 15 mph. Switch is the percentage of targets for which the lower-bound warning changed. Panel B is a fixed-gain diagnostic.')
title(3,'Paired loss differences for calibrated physical feedforward')
rows=[]
for lab1,r,n in [('I-24W, 1 / 5',base.loc['Full'],'14 days'),('CTM, 1 / 5',rd('ctm').set_index('method').loc['Full'],'60 runs'),('I-24W, 5 / 60',rd('real').query("net=='GW' and g==5 and h==60 and method=='Full'").iloc[0],'14 days')]:
 for ref in ['Base','Speed']:rows.append([lab1,lab[ref],n,delta(r['d'+ref]),ci95(r['lo'+ref],r['hi'+ref]),pv(r['holm'+ref])])
table('Sample, g / h|Comparator|Units|Δ loss|95% interval|Holm p',rows,[30,26,20,22,50,19],9.3,3,[0,1],[],[3,5])
note('g / h gives grid and horizon in minutes. Negative differences favor physical feedforward. The first two rows are the primary field comparisons. The last two are secondary. Intervals use 2,000 paired resamples of days or scenarios. Holm adjustment covers 20 field tests and two separate simulation tests.')
title(4,'Counterfactual changes to downstream information',True)
rows=[]
for m in arms:
 r=forced.loc[m];rows.append([lab[m],pct(r.changed),pct(r.onset_cov),fmt(100*r.low,3),fmt(r.width,2),fmt(r.loss),'—' if m=='Base' else delta(r.dBase),'—' if m=='Base' else ci95(r.loBase,r.hiBase)])
table('Method|Shifted\n%|Onset\n%|Below L\n%|Width\nmph|Loss|Δ loss|95% interval',rows,[26,15,15,17,15,18,20,45],8.6,4)
note('All active methods use unit gain on I-24W with a five-minute horizon. Shifted denotes a change in the issued lower bound. The reference is the no-shift interval. The interval for each difference uses paired days.')
note('Fixed speed uses 15 km/h with the physical eligibility checks. No occ. test drops the occupancy-direction test. Reversed exchanges the upstream and downstream roles. Shuffled permutes intersite gaps. Displaced moves the proposed correction by 11 sites before lower-bound clipping.')
title(5,'Loss during the first 15 minutes of observed congestion episodes')
rows=[]
for k,s in [('All','All episodes'),('upstream','Upstream front'),('few_stations','Too few sites'),('weak_fit','Weak fit')]:
 r=read('events').set_index('group').loc[k]
 rows.append([s,r.events,num(r.N),fmt(r.base),fmt(r.forced),delta(r.delta),ci95(r.lo,r.hi)])
table('Episode group|Events|Targets|No shift|Unit gain|Δ loss|95% interval',rows,[32,15,19,20,21,21,47],9,4.5,[0],[1],[2])
note('The unit-gain physical correction is compared with no shift. Each window starts at corridor onset and excludes the endpoint at 15 minutes. The first row pools the three groups below it. Positive differences indicate higher loss after correction.')
note('Intervals resample episodes 2,000 times. Episodes within a day can be dependent. The two weak-fit episodes are descriptive. Table 3 uses days for primary field inference.')
finish(M,'Tables_1-5')
start()
title('S1','Historical samples and evidence of multiple speed modes')
rows=[]
for r in read('history').itertuples():
 a=rd('stations',R/'paper/audit');a=a[a.id==r.id]
 rows.append([['METR-LA','PEMS-BAY','I-24W','I-24W','I-24E'][r.id],r.grid_min,num(r.n),num(a.n.sum()),f'{r.tested}/{r.total}',r.valid,pct(r.zero/r.valid),fmt(r.pooled,3),fmt(r.median,3),f'{r.p01}/{r.p05}'])
table('Series|Grid|Pooled\nn|Tested\nrecords|Sites\ntested|Valid|Zero\n%|Pooled\nVPR|Median\nVPR|Dip\ncounts',rows,[23,12,19,19,19,13,15,16,17,18],8.6,3)
note('Grid is in minutes. Pooled counts include all eligible records. Station tests require at least 30 observations per site. VPR requires both peaks to be positive. Zero shares use valid valley-to-peak ratios. Dip counts give nominal p < 0.01 and p < 0.05, respectively. Current speed is 25–55 mph and the horizon is 60 minutes.')
title('S2','California benchmarks after common boundary clipping')
old=read('bounded')
for site in ds:
 sub(site+' at 60 minutes')
 raw=pd.read_csv(next(B.glob('T2a*'))).query('dataset==@site').set_index('method');rows=[]
 for r in old.query('site==@site and h==60').itertuples():
  rows.append([r.method,num(r.neg),num(r.over),fmt(raw.loc[models[labels.index(r.method)],'L_eng_net'],4),fmt(r.loss),fmt(r.width,2),fmt(r.on,2),ci95(r.lossL,r.lossU,4),pv(r.adj)])
 table('Method|L < 0|U > 85|Original\nloss|Bounded\nloss|Width\nmph|Onset\n%|Loss interval|Holm p',rows,[32,15,15,18,19,14,14,35,15],8.25,1.65)
note('Counts refer to valid targets before clipping to 0–85 mph. BCRC and bounded Asym. CQR-PID coincide. Each dataset has nine distinct comparisons with BCRC. Loss intervals use 2,000 block resamples. Tests use 50,000 random sign flips of paired 288-step blocks.')
for j,net in enumerate(['GW','DL']):
 title('S3'+('a' if not j else 'b'),'Calibration-selected results for '+['Graph WaveNet','Quantile-DLinear'][j],True)
 for g in [1,5]:
  sub(f'{g}-minute grid')
  rows=[]
  for h in [5,10,15,30,60]:
   df=rd('real').query('net==@net and g==@g and h==@h').set_index('method')
   for m in arms[:3]:
    r=df.loc[m]
    rows.append([h,lab[m],ratio(r.gain),num(r.N),pct(r.changed),pct(r.covered),pct(r.onset_cov),fmt(r.width,2),fmt(r.loss),delta(r.dBase) if m!='Base' else '—',delta(r.dSpeed) if m=='Full' else '—'])
  table('h|Method|Gain|Targets|Shift\n%|Cov.\n%|Onset\n%|Width\nmph|Loss|Δ base|Δ speed',rows,[9,22,12,19,13,13,14,15,17,20,20],8.35,1.45,[1],[],[4,7,10,13])
 note('h denotes minutes ahead. Shift gives the percentage of targets with a lower bound below the baseline. Differences are relative to no shift and speed only. All arms share the same upper bound and feedback state.')
 sub('Physical correction versus both comparators')
 rows=[]
 for r in rd('real').query("net==@net and method=='Full'").itertuples():
  rows.append([r.g,r.h,ci95(r.loBase,r.hiBase),pv(r.pBase if j else r.holmBase),ci95(r.loSpeed,r.hiSpeed),pv(r.pSpeed if j else r.holmSpeed)])
 table('Grid|h|Δ base, 95% interval|p|Δ speed, 95% interval|p',rows,[15,14,55,18,55,18],8.7,1.6,[],[],[6])
 note(['Holm-adjusted p values across the 20 Graph WaveNet comparisons. Intervals use 14 paired days.','Replication with nominal p values. Intervals use 14 paired days.'][j])
title('S4','Controlled queue propagation and arrival-time errors',True)
sub('A. Independent simulation runs')
rows=[]
for tag,lo,hi in [('Offsets',0,14),('Gains',15,29),('Test',30,89)]:
 d=rd('scenarios').query('seed>=@lo and seed<=@hi')
 rows.append([tag,f'{lo}–{hi}',len(d),*[f'{d[k].min():.1f}–{d[k].max():.1f}' for k in ['w','demand','out']],f'{d.residual.max():.2e}'])
table('Use|Seeds|Runs|Wave speed|Inflow|Outflow cap|Max residual',rows,[24,16,16,24,32,30,28])
note('The cell transmission model uses 50 cells of 0.5 km and ten-second updates. Wave speed is the magnitude of the congested branch slope in km/h. Rates are in vehicles per hour. The residual is the absolute single-step vehicle imbalance.')
sub('B. Five-minute persistence forecasts on the one-minute grid')
rows=[]
for r in rd('ctm').itertuples():
 rows.append([lab[r.method],ratio(r.gain),pct(r.changed),pct(r.covered),pct(r.onset_cov),fmt(r.width,2),fmt(r.loss),ci95(r.loBase,r.hiBase) if r.method!='Base' else '—'])
table('Method|Gain|Shift %|Cov. %|Onset %|Width|Loss|Δ vs. base, 95% CI',rows,[27,13,17,17,19,17,20,44],9)
note('There are 345,000 targets and 8,937 onsets. Fixed gain uses unit physical gain. The shuffled control permutes distance lags because cells are equally spaced. Width is in mph.')
sub('C. Mean absolute arrival error at eligible first crossings')
rows=[]
for k,l in [('Physical','Signed wave'),('Constant','15 km/h')]:
 v=rd('errors')[k];rows.append([l,len(v),len(rd('arrival')),fmt(v.mean(),2),fmt(v.median(),2),fmt(v.min(),2),fmt(v.max(),2)])
table('Estimator|Runs|Pairs|Mean|Median|Minimum|Maximum',rows,[34,17,19,21,21,25,26])
note('The downstream site must cross below 45 mph before its upstream partner and yield an admissible negative speed estimate. Errors in minutes are averaged within each run, then summarized over 35 of the 60 test runs. Ineligible runs remain in panel B.')
title('S5','Expected effects of simulated human review')
rows=[]
for r in rd('review').itertuples():
 rows.append([r.cost,fmt(r.accuracy,2),'Off' if np.isinf(r.threshold) else fmt(r.threshold,2),fmt(100*r.rate,3),fmt(r.roi,3) if r.rate else '—',delta(r.vs_none),delta(r.vs_fixed)])
table('Miss cost|Accuracy|Cutoff|Use %|Test ROI|Δ vs. none|Δ vs. fixed',rows,[24,22,20,22,20,28,28],9.3,2.5,[],[],[4,7])
note('Review costs 0.3 units per case. Only lower-tail misses can be recovered. The gate must improve calibration loss and achieve ROI ≥ 1.25. Fixed review takes the two highest-risk sites per time step. Use is measured among valid targets. No review implies undefined ROI.')
title('S6','Loss and lower-tail misses after station removal',True)
rows=[]
for rate in [0,10,20,40,100]:
 for m in ['Full','Forced']:
  z=read('out').query('rate==@rate and method==@m').sort_values('seed')
  rows.append([rate,'Selected' if m=='Full' else 'Unit gain',*[fmt(v) for v in z.loss],fmt(z.loss.mean()),*[fmt(v,3) for v in z.low],fmt(z.low.mean(),3)])
table('Out %|Method|Loss\n42|Loss\n123|Loss\n2026|Loss\nmean|Low %\n42|Low %\n123|Low %\n2026|Low %\nmean',rows,[14,21,18,18,18,18,16,16,16,16],8.3,3,[1],[],[3,5,7,9])
note('Columns identify the three mask seeds. The selected speed, physical and no-shift intervals coincide. Unit gain activates physical correction. Masked sites provide neither speed inputs nor delayed feedback. Evaluation retains observed targets. Removing all sites is a stress test.')
title('S7','Calibration cost and perturbation tests')
sub('A. CPU measurements for 1,440 steps at 50 sites')
r=rd('cpu')
rows=[[x.trial+1,fmt(x.ms*1000,3),fmt(x.peak_MiB,6)] for x in r.itertuples()]
rows.append(['Mean',fmt(r.ms.mean()*1000,3),fmt(r.peak_MiB.mean(),6)])
table('Run|Time per step (µs)|Peak traced memory (MiB)',rows,[30,60,75],9.2,2,[0],[7],[7])
note('The replay includes delayed calibration, physical correction and memory tracing. It excludes backbone inference and transfers. Memory measures Python-tracked allocations.')
sub('B. Maximum absolute change before the perturbation')
rows=[[r.net,r.g,r.cut+1,'Zero' if r.cut==60 else 'Missing',fmt(r.q,6),fmt(r.bounds,6)] for r in rd('causality').itertuples()]
table('Model|Grid|Last intact step|Later inputs|Quantiles (mph)|Bounds (mph)',rows,[20,16,33,30,34,30],9.1,2.5,[0,3],[],[3,5,7])
note('GW denotes Graph WaveNet and DL denotes Quantile-DLinear. Inputs after the specified step are replaced with zeros or missing values. The quantile check spans all horizons. The bound check uses a five-minute horizon with common calibration parameters.')
title('S8','Episode screening and sensitivity to event definitions',True)
sub('A. Episode selection under the primary rule')
ep=rd('episodes_all',Z)
rows=[]
for k in ['train','validation','calibration','test','all']:
 e=ep if k=='all' else ep[ep.split==k]
 rows.append([k.capitalize(),len(e),e.censored.sum(),(~e.censored).sum(),((e.status=='upstream')&~e.censored).sum(),((e.status!='upstream')&~e.censored).sum()])
for row in rows:assert row[1]==row[2]+row[3] and row[3]==row[4]+row[5]
table('Period|Candidates|Censored|Retained|Upstream|Unresolved',rows,[31,26,26,25,26,27],9.3,3,[0],[5],[5])
sub('B. Alternative speed thresholds and separation times')
rows=[]
for r in rd('sensitivity',Z).itertuples():
 rows.append([r.threshold_mph,r.separation_min,r.split.capitalize(),r.events,r.upstream,r.unresolved,r.below8,r.within8_25,r.above25,fmt(r.p50_kmh,2)])
table('mph|Gap\nmin|Period|Events|Fronts|Unresolved|<8|8–25|>25|Median\nkm/h',rows,[13,13,25,17,16,24,13,14,13,20],9,3,[2],[1],[6,11,16,21])
note('The primary rule uses 40 mph and a 60-minute gap. A low-speed sequence requires three consecutive minutes. Upstream fronts are classified by magnitude in km/h. The median uses identifiable fronts only. The all-period rows include all four splits.')
finish(S,'Tables_S1-S8')


