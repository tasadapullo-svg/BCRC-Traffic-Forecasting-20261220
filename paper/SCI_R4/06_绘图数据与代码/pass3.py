from common import *
from docx import Document
from pypdf import PdfReader,PdfWriter
from PIL import Image
import csv,re,pypdfium2 as pdf
from collections import Counter
def clean(s):return re.sub(r'\s+','',s.replace(chr(65534),'-').replace('−','-').replace('–','-'))
def get(p):return [x.get_textpage().get_text_range() for x in pdf.PdfDocument(p)]
log=[];writer=PdfWriter()
for i in range(1,8):
 p=V/f'Fig{i}.pdf';a=Image.open(F/f'Fig{i}.png')
 assert a.width==4134 and abs(a.info['dpi'][0]-600)<.1
 doc=pdf.PdfDocument(p);page=doc[0];b=page.render(scale=1.5).to_pil().convert('RGB')
 assert abs(page.get_width()*25.4/72-175)<.1
 diff=np.mean(abs(np.asarray(a.convert('RGB').resize(b.size),float)-np.asarray(b)))
 assert diff<8,(i,diff)
 text=clean(get(p)[0]);values=[]
 if i==1:values=[f'{x:.2f}' for x in read('groups').query('group==3')['cov'][:3]]+[f'{x:.4f}' for x in rd('ctm').set_index('method').loc['Full',['dBase','dSpeed']]]
 if i==2:
  assert sha(p)==sha(B/'Fig2.pdf') and sha(F/'Fig2.png')==sha(B/'Fig2_SCI.png')
  for x in read('history').itertuples():values.extend([f'{x.pooled:.3f}',str(x.valid),f'{x.zero_pct:.0f}%',str(x.tested),f'{x.p01}/{x.p05}'])
 if i==3:
  for x in read('bounded').query("h==60 and method!='Asym. CQR-PID'").itertuples():values.extend([f'{x.loss:.4f}',f'{x.lossL:.3f}-{x.lossU:.3f}'])
  for x in read('bounded').query("method=='BCRC' and h!=60").itertuples():values.append(f'{x.loss:.4f}')
 if i==4:
  for x in read('chain').itertuples():values.extend([f'{x.mp:.1f}',f'{x.width:.1f}',f'{x.cov:.1f}%'])
  for x in read('groups').query("method=='Base'").itertuples():values.extend([f'{x.n:,}',f'{x.cov:.1f}'])
  values.extend([f'{x.cov:.1f}' for x in read('groups').query("group==3 and method in ['Speed','Full']").itertuples()])
 if i==5:
  for x in rd('ctm').query("method not in ['Roll','Forced']").itertuples():values.extend([f'{100*x.onset_cov:.2f}',f'{x.width:.2f}',f'{x.loss:.4f}'])
  values.extend([f'{v:.2f}' for v in rd('errors')[['Physical','Constant']].mean()])
  values.extend([f"{-rd('events',Z).query('event_id==69').signed_kmh.item():.2f}",f"{len(np.load(C/'flow.npz')['k']):,}"])
 if i==6:
  for x in rd('review').itertuples():
   values.append(f'{(x.vs_none-x.vs_fixed)*1000:.2f}')
   if x.cost>5:values.append(f'{x.vs_none*1000:.2f}')
  sub=read('out').query('rate<100')
  for field in ['low','loss']:
   a=sub.pivot(index=['rate','seed'],columns='method',values=field)
   for n in (a.Forced-a.Full).groupby(level=0).mean():values.append(f'{n:+.3f}' if field=='low' else f'{1000*n:+.2f}')
 if i==7:
  z=rd('real').query("method=='Full'").pivot(index=['g','h'],columns='net',values='loss')
  for x in z.itertuples():values.extend([f'{x.DL:.4f}',f'{x.GW:.4f}'])
  cpu=rd('cpu').sort_values('trial')
  assert len(cpu)==6 and cpu.peak_MiB.round(3).nunique()==1
  for i7,x in enumerate(read('TS7_1').values):
   m=cpu.iloc[i7] if i7<6 else cpu.mean()
   close(np.asarray(x[1:],float),[round(m.ms*1000,3),round(m.peak_MiB,6)])
  units=rd('real_units').query("method=='Full'")
  ref=read('backbone').query("method=='Full'").set_index(['net','g','h'])
  assert len(ref)==units.groupby(['net','g','h']).ngroups==20
  for key,u in units.groupby(['net','g','h']):
   close(ref.loc[key,['loss','lo','hi']].to_numpy(float),[u.loss.sum()/u.n.sum(),*ci(u.loss.values,u.n.values)])
 for v,num in Counter(values).items():assert text.count(v)>=num,(i,v,text.count(v),num)
 log.append([p.name,len(values),round(diff,4),'PASS']);writer.append(str(p))
for folder in [M,S,E]:
 p=next(folder.glob('*.pdf'));pages=get(p);d=Document(p.with_suffix('.docx'));t=clean(' '.join(pages))
 assert len(pages)==(6 if folder==S else 2)
 n=0
 if folder!=E:
  j=json.loads((C/(p.stem+'.json')).read_text('utf8'));assert len(j)==len(d.tables)
  for (key,idx,vals),table in zip(j,d.tables):
   csvdata=list(csv.reader((C/f'T{key}_{idx}.csv').open(encoding='utf-8-sig')))
   assert vals==csvdata
   assert [[c.text for c in r.cells] for r in table.rows]==vals
   for row in vals[1:]:
    a=clean(''.join(row));assert a in t,(key,a)
    n+=len(row)
 for para in d.paragraphs:
  if para.text.strip():assert clean(para.text) in t,(p,para.text[:70])
 log.append([p.name,n or len(d.paragraphs),'—','PASS']);writer.append(str(p))
q=read('sample')
for r in read('TS8_1').itertuples(index=False,name=None):
 assert r[1]==r[2]+r[3] and r[3]==r[4]+r[5]
 if r[0]!='All':
  a=q[(q.split==r[0].lower())&(q.g==1)].iloc[0]
  assert a.events==r[3] and a.fronts==r[4]
assert rd('sensitivity',Z).eval('events==upstream+downstream+unresolved').all()
assert rd('sensitivity',Z).eval('upstream==below8+within8_25+above25').all()
df=pd.DataFrame(log,columns=['artifact','labels_or_cells','PNG_PDF_mean_abs_8bit','result'])
df.to_csv(U/'D03_exports.csv',index=False)
print(df)
outpath=D/'00_R4_Review.pdf'
writer.write(str(outpath));writer.close();assert len(PdfReader(outpath).pages)==17


