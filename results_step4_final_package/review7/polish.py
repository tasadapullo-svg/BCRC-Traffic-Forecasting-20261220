from pathlib import Path
def edits(file,pairs):
 p=Path(file+'.py');s=p.read_text(encoding='utf-8-sig')
 for x,y in pairs:
  assert x in s,x
  s=s.replace(x,y)
 p.write_text(s,encoding='utf8')
edits('seven',[('●   Graph WaveNet          ◇   Quantile-DLinear          Horizontal intervals: 95% block bootstrap','Circles: Graph WaveNet       Open diamonds: Quantile-DLinear       Lines: 95% block bootstrap intervals'),('7.63 × 10^−6','7.63 × $10^{-6}$'),('Synthetic input, 325 stations. Dots show means over 100 runs of 200 steps. Red ticks show the 95th percentile of run means.','325 simulated stations, 100 runs of 200 steps. Dots in (d) show means. Red ticks show the 95th percentile of run means.')])
edits('three',[('ins=x.inset_axes([.58,.10,.39,.39])','ins=x.inset_axes([.58,.06,.39,.32])'),('for m in allm:', 'for m in reversed(allm):'),('point(x,mx,my,m)','point(x,mx,my,m,ms=5.2 if m==ac else 3 if m==obs else 3.8)'),('ms=3.6)','ms=5 if m==ac else 3.3,zorder=5 if m==obs else 3)'),("x.set(xlim=(11,64)","x.set(xlim=(11,64)"),("txt(87.5,156.7,'95% block intervals for both axes in (a–b), BCRC and Asym. PID in (c–d), and all methods in (e–f).',7.4,ha='center')","txt(87.5,156.7,'Symbols follow (e–f). 95% block intervals on both axes in (a–b), for BCRC and Asym. PID in (c–d), and all methods in (e–f).',7.1,ha='center')")])
edits('one',[("t(265,39,'Downstream congestion',8,G)","t(265,39,'Flow (veh/h), speed (km/h)',7.6,G)"),("t(353,63,r'$f_t\\geq 0$',11,R)","t(353,63,r'$0\\leq f_t\\leq 24$',9.5,R)"),("t(353,80,'Event-triggered\\ncorrection',8)","t(353,80,'Congestion\\ntrigger (mph)',7.8)"),("t(353,80,'Congestion\\ntrigger (mph)',7.8)","t(353,80,'Triggered shift\\n(mph)',7.8)")])
edits('two',[('Counts','0.01 / 0.05'),("ax.plot(l,i,'o',mec=C,mfc='white')","ax.plot(l,i,'o',mec=C,mfc='white',ms=5)")])
edits('four',[('Colored lines: lower bounds.','Upper teal edge: upper bound. Other lines: lower bounds.'),("7.2,ha='center')","7.0,ha='center')"),('Shading: BCRC interval.','Teal band: BCRC.')])
edits('five',[('Upstream progression','Upstream front'),('x.plot([i,i],[26,36]','x.plot([i,i],[31,36]'),('Downstream trigger lowers the forecast bound','A downstream trigger can reduce the lower bound')])

