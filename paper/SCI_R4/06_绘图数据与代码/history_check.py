from common import *
folder=U/'history';folder.mkdir(exist_ok=True)
import os
os.chdir(folder)
exec((H/'data.py').read_text().replace('max(max(h[2:12]),1e-9)*max(max(h[18:32]),1e-9)','max(h[2:12])*max(h[18:32])').replace("P=Path('../..')",'P=R'))
for n in ['summary','stations','kde']:
 a=rd(n,folder);b=rd(n,R/'paper/audit')
 close(a.values,b.values,1e-8)
print('PASS history')

