from common import *
import pypdfium2 as pdf
from PIL import Image
for i in range(1,8):
 d=pdf.PdfDocument(V/f'Fig{i}.pdf');p=d[0];im=p.render(scale=1.5).to_pil().convert('RGB')
 a=Image.open(F/f'Fig{i}.png');assert a.width==4134 and abs(a.info['dpi'][0]-600)<.1
 assert abs(p.get_width()/72*25.4-175)<.1
 arr=np.array(a.convert('RGB').resize(im.size),float)
 diff=np.abs(np.asarray(im)-arr).mean()
 print(i,round(diff,2),im.size)
 im.save(R/f'generated/v{i}.png')
 (R/f'generated/v{i}.txt').write_text(p.get_textpage().get_text_range(),encoding='utf8')
