from common import *
import pypdfium2 as pdf
from PIL import Image
for folder in [M,S,E]:
 doc=pdf.PdfDocument(next(folder.glob('*.pdf')))
 for i,page in enumerate(doc):
  s=page.get_textpage().get_text_range()
  print(folder.name[:2],i,len(s),s[:58],s[-65:])
  pic=page.render(scale=1.35).to_pil();pic.thumbnail((590,840));pic.save(R/f'generated/t{folder.name[:2]}{i}.png')

