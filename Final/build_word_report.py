from pathlib import Path
import json,re,html
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
items=json.loads((ROOT/'report/report_content.json').read_text(encoding='utf-8'))
doc=Document(); sec=doc.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(2.1);sec.bottom_margin=Cm(2.1)
sec.left_margin=Cm(2.2);sec.right_margin=Cm(2.2)
sec.header_distance=Cm(.9);sec.footer_distance=Cm(1)
sec.different_first_page_header_footer=True
def font(style,size,bold=False):
 s=doc.styles[style];s.font.name='Times New Roman';s.font.size=Pt(size);s.font.bold=bold;s.font.italic=False;s.font.color.rgb=RGBColor(0,0,0)
 s.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'新細明體')
 s.paragraph_format.space_after=Pt(7)
 s.paragraph_format.line_spacing=1.3
for args in [('Normal',11),('Title',26,True),('Subtitle',15),('Heading 1',17,True),('Heading 2',12,True),('Caption',9),('Header',9),('Footer',9)]:font(*args)
for style in doc.styles:
 for border in list(style.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
for h in ['Heading 1','Heading 2']:
 doc.styles[h].paragraph_format.keep_with_next=True
 doc.styles[h].paragraph_format.space_before=Pt(9)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(14)
doc.core_properties.title='以視覺 PPO 學習雙賽道賽車控制'
doc.core_properties.author='何雨叡'
doc.core_properties.subject='Selected Topics in Reinforcement Learning Final Project'
p=sec.header.paragraphs[0];p.text='Selected Topics in Reinforcement Learning';p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
p=sec.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.add_run('110321002 何雨叡　｜　')
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');p._p.append(f)
def para(text,style=None):
 text=html.unescape(re.sub('<[^>]+>','',text.replace('<br/>',' ')))
 text=text.replace('第 6 頁','主要評估章節').replace('第 6 節','主要評估章節')
 p=doc.add_paragraph(text,style)
 p.paragraph_format.widow_control=True
 return p

p=para('Selected Topics in Reinforcement Learning','Subtitle');p.alignment=1;p.paragraph_format.space_before=Cm(3)
p=para('強化學習期末專題報告','Subtitle');p.alignment=1
p=para('以視覺 PPO 學習\n雙賽道賽車控制','Title');p.alignment=1;p.paragraph_format.space_before=Cm(1.3);p.paragraph_format.space_after=Cm(1)
p=para('Circle cw 與 Austria','Subtitle');p.alignment=1
for t in ['學號　110321002','姓名　何雨叡','報告日期　2026 年 12 月 3 日','實驗資料截至　2026 年 12 月 2 日']:
 p=para(t);p.alignment=1;p.paragraph_format.space_after=Pt(14)
doc.add_page_break()
started=False;skip=False
for it in items:
 typ=it['type'];txt=it.get('text','')
 if not started:
  if txt=='摘要':started=True;para('摘要','Heading 1')
  continue
 if txt=='閱讀導引':skip=True;continue
 if skip and typ!='h1':continue
 if typ=='h1':
  skip=False;doc.add_page_break()
  txt=re.sub(r'^\d+\s*','',txt)
  txt=txt.replace('：',' ').replace('與 reset 差異','與重設環境差異')
  para(txt,'Heading 1')
 elif typ=='h2':para(re.sub('[：:（）()]',' ',txt),'Heading 2')
 elif typ in ['body','small']:
  p=para(txt,'Caption' if typ=='small' else None)
 elif typ=='figure':
  p=doc.add_paragraph();p.alignment=1;p.paragraph_format.keep_with_next=True
  p.add_run().add_picture(it['path'],width=Cm(16.5))
 elif typ=='table':
  rows=[it['headers']]+it['rows'];n=len(rows[0]);table=doc.add_table(rows=0,cols=n)
  table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
  widths={2:[5.5,11.1],3:[8.6,4,4],4:[5.3,3.8,3.8,3.7],5:[4.2,3.1,3.1,3.1,3.1]}.get(n,[16.6/n]*n)
  if it['headers'][0]=='階段':widths=[3.6,6.5,6.5]
  for c,w in zip(table.columns,widths):c.width=Cm(w)
  borders=OxmlElement('w:tblBorders')
  for edge in ['top','left','bottom','right','insideH','insideV']:
   el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
  table._tbl.tblPr.append(borders)
  for ri,row in enumerate(rows):
   tr=table.add_row()
   pr=tr._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
   if ri==0:pr.append(OxmlElement('w:tblHeader'))
   for ci,(cell,text) in enumerate(zip(tr.cells,row)):
    cell.width=Cm(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    cp=cell._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
    for edge in ['top','bottom','left','right']:
     e=OxmlElement('w:'+edge);e.set(qn('w:w'),'90');e.set(qn('w:type'),'dxa');mar.append(e)
    cp.append(mar)
    if ri==0:
     shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E7E6E6');cp.append(shade)
    p=cell.paragraphs[0];p.text=str(text);p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.15
    if ci>0 and n>=3:p.alignment=1
    for r in p.runs:r.font.size=Pt(9.5);r.bold=ri==0
  p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=Pt(4);p.add_run().font.size=Pt(4)
out=ROOT/'report/RL_Project_110321002_何雨叡.docx'
doc.save(out)
print(out)
