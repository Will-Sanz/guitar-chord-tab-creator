"""Create an editable Word version using the PDF builder's exact report content.

Run with a Python environment containing python-docx. This reads selected content
expressions from our checked-in report source without running its PDF/image builder.
"""
import ast
import json
import re
from pathlib import Path
from html.parser import HTMLParser
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT=Path(__file__).resolve().parents[1]
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Pt(42);sec.bottom_margin=Pt(50);sec.left_margin=sec.right_margin=Pt(48)
sec.footer_distance=Pt(25)
for name,size,leading in [('Normal',9.5,12.2),('Title',22,25),('Subtitle',10,13),('Heading 1',12,15),('Caption',8,10.3)]:
 style=doc.styles[name];style.font.name='Arial';style.font.size=Pt(size);style.font.color.rgb=RGBColor(0,0,0)
 style.paragraph_format.line_spacing=Pt(leading);style.paragraph_format.space_after=Pt(6)
 style.paragraph_format.space_before=Pt(0)
 style.paragraph_format.keep_with_next=name in ('Title','Subtitle','Heading 1')
 style.paragraph_format.widow_control=True
 for c in list(style.element.xpath('.//w:pBdr')):c.getparent().remove(c)
doc.styles['Title'].font.bold=True;doc.styles['Heading 1'].font.bold=True
styles={'TitleCustom':'Title','Deck':'Subtitle','BodyCustom':'Normal','SmallCustom':'Caption'}
expected=[]

class Inline(HTMLParser):
 def __init__(self,p):super().__init__();self.p=p;self.bold=False;self.italic=False;self.link=None
 def handle_starttag(self,tag,attrs):
  if tag=='b':self.bold=True
  if tag=='i':self.italic=True
  if tag=='br':self.p.add_run().add_break()
  if tag=='link':self.link=dict(attrs).get('href')
 def handle_endtag(self,tag):
  if tag=='b':self.bold=False
  if tag=='i':self.italic=False
  if tag=='link':self.link=None
 def handle_data(self,text):
  run=self.p.add_run(text);run.bold=self.bold;run.italic=self.italic
  if self.link:
   link=OxmlElement('w:hyperlink');link.set(qn('r:id'),self.p.part.relate_to(self.link,RT.HYPERLINK,is_external=True))
   self.p._p.remove(run._r);link.append(run._r);self.p._p.append(link)
   run.font.color.rgb=RGBColor.from_string('17626A')

def inline(p,text):Inline(p).feed(str(text))
def add(text,style='BodyCustom'):
 expected.append(str(text));p=doc.add_paragraph(style=styles.get(style,'Normal'));inline(p,text);return p

def heading(text):
 expected.append(text);p=doc.add_paragraph(style='Heading 1');p.paragraph_format.space_before=Pt(4);inline(p,text)

def table(rows,widths):
 t=doc.add_table(rows=0,cols=len(widths));t.alignment=WD_TABLE_ALIGNMENT.LEFT;t.autofit=False
 for col,width in zip(t.columns,widths):col.width=Pt(width)
 borders=OxmlElement('w:tblBorders')
 for key in ['top','left','bottom','right','insideH','insideV']:
  e=OxmlElement('w:'+key);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
 t._tbl.tblPr.append(borders)
 for i,row in enumerate(rows):
  cells=t.add_row().cells;trpr=cells[0]._tc.getparent().get_or_add_trPr()
  no_split=OxmlElement('w:cantSplit');trpr.append(no_split)
  if i==0:trpr.append(OxmlElement('w:tblHeader'))
  for j,(cell,value,width) in enumerate(zip(cells,row,widths)):
   expected.append(str(value));cell.width=Pt(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   pr=cell._tc.get_or_add_tcPr();shd=OxmlElement('w:shd');shd.set(qn('w:fill'),'D9EAE7' if i==0 else ('F0F5F5' if i%2 else 'FFFFFF'));pr.append(shd)
   margins=OxmlElement('w:tcMar')
   for key,val in [('top',70),('bottom',70),('left',140),('right',140)]:
    e=OxmlElement('w:'+key);e.set(qn('w:w'),str(val));e.set(qn('w:type'),'dxa');margins.append(e)
   pr.append(margins);p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=Pt(10.8)
   inline(p,value)
   for run in p.runs:run.font.size=Pt(8.5)
   if i==0:
    for run in p.runs:run.bold=True
   if i>0 and re.fullmatch(r'[\d./%]+',str(value)):p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 doc.add_paragraph().paragraph_format.space_after=Pt(0)
 spacer=doc.paragraphs[-1];spacer.paragraph_format.line_spacing=Pt(3);spacer.paragraph_format.space_before=Pt(0)
 spacer.add_run().font.size=Pt(1)

def figure(caption):
 p=doc.add_paragraph();p.paragraph_format.line_spacing=1.0;p.paragraph_format.keep_with_next=True;p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 p.add_run().add_picture(str(ROOT/'report/recorded_hand.jpg'),width=Pt(154))
 p.add_run('    ');p.add_run().add_picture(str(ROOT/'report/recorded_edges.png'),width=Pt(112))
 add(caption.replace('<br/><br/>',' ').replace('<br/>',' ').replace('Middle:','Right:'),'SmallCustom')

env={k:json.loads((ROOT/path).read_text()) for k,path in {
 'base':'results/metrics.json','app':'results/appearance_metrics.json','recorded':'results/recorded/metrics.json','demo':'results/recorded_demo/evaluation.json'}.items()}
env['n_tests']=int(re.search(r'Ran (\d+) tests',(ROOT/'results/test_run.txt').read_text()).group(1))
def result_row(name,m):return [name,f"{round(m['accuracy']*m['n'])}/{m['n']}",f"{m['accuracy']:.1%}",f"{m['macro_f1']:.3f}"]
env.update(result_row=result_row,round=round)
def value(node):return eval(compile(ast.Expression(node),'<report content>','eval'),{'__builtins__':{}},env)
for node in ast.parse((ROOT/'scripts/build_proposal.py').read_text()).body:
 if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
  c=node.value
  if isinstance(c.func,ast.Name) and c.func.id in ('add','heading','table'):
   globals()[c.func.id](*[value(a) for a in c.args])
  elif isinstance(c.func,ast.Attribute) and c.func.attr=='append' and c.args and isinstance(c.args[0],ast.Call) and isinstance(c.args[0].func,ast.Name) and c.args[0].func.id=='PageBreak':doc.add_page_break()
 elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='figure' for t in node.targets):
  caption=next(n.args[0].value for n in ast.walk(node.value) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='p')
  figure(caption)
footer=sec.footer.paragraphs[0];footer.paragraph_format.space_after=Pt(0)
footer.add_run('Group 26 | CIS 5810 | Final Project Proposal\t')
footer.paragraph_format.tab_stops.clear_all()
footer.paragraph_format.tab_stops.add_tab_stop(Pt(516),WD_TAB_ALIGNMENT.RIGHT)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
field_run=OxmlElement('w:r');pr=OxmlElement('w:rPr');size=OxmlElement('w:sz');size.set(qn('w:val'),'16');pr.append(size);field_run.append(pr);text=OxmlElement('w:t');text.text='1';field_run.append(text);field.append(field_run)
for run in footer.runs:run.font.size=Pt(8);run.font.color.rgb=RGBColor.from_string('46606A')
doc.core_properties.title='Guitar Chord Tab Creator Final Project Proposal'
doc.core_properties.author='Group 26: Amiel Shah, Sachith Mankala, Will Sanz'
path=ROOT/'report/group26_project_proposal.docx';doc.save(path)
# Check all report paragraphs and table cells remain editable and present.
from lxml import etree
all_text=' '.join(doc.element.xpath('//w:t/text()'))
def clean(text):return re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',text)).strip()
for text in expected:
 assert clean(text) in clean(all_text),text
assert len(doc.inline_shapes)==2
print(path)
