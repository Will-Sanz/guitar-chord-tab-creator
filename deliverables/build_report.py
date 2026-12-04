"""Build the course report, art and speaker script from the project's scored runs."""

import argparse
from contextlib import contextmanager
from html import unescape
import io
import json
from pathlib import Path
import re
import subprocess
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageOps
from pypdf import PdfWriter
from pypdf.generic import ArrayObject, BooleanObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
WORK = ROOT / "scratch" / "submission-kit"
RESULTS = ROOT / "results" / "final_colab_2026_12_03"
SITE = "https://guitar-chord-tab-creator.vercel.app"
REPO = "https://github.com/Will-Sanz/guitar-chord-tab-creator"
TRAIN = "https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z"
REPLAY = "https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau"
PAPER = "https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw"
ECTI = "https://doi.org/10.37936/ecti-cit.2024182.254624"
ANAND_DATA = "https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes"
TEAM = [
    ("Amiel Shah", "amiels@wharton.upenn.edu", "Data acquisition, labeling and source auditing"),
    ("Sachith Mankala", "sachithm@engineering.upenn.edu", "Model development, comparisons and experiments"),
    ("Will Sanz", "willsanz@engineering.upenn.edu", "System integration, evaluation and report coordination"),
]
PALETTE = {"ink": "#202623", "muted": "#49564f", "green": "#1a5c47", "paper": "#fbfaf5",
           "rule": "#bdc8bd", "gold": "#efb771", "light": "#e9eee7", "white": "#ffffff"}
PAGE_W, PAGE_H = letter


def read(path):
    return json.loads(path.read_text())


def check_scores():
    summary = read(RESULTS / "comparison.json")
    rows = summary["validation_table"]
    pair = [(r["Training"], r["Correct"]) for r in rows]
    assert pair == [("Deployed website", "5/18"), ("reference", "3/18"), ("10-data", "3/18"),
                    ("11-lighting", "3/18"), ("12-schedule", "4/18"), ("reference", "3/18"),
                    ("12-schedule", "4/18")]
    assert summary["historical_development"]["correct"] == 7
    independent = read(RESULTS / "verification.json")
    assert independent["checkpoint_sha256"] == summary["selected_checkpoint_sha256"]
    assert len(independent["validation"]["holds"]) == 18
    assert len(independent["historical"]["holds"]) == 27
    return rows


def read_evaluation(path):
    if not path.exists():
        return None
    value = read(path)
    for key in ["model", "correct", "total", "player_count", "labels", "protocol", "decision", "source"]:
        if key not in value:
            raise ValueError(f"Missing evaluation field {key}")
    if not (0 <= value["correct"] <= value["total"] and value["total"] and value["player_count"]):
        raise ValueError("Invalid final score or performer count")
    return value


def prepare_photos():
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("G", "Am", "D"):
        target = WORK / f"frame-{name}.jpg"
        source = ROOT / "data/recorded_strums/clips" / f"{name}_strum1.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", "0.80", "-i", str(source),
                        "-frames:v", "1", "-vf", "scale=1280:-2", str(target)], check=True)
    image = Image.open(WORK / "frame-D.jpg").convert("RGB")
    w, h = image.size
    box = tuple(round(n * (w if i % 2 == 0 else h)) for i, n in enumerate((.45, .20, .92, .85)))
    region = image.crop(box)
    padded = Image.new("RGB", (224, 224), (124, 116, 104))
    region.thumbnail((224, 224), Image.Resampling.BILINEAR)
    padded.paste(region, ((224 - region.width) // 2, (224 - region.height) // 2))
    padded.save(WORK / "input-D.png")
    ImageDraw.Draw(image).rectangle(box, outline="#ffd282", width=7)
    image.save(WORK / "region-D.jpg", quality=94)
    for name, target, size, center in [
        ("G", "cover", (708, 720), (.70, .50)),
        ("Am", "challenge", (665, 410), (.75, .56)),
    ]:
        im = Image.open(WORK / f"frame-{name}.jpg").convert("RGB")
        ImageOps.fit(im, size, method=Image.Resampling.LANCZOS, centering=center).save(WORK / f"{target}.jpg", quality=92)
    for filename, url in (("website-qr.png", SITE), ("challenge-qr.png", SITE + "/?take=take-05#challenge")):
        qr=QrCodeWidget(url).qr
        qr.make()
        modules=qr.getModuleCount()
        scale=12
        code=Image.new("RGB",((modules+8)*scale,(modules+8)*scale),"white")
        grid=ImageDraw.Draw(code)
        for y in range(modules):
            for x in range(modules):
                if qr.isDark(y,x):
                    grid.rectangle(((x+4)*scale,(y+4)*scale,(x+5)*scale-1,(y+5)*scale-1),fill="black")
        code.save(WORK/filename)


def font_setup():
    regulars = [Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
                Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    bolds = [Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
             Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    for alias, candidates in [("Body", regulars), ("Bold", bolds)]:
        font = next((f for f in candidates if f.is_file()), None)
        if font is None:
            raise RuntimeError("Install Arial, Liberation Sans or DejaVu Sans for report generation.")
        pdfmetrics.registerFont(TTFont(alias, str(font)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")


def color(value):
    return colors.HexColor(PALETTE.get(value, value))


def write_tagged_pdf(stream, pages, destination):
    """Attach semantic headings, tables, figure descriptions and links to the painted content."""
    stream.seek(0)
    writer = PdfWriter(clone_from=stream)
    writer.pdf_header = "%PDF-1.7"
    name = lambda value: NameObject("/" + value)
    root = DictionaryObject({name("Type"): name("StructTreeRoot")})
    tree = writer._add_object(root)
    document = DictionaryObject({name("Type"): name("StructElem"), name("S"): name("Document"),
                                 name("P"): tree, name("K"): ArrayObject()})
    doc = writer._add_object(document)
    root[name("K")] = doc
    parent_map = {}
    annotation_key = len(pages)

    def add_element(node, parent, page, references):
        nonlocal annotation_key
        element = DictionaryObject({name("Type"): name("StructElem"), name("S"): name(node["role"]),
                                    name("P"): parent, name("Pg"): page.indirect_reference})
        ref = writer._add_object(element)
        children = ArrayObject()
        if "mcid" in node:
            i = node["mcid"]
            references[i] = ref
            children.append(NumberObject(i))
        if "alt" in node:
            element[name("Alt")] = TextStringObject(node["alt"])
        if "scope" in node:
            element[name("A")] = DictionaryObject({name("O"): name("Table"), name("Scope"): name(node["scope"])})
        for index in node.get("annotations", []):
            annotation = page["/Annots"][index]
            annotation.get_object()[name("StructParent")] = NumberObject(annotation_key)
            annotation.get_object()[name("Contents")] = TextStringObject(node["alt"])
            parent_map[annotation_key] = ref
            annotation_key += 1
            children.append(DictionaryObject({name("Type"): name("OBJR"), name("Obj"): annotation}))
        for child in node.get("children", []):
            children.append(add_element(child, ref, page, references))
        # A single visual label can span multiple lines, each with its own clickable box.
        linked_boxes = {}
        for index in node.get("link_range", []):
            target = str(page["/Annots"][index].get_object()["/A"]["/URI"])
            linked_boxes.setdefault(target, []).append(index)
        for target, boxes in linked_boxes.items():
            link = {"role": "Link", "annotations": boxes, "alt": node["link_labels"].get(target, target)}
            children.append(add_element(link, ref, page, references))
        element[name("K")] = children
        return ref

    for i, (page, nodes) in enumerate(zip(writer.pages, pages, strict=True)):
        page[name("StructParents")] = NumberObject(i)
        page[name("Tabs")] = name("S")
        references = {}
        section = {"role": "Sect", "children": nodes}
        document[name("K")].append(add_element(section, doc, page, references))
        parent_map[i] = ArrayObject(references[j] for j in range(len(references)))
    numbers = ArrayObject()
    for key, value in sorted(parent_map.items()):
        numbers.extend((NumberObject(key), value))
    root[name("ParentTree")] = writer._add_object(DictionaryObject({name("Nums"): numbers}))
    root[name("ParentTreeNextKey")] = NumberObject(annotation_key)
    writer.root_object[name("StructTreeRoot")] = tree
    writer.root_object[name("MarkInfo")] = DictionaryObject({name("Marked"): BooleanObject(True)})
    writer.root_object[name("ViewerPreferences")] = DictionaryObject({name("DisplayDocTitle"): BooleanObject(True)})
    writer.write(destination)


class Report:
    def __init__(self):
        self.stream = io.BytesIO()
        self.pdf = canvas.Canvas(self.stream, pagesize=letter, pageCompression=1, lang="en-US", pdfVersion=(1, 7))
        self.pdf.setTitle("Fret – video to guitar chord tabs")
        self.pdf.setAuthor("Amiel Shah, Sachith Mankala and Will Sanz")
        self.pdf.setCreator("Group 26 · CIS 5810")
        self.pdf.setSubject("CIS 5810 final project, Group 26")
        self.page = 0
        self.semantic_pages = []

    def element(self, role, parent=None, **fields):
        node = {"role": role, "children": [], **fields}
        (self.semantic_pages[-1] if parent is None else parent["children"]).append(node)
        return node

    @contextmanager
    def mark(self, role=None, parent=None, **fields):
        node = None
        if role:
            node = self.element(role, parent, mcid=self.mcid, **fields)
            self.pdf.addLiteral(f"/{role} <</MCID {self.mcid}>> BDC")
            self.mcid += 1
        else:
            self.pdf.addLiteral("/Artifact BMC")
        try:
            yield node
        finally:
            self.pdf.addLiteral("EMC")

    def rect(self, x, t, w, h, fill):
        self.pdf.setFillColor(color(fill))
        with self.mark():
            self.pdf.rect(x, PAGE_H-t-h, w, h, stroke=0, fill=1)

    def line(self, x, t, x2, fill="rule"):
        self.pdf.setStrokeColor(color(fill))
        self.pdf.setLineWidth(.65)
        with self.mark():
            self.pdf.line(x, PAGE_H-t, x2, PAGE_H-t)

    def text(self, x, t, value, size=10, face="Body", fill="ink", role="P"):
        self.pdf.setFillColor(color(fill))
        self.pdf.setFont(face, size)
        with self.mark(role):
            self.pdf.drawString(x, PAGE_H-t-size, value)

    def para(self, x, t, w, body, size=10.4, leading=14.6, fill="ink", face="Body"):
        style = ParagraphStyle("body", fontName=face, fontSize=size, leading=leading, textColor=color(fill),
                               splitLongWords=False, allowWidows=False, allowOrphans=False)
        p = Paragraph(body, style)
        _, h = p.wrap(w, PAGE_H)
        first_link = self.pdf._annotationCount - self.annotation_base
        with self.mark("P") as node:
            p.drawOn(self.pdf, x, PAGE_H-t-h)
        node["link_labels"] = {unescape(url): unescape(re.sub("<[^>]*>", "", label))
                               for url, label in re.findall(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', body)}
        node["link_range"] = range(first_link, self.pdf._annotationCount - self.annotation_base)
        return t+h

    def photo(self, path, x, t, w, h, description, center=(.5, .5)):
        im = ImageOps.fit(Image.open(path).convert("RGB"), (round(w*3),round(h*3)),
                          method=Image.Resampling.LANCZOS, centering=center)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=87, optimize=True)
        buf.seek(0)
        with self.mark("Figure", alt=description):
            self.pdf.drawImage(ImageReader(buf), x, PAGE_H-t-h, w, h)

    def start(self, title=None):
        if self.page:
            self.pdf.showPage()
        self.page += 1
        self.mcid = 0
        self.annotation_base = self.pdf._annotationCount
        self.semantic_pages.append([])
        anchor=f"section-{self.page}"
        self.pdf.bookmarkPage(anchor)
        self.pdf.addOutlineEntry(title or "Fret, project summary and team",anchor,level=0)
        self.rect(0,0,PAGE_W,PAGE_H,"paper")
        self.text(44,29,"FRET",11,"Bold","green",role=None)
        self.text(87,29,"CIS 5810     GROUP 26",9.5,"Body","muted",role="P" if self.page == 1 else None)
        self.line(44,51,568)
        self.line(44,747,568)
        self.text(44,756,"Final project report    /    Fall 2026",8.8,"Body","muted",role=None)
        self.text(553,756,str(self.page).rjust(2,"0"),8.8,"Bold","muted",role=None)
        if title:
            self.text(44,70,title,27,"Bold",role="H1")

    def section(self, top, title):
        self.text(44,top,title,15.2,"Bold","green",role="H2")
        return top+25

    def table(self, top, data, widths, heights=None, right=()):
        y=top
        table_node = self.element("Table")
        for ri,row in enumerate(data):
            row_node = self.element("TR", table_node)
            h=heights[ri] if heights else 28
            self.rect(44,y,sum(widths),h,"ink" if ri==0 else ("light" if ri%2 else "paper"))
            x=44
            for j,(entry,w) in enumerate(zip(row,widths)):
                size=9.25 if ri==0 else 10
                style=ParagraphStyle("cell", fontName="Bold" if ri==0 or j==0 else "Body",
                                     fontSize=size, leading=size+2.2, textColor=color("white" if ri==0 else "ink"),
                                     alignment=TA_RIGHT if j in right else TA_LEFT)
                obj=Paragraph(escape(str(entry)),style)
                _, used=obj.wrap(w-16,h)
                if used>h-5:
                    raise ValueError(f"Table cell needs more space: {entry}")
                cell_role = "TH" if ri == 0 or j == 0 else "TD"
                scope = {"scope":"Column" if ri == 0 else "Row"} if cell_role == "TH" else {}
                with self.mark(cell_role, row_node, **scope):
                    obj.drawOn(self.pdf,x+8,PAGE_H-y-(h+used)/2)
                x+=w
            y+=h
        self.line(44,y,44+sum(widths))
        return y

    def save(self):
        self.pdf.save()
        write_tagged_pdf(self.stream, self.semantic_pages, OUT / "Group26_Final_Project_Report.pdf")


def linked(label, url):
    return f'<a href="{escape(url)}" color="#195d47"><u>{escape(label)}</u></a>'


def build_report(scores, final):
    r = Report()
    w=524
    r.start()
    r.text(44,68,"Fret",48,"Bold",role="H1")
    r.text(46,130,"Video-to-guitar chord tabs",23)
    r.photo(WORK/"frame-G.jpg",44,183,w,207,"Will holds a G major shape on an acoustic guitar.",(.65,.56))
    r.text(44,398,"Will’s G major recording. The fretting hand provides the visual input.",9,"Body","muted")
    y=r.section(441,"Problem and audience")
    y=r.para(44,y,w,"Beginning and intermediate guitarists often pause a lesson to work out what the fretting hand is doing. Fret turns a clear recording into a timed, editable chord sheet. A learner can replay a section, correct its chord and export reference fingerings for practice. The supported setup uses standard tuning, no capo and a roughly stationary view of the fretting hand.")
    y=r.section(y+19,"Summary")
    summary=("We compared three changes to the same MobileNetV2 training recipe after the November 20 midterm. "
             "Staged fine-tuning gained one correct hold on each of two random seeds. The website baseline led that candidate on both development benchmarks. ")
    if final:
        summary += f"On the independent evaluation, {escape(final['model'])} recognized {final['correct']} of {final['total']} chord holds ({100*final['correct']/final['total']:.1f}%)."
    else:
        summary += "The proposed 75% accuracy target requires a separate, performer-disjoint evaluation. The completed development benchmarks cannot establish it."
    y=r.para(44,y,w,summary)
    y+=16
    r.line(44,y,568)
    y+=13
    for name,email,_ in TEAM:
        r.text(44,y,name,10,"Bold");r.text(179,y,email,10);y+=18
    assert y<744

    r.start("How a video becomes a chord sheet")
    y=r.para(44,116,w,"The interface asks the learner to select the fretting hand and nearby neck. It samples five RGB frames per second and pads each crop to 224 × 224 pixels. The crop preserves finger position relative to the neck. The classifier uses the picture alone.")
    r.photo(WORK/"region-D.jpg",44,y+16,335,140,"A box encloses the fretting hand and guitar neck in a D major recording.",(.52,.53))
    r.photo(WORK/"input-D.png",419,y+16,140,140,"The same selected region padded to a square without stretching the guitar neck.")
    r.text(44,y+163,"D major, with the selected hand region outlined",8.8,"Body","muted")
    r.text(419,y+163,"Padded classifier input",8.8,"Body","muted")
    y+=198
    y=r.para(44,y,w,"The nine-chord website baseline combines an eight-chord MobileNetV2 with an F-specific route. Its maximum output score must reach 0.40 for a known chord. The timeline needs two matching known samples to accept a change and places the boundary at the first sample. An unknown result clears the chord immediately. Each chord links to a standard reference fingering and a playback time.")
    y=r.section(y+17,"What the baselines established")
    y=r.table(y,[["Initial approach","Correct","Evaluation unit"],["Hand landmarks","5/63","Supplied images"],
                 ["Intensity features","46/63","Same supplied images"],["Intensity and edge density, 3-NN","48/63","Same supplied images"]],
              [242,85,197],right=(1,))
    y=r.para(44,y+11,w,"These images had already been inspected. A separate background-only control scored 48/48 on frames cut from the same recordings. This motivated keeping whole performers and recordings together in subsequent comparisons.",size=10)
    y=r.section(y+17,"What we carried forward from the midterm")
    y=r.para(44,y,w,"The C/G/D hand-geometry model recognized 25/30 tutorial holds over three chords. On nine chords, the website baseline recognized 15/27 holds from three performers. A separate unreleased ConvNeXt model reached 17/27 on those same known holds. Each result keeps its original vocabulary and denominator.")
    y=r.para(44,y+8,w,"The neural implementation uses "+
             linked("Torchvision MobileNetV2","https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html")+
             " for training and "+linked("ONNX Runtime Web","https://onnxruntime.ai/docs/tutorials/web/")+" for browser inference.",size=9.2,fill="muted")
    assert y<741

    r.start("Three post-midterm training experiments")
    y=r.para(44,116,w,"We held the architecture, ImageNet initialization, RGB input size and ten outputs fixed. The classes were G, C, D, A, E, Em, Am, Dm, F and unknown. The reference set contained 224 labeled holds from nine players. Balanced sampling selected by chord, player and hold to limit the influence of adjacent frames.")
    y=r.section(y+15,"One score per sustained chord")
    y=r.para(44,y,w,"Two validation players each performed all nine chords. We averaged the frame probabilities within each hold and counted the hold once, including wrong and unknown outcomes. We used these 18 holds to choose checkpoints. Earlier research models had already seen these sources. The historical 27 holds were a separate, previously exposed development check.",size=10.25)
    y+=14
    names=["Website baseline","Reference","10   Add reviewed data","11   Normalize lighting","12   Stage fine-tuning","Reference repeat","12   Schedule repeat"]
    data=[["Training condition","Seed","Jared","YB","Total","Macro F1"]]
    for name,row in zip(names,scores):
        data.append([name,row["Seed"],row["Jared"],row["YBPlaysMusic"],row["Correct"],f"{row['Macro F1']:.3f}"])
    y=r.table(y,data,[188,49,61,57,75,94],[25]+[24]*7,right=(1,2,3,4,5))
    y=r.para(44,y+9,w,"Macro F1 averages the per-chord F1 scores across the nine target chords. Both validation players had one hold per class.",size=9.2,leading=12.5,fill="muted")
    y=r.para(44,y+15,w,"<b>10. More training examples.</b> Thirty reviewed holds from four additional players raised the training set to 254 holds. The correct count stayed at 3/18 and macro F1 rose from 0.089 to 0.136.",size=10.2)
    y=r.para(44,y+9,w,"<b>11. Normalize crop brightness.</b> We centered each crop’s mean brightness on the expanded data. Jared improved to 3/9 while YB fell to 0/9. The overall count stayed at 3/18.",size=10.2)
    y=r.para(44,y+9,w,"<b>12. Change the training schedule.</b> A validation-loss tiebreak selected the original 224 holds with standard normalization. We trained the classifier head, then the last feature blocks, then the full network. Over a 24-epoch budget, validation selected epochs 11 and 12 for the two seeds. Both recognized 4/18 holds.",size=10.2)
    y=r.para(44,y+12,w,"Six fits ran on a hosted Google Colab Tesla T4. Independent inference from the selected seed-581 checkpoint reproduced all 45 decisions across both evaluation sets.",size=9.6,fill="muted")
    assert y<744

    r.start("What the evaluations support")
    y=r.para(44,117,w,"On the same 27 historical holds, staged training recognized 7/27 (25.9%) and the website baseline recognized 15/27 (55.6%). On its 18 validation holds, the staged model recognized both G holds, one A and one F. It missed every C, D, E, Em, Am and Dm. A single additional correct chord therefore overstates the breadth of its improvement.")
    y=r.section(y+17,"Independent evaluation and the 75% target")
    if final:
        y=r.para(44,y,w,f"<b>{escape(final['model'])} recognized {final['correct']}/{final['total']} holds ({100*final['correct']/final['total']:.1f}%).</b> The evaluation covered {final['player_count']} performers and {len(final['labels'])} chord labels. {escape(final['protocol'])}")
        y=r.para(44,y+7,w,escape(final["decision"]))
        if final.get("breakdown"):
            y=r.para(44,y+7,w,escape(final["breakdown"]),size=9.7)
    else:
        y=r.para(44,y,w,"We froze 60 holds from three new teaching channels before scoring. Each instructor played each chord twice. Nine chords yield 54 holds and require 41 correct for 75%. The six B minor performances bring the ten-chord threshold to 45 of 60. Both model scores are pending.")
    y=r.section(y+20,"What a learner sees when the model misses")
    r.photo(OUT/"assets/g-major-demo-reveal.png",44,y,231,123,"Quiz result. The guitarist played G major, the participant guessed G major, and the website model predicted E minor.")
    yy=r.para(290,y,278,"In the pictured round, a guess of G major matched Will’s chord. The website baseline chose E minor in every sampled frame, while staged training chose G. On his A minor recording, the website chose A minor and staged training chose A major.",size=10)
    yy=r.para(290,yy+7,278,"The quiz reveals the recorded chord and each prediction. In the upload workspace, a player can seek to a segment and correct its label. All five demo takes come from one player.",size=9.8)
    y=max(y+128,yy)
    y=r.section(y+12,"Lessons and future work")
    y=r.para(44,y,w,"<b>Balance the physical examples.</b> In the original training set, G had 60 holds and E had five. Drawing classes equally cannot create new fingerings, camera angles or people. Adding identifiable performers for the weak chords is a better test of data coverage than extracting more frames from an existing hold.")
    y=r.para(44,y+9,w,"<b>Test framing separately.</b> Anand, Menta and Cortez used a learned fretboard detector and reported 88.07% on 218 five-chord test images. Their experiment adjusting each image’s brightness motivated iteration 11. A paired comparison of hand-only and fretboard-aware crops on the same players would isolate framing. Kristian et al. reported 83% on 115 examples across 14 classes. Both studies used different recordings and evaluation units.")
    y=r.para(44,y+10,w,f"{linked('Anand et al., Can a Camera Read Your Chord?',PAPER)}     {linked('Kristian et al., ECTI-CIT (2024)',ECTI)}",size=9.3)
    assert y<742

    expanded_path = ROOT/"results/award_training_2026_12_03/inputs.json"
    if expanded_path.is_file():
        expanded = read(expanded_path)
        train = expanded["counts"]["train"]
        holdout = expanded["counts"]["validation"]
        r.start("Expanding the vocabulary to B minor")
        y=r.para(44,117,w,"The original website recognizes nine chord labels and an unknown state. B minor adds a common shape that typically uses a barre. To test the larger vocabulary, we prepared an eleven-output training set containing ten named chords plus unknown and pinned the saved eight-chord MobileNetV2 backbone from the existing website.")
        y=r.section(y+16,"Where the training examples came from")
        y=r.table(y,[["Source pool","Training images","Examples included"],
                     ["Project recordings",f"{train['images_by_pool']['project']:,}","Previously labeled project data, including explicitly identified B minor examples"],
                     ["Albert annotations",train["images_by_pool"]["annotated"],"Hand rectangles from two photographed sessions grouped under one source family"],
                     ["Published photographs",f"{train['images_by_pool']['published']:,}","The original authors’ training split plus individual B minor source photos"],
                     ["Total",f"{train['fields']:,}",f"{train['groups']:,} labeled hold or photo groups"]],[131,99,294],[26,40,40,40,31],right=(1,))
        y=r.para(44,y+13,w,"We incorporated 1,041 training images from Anand, Menta and Cortez’s published five-chord fretboard set and 34 B minor images from dduka’s training split. The source families and hashes accompany the preparation code. The published photo filenames do not identify every performer. The known player labels were checked across splits, but anonymous photographs limit global identity certainty.")
        y=r.para(44,y+8,w,f"{linked('Anand et al. dataset (CC BY-SA 4.0)',ANAND_DATA)}   /   {linked('dduka guitar-chords','https://huggingface.co/datasets/dduka/guitar-chords')}   /   {linked('Albert hand annotations','https://github.com/LincLabUCCS/Albert')}",size=9.2)
        y=r.section(y+18,"How the expanded model is judged")
        y=r.para(44,y,w,f"The development pool contains {holdout['groups']} labeled holds, including three B minor. We registered two 18-epoch recipes starting from the project’s guitar-trained weights, with and without the published photographs. We select on average recall across the ten development chords and break ties by log loss. Only the chosen checkpoint goes to the independent set.")
        if final and final.get("experiment"):
            y=r.para(44,y+12,w,escape(final["experiment"]))
        if final and final.get("supplement"):
            y=r.para(44,y+12,w,escape(final["supplement"]))
        y=r.para(44,y+10,w,"Paul Burke, Jim Snedeker Music and NF studio supplied the independent holds across nine recordings. Five frames cover each stable hold. A reviewer chose the fretting-hand crop for each camera shot before scoring. An image overlap check found no duplicates among 300 test frames and 2,608 development images. Unknown and out-of-vocabulary calls count as errors.",size=9.7,fill="muted")
        y=r.para(44,y+6,w,linked("Frozen test protocol, sources, hashes and overlap review",REPO+"/tree/main/results/award_test_2026_12_03"),size=9.2)
        assert y<742

    r.start("Team, milestones and reproducibility")
    y=r.section(124,"Project milestones")
    y=r.table(y,[["When","Milestone"],["Through Nov 9","Built image and geometry baselines, trained eight-chord classifiers and implemented upload and export."],["Nov 9–20","Added F, established the 27-hold benchmark and submitted the midterm describing iterations 1–9."],["Dec 3","Completed the six Colab fits, independently reloaded the selected checkpoint and prepared recorded examples."],["Dec 6","Demo day. Five-minute presentation with all three teammates and time for questions."],["Dec 10","Final report, code, demonstration video and slides due on Gradescope."]],[115,409],[26,39,39,39,36,36])
    y=r.section(y+18,"Member duties")
    for name,email,role in TEAM:
        y=r.para(44,y,w,f"<b>{escape(name)}</b>   {escape(role)}.",size=10.3)+4
    y=r.section(y+12,"Supporting materials")
    y=r.para(44,y,w,"The code includes the browser workflow, training recipes and machine-readable run results. The training notebook records the accelerator and checkpoint decisions. The recorded-clip notebook includes five playable team recordings and their saved predictions. The demo video provides a playback fallback.")
    y=r.para(44,y+9,w,"    /    ".join([linked('Project code',REPO),linked('Website',SITE),linked('Executed training notebook',TRAIN),linked('Recorded-clip notebook',REPLAY)]),size=9.7)
    y=r.section(y+16,"AI assistance")
    y=r.para(44,y,w,"The team used OpenAI Codex to help research related work, implement training and evaluation code, run comparisons, create website and notebook components, and draft the report and slides. The project includes AI-generated code and prose directly. Reported counts come from saved predictions, experiment receipts and the submitted midterm. The five illustrative performances come from Will’s recordings.")
    assert y<741
    r.save()


def build_notes(final):
    verdict = (f"On the independent test, {final['model']} recognized {final['correct']} of {final['total']} "
               f"holds. {final['decision']}") if final else (
        "Our frozen test has sixty holds from three new instructors. Seventy-five percent takes forty-five correct on ten chords or forty-one of fifty-four on nine. Both scores are pending.")
    script = [
        ("0:00–0:25", "Will", "Fret",
         "Imagine learning a song from a guitar video. You hear the change, rewind, pause, and still cannot quite see which strings the player is pressing. We built Fret to follow the fretting hand and turn that recording into a chord sheet you can replay and edit. First, we want your guess.",
         "Show the cover and advance to the audience challenge."),
        ("0:25–1:15", "Amiel", "Ask the audience",
         "Watch this player form one chord. Who thinks it is A major? A minor? E minor? Here is a clue if you would rather use the fingering. From the lowest string up, it goes muted, open, two, two, one, open. It is A minor. On this team recording, the website baseline picked A minor and the staged model picked A major. You could use the sound. Both models received only pictures of the hand.",
         "Show the QR code to open the same challenge on phones. Play the A minor clip, collect votes and allow five seconds before revealing. The pre-recorded fallback reveals at 0:16."),
        ("1:15–2:05", "Sachith", "Follow one video frame",
         "Here is how one picture becomes a prediction. The player selects a region containing the fretting hand and the nearby guitar neck. Five times a second, the browser crops that area, fits it inside a square and runs MobileNetV2. Look at this example. Will played D major, but the baseline chose D minor. The last finger changes the chord. We preserve uncertainty with an unknown output. Two matching known samples establish a change in the timeline. The displayed diagram is a common fingering a learner can try.",
         "Point to the hand box, the square input and the predicted label in that order."),
        ("2:05–3:10", "Sachith", "Explain the three iterations",
         "At midterm we had nine chord labels. For these three experiments we held the architecture and ImageNet initialization fixed. Each validation guitarist played every chord once, so this table counts eighteen sustained holds. First, we added thirty reviewed holds from four more training players. The total stayed at three. Next, we adjusted each crop for brightness. That helped one guitarist and hurt the other. Finally we trained the classifier head first, then the last blocks, and finally the full network. That picked up one additional hold. We repeated the reference and the schedule with another random seed and got the same totals. The website baseline recognized five of the same eighteen. These players helped us choose checkpoints.",
         "Trace the four training rows. Six model fits ran on Colab’s Tesla T4. Hand off to Will."),
        ("3:10–4:20", "Will", "Show the correction",
         "Let’s try the G recording. Listen once and watch the hand near the nut. This time the website baseline called it E minor. Every sampled frame agreed with that wrong answer. The staged model did recognize G. This is what the learner can do about a mistake. I can seek straight to the segment, set the chord to G, replay it and export the chord sheet. The quiz replays saved decisions. The upload workspace runs inference in the browser on the video you choose.",
         "Play the G example, take one guess, reveal, then correct a segment in the workspace and open the export. If the site stalls, play the local MP4 from 0:27, or show its export sequence from 1:09."),
        ("4:20–5:00", "Amiel, then Will", "Close and take questions",
         "Amiel: A hundred frames of one person holding a chord are still one performance. That is why we count distinct holds and keep track of who played them. "
         + verdict +
         " Will: Scan to try a recorded example or upload your own guitar video. You can replay and edit the chord sheet. What would you like us to show again?",
         "Amiel states the evaluation, then Will closes. Reserve the remaining divisional minute for questions."),
    ]
    notes="# Fret demo-day speaking guide\n\nThe divisional slot allows six minutes including questions. The six cues below use five minutes, with one minute left for questions. Open the website, editable deck, slide PDF and backup video before screen sharing.\n"
    for timing,name,title,speech,cue in script:
        notes += f"\n## {timing}  {name} — {title}\n\n{speech}\n\n*Presenter cue.* {cue}\n"
    notes += (
        "\n## Playback backup\n\nPlay the [local MP4](Fret_Demo_Backup.mp4) with computer sound shared. The A minor reveal is at 0:16, "
        "the G major reveal at 0:35, the training comparison at 0:55 and the upload workflow at 1:09. "
        "The [captions](Fret_Demo_Captions.vtt) and [transcript](Fret_Demo_Transcript.txt) cover the spoken narration and guitar strums. "
        "The [slide PDF](Group26_Demo_Slides.pdf) opens offline.\n"
        "\n## Participation\n\nAll three members speak. Each presenter should evaluate the other teams in the division "
        "and complete the award ballot after the final round. Ask a question at another demo, such as how results changed "
        "when the team tested a new person or scene.\n"
    )
    notes += f"\n[First audience recording]({SITE}/?take=take-05#challenge) · [G recording]({SITE}/?take=take-01#challenge) · [Recorded Colab examples]({REPLAY}) · [Colab training]({TRAIN})\n"
    (OUT/"Demo_speaking_guide.md").write_text(notes)
    (WORK/"speaking.json").write_text(json.dumps(script,ensure_ascii=False,indent=2))
    (WORK/"release-for-slides.json").write_text(json.dumps(final,ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", type=Path, default=OUT/"final_evaluation.json")
    args=cli.parse_args()
    scores=check_scores()
    final=read_evaluation(args.evaluation)
    font_setup()
    prepare_photos()
    build_report(scores,final)
    build_notes(final)
    print(OUT/"Group26_Final_Project_Report.pdf")
