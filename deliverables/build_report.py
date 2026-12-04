"""Build the course report, art and speaker script from the project's scored runs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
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
TEN_TRAIN = "https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB"
HEAD_TRAIN = "https://colab.research.google.com/drive/134KP090bgo3cD4gVhF9btAXZoNKoP5lk"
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
TEST_DIR = ROOT / "results/award_test_2026_12_03"
TEN_TRAIN_DIR = ROOT / "results/award_training_2026_12_03"
CONFIRM_DIR = ROOT / "results/award_confirmation_2026_12_03"
HEAD_DIR = ROOT / "results/award_followup_2026_12_03"
LABELS = ("G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "Bm")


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


def read_evaluation(folder):
    confirmation = (folder / "decision.json").is_file()
    if confirmation:
        receipt = read(folder / "decision.json")
        decision = dict(candidate="source-balanced-head", checkpoint_sha256=receipt["head_sha256"],
                        manifest_sha256=receipt["manifest_sha256"], full_correct=receipt["candidate"],
                        full_total=receipt["total"], core_correct=receipt["candidate_core"], core_total=receipt["core_total"],
                        control_full_correct=receipt["control"], control_core_correct=receipt["control_core"],
                        eligible_for_browser_release=receipt["passes_confirmation"], confirmation_only=True)
        if receipt["target"] != required(receipt["total"]):
            raise ValueError("Unexpected confirmation target.")
    else:
        decision = read(folder / "release-decision.json")
    candidate = read(folder / (decision["candidate"] + "-score.json"))
    website = read(folder / "website-baseline-score.json")
    evidence_url = REPO + "/tree/main/" + folder.relative_to(ROOT).as_posix()
    freeze = read(folder / "freeze.json")
    manifest = read(folder / "manifest.json")
    if hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() != freeze["manifest_sha256"]:
        raise ValueError("The source manifest changed after the study was frozen.")
    if not (candidate["manifest_sha256"] == website["manifest_sha256"] == decision["manifest_sha256"]
            == freeze["manifest_sha256"] and candidate["weights_sha256"] == decision["checkpoint_sha256"]):
        raise ValueError("The score receipts do not match the frozen test or selected checkpoint.")
    def example_keys(record):
        return {(v["player"], v["hold"], v["truth"]) for v in record["holds"]}
    expected = {(v["player"], v["id"], v["chord"]) for v in manifest["holds"]}
    if example_keys(candidate) != expected or example_keys(website) != expected or len(expected) != freeze["holds"]:
        raise ValueError("The candidate and website must cover every one of the same frozen holds.")
    for record, prefix in ((candidate, ""), (website, "control_")):
        for section, key in (("ten_chords", "full"), ("original_nine", "core")):
            rows = [r for r in record["holds"] if section == "ten_chords" or r["truth"] != "Bm"]
            correct = sum(r["truth"] == r["predicted"] for r in rows)
            if correct != decision[prefix + key + "_correct"] or correct != record[section]["correct"] or len(rows) != record[section]["total"]:
                raise ValueError("A reported aggregate differs from its per-hold decisions.")
            for field, dimension in (("truth", "by_chord"), ("player" if confirmation else "performer", "by_player")):
                totals = Counter(r[field] for r in rows)
                hits = Counter(r[field] for r in rows if r["truth"] == r["predicted"])
                verified = {name:[hits[name], n] for name, n in totals.items()}
                if verified != record[section][dimension]:
                    raise ValueError(f"The {dimension} breakdown differs from the saved predictions.")
    for name in ("by_chord", "by_player"):
        if {k:n for k,(_,n) in candidate["ten_chords"][name].items()} != {k:n for k,(_,n) in website["ten_chords"][name].items()}:
            raise ValueError("The model breakdowns use different denominators.")
    replay = None
    if confirmation and (folder / "reproduction.json").exists():
        replay = read(folder / "reproduction.json")
        if replay["remote_decision"] != receipt or any(
                replay["models"][which]["identical_decisions"] != freeze["holds"]
                for which in ("source-balanced-head", "website-baseline")):
            raise ValueError("The local replay differs from the hosted confirmation decisions.")
    return dict(decision=decision, candidate=candidate, website=website, freeze=freeze, source=evidence_url, people=manifest["players"], replay=replay,
                labels=[c for c in LABELS if c in candidate["ten_chords"]["by_chord"]],
                player_ids=sorted({r["player"] for r in candidate["holds"]}))


def read_training(folder):
    records = []
    for name in ("guitar-warm-start", "published-fretboards"):
        matches = list(folder.rglob(name + ".json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one saved training receipt for {name}, found {len(matches)}.")
        item = read(matches[0])
        if item["recipe"] != name or len(item["history"]) != 18 or item["hardware"]["provider"] != "Google Colab":
            raise ValueError("The two registered fits must be complete Colab runs.")
        records.append(item)
    return records


def read_head_training(evaluation):
    fit = read(HEAD_DIR/"training.json")
    protocol = read(HEAD_DIR/"preregistration.json")
    photos = read(HEAD_DIR/"source_photos.json")
    if (fit["head_sha256"] != evaluation["decision"]["checkpoint_sha256"]
            or fit["code_sha256"] != protocol["training_code_sha256"]
            or fit["supplement_sha256"] != photos["archive_sha256"]
            or fit["confirmation_used_for_selection"] or fit["provider"] != "Google Colab"
            or fit["additional_fields"] != photos["images"]):
        raise ValueError("The head or its training receipt differs from the registered confirmation.")
    if fit["train_fields"] != read(TEN_TRAIN_DIR/"inputs.json")["counts"]["train"]["fields"] + fit["additional_fields"]:
        raise ValueError("The final training image count does not match the two input packages.")
    if fit["label_order"] != list(LABELS) + ["unknown"] or fit["development_holds"] != protocol["development_holds"]:
        raise ValueError("The fit uses an unexpected vocabulary or development cohort.")
    return fit


def score_text(count, total):
    return f"{count}/{total} ({100*count/total:.1f}%)"


def required(total):
    return (3*total + 3) // 4


def release_line(decision):
    if decision["eligible_for_browser_release"]:
        if decision.get("confirmation_only"):
            return "The new head passed the confirmation gate. The original 60-hold and browser checks still govern release."
        return "The selected model met the registered release criteria."
    return "The website keeps its nine-chord model."


def prepare_photos():
    WORK.mkdir(parents=True, exist_ok=True)
    for name, take_id in (("G", "take-01"), ("Am", "take-05"), ("D", "take-03")):
        target = WORK / f"frame-{name}.jpg"
        source = ROOT / "data/recorded_strums/clips" / f"{name}_strum1.mp4"
        if not source.is_file():
            web = ROOT / "web"
            clip = next(c for c in read(web / "demo-media/manifest.json")["clips"]
                        if c["id"] == take_id and c["truth"] == name)
            source = web / clip["video"].lstrip("/")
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


def head_training_page(r, fit):
    photos = read(HEAD_DIR/"source_photos.json")
    roles = photos["counts_by_role"]
    r.start("Fitting a classifier to fixed guitar features")
    w = 524
    y = r.para(44,116,w,"The first ten-chord candidate labeled 29 of 60 holds F. Both of its comparison recipes had selected epoch three, before any convolutional block was unfrozen. We therefore kept the existing guitar-trained MobileNetV2 feature extractor fixed and trained a new linear classifier for ten chords plus unknown.")
    y = r.section(y+17,"Which examples trained the final head?")
    y = r.para(44,y,w,f"The Colab {escape(fit['accelerator'])} encoded {fit['train_fields']:,} training images. The previous package supplied {fit['train_fields']-fit['additional_fields']:,}. Of the {fit['additional_fields']} additional fields, {roles['new']} came from new source photos and {roles['replay']} revisited examples from the backbone’s earlier training sources. Anonymous collections received one source vote.")
    y = r.para(44,y+8,w,f"We weighted chords equally, then contributors or source collections, then individual holds. Each crop supplied {fit['training_views']} views. We used the original, its mirror and two variations that changed framing and lighting. The feature extractor converted each view to 1,280 values.",size=10.1)
    y = r.section(y+17,"What selected the classifier?")
    y = r.para(44,y,w,f"The selection set contained {fit['development_holds']} previously exposed development holds, combining 21 recent and 27 historical examples. Within each ridge strength, the probability scale minimized hold-level log loss. Across strengths, mean recall over the ten chords and then log loss selected the classifier.",size=10.1)
    rows=[["Ridge strength","Probability scale","Correct development holds","Mean recall"]]
    for trial in fit["trials"]:
        d=trial["development"]
        rows.append([f"{trial['ridge']:g}",f"{trial['scale']:g}",score_text(d["correct"],d["total"]),f"{100*d['balanced_accuracy']:.1f}%"])
    y=r.table(y+12,rows,[110,112,177,125],[26]+[26]*(len(rows)-1),right=(1,2,3))
    best=fit["selected"]
    y=r.para(44,y+12,w,f"Ridge strength {best['ridge']:g} and probability scale {best['scale']:g} advanced. Reloading the stored coefficients reproduced all {fit['development_holds']} development decisions. The new three-instructor confirmation stayed separate from selection.")
    y=r.para(44,y+10,w,linked("Final Colab training notebook",HEAD_TRAIN)+"    /    "+linked("Registered recipe, source photos and training evidence",REPO+"/tree/main/results/award_followup_2026_12_03"),size=9.4)
    assert y<742


def evaluation_page(r, evaluation, number):
    candidate, website = evaluation["candidate"], evaluation["website"]
    decision, freeze = evaluation["decision"], evaluation["freeze"]
    full, core = decision["full_total"], decision["core_total"]
    labels = evaluation["labels"]
    r.start("The first 60 chord holds" if number == 1 else "Confirmation on 30 fresh chord holds")
    w = 524
    sample = (f"Paul Burke, Jim Snedeker Music and NF studio formed {freeze['holds']} chord holds in {freeze['source_recordings']} recordings. We evaluated the guitar warm start."
              if number == 1 else "Michael Hernandez, Piku Attri and Richard Herrejón each formed all ten chords once. Five separate lesson recordings supplied the 30 holds for the source-balanced head.")
    y = r.para(44,116,w,sample+" Before inference, a reviewer fixed a diagram-free hand region for each shot. Five frames from each hold contribute one decision. A top probability below 0.40 gives an unknown, which counts as an error.")
    y = r.section(y+13,"Accuracy on the complete test")
    c, b = candidate["ten_chords"]["by_chord"]["Bm"], website["ten_chords"]["by_chord"]["Bm"]
    model_label = "Guitar warm start" if number == 1 else "Source-balanced head"
    y = r.table(y,[["Chord set",model_label,"Website baseline","75% threshold"],
                   ["Original nine",score_text(decision["core_correct"],core),score_text(decision["control_core_correct"],core),f"{required(core)}/{core}"],
                   ["B minor",score_text(*c),score_text(*b),"Included below"],
                   ["All ten",score_text(decision["full_correct"],full),score_text(decision["control_full_correct"],full),f"{required(full)}/{full}"]],
                [127,146,144,107],[25,28,28,28],right=(1,2,3))
    if number == 1:
        y = r.para(44,y+10,w,f"The candidate recognized {c[0]} additional B minor holds but got {decision['control_core_correct']-decision['core_correct']} fewer of the original nine correct. {release_line(decision)}")
    else:
        y = r.para(44,y+10,w,release_line(decision))
    if candidate.get("holds"):
        y = r.section(y+12,"Correct holds by chord")
        table = [["Model"]+labels]
        for title, record in (("Candidate",candidate), ("Website",website)):
            table.append([title]+[f"{record['ten_chords']['by_chord'][label][0]}/{record['ten_chords']['by_chord'][label][1]}" for label in labels])
        y = r.table(y,table,[109]+[415/len(labels)]*len(labels),[25,25,25],right=tuple(range(1,len(labels)+1)))
        y = r.section(y+12,"Correct holds by instructor")
        players = sorted(candidate["ten_chords"]["by_player"])
        table = [["Instructor",model_label,"Website baseline"]]
        for player in players:
            table.append([evaluation["people"].get(player,player), score_text(*candidate["ten_chords"]["by_player"][player]),
                           score_text(*website["ten_chords"]["by_player"][player])])
        y = r.table(y,table,[177,173,174],[25]+[23]*len(players),right=(1,2))
        mistakes = []
        for model_name, record in (("candidate",candidate), ("website",website)):
            calls = Counter(v["predicted"] for v in record["holds"])
            wrong = Counter(v["predicted"] for v in record["holds"]
                            if v["truth"] != v["predicted"] and v["predicted"] != "unknown")
            if wrong:
                prediction, count = wrong.most_common(1)[0]
                mistakes.append(f"The {model_name} called {calls[prediction]} holds {escape(prediction)}. "
                                f"{count} of those calls were wrong.")
        if mistakes:
            y = r.para(44,y+8,w," ".join(mistakes),size=9.7,leading=13)
    if number == 1:
        y = r.para(44,y+10,w,"All 300 test frames were compared with 2,608 development images. No duplicates were found. Anonymous historical photographs limit certainty about performer identity. These three instructors and camera angles define the scope of this result. Further model selection needs fresh performers for confirmation.",size=9.7,leading=13)
    else:
        lo, hi = candidate["ten_chords"]["wilson95"]
        if candidate["ten_chords"]["wilson95"] == website["ten_chords"]["wilson95"]:
            interval_text = f"Both models have the same descriptive 95% Wilson interval, {100*lo:.1f}% to {100*hi:.1f}%."
        else:
            wl, wh = website["ten_chords"]["wilson95"]
            interval_text = f"Descriptive 95% Wilson intervals run from {100*lo:.1f}% to {100*hi:.1f}% for the head and {100*wl:.1f}% to {100*wh:.1f}% for the website."
        replay_text = f" The local CPU reproduced all {2*full} Colab decisions." if evaluation["replay"] else ""
        y = r.para(44,y+9,w,interval_text+" Repeated holds from three instructors limit inference about other players."+replay_text,size=9.7,leading=13)
    y = r.para(44,y+7,w,linked("Per-hold predictions, recording sources and release decision",evaluation["source"])+
               "    /    "+linked("Fixed sampling protocol",evaluation["source"].replace("/tree/","/blob/")+"/protocol.md"),size=9.1)
    y = r.para(44,y+4,w,("Candidate checkpoint SHA-256  " if number == 1 else "Linear head SHA-256  ")+escape(decision["checkpoint_sha256"]),size=8.3,leading=11,fill="muted")
    assert y < 742


def build_report(scores, evaluations, training, head=None):
    r = Report()
    w=524
    latest = evaluations[-1]
    last = latest["decision"]
    action = release_line(last)
    r.start()
    r.text(44,68,"Fret",48,"Bold",role="H1")
    r.text(46,130,"Video-to-guitar chord tabs",23)
    r.photo(WORK/"frame-G.jpg",44,183,w,207,"Will holds a G major shape on an acoustic guitar.",(.65,.56))
    r.text(44,398,"Will’s G major recording. The fretting hand provides the visual input.",9,"Body","muted")
    y=r.section(441,"Problem and audience")
    y=r.para(44,y,w,"Beginning and intermediate guitarists often pause a lesson to work out what the fretting hand is doing. Fret turns a clear recording into a timed, editable chord sheet. A learner can replay a section, correct its chord and export reference fingerings for practice. The supported setup uses standard tuning, no capo and a roughly stationary view of the fretting hand.")
    y=r.section(y+19,"Summary")
    if head:
        first = evaluations[0]["decision"]
        summary=(f"On 60 held-out holds, our ten-chord guitar warm start recognized {first['full_correct']} and the website recognized {first['control_full_correct']}. "
                 f"We then fitted a new linear classifier on the same MobileNetV2 features. On 30 fresh holds it recognized {score_text(last['full_correct'],last['full_total'])} and the website recognized {score_text(last['control_full_correct'],last['full_total'])}. {action}")
    else:
        summary=(f"Staged fine-tuning gained one correct validation hold on each of two seeds. Two later Colab fits added B minor to the same MobileNetV2. "
                 f"On recordings from {latest['freeze']['players']} new guitar instructors, the ten-chord candidate recognized {last['full_correct']} of {last['full_total']} holds ({100*last['full_correct']/last['full_total']:.1f}%). "
                 f"The website model recognized {last['control_full_correct']} ({100*last['control_full_correct']/last['full_total']:.1f}%). {action}")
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

    r.start("What the early evaluations taught us")
    y=r.para(44,117,w,"On the same 27 historical holds, staged training recognized 7/27 (25.9%) and the website baseline recognized 15/27 (55.6%). On its 18 validation holds, the staged model recognized both G holds, one A and one F. It missed every C, D, E, Em, Am and Dm. A single additional correct chord therefore overstates the breadth of its improvement.")
    y=r.section(y+20,"What a learner sees when the model misses")
    r.photo(OUT/"assets/g-major-demo-reveal.png",44,y,231,123,"Quiz result. The guitarist played G major, the participant guessed G major, and the website model predicted E minor.")
    yy=r.para(290,y,278,"In the pictured round, a guess of G major matched Will’s chord. The website chose E minor in every sampled frame, while the earlier nine-chord staged model chose G. On his A minor recording, the website chose A minor and the staged model chose A major.",size=10)
    yy=r.para(290,yy+7,278,"The quiz reveals the recorded chord and each prediction. In the upload workspace, a player can seek to a segment and correct its label. All five demo takes come from one player.",size=9.8)
    y=max(y+128,yy)
    y=r.section(y+12,"Lessons and future work")
    y=r.para(44,y,w,"<b>Balance the physical examples.</b> In the original training set, G had 60 holds and E had five. Drawing classes equally cannot create new fingerings, camera angles or people. Adding identifiable performers for the weak chords is a better test of data coverage than extracting more frames from an existing hold.")
    y=r.para(44,y+9,w,"<b>Compare like with like.</b> Anand, Menta and Cortez reported 88.07% on 218 five-chord fretboard photos. Given the same images and five choices, the website scored 105/218 (48.2%). Adding the authors’ photos to our training improved 81/218 to 83/218. Some instructors overlap with our training footage. Their brightness experiment motivated iteration 11. Kristian et al. reported 83% on 115 examples across 14 classes.")
    y=r.para(44,y+10,w,f"{linked('Anand et al., Can a Camera Read Your Chord?',PAPER)}     {linked('Kristian et al., ECTI-CIT (2024)',ECTI)}",size=9.3)
    tested_photos = read(TEN_TRAIN_DIR/"published_photo_comparison.json")
    m = tested_photos["models"]
    y=r.section(y+15,"How the models did on the authors’ photographs")
    def photo_score(model, mode):
        result = m[model][mode]
        return score_text(result["correct"],result["total"])
    y=r.para(44,y,w,"On the authors’ 218 labeled photographs, with scores restricted to C, D, Em, F and G, the website recognized "+photo_score("website","five_class_forced_choice")+", our guitar warm start "+photo_score("guitar-warm-start","five_class_forced_choice")+", and the model trained with published photos "+photo_score("published-fretboards","five_class_forced_choice")+". With its native vocabulary and unknown threshold the website scored "+photo_score("website","native_vocabulary")+". Some instructors also appeared in project training footage. Each photo counted once. "+linked("External photo comparison",REPO+"/blob/main/results/award_training_2026_12_03/published_photo_comparison.json"),size=9.9,leading=13.4)
    next_dir = ROOT / "results/award_confirmation_2026_12_03"
    if len(evaluations) == 1 and (next_dir / "freeze.json").is_file():
        next_freeze = read(next_dir / "freeze.json")
        n = next_freeze["holds"]
        y=r.section(y+17,"A separate confirmation cohort")
        y=r.para(44,y,w,f"We reserved {n} separately formed holds from {next_freeze['players']} additional instructors. Each performs every chord once. The new 75% threshold is {required(n)}/{n}. In this report the cohort is frozen and unscored. "+linked("Confirmation protocol",REPO+"/tree/main/results/award_confirmation_2026_12_03"),size=10.15)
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
        y=r.section(y+18,"Which ten-chord recipe advanced?")
        y=r.para(44,y,w,f"Both fits used the project’s guitar-trained weights, the same 18 epochs, and a hosted Google Colab T4. The development set had {holdout['groups']} holds, including three B minor. We chose the best epoch by mean recall across the ten chords, then log loss.")
        warm, published = training
        y=r.table(y+12,[["Training condition","Best epoch","Correct development holds"],
                         ["Guitar warm start",warm["epoch"],score_text(warm["validation"]["correct"],warm["validation"]["total"])],
                         ["Add published fretboard photos",published["epoch"],score_text(published["validation"]["correct"],published["validation"]["total"])]],
                  [233,102,189],[26,29,29],right=(1,2))
        y=r.para(44,y+10,w,"Adding the published photos reduced the development count by one. The guitar warm start won the registered selection rule. We scored that single checkpoint and the existing website model on the same new recordings.",size=10)
        y=r.para(44,y+7,w,linked("Ten-chord training notebook",TEN_TRAIN)+"    /    "+linked("Development receipts and selection rule",REPO+"/tree/main/results/award_training_2026_12_03"),size=9.2)
        assert y<742

    for round_number, evaluation in enumerate(evaluations, 1):
        if round_number == 2 and head:
            head_training_page(r,head)
        evaluation_page(r, evaluation, round_number)

    r.start("Team, milestones and reproducibility")
    y=r.section(124,"Project milestones")
    last_run = "Completed six original fits, two 18-epoch runs and the final linear head on Colab. Scored the two separate held-out cohorts." if head else "Completed six nine-chord and two ten-chord fits on Colab. Scored the frozen 60-hold test and recorded the demo."
    y=r.table(y,[["When","Milestone"],["Through Nov 9","Built image and geometry baselines, trained eight-chord classifiers and implemented upload and export."],["Nov 9–20","Added F, established the 27-hold benchmark and submitted the midterm describing iterations 1–9."],["Dec 3",last_run],["Dec 6","Demo day. Five-minute presentation with all three teammates and time for questions."],["Dec 10","Final report, code, demonstration video and slides due on Gradescope."]],[115,409],[26,39,39,39,36,36])
    y=r.section(y+18,"Member duties")
    for name,email,role in TEAM:
        y=r.para(44,y,w,f"<b>{escape(name)}</b>   {escape(role)}.",size=10.3)+4
    y=r.section(y+12,"Supporting materials")
    y=r.para(44,y,w,"The code contains the browser workflow, training recipes and results. The Colab notebooks document the hardware, checkpoints and five playable team clips. The 102-second demo shows the A minor reveal at 0:16, G at 0:35, training at 0:55 and upload at 1:09. The 60-hold and 30-hold results start at 1:18 and 1:28.")
    y=r.para(44,y+9,w,"    /    ".join([linked('Project code',REPO),linked('Website',SITE),linked('Nine-chord Colab',TRAIN),linked('Ten-chord Colab',TEN_TRAIN),linked('Recorded-clip notebook',REPLAY)]),size=9.7)
    if head:
        y=r.para(44,y+4,w,linked("Final source-balanced Colab",HEAD_TRAIN),size=9.7)
    y=r.section(y+16,"AI assistance")
    y=r.para(44,y,w,"The team used OpenAI Codex to help research related work, implement training and evaluation code, run comparisons, create website and notebook components, and draft the report and slides. The project includes AI-generated code and prose directly. Reported counts come from saved predictions, experiment receipts and the submitted midterm. The five illustrative performances come from Will’s recordings.")
    assert y<741
    r.save()


def build_notes(evaluations, training, head=None):
    latest = evaluations[-1]
    d = latest["decision"]
    n, core_n = d["full_total"], d["core_total"]
    candidate_bm = latest["candidate"]["ten_chords"]["by_chord"]["Bm"]
    pct = 100*d["full_correct"]/n
    control_pct = 100*d["control_full_correct"]/n
    warm, published = training
    verdict = (f"On {n} holds, the ten-chord model recognized {d['full_correct']}, or {pct:g} percent. "
               f"The website recognized {d['control_full_correct']}. The candidate got {candidate_bm[0]} of {candidate_bm[1]} B minor holds. "
               f"On the original nine chords it scored {d['core_correct']} of {core_n} versus the website’s {d['control_core_correct']}. "
               f"The ten-chord target was {required(n)} correct. {release_line(d)}")
    first = evaluations[0]["decision"]
    if head:
        verdict=(f"In the first study the ten-chord warm start recognized {first['full_correct']} of {first['full_total']} holds and the website {first['control_full_correct']}. "
                 f"Three different instructors played the confirmation. The final classifier recognized {d['full_correct']} of {n}, or {pct:g} percent. The website recognized {d['control_full_correct']}. "
                 f"On the original nine chords the counts were {d['core_correct']} and {d['control_core_correct']} of {core_n}. We needed {required(n)} correct on all ten. {release_line(d)}")
    final_fit = (f" Then we held the guitar features fixed and fitted a new classifier on {head['train_fields']:,} training images. We chose it on {head['development_holds']} development holds." if head else "")
    script = [
        ("0:00–0:25", "Will", "Fret",
         "Imagine learning a song from a guitar video. You hear the change, rewind, pause, and still cannot quite see which strings the player is pressing. We built Fret to follow the fretting hand and turn that recording into a chord sheet you can replay and edit. First, we want your guess.",
         "Show the cover and advance to the audience challenge."),
        ("0:25–1:15", "Amiel", "Ask the audience",
         "Watch this player form one chord. Who thinks it is A major? A minor? E minor? Here is a fingering clue. From the lowest string up, it goes muted, open, two, two, one, open. It is A minor. On this team recording, the website baseline picked A minor and our earlier nine-chord staged model picked A major. You could use the sound. Both models received only pictures of the hand.",
         "Show the QR code to open the same challenge on phones. Play the A minor clip, collect votes and allow five seconds before revealing. The pre-recorded fallback reveals at 0:16."),
        ("1:15–2:05", "Sachith", "Follow one video frame",
         "Here is how one picture becomes a prediction. The player selects a region containing the fretting hand and the nearby guitar neck. Five times a second, the browser crops that area, fits it inside a square and runs MobileNetV2. Look at this example. Will played D major, but the baseline chose D minor. The last finger changes the chord. We preserve uncertainty with an unknown output. Two matching known samples establish a change in the timeline. The displayed diagram is a common fingering a learner can try.",
         "Point to the hand box, the square input and the predicted label in that order."),
        ("2:05–3:10", "Sachith", "Explain the three iterations",
         f"Two validation guitarists played nine chords. Adding thirty training holds and adjusting brightness both left the total at three. Gradually unfreezing the network reached four of eighteen on two seeds. The website got five. We kept MobileNetV2 and added B minor. Two more eighteen-epoch Colab fits compared our guitar weights with and without published fretboard photos. The warm start recognized {warm['validation']['correct']} of twenty-one development holds and the extra photos gave {published['validation']['correct']}. Both selected epoch three."+final_fit,
         "Trace the earlier training rows, then introduce the ten-chord study. Hand off to Will."),
        ("3:10–4:20", "Will", "Show the correction",
         "Let’s try the G recording. Listen once and watch the hand near the nut. This time the website baseline called it E minor. Every sampled frame agreed with that wrong answer. The earlier nine-chord staged model did recognize G. I can seek straight to the segment, set the chord to G, replay it and export the sheet. The quiz replays saved decisions. The upload workspace runs inference in the browser on the video you choose.",
         "Play the G example, take one guess, reveal, then correct a segment in the workspace and open the export. If the site stalls, play the local MP4 from 0:27, or show its export sequence from 1:09."),
        ("4:20–5:00", "Amiel, then Will", "Close and take questions",
         "Amiel: "
         + verdict +
         " Will: Scan to try a clip or upload your own recording. Which result would you like us to show again?",
         "Amiel states the evaluation, then Will closes. Reserve the remaining divisional minute for questions."),
    ]
    notes="# Fret demo-day speaking guide\n\nThe divisional slot allows six minutes including questions. The six cues below use five minutes, with one minute left for questions. Open the website, editable deck, slide PDF and backup video before screen sharing.\n"
    for timing,name,title,speech,cue in script:
        notes += f"\n## {timing}  {name} — {title}\n\n{speech}\n\n*Presenter cue.* {cue}\n"
    notes += (
        "\n## Playback backup\n\nPlay the [local MP4](Fret_Demo_Backup.mp4) with computer sound shared. The A minor reveal is at 0:16, "
        "the G major reveal at 0:35, the training comparison at 0:55 and the upload workflow at 1:09. "
        "The 60-hold result starts at 1:18 and the separate 30-hold confirmation at 1:28 in the 102-second video. The [captions](Fret_Demo_Captions.vtt) and [transcript](Fret_Demo_Transcript.txt) cover the spoken narration and guitar strums. "
        "The [slide PDF](Group26_Demo_Slides.pdf) opens offline.\n"
        "\n## Participation\n\nAll three members speak. Each presenter should evaluate the other teams in the division "
        "and complete the award ballot after the final round. Ask a question at another demo, such as how results changed "
        "when the team tested a new person or scene.\n"
    )
    notes += f"\n[First audience recording]({SITE}/?take=take-05#challenge) · [G recording]({SITE}/?take=take-01#challenge) · [Recorded Colab examples]({REPLAY}) · [Ten-chord Colab]({TEN_TRAIN}) · [Full-test evidence]({latest['source']})\n"
    if head:
        notes += f"\n[Original 60-hold study]({evaluations[0]['source']}) · [Final source-balanced Colab]({HEAD_TRAIN})\n"
    (OUT/"Demo_speaking_guide.md").write_text(notes)
    (WORK/"speaking.json").write_text(json.dumps(script,ensure_ascii=False,indent=2))
    slide = dict(title="The nine-chord model stays on the website" if not d["eligible_for_browser_release"] else "The ten-chord model met the release criteria",
                 subtitle=f"{latest['freeze']['players']} new guitar instructors performed {n} separately formed chord holds",
                 metric=f"{pct:g}%",
                 development=f"With B minor, guitar warm start scored {warm['validation']['correct']}/{warm['validation']['total']}. Adding published photos scored {published['validation']['correct']}/{published['validation']['total']}.",
                 comparison=f"The ten-chord candidate recognized {d['full_correct']}/{n}. The website recognized {d['control_full_correct']}/{n} ({control_pct:g}%).",
                 detail=f"On nine chords the candidate scored {d['core_correct']}/{core_n} and the website {d['control_core_correct']}/{core_n}. Reaching 75% on all ten required {required(n)}/{n}.",
                 sources=[latest["source"]])
    if head:
        if d["full_correct"] == d["control_full_correct"]:
            pair_text = f"On the fresh test the head and website each recognized {d['full_correct']}/{n} ({pct:g}%)."
        else:
            pair_text = f"The head recognized {d['full_correct']}/{n} ({pct:g}%) and the website {d['control_full_correct']}/{n} ({control_pct:g}%)."
        if d["core_correct"] == d["control_core_correct"]:
            pair_text += f" Both scored {d['core_correct']}/{core_n} on nine chords."
        slide.update(subtitle="Two held-out studies with three different guitar instructors in each",
                     metric=f"{d['full_correct']} / {n}",
                     development=f"Warm start scored {warm['validation']['correct']}/21, added photos {published['validation']['correct']}/21, and the final head {head['selected']['development']['correct']}/{head['development_holds']} on a larger development set.",
                     comparison=pair_text,
                     detail=f"On the first 60 holds the warm start scored {first['full_correct']}/60 and the website {first['control_full_correct']}/60. The 75% targets were 45/60 and {required(n)}/{n}.",
                     sources=[evaluations[0]["source"],latest["source"],HEAD_TRAIN])
    (WORK/"release-for-slides.json").write_text(json.dumps(slide,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", type=Path, default=TEST_DIR, help="Directory of the original frozen score receipts")
    cli.add_argument("--training", type=Path, default=TEN_TRAIN_DIR, help="Directory containing the two ten-chord Colab run receipts")
    cli.add_argument("--confirmation", type=Path, default=CONFIRM_DIR if (CONFIRM_DIR/"decision.json").is_file() else None, help="Additional receipt directory for a separately frozen set of guitarists")
    args=cli.parse_args()
    scores=check_scores()
    evaluations = [read_evaluation(args.evaluation.resolve())]
    head = None
    if args.confirmation:
        confirmation = read_evaluation(args.confirmation.resolve())
        if (confirmation["freeze"]["manifest_sha256"] == evaluations[0]["freeze"]["manifest_sha256"]
                or set(confirmation["player_ids"]) & set(evaluations[0]["player_ids"])):
            raise ValueError("A separate confirmation needs a different frozen manifest and different performers.")
        evaluations.append(confirmation)
        head = read_head_training(confirmation)
    training = read_training(args.training.resolve())
    selected = max(training, key=lambda run: (run["validation"]["balanced_accuracy"], -run["validation"]["nll"]))
    first = evaluations[0]["decision"]
    if selected["recipe"] != first["candidate"] or selected["weights_sha256"] != first["checkpoint_sha256"]:
        raise ValueError("The first test checkpoint differs from the registered validation winner.")
    font_setup()
    prepare_photos()
    build_report(scores,evaluations,training,head)
    build_notes(evaluations,training,head)
    print(OUT/"Group26_Final_Project_Report.pdf")
