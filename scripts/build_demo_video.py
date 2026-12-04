"""Render the offline Fret walkthrough from team clips, saved predictions and UI captures.

Run on macOS with FFmpeg, Pillow, NumPy and ReportLab installed. A separate
--narrate pass writes the system voice directly to files, without playing sound.
The optional capture directory accepts studio.png and transcribe.png.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from reportlab.graphics.barcode.qr import qrencoder


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "web" / "demo-media"
OUT = ROOT / "deliverables"
SIZE = (1280, 720)
FPS, RATE = 24, 48000
BG, PANEL, LINE = "#191a17", "#262824", "#4b4e43"
PAPER, MUTED, CORAL, GREEN = "#f7f2e7", "#c3c5b8", "#ff7951", "#c2d58e"
URL = "https://guitar-chord-tab-creator.vercel.app/"

SCENES = [
    ("start", [
        ("voice", "Can a camera name the chord you are playing?"),
        ("voice", "We built Fret to turn video of a guitarist's fretting hand into a readable chord chart.")]),
    ("guess", [
        ("voice", "Try a round. Watch the hand, listen to the strum, and choose a chord."),
        ("strum", "take-05"), ("pause", 1.25)]),
    ("hit", [
        ("voice", "The guitarist played A minor. The reference website model also chose A minor."),
        ("voice", "This diagram gives one common fingering. X means muted, and zero means open.")]),
    ("another", [
        ("voice", "Try another recording. Which chord would you pick this time?"),
        ("strum", "take-01"), ("pause", 1.0)]),
    ("miss", [
        ("voice", "This chord was G major. The reference model called it E minor."),
        ("voice", "Every sampled frame gave the same answer. Repetition can make a wrong prediction look convincing.")]),
    ("pipeline", [
        ("voice", "The classifier sees five frames a second. Each crop contains the fretting hand and nearby strings."),
        ("voice", "MobileNet reads the pixels. You can still listen to the original recording.")]),
    ("training", [
        ("voice", "We trained the same network in Google Colab. Two held-out guitarists played nine chords each."),
        ("voice", "The reference training recognized three of eighteen holds. Staged training reached four on both seeds. The website model recognized five.")]),
    ("upload", [
        ("voice", "Upload a clip, select the hand, and create the tabs."),
        ("voice", "Review the chord changes as you play, then export a timed chord sheet.")]),
    ("full_test", [
        ("voice", "Three new guitarists each played ten chords twice. The website recognized eighteen of sixty performances. The model trained to include B minor recognized fifteen."),
        ("voice", "On thirty more performances, our final classifier and the website each recognized twelve. Our goal was seventy-five percent.")]),
    ("visit", [
        ("voice", "Scan to try five team recordings. We measured accuracy on separate guitar footage.")]),
]


def command(args):
    return subprocess.check_output([str(a) for a in args])


def ffmpeg(args):
    return command(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args])


def speech_file(work, message):
    token = hashlib.sha256(("Samantha-176|" + message).encode()).hexdigest()[:16]
    return work / f"voice-{token}.aiff"


def narrate(work):
    for _, events in SCENES:
        for kind, value in events:
            if kind != "voice":
                continue
            dest = speech_file(work, value)
            if not dest.is_file() or dest.stat().st_size < 6000:
                command(["say", "-v", "Samantha", "-r", "176", "-o", dest, value])
            if dest.stat().st_size < 6000:
                raise RuntimeError("The installed speech service returned an empty sound file.")


def pcm(path):
    raw = ffmpeg(["-i", path, "-vn", "-ac", 1, "-ar", RATE, "-f", "s16le", "-"])
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if len(signal) == 0 or np.abs(signal).max() < 10:
        raise ValueError(f"No audible samples in {path}")
    signal *= 26000 / np.abs(signal).max()
    return np.rint(signal).astype("<i2")


def silence(seconds):
    return np.zeros(max(0, round(seconds * RATE)), dtype="<i2")


def soundtrack(work):
    parts, captions, timings = [], [], []
    playhead = 0.0
    for key, events in SCENES:
        chunks = [silence(.32)]
        cursor = len(chunks[0]) / RATE
        strum_at = None
        for kind, value in events:
            if kind == "pause":
                segment = silence(value)
            else:
                source = speech_file(work, value) if kind == "voice" else MEDIA / f"{value}.mp4"
                segment = pcm(source)
                line = value if kind == "voice" else "[A guitar strums once and rings out.]"
                captions.append((playhead + cursor, playhead + cursor + len(segment) / RATE, line))
                if kind == "strum":
                    strum_at = cursor
            chunks.extend((segment, silence(.15)))
            cursor += (len(segment) + len(chunks[-1])) / RATE
        frames = math.ceil((cursor + .36) * FPS)
        samples = RATE * frames // FPS
        chunks.append(np.zeros(samples - sum(map(len, chunks)), dtype="<i2"))
        parts.extend(chunks)
        timings.append((key, frames, strum_at))
        playhead += frames / FPS
    audio = work / "soundtrack.wav"
    with wave.open(str(audio), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for part in parts:
            output.writeframesraw(part.tobytes())
    return timings, captions, audio


@lru_cache(maxsize=48)
def font(size, face="body"):
    brand = ROOT / "web" / "type" / "BarlowCondensed-Bold.ttf"
    if face == "head" and brand.is_file():
        return ImageFont.truetype(str(brand), size)
    files = {
        "head": ("Avenir Next Condensed.ttc", 8),
        "body": ("Avenir Next.ttc", 5),
        "bold": ("Avenir Next.ttc", 0),
        "mono": ("Menlo.ttc", 0),
    }
    name, index = files[face]
    return ImageFont.truetype("/System/Library/Fonts/" + name, size, index=index)


def txt(d, xy, value, size, color=PAPER, face="body", anchor="lt"):
    d.text(xy, value, fill=color, font=font(size, face), anchor=anchor)


def new_plate():
    plate = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(plate)
    txt(d, (52, 28), "Fret", 41, face="head")
    txt(d, (115, 28), "Lab", 41, CORAL, "head")
    d.line((188, 32, 188, 61), fill=LINE, width=2)
    txt(d, (208, 39), "CIS 5810  /  GROUP 26", 15, MUTED, "mono")
    d.line((52, 82, 1228, 82), fill=LINE, width=1)
    return plate, d


def subtitle(d, text):
    txt(d, (54, 109), text, 18, CORAL, "mono")


def paste_crop(plate, picture, box, centering=(.5, .5)):
    x1, y1, x2, y2 = box
    image = ImageOps.fit(picture, (x2-x1, y2-y1), method=Image.Resampling.LANCZOS, centering=centering)
    plate.paste(image, (x1, y1))


def qr_image():
    qr = qrencoder.QRCode(4, qrencoder.QRErrorCorrectLevel.M)
    qr.addData(URL)
    qr.make()
    size, quiet, module = qr.getModuleCount(), 4, 7
    result = Image.new("RGB", ((size+2*quiet)*module, (size+2*quiet)*module), PAPER)
    draw = ImageDraw.Draw(result)
    for y in range(size):
        for x in range(size):
            if qr.isDark(y, x):
                a, b = (x+quiet)*module, (y+quiet)*module
                draw.rectangle((a, b, a+module-1, b+module-1), fill=BG)
    return result


def label_pair(d, x, y, label, chord, color):
    txt(d, (x, y), label, 18, MUTED, "mono")
    txt(d, (x, y+40), chord, 75, color, "head")


def chord_diagram(d, x, y, pattern):
    strings = pattern.split()
    for idx, value in enumerate(strings):
        xx = x + idx*40
        d.line((xx,y+49,xx,y+199),fill=MUTED,width=2)
        txt(d, (xx,y+15), value if value in ("x","0") else "", 20, PAPER,"mono","mt")
        txt(d, (xx,y+213), ["E","A","D","G","B","e"][idx], 15, MUTED,"mono","mt")
        if value not in ("x","0"):
            cy=y+49+(int(value)-.5)*50
            d.ellipse((xx-10,cy-10,xx+10,cy+10),fill=CORAL)
    for n in range(4):
        d.line((x,y+49+n*50,x+200,y+49+n*50),fill=PAPER if n==0 else LINE,width=5 if n==0 else 2)


def stage_plate(key, clips, captures):
    p, d = new_plate()
    images = {name: Image.open(MEDIA / Path(clip["poster"]).name).convert("RGB") for name,clip in clips.items()}
    hero = Image.open(MEDIA / "hero.jpg").convert("RGB")
    motion = None
    if key == "start":
        thumb = ImageOps.fit(hero, (1280, 720))
        base = np.asarray(thumb, dtype=np.float32)
        fade = np.interp(np.arange(1280), [0, 320, 660, 990, 1279], [.94, .89, .57, .15, .08])
        dark = np.array([16, 19, 16],dtype=np.float32)
        p = Image.fromarray((base*(1-fade[None,:,None])+dark*fade[None,:,None]).astype("uint8"))
        d = ImageDraw.Draw(p)
        txt(d,(54,48),"Fret",50,face="head")
        txt(d,(133,48),"Lab",50,CORAL,"head")
        txt(d,(56,190),"VISUAL GUITAR CHORD RECOGNITION",18,CORAL,"mono")
        txt(d,(50,250),"Can a camera",90,PAPER,"head")
        txt(d,(50,354),"name the chord?",90,PAPER,"head")
        txt(d,(56,590),"CIS 5810  /  Group 26",23,PAPER,"mono")
    elif key in ("guess","another"):
        sample = "take-05" if key=="guess" else "take-01"
        subtitle(d, "AUDIENCE CHALLENGE")
        txt(d,(52,159),"Name the chord",72,face="head")
        area = (52,260,732,642)
        paste_crop(p,images[sample],area)
        motion = (sample,area)
        txt(d,(775,285),clips[sample]["title"].upper(),19,CORAL,"mono")
        txt(d,(773,336),"Choose your chord",43,PAPER,"head")
        for j, name in enumerate(("G","C","D","A","E","Em","Am","Dm","F")):
            x,y=775+(j%3)*130,409+(j//3)*62
            d.rounded_rectangle((x,y,x+108,y+48),6,fill=PANEL,outline=LINE,width=1)
            txt(d,(x+54,y+11),name,23,PAPER,"bold","mt")
        txt(d,(775,616),"Nine options  ·  one strum",18,MUTED)
        d.line((52,672,1228,672),fill=LINE,width=2)
    elif key == "hit":
        subtitle(d,"TAKE 05  /  THE REVEAL")
        txt(d,(52,158),"A minor",96,PAPER,"head")
        paste_crop(p,hero,(52,294,655,623))
        txt(d,(700,302),"PLAYED",17,MUTED,"mono")
        txt(d,(700,339),"Am",56,GREEN,"head")
        txt(d,(700,454),"MODEL",17,MUTED,"mono")
        txt(d,(700,492),clips["take-05"]["websiteHold"],56,GREEN,"head")
        chord_diagram(d,962,285,clips["take-05"]["fingering"])
        txt(d,(962,562),"Low to high string",16,MUTED,"mono")
        txt(d,(52,654),"Reference MobileNetV2  ·  saved hold prediction",18,MUTED,"mono")
    elif key == "miss":
        subtitle(d,"TAKE 01  /  THE REVEAL")
        txt(d,(52,159),"A confident-looking miss",67,PAPER,"head")
        paste_crop(p,images["take-01"],(52,278,640,612))
        label_pair(d,679,301,"PLAYED","G major",PAPER)
        label_pair(d,948,301,"MODEL","E minor",CORAL)
        samples=clips["take-01"]["frames"]
        for i,_ in enumerate(samples):
            xx=683+i*50
            d.rounded_rectangle((xx,503,xx+38,535),6,fill=CORAL)
        txt(d,(682,558),f"{len(samples)} sampled frames",20,MUTED,"mono")
        txt(d,(682,592),"All predicted E minor",23,PAPER,"bold")
    elif key == "pipeline":
        subtitle(d,"INSIDE THE MODEL")
        txt(d,(52,158),"What the camera sees",66,PAPER,"head")
        source=images["take-05"]
        box=(52,281,660,623)
        paste_crop(p,source,box)
        xx, yy, ww, hh=52,281,608,342
        roi=(.45,.20,.92,.85)
        d.rectangle((xx+roi[0]*ww,yy+roi[1]*hh,xx+roi[2]*ww,yy+roi[3]*hh),outline=CORAL,width=4)
        txt(d,(52,648),"Original team recording",18,MUTED,"mono")
        crop = source.crop((roi[0]*source.width,roi[1]*source.height,roi[2]*source.width,roi[3]*source.height))
        size=ImageOps.contain(crop,(219,219)); tile=Image.new("RGB",(219,219),(124,116,104))
        tile.paste(size,((219-size.width)//2,(219-size.height)//2))
        p.paste(tile,(701,299))
        txt(d,(701,546),"224 × 224",22,PAPER,"mono")
        txt(d,(955,308),"5 fps",59,GREEN,"head")
        txt(d,(955,392),"Visual input",24,MUTED)
        txt(d,(955,440),"MobileNetV2",29,PAPER,"head")
        txt(d,(955,508),"One decision",23,MUTED)
        txt(d,(955,542),"per hold",23,MUTED)
    elif key == "training":
        subtitle(d,"DEC 3  /  GOOGLE COLAB TESLA T4  /  TWO HELD-OUT PLAYERS")
        txt(d,(52,159),"Which training helped?",67,PAPER,"head")
        txt(d,(55,255),"Correct chord holds out of 18",25,MUTED)
        result=json.loads((ROOT/"results/final_colab_2026_12_03/comparison.json").read_text())
        counts={r["Training"]:int(r["Correct"].split("/")[0]) for r in result["validation_table"] if str(r["Seed"]) in ("581","–")}
        styles=[("Reference training","reference",MUTED),("30 additional holds","10-data",MUTED),
                ("Brightness adjustment","11-lighting",MUTED),("Staged training","12-schedule",CORAL),
                ("Website baseline","Deployed website",GREEN)]
        for i,(caption,arm,ink) in enumerate(styles):
            yy=331+i*59
            txt(d,(55,yy),caption,24,PAPER,"bold" if i>=3 else "body")
            for j in range(18):
                xx=492+j*31
                d.rounded_rectangle((xx,yy,xx+24,yy+25),3,fill=ink if j<counts[arm] else PANEL)
            txt(d,(1098,yy),f"{counts[arm]} / 18",23,ink,"mono")
        txt(d,(55,648),"The staged schedule reached 4/18 with both random seeds.",20,MUTED)
    elif key == "upload":
        subtitle(d,"LIVE WEBSITE")
        txt(d,(52,156),"Transcribe your own video",63,PAPER,"head")
        ui=captures/"transcribe.png" if captures else None
        if ui and ui.is_file():
            shot=Image.open(ui).convert("RGB")
            bounds=(52,256,814,654)
            insert=ImageOps.contain(shot,(bounds[2]-bounds[0],bounds[3]-bounds[1]),method=Image.Resampling.LANCZOS)
            p.paste(insert,(bounds[0],bounds[1]))
        else:
            paste_crop(p,images["take-05"],(52,267,806,648))
        for i,(heading,caption) in enumerate((("Choose a clip","A video with visible frets"),("Select the hand","Include the nearest strings"),("Review the tabs","Play, correct and export"))):
            yy=282+i*117
            d.line((842,yy+3,842,yy+63),fill=CORAL if i==1 else GREEN,width=4)
            txt(d,(863,yy),heading,33,PAPER,"head")
            txt(d,(863,yy+53),caption,19,MUTED)
    elif key == "full_test":
        decision = json.loads((ROOT / "results/award_test_2026_12_03/release-decision.json").read_text())
        subtitle(d, "FULL TEST  /  THREE NEW GUITARISTS")
        txt(d,(52,150),"How well did it travel?",75,PAPER,"head")
        txt(d,(55,253),"10 chords × 2 performances × 3 guitarists",25,MUTED)
        for x, label, count, color in ((55,"WEBSITE",decision['control_full_correct'],GREEN),
                                      (660,"WITH B MINOR",decision['full_correct'],CORAL)):
            txt(d,(x,352),label,22,MUTED,"mono")
            txt(d,(x,401),f"{count} / {decision['full_total']}",94,color,"head")
        d.line((55,555,1225,555),fill=LINE,width=2)
        confirmation = json.loads((ROOT / 'results/award_confirmation_2026_12_03/decision.json').read_text())
        txt(d,(55,593),"A second test with three more guitarists",26,PAPER)
        txt(d,(55,641),f"Final classifier {confirmation['candidate']}/30   ·   Website {confirmation['control']}/30   ·   75% required {confirmation['target']}/30",21,MUTED)
    elif key=="visit":
        subtitle(d,"PLAY THE AUDIENCE CHALLENGE")
        txt(d,(50,166),"Your turn.",101,PAPER,"head")
        ui=captures/"studio.png" if captures else None
        if ui and ui.is_file():
            shot=Image.open(ui).convert("RGB")
            inset=ImageOps.contain(shot,(510,295),method=Image.Resampling.LANCZOS)
            p.paste(inset,(55,294))
            phone=captures/"studio-mobile.png"
            if phone.is_file():
                mobile=ImageOps.contain(Image.open(phone).convert("RGB"),(161,308),method=Image.Resampling.LANCZOS)
                d.rounded_rectangle((583,293,591+mobile.width,303+mobile.height),7,fill=LINE)
                p.paste(mobile,(587,298))
        else:
            paste_crop(p,hero,(55,299,731,584))
        code=qr_image()
        p.paste(code,(849,233))
        txt(d,(849,543),"Scan to play",29,PAPER,"head")
        txt(d,(55,642),URL.replace("https://","").rstrip("/"),23,CORAL,"mono")
    return p, motion


def stamp(seconds, sep="."):
    t=int(round(seconds*1000))
    return f"{t//3600000:02d}:{t//60000%60:02d}:{t//1000%60:02d}{sep}{t%1000:03d}"


def captions_for_delivery(captions, work):
    vtt, srt, transcript=["WEBVTT\n"], [], [
        "Fret Lab | Offline demo transcript",
        "Original guitar recordings by CIS 5810 Group 26. Narration uses the installed Samantha system voice.\n"
    ]
    for i,(a,b,line) in enumerate(captions,1):
        vtt.append(f"{stamp(a)} --> {stamp(b)}\n{line}\n")
        srt.append(f"{i}\n{stamp(a,',')} --> {stamp(b,',')}\n{line}\n")
        transcript.append(f"{stamp(a)[:8]}  {line}")
    (OUT/"Fret_Demo_Captions.vtt").write_text("\n".join(vtt)+"\n")
    (OUT/"Fret_Demo_Transcript.txt").write_text("\n".join(transcript)+"\n")
    (work/"captions.srt").write_text("\n".join(srt)+"\n")


def render(work, captures):
    OUT.mkdir(parents=True,exist_ok=True)
    clips={c["id"]:c for c in json.loads((MEDIA/"manifest.json").read_text())["clips"]}
    timings,captions,audio=soundtrack(work)
    captions_for_delivery(captions,work)
    pieces=[]
    for key, frames, start in timings:
        plate,motion=stage_plate(key,clips,captures)
        picture=work/f"{key}.png"
        plate.save(picture)
        part=work/f"{key}.mp4"
        args=["-loop",1,"-framerate",FPS,"-i",picture]
        filter_expr="[0:v]format=yuv420p[base];"
        if motion:
            take,area=motion
            x,y,r,b=area
            args+=["-i",MEDIA/f"{take}.mp4"]
            filter_expr+=(f"[1:v]scale={r-x}:{b-y},setsar=1,setpts=PTS-STARTPTS+{start:.6f}/TB[m];"
                          f"[base][m]overlay=x={x}:y={y}:enable='gte(t,{start:.6f})':eof_action=pass:repeatlast=0[composed];")
        else:
            filter_expr+="[base]null[composed];"
        capture_names={"guess":"challenge","hit":"reveal"}
        capture_path=captures/f"{capture_names[key]}.png" if captures and key in capture_names else None
        if capture_path and capture_path.is_file():
            overlay, draw = new_plate()
            subtitle(draw, "LIVE WEBSITE  /  " + ("CHOOSE A CHORD" if key=="guess" else "REVEAL"))
            shot=Image.open(capture_path).convert("RGB")
            fitted=ImageOps.contain(shot,(1150,495),method=Image.Resampling.LANCZOS)
            overlay.paste(fitted,((SIZE[0]-fitted.width)//2,169+(490-fitted.height)//2))
            overlay_image=work/f"{key}-website.png"
            overlay.save(overlay_image)
            args+=["-loop",1,"-framerate",FPS,"-i",overlay_image]
            index=2 if motion else 1
            until=start-.18 if motion else 3.45
            filter_expr+=f"[composed][{index}:v]overlay=enable='lt(t,{until:.6f})'[out]"
        else:
            filter_expr+="[composed]null[out]"
        args+=["-filter_complex",filter_expr,"-map","[out]","-an","-frames:v",frames,
               "-r",FPS,"-c:v","libx264","-threads",2,"-preset","veryfast","-crf",18,
               "-pix_fmt","yuv420p","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",part]
        ffmpeg(args)
        pieces.append(part)
    listing=work/"scenes.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in pieces))
    output=OUT/"Fret_Demo_Backup.mp4"
    ffmpeg(["-f","concat","-safe",0,"-i",listing,"-i",audio,"-i",work/"captions.srt",
            "-map","0:v:0","-map","1:a:0","-map","2:s:0","-c:v","copy","-c:a","aac","-b:a","128k",
            "-c:s","mov_text","-metadata:s:s:0","language=eng","-disposition:s:0","default",
            "-metadata","title=Fret | Can a camera name the chord?","-movflags","+faststart",output])
    print(output, "·",round(sum(t[1] for t in timings)/FPS,2),"seconds")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--captures",type=Path)
    parser.add_argument("--narrate",action="store_true")
    parser.add_argument("--render",action="store_true")
    args=parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    if args.narrate:
        narrate(args.work)
    if args.render:
        render(args.work,args.captures)
