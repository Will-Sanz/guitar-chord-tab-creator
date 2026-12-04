"""Render the offline Fret walkthrough from team clips, saved predictions and UI captures.

Run on macOS with FFmpeg, Pillow, NumPy and ReportLab installed. A separate
--narrate pass writes the system voice directly to files, without playing sound.
Record the local site first with scripts/capture_demo_video.cjs. Its actual
model result, crop, timestamp and screen motion become part of the movie.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import textwrap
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

def scenes(reading, evidence):
    names = {"G": "G major", "C": "C major", "D": "D major", "A": "A major",
             "E": "E major", "Am": "A minor", "Em": "E minor", "Dm": "D minor",
             "F": "F major", "Bm": "B minor"}
    guess = names.get(reading["predicted"], reading["predicted"])
    target, other = evidence["primary"], evidence["controls"]
    return [
        ("live_start", [("voice", "This is Fret Lab. Pick a chord and watch the hand. The dots show where to place your fingers. The label on the video is the model’s own guess.")]),
        ("live_frame", [("voice", f"Here the player is holding G major. At seven tenths of a second, our model says {guess}. The square shows the exact image it saw.")]),
        ("upload", [("voice", "You can try your own video, too. Mark the hand, run the model, then review the chord changes. You can edit the chord sheet and export it.")]),
        ("training", [("voice", "We kept MobileNet and changed the training in Google Colab. Training in stages moved us from three correct holds to four out of eighteen, on both seeds.")]),
        ("full_test", [
            ("voice", f"How did it do on new guitarists? Our five-chord model got {target['candidate_correct']} of "
                      f"{target['total']}. The website model got {target['website_correct']}."),
            ("voice", f"We needed {target['target']} correct for our goal. On {other['total']} other chords, the new "
                      f"model wrongly predicted one of our five {other['candidate_false_accepts']} times. The website "
                      f"did that {other['website_false_accepts']} times.")]),
        ("guess", [("voice", "Now it’s your turn. Listen to our guitarist and choose a chord."),
                   ("strum", "take-05"), ("pause", 1.2)]),
        ("hit", [("voice", "It’s A minor. Our saved model call was A minor, too. You can open the timeline and inspect each frame.")]),
        ("visit", [("voice", "Scan to try the other takes or bring a clip of your own.")]),
    ]


def command(args):
    return subprocess.check_output([str(a) for a in args])


def ffmpeg(args):
    return command(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args])


def speech_file(work, message):
    token = hashlib.sha256(("Samantha-176|" + message).encode()).hexdigest()[:16]
    return work / f"voice-{token}.aiff"


def narrate(work, plan):
    for _, events in plan:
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


def voice_captions(samples, start, message):
    # Use sentence breaks and nearby quiet audio to keep long narration readable.
    phrases = []
    for sentence in re.split(r"(?<=[.!?])\s+", message):
        if len(sentence) <= 78:
            phrases.append(sentence)
        else:
            phrases.extend(textwrap.wrap(sentence, width=68, break_long_words=False))
    weights = [max(1, len(phrase.replace(" ", ""))) for phrase in phrases]
    boundaries = [0]
    for index in range(1, len(phrases)):
        expected = len(samples) * sum(weights[:index]) // sum(weights)
        left = max(boundaries[-1] + RATE//3, expected - RATE//3)
        right = min(len(samples) - RATE//3, expected + RATE//3)
        candidates = np.arange(left, right+1, RATE//100, dtype=int)
        levels = [np.mean(np.abs(samples[n:n+RATE//50].astype(np.float32))) *
                  (1 + abs(n-expected)/RATE) for n in candidates]
        boundaries.append(int(candidates[int(np.argmin(levels))]) if levels else expected)
    boundaries.append(len(samples))
    return [(start+a/RATE, start+b/RATE, phrase) for a,b,phrase in
            zip(boundaries[:-1], boundaries[1:], phrases, strict=True)]


def soundtrack(work, plan):
    parts, captions, timings = [], [], []
    playhead = 0.0
    for key, events in plan:
        chunks = [silence(.32)]
        cursor = len(chunks[0]) / RATE
        strum_at = None
        for kind, value in events:
            if kind == "pause":
                segment = silence(value)
            else:
                source = speech_file(work, value) if kind == "voice" else MEDIA / f"{value}.mp4"
                segment = pcm(source)
                if kind == "voice":
                    captions.extend(voice_captions(segment, playhead + cursor, value))
                else:
                    captions.append((playhead+cursor, playhead+cursor+len(segment)/RATE,
                                     "[A guitar strums once and rings out.]"))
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


def paste_contained(plate, picture, box):
    x1, y1, x2, y2 = box
    fitted = ImageOps.contain(picture, (x2-x1, y2-y1), method=Image.Resampling.LANCZOS)
    left, top = (x1+x2-fitted.width)//2, (y1+y2-fitted.height)//2
    plate.paste(fitted, (left, top))
    return left, top, left+fitted.width, top+fitted.height


def saved_frame(captures, name):
    with Image.open(captures / f"{name}.png") as source:
        return source.convert("RGB")


def studio_motion(work, captures):
    source = captures / "live-motion"
    shots = json.loads((source / "frames.json").read_text())
    if len(shots) < 12 or shots[-1]["at"] - shots[0]["at"] < 6:
        raise ValueError("Capture at least six seconds of the live application.")
    images = []
    for index, shot in enumerate(shots):
        image = Image.new("RGB", (1180, 544), BG)
        with Image.open(source / shot["file"]) as frame:
            paste_contained(image, frame.convert("RGB"), (0, 0, *image.size))
        frame_path = work / f"screen-{index:03d}.jpg"
        image.save(frame_path, quality=94)
        duration = shots[index+1]["at"] - shot["at"] if index+1 < len(shots) else .13
        images.extend([f"file '{frame_path.name}'", f"duration {duration:.6f}"])
    images.append(f"file '{frame_path.name}'")
    listing = work / "screen-recording.txt"
    listing.write_text("\n".join(images) + "\n")
    output = work / "screen-recording.mp4"
    ffmpeg(["-f", "concat", "-safe", 0, "-i", listing, "-vf", f"fps={FPS},format=yuv420p",
            "-c:v", "libx264", "-crf", 16, "-preset", "veryfast", "-threads", 2, "-an", output])
    return output


def qr_image():
    qr = qrencoder.QRCode(4, qrencoder.QRErrorCorrectLevel.M)
    qr.addData(URL + "#challenge")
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


def stage_plate(key, captures, reading, evidence):
    p, d = new_plate()
    motion = None
    if key == "live_start":
        txt(d, (1224, 38), "LIVE INFERENCE", 16, GREEN, "mono", "rt")
        area = (50, 106, 1230, 650)
        paste_contained(p, saved_frame(captures, "studio-e"), area)
        motion = ("screen-recording", area)
        txt(d, (53, 674), "E lesson from training footage · Andy Guitar · CC BY · cropped and muted", 18, MUTED)
    elif key == "live_frame":
        subtitle(d, "INSIDE THE MODEL")
        txt(d, (52, 146), "What did it see?", 66, PAPER, "head")
        paste_contained(p, saved_frame(captures, "live-screen"), (52, 248, 781, 657))
        paste_contained(p, saved_frame(captures, "model-input"), (818, 248, 1017, 447))
        txt(d, (1041, 266), "224 × 224", 25, PAPER, "head")
        txt(d, (1041, 307), "RGB pixels", 21, MUTED)
        txt(d, (1041, 351), "Frame time", 17, MUTED, "mono")
        txt(d, (1041, 380), reading["frameTime"], 29, PAPER, "head")
        d.line((817, 472, 1225, 472), fill=LINE, width=2)
        txt(d, (819, 497), "PLAYED", 17, MUTED, "mono")
        txt(d, (1019, 497), "MODEL", 17, MUTED, "mono")
        txt(d, (818, 531), reading["selected"], 60, PAPER, "head")
        txt(d, (1019, 531), reading["predicted"], 60, GREEN if reading["predicted"]==reading["selected"] else CORAL, "head")
        txt(d, (818, 641), "MobileNetV2 · " + reading["sha256"][:10], 20, MUTED, "mono")
    elif key == "guess":
        subtitle(d, "AUDIENCE GAME")
        txt(d, (52, 145), "Which chord did you hear?", 62, PAPER, "head")
        left, top, right, bottom = paste_contained(p, saved_frame(captures, "challenge"),
                                                  (52, 224, 1228, 674))
        region = json.loads((captures / "game-region.json").read_text())
        area = (left + region["left"] * (right-left), top + region["top"] * (bottom-top),
                left + region["right"] * (right-left), top + region["bottom"] * (bottom-top))
        motion = ("take-05", tuple(round(x) for x in area))
    elif key == "hit":
        subtitle(d, "AUDIENCE GAME  /  TAKE 05")
        txt(d, (52, 149), "It’s A minor.", 72, PAPER, "head")
        paste_contained(p, saved_frame(captures, "reveal-frames"), (53, 239, 1227, 657))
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
        subtitle(d, "YOUR OWN RECORDING")
        txt(d,(52,146),"Turn a video into a chord sheet.",63,PAPER,"head")
        paste_contained(p, saved_frame(captures, "transcribe"), (52, 236, 819, 666))
        for index, (heading, caption) in enumerate((("Choose a clip", "A recording with visible frets"),
                                                     ("Mark the hand", "Include the nearby strings"),
                                                     ("Review the sheet", "Play, correct and export"))):
            y = 271 + index * 119
            d.line((851, y+2, 851, y+66), fill=CORAL if index==1 else GREEN, width=4)
            txt(d, (871, y), heading, 36, PAPER, "head")
            txt(d, (871, y+54), caption, 19, MUTED)
    elif key == "full_test":
        target, other = evidence["primary"], evidence["controls"]
        subtitle(d, "FULL TEST  /  THREE NEW GUITARISTS")
        txt(d,(52,150),"How well did it travel?",75,PAPER,"head")
        txt(d,(55,253),f"C, D, E, Em and G · {target['total']} new chord holds",25,MUTED)
        for x, label, count, color in ((55,"NINE-CHORD REFERENCE",target['website_correct'],GREEN),
                                      (660,"FIVE-CHORD CANDIDATE",target['candidate_correct'],CORAL)):
            txt(d,(x,352),label,22,MUTED,"mono")
            txt(d,(x,401),f"{count} / {target['total']}",94,color,"head")
        d.line((55,555,1225,555),fill=LINE,width=2)
        txt(d,(55,593),"Unsupported chords given a supported label",26,PAPER)
        txt(d,(55,641),f"Website {other['website_false_accepts']}/{other['total']}  ·  Candidate "
            f"{other['candidate_false_accepts']}/{other['total']}  ·  75% required {target['target']}/{target['total']}",21,MUTED)
    elif key=="visit":
        subtitle(d,"PLAY THE AUDIENCE CHALLENGE")
        txt(d,(50,166),"Your turn.",101,PAPER,"head")
        paste_contained(p,saved_frame(captures,"challenge"),(55,286,565,586))
        mobile=ImageOps.contain(saved_frame(captures,"challenge-mobile"),(161,308),method=Image.Resampling.LANCZOS)
        d.rounded_rectangle((583,293,591+mobile.width,303+mobile.height),7,fill=LINE)
        p.paste(mobile,(587,298))
        code=qr_image()
        p.paste(code,(849,233))
        txt(d,(849,543),"Scan to play",29,PAPER,"head")
        txt(d,(55,642),URL.replace("https://","")+"#challenge",23,CORAL,"mono")
    return p, motion


def stamp(seconds, sep="."):
    t=int(round(seconds*1000))
    return f"{t//3600000:02d}:{t//60000%60:02d}:{t//1000%60:02d}{sep}{t%1000:03d}"


def captions_for_delivery(captions, work):
    vtt, srt, transcript=["WEBVTT\n"], [], [
        "Fret Lab | Offline demo transcript",
        "The team recorded the audio and footage for the audience takes. Narration uses the Samantha system voice.",
        "The E-major teaching excerpt comes from First 7 Chords To Learn on Guitar by Andy Guitar, 1:28–1:30, a training source. Cropped and muted under Creative Commons Attribution.",
        "Watch the original lesson at https://www.youtube.com/watch?v=R_qmvyUDvEc&t=88s\n"
    ]
    for i,(a,b,line) in enumerate(captions,1):
        display = textwrap.fill(line, width=42, break_long_words=False)
        vtt.append(f"{stamp(a)} --> {stamp(b)}\n{display}\n")
        srt.append(f"{i}\n{stamp(a,',')} --> {stamp(b,',')}\n{display}\n")
        transcript.append(f"{stamp(a)[:8]}  {line}")
    (OUT/"Fret_Demo_Captions.vtt").write_text("\n".join(vtt)+"\n")
    (OUT/"Fret_Demo_Transcript.txt").write_text("\n".join(transcript)+"\n")
    (work/"captions.srt").write_text("\n".join(srt)+"\n")


def render(work, captures, plan, reading, evidence):
    OUT.mkdir(parents=True,exist_ok=True)
    timings,captions,audio=soundtrack(work,plan)
    captions_for_delivery(captions,work)
    screen_video=studio_motion(work,captures)
    pieces=[]
    for key, frames, start in timings:
        plate,motion=stage_plate(key,captures,reading,evidence)
        picture=work/f"{key}.png"
        plate.save(picture)
        part=work/f"{key}.mp4"
        args=["-loop",1,"-framerate",FPS,"-i",picture]
        filter_expr="[0:v]format=yuv420p[base];"
        if motion:
            take,area=motion
            x,y,r,b=area
            live=take=="screen-recording"
            if live:
                start=0
            args+=["-i",screen_video if live else MEDIA/f"{take}.mp4"]
            ending="eof_action=repeat:repeatlast=1" if live else "eof_action=pass:repeatlast=0"
            filter_expr+=(f"[1:v]scale={r-x}:{b-y},setsar=1,setpts=PTS-STARTPTS+{start:.6f}/TB[m];"
                          f"[base][m]overlay=x={x}:y={y}:enable='gte(t,{start:.6f})':{ending}[composed];")
        else:
            filter_expr+="[base]null[composed];"
        if key == "upload":
            overlay, draw = new_plate()
            subtitle(draw, "YOUR OWN RECORDING")
            txt(draw, (52, 146), "Review and export.", 67, PAPER, "head")
            paste_contained(overlay, saved_frame(captures, "upload-results"), (52, 240, 1228, 645))
            overlay_image = work / "upload-results.png"
            overlay.save(overlay_image)
            args += ["-loop", 1, "-framerate", FPS, "-i", overlay_image]
            filter_expr += "[composed][1:v]overlay=enable='gte(t,5.15)'[out]"
        else:
            filter_expr += "[composed]null[out]"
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
            "-metadata","title=Fret Lab | Watch it read a chord","-movflags","+faststart",output])
    chapters={}
    start=0
    for key,frames,_ in timings:
        chapters[key]=round(start/FPS,3)
        start+=frames
    (work/"chapters.json").write_text(json.dumps(chapters,indent=2)+"\n")
    print("Scene starts", chapters)
    print(output, "·",round(sum(t[1] for t in timings)/FPS,2),"seconds")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--captures",required=True,type=Path)
    parser.add_argument("--five-score",type=Path,
                        default=ROOT/"results/five_confirmation_2026_12_04/release-decision.json")
    parser.add_argument("--narrate",action="store_true")
    parser.add_argument("--render",action="store_true")
    args=parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    reading=json.loads((args.captures/"studio-reading.json").read_text())
    if reading["selected"]!="G" or abs(float(reading["frameTime"].split()[0])-.7)>.035:
        raise ValueError("Capture the selected G-major frame at 0.70 seconds first.")
    evidence=json.loads(args.five_score.read_text())
    plan=scenes(reading,evidence)
    if args.narrate:
        narrate(args.work,plan)
    if args.render:
        render(args.work,args.captures,plan,reading,evidence)
