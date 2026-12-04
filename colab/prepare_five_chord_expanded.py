"""Expand the paired five-chord study with source-reviewed, private training material.

Run from the repository root: python colab/prepare_five_chord_expanded.py review
and then package. Source decisions live under results/five_expanded_2026_12_04.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab import prepare_five_chord as prior
from colab.prepare_source_photos import perceptual, distances, near
from predict import crop_roi
from supervised_model import prepare_rgb

BASE = Path("scratch/five_chord/five-chord-inputs.zip")
OUT = Path("scratch/five_expanded")
EVIDENCE = Path("results/five_expanded_2026_12_04")
CANDIDATES = OUT / "reviewed-candidates.zip"
TARGET = OUT / "five-chord-expanded.zip"
ALLOWED = set(prior.LABELS) | prior.CONTROLS
FROZEN = ["award_test_2026_12_03", "award_confirmation_2026_12_03", "five_confirmation_2026_12_04"]
CAMERAS = dict(prior.CAMERAS, guide1=((.304,.125,.775,.945),(.045,.044,.949,.972)),
               guide2=((.35,.19,.819,.969),(.14,.09,.98,.99)), andyF=((.35,.17,.722,.952),(.17,.13,.89,.971)))
MANUAL = [
    # Same source and registered camera. Each extra hold follows a different grip or a full release.
    ("andy7","andy7","E",35,"train","Andy releases at 46 s before the original E near 88 s."),
    ("jacob","jacob","Em",159,"train","The first E minor returns after the E major at 145 s."),
    ("jacob","jacob","E",163,"train","E major is reformed after E minor at 159 s."),
    ("yb_E","yb","E",177,"validation","The presenter fully releases for the explanation at 131–147 s."),
    ("yb_Em","yb","Em",119,"validation","A different, higher position at 83 s separates two open Em grips."),
    ("yb_D","yb","D",96,"validation","The fretting hand leaves the strings at 75 s before the open D is formed again."),
]
RESERVED = {"UCP1ZfPYU0cjhXXnuxlLVhqQ", "UCWAuPC_qQWYFvCoM5kkL7Jg",
            "UCFVUAlYf_jVTSPkd-bpu0CA", "Nate Savage", "Erich Andreas", "Tomas Michaud", "David Stefanus"}
ALIASES = ["Rob Swift", "Swiftlessons", "Owen", "GuitarMasteryMethod", "Justin Sandercoe", "JustinGuitar",
           "Tom Godfrey","Hal Stead","Dave Ruchpaul","Jacob Lamb","Isaac Thayil","Tamil Guitar Lessons",
           "Andy Guitar","Yourguitarguide","Sound Guitar Lessons With Jared","YBPlaysMusic",
           "Elenaf","Alexander Mikhalenko","DracoRoboter","Mjchael","Manuel Keck","Nathan Smallcalder","Jasraj Anand","Nikshith Menta","Sara Cortez"]


def read_archive(z):
    return json.loads(z.read("rows.json"))


def pack_json(z, name, data):
    prior.put(z, name, json.dumps(data, sort_keys=True, ensure_ascii=False).encode())


def pairs(frame, hand_roi, board_roi):
    return tuple(prepare_rgb(crop_roi(frame, roi)[0]) for roi in (hand_roi, board_roi))


def protected_identities():
    blocked = set(RESERVED)
    for name in FROZEN:
        manifest = prior.read(Path("results") / name / "manifest.json")
        people = manifest.get("people", manifest.get("players", {}))
        blocked.update(people)
        blocked.update(people.values())
        blocked.update(s["id"] for s in manifest["sources"])
    return blocked


def restore_videos(previous, ten):
    old = {(r["player"],r["hold"]) for r in previous}
    by_hash = {r["sha256"]:r for r in read_archive(ten) if r["split"] == "train" and r["pool"]=="project"}
    annotations = prior.metadata()
    for file, camera in (("andy_F_rows","andyF"),("minor_F_rows","guide2"),("licensed_expanded_rows","guide1")):
        for r in prior.read(prior.VIDEO/(file+".json")):
            if r["chord"]=="F" and (r["corpus"]=="guideF" or camera=="andyF"):
                raw = {"andyF":"andyF","guide1":"guideF","guide2":"guideF5"}[camera]
                annotations[r["hold_id"], round(r["seconds"],4)] = prior.VIDEO/(raw+".mp4"),camera,None
    grouped = defaultdict(list)
    for rec in prior.read(Path("scratch/final_colab/rows.json")):
        r = by_hash.get(rec["sha256"])
        key = rec["hold"],round(rec["seconds"],4)
        if not r or r["chord"] not in ALLOWED or key not in annotations:
            continue
        path,cam,frame=annotations[key]
        grouped[r["player"],r["chord"],r["hold"]].append(dict(
            split="train",player=r["player"],hold=r["hold"],source=r["source"],original_chord=r["chord"],
            pool="paired_video",seconds=rec["seconds"],path=path,camera=cam,frame=frame))
    selected = []
    count = Counter()
    for key, members in sorted(grouped.items(), key=lambda item:prior.sha(str(item[0]).encode())):
        player,chord,hold=key
        if (player,hold) in old:
            continue
        if count[player,chord]>=9:
            continue
        count[player,chord] += 1
        members.sort(key=lambda r:r["seconds"])
        for i in np.unique(np.linspace(0,len(members)-1,min(len(members),3)).round().astype(int)):
            selected.append(members[i])
    for source,cam,chord,sec,split,witness in MANUAL:
        info=prior.read(prior.VIDEO/(source+".info.json"))
        if "Creative Commons Attribution" not in str(info.get("license")):
            raise ValueError(f"Missing source reuse metadata for {source}")
        for offset in (-.2,-.1,0,.1,.2) if split=="validation" else (-.2,0,.2):
            selected.append(dict(split=split,player=info["channel_id"],hold=f"reformed-{info['id']}-{chord}-{sec}",
                source=info["id"],original_chord=chord,camera=cam,frame=None,path=prior.VIDEO/(source+".mp4"),
                pool="paired_video",seconds=round(sec+offset,2),reformation=witness))
    for path in sorted({r["path"] for r in selected}):
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(path)
        raw_hash=prior.file_sha(path)
        try:
            for rec in sorted([r for r in selected if r["path"]==path],key=lambda r:r["seconds"]):
                item=dict(rec)
                del item["path"]
                frame=item.pop("frame")
                cap.set(cv2.CAP_PROP_POS_MSEC,1000*rec["seconds"]) if frame is None else cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=cap.read()
                if not ok:
                    raise ValueError((path,rec["seconds"]))
                hand,board=CAMERAS[item["camera"]]
                item.update(hand_roi=hand,fretboard_roi=board,source_video_sha256=raw_hash)
                yield item,*pairs(image,hand,board)
        finally:
            cap.release()


def shared_photos(ten, supplement, previous):
    old={(r["player"],r["hold"]) for r in previous}
    grouped=defaultdict(list)
    for archive, admitted in [(ten,{"published"}),(supplement,{"dduka","keck","smallcalder"})]:
        for r in read_archive(archive):
            if r["split"]=="train" and r["pool"] in admitted and r["chord"] in ALLOWED and (r["player"],r["hold"]) not in old:
                grouped[r["pool"],r["chord"]].append((r,archive))
    for (pool,chord),items in sorted(grouped.items()):
        # Each pre-reviewed supplemental image is eligible. The paper's larger archive is capped per label.
        cap = (105 if chord=="Em" else 65 if chord=="F" else 45) if pool=="published" else len(items)
        for r,z in sorted(items,key=lambda pair:prior.sha(pair[0]["source"].encode()))[:cap]:
            rgb=np.asarray(Image.open(io.BytesIO(z.read(r["file"]))).convert("RGB"))
            if prior.sha(rgb.tobytes())!=r["sha256"]:
                raise ValueError(r["source"])
            yield dict(split="train",player=r["player"],hold=r["hold"],original_chord=chord,
                       source=r["source"],pool=pool,source_sha256=r.get("source_sha256",r["sha256"])),rgb,None


def nikon(ten):
    base=Path("scratch/finger_fret_20261108/albert_data")
    seen=Counter()
    for r in sorted((r for r in read_archive(ten) if r["pool"]=="annotated"), key=lambda r:prior.sha(r["source"].encode())):
        group,name=r["source"].split("/")[1:]
        chord=r["chord"]
        if chord not in ALLOWED or seen[group,chord]>=10:
            continue
        file=base/group/name
        bgr=cv2.imread(str(file));height,width=bgr.shape[:2]
        box=np.loadtxt(file.with_name(file.stem+"_hand.csv"),delimiter=",",ndmin=2).astype(int)
        (l,t),(right,b)=box
        roi=(l/width,t/height,right/width,b/height)
        hand=prepare_rgb(bgr[t:b,l:right])
        if prior.sha(hand.tobytes())!=r["sha256"]:
            raise ValueError(r["source"])
        w,h=right-l,b-t
        board_roi=(max(0,(l-.55*w)/width),max(0,(t-.2*h)/height),
                   min(1,(right+.55*w)/width),min(1,(b+.18*h)/height))
        board=prepare_rgb(crop_roi(bgr,board_roi)[0])
        seen[group,chord]+=1
        yield dict(split="train",player="Albert Nikon",hold=r["hold"],source=r["source"],original_chord=chord,
                   pool="nikon_pairs",camera=f"nikon-{group}",hand_roi=roi,fretboard_roi=board_roi,
                   source_sha256=prior.file_sha(file)),hand,board


def commons():
    if not (EVIDENCE/"commons_sources.json").is_file():
        return
    for r in prior.read(EVIDENCE/"commons_sources.json"):
        file=OUT/"commons"/r["file"]
        if prior.file_sha(file)!=r["sha256"]:
            raise ValueError(file)
        row=dict(split=r["split"],player=r["series"]+" Commons",hold="commons-"+r["file"],source=r["url"],
                 original_chord=r["chord"],pool="commons_pairs",camera=r["series"],hand_roi=r["hand_roi"],
                 fretboard_roi=r["fretboard_roi"],source_sha256=r["sha256"])
        yield row,*pairs(cv2.imread(str(file)),r["hand_roi"],r["fretboard_roi"])


def encoded(image):
    buffer=io.BytesIO()
    Image.fromarray(image).save(buffer,format="JPEG",quality=95,subsampling=0)
    data=buffer.getvalue()
    rgb=np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return data,prior.sha(rgb.tobytes())


def review():
    with zipfile.ZipFile(BASE) as old, zipfile.ZipFile(prior.TEN) as ten, zipfile.ZipFile(prior.SUPPLEMENT) as supplement, zipfile.ZipFile(CANDIDATES,"w") as z:
        previous=read_archive(old)
        groups=[restore_videos(previous,ten),nikon(ten),shared_photos(ten,supplement,previous),commons()]
        rows=[]
        for group in groups:
            for r,hand,board in group:
                k=len(rows);name=f"expansion/{k:04d}"
                if r["player"] in protected or r["source"] in protected:
                    raise ValueError("Reserved source in expansion")
                hand_b,hand_hash=encoded(hand)
                prior.put(z,name+"-h.jpg",hand_b)
                pair=board is not None
                if pair:
                    board_b,board_hash=encoded(board)
                    prior.put(z,name+"-b.jpg",board_b)
                else:
                    board_b,board_hash=hand_b,hand_hash
                rows.append(dict(**r,review_index=k,file=name+"-h.jpg",fretboard_file=name+("-b.jpg" if pair else "-h.jpg"),
                                 rgb_sha256=hand_hash,fretboard_rgb_sha256=board_hash,sha256=prior.sha(hand_b),
                                 fretboard_sha256=prior.sha(board_b),paired=pair,has_paired_views=pair,
                                 view_kind="paired_source" if pair else "common_auxiliary",chord=r["original_chord"] if r["original_chord"] in prior.LABELS else "other"))
        pack_json(z,"rows.json",rows)
    with zipfile.ZipFile(CANDIDATES) as z:
        # One index per individual photo or source-registered video hold.
        first={}
        for r in rows:
            first.setdefault((r["player"],r["hold"]),r)
        items=list(first.values())
        for page,start in enumerate(range(0,len(items),60)):
            part=items[start:start+60]
            sheet=Image.new("RGB",(10*103,((len(part)+9)//10)*106),"#222222")
            draw=ImageDraw.Draw(sheet)
            for i,r in enumerate(part):
                im=Image.open(io.BytesIO(z.read(r["fretboard_file"])))
                im.thumbnail((102,86))
                x,y=i%10*103,i//10*106
                sheet.paste(im,(x,y));draw.text((x,y+85),f"{r['review_index']} {r['original_chord']}",fill="white")
            sheet.save(OUT/f"review-{page:02d}.jpg",quality=91)
    print("Candidate rows",len(rows),dict(Counter(r["pool"] for r in rows)),flush=True)


def rows_images(z, rows):
    for r in rows:
        for key in set((r["file"],r["fretboard_file"])):
            yield np.asarray(Image.open(io.BytesIO(z.read(key))).convert("RGB"))


def signature_table(images):
    exact=set()
    p,d=[],[]
    for image in images:
        for oriented in (image,image[:,::-1]):
            h=prior.sha(oriented.tobytes())
            if h in exact:
                continue
            exact.add(h)
            ph,dh,_=perceptual(oriented)
            p.append(ph);d.append(dh)
    return exact,np.stack(p),np.stack(d)


def collide(images, table):
    ref,p,d=table
    for im in images:
        if prior.sha(im.tobytes()) in ref:
            return "exact"
        ph,dh,_=perceptual(im)
        if np.any(near(distances(p,ph),distances(d,dh))):
            return "perceptual"
    return None


def historical_pixels():
    for folder in (Path("scratch/award_test/frozen"),Path("scratch/award_confirmation/frozen")):
        yield from np.load(folder/"fields.npy",mmap_mode="r")
    with zipfile.ZipFile("scratch/five_confirmation/five-chord-confirmation.zip") as z:
        yield from rows_images(z,read_archive(z))


def counter_report(rows):
    report=prior.summarize(rows)
    for split in report:
        for chord,rec in report[split].items():
            selected=[r for r in rows if r["chord"]==chord and r["split"]==split]
            videos=[r for r in selected if r["pool"]=="paired_video"]
            rec["paired_source_ids"]=rec["identified_video_players"]
            rec["identified_video_players"]=sorted({r["player"] for r in videos})
            rec["video_holds"]=len({(r["player"],r["hold"]) for r in videos})
            rec["all_holds"]=len({(r["player"],r["hold"]) for r in selected})
    return report


def package():
    blocked=protected_identities()
    decisions=prior.read(EVIDENCE/"source_decisions.json")
    rejected=set(decisions["source_hold_exclusions"])
    near_state=Counter()
    test=signature_table(historical_pixels())
    temp=TARGET.with_suffix(".partial")
    with zipfile.ZipFile(BASE) as base, zipfile.ZipFile(CANDIDATES) as new, zipfile.ZipFile(temp,"w") as out:
        old=read_archive(base)
        if len([r for r in old if r["split"]=="train"])!=595:
            raise ValueError("Base training data changed")
        initial_counts=dict(Counter(r["split"] for r in old))
        base_exclusions=set(decisions["base_hold_exclusions"])
        old=[r for r in old if not (r["split"]=="train" and r["pool"]=="published" and r["hold"] in base_exclusions)]
        old_train=[r for r in old if r["split"]=="train"]
        old_val=[r for r in old if r["split"]=="validation"]
        train_ref=signature_table(rows_images(base,old_train))
        for r in old:
            if r["player"] in blocked or r["source"] in blocked:
                raise ValueError("Frozen name crosses original fit")
            if collide(rows_images(base,[r]),test):
                raise ValueError("Existing fitting data overlaps a registered holdout")
        candidates=read_archive(new)
        extra_val=[]
        for r in (r for r in candidates if r["split"]=="validation"):
            ims=list(rows_images(new,[r]))
            reason=collide(ims,train_ref) or collide(ims,test)
            if r["hold"] in rejected or reason:
                near_state["development/"+str(reason or "visual review")]+=1
            else:
                extra_val.append(r)
        def validation_images():
            yield from rows_images(base,old_val)
            yield from rows_images(new,extra_val)
        val_ref=signature_table(validation_images())
        extra=[]
        screened_photos=[]
        prev_sources={(r["player"],r["hold"]) for r in old_train}
        for r in (r for r in candidates if r["split"]=="train"):
            if r["player"] in blocked or r["source"] in blocked:
                raise ValueError("Reserved source entering training")
            if r["hold"] in rejected:
                near_state["training/visual review"]+=1
                continue
            ims=list(rows_images(new,[r]))
            collision=collide(ims,test) or collide(ims,val_ref)
            if collision:
                near_state["training/protected "+collision]+=1
                continue
            if r["pool"]!="paired_video":
                if (r["player"],r["hold"]) in prev_sources:
                    raise ValueError("Base photo source is repeated")
                # Comparing against earlier study photos catches cross-archive aliases.
                # Distinct named physical video repetitions remain identified by their hold.
                if collide(ims,train_ref):
                    near_state["training/existing near photo"]+=1
                    continue
                keys=[perceptual(im)[:2] for im in ims]
                if screened_photos:
                    p,d=map(np.stack,zip(*screened_photos))
                    if any(np.any(near(distances(p,ph),distances(d,dh))) for ph,dh in keys):
                        near_state["training/new near photo"]+=1
                        continue
                screened_photos.extend(keys)
                screened_photos.extend(perceptual(im[:,::-1])[:2] for im in ims)
            extra.append(r)
        additions=extra+extra_val
        rows=old+additions
        for r in rows:
            if r["chord"] not in set(prior.LABELS)|{"other"} or r["split"] not in {"train","validation"}:
                raise ValueError(r)
        for k in ("source","player","hold"):
            a={r[k] for r in rows if r["split"]=="train"}
            b={r[k] for r in rows if r["split"]=="validation"}
            if a&b:
                raise ValueError(f"{k} crosses a split")
        for z,rr in [(base,old),(new,additions)]:
            files=sorted({r[key] for r in rr for key in ("file","fretboard_file")})
            for name in files:
                prior.put(out,name,z.read(name))
        for name in ("labels.json","website-backbone.pt","source_attribution.json"):
            prior.put(out,name,base.read(name))
        counts=counter_report(rows)
        overview=dict(counts=counts,rows=len(rows),split_counts=dict(Counter(r["split"] for r in rows)),
            initial_rows=initial_counts, base_rows=dict(Counter(r["split"] for r in old)),added_rows=dict(Counter(r["split"] for r in additions)),
            counts_by_original_chord={split:dict(Counter(r["original_chord"] for r in rows if r["split"]==split)) for split in ("train","validation")},
            counts_by_pool={split:dict(Counter(r["pool"] for r in rows if r["split"]==split)) for split in ("train","validation")},
            additional_holds={split:len({(r["player"],r["hold"]) for r in additions if r["split"]==split}) for split in ("train","validation")},
            input_pins={str(p):h for p,h in {BASE:"e739cac8a5f7b56517202922d5f25f6e52cda93d3da08e455f26d9e5026e5c1f",**prior.PINNED}.items()},
            camera_protocol="Retained original rows preserve their exact encoded pixels. The source review removes a small number of unusable published reference images. Added video views come from the identical camera frame using the registered hand and fretboard rectangles. Nikon uses the author-annotated hand and the surrounding source fretboard. Archive-only still crops have a shared view and one source vote per collection.",
            balancing="One class vote, equal group within class, equal hold within group, equal frame within hold. Separately list original unsupported chord labels.",
            protected_cohorts=FROZEN, reserved_next_confirmation=sorted(RESERVED),
            duplicate_screen=dict(cutoffs="Normal and reflected decoded pixels, border-stripped perceptual Hamming <=8, gradient <=5, or both <=14/9.",exclusions=dict(near_state),
                protected_images_and_reflections=len(test[0]),existing_training_images_and_reflections=len(train_ref[0]),
                development_images_and_reflections=len(val_ref[0]),retained_cross_split_or_test_hits=0),
            rights="Educational research only, privately stored. Preserve individual source licenses and training-only provider partitions. Publish metadata and aggregate statistics. Raw/derived third-party pixels remain private.",
            identity_limit="Source collections that do not identify individual people count as one group. Matching known source IDs and screened images were excluded. Unknown people across anonymous archives cannot be ruled out.",
            validation="Jared, YB, and the Elenaf Commons series remain exclusive to development in this fit. New within-video performances have explicit re-formation evidence. Each Wikimedia photo is one original shot, with one frame and one vote. All development groups are disjoint from fitting groups.",
            training_players=sorted({r["player"] for r in rows if r["split"]=="train"}),
            development_players=sorted({r["player"] for r in rows if r["split"]=="validation"}),
            training_sources=sorted({r["source"] for r in rows if r["split"]=="train"}),
            development_sources=sorted({r["source"] for r in rows if r["split"]=="validation"}))
        overview["player_aliases"]=sorted(set(ALIASES+overview["training_players"]+overview["development_players"]))
        if (EVIDENCE/"commons_sources.json").is_file():
            pack_json(out,"commons_attribution.json",prior.read(EVIDENCE/"commons_sources.json"))
        pack_json(out,"preparation.json",overview)
        pack_json(out,"rows.json",rows)
    temp.replace(TARGET)
    receipt=dict(archive=TARGET.name,archive_sha256=prior.file_sha(TARGET),bytes=TARGET.stat().st_size,
                 recipe_sha256=prior.file_sha(Path(__file__)),source_decisions_sha256=prior.file_sha(EVIDENCE/"source_decisions.json"),**overview)
    (EVIDENCE/"inputs.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:receipt[k] for k in ("archive_sha256","bytes","split_counts","added_rows","additional_holds","counts_by_original_chord")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("review","package"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    protected=protected_identities()
    if prior.file_sha(BASE)!="e739cac8a5f7b56517202922d5f25f6e52cda93d3da08e455f26d9e5026e5c1f" or any(prior.file_sha(p)!=h for p,h in prior.PINNED.items()):
        raise ValueError("A pinned input changed")
    (review if args.stage=="review" else package)()
