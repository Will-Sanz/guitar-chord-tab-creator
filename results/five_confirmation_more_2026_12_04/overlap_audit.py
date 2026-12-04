"""Check both confirmation views against known project inputs. Run from repository root."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

BASE = Path("scratch/five_confirmation_more")
PUBLIC = Path(__file__).parent
EXPANDED = None
POPCOUNT = np.array([i.bit_count() for i in range(256)], np.uint8)


def frames(path, name, paired=False):
    with zipfile.ZipFile(path) as archive:
        for r in json.loads(archive.read("rows.json")):
            keys = {"file", "fretboard_file"} if paired else {"file"}
            for filename in sorted({r[k] for k in keys}):
                yield np.asarray(Image.open(io.BytesIO(archive.read(filename))).convert("RGB")), (
                    name, r["player"], r.get("source", r.get("recording")), r["hold"], filename)


def previous_inputs():
    for path, name, pairs in (
            ("scratch/five_confirmation/five-chord-confirmation.zip","first_five_confirmation",True),
            ("scratch/five_chord/five-chord-inputs.zip","five_train_dev",True),
            ("scratch/award_train/fret-ten-training.zip","ten_legacy_train_dev_and_history",False),
            ("scratch/award_followup/source-photos.zip","photo_supplement",False)):
        yield from frames(path, name, pairs)
    if EXPANDED is not None:
        yield from frames(EXPANDED,"new_expanded_training_and_development",True)
    for name, folder in (("old_60","scratch/award_test/frozen"),("old_30","scratch/award_confirmation/frozen"),
                         ("bm_development","scratch/award_test/development_bm")):
        path = Path(folder)
        for r, image in zip(json.loads((path/"rows.json").read_bytes()), np.load(path/"fields.npy",mmap_mode="r"), strict=True):
            yield image, (name,r["player"],r.get("recording",r.get("source")),r["hold"],r["sha256"])
    for name, path, fields, rowpath in (
            ("older_ta","scratch/ta_edges_20261111/inputs.npz","images","scratch/ta_edges_20261111/rows.json"),
            ("older_smallcalder","scratch/nine_goal_20261111/public_photo_inputs.npz","images","scratch/nine_goal_20261111/public_photo_rows.json")):
        with np.load(path,allow_pickle=False) as z:
            images = z[fields]
        for i,(r,image) in enumerate(zip(json.loads(Path(rowpath).read_bytes()),images,strict=True)):
            yield image,(name,r.get("instructor_id",name),str(r.get("source_id",r.get("corpus",name))),
                         str(r.get("hold_id",i)),str(r.get("frame_id",i)))


def thumbnail(rgb):
    delta = np.max(np.abs(rgb.astype(np.int16) - np.array([124,116,104])), axis=2)
    yy = np.flatnonzero(np.mean(delta>3,axis=1)>.12)
    xx = np.flatnonzero(np.mean(delta>3,axis=0)>.12)
    if len(yy) and len(xx):
        rgb = rgb[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1]
    return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(144,144),interpolation=cv2.INTER_AREA)


def signature(gray):
    small = cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8,:8].ravel()[1:]
    horizontal = cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    return np.packbits(dct>np.median(dct)),np.packbits(horizontal[:,1:]>horizontal[:,:-1])


def run():
    cv2.setNumThreads(1)
    ref, refs, exact, seen, groups = [],[],set(),set(),Counter()
    sources, players = set(),set()
    for rgb, key in previous_inputs():
        groups[key[0]]+=1
        sources.add(str(key[2])); players.add(str(key[1]))
        h = hashlib.sha256(rgb.tobytes()).hexdigest()
        exact.add(h)
        if h not in seen:
            seen.add(h);ref.append(thumbnail(rgb));refs.append(key)
    print(f"Loaded {len(ref)} distinct reference crops from {dict(groups)}",flush=True)
    ph, dh = map(np.stack, zip(*(signature(gray) for gray in ref)))
    orb = cv2.ORB_create(nfeatures=280,edgeThreshold=9,patchSize=19,fastThreshold=11)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    orb_cache = {}
    confirmed, review, counts = [],{},Counter()
    test_archive = BASE/"five-chord-confirmation.zip"
    with zipfile.ZipFile(test_archive) as z:
        rows=json.loads(z.read("rows.json")); manifest=json.loads(z.read("manifest.json"))
        for row in rows:
            for key in ("file", "fretboard_file"):
                rgb=np.asarray(Image.open(io.BytesIO(z.read(row[key]))).convert("RGB"))
                for direction, img in (("normal",rgb),("reflected",rgb[:,::-1])):
                    counts["view_frames_with_orientations"]+=1
                    if hashlib.sha256(img.tobytes()).hexdigest() in exact:
                        counts["exact_matches"]+=1
                    t=thumbnail(img); p,d=signature(t)
                    pd=POPCOUNT[np.bitwise_xor(p,ph)].sum(1)
                    dd=POPCOUNT[np.bitwise_xor(d,dh)].sum(1)
                    flags=(pd<=8)|(dd<=5)|((pd<=14)&(dd<=9))
                    counts["global_candidate_pairs"]+=int(flags.sum())
                    if row["seconds"] != row["center_seconds"]:
                        continue
                    neighbor=np.argsort(pd+dd,kind="stable")[:10]
                    tk,td=orb.detectAndCompute(t,None)
                    for j in set(map(int,neighbor))|set(map(int,np.flatnonzero(flags))):
                        if j not in orb_cache:
                            orb_cache[j]=orb.detectAndCompute(ref[j],None)
                        rk,rd=orb_cache[j]
                        if td is None or rd is None or len(rd)<2:continue
                        matches=[x for x,y in matcher.knnMatch(td,rd,k=2) if x.distance<.73*y.distance]
                        n,area=0,0.
                        if len(matches)>=5:
                            aa=np.float32([tk[m.queryIdx].pt for m in matches])
                            bb=np.float32([rk[m.trainIdx].pt for m in matches])
                            _,mask=cv2.estimateAffinePartial2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=2.2)
                            if mask is not None and int(mask.sum())>=4:
                                keep=mask.ravel().astype(bool);n=int(keep.sum())
                                area=min(cv2.contourArea(cv2.convexHull(arr[keep])) for arr in (aa,bb))/144**2
                        strength=n>=10 and n/max(1,len(matches))>=.45 and area>=.06
                        item=dict(hold=row["hold"],view=key,orientation=direction,reference=list(refs[j]),phash=int(pd[j]),dhash=int(dd[j]),inliers=n,area=round(area,3))
                        if strength:confirmed.append(item)
                        group=(row["hold"],refs[j][0],refs[j][2])
                        rank=(int(pd[j]+dd[j])-min(n,20),-n)
                        if group not in review or rank<review[group][0]:
                            review[group]=(rank,item,t,ref[j])
    nearest=sorted(review.values(),key=lambda v:v[0])
    show=[];picked=set()
    for item in nearest:
        if item[1]["hold"] in picked:continue
        picked.add(item[1]["hold"]);show.append(item)
        if len(show)==15:break
    canvas=Image.new("RGB",(5*222,3*133),"white");draw=ImageDraw.Draw(canvas)
    for i,(_,details,a,b) in enumerate(show):
        x=i%5*222;y=i//5*133
        for j,field in enumerate((a,b)):
            canvas.paste(Image.fromarray(field).resize((107,107)),(x+j*109,y))
        draw.text((x,y+109),f"{details['reference'][0]} {details['phash']} / {details['dhash']}",fill="black")
    canvas.save(BASE/"overlap-review.jpg",quality=92)
    ids={s["id"] for s in manifest["sources"]}
    result=dict(archive_sha256=hashlib.sha256(test_archive.read_bytes()).hexdigest(),distinct_reference_images=len(ref),
        references_by_pool=dict(groups),statistics=dict(counts),strong_affine_matches=confirmed,
        reference_named_player_intersection=sorted(set(manifest["people"])&players),reference_source_video_intersection=sorted(s for s in ids if any(s in t for t in sources)),
        method="Decoded and horizontally reflected exact RGB, padding-stripped 63-bit DCT and 64-bit gradient Hamming against every distinct reference field. Candidate cut-offs are p<=8 or d<=5 or both p<=14,d<=9. ORB plus affine RANSAC tests every threshold hit and top ten combined-hash neighbors for the center frame of each hold/view and each reflected center. Strong match requires >=10 inliers, >=45% of ratio-filtered matches and >=6% spanning both images.",
        visual_review_candidates=[v[1] for v in show],limitations="Anonymous legacy-photo identities are unavailable. The image screen detects many common duplicate types but cannot establish independence at the person level for anonymous data.")
    (PUBLIC/"overlap.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:result[k] for k in ("statistics","strong_affine_matches","reference_named_player_intersection","reference_source_video_intersection")},flush=True)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expanded-training",type=Path)
    args=cli.parse_args()
    EXPANDED=args.expanded_training
    run()
