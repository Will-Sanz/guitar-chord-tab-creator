"""Check the new Wikimedia photographs against prior project, test and warm-start material."""
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"results/five_confirmation_2026_12_04"))
import overlap_audit as earlier
from colab.prepare_five_chord import sha
from colab.prepare_five_chord_expanded import commons

def main():
    cv2.setNumThreads(2)
    ids=set()
    images=[]
    keys=[]
    for rgb,key in earlier.previous_inputs():
        h=sha(rgb.tobytes())
        if h in ids:
            continue
        ids.add(h)
        images.append(earlier.thumbnail(rgb))
        keys.append(key)
    p,d=map(np.stack,zip(*(earlier.signature(i) for i in images)))
    pop=earlier.POPCOUNT
    orb=cv2.ORB_create(nfeatures=450,edgeThreshold=8,patchSize=19,fastThreshold=10)
    cache={}
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    hits=[]
    exact=[]
    strongest={}
    for row,hand,board in commons():
        for kind,field in (("original",cv2.cvtColor(cv2.imread(str(ROOT/"scratch/five_expanded/commons"/row["hold"].removeprefix("commons-"))), cv2.COLOR_BGR2RGB)),("hand",hand),("fretboard",board)):
            for orientation,arr in (("normal",field),("reflected",field[:,::-1])):
                if sha(arr.tobytes()) in ids:
                    exact.append(row["hold"])
                gray=earlier.thumbnail(arr)
                a,b=earlier.signature(gray)
                pd=pop[np.bitwise_xor(a,p)].sum(1)
                dd=pop[np.bitwise_xor(b,d)].sum(1)
                near=(pd<=8)|(dd<=5)|((pd<=14)&(dd<=9))
                ranks=np.argsort(pd+dd,kind="stable")[:30]
                tk,td=orb.detectAndCompute(gray,None)
                if td is None:
                    continue
                for j in set(map(int,ranks))|set(map(int,np.flatnonzero(near))):
                    if j not in cache:
                        cache[j]=orb.detectAndCompute(images[j],None)
                    rk,rd=cache[j]
                    if rd is None or len(rd)<2:continue
                    ms=[x for x,y in matcher.knnMatch(td,rd,k=2) if x.distance<.73*y.distance]
                    if len(ms)<8:continue
                    aa=np.float32([tk[m.queryIdx].pt for m in ms]);bb=np.float32([rk[m.trainIdx].pt for m in ms])
                    _,mask=cv2.estimateAffinePartial2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=2.5)
                    if mask is None:continue
                    good=mask.ravel().astype(bool);n=int(good.sum())
                    if n<5:continue
                    area=min(cv2.contourArea(cv2.convexHull(v[good])) for v in (aa,bb))/144**2
                    evidence=dict(hold=row["hold"],view=kind,orientation=orientation,reference=keys[j],p=int(pd[j]),d=int(dd[j]),inliers=n,area=round(area,3))
                    if n>=10 and n/len(ms)>=.45 and area>=.06:hits.append(evidence)
                    if strongest.get(row["hold"],{}).get("inliers",-1)<n:strongest[row["hold"]]=evidence
    receipt=dict(distinct_reference_crops=len(ids),source_photos=31,numerical_candidates=hits,
        exact_matches=exact,strongest_geometric_neighbors=list(strongest.values()),
        method="Each original Commons photo plus both registered crop views, normally oriented and reflected. Against all archived source images check padding-stripped DCT/gradient hashes and use ORB+affine RANSAC on each strict hash hit and the 30 nearest combined hashes. Strong geometry needs 10 inliers, 45% consensus and coverage of 6% of both fields.")
    (Path(__file__).parent/"commons_overlap.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(len(ids),len(hits),exact,flush=True)
    for h in hits:print(h,flush=True)

if __name__=="__main__":main()
