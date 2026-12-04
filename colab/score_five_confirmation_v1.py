"""Score the development-selected browser graph and the deployed website on frozen guitar holds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from supervised_model import normalized, sha256

FOCUS = ["C","D","E","Em","G"]
CONTROLS = ["A","Am","Dm"]
CONTROL_LABELS = ["G","C","D","A","E","Em","Am","Dm","F","unknown"]
CONTROL_SHA = "200b4d9e745dfbd2f483af859125a79eefd8077a25c683765adfc4d52a08cbd9"
CUTOFF = .40


def read(path):
    return json.loads(path.read_bytes())


def file_hash(raw):
    return hashlib.sha256(raw).hexdigest()


def frozen(data, freeze_path):
    freeze = read(freeze_path)
    if sha256(data) != freeze["archive_sha256"]:
        raise ValueError("Confirmation archive differs from its freeze.")
    folder = freeze_path.parent
    if sha256(folder/"manifest.json") != freeze["manifest_sha256"]:
        raise ValueError("Confirmation manifest differs from its freeze.")
    manifest = read(folder/"manifest.json")
    design = read(folder/"design.json")
    if sha256(folder/"design.json") != manifest["design_sha256"] or design["targets"] != FOCUS or design["controls"] != CONTROLS:
        raise ValueError("The test design changed.")
    players = {r["player"] for r in design["performers"]}
    holds = {(h["player"],h["hold"]):h for h in manifest["holds"]}
    if len(holds)!=len(manifest["holds"]) or {p for p,_ in holds} != players or len(players)!=3:
        raise ValueError("Missing or duplicate test hold or performer.")
    groups = defaultdict(list)
    with zipfile.ZipFile(data) as z:
        if file_hash(z.read("manifest.json")) != freeze["manifest_sha256"] or json.loads(z.read("labels.json")) != FOCUS:
            raise ValueError("Bundled manifest or labels do not match the registration.")
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate file names in the test archive.")
        rows = json.loads(z.read("rows.json"))
        fields = {"hand":[],"fretboard":[]}
        for i,row in enumerate(rows):
            key = (row["player"],row["hold"])
            expected = holds[key]
            if row["split"]!="test" or any(row[k]!=expected[k] for k in ("source","chord","original_chord","primary","repetition")):
                raise ValueError(f"Unexpected registered label or role in {key}")
            groups[key].append(i)
            for view,name,encoded_hash,rgb_hash in (("hand","file","sha256","rgb_sha256"),
                    ("fretboard","fretboard_file","fretboard_sha256","fretboard_rgb_sha256")):
                raw=z.read(row[name])
                if file_hash(raw)!=row[encoded_hash]:
                    raise ValueError(f"Changed PNG bytes in {key}")
                with Image.open(io.BytesIO(raw)) as im:
                    if im.size!=(224,224) or im.mode!="RGB":
                        raise ValueError("Expected a 224x224 RGB test crop.")
                    rgb=np.array(im)
                if file_hash(rgb.tobytes())!=row[rgb_hash]:
                    raise ValueError(f"Changed RGB pixels in {key}")
                fields[view].append(rgb)
    if set(groups)!=set(holds):
        raise ValueError("One or more registered holds are missing.")
    for key,ids in groups.items():
        actual=sorted(rows[i]["seconds"] for i in ids)
        expected=sorted(holds[key]["frame_times"])
        if len(ids)!=5 or len(set(actual))!=5 or len(expected)!=5 or not np.allclose(actual,expected,rtol=0,atol=.000001):
            raise ValueError(f"The five scheduled frame times differ for {key}")
    primary=[h for h in holds.values() if h["primary"] and h["chord"] in FOCUS]
    controls=[h for h in holds.values() if h["chord"]=="other"]
    normal=[h for h in holds.values() if h["chord"] in FOCUS]
    known={(h["player"],h["chord"],h["repetition"]) for h in normal}
    if (len(known)!=len(normal) or len(normal)+len(controls)!=len(holds) or
            len(primary)!=freeze["primary_target_holds"] or len(controls)!=freeze["control_holds"] or
            any(h["primary"] for h in controls) or
            Counter((h["player"],h["original_chord"]) for h in controls)!=Counter((p,c) for p in players for c in CONTROLS)):
        raise ValueError("Primary and control support differs from the registered design.")
    complete = known=={(p,c,r) for p in players for c in FOCUS for r in (1,2)}
    reps = (1,2) if complete else (1,)
    if {(h["player"],h["chord"],h["repetition"]) for h in primary}!={(p,c,r) for p in players for c in FOCUS for r in reps}:
        raise ValueError("The registered primary cohort is unbalanced.")
    return freeze, holds, groups, rows, {view:np.stack(imgs) for view,imgs in fields.items()}


def model_files(candidate, website):
    selected=read(candidate/"selection.json")
    meta, baseline=read(candidate/"model.json"),read(website/"model.json")
    agreed = read(ROOT/"results/five_chord_2026_12_04/inputs.json")["archive_sha256"]
    source=(ROOT/"colab/five_chord_study.py").read_bytes().rstrip(b"\n")
    # Colab's %%writefile can add or omit a final newline without changing any Python statement.
    source_hashes={file_hash(source+ending) for ending in (b"",b"\n",b"\n\n")}
    if (selected["independent_test_used_for_selection"] or selected["identity"]["data_sha256"]!=agreed or
            selected["identity"]["code_sha256"] not in source_hashes or selected["hardware"]["provider"]!="Google Colab" or
            selected["hardware"]["device"]!="cuda" or
            selected["checkpoint_sha256"]!=meta["checkpoint_sha256"] or
            selected["selected"]!=meta["crop"]+"-"+meta["normalization"] or
            meta["labels"]!=FOCUS+["unknown"] or meta["crop"] not in ("hand","fretboard") or meta["cutoff"]!=CUTOFF or
            meta["validation_hold_decisions_matched"]!=len(selected["validation"]["holds"])):
        raise ValueError("The exported candidate does not match the Colab development selection.")
    by_name={r["name"]:r for r in selected["comparison"]}
    if max(by_name,key=lambda name:(by_name[name]["macro_recall"],-by_name[name]["nll"]))!=selected["selected"]:
        raise ValueError("Candidate is not the recorded development winner.")
    for folder,info in ((candidate,meta),(website,baseline)):
        name=info["file"]
        if Path(name).name!=name or not name.endswith(".onnx") or sha256(folder/name)!=info["onnx_sha256"]:
            raise ValueError("ONNX model file differs from its metadata.")
    if baseline["onnx_sha256"]!=CONTROL_SHA or baseline["labels"]!=CONTROL_LABELS:
        raise ValueError("This is not the registered nine-chord website model.")
    return selected,meta,baseline


def predict(model, fields, is_candidate, labels):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
    output=["logits","probabilities"] if is_candidate else ["logits"]
    batches=[]
    for i in range(0,len(fields),12):
        outputs=session.run(output,{"input":normalized(fields[i:i+12])})
        logits=outputs[0]
        p=np.exp(logits-logits.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        if p.ndim!=2 or p.shape[1]!=len(labels) or not np.isfinite(p).all():
            raise ValueError("Invalid classifier probabilities.")
        if is_candidate:
            np.testing.assert_allclose(p,outputs[1],atol=1e-6,rtol=1e-5)
            p=outputs[1]
        batches.append(p)
    return np.concatenate(batches)


def wilson95(hits,n):
    if not n:
        return None
    z=1.959963984540054
    phat=hits/n
    den=1+z*z/n
    center=(phat+z*z/(2*n))/den
    radius=z*math.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
    return [max(0.,center-radius),min(1.,center+radius)]


def summarize(calls, control=False):
    hits=0
    by_chord,by_player=defaultdict(lambda:[0,0]),defaultdict(lambda:[0,0])
    forced=0
    for h in calls:
        hit=int(h["focused_predicted"]!="unknown" if control else h["focused_predicted"]==h["truth"])
        hits+=hit
        for tally,key in ((by_chord,h["truth"]),(by_player,h["player"])):
            tally[key][0]+=hit
            tally[key][1]+=1
        forced+=int(h["forced_five_predicted"]==h["truth"])
    n=len(calls)
    out=dict(total=n,by_chord=dict(by_chord),by_player=dict(by_player))
    if control:
        out.update(false_accepts=hits,false_accept_rate=hits/n if n else None)
    else:
        out.update(correct=hits,accuracy=hits/n if n else None,forced_five_correct=forced,wilson95=wilson95(hits,n))
    return out


def score(fields,meta,folder,view,is_candidate,freeze,holds,groups,rows):
    labels=meta["labels"]
    p=predict(folder/meta["file"],fields[view],is_candidate,labels)
    ids_focus=[labels.index(c) for c in FOCUS]
    decisions=[]
    for key,ids in sorted(groups.items()):
        hold=holds[key]
        ordered=sorted(ids,key=lambda i:rows[i]["seconds"])
        frames=p[ordered]
        mean=frames.mean(axis=0)
        peak=float(mean.max())
        native=labels[int(mean.argmax())] if peak>=CUTOFF else "unknown"
        group="controls" if hold["chord"]=="other" else "primary" if hold["primary"] else "replication"
        decisions.append(dict(player=hold["player"],hold=hold["hold"],source=hold["source"],truth=hold["original_chord"],
                              repetition=hold["repetition"],group=group,native_predicted=native,
                              focused_predicted=native if native in FOCUS else "unknown",confidence=peak,
                              forced_five_predicted=FOCUS[int(mean[ids_focus].argmax())],
                              frame_seconds=[rows[i]["seconds"] for i in ordered],mean_probabilities=mean.tolist(),
                              frame_probabilities=frames.tolist()))
    out={name:summarize([h for h in decisions if h["group"]==name],name=="controls")
         for name in ("primary","replication","controls")}
    return dict(**out,labels=labels,crop=view,cutoff=CUTOFF,onnx_sha256=meta["onnx_sha256"],
                manifest_sha256=freeze["manifest_sha256"],archive_sha256=freeze["archive_sha256"],
                scorer_sha256=sha256(__file__),holds=decisions)


def release(a,b):
    ac,bc=a["primary"]["correct"],b["primary"]["correct"]
    n=a["primary"]["total"]
    if not n or any(a[g]["total"]!=b[g]["total"] for g in ("primary","replication","controls")):
        raise ValueError("Paired score denominators differ.")
    target=(3*n+3)//4
    af,bf=a["controls"]["false_accepts"],b["controls"]["false_accepts"]
    requirements=dict(reaches_75_percent=ac>=target,beats_website=ac>bc,
                      no_increase_in_unsupported_false_accepts=af<=bf)
    return dict(primary=dict(candidate_correct=ac,website_correct=bc,total=n,target=target),
                replication=dict(candidate_correct=a["replication"]["correct"],website_correct=b["replication"]["correct"],
                                 total=a["replication"]["total"]),
                controls=dict(candidate_false_accepts=af,website_false_accepts=bf,total=a["controls"]["total"]),
                requirements=requirements,passes_release_gate=all(requirements.values()),
                candidate_onnx_sha256=a["onnx_sha256"],website_onnx_sha256=b["onnx_sha256"],
                manifest_sha256=a["manifest_sha256"],scorer_sha256=sha256(__file__))


def main(data,freeze_path,candidate,website,output):
    selected,meta,baseline=model_files(candidate,website)
    f,holds,groups,rows,images=frozen(data,freeze_path)
    training_inputs=read(ROOT/"results/five_chord_2026_12_04/inputs.json")
    visible_training_people={p for part in training_inputs["counts"]["train"].values() for p in part["identified_video_players"]}
    development_people={h["player"] for h in selected["validation"]["holds"]}
    if {p for p,_ in holds} & (visible_training_people | development_people):
        raise ValueError("A registered test performer also appears in known training or development.")
    a=score(images,meta,candidate,meta["crop"],True,f,holds,groups,rows)
    b=score(images,baseline,website,"hand",False,f,holds,groups,rows)
    decision=release(a,b)
    decision.update(selected_recipe=selected["selected"],checkpoint_sha256=selected["checkpoint_sha256"])
    records={"five-chord-score.json":a,"website-score.json":b,"release-decision.json":decision}
    output.mkdir(exist_ok=True,parents=True)
    for name,value in records.items():
        path=output/name
        if path.is_file() and read(path)!=value:
            raise ValueError(f"A different score already exists at {name}.")
    for name,value in records.items():
        path=output/name
        if not path.exists():
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(value,indent=1,allow_nan=False)+"\n")
            tmp.replace(path)
    print(json.dumps(decision,indent=2))
    return decision


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--freeze",type=Path,default=ROOT/"results/five_confirmation_2026_12_04/freeze.json")
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--website",type=Path,default=ROOT/"web")
    parser.add_argument("--output",type=Path,default=ROOT/"results/five_confirmation_2026_12_04")
    args=parser.parse_args()
    main(args.data,args.freeze,args.candidate,args.website,args.output)
