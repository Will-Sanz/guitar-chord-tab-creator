"""Colab training and portable inference for the ten-chord MobileNetV2 candidate."""
import hashlib
import json
import math
import os
import platform
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models import mobilenet_v2

LABELS = ["G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "Bm", "unknown"]
OLD = LABELS[:8] + ["unknown"]
SEED = 581
EPOCHS, STEPS, BATCH = 18, 48, 32
RECIPES = ("guitar-warm-start", "published-fretboards")
MEAN, STD = (.485,.456,.406), (.229,.224,.225)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=1, allow_nan=False))
    temp.replace(path)


def network():
    model = mobilenet_v2(weights=None)
    model.classifier = torch.nn.Linear(model.last_channel, len(LABELS))
    return model


def initialize(checkpoint):
    original = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if list(original["metadata"]["labels"]) != OLD:
        raise ValueError("Unexpected starting chord order")
    teacher = mobilenet_v2(weights=None)
    teacher.classifier = torch.nn.Linear(teacher.last_channel, len(OLD))
    teacher.load_state_dict(original["state_dict"])
    student = network()
    student.features.load_state_dict(teacher.features.state_dict())
    with torch.no_grad():
        for i, chord in enumerate(OLD):
            j = LABELS.index(chord)
            student.classifier.weight[j].copy_(teacher.classifier.weight[i])
            student.classifier.bias[j].copy_(teacher.classifier.bias[i])
    return student, teacher.requires_grad_(False).eval()


def prepare(images, device):
    x = torch.from_numpy(np.stack(images)).to(device).permute(0,3,1,2).float() / 255
    return (x-x.new_tensor(MEAN)[None,:,None,None])/x.new_tensor(STD)[None,:,None,None]


def augment(image, rng):
    # Retain the nut, finger positions and fret spacing. Mimic camera framing and exposure.
    center = (111.5,111.5)
    matrix = cv2.getRotationMatrix2D(center, rng.uniform(-10,10), rng.uniform(.9,1.16))
    matrix[:,2] += rng.uniform(-6,6,2)
    x = cv2.warpAffine(image, matrix, (224,224), borderValue=(124,116,104))
    return np.clip((x.astype(np.float32)-128)*rng.uniform(.8,1.2)+128+rng.uniform(-14,14),0,255).astype(np.uint8)


def sample_weights(rows):
    players, holds, frames = defaultdict(set), defaultdict(set), Counter()
    for r in rows:
        c,p,h = r["chord"],r["player"],r["hold"]
        players[c].add(p); holds[c,p].add(h); frames[c,p,h]+=1
    if set(players) != set(LABELS):
        raise ValueError("Training split is missing an output class")
    w = np.array([1/(len(players[r["chord"]])*len(holds[r["chord"],r["player"]])*
                       frames[r["chord"],r["player"],r["hold"]]) for r in rows])
    return w/w.sum()


def measure(rows, probabilities):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["player"],r["hold"],r["chord"]].append(i)
    calls, counts, losses = [], defaultdict(lambda:[0,0]), []
    for (player,hold,truth),ids in groups.items():
        prob = probabilities[ids].mean(0)
        pred = LABELS[int(prob.argmax())] if float(prob.max())>=.4 else "unknown"
        counts[truth][0] += int(pred==truth); counts[truth][1]+=1
        calls.append(dict(player=player,hold=hold,truth=truth,predicted=pred))
        losses.append(-math.log(max(1e-12,float(prob[LABELS.index(truth)]))))
    return dict(correct=sum(v[0] for v in counts.values()), total=len(groups), per_chord=dict(counts),
                balanced_accuracy=float(np.mean([c/n for c,n in counts.values()])),
                nll=float(np.mean(losses)), holds=calls)


@torch.inference_mode()
def evaluate(model, rows, images, device):
    model.eval()
    p = [model(prepare(images[i:i+BATCH],device)).softmax(1).cpu().numpy() for i in range(0,len(rows),BATCH)]
    return measure(rows, np.concatenate(p))


def ranking(score):
    return score["balanced_accuracy"], -score["nll"]


def train(folder, out, recipe, run_identity, hardware):
    receipt = out / (recipe + ".json")
    weights = out / (recipe + ".pt")
    if receipt.is_file() and weights.is_file():
        old = json.loads(receipt.read_bytes())
        if old["identity"] == run_identity and old["weights_sha256"] == digest(weights):
            return old
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)
    rows = json.loads((folder/"rows.json").read_bytes())
    pools = {"project","annotated"} | ({"published"} if recipe=="published-fretboards" else set())
    train_rows = [r for r in rows if r["split"]=="train" and r["pool"] in pools]
    val_rows = [r for r in rows if r["split"]=="validation"]
    def read_rgb(r):
        image=cv2.imread(str(folder/r["file"]))
        if image is None:
            raise ValueError(f"Missing crop {r['file']}")
        return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    training = [read_rgb(r) for r in train_rows]; validation=[read_rgb(r) for r in val_rows]
    p=sample_weights(train_rows)
    target=np.array([LABELS.index(r["chord"]) for r in train_rows])
    student, teacher = initialize(folder/"website-backbone.pt")
    student=student.to("cuda"); teacher=teacher.to("cuda")
    opt=torch.optim.AdamW([{"params":student.features.parameters()},{"params":student.classifier.parameters()}],weight_decay=.002)
    common=[LABELS.index(c) for c in OLD[:-1]]
    best=None; history=[]; start=time.monotonic()
    for epoch in range(1,EPOCHS+1):
        student.eval()
        for i,block in enumerate(student.features):
            block.requires_grad_(i >= (len(student.features) if epoch<=3 else 14 if epoch<=9 else 10))
        decay=.15+.85*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))/2
        opt.param_groups[0]["lr"]=2e-5*decay;opt.param_groups[1]["lr"]=4e-4*decay
        total=0.
        for _ in range(STEPS):
            ix=rng.choice(len(training), BATCH, replace=True, p=p)
            x=prepare([augment(training[i],rng) for i in ix],"cuda")
            y=torch.as_tensor(target[ix],device="cuda")
            opt.zero_grad(set_to_none=True)
            logits=student(x)
            loss=torch.nn.functional.cross_entropy(logits,y,label_smoothing=.025)
            old_examples=y < len(common)
            if old_examples.any():
                with torch.no_grad():
                    soft=(teacher(x[old_examples])[:,:8]/2).softmax(1)
                kd=torch.nn.functional.kl_div((logits[old_examples][:,common]/2).log_softmax(1),soft,reduction="batchmean")
                loss=loss+.25*4*kd
            loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),5.,error_if_nonfinite=True);opt.step()
            total+=loss.item()
        val=evaluate(student,val_rows,validation,"cuda")
        history.append(dict(epoch=epoch,training_loss=total/STEPS,validation_correct=val["correct"],
                            balanced_accuracy=val["balanced_accuracy"],nll=val["nll"]))
        if best is None or ranking(val)>ranking(best["validation"]):
            best=dict(epoch=epoch,validation=val)
            temp=out/(recipe+".partial.pt")
            torch.save({k:v.detach().cpu() for k,v in student.state_dict().items()},temp);temp.replace(weights)
        print(recipe,epoch,val["correct"],"/",val["total"],flush=True)
    result=dict(**best,recipe=recipe,identity=run_identity,seed=SEED,hardware=hardware,history=history,
                training_images=len(training),training_pools=sorted(pools),seconds=time.monotonic()-start,
                weights_sha256=digest(weights))
    save_json(receipt,result)
    return result


def run(folder, out, archive_hash):
    import google.colab
    if not torch.cuda.is_available() or platform.system()!="Linux" or not (os.environ.get("COLAB_RELEASE_TAG") or Path("/var/colab").exists()):
        raise RuntimeError("Use a Google-hosted Colab GPU runtime for training.")
    if json.loads((folder/"labels.json").read_bytes())!=LABELS:
        raise ValueError("Unexpected label order")
    out.mkdir(parents=True,exist_ok=True)
    hardware=dict(provider="Google Colab",accelerator=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__),cuda=torch.version.cuda,
                  started_utc=datetime.now(timezone.utc).isoformat())
    run_id=digest(Path(__file__))+"."+archive_hash
    runs=[train(folder,out,r,run_id,hardware) for r in RECIPES]
    selected=max(runs,key=lambda r:ranking(r["validation"]))
    result=dict(selected=selected["recipe"],weights_sha256=selected["weights_sha256"],identity=run_id,
                hardware=hardware,validation=selected["validation"],selection="ten-class validation macro recall, then hold NLL",
                independent_test_used_for_selection=False)
    save_json(out/"selection.json",result)
    return result
