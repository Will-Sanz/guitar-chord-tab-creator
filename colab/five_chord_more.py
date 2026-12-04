"""Fit the same MobileNetV2 recipe with recent or pooled new-guitarist batches."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import shutil

import numpy as np
from PIL import Image
import torch

import five_chord_diversity as prior
import five_chord_extension as expanded
import five_chord_study as base
import five_chord_views as views

DATA_SHA = "4fd74a7eadd0824cf4a3da17ae161ad3b825d5ed31d6e7374af3916823a45478"
ARMS = ("six-most-recent-guitarists", "twelve-guitarist-pool")
STEPS = 48


def schedules(train):
    old = [row for row in train if row["pool"] not in ("recent_guitarist_video", "retired_five_video")]
    past = [row for row in train if row["pool"] == "retired_five_video"]
    recent = [dict(row, pool="retired_five_video") for row in train if row["pool"] == "recent_guitarist_video"]
    if (len(old), len(past), len(recent)) != (1344, 390, 375):
        raise ValueError("The registered 2,109-row mix changed.")
    if [row["file"] for row in old + past + recent] != [row["file"] for row in train]:
        raise ValueError("The archival rows must retain their order.")
    probabilities = expanded.sampling(old, 1.5, 1.1)
    recent_pool = prior.video_pool(recent, len(old)+len(past))
    broad_pool = prior.video_pool(past+recent, len(old))
    result = {}
    for arm, pool, count in zip(ARMS, (recent_pool,broad_pool), (6,12), strict=True):
        if any(len(players) != count for players in pool.values()):
            raise ValueError("Each named shape must have examples from every new guitarist.")
        plan = np.empty((views.EPOCHS, STEPS, views.BATCH, 2), dtype="<i4")
        for epoch, block in enumerate(plan):
            shared = np.random.default_rng(views.SEED + epoch + 1)
            block[:, :prior.COMMON, 0] = shared.choice(len(old), size=(STEPS,prior.COMMON), p=probabilities)
            block[:, :, 1] = shared.integers(0,2**31,size=(STEPS,views.BATCH),dtype=np.int32)
            for slot,chord in enumerate(prior.FOCUS,prior.COMMON):
                rng = np.random.default_rng([views.SEED,epoch,slot,count])
                players = sorted(pool[chord])
                order = np.concatenate([rng.permutation(players) for _ in range(STEPS//count)])
                for step,player in enumerate(order):
                    source = pool[chord][player]
                    block[step,slot,0] = rng.choice(source[rng.choice(sorted(source))])
        result[arm] = plan
    return result


def run(data, output):
    hardware = base.hosted_gpu()
    if base.sha(data) != DATA_SHA:
        raise ValueError("The fitting archive differs from the registered input.")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True,exist_ok=True)
    with ZipFile(data) as bundle:
        weights = bundle.read("website-backbone.pt")
        prep = json.loads(bundle.read("preparation.json"))
    source = output/"website-backbone.pt"
    if hashlib.sha256(weights).hexdigest() != base.WARM_SHA:
        raise ValueError("The same original MobileNetV2 initialization is required.")
    source.write_bytes(weights)
    train,dev,images,counts = base.load_pairs(data)
    if len(dev) != 171 or prep["development_membership_sha256"] != prior.DEV_SHA:
        raise ValueError("The original five development camera groups changed.")
    plan = schedules(train)
    sample_hashes = {arm:hashlib.sha256(schedule.tobytes()).hexdigest() for arm,schedule in plan.items()}
    identity = dict(data_sha256=DATA_SHA,code_sha256=base.sha(__file__),parent_code_sha256=base.sha(base.__file__),
                    expansion_code_sha256=base.sha(expanded.__file__),views_code_sha256=base.sha(views.__file__),
                    sample_schedule_sha256_by_arm=sample_hashes,initial_weights_sha256=base.WARM_SHA,
                    labels=base.LABELS,cutoff=base.CUTOFF,epochs=views.EPOCHS,steps=STEPS,
                    development_membership_sha256=prior.DEV_SHA)
    protocol_file = output/"protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_bytes())["identity"] != identity:
        raise ValueError("The existing run used a different experiment.")
    base.save_json(protocol_file,dict(identity=identity,hardware=hardware,arms=list(ARMS),fitting_rows=len(train),
                                     development_rows=len(dev),input_counts=counts,heldout_test_loaded=False,
                                     selection="Development macro recall minus .30 times unsupported false accept rate, then recall, false accepts and NLL."))
    pictures = {name:Image.fromarray(pixels) for name,pixels in images.items()}
    fits=[]
    for arm in ARMS:
        inner = output/"training-state"/arm
        inner.mkdir(parents=True,exist_ok=True)
        print(arm,len(train),"rows",hardware["accelerator"],flush=True)
        record = views.fit("wide-only-control",inner,dict(**identity,arm=arm),source,train,dev,images,pictures,plan[arm])
        folder = output/arm
        folder.mkdir(exist_ok=True)
        shutil.copyfile(inner/"wide-only-control/best.pt",folder/"best.pt")
        record = dict(record,name=arm,identity=identity)
        base.save_json(folder/"result.json",record)
        base.save_json(folder/"curve.json",record["history"])
        fits.append(record)
    chosen = max(fits,key=lambda record:expanded.rank(record["validation"]))
    selection = dict(identity=identity,hardware=hardware,selected=chosen["name"],epoch=chosen["epoch"],
                     explicit_other_supervision=True,independent_test_used_for_selection=False,
                     checkpoint_sha256=chosen["checkpoint_sha256"],validation=chosen["validation"],
                     comparison=[dict(name=f["name"],epoch=f["epoch"],**{k:f["validation"][k] for k in views.SCORE_FIELDS}) for f in fits])
    base.save_json(output/"selection.json",selection)
    model = expanded.AuxiliaryModel(chosen["normalization"])
    model.load_state_dict(torch.load(output/chosen["name"]/"best.pt",map_location="cpu",weights_only=True))
    return base.export_browser(model,chosen,dev,images,output,True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    run(args.data,args.output)
