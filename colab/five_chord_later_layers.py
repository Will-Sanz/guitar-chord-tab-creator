"""Fine-tune MobileNetV2's final layers from the exact preceding ONNX model."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F

import five_chord_continue as continuation
import five_chord_extension as expanded
import five_chord_study as base

DATA_SHA="8ab6c90aa18bf45326b8d2a7920589bd8c8ac5b4aaed6066aafaf0e75f1fe44c"
ARMS=("wide-finetune","paired-finetune")
LAYER=16
EPOCHS,STEPS,BATCH,SEED=6,44,32,1236


def restore(path):
    if base.sha(path)!=continuation.INITIAL_ONNX:
        raise ValueError("Unexpected exact starting ONNX.")
    graph=onnx.load(path)
    data={p.name:numpy_helper.to_array(p).copy() for p in graph.graph.initializer}
    aliases={n.output[0]:n.input[0] for n in graph.graph.node if n.op_type=="Identity"}
    def tensor(name):
        while name in aliases:
            name=aliases[name]
        return torch.from_numpy(data[name])
    model=expanded.AuxiliaryModel("center")
    convs=[m for m in model.network.features.modules() if isinstance(m,nn.Conv2d)]
    norms=[m for m in model.network.features.modules() if isinstance(m,nn.BatchNorm2d)]
    fused=[n for n in graph.graph.node if n.op_type=="Conv"]
    head=[n for n in graph.graph.node if n.op_type=="Gemm"]
    if len(convs)!=52 or len(norms)!=52 or len(fused)!=52 or len(head)!=1:
        raise ValueError("Unexpected MobileNetV2 graph structure.")
    with torch.no_grad():
        for conv,bn,node in zip(convs,norms,fused,strict=True):
            if conv.bias is not None or len(node.input)!=3:
                raise ValueError("Unsupported folded convolution.")
            conv.weight.copy_(tensor(node.input[1]))
            bn.weight.fill_(1)
            bn.bias.copy_(tensor(node.input[2]))
            bn.running_mean.zero_()
            bn.running_var.fill_(1-bn.eps)
        model.network.classifier.weight.copy_(tensor(head[0].input[1]))
        model.network.classifier.bias.copy_(tensor(head[0].input[2]))
    return model.eval(),graph


def suffix(model, x):
    field=model.network.features[LAYER:](x).mean((2,3))
    return model.network.classifier(field)


def cache(model, rows, images, key, augment, reduced):
    stacks=[]
    rng=np.random.default_rng(SEED)
    encoder=model.network.features[:LAYER].eval()
    for start in range(0,len(rows),24):
        frames=[]
        for row in rows[start:start+24]:
            rgb=images[row[key]]
            if augment:
                image=Image.fromarray(rgb).rotate(float(rng.uniform(-12,12)),Image.Resampling.BILINEAR,fillcolor=(124,116,104))
                image=ImageEnhance.Brightness(image).enhance(float(rng.uniform(.82,1.18)))
                rgb=np.asarray(image)
            frames.append(rgb)
        x=base.browser_input(frames,"cpu")
        with torch.no_grad():
            rgb=x*model.rgb_std+model.rgb_mean
            encoded=encoder(rgb-rgb.mean((1,2,3),keepdim=True))
        stacks.append(encoded.to(torch.float16) if reduced else encoded)
        if (start % 600)==0:
            print("Frozen early features",key,min(start+24,len(rows)),"/",len(rows),flush=True)
    return torch.cat(stacks)


def probabilities(model, field):
    model.eval()
    with torch.no_grad():
        output=[continuation.inference(suffix(model,x)) for x in field.split(24)]
    return np.concatenate(output)


def run(data, initial, out):
    hardware=continuation.host()
    if base.sha(data)!=DATA_SHA:
        raise ValueError("The 2,304-example fitting archive differs.")
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    train,dev,images,counts=base.load_pairs(data)
    out.mkdir(parents=True,exist_ok=True)
    best_model,source=restore(initial)
    tensors=base.browser_input([images[r["fretboard_file"]] for r in dev[:12]],"cpu")
    reference=continuation.session(source).run(["logits"],{"input":tensors.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(best_model(tensors).numpy(),reference,atol=.002,rtol=.001)
    print("Exact starting ONNX restored as trainable MobileNetV2",flush=True)
    wide=cache(best_model,train,images,"fretboard_file",False,True)
    varied=cache(best_model,train,images,"fretboard_file",True,True)
    tight=cache(best_model,train,images,"file",True,True)
    development=cache(best_model,dev,images,"fretboard_file",False,False)
    references=torch.tensor([expanded.auxiliary_label(r) for r in train])
    latest=np.array([r["pool"]=="retired_next_fit" for r in train])
    earlier=np.array([r["pool"] in ("recent_guitarist_video","retired_five_video") for r in train])
    probabilities_by_row=np.empty(len(train))
    for mask,portion in ((~(latest|earlier),.47),(earlier,.33),(latest,.20)):
        examples=[r for r,include in zip(train,mask,strict=True) if include]
        probabilities_by_row[mask]=portion*expanded.sampling(examples,1.5,1.1)
    sampled=np.random.default_rng(SEED).choice(len(train),size=(EPOCHS,STEPS,BATCH),p=probabilities_by_row)
    identity=dict(data_sha256=DATA_SHA,initial_onnx_sha256=continuation.INITIAL_ONNX,code_sha256=base.sha(__file__),
                  sample_schedule_sha256=continuation.hashlib.sha256(sampled.tobytes()).hexdigest(),
                  labels=base.LABELS,cutoff=.4,epochs=EPOCHS,steps=STEPS,batch=BATCH,seed=SEED)
    history=[]
    for name,alt in zip(ARMS,(varied,tight),strict=True):
        model=copy.deepcopy(best_model)
        model.network.features[:LAYER].requires_grad_(False)
        optimizer=torch.optim.AdamW([{"params":model.network.features[LAYER:].parameters(),"lr":.000075},
                                     {"params":model.network.classifier.parameters(),"lr":.00034}],weight_decay=.001)
        folder=out/name
        folder.mkdir(exist_ok=True)
        winner,curve=None,[]
        for epoch,blocks in enumerate(sampled,1):
            model.train()
            for module in model.modules():
                if isinstance(module,nn.BatchNorm2d):
                    module.eval()
            for indices in blocks:
                x=torch.cat((wide[indices],alt[indices])).float()
                code1,code2=suffix(model,x).chunk(2)
                targets=references[indices]
                loss=(F.cross_entropy(code1,targets,label_smoothing=.02)+F.cross_entropy(code2,targets,label_smoothing=.02))/2
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            score=base.grouped(dev,probabilities(model,development))
            curve.append(dict(epoch=epoch,correct=score["correct"],total=score["total"],macro_recall=score["macro_recall"],
                              other_false_accepts=score["other_false_accepts"],other_total=score["other_total"],nll=score["nll"]))
            print(name,epoch,score["correct"],"/",score["total"],"targets",score["other_false_accepts"],"/",score["other_total"],"false accepts",flush=True)
            if winner is None or expanded.rank(score)>expanded.rank(winner["validation"]):
                base.save_pt(folder/"best.pt",model.state_dict())
                winner=dict(name=name,epoch=epoch,validation=score,identity=identity,
                            checkpoint_sha256=base.sha(folder/"best.pt"),crop="fretboard",normalization="center",auxiliary=True)
        base.save_json(folder/"result.json",dict(**winner,history=curve))
        history.append(winner)
    selected=max(history,key=lambda n:expanded.rank(n["validation"]))
    base.save_json(out/"protocol.json",dict(identity=identity,hardware=hardware,arms=ARMS,
                  fitting_rows=len(train),development_rows=len(dev),counts=counts,heldout_test_loaded=False))
    base.save_json(out/"selection.json",dict(**selected,selected=selected["name"],hardware=hardware,
                  independent_test_used_for_selection=False,explicit_other_supervision=True,
                  comparison=[dict(name=r["name"],epoch=r["epoch"],**{k:r["validation"][k] for k in
                   ("correct","total","macro_recall","nll","other_false_accepts","other_total")}) for r in history]))
    best_model.load_state_dict(torch.load(out/selected["name"]/"best.pt",map_location="cpu",weights_only=True))
    return base.export_browser(best_model,selected,dev,images,out,True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","initial","output"):
        parser.add_argument("--"+arg,required=True,type=Path)
    args=parser.parse_args()
    run(args.data,args.initial,args.output)
