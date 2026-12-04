"""Continue the 73.3% MobileNetV2 classifier on hosted Colab CPU."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import platform

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F

import five_chord_extension as expanded
import five_chord_study as base

INITIAL_ONNX = "43dd427117867e207be3fe4c50f8d7e9d510338e839aff1413b8293f90f86a8a"
DATA_SHA = "4fd74a7eadd0824cf4a3da17ae161ad3b825d5ed31d6e7374af3916823a45478"
ARMS = {
    "balanced-continued-head": (.35, .00018, 1.0),
    "new-camera-continued-head": (.55, .00024, .7),
    "recent-camera-continued-head": (.70, .00032, .6),
}
EPOCHS, STEPS, BATCH, SEED = 10, 64, 64, 447


def host():
    import google.colab
    root = Path("/var/colab")
    if platform.system() != "Linux" or not (root.exists() or os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_BACKEND_VERSION")):
        raise ValueError("Use a Google-hosted Colab runtime.")
    return dict(provider="Google Colab",device="cpu",accelerator=platform.processor() or platform.machine(),
                onnxruntime=ort.__version__,torch=str(torch.__version__))


def session(model):
    setup=ort.SessionOptions()
    setup.intra_op_num_threads=min(4, len(os.sched_getaffinity(0)))
    setup.inter_op_num_threads=1
    return ort.InferenceSession(model.SerializeToString(),sess_options=setup,providers=["CPUExecutionProvider"])


def features(runtime, node, rows, images, jitter):
    chunks=[]
    rng=np.random.default_rng(SEED)
    for start in range(0,len(rows),24):
        pixels=[images[r["fretboard_file"]] for r in rows[start:start+24]]
        if jitter:
            transformed=[]
            for rgb in pixels:
                x,y=rng.integers(-5,6,size=2)
                view=Image.fromarray(rgb).transform((224,224),Image.Transform.AFFINE,(1,0,int(x),0,1,int(y)),
                                                    resample=Image.Resampling.BILINEAR,fillcolor=(124,116,104))
                view=ImageEnhance.Brightness(view).enhance(float(rng.uniform(.83,1.17)))
                transformed.append(np.asarray(view))
            pixels=transformed
        ready=base.browser_input(pixels,"cpu").numpy()
        chunks.append(runtime.run([node],{"input":ready})[0])
        if start % 480 == 0:
            print("MobileNetV2 features",min(start+24,len(rows)),"/",len(rows),"jitter",jitter,flush=True)
    return torch.from_numpy(np.concatenate(chunks))


def inference(logits):
    merged=torch.cat((logits[:,:5],torch.logsumexp(logits[:,5:],dim=1,keepdim=True)),dim=1)
    return merged.softmax(dim=1).numpy()


def fit(recipe, data, dev_vectors, dev_rows, labels, train_rows, initial, head_bias, folder):
    new_share,rate,anchor=ARMS[recipe]
    train_vectors=data
    head=torch.nn.Linear(initial.shape[1],initial.shape[0])
    with torch.no_grad():
        head.weight.copy_(initial)
        head.bias.copy_(head_bias)
        old_probs=(train_vectors@initial.T+head_bias).softmax(1)
    opt=torch.optim.AdamW(head.parameters(),lr=rate,weight_decay=.001)
    previous=np.array([r["pool"]!="recent_guitarist_video" for r in train_rows])
    weights=np.empty(len(train_rows))
    for select,mass in ((previous,1-new_share),(~previous,new_share)):
        weights[select]=mass*expanded.sampling([r for r,s in zip(train_rows,select,strict=True) if s],1.5,1.1)
    rng=np.random.default_rng(SEED)
    history=[]
    winner=None
    for epoch in range(1,EPOCHS+1):
        for _ in range(STEPS):
            batch=rng.choice(len(labels),size=BATCH,p=weights)
            offsets=rng.integers(0,2,size=BATCH)*len(labels)+batch
            raw=head(train_vectors[offsets])
            labelled=F.cross_entropy(raw,labels[batch],reduction="none",label_smoothing=.02)
            consistency=F.kl_div(raw.log_softmax(1),old_probs[offsets],reduction="none").sum(1)
            retain=torch.from_numpy(previous[batch])
            loss=(labelled+anchor*retain*consistency).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            stats=base.grouped(dev_rows,inference(head(dev_vectors)))
        history.append(dict(epoch=epoch,correct=stats["correct"],total=stats["total"],other_false_accepts=stats["other_false_accepts"],
                            other_total=stats["other_total"],macro_recall=stats["macro_recall"],nll=stats["nll"]))
        print(recipe,epoch,f'{stats["correct"]}/{stats["total"]}',"target;",
              f'{stats["other_false_accepts"]}/{stats["other_total"]}',"unsupported",flush=True)
        if winner is None or expanded.rank(stats)>expanded.rank(winner["validation"]):
            winner=dict(name=recipe,epoch=epoch,validation=stats)
            best=[head.weight.detach().numpy().copy(),head.bias.detach().numpy().copy()]
    base.save_json(folder/f"{recipe}.json",dict(**winner,history=history))
    return winner,best


def run(data, previous_graph, output):
    hardware=host()
    torch.set_num_threads(2)
    if base.sha(data)!=DATA_SHA or base.sha(previous_graph)!=INITIAL_ONNX:
        raise ValueError("Unexpected rehearsal data or preceding verified browser model.")
    output.mkdir(parents=True,exist_ok=True)
    graph=onnx.load(previous_graph)
    classifier=[node for node in graph.graph.node if node.op_type=="Gemm"]
    if len(classifier)!=1:
        raise ValueError("Expected one MobileNetV2 classifier head.")
    node=classifier[0]
    initializers={tensor.name:tensor for tensor in graph.graph.initializer}
    names=list(node.input[1:])
    old_w,old_b=[numpy_helper.to_array(initializers[name]).copy() for name in names]
    if old_w.shape!=(10,1280) or old_b.shape!=(10,) or not any(a.name=="transB" and a.i==1 for a in node.attribute):
        raise ValueError("Unexpected saved ten-class chord head.")
    graph.graph.output.append(helper.make_tensor_value_info(node.input[0],TensorProto.FLOAT,["batch",1280]))
    encoder=session(graph)
    del graph.graph.output[-1]
    train,dev,images,counts=base.load_pairs(data)
    x=torch.cat([features(encoder,node.input[0],train,images,jitter) for jitter in (False,True)])
    validation=features(encoder,node.input[0],dev,images,False)
    targets=torch.tensor([expanded.auxiliary_label(row) for row in train])
    results=[fit(name,x,validation,dev,targets,train,torch.from_numpy(old_w),torch.from_numpy(old_b),output) for name in ARMS]
    winner, weights=max(results,key=lambda item:expanded.rank(item[0]["validation"]))
    for name,value in zip(names,weights,strict=True):
        initializers[name].CopyFrom(numpy_helper.from_array(value,name))
    onnx.checker.check_model(graph)
    runtime=session(graph)
    probe=[]
    for start in range(0,len(dev),24):
        field=base.browser_input([images[r["fretboard_file"]] for r in dev[start:start+24]],"cpu").numpy()
        probe.extend(runtime.run(["probabilities"],{"input":field})[0])
    reproduced=base.grouped(dev,probe)
    def signature(scores):
        return [(h["player"],h["hold"],h["truth"],h["predicted"]) for h in scores["holds"]]
    if signature(winner["validation"])!=signature(reproduced):
        raise ValueError("Replaced head changed an expected browser prediction.")
    raw=graph.SerializeToString()
    graph_sha=hashlib.sha256(raw).hexdigest()
    model_file=f"five-chords-{graph_sha[:10]}.onnx"
    (output/model_file).write_bytes(raw)
    identity=dict(data_sha256=DATA_SHA,previous_onnx_sha256=INITIAL_ONNX,code_sha256=base.sha(__file__),
                  parent_code_sha256=base.sha(base.__file__),expansion_code_sha256=base.sha(expanded.__file__),
                  cutoff=.4, labels=base.LABELS,epochs=EPOCHS,steps=STEPS,seed=SEED)
    protocol=dict(identity=identity,hardware=hardware,fitting_rows=len(train),dev_rows=len(dev),counts=counts,
                  arms=ARMS,heldout_test_loaded=False,selection="Development macro recall - .30 unsupported false acceptance.")
    base.save_json(output/"protocol.json",protocol)
    base.save_json(output/"selection.json",dict(**winner,identity=identity,hardware=hardware,
                   independent_test_used_for_selection=False,
                   comparison=[dict(name=r["name"],epoch=r["epoch"],**{k:r["validation"][k] for k in ("correct","total","other_false_accepts","other_total")}) for r,_ in results]))
    base.save_json(output/"onnx-validation.json",reproduced)
    base.save_json(output/"model.json",dict(file=model_file,onnx_sha256=graph_sha,labels=base.LABELS,cutoff=.4,
                   crop="fretboard",normalization="center",profile="five_chords",name="Fret Lab · continued MobileNetV2",
                   input="input",outputs=["logits","probabilities"],validation_hold_decisions_matched=len(signature(reproduced))))
    print("CONTINUED COLAB MODEL",winner["name"],winner["epoch"],graph_sha,len(signature(reproduced)),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",required=True,type=Path)
    cli.add_argument("--initial",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    run(args.data,args.initial,args.output)
