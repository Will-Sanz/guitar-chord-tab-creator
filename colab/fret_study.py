"""One MobileNetV2, controlled training experiments, and hold-level scoring for Fret."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models import mobilenet_v2


LABELS = ["G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "unknown"]
BATCH = 32
STEPS = 34  # All arms see 1,088 draws per epoch, including the smaller reference set.
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=1, allow_nan=False))
    temp.replace(path)


def runtime():
    import google.colab  # This study runs on the Colab-hosted kernel.
    if platform.system() != "Linux" or not (os.getenv("COLAB_RELEASE_TAG") or
            os.getenv("COLAB_BACKEND_VERSION") or Path("/var/colab").exists()):
        raise RuntimeError("Connect to a Google-hosted Colab runtime in the Runtime menu.")
    cuda = torch.cuda.is_available()
    return dict(provider="Google Colab", device="cuda" if cuda else "cpu",
                accelerator=torch.cuda.get_device_name(0) if cuda else "Hosted CPU",
                torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                cuda=torch.version.cuda, python=platform.python_version(),
                colab_release=os.getenv("COLAB_RELEASE_TAG"), started_utc=datetime.now(timezone.utc).isoformat())


def inputs(folder):
    manifest = read(folder / "manifest.json")
    if manifest["labels"] != LABELS:
        raise ValueError("Model and input label orders differ")
    for name, key in [("fields.npy","input_pixels_sha256"), ("rows.json","rows_sha256"),
                      ("deployed.json","reference_probabilities_sha256"), ("imagenet.pth","weights_sha256"),
                      ("sources.json","sources_sha256")]:
        if digest(folder / name) != manifest[key]:
            raise ValueError(f"Input failed verification: {name}")
    rows = read(folder / "rows.json")
    images = np.load(folder / "fields.npy", allow_pickle=False, mmap_mode="r")
    if images.shape != (len(rows), 224, 224, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected RGB input format")
    return rows, images


def prepare(images, center, device):
    x = torch.as_tensor(np.array(images, copy=True), device=device).permute(0, 3, 1, 2).float() / 255
    if center:
        # Remove one brightness offset per RGB crop. Preserve color differences and the reference scale.
        x = x - x.mean(dim=(1, 2, 3), keepdim=True) + sum(MEAN) / 3
    return (x - x.new_tensor(MEAN)[None, :, None, None]) / x.new_tensor(STD)[None, :, None, None]


def augmentation(image, rng):
    angle, scale = rng.uniform(-12, 12), rng.uniform(.9, 1.)
    matrix = cv2.getRotationMatrix2D((111.5, 111.5), angle, scale)
    matrix[:, 2] += rng.uniform(-4, 4, 2)
    x = cv2.warpAffine(image, matrix, (224, 224), borderValue=(124,116,104))
    contrast, offset = rng.uniform(.8,1.2), rng.uniform(-16,16)
    return np.clip((x.astype(np.float32)-128)*contrast+128+offset, 0, 255).astype(np.uint8)


def sampling(rows):
    players, holds = defaultdict(set), defaultdict(set)
    frames = Counter()
    for r in rows:
        c, p, h = r["chord"], r["player"], r["hold"]
        players[c].add(p)
        holds[c,p].add(h)
        frames[c,p,h] += 1
    if set(players) != set(LABELS):
        raise ValueError("Every output class, including unknown, needs training examples")
    mass = [1 / (len(players[r["chord"]]) * len(holds[r["chord"],r["player"]]) *
                 frames[r["chord"],r["player"],r["hold"]]) for r in rows]
    p = np.asarray(mass, dtype=np.float64)
    return p / p.sum()


def network(weights=None):
    model = mobilenet_v2(weights=None)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier = torch.nn.Linear(model.last_channel, len(LABELS))
    return model.eval()  # Keep the same BatchNorm statistics in every arm. Gradients remain enabled.


@torch.inference_mode()
def predict(model, fields, indices, center, device):
    model.eval()
    batches = []
    for start in range(0,len(indices),BATCH):
        x = prepare(fields[indices[start:start+BATCH]], center, device)
        batches.append(model(x).softmax(1).cpu().numpy())
    return np.concatenate(batches)


def measure(rows, probabilities):
    p = np.asarray(probabilities)
    if p.shape != (len(rows),len(LABELS)) or not np.isfinite(p).all():
        raise ValueError("Invalid probabilities")
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["player"],r["hold"]].append(i)
    matrix = np.zeros((len(LABELS),len(LABELS)), dtype=int)
    decisions, nll, players = [], [], defaultdict(list)
    for (player,hold), ids in groups.items():
        truth = rows[ids[0]]["chord"]
        if any(rows[i]["chord"] != truth for i in ids):
            raise ValueError(f"Conflicting labels within {hold}")
        prob = p[ids].mean(0)
        ti = LABELS.index(truth)
        pi = int(prob.argmax()) if prob.max() >= .4 else LABELS.index("unknown")
        matrix[ti,pi] += 1
        players[player].append(ti == pi)
        nll.append(-math.log(max(float(prob[ti]),1e-12)))
        decisions.append(dict(player=player,hold=hold,truth=truth,predicted=LABELS[pi],
                              confidence=float(prob.max()), frames=len(ids)))
    support, predictions = matrix.sum(1), matrix.sum(0)
    supported = [i for i in range(9) if support[i]]
    tp = np.diag(matrix)
    return dict(correct=int(tp.sum()), total=len(decisions),
                balanced_accuracy=float(np.mean([tp[i]/support[i] for i in supported])),
                macro_f1=float(np.mean([2*tp[i]/(support[i]+predictions[i]) for i in supported])),
                nll=float(np.mean(nll)), per_chord={LABELS[i]:[int(tp[i]),int(support[i])] for i in supported},
                per_player={p:[sum(v),len(v)] for p,v in players.items()},
                confusion=matrix.tolist(), holds=decisions)


def rank(metric):
    return metric["balanced_accuracy"], -metric["nll"]


def optimizer_phase(model, optimizer, staged, epoch, epochs):
    # The staged arm warms the head, then the last feature blocks, then all features.
    start = (len(model.features) if epoch <= 2 else 14 if epoch <= 6 else 0) if staged else 0
    for i,block in enumerate(model.features):
        block.requires_grad_(i >= start)
    factor = .1 + .9 * (1 + math.cos(math.pi * (epoch-1) / max(1,epochs-1))) / 2 if staged else 1.
    optimizer.param_groups[0]["lr"] = (3e-5 if staged else 1e-4) * factor
    optimizer.param_groups[1]["lr"] = (3e-4 if staged else 5e-4) * factor


def fit(folder, results, rows, fields, name, *, expanded, center, staged, seed):
    machine = runtime()
    config = dict(name=name, expanded=expanded, center=center, staged=staged, seed=seed,
                  epochs=24 if staged else 6, steps=STEPS, batch=BATCH, input_hash=digest(folder/"manifest.json"),
                  code_hash=digest(__file__))
    run = results / f"{name}-seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    done = run / "result.json"
    if done.is_file():
        saved = read(done)
        if saved["config"] != config or digest(run/"best.pt") != saved["checkpoint_sha256"]:
            raise ValueError("Saved run does not match this configuration or checkpoint")
        print(f"{name} seed {seed}: restored epoch {saved['epoch']} from Drive")
        return saved
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    device = torch.device(machine["device"])
    train = np.array([i for i,r in enumerate(rows) if r["split"] in ({"legacy","additional"} if expanded else {"legacy"})])
    val = np.array([i for i,r in enumerate(rows) if r["split"] == "validation"])
    val_rows = [rows[i] for i in val]
    weights = sampling([rows[i] for i in train])
    targets = np.array([LABELS.index(r["chord"]) for r in rows], dtype=np.int64)
    model = network(folder/"imagenet.pth").to(device)
    opt = torch.optim.AdamW([{"params":model.features.parameters()}, {"params":model.classifier.parameters()}],
                            weight_decay=.001)
    best, history = None, []
    start_time = time.monotonic()
    save_json(run/"started.json", dict(config=config, runtime=machine))
    for epoch in range(1, config["epochs"] + 1):
        optimizer_phase(model, opt, staged, epoch, config["epochs"])
        model.eval()
        loss_sum = 0.
        for _ in range(STEPS):
            idx = rng.choice(train, BATCH, replace=True, p=weights)
            batch = np.stack([augmentation(fields[i],rng) for i in idx])
            x = prepare(batch, center, device)
            y = torch.as_tensor(targets[idx], device=device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5., error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.detach().item()
        metric = measure(val_rows, predict(model,fields,val,center,device))
        history.append(dict(epoch=epoch, training_loss=loss_sum/STEPS,
                            balanced_accuracy=metric["balanced_accuracy"], macro_f1=metric["macro_f1"],
                            validation_nll=metric["nll"], backbone_lr=opt.param_groups[0]["lr"]))
        if best is None or rank(metric) > rank(best["validation"]):
            best = dict(epoch=epoch, validation=metric)
            temp = run / "best.partial"
            torch.save({k: v.detach().cpu() for k,v in model.state_dict().items()},temp)
            temp.replace(run/"best.pt")
        save_json(run/"curve.json",history)
        print(f"{name} {seed} | epoch {epoch:2d} | loss {loss_sum/STEPS:.3f} | "
              f"validation {metric['correct']}/{metric['total']}",flush=True)
    saved = dict(**best, config=config,runtime=machine, seconds=round(time.monotonic()-start_time,1),
                 checkpoint_sha256=digest(run/"best.pt"),history=history)
    save_json(done,saved)
    return saved


def restore(results, saved, device):
    config = saved["config"]
    path = results / f"{config['name']}-seed{config['seed']}" / "best.pt"
    if digest(path) != saved["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from its recorded result")
    model = network()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval().to(device)
