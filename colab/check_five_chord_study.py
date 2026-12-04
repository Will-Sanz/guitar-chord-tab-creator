"""Local inference-only preflight for paired inputs, centering and both ONNX graph variants."""
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import five_chord_extension as extension
import five_chord_study as study
import score_five_confirmation as scorer


def check_release_gate():
    assert study.sha(scorer.original.__file__) == scorer.FIRST_SCORER
    for name, expected in (("five_chord_extension.py", (5, 14, False)), ("five_chord_shapes.py", (2, 8, True))):
        arms, epochs, imports_expansion = scorer.training_plan(Path(__file__).with_name(name))
        assert (len(arms), epochs, imports_expansion) == expected
    expanded = [
        dict(macro_recall=.5, other_false_accepts=5, other_total=8, nll=.5),
        dict(macro_recall=.4, other_false_accepts=1, other_total=8, nll=.8),
        dict(macro_recall=.4, other_false_accepts=1, other_total=8, nll=.4),
    ]
    assert [scorer.development_rank(v) for v in expanded] == [extension.rank(v) for v in expanded]
    assert max(expanded, key=scorer.development_rank) is expanded[-1]
    for total,needed in ((15,12),(30,23)):
        def result(hits,false_accepts):
            return dict(primary={"total":total,"correct":hits},replication={"total":0,"correct":0},
                        controls={"total":9,"false_accepts":false_accepts},onnx_sha256="fixture",
                        manifest_sha256="fixture")
        a,b=result(needed,1),result(needed-1,1)
        assert scorer.release(a,b)["primary"]["target"]==needed
        assert scorer.release(a,b)["passes_release_gate"]
        assert not scorer.release(a,a)["passes_release_gate"]
        assert not scorer.release(result(needed-1,0),b)["passes_release_gate"]
        assert not scorer.release(result(needed,2),b)["passes_release_gate"]
    controls=[dict(player="p",truth="A",focused_predicted="unknown",forced_five_predicted="C"),
              dict(player="q",truth="Am",focused_predicted="E",forced_five_predicted="E")]
    assert scorer.summarize(controls,control=True)["false_accepts"]==1


def fixture(path):
    rows = []
    rng = np.random.default_rng(804)
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("labels.json",json.dumps(study.CHORDS))
        for split in ("train","validation"):
            for i,chord in enumerate(study.LABELS):
                name = f"{split}-{i}.png"
                buf = io.BytesIO()
                Image.fromarray(rng.integers(0,256,(224,224,3),dtype=np.uint8)).save(buf,format="PNG")
                raw = buf.getvalue()
                digest = hashlib.sha256(raw).hexdigest()
                z.writestr(name,raw)
                rows.append(dict(player=split,source=split,hold=name,chord=chord,split=split,
                                 file=name,sha256=digest,fretboard_file=name,fretboard_sha256=digest))
        z.writestr("rows.json",json.dumps(rows))


def main():
    check_release_gate()
    torch.set_num_threads(2)
    project = Path(__file__).resolve().parents[1]
    weights = project/"results/eight_chord_teachers_2026_11_09/finetuned.pt"
    assert study.sha(weights) == study.WARM_SHA
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        archive = root/"fixture.zip"
        fixture(archive)
        train,val,images,summary = study.load_pairs(archive)
        assert len(train) == len(val) == 6 and summary["groups"] == {"train":1,"validation":1}
        np.testing.assert_allclose(study.balanced_weights(train + [train[0]]),[1/12]+[1/6]*5+[1/12])
        vals = list(np.eye(6,dtype=np.float32))
        wrong = vals.copy()
        wrong[0] = None
        wrong[-1] = vals[1]
        score = study.grouped(val,wrong)
        assert (score["correct"],score["total"],score["other_false_accepts"],score["incomplete_holds"]) == (4,5,1,1)
        for mode in ("standard","center"):
            model = study.initialize(weights,mode,True).eval()
            input_pixels = images[val[0]["file"]]
            x = study.browser_input([input_pixels],"cpu")
            with torch.inference_mode():
                rgb = torch.as_tensor(input_pixels).permute(2,0,1)[None].float()/255.
                independent = model.network(rgb-rgb.mean() if mode=="center" else x)
                torch.testing.assert_close(model(x),independent,atol=.0001,rtol=.0001)
            score = study.evaluate(model,val,images,"file","cpu")
            selected = dict(crop="hand",normalization=mode,checkpoint_sha256=study.WARM_SHA,validation=score)
            out = root/mode
            out.mkdir()
            exported = study.export_browser(model,selected,val,images,out,True)
            assert exported["validation_hold_decisions_matched"] == len(val)
            print(mode,"ONNX probability error",exported["maximum_probability_difference"])
    print("Input integrity, missing-pair accounting, closed/open metrics, literal centering and both ONNX exports passed.")


if __name__=="__main__":
    main()
