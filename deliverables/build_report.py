"""Build the course report, art and speaker script from the project's scored runs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from html import unescape
import io
import json
from pathlib import Path
import re
import subprocess
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageOps
from pypdf import PdfWriter
from pypdf.generic import ArrayObject, BooleanObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
WORK = ROOT / "scratch" / "submission-kit"
RESULTS = ROOT / "results" / "final_colab_2026_12_03"
SITE = "https://guitar-chord-tab-creator.vercel.app"
REPO = "https://github.com/Will-Sanz/guitar-chord-tab-creator"
TRAIN = "https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z"
TEN_TRAIN = "https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB"
HEAD_TRAIN = "https://colab.research.google.com/drive/134KP090bgo3cD4gVhF9btAXZoNKoP5lk"
FIVE_TRAIN = "https://colab.research.google.com/drive/1IkoLDvAqlWVu6gqHzhbcTXyWyu_4mjPS"
ED = "https://edstem.org/us/courses/102667/discussion/"
REPLAY = "https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau"
PAPER = "https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw"
ECTI = "https://doi.org/10.37936/ecti-cit.2024182.254624"
ANAND_DATA = "https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes"
TEAM = [
    ("Amiel Shah", "amiels@wharton.upenn.edu", "Data acquisition, labeling and source auditing"),
    ("Sachith Mankala", "sachithm@engineering.upenn.edu", "Model development, comparisons and experiments"),
    ("Will Sanz", "willsanz@engineering.upenn.edu", "System integration, evaluation and report coordination"),
]
PALETTE = {"ink": "#202623", "muted": "#49564f", "green": "#1a5c47", "paper": "#fbfaf5",
           "rule": "#bdc8bd", "gold": "#efb771", "light": "#e9eee7", "white": "#ffffff"}
PAGE_W, PAGE_H = letter
TEST_DIR = ROOT / "results/award_test_2026_12_03"
TEN_TRAIN_DIR = ROOT / "results/award_training_2026_12_03"
CONFIRM_DIR = ROOT / "results/award_confirmation_2026_12_03"
HEAD_DIR = ROOT / "results/award_followup_2026_12_03"
FIVE_DIR = ROOT / "results/five_chord_2026_12_04"
FIVE_TEST_DIR = ROOT / "results/five_confirmation_2026_12_04"
EXPANDED_DIR = ROOT / "results/five_expanded_2026_12_04"
EXPANDED_TEST_DIR = ROOT / "results/five_confirmation_more_2026_12_04"
EXPANDED_NOTEBOOK = "https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH"
SHAPES_DIR = ROOT / "results/five_shapes_2026_12_04"
SHAPES_TEST_DIR = ROOT / "results/five_confirmation_shapes_2026_12_04"
SHAPES_NOTEBOOK = "https://colab.research.google.com/drive/1tEfVY1vOKGwHICLzANBjVnF_8zhMsUOn"
SHAPES_EXECUTED = "https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=dvE8NW7PgGoK"
SHAPES_ARMS = {"named-negative-control":"Ordinary balanced batches","matched-camera-shapes":"Same-camera E, Em and Am"}
VIEWS_DIR = ROOT / "results/five_views_2026_12_04"
VIEWS_TEST_DIR = ROOT / "results/five_confirmation_views_2026_12_04"
VIEWS_NOTEBOOK = "https://colab.research.google.com/drive/11msCLByNn1usHRv_WCpLqfwVaGcbOTUv"
VIEWS_EXECUTED = "https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=yW2dw5GPlNJf"
VIEWS_ARMS = {"wide-only-control":"Only the wide view","paired-tight-wide":"Tight and wide views"}
DIVERSITY_DIR = ROOT / "results/five_diversity_2026_12_04"
DIVERSITY_NOTEBOOK = "https://colab.research.google.com/drive/11CnNDQP8wSmzmv5UcR5fgKqMXACQI_fw"
DIVERSITY_EXECUTED = "https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=E3Ur6d43n7YM"
JOINT_EXECUTED = "https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=JeuoRQ1GooKD"
DIVERSITY_ARMS = {"resampled-legacy-control":"Original guitarists", "six-guitarist-diversity":"Six additional guitarists"}
EXPANDED_ARMS = {
    "expanded-fretboard-standard": "Standard normalization",
    "expanded-fretboard-centered": "Subtract image mean",
    "expanded-fretboard-hard-shapes": "Weight similar shapes",
    "expanded-fretboard-named-negatives": "Name unsupported chords",
    "expanded-fretboard-mirrored": "Add horizontal mirroring",
}
FIVE_LABELS = ("C", "D", "E", "Em", "G")
LABELS = ("G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "Bm")


def read(path):
    return json.loads(path.read_text())


def check_scores():
    summary = read(RESULTS / "comparison.json")
    rows = summary["validation_table"]
    pair = [(r["Training"], r["Correct"]) for r in rows]
    assert pair == [("Deployed website", "5/18"), ("reference", "3/18"), ("10-data", "3/18"),
                    ("11-lighting", "3/18"), ("12-schedule", "4/18"), ("reference", "3/18"),
                    ("12-schedule", "4/18")]
    assert summary["historical_development"]["correct"] == 7
    independent = read(RESULTS / "verification.json")
    assert independent["checkpoint_sha256"] == summary["selected_checkpoint_sha256"]
    assert len(independent["validation"]["holds"]) == 18
    assert len(independent["historical"]["holds"]) == 27
    return rows


def read_evaluation(folder):
    confirmation = (folder / "decision.json").is_file()
    if confirmation:
        receipt = read(folder / "decision.json")
        decision = dict(candidate="source-balanced-head", checkpoint_sha256=receipt["head_sha256"],
                        manifest_sha256=receipt["manifest_sha256"], full_correct=receipt["candidate"],
                        full_total=receipt["total"], core_correct=receipt["candidate_core"], core_total=receipt["core_total"],
                        control_full_correct=receipt["control"], control_core_correct=receipt["control_core"],
                        eligible_for_browser_release=receipt["passes_confirmation"], confirmation_only=True)
        if receipt["target"] != required(receipt["total"]):
            raise ValueError("Unexpected confirmation target.")
    else:
        decision = read(folder / "release-decision.json")
    candidate = read(folder / (decision["candidate"] + "-score.json"))
    website = read(folder / "website-baseline-score.json")
    evidence_url = REPO + "/tree/main/" + folder.relative_to(ROOT).as_posix()
    freeze = read(folder / "freeze.json")
    manifest = read(folder / "manifest.json")
    if hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() != freeze["manifest_sha256"]:
        raise ValueError("The source manifest changed after the study was frozen.")
    if not (candidate["manifest_sha256"] == website["manifest_sha256"] == decision["manifest_sha256"]
            == freeze["manifest_sha256"] and candidate["weights_sha256"] == decision["checkpoint_sha256"]):
        raise ValueError("The score receipts do not match the frozen test or selected checkpoint.")
    def example_keys(record):
        return {(v["player"], v["hold"], v["truth"]) for v in record["holds"]}
    expected = {(v["player"], v["id"], v["chord"]) for v in manifest["holds"]}
    if example_keys(candidate) != expected or example_keys(website) != expected or len(expected) != freeze["holds"]:
        raise ValueError("The candidate and website must cover every one of the same frozen holds.")
    for record, prefix in ((candidate, ""), (website, "control_")):
        for section, key in (("ten_chords", "full"), ("original_nine", "core")):
            rows = [r for r in record["holds"] if section == "ten_chords" or r["truth"] != "Bm"]
            correct = sum(r["truth"] == r["predicted"] for r in rows)
            if correct != decision[prefix + key + "_correct"] or correct != record[section]["correct"] or len(rows) != record[section]["total"]:
                raise ValueError("A reported aggregate differs from its per-hold decisions.")
            for field, dimension in (("truth", "by_chord"), ("player" if confirmation else "performer", "by_player")):
                totals = Counter(r[field] for r in rows)
                hits = Counter(r[field] for r in rows if r["truth"] == r["predicted"])
                verified = {name:[hits[name], n] for name, n in totals.items()}
                if verified != record[section][dimension]:
                    raise ValueError(f"The {dimension} breakdown differs from the saved predictions.")
    for name in ("by_chord", "by_player"):
        if {k:n for k,(_,n) in candidate["ten_chords"][name].items()} != {k:n for k,(_,n) in website["ten_chords"][name].items()}:
            raise ValueError("The model breakdowns use different denominators.")
    replay = None
    if confirmation and (folder / "reproduction.json").exists():
        replay = read(folder / "reproduction.json")
        if replay["remote_decision"] != receipt or any(
                replay["models"][which]["identical_decisions"] != freeze["holds"]
                for which in ("source-balanced-head", "website-baseline")):
            raise ValueError("The local replay differs from the hosted confirmation decisions.")
    return dict(decision=decision, candidate=candidate, website=website, freeze=freeze, source=evidence_url, people=manifest["players"], replay=replay,
                labels=[c for c in LABELS if c in candidate["ten_chords"]["by_chord"]],
                player_ids=sorted({r["player"] for r in candidate["holds"]}))


def read_training(folder):
    records = []
    for name in ("guitar-warm-start", "published-fretboards"):
        matches = list(folder.rglob(name + ".json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one saved training receipt for {name}, found {len(matches)}.")
        item = read(matches[0])
        if item["recipe"] != name or len(item["history"]) != 18 or item["hardware"]["provider"] != "Google Colab":
            raise ValueError("The two registered fits must be complete Colab runs.")
        records.append(item)
    return records


def read_head_training(evaluation):
    fit = read(HEAD_DIR/"training.json")
    protocol = read(HEAD_DIR/"preregistration.json")
    photos = read(HEAD_DIR/"source_photos.json")
    if (fit["head_sha256"] != evaluation["decision"]["checkpoint_sha256"]
            or fit["code_sha256"] != protocol["training_code_sha256"]
            or fit["supplement_sha256"] != photos["archive_sha256"]
            or fit["confirmation_used_for_selection"] or fit["provider"] != "Google Colab"
            or fit["additional_fields"] != photos["images"]):
        raise ValueError("The head or its training receipt differs from the registered confirmation.")
    if fit["train_fields"] != read(TEN_TRAIN_DIR/"inputs.json")["counts"]["train"]["fields"] + fit["additional_fields"]:
        raise ValueError("The final training image count does not match the two input packages.")
    if fit["label_order"] != list(LABELS) + ["unknown"] or fit["development_holds"] != protocol["development_holds"]:
        raise ValueError("The fit uses an unexpected vocabulary or development cohort.")
    return fit


def score_text(count, total):
    return f"{count}/{total} ({100*count/total:.1f}%)"


def times(count):
    return {1:"once",2:"twice"}.get(count, f"{count} times")


def five_training(folder):
    design_path = FIVE_TEST_DIR/"design.json"
    freeze_path=FIVE_TEST_DIR/"freeze.json"
    study = {"inputs":read(FIVE_DIR/"inputs.json"), "fit":None,
             "design":read(design_path) if design_path.exists() else None,
             "freeze":read(freeze_path) if freeze_path.exists() else None,"test":None}
    path = folder/"selection.json"
    if not path.exists():
        return study
    fit = read(path)
    val = fit["validation"]
    truth = [h for h in val["holds"] if h["truth"] in FIVE_LABELS]
    outside = [h for h in val["holds"] if h["truth"] == "unknown"]
    if (fit["identity"]["data_sha256"] != study["inputs"]["archive_sha256"] or
            fit["hardware"]["provider"] != "Google Colab" or fit["hardware"]["device"] != "cuda" or
            fit["independent_test_used_for_selection"] or set(val["per_chord"]) != set(FIVE_LABELS) or
            len(truth) != val["total"] or sum(h["truth"]==h["predicted"] for h in truth) != val["correct"] or
            len(outside) != val["other_total"] or sum(h["predicted"]!="unknown" for h in outside) != val["other_false_accepts"]):
        raise ValueError("Five-chord development counts differ from the saved decisions or registered inputs.")
    choices = fit["comparison"]
    best = max(choices,key=lambda row:(row["macro_recall"],-row["nll"]))
    if (len(choices)!=4 or best["name"]!=fit["selected"] or
            set(r["name"] for r in choices)!={f"{c}-{m}" for c in ("hand","fretboard") for m in ("standard","center")}):
        raise ValueError("The five-chord fitted recipes differ from the registered comparison.")
    study["fit"] = fit
    if (FIVE_TEST_DIR/"release-decision.json").exists():
        study["test"] = read_five_result(FIVE_TEST_DIR, fit)
    return study


def read_five_result(test_dir, fit, freeze_dir=None):
    freeze_dir=freeze_dir or test_dir
    decision=read(test_dir/"release-decision.json")
    candidate=read(test_dir/"five-chord-score.json")
    website=read(test_dir/"website-score.json")
    frozen=read(freeze_dir/"freeze.json")
    if (decision["checkpoint_sha256"]!=fit["checkpoint_sha256"] or
            decision["manifest_sha256"]!=frozen["manifest_sha256"] or
            hashlib.sha256((freeze_dir/"manifest.json").read_bytes()).hexdigest()!=frozen["manifest_sha256"]):
        raise ValueError("The five-chord score must use the validation winner and frozen test.")
    for name,record in (("candidate",candidate),("website",website)):
        if record["manifest_sha256"]!=decision["manifest_sha256"] or record["onnx_sha256"]!=decision[name+"_onnx_sha256"]:
            raise ValueError("Model identities differ across the paired results.")
        for group in ("primary","replication","controls"):
            selected=[h for h in record["holds"] if h["group"]==group]
            is_control = group=="controls"
            key = "false_accepts" if is_control else "correct"
            hit = lambda h: (h["focused_predicted"] in FIVE_LABELS if is_control else h["focused_predicted"]==h["truth"])
            values=sum(hit(h) for h in selected)
            if values!=record[group][key] or values!=decision[group][name+"_"+key] or len(selected)!=decision[group]["total"]:
                raise ValueError("The five-chord aggregate differs from the per-hold calls.")
            for sort,sub in (("by_player","player"),("by_chord","truth")):
                counts=Counter(h[sub] for h in selected)
                hits=Counter(h[sub] for h in selected if hit(h))
                if {g:[hits[g],n] for g,n in counts.items()}!=record[group][sort]:
                    raise ValueError("A five-chord breakdown differs from the saved decisions.")
    pair,control=decision["primary"],decision["controls"]
    passes=(pair["candidate_correct"]>=required(pair["total"]) and pair["candidate_correct"]>pair["website_correct"]
            and control["candidate_false_accepts"]<=control["website_false_accepts"])
    if passes!=decision["passes_release_gate"] or decision["primary"]["target"]!=required(pair["total"]):
        raise ValueError("The reported release decision differs from its three requirements.")
    return {"decision":decision,"candidate":candidate,"website":website}


def five_action(data):
    return ("Our model met the accuracy, website comparison and unsupported-chord requirements for a five-chord release."
            if data["decision"]["passes_release_gate"] else "We kept the nine-chord website model.")


def read_expanded(training_dir, test_dir, notebook, matched=False):
    if not (test_dir/"release-decision.json").is_file():
        return None
    fit = read(training_dir/"selection.json")
    counts_path = (SHAPES_DIR if matched else EXPANDED_DIR)/"inputs.json"
    arm_labels = SHAPES_ARMS if matched else EXPANDED_ARMS
    study = dict(inputs=read(counts_path), fit=fit, test=read_five_result(test_dir,fit),
                 manifest=read(test_dir/"manifest.json"), notebook=notebook, arms=arm_labels, matched=matched)
    decision = study["test"]["decision"]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    pins = {"training_inputs_receipt_sha256": counts_path, "selection_receipt_sha256": training_dir/"selection.json",
            "test_freeze_sha256": test_dir/"freeze.json", "scorer_sha256": ROOT/"colab/score_five_confirmation.py",
            "scoring_engine_sha256": ROOT/"colab/score_five_confirmation_v1.py"}
    if any(decision[k] != digest(p) for k,p in pins.items()):
        raise ValueError("The expanded test does not identify the supplied training, freeze and scoring files.")
    identity = fit["identity"]
    protocol = read(training_dir/"protocol.json")
    model = read(training_dir/"model.json")
    if (decision["training_archive_sha256"]!=study["inputs"]["archive_sha256"] or
            identity["data_sha256"]!=decision["training_archive_sha256"] or identity!=protocol["identity"] or
            identity["code_sha256"]!=decision["training_code_sha256"] or identity["parent_code_sha256"]!=decision["parent_training_code_sha256"] or
            model["onnx_sha256"]!=decision["candidate_onnx_sha256"] or decision["selected_recipe"]!=fit["selected"] or
            fit["hardware"]["provider"]!="Google Colab" or fit["hardware"]["device"]!="cuda" or
            fit["independent_test_used_for_selection"] or protocol["heldout_test_loaded"] or
            list(protocol["arms"])!=list(arm_labels) or [r["name"] for r in fit["comparison"]]!=list(arm_labels)):
        raise ValueError("The score is inconsistent with the recorded model and registered training arms.")
    if matched:
        supplement=read(ROOT/"results/five_shape_pairs_2026_12_04/supplement.json")
        if (decision["expansion_code_sha256"]!=identity["expansion_code_sha256"] or
                decision["previous_confirmation_manifest_sha256"]!=digest(EXPANDED_TEST_DIR/"manifest.json") or
                study["inputs"]["supplement_archive_sha256"]!=supplement["archive_sha256"] or
                study["inputs"]["parent_archive_sha256"]!=read(EXPANDED_DIR/"inputs.json")["archive_sha256"]):
            raise ValueError("The third study differs from its linked prior data and training dependencies.")
        study.update(supplement=supplement, matched_groups=protocol["matched_groups"])
    elapsed=0.0
    for row in fit["comparison"]:
        result = read(training_dir/row["name"]/"result.json")
        if (result["identity"]!=identity or result["epoch"]!=row["epoch"] or
                len(result["history"])!=identity["epochs"] or
                any(result["validation"][k] != row[k] for k in ("total","correct","macro_recall","other_total","other_false_accepts","nll"))):
            raise ValueError("The expanded comparison differs from one of its training runs.")
        elapsed+=result["seconds_this_session"]
    study["fitting_minutes"]=elapsed/60
    winner = max(fit["comparison"], key=lambda x:(round(x["macro_recall"]-.3*x["other_false_accepts"]/x["other_total"],9),
                                                   x["macro_recall"],-x["other_false_accepts"]/x["other_total"],-x["nll"]))
    if winner["name"]!=fit["selected"] or model["validation_hold_decisions_matched"]!=len(fit["validation"]["holds"]):
        raise ValueError("The expanded deployment candidate differs from the registered development selection.")
    manifest = read(FIVE_TEST_DIR/"manifest.json")
    prior_players=set(manifest["people"])
    if matched:
        prior_players.update(read(EXPANDED_TEST_DIR/"manifest.json")["people"])
    if prior_players & set(study["manifest"]["people"]):
        raise ValueError("The follow-up confirmation reuses an earlier performer.")
    study["public_model_is_candidate"] = studio_model_hash() == model["onnx_sha256"]
    if study["public_model_is_candidate"] and not decision["passes_release_gate"]:
        raise ValueError("The active graph must satisfy the three release requirements.")
    return study


def studio_model_hash():
    html=(ROOT/"web/index.html").read_text()
    section=re.search(r'<section\b(?=[^>]*\bid=["\']live-studio["\'])[^>]*>',html)
    if not section:
        raise ValueError("The demo has no live studio section.")
    override=re.search(r'\bdata-model-manifest=["\'](/(?:studio-)?model\.json)["\']',section.group())
    selected_manifest=override.group(1).lstrip("/") if override else "model.json"
    return read(ROOT/"web"/selected_manifest)["onnx_sha256"]


def read_views(folder, test_dir, notebook):
    if not (test_dir/"release-decision.json").is_file():
        return None
    fit=read(folder/"selection.json")
    study=dict(fit=fit,test=read_five_result(test_dir,fit),manifest=read(test_dir/"manifest.json"),
               notebook=notebook,view_study=True,matched=False,arms=VIEWS_ARMS)
    d=study["test"]["decision"]; protocol=read(folder/"protocol.json"); model=read(folder/"model.json")
    origin=read(SHAPES_DIR/"inputs.json"); identity=fit["identity"]; split=protocol["effective_split"]
    pins={"selection_receipt_sha256":folder/"selection.json","test_freeze_sha256":test_dir/"freeze.json",
          "training_inputs_receipt_sha256":SHAPES_DIR/"inputs.json","scorer_sha256":ROOT/"colab/score_five_views.py",
          "previous_scorer_sha256":ROOT/"colab/score_five_confirmation.py","scoring_engine_sha256":ROOT/"colab/score_five_confirmation_v1.py",
          "previous_confirmation_manifest_sha256":SHAPES_TEST_DIR/"manifest.json"}
    if any(d[k]!=hashlib.sha256(p.read_bytes()).hexdigest() for k,p in pins.items()):
        raise ValueError("The paired-view evidence does not match its frozen files.")
    if (protocol["view_study"]!="paired-tight-wide-v1" or protocol["heldout_test_loaded"] or fit["independent_test_used_for_selection"] or
            fit["hardware"]["provider"]!="Google Colab" or fit["hardware"]["device"]!="cuda" or identity!=protocol["identity"] or
            d["training_archive_sha256"]!=origin["archive_sha256"] or identity["data_sha256"]!=origin["archive_sha256"] or
            d["effective_split_sha256"]!=split["membership_sha256"] or d["sample_schedule_sha256"]!=identity["sample_schedule_sha256"] or
            identity["effective_split_sha256"]!=split["membership_sha256"] or d["candidate_onnx_sha256"]!=model["onnx_sha256"] or
            d["training_code_sha256"]!=identity["code_sha256"] or d["expansion_code_sha256"]!=identity["expansion_code_sha256"] or
            d["parent_training_code_sha256"]!=identity["parent_code_sha256"] or
            list(protocol["arms"])!=list(VIEWS_ARMS) or [row["name"] for row in fit["comparison"]]!=list(VIEWS_ARMS) or
            model["validation_hold_decisions_matched"]!=split["development_target_holds"]+split["development_control_holds"]):
        raise ValueError("The paired-view release differs from its saved development experiment.")
    seconds=0.
    for row in fit["comparison"]:
        record=read(folder/row["name"]/"result.json")
        if (record["identity"]!=identity or record["sample_schedule_sha256"]!=identity["sample_schedule_sha256"] or
                len(record["history"])!=identity["epochs"] or
                any(row[k]!=record["validation"][k] for k in ("correct","total","other_false_accepts","other_total","macro_recall","nll"))):
            raise ValueError("A paired-view validation row differs from its training result.")
        seconds+=record["seconds_this_session"]
    study.update(inputs=origin,split=split,fitting_minutes=seconds/60,public_model_is_candidate=studio_model_hash()==model["onnx_sha256"])
    if study["public_model_is_candidate"] and not d["passes_release_gate"]:
        raise ValueError("The active five-chord studio model must satisfy all release requirements.")
    return study


def expanded_action(study):
    if not study["test"]["decision"]["passes_release_gate"]:
        return "We kept the nine-chord website model."
    if study["public_model_is_candidate"]:
        return "The live studio uses the selected five-chord model."
    return "The selected five-chord model qualified for release."


def read_diversity(folder, cohort, views):
    if not (cohort/"paired-model-comparison.json").is_file():
        return None
    fit=read(folder/"selection.json")
    test=read_five_result(cohort/"diversity",fit,cohort)
    joint=read(cohort/"paired-model-comparison.json")
    inputs=read(folder/"inputs.json"); protocol=read(folder/"protocol.json"); model=read(folder/"model.json")
    d=test["decision"]
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files={"scorer_sha256":ROOT/"colab/score_five_diversity.py","training_inputs_receipt_sha256":folder/"inputs.json",
           "selection_receipt_sha256":folder/"selection.json","paired_registration_sha256":cohort/"paired-candidate-protocol.json",
           "test_freeze_sha256":cohort/"freeze.json","shared_website_score_sha256":cohort/"website-score.json",
           "fitting_packer_sha256":ROOT/"colab/prepare_five_diversity.py"}
    if (not views or joint["cohort_count"]!=1 or joint["models_compared"]!=2 or
            any(d[k]!=digest(p) for k,p in files.items()) or
            joint["by_model"]["broader_guitarist_fit"]["sha256"]!=digest(cohort/"diversity/release-decision.json") or
            joint["by_model"]["paired_crops"]["sha256"]!=digest(cohort/"release-decision.json") or
            test["website"]!=views["test"]["website"] or joint["manifest_sha256"]!=d["manifest_sha256"] or
            joint["primary_holds"]!=d["primary"]["total"] or joint["control_holds"]!=d["controls"]["total"] or
            protocol["diversity_study"]!="six-additional-guitarists-v1" or protocol["heldout_test_loaded"] or
            fit["hardware"]["provider"]!="Google Colab" or fit["hardware"]["device"]!="cuda" or fit["independent_test_used_for_selection"] or
            fit["identity"]!=protocol["identity"] or inputs["archive_sha256"]!=d["training_archive_sha256"] or
            d["development_membership_sha256"]!=inputs["development_membership_sha256"] or fit["selected"]!=d["selected_recipe"] or
            model["onnx_sha256"]!=d["candidate_onnx_sha256"] or model["validation_hold_decisions_matched"]!=len(fit["validation"]["holds"])):
        raise ValueError("The two final models must use the registered common test and Colab inputs.")
    for row in fit["comparison"]:
        result=read(folder/row["name"]/"result.json")
        if (result["identity"]!=fit["identity"] or result["epoch"]!=row["epoch"] or
                any(result["validation"][key]!=row[key] for key in ("correct","total","other_false_accepts","other_total","macro_recall","nll"))):
            raise ValueError("An additional-guitarist result differs from its training record.")
    return dict(fit=fit,inputs=inputs,test=test,joint=joint,manifest=views["manifest"],notebook=DIVERSITY_NOTEBOOK,
                public_model_is_candidate=studio_model_hash()==model["onnx_sha256"])


def required(total):
    return (3*total + 3) // 4


def release_line(decision):
    if decision["eligible_for_browser_release"]:
        if decision.get("confirmation_only"):
            return "The new head passed the confirmation gate. The original 60-hold and browser checks still govern release."
        return "The selected model met the registered release criteria."
    return "We kept the nine-chord website model after this study."


def prepare_photos():
    WORK.mkdir(parents=True, exist_ok=True)
    for name, take_id in (("G", "take-01"), ("Am", "take-05"), ("D", "take-03")):
        target = WORK / f"frame-{name}.jpg"
        source = ROOT / "data/recorded_strums/clips" / f"{name}_strum1.mp4"
        if not source.is_file():
            web = ROOT / "web"
            clip = next(c for c in read(web / "demo-media/manifest.json")["clips"]
                        if c["id"] == take_id and c["truth"] == name)
            source = web / clip["video"].lstrip("/")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", "0.80", "-i", str(source),
                        "-frames:v", "1", "-vf", "scale=1280:-2", str(target)], check=True)
    image = Image.open(WORK / "frame-D.jpg").convert("RGB")
    w, h = image.size
    box = tuple(round(n * (w if i % 2 == 0 else h)) for i, n in enumerate((.45, .20, .92, .85)))
    region = image.crop(box)
    padded = Image.new("RGB", (224, 224), (124, 116, 104))
    region.thumbnail((224, 224), Image.Resampling.BILINEAR)
    padded.paste(region, ((224 - region.width) // 2, (224 - region.height) // 2))
    padded.save(WORK / "input-D.png")
    ImageDraw.Draw(image).rectangle(box, outline="#ffd282", width=7)
    image.save(WORK / "region-D.jpg", quality=94)
    for name, target, size, center in [
        ("G", "cover", (708, 720), (.70, .50)),
        ("Am", "challenge", (665, 410), (.75, .56)),
    ]:
        im = Image.open(WORK / f"frame-{name}.jpg").convert("RGB")
        ImageOps.fit(im, size, method=Image.Resampling.LANCZOS, centering=center).save(WORK / f"{target}.jpg", quality=92)
    for filename, url in (("website-qr.png", SITE), ("challenge-qr.png", SITE + "/challenge.html?take=take-05")):
        qr=QrCodeWidget(url).qr
        qr.make()
        modules=qr.getModuleCount()
        scale=12
        code=Image.new("RGB",((modules+8)*scale,(modules+8)*scale),"white")
        grid=ImageDraw.Draw(code)
        for y in range(modules):
            for x in range(modules):
                if qr.isDark(y,x):
                    grid.rectangle(((x+4)*scale,(y+4)*scale,(x+5)*scale-1,(y+5)*scale-1),fill="black")
        code.save(WORK/filename)


def font_setup():
    regulars = [Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
                Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    bolds = [Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
             Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    for alias, candidates in [("Body", regulars), ("Bold", bolds)]:
        font = next((f for f in candidates if f.is_file()), None)
        if font is None:
            raise RuntimeError("Install Arial, Liberation Sans or DejaVu Sans for report generation.")
        pdfmetrics.registerFont(TTFont(alias, str(font)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")


def color(value):
    return colors.HexColor(PALETTE.get(value, value))


def write_tagged_pdf(stream, pages, destination):
    """Attach semantic headings, tables, figure descriptions and links to the painted content."""
    stream.seek(0)
    writer = PdfWriter(clone_from=stream)
    writer.pdf_header = "%PDF-1.7"
    name = lambda value: NameObject("/" + value)
    root = DictionaryObject({name("Type"): name("StructTreeRoot")})
    tree = writer._add_object(root)
    document = DictionaryObject({name("Type"): name("StructElem"), name("S"): name("Document"),
                                 name("P"): tree, name("K"): ArrayObject()})
    doc = writer._add_object(document)
    root[name("K")] = doc
    parent_map = {}
    annotation_key = len(pages)

    def add_element(node, parent, page, references):
        nonlocal annotation_key
        element = DictionaryObject({name("Type"): name("StructElem"), name("S"): name(node["role"]),
                                    name("P"): parent, name("Pg"): page.indirect_reference})
        ref = writer._add_object(element)
        children = ArrayObject()
        if "mcid" in node:
            i = node["mcid"]
            references[i] = ref
            children.append(NumberObject(i))
        if "alt" in node:
            element[name("Alt")] = TextStringObject(node["alt"])
        if "scope" in node:
            element[name("A")] = DictionaryObject({name("O"): name("Table"), name("Scope"): name(node["scope"])})
        for index in node.get("annotations", []):
            annotation = page["/Annots"][index]
            annotation.get_object()[name("StructParent")] = NumberObject(annotation_key)
            annotation.get_object()[name("Contents")] = TextStringObject(node["alt"])
            parent_map[annotation_key] = ref
            annotation_key += 1
            children.append(DictionaryObject({name("Type"): name("OBJR"), name("Obj"): annotation}))
        for child in node.get("children", []):
            children.append(add_element(child, ref, page, references))
        # A single visual label can span multiple lines, each with its own clickable box.
        linked_boxes = {}
        for index in node.get("link_range", []):
            target = str(page["/Annots"][index].get_object()["/A"]["/URI"])
            linked_boxes.setdefault(target, []).append(index)
        for target, boxes in linked_boxes.items():
            link = {"role": "Link", "annotations": boxes, "alt": node["link_labels"].get(target, target)}
            children.append(add_element(link, ref, page, references))
        element[name("K")] = children
        return ref

    for i, (page, nodes) in enumerate(zip(writer.pages, pages, strict=True)):
        page[name("StructParents")] = NumberObject(i)
        page[name("Tabs")] = name("S")
        references = {}
        section = {"role": "Sect", "children": nodes}
        document[name("K")].append(add_element(section, doc, page, references))
        parent_map[i] = ArrayObject(references[j] for j in range(len(references)))
    numbers = ArrayObject()
    for key, value in sorted(parent_map.items()):
        numbers.extend((NumberObject(key), value))
    root[name("ParentTree")] = writer._add_object(DictionaryObject({name("Nums"): numbers}))
    root[name("ParentTreeNextKey")] = NumberObject(annotation_key)
    writer.root_object[name("StructTreeRoot")] = tree
    writer.root_object[name("MarkInfo")] = DictionaryObject({name("Marked"): BooleanObject(True)})
    writer.root_object[name("ViewerPreferences")] = DictionaryObject({name("DisplayDocTitle"): BooleanObject(True)})
    writer.write(destination)


class Report:
    def __init__(self):
        self.stream = io.BytesIO()
        self.pdf = canvas.Canvas(self.stream, pagesize=letter, pageCompression=1, lang="en-US", pdfVersion=(1, 7))
        self.pdf.setTitle("Fret – video to guitar chord tabs")
        self.pdf.setAuthor("Amiel Shah, Sachith Mankala and Will Sanz")
        self.pdf.setCreator("Group 26 · CIS 5810")
        self.pdf.setSubject("CIS 5810 final project, Group 26")
        self.page = 0
        self.semantic_pages = []

    def element(self, role, parent=None, **fields):
        node = {"role": role, "children": [], **fields}
        (self.semantic_pages[-1] if parent is None else parent["children"]).append(node)
        return node

    @contextmanager
    def mark(self, role=None, parent=None, **fields):
        node = None
        if role:
            node = self.element(role, parent, mcid=self.mcid, **fields)
            self.pdf.addLiteral(f"/{role} <</MCID {self.mcid}>> BDC")
            self.mcid += 1
        else:
            self.pdf.addLiteral("/Artifact BMC")
        try:
            yield node
        finally:
            self.pdf.addLiteral("EMC")

    def rect(self, x, t, w, h, fill):
        self.pdf.setFillColor(color(fill))
        with self.mark():
            self.pdf.rect(x, PAGE_H-t-h, w, h, stroke=0, fill=1)

    def line(self, x, t, x2, fill="rule"):
        self.pdf.setStrokeColor(color(fill))
        self.pdf.setLineWidth(.65)
        with self.mark():
            self.pdf.line(x, PAGE_H-t, x2, PAGE_H-t)

    def text(self, x, t, value, size=10, face="Body", fill="ink", role="P"):
        self.pdf.setFillColor(color(fill))
        self.pdf.setFont(face, size)
        with self.mark(role):
            self.pdf.drawString(x, PAGE_H-t-size, value)

    def para(self, x, t, w, body, size=10.4, leading=14.6, fill="ink", face="Body"):
        style = ParagraphStyle("body", fontName=face, fontSize=size, leading=leading, textColor=color(fill),
                               splitLongWords=False, allowWidows=False, allowOrphans=False)
        p = Paragraph(body, style)
        _, h = p.wrap(w, PAGE_H)
        first_link = self.pdf._annotationCount - self.annotation_base
        with self.mark("P") as node:
            p.drawOn(self.pdf, x, PAGE_H-t-h)
        node["link_labels"] = {unescape(url): unescape(re.sub("<[^>]*>", "", label))
                               for url, label in re.findall(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', body)}
        node["link_range"] = range(first_link, self.pdf._annotationCount - self.annotation_base)
        return t+h

    def photo(self, path, x, t, w, h, description, center=(.5, .5)):
        im = ImageOps.fit(Image.open(path).convert("RGB"), (round(w*3),round(h*3)),
                          method=Image.Resampling.LANCZOS, centering=center)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=87, optimize=True)
        buf.seek(0)
        with self.mark("Figure", alt=description):
            self.pdf.drawImage(ImageReader(buf), x, PAGE_H-t-h, w, h)

    def start(self, title=None):
        if self.page:
            self.pdf.showPage()
        self.page += 1
        self.mcid = 0
        self.annotation_base = self.pdf._annotationCount
        self.semantic_pages.append([])
        anchor=f"section-{self.page}"
        self.pdf.bookmarkPage(anchor)
        self.pdf.addOutlineEntry(title or "Fret, project summary and team",anchor,level=0)
        self.rect(0,0,PAGE_W,PAGE_H,"paper")
        self.text(44,29,"FRET",11,"Bold","green",role=None)
        self.text(87,29,"CIS 5810     GROUP 26",9.5,"Body","muted",role="P" if self.page == 1 else None)
        self.line(44,51,568)
        self.line(44,747,568)
        self.text(44,756,"Final project report    /    Fall 2026",8.8,"Body","muted",role=None)
        self.text(553,756,str(self.page).rjust(2,"0"),8.8,"Bold","muted",role=None)
        if title:
            self.text(44,70,title,27,"Bold",role="H1")

    def section(self, top, title):
        self.text(44,top,title,15.2,"Bold","green",role="H2")
        return top+25

    def table(self, top, data, widths, heights=None, right=()):
        y=top
        table_node = self.element("Table")
        for ri,row in enumerate(data):
            row_node = self.element("TR", table_node)
            h=heights[ri] if heights else 28
            self.rect(44,y,sum(widths),h,"ink" if ri==0 else ("light" if ri%2 else "paper"))
            x=44
            for j,(entry,w) in enumerate(zip(row,widths)):
                size=9.25 if ri==0 else 10
                style=ParagraphStyle("cell", fontName="Bold" if ri==0 or j==0 else "Body",
                                     fontSize=size, leading=size+2.2, textColor=color("white" if ri==0 else "ink"),
                                     alignment=TA_RIGHT if j in right else TA_LEFT)
                obj=Paragraph(escape(str(entry)),style)
                _, used=obj.wrap(w-16,h)
                if used>h-5:
                    raise ValueError(f"Table cell needs more space: {entry}")
                cell_role = "TH" if ri == 0 or j == 0 else "TD"
                scope = {"scope":"Column" if ri == 0 else "Row"} if cell_role == "TH" else {}
                with self.mark(cell_role, row_node, **scope):
                    obj.drawOn(self.pdf,x+8,PAGE_H-y-(h+used)/2)
                x+=w
            y+=h
        self.line(44,y,44+sum(widths))
        return y

    def save(self):
        self.pdf.save()
        write_tagged_pdf(self.stream, self.semantic_pages, OUT / "Group26_Final_Project_Report.pdf")


def linked(label, url):
    return f'<a href="{escape(url)}" color="#195d47"><u>{escape(label)}</u></a>'


def head_training_page(r, fit):
    photos = read(HEAD_DIR/"source_photos.json")
    roles = photos["counts_by_role"]
    r.start("Refitting the classifier on guitar features")
    w = 524
    y = r.para(44,116,w,"The first ten-chord candidate labeled 29 of 60 holds F. Both of its comparison recipes had selected epoch three, before any convolutional block was unfrozen. We therefore kept the existing guitar-trained MobileNetV2 feature extractor fixed and trained a new linear classifier for ten chords plus unknown.")
    y = r.section(y+17,"Which examples trained the final head?")
    y = r.para(44,y,w,f"The Colab {escape(fit['accelerator'])} encoded {fit['train_fields']:,} training images. The previous package supplied {fit['train_fields']-fit['additional_fields']:,}. Of the {fit['additional_fields']} additional fields, {roles['new']} came from new source photos and {roles['replay']} revisited examples from the backbone’s earlier training sources. Anonymous collections received one source vote.")
    y = r.para(44,y+8,w,f"We weighted chords equally, then contributors or source collections, then individual holds. Each crop supplied {fit['training_views']} views. We used the original, its mirror and two variations that changed framing and lighting. The feature extractor converted each view to 1,280 values.",size=10.1)
    y = r.section(y+17,"What selected the classifier?")
    y = r.para(44,y,w,f"The selection set contained {fit['development_holds']} previously exposed development holds, combining 21 recent and 27 historical examples. Within each ridge strength, the probability scale minimized hold-level log loss. Across strengths, mean recall over the ten chords and then log loss selected the classifier.",size=10.1)
    rows=[["Ridge strength","Probability scale","Correct development holds","Mean recall"]]
    for trial in fit["trials"]:
        d=trial["development"]
        rows.append([f"{trial['ridge']:g}",f"{trial['scale']:g}",score_text(d["correct"],d["total"]),f"{100*d['balanced_accuracy']:.1f}%"])
    y=r.table(y+12,rows,[110,112,177,125],[26]+[26]*(len(rows)-1),right=(1,2,3))
    best=fit["selected"]
    y=r.para(44,y+12,w,f"Ridge strength {best['ridge']:g} and probability scale {best['scale']:g} advanced. Reloading the stored coefficients reproduced all {fit['development_holds']} development decisions. The new three-instructor confirmation stayed separate from selection.")
    y=r.para(44,y+10,w,linked("Final Colab training notebook",HEAD_TRAIN)+"    /    "+linked("Registered recipe, source photos and training evidence",REPO+"/tree/main/results/award_followup_2026_12_03"),size=9.4)
    assert y<742


def evaluation_page(r, evaluation, number):
    candidate, website = evaluation["candidate"], evaluation["website"]
    decision, freeze = evaluation["decision"], evaluation["freeze"]
    full, core = decision["full_total"], decision["core_total"]
    labels = evaluation["labels"]
    r.start("The first 60 chord holds" if number == 1 else "Confirmation on 30 fresh chord holds")
    w = 524
    sample = (f"Paul Burke, Jim Snedeker Music and NF studio formed {freeze['holds']} chord holds in {freeze['source_recordings']} recordings. We evaluated the guitar warm start."
              if number == 1 else "Michael Hernandez, Piku Attri and Richard Herrejón each formed all ten chords once. Five separate lesson recordings supplied the 30 holds for the source-balanced head.")
    y = r.para(44,116,w,sample+" Before inference, a reviewer fixed a diagram-free hand region for each shot. Five frames from each hold contribute one decision. A top probability below 0.40 gives an unknown, which counts as an error.")
    y = r.section(y+13,"Accuracy on the complete test")
    c, b = candidate["ten_chords"]["by_chord"]["Bm"], website["ten_chords"]["by_chord"]["Bm"]
    model_label = "Guitar warm start" if number == 1 else "Source-balanced head"
    y = r.table(y,[["Chord set",model_label,"Website baseline","75% threshold"],
                   ["Original nine",score_text(decision["core_correct"],core),score_text(decision["control_core_correct"],core),f"{required(core)}/{core}"],
                   ["B minor",score_text(*c),score_text(*b),"Included below"],
                   ["All ten",score_text(decision["full_correct"],full),score_text(decision["control_full_correct"],full),f"{required(full)}/{full}"]],
                [127,146,144,107],[25,28,28,28],right=(1,2,3))
    if number == 1:
        y = r.para(44,y+10,w,f"The candidate recognized {c[0]} additional B minor holds but got {decision['control_core_correct']-decision['core_correct']} fewer of the original nine correct. {release_line(decision)}")
    else:
        y = r.para(44,y+10,w,release_line(decision))
    if candidate.get("holds"):
        y = r.section(y+12,"Correct holds by chord")
        table = [["Model"]+labels]
        for title, record in (("Candidate",candidate), ("Website",website)):
            table.append([title]+[f"{record['ten_chords']['by_chord'][label][0]}/{record['ten_chords']['by_chord'][label][1]}" for label in labels])
        y = r.table(y,table,[109]+[415/len(labels)]*len(labels),[25,25,25],right=tuple(range(1,len(labels)+1)))
        y = r.section(y+12,"Correct holds by instructor")
        players = sorted(candidate["ten_chords"]["by_player"])
        table = [["Instructor",model_label,"Website baseline"]]
        for player in players:
            table.append([evaluation["people"].get(player,player), score_text(*candidate["ten_chords"]["by_player"][player]),
                           score_text(*website["ten_chords"]["by_player"][player])])
        y = r.table(y,table,[177,173,174],[25]+[23]*len(players),right=(1,2))
        mistakes = []
        for model_name, record in (("candidate",candidate), ("website",website)):
            calls = Counter(v["predicted"] for v in record["holds"])
            wrong = Counter(v["predicted"] for v in record["holds"]
                            if v["truth"] != v["predicted"] and v["predicted"] != "unknown")
            if wrong:
                prediction, count = wrong.most_common(1)[0]
                mistakes.append(f"The {model_name} called {calls[prediction]} holds {escape(prediction)}. "
                                f"{count} of those calls were wrong.")
        if mistakes:
            y = r.para(44,y+8,w," ".join(mistakes),size=9.7,leading=13)
    if number == 1:
        y = r.para(44,y+10,w,"All 300 test frames were compared with 2,608 development images. No duplicates were found. Anonymous historical photographs limit certainty about performer identity. These three instructors and camera angles define the scope of this result. Further model selection needs fresh performers for confirmation.",size=9.7,leading=13)
    else:
        lo, hi = candidate["ten_chords"]["wilson95"]
        if candidate["ten_chords"]["wilson95"] == website["ten_chords"]["wilson95"]:
            interval_text = f"Both models have the same descriptive 95% Wilson interval, {100*lo:.1f}% to {100*hi:.1f}%."
        else:
            wl, wh = website["ten_chords"]["wilson95"]
            interval_text = f"Descriptive 95% Wilson intervals run from {100*lo:.1f}% to {100*hi:.1f}% for the head and {100*wl:.1f}% to {100*wh:.1f}% for the website."
        replay_text = f" The local CPU reproduced all {2*full} Colab decisions." if evaluation["replay"] else ""
        y = r.para(44,y+9,w,interval_text+" Repeated holds from three instructors limit inference about other players."+replay_text,size=9.7,leading=13)
    y = r.para(44,y+7,w,linked("Per-hold predictions, recording sources and release decision",evaluation["source"])+
               "    /    "+linked("Fixed sampling protocol",evaluation["source"].replace("/tree/","/blob/")+"/protocol.md"),size=9.1)
    y = r.para(44,y+4,w,("Candidate checkpoint SHA-256  " if number == 1 else "Linear head SHA-256  ")+escape(decision["checkpoint_sha256"]),size=8.3,leading=11,fill="muted")
    assert y < 742


def five_chord_page(r, study):
    data, fit = study["inputs"], study["fit"]
    inputs = data["counts"]["train"]
    validation = data["counts"]["validation"]
    r.start("Five chords and a view of the fretboard")
    w = 524
    y = r.para(44,116,w,"Our ten-chord model tied our website on the second test. We narrowed the next experiment to C, D, E, E minor and G. These five open chords give a beginner something specific to practice. E and E minor differ by one finger, so recognizing both is a useful test. The model also learns an unknown output from real unsupported chords.")
    y = r.section(y+14,"Which part of the image helps?")
    y = r.para(44,y,w,"We compare two crops from the same frame. One follows the fretting hand. The other includes the neighboring frets and the nut where it is visible. For each crop we try standard ImageNet normalization and subtracting the mean of that one RGB image. We keep data, model, seed, optimization and augmentation fixed across all four recipes.")
    y = r.para(44,y+8,w,"All four start from our guitar-trained MobileNetV2. During fitting we rotate up to 15 degrees, translate up to 5% of the image, and vary brightness, contrast and saturation by 0.2. The exported graph applies the same normalization used during fitting. "+linked("Anand, Menta and Cortez’s original five-chord study",PAPER),size=9.8)
    y = r.section(y+15,"Where the examples came from")
    rows = [["Input",*FIVE_LABELS,"Other"]]
    for title,field in (("Video holds","paired_holds"),("Video frames","paired_frames"),("Shared photos","shared_photo_fields")):
        rows.append([title,*[inputs[key][field] for key in (*FIVE_LABELS,"other")]])
    y=r.table(y,rows,[116,68,68,68,68,68,68],[24,23,23,23],right=(1,2,3,4,5,6))
    positives=sum(validation[ch]["paired_holds"] for ch in FIVE_LABELS)
    y=r.para(44,y+9,w,f"The {sum(v['paired_frames'] for v in inputs.values())} video frames have both crops. We supplied the same {sum(v['shared_photo_fields'] for v in inputs.values())} training photos to both crop arms. E has only {inputs['E']['paired_holds']} recorded training holds. A photograph adds a view but does not establish that a new player is represented. Jared and YBPlaysMusic each performed all five target chords for development. We count their {positives} target holds and {validation['other']['paired_holds']} unsupported holds separately.",size=9.8,leading=13.3)
    y=r.section(y+13,"How we choose one recipe")
    if fit:
        rows=[["Crop and normalization","Best epoch","Target holds","Unsupported called known"]]
        for row in fit["comparison"]:
            label=row["name"].replace("fretboard","Fretboard").replace("hand","Hand").replace("-"," / ").replace("center","image mean")
            rows.append([label,row["epoch"],f"{row['correct']}/{row['total']}",f"{row['other_false_accepts']}/{row['other_total']}"])
        y=r.table(y,rows,[155,78,98,193],[23]*len(rows),right=(1,2,3))
        if fit["epoch"]<=2:
            phase=" At that point only the classifier head had been updated."
        else:
            phase=""
        display=fit["selected"].replace("fretboard","Fretboard").replace("hand","Hand").replace("-"," / ").replace("center","image mean")
        y=r.para(44,y+7,w,f"{display} won on development at epoch {fit['epoch']}.{phase} We chose on mean recall across the five chords, then hold-level log loss.",size=9.3,leading=12)
    else:
        y=r.para(44,y,w,"The registered comparison uses 12 epochs per recipe. We select on the highest mean recall across the five named chords, then the lowest average hold-level log loss. A maximum probability below 0.40 gives unknown. We report unsupported chords that receive a named answer separately. The earlier 60 and 30 performances already informed this work.")
    y=r.para(44,y+6,w,linked("Five-chord Colab notebook",FIVE_TRAIN)+"   /   "+linked("Input counts and source audit",REPO+"/tree/main/results/five_chord_2026_12_04"),size=9.0,leading=11.8)
    assert y<742


def five_confirmation_page(r, study):
    design = study["design"]
    r.start("Testing the five chords on new players")
    w=524
    if study["test"]:
        verified=study["test"]
        d,candidate,website=verified["decision"],verified["candidate"],verified["website"]
        t,other=d["primary"],d["controls"]
        names={x["player"]:x["name"] for x in design["performers"]}
        y=r.para(44,116,w,"We registered three new teachers before scoring. We counted a second hold only after a visible release, an intervening chord, or a separately filmed performance. Two views or two strums of one grip count once. We used the same five preselected frames for each model and averaged their probabilities to make one call per hold.")
        y=r.section(y+13,"The full comparison")
        rows=[["Measure","Five-chord candidate","Nine-chord website"],
              ["Correct target holds",score_text(t["candidate_correct"],t["total"]),score_text(t["website_correct"],t["total"])],
              ["Unsupported holds called in scope",score_text(other["candidate_false_accepts"],other["total"]),score_text(other["website_false_accepts"],other["total"])]]
        if d["replication"]["total"]:
            rep=d["replication"]
            rows.append(["Correct additional repeat holds",score_text(rep["candidate_correct"],rep["total"]),score_text(rep["website_correct"],rep["total"])])
        y=r.table(y,rows,[216,154,154],[24]+[25]*(len(rows)-1),right=(1,2))
        y=r.para(44,y+8,w,f"We needed {t['target']}/{t['total']} to reach 75%, more correct target holds than the website, and no increase in unsupported chords called C, D, E, Em or G. Unknown counts as an error on a target hold. {five_action(verified)}",size=10.1,leading=13.4)
        y=r.section(y+12,"Correct target holds by chord")
        rows=[["Model",*FIVE_LABELS]]
        for label,rec in (("Five-chord candidate",candidate),("Website",website)):
            rows.append([label,*[f"{a}/{n}" for a,n in (rec["primary"]["by_chord"][ch] for ch in FIVE_LABELS)]])
        y=r.table(y,rows,[159,73,73,73,73,73],[23,23,23],right=(1,2,3,4,5))
        y=r.section(y+12,"Correct target holds by instructor")
        rows=[["Instructor","Five-chord candidate","Website"]]
        for person,title in names.items():
            rows.append([title,score_text(*candidate["primary"]["by_player"][person]),
                        score_text(*website["primary"]["by_player"][person])])
        y=r.table(y,rows,[182,179,163],[24]+[23]*(len(rows)-1),right=(1,2))
        screened=study["freeze"]["overlap_reference_distinct_images"]
        d_candidate, d_total = candidate["primary"]["by_chord"]["D"]
        d_website = website["primary"]["by_chord"]["D"][0]
        am_false, am_total = candidate["controls"]["by_chord"]["Am"]
        y=r.para(44,y+10,w,f"On D, the focused model got {d_candidate} of {d_total} and the website got {d_website}. It also mistook {am_false} of {am_total} A minor controls for a target chord. We would collect more A minor grips alongside E and E minor, then check them on new players.",size=9.8,leading=13.3)
        y=r.para(44,y+6,w,f"The controls were A, Am and Dm. A native website answer outside the five counts as a rejection. We screened the test images against {screened:,} earlier crops. Three players contributed multiple holds, which limits what we can infer about other guitarists.",size=9.4,leading=12.4)
        y=r.para(44,y+7,w,linked("Frozen recordings, all predictions and release decision",REPO+"/tree/main/results/five_confirmation_2026_12_04"),size=9.2)
        assert y<741
        return
    y=r.para(44,116,w,"Our question is whether a beginner can rely on the five shapes when a new guitarist plays them. We registered three solo instructors and named the chords before scoring any video. We screened for first-position shapes in standard tuning with no capo. Prior photos without performer names limit how certain we can be about identities.")
    y=r.section(y+18,"Whose performances count?")
    rows=[["Instructor","Target shapes","Unsupported controls"]]
    for person in design["performers"]:
        rows.append([person["name"],", ".join(design["targets"]),", ".join(design["controls"])])
    y=r.table(y,rows,[170,200,154],[25,26,26,26])
    y=r.para(44,y+12,w,"A player must visibly release and re-form a shape, change to another chord in between, or demonstrate it in another recording to count a second time. Multiple strums, another camera angle and additional frames from the same grip count once. We fix a hand region and wider fretboard region in the same shot and keep chord names and diagrams outside both.")
    y=r.section(y+19,"What counts as reaching 75%?")
    freeze=study["freeze"]
    target_setup=(f"We froze {freeze['primary_target_holds']} target holds and {freeze['control_holds']} unsupported holds from three instructors. The primary result needs {required(freeze['primary_target_holds'])}/{freeze['primary_target_holds']} for 75%. We screened both views against {freeze['overlap_reference_distinct_images']:,} earlier images." if freeze else
                  "If each player forms each target twice, the primary set contains 30 holds and 23 must be correct. Otherwise, our predeclared balanced primary uses one per person and chord and needs 12/15.")
    y=r.para(44,y,w,target_setup+" We count an unknown as wrong on a target chord. An unsupported control is a false accept when the model calls it C, D, E, E minor or G.")
    y=r.section(y+19,"How to read the result")
    y=r.para(44,y,w,"We compare the development-selected checkpoint and the existing website on the same complete set. Each hold contributes one call from the average of five frame-probability vectors. We report each guitarist and chord separately. The counts describe these three instructors and their camera setups.")
    y=r.para(44,y+12,w,"The source-selection protocol is registered. A scored fresh five-chord test is required before we can claim that this model met the target or promote it to the live site.")
    y=r.para(44,y+12,w,linked("Registered performers, crops and test rules",REPO+"/blob/main/results/five_confirmation_2026_12_04/design.json"),size=9.5)
    assert y<742


def expanded_pages(r, study, first):
    w=524
    fit, inputs = study["fit"], study["inputs"]
    old_a, old_b = first["test"]["candidate"], first["test"]["website"]
    old_am=[h for h in old_a["holds"] if h["group"]=="controls" and h["truth"]=="Am"]
    misses=sum(h["focused_predicted"] in ("E","Em") for h in old_am)
    r.start("Teaching similar chord shapes apart")
    y=r.para(44,116,w,f"On the first five-chord study our candidate called {misses} of {len(old_am)} A minor grips E or E minor. The nine-chord website treated {old_b['controls']['total']-old_b['controls']['false_accepts']} of {old_b['controls']['total']} unsupported grips as outside our five. We used those errors to design a new training experiment and reserved three more performers to judge it.")
    y=r.section(y+16,"More examples for the same MobileNetV2")
    removed=inputs["initial_rows"]["train"]-inputs["base_rows"]["train"]
    video=inputs["counts"]["train"]
    y=r.para(44,y,w,f"We reviewed the original {inputs['initial_rows']['train']:,} training images, removed {removed} with diagrams or inadequate hand views, and added {inputs['added_rows']['train']:,}. The expanded set had {inputs['split_counts']['train']:,} training images and {inputs['split_counts']['validation']:,} development images. Video supplied only {video['E']['video_holds']} distinct E grips and {video['Em']['video_holds']} E minor grips. We kept known performers and sources separate and fixed the threshold at 0.40.")
    y=r.section(y+14,"Five training recipes on the expanded set")
    rows=[["Training recipe","Epoch","Target holds","Unsupported called known"]]
    for row in fit["comparison"]:
        rows.append([EXPANDED_ARMS[row["name"]],row["epoch"],f"{row['correct']}/{row['total']}",
                     f"{row['other_false_accepts']}/{row['other_total']}"])
    y=r.table(y,rows,[193,58,109,164],[25]*len(rows),right=(1,2,3))
    y=r.para(44,y+11,w,"Every recipe used the wider fretboard and guitar-trained weights. The first two compared standard normalization with subtracting each image’s mean. The third gave E, Em and outside shapes more weight. The fourth learned A, Am, Dm and F by name, then summed their probabilities with unknown. The fifth also mirrored half the training images. Anand and colleagues reported 80.23% on digitally flipped test images in their mirroring experiment. "+linked("Original study, section 5.4",PAPER),size=10.0)
    y=r.para(44,y+9,w,f"We ran {fit['identity']['epochs']} epochs per recipe on a Google Colab {escape(fit['hardware']['accelerator'])}. The five fits took {study['fitting_minutes']:.1f} minutes of measured training time. We ranked checkpoints by mean recall across the five chords minus 0.30 times the unsupported false-accept rate. Higher recall, fewer false accepts and lower log loss broke ties. {EXPANDED_ARMS[fit['selected']]} won at epoch {fit['epoch']}. The browser export reproduced all {len(fit['validation']['holds'])} development decisions.",size=9.9)
    y=r.para(44,y+12,w,linked("Expanded training notebook",study["notebook"])+"   /   "+linked("Image counts, sources and training results",REPO+"/tree/main/results/five_expanded_2026_12_04"),size=9.2)
    assert y<741
    focused_followup_test(r,study)


def shape_pages(r,study,previous):
    w=524
    fit,inputs,supp=study["fit"],study["inputs"],study["supplement"]
    earlier=previous["test"]["candidate"]["primary"]["by_chord"]["Em"]
    r.start("Comparing shapes in the same camera")
    y=r.para(44,116,w,f"The first five-chord candidate repeatedly mistook A minor for E or E minor. We registered a new camera-matched experiment while the expanded fits were running. On its own test, the expanded model subsequently got {earlier[0]}/{earlier[1]} E minor holds. The third experiment had its own performers and test set.")
    y=r.section(y+15,"One new source, the same two-way comparison")
    n_shapes=sum(supp["source_fingerings_by_original_label"].values())
    y=r.para(44,y,w,f"We added {inputs['added_training_rows']} photographs of {n_shapes} fingerings from Bill Matney and Brenna Niemuth’s guitar handbook. Two views of a grip share one hold ID. The resulting set has {inputs['split_counts']['train']:,} fitting images and {inputs['split_counts']['validation']} development images. The handbook does not identify each photographed player. "+linked("University of Kansas Libraries, source and license",supp["credit"]["item_url"]))
    y=r.para(44,y+8,w,f"Both MobileNetV2 fits learned the outside chords by name, used image-mean normalization and started from the same guitar weights. The ordinary recipe sampled a source-balanced batch. The matched recipe picked four cameras per batch from {len(study['matched_groups'])} eligible setups, sampled E, Em and Am from each, applied the same random image transformation to each trio, and filled the rest of the batch with the ordinary sampler. This tests whether holding the guitar, framing and camera steady helps the model distinguish finger positions.")
    y=r.section(y+15,"Development decided which fit advanced")
    rows=[["Training recipe","Epoch","Target holds","Unsupported called known"]]
    for row in fit["comparison"]:
        rows.append([SHAPES_ARMS[row["name"]],row["epoch"],f"{row['correct']}/{row['total']}",f"{row['other_false_accepts']}/{row['other_total']}"])
    y=r.table(y,rows,[193,58,109,164],[25]*len(rows),right=(1,2,3))
    y=r.para(44,y+11,w,f"Each recipe trained for {fit['identity']['epochs']} epochs on a Colab {escape(fit['hardware']['accelerator'])}. The two fits took {study['fitting_minutes']:.1f} minutes. We kept the same development rule and 0.40 threshold used in the expanded study. {SHAPES_ARMS[fit['selected']]} won at epoch {fit['epoch']}. The exported browser model matched all {len(fit['validation']['holds'])} development decisions.")
    y=r.para(44,y+11,w,linked("Rerunnable matched-camera notebook",study["notebook"])+"   /   "+linked("Executed Colab cell",SHAPES_EXECUTED)+"   /   "+linked("Source review and development decisions",REPO+"/tree/main/results/five_shapes_2026_12_04"),size=9.2)
    assert y<742
    focused_followup_test(r,study)


def view_pages(r,study,diversity=None):
    w=524
    split=study["split"]; fit=study["fit"]
    r.start("Two views of the same grip")
    y=r.para(44,116,w,"Every earlier browser candidate saw a single crop at a time. We tested whether showing the tight hand and the wider guitar neck from the same frame during training helps the model recognize a new player. Both models still use one wide view when making a prediction.")
    y=r.section(y+16,"A harder development split")
    y=r.para(44,y,w,f"We used the existing {study['inputs']['split_counts']['train']:,}-row training archive. We moved all of Andy’s and Jacob’s examples into development before either fit. This left {split['split_counts']['train']:,} fitting rows and {split['split_counts']['validation']} development frames from {len(split['development_players'])} source groups. We counted {split['development_target_holds']} target grips and {split['development_control_holds']} unsupported grips. The earlier development results used different people and denominators.")
    y=r.section(y+14,"Hold the image draws and training steps fixed")
    y=r.para(44,y,w,f"Of the fitting rows, {split['distinct_pair_training_rows']} had distinct tight and wide crops and {split['single_view_training_rows']} had one image. Both recipes used the same images in the same order and the same random rotations, shifts and color changes. The control saw the wide crop twice. In the paired recipe the second crop came from the hand when available. We averaged the two classification losses and used a 0.1 Jensen–Shannon penalty to encourage agreement. A single photograph counted once.")
    rows=[["Training recipe","Epoch","Target holds","Unsupported called known"]]
    for row in fit["comparison"]:
        rows.append([VIEWS_ARMS[row["name"]],row["epoch"],f"{row['correct']}/{row['total']}",f"{row['other_false_accepts']}/{row['other_total']}"])
    y=r.table(y+11,rows,[193,58,109,164],[25]*len(rows),right=(1,2,3))
    y=r.para(44,y+12,w,f"Each fit ran {fit['identity']['epochs']} epochs on a Colab {escape(fit['hardware']['accelerator'])}. Together the fits took {study['fitting_minutes']:.1f} minutes. We used the same development rule combining recall and false accepts. {VIEWS_ARMS[fit['selected']]} won at epoch {fit['epoch']}. The ONNX graph reproduced all {len(fit['validation']['holds'])} saved development decisions.")
    y=r.para(44,y+11,w,linked("Paired-view training notebook",study["notebook"])+"   /   "+linked("Executed Colab cell",VIEWS_EXECUTED)+"   /   "+linked("Development and model receipts",REPO+"/tree/main/results/"+VIEWS_DIR.name),size=9.2)
    assert y<742
    if diversity:
        diversity_pages(r,diversity,study)
    else:
        focused_followup_test(r,study)


def diversity_pages(r,study,views):
    w=524
    fit,inputs=study["fit"],study["inputs"]
    r.start("Would more guitarists help?")
    y=r.para(44,116,w,"Our camera-matching and paired-crop experiments changed what the network saw within a grip. We next changed who played the grip. We kept our guitar-trained MobileNetV2 and asked whether substituting six additional instructors into an otherwise identical training schedule helped it read new hands.")
    y=r.section(y+15,"Where the additional performances came from")
    y=r.para(44,y,w,f"We retired the first two five-chord tests and moved their {inputs['additional_training_holds']} already-scored holds into training. The six guitarists supplied {inputs['additional_training_rows']} paired frame examples from {inputs['additional_recordings']} recordings. They brought the fitting pool from {inputs['historical_training_rows']:,} to {inputs['split_counts']['train']:,} images. The original scores still document those earlier model versions. These musicians can no longer test this new model.")
    y=r.section(y+15,"One change in each batch")
    y=r.para(44,y,w,f"Both eight-epoch Colab fits used the same starting weights, wide fretboard crop, augmentation seeds and {fit['identity']['steps']} updates per epoch. In each batch of 32, the first 24 examples were identical. The other eight slots covered C, D, E, Em, G and the unsupported A, Am, Dm. The control filled them from the original instructors. The second fit cycled through the six additional guitarists.")
    rows=[["Training performers","Epoch","Target holds","Unsupported called known"]]
    for row in fit["comparison"]:
        rows.append([DIVERSITY_ARMS[row["name"]],row["epoch"],f"{row['correct']}/{row['total']}",f"{row['other_false_accepts']}/{row['other_total']}"])
    y=r.table(y+13,rows,[186,57,115,166],[25]*len(rows),right=(1,2,3))
    y=r.para(44,y+12,w,f"The five development source groups supplied {inputs['split_counts']['validation']} frames and {len(fit['validation']['holds'])} holds. Both fits got 16 of 31 targets. The six-guitarist fit made one fewer false accept and won the registered recall-and-rejection rule at epoch {fit['epoch']}. Its exported browser graph matched all 49 development decisions.")
    y=r.section(y+15,"Why both finalists use the same test")
    y=r.para(44,y,w,"Before looking at the new recordings’ predictions, we registered both the paired-crop winner and this study’s development winner. We compared them with the website on exactly the same holds. This gives a direct count of which guesses changed. It is one independent cohort for both models.")
    y=r.para(44,y+12,w,linked("Rerunnable diversity notebook",DIVERSITY_NOTEBOOK)+"   /   "+linked("Executed training",DIVERSITY_EXECUTED)+"   /   "+linked("Joint evaluation",JOINT_EXECUTED),size=9.3)
    assert y<742

    r.start("Three new guitarists, one shared test")
    a=study["test"]["candidate"]; b=views["test"]["candidate"]; web=study["test"]["website"]
    d=study["test"]["decision"]; primary=d["primary"]; controls=d["controls"]
    records=(("Website",web),("Two training crops",b),("Six more guitarists",a))
    y=r.para(44,116,w,f"Each guitarist formed all five target chords twice, giving {primary['total']} distinct scored grips. Each also played A, Am and Dm, giving {controls['total']} unsupported controls. We averaged the five registered frames per grip, counted an abstention as a miss on a target, and kept the 0.40 confidence cutoff.")
    rows=[["Classifier","Correct targets","Accuracy","Unsupported called known"]]
    for name,record in records:
        t,other=record["primary"],record["controls"]
        rows.append([name,f"{t['correct']}/{t['total']}",f"{100*t['accuracy']:.1f}%",f"{other['false_accepts']}/{other['total']}"])
    y=r.table(y+10,rows,[170,102,82,170],[24]*len(rows),right=(1,2,3))
    y=r.section(y+11,"Which chords and players changed?")
    rows=[["Classifier",*FIVE_LABELS]]
    for name,record in records:
        rows.append([name,*[f"{a}/{n}" for a,n in (record["primary"]["by_chord"][c] for c in FIVE_LABELS)]])
    y=r.table(y,rows,[159,73,73,73,73,73],[22]*len(rows),right=(1,2,3,4,5))
    rows=[["Guitarist","Website","Two crops","Six more guitarists"]]
    for player,name in study["manifest"]["people"].items():
        rows.append([name,*[f"{a}/{n}" for a,n in (rec["primary"]["by_player"][player] for _,rec in records)]])
    y=r.table(y+10,rows,[160,82,103,179],[22]*len(rows),right=(1,2,3))
    diff=study["joint"]["broader_fit_vs_website"]["primary"]
    y=r.para(44,y+10,w,f"The six-guitarist model got {diff['first_only']} holds that the website missed and missed {diff['second_only']} that the website got. That adds {primary['candidate_correct']-primary['website_correct']} correct holds on the same recordings. It recognized four of six E minor grips where the website recognized none. It gave a target name to two Am and two Dm controls.",size=10,leading=13.3)
    y=r.section(y+11,"The release decision")
    forced=a["primary"]["forced_five_correct"]
    y=r.para(44,y,w,f"The candidate needed {primary['target']}/{primary['total']} for 75%. It finished one hold short at {score_text(primary['candidate_correct'],primary['total'])}. Forcing a choice among the five chords would give {forced}/{primary['total']}, but removes the option to reject unsupported chords and was outside our registered rule. {expanded_action(study)} These three players limit how precisely we can estimate performance for other hands, instruments and cameras.",size=10,leading=13.3)
    y=r.para(44,y+7,w,linked("Paired decisions for all 39 holds",REPO+"/tree/main/results/"+VIEWS_TEST_DIR.name)+"   /   "+linked("Executed Colab score",JOINT_EXECUTED),size=9)
    assert y<742


def focused_followup_test(r,study):
    w=524
    matched=study["matched"]
    model_name="Latest five-chord model" if matched else "Expanded five-chord model"
    title="A third set of five-chord performers" if matched else "The expanded model on fresh guitarists"
    test_url=REPO+"/tree/main/results/"+(SHAPES_TEST_DIR.name if matched else EXPANDED_TEST_DIR.name)
    if study.get("view_study"):
        model_name="Paired-view study winner"
        title="A fourth set of five-chord performers"
        test_url=REPO+"/tree/main/results/"+VIEWS_TEST_DIR.name
    r.start(title)
    data=study["test"]
    a,b,d=data["candidate"],data["website"],data["decision"]
    t,controls,rep=d["primary"],d["controls"],d["replication"]
    names=study["manifest"]["people"]
    intro="Three new guitarists each played C, D, E, E minor and G. For each held grip we averaged five preselected frame probabilities, then made one prediction. A wrong or unknown answer counted as a miss on a target. A, Am and Dm tested how often a model guessed a target chord when none was present."
    if rep["total"]:
        intro+=f" Some shapes lacked a verified second grip. Our registered rule used one grip per player and chord for the primary score and counted all {rep['total']} genuine repeats separately."
    y=r.para(44,116,w,intro)
    y=r.section(y+13,"One decision per hold")
    rows=[["Measure",model_name,"Nine-chord website"],
          ["Correct target holds",score_text(t["candidate_correct"],t["total"]),score_text(t["website_correct"],t["total"])],
          ["Unsupported holds called in scope",score_text(controls["candidate_false_accepts"],controls["total"]),score_text(controls["website_false_accepts"],controls["total"])]]
    if rep["total"]:
        rows.append(["Additional re-formed holds",score_text(rep["candidate_correct"],rep["total"]),score_text(rep["website_correct"],rep["total"])])
    y=r.table(y,rows,[196,180,148],[25]*len(rows),right=(1,2))
    y=r.para(44,y+8,w,f"Our release required {t['target']}/{t['total']} target holds for 75%, a strict accuracy gain over the website on those same holds and no increase in unsupported chords accepted. {expanded_action(study)}",size=10.0,leading=13)
    y=r.section(y+12,"Correct target holds by chord")
    rows=[["Model",*FIVE_LABELS]]
    for name,record in (("Selected candidate",a),("Website",b)):
        rows.append([name,*[f"{n}/{k}" for n,k in (record["primary"]["by_chord"][c] for c in FIVE_LABELS)]])
    y=r.table(y,rows,[159,73,73,73,73,73],[23]*len(rows),right=(1,2,3,4,5))
    y=r.section(y+12,"Correct target holds by instructor")
    rows=[["Instructor","Selected candidate","Website"]]
    for player,name in names.items():
        rows.append([name,score_text(*a["primary"]["by_player"][player]),score_text(*b["primary"]["by_player"][player])])
    y=r.table(y,rows,[185,175,164],[24]*len(rows),right=(1,2))
    ac=a["controls"]["by_chord"];bc=b["controls"]["by_chord"]
    candidate_counts=", ".join(f"{ac[ch][0]}/{ac[ch][1]} {ch}" for ch in ("A","Am","Dm"))
    website_counts=", ".join(f"{bc[ch][0]}/{bc[ch][1]} {ch}" for ch in ("A","Am","Dm"))
    y=r.para(44,y+9,w,f"The selected model gave a target name to {candidate_counts} controls. The website did so on {website_counts}. Repeated grips from three instructors limit how well these results represent other players and camera setups.",size=9.6,leading=12.8)
    y=r.para(44,y+7,w,linked("Registered sources, frozen predictions and release decision",test_url),size=9.0)
    assert y<742


LAB = "https://colab.research.google.com/drive/1RYDHolHTlS2XfbImCdxkXR9BRK8qyfnI"
FINAL_RESULTS = ROOT / "results/final_two_iterations_2026_12_04/aggregate.json"


def final_comparisons(r):
    data = read(FINAL_RESULTS)
    refs = [read(ROOT / ("results/five_confirmation_" + group + "_2026_12_04/release-decision.json"))
            for group in ("next", "backup")]
    r.start("What happened after 22/30?")
    y = r.para(44, 116, 524, "Training on six more guitarists produced our strongest single five-chord test. We went back to the exact saved weights to see whether that result carried over. The same model recognized 22/30, 16/30 and 11/30 holds on three different groups. Each group had different players, so the scores describe how much the answer depends on who is playing.")
    y = r.section(y + 19, "Two attempts to adapt the weights")
    rows = [["New training", "Starting model", "New fit", "Website"]]
    for label, rec in zip(("Continue training the classifier head", "Fine-tune later feature layers"), refs):
        t = rec["primary"]
        rows.append([label, f"{rec['prior_correct']}/30", f"{t['candidate_correct']}/30", f"{t['website_correct']}/30"])
    y = r.table(y, rows, [226, 102, 88, 108], [28, 36, 36], right=(1,2,3))
    y = r.para(44, y+12, 524, "Each row is a separate 30-hold cohort. The first fit balanced the additions by camera and chord. Its development winner got 18/31, then lost three correct calls against its starting model on new guitarists. The later-layer fit tied its starting model on a different fresh group. The website outscored both new fits.")
    y = r.section(y + 19, "Repeat the crop comparison in Colab")
    y = r.para(44, y, 524, "Our working notebook then compared wide crops with paired crops over two random seeds, using 2,304 training frames and 171 development frames. The selected fit for each seed recognized 17/31 target holds on development, against 16/31 for the starting weights. The two selected fits called a target on 9/18 and 10/18 unsupported holds, respectively. These runs supplied development evidence only.")
    y = r.section(y + 19, "What to test next")
    y = r.para(44, y, 524, "The saved predictions repeatedly confused E with Em. An open E major adds one finger on the first fret of the G string. Lifting that finger makes E minor. We tried giving the existing classifier a closer view of that detail. We also tested whether a frame that agreed with most of its neighbors could reduce calls caused by a brief change in hand position.")
    y = r.para(44, y+16, 524, linked("Working Colab notebook", LAB)+"   /   "+linked("Continued-head test", REPO+"/tree/main/results/five_confirmation_next_2026_12_04")+"   /   "+linked("Later-layer test",REPO+"/tree/main/results/five_confirmation_backup_2026_12_04"),size=9.4)
    assert y < 741

    r.start("Two final changes to the same model")
    y = r.para(44,116,524,"Both trials used the same Colab-trained weights and the original 0.40 cutoff. For the closer view, we averaged predictions from the original 224-pixel crop and its magnified center. For the frame trial, we used the frame whose predicted probabilities were closest to the other frames in that hold. We tested each change separately.")
    rows = [["How we read a hold","Development","Fresh targets","False calls on 5 controls"]]
    for key, name in (("website","Nine-chord website"),("original","Five-chord starting model"),("fingers_close_up","Original plus closer crop"),("stable_frame","Most representative frame")):
        d, t = data["development"][key], data["fresh"][key]
        rows.append([name, f"{d['correct']}/{d['total']}",f"{t['correct']}/{t['total']} ({100*t['correct']/t['total']:.0f}%)",f"{t['other_false_accepts']}/{t['other_total']}"])
    y = r.table(y+15, rows, [179,99,106,140], [30]*5,right=(1,2,3))
    y = r.para(44,y+10,524,"We selected the closer crop on development before opening the test. The held-out group included ten new guitarists and five holds per target chord. Unsupported grips were scored separately. A website prediction outside the five target names counted as a rejection for this comparison.",size=10)
    y = r.section(y+15, "Which chord improved?")
    chords=data["chords"]
    rows=[["Fresh holds", *chords]]
    for key,name in (("original","Starting model"),("fingers_close_up","Closer crop")):
        v=data["fresh"][key]["per_chord"]
        rows.append([name,*[f"{v[c]['correct']}/{v[c]['total']}" for c in chords]])
    y=r.table(y,rows,[159,73,73,73,73,73],[23]*3,right=(1,2,3,4,5))
    y=r.para(44,y+9,524,"The closer crop recovered one C. On E, two holds were called Em and two were rejected. The representative frame rejected one additional unsupported grip but recovered no target chords. We scored premarked holds, so this experiment does not establish whether either rule improves live transition timing.",size=10)
    y=r.section(y+15,"Why we kept the website model")
    y=r.para(44,y,524,"The closer crop reached 13/25. Our 80% goal required 20/25. It also accepted four of five unsupported grips, versus two for the website, and covered five chords instead of nine. We kept the nine-chord model and the correction step. A future study could record matched E and Em from the same new players, then label when each grip settles to measure false changes and delay separately.")
    y=r.para(44,y+9,524,"We ran these last two evaluations on a local CPU using the exported weights. The "+linked("working Colab notebook",LAB)+" contains both reproducible comparisons. The reserve set stayed sealed.",size=9.6)
    assert y<741


def build_report(scores, evaluations, training, head=None, five=None, expanded=None, shapes=None, views=None, diversity=None):
    r = Report()
    w=524
    latest = evaluations[-1]
    last = latest["decision"]
    action = release_line(last)
    r.start()
    r.text(44,68,"Fret",48,"Bold",role="H1")
    r.text(46,130,"Video-to-guitar chord tabs",23)
    r.photo(WORK/"frame-G.jpg",44,183,w,207,"Will holds a G major shape on an acoustic guitar.",(.65,.56))
    r.text(44,398,"Will’s G major recording. The fretting hand provides the visual input.",9,"Body","muted")
    y=r.section(441,"Problem and audience")
    y=r.para(44,y,w,"We built Fret for guitarists who pause a video to work out which strings a player is pressing. Play a recorded performance and watch a chord sheet appear beside it. Upload your own clip to replay a passage, correct a label and export a chord sheet. We designed it for standard tuning, no capo and a clear view of the fretting hand.")
    y=r.section(y+19,"Summary")
    if head:
        first = evaluations[0]["decision"]
        summary=(f"On 60 held-out holds, our ten-chord guitar warm start recognized {first['full_correct']} and the website recognized {first['control_full_correct']}. "
                 f"We then fitted a new linear classifier on the same MobileNetV2 features. On 30 fresh holds it recognized {score_text(last['full_correct'],last['full_total'])} and the website recognized {score_text(last['control_full_correct'],last['full_total'])}. {action}")
    else:
        summary=(f"Staged fine-tuning gained one correct validation hold on each of two seeds. Two later Colab fits added B minor to the same MobileNetV2. "
                 f"On recordings from {latest['freeze']['players']} new guitar instructors, the ten-chord candidate recognized {last['full_correct']} of {last['full_total']} holds ({100*last['full_correct']/last['full_total']:.1f}%). "
                 f"The website model recognized {last['control_full_correct']} ({100*last['control_full_correct']/last['full_total']:.1f}%). {action}")
    if five and five["test"]:
        primary=five["test"]["decision"]["primary"]
        first=evaluations[0]["decision"]
        summary=(f"Our ten-chord candidates recognized {first['full_correct']}/{first['full_total']} and {last['full_correct']}/{last['full_total']} holds on two separate tests. "
                 f"The website recognized {first['control_full_correct']}/{first['full_total']} and {last['control_full_correct']}/{last['full_total']}. "
                 f"On five open chords and three new players, our selected model recognized {primary['candidate_correct']}/{primary['total']} against the website’s {primary['website_correct']}/{primary['total']}. "+five_action(five["test"]))
    elif five:
        summary += " We also designed a five-chord comparison of hand and fretboard crops."
    if expanded:
        t=expanded["test"]["decision"]["primary"]
        o=expanded["test"]["decision"]["controls"]
        summary=(f"Our first five-chord model recognized {primary['candidate_correct']}/{primary['total']} held grips from new guitarists. "
                 f"We added training examples and compared five recipes. On the fresh primary test the selected model recognized {score_text(t['candidate_correct'],t['total'])} and the website recognized {score_text(t['website_correct'],t['total'])}. "
                 f"On {o['total']} unsupported grips, they guessed a target {o['candidate_false_accepts']} and {o['website_false_accepts']} times, respectively. "+expanded_action(expanded))
    if shapes:
        pairs=[x["test"]["decision"]["primary"] for x in (five,expanded,shapes)]
        a,b,c=pairs
        o=shapes["test"]["decision"]["controls"]
        summary=(f"Across three independent five-chord tests, the selected models recognized {a['candidate_correct']}/{a['total']}, {b['candidate_correct']}/{b['total']} and {c['candidate_correct']}/{c['total']} grips. "
                 f"The nine-chord website recognized {a['website_correct']}/{a['total']}, {b['website_correct']}/{b['total']} and {c['website_correct']}/{c['total']} on the same respective players. "
                 f"The latest candidate needed {c['target']}/{c['total']} for 75%. It accepted {o['candidate_false_accepts']}/{o['total']} unsupported chords and the website accepted {o['website_false_accepts']}/{o['total']}. "+expanded_action(shapes))
    if views:
        d=views["test"]["decision"]; t,o=d["primary"],d["controls"]
        summary=(f"We kept MobileNetV2 and tested changes to the training data, labels, camera matching and image crops. "
                 f"Our first five-chord model recognized {primary['candidate_correct']}/{primary['total']} grips. On a fourth separate group of guitarists, our final selected model recognized {score_text(t['candidate_correct'],t['total'])}, compared with {score_text(t['website_correct'],t['total'])} for the nine-chord website. "
                 f"We needed {t['target']}/{t['total']} for 75%. On {o['total']} unsupported grips the models guessed a target {o['candidate_false_accepts']} and {o['website_false_accepts']} times respectively. "+expanded_action(views))
    if diversity:
        d=diversity["test"]["decision"]; t,o=d["primary"],d["controls"]; paired=views["test"]["decision"]["primary"]
        summary=(f"Our best five-chord candidate recognized {score_text(t['candidate_correct'],t['total'])} held grips from three new guitarists. The website got {t['website_correct']}/{t['total']} on the same grips. The candidate and website each guessed a target on {o['candidate_false_accepts']}/{o['total']} unsupported chords. "
                 f"A second candidate trained on two crop views got {paired['candidate_correct']}/{t['total']}. We needed {t['target']}/{t['total']} to release. "+expanded_action(diversity))
    if diversity and FINAL_RESULTS.is_file():
        summary=("At midterm, our nine-chord website recognized 15/27 held chords on known players. Training the five-chord model on six more guitarists produced 22/30 on one new group. In our last test, a closer crop moved that same model from 12/25 to 13/25. E and Em each stayed at 1/5. We kept the nine-chord website because it covers more shapes and made fewer false calls on unsupported grips.")
    y=r.para(44,y,w,summary)
    y+=16
    r.line(44,y,568)
    y+=13
    for name,email,_ in TEAM:
        r.text(44,y,name,10,"Bold");r.text(179,y,email,10);y+=18
    assert y<744

    r.start("How a video becomes a chord sheet")
    y=r.para(44,116,w,"On the Performance page, a 32-second Andy Guitar excerpt plays beside the predicted tab. The complete sheet becomes available at the end. This teaching source also supplied training examples. In Upload, a visitor marks the hand and nearby neck in their own video. The browser samples five RGB frames per second and pads each crop to 224 × 224 pixels. The classifier uses the picture alone.")
    r.photo(WORK/"region-D.jpg",44,y+16,335,140,"A box encloses the fretting hand and guitar neck in a D major recording.",(.52,.53))
    r.photo(WORK/"input-D.png",419,y+16,140,140,"The same selected region padded to a square without stretching the guitar neck.")
    r.text(44,y+163,"D major, with the selected hand region outlined",8.8,"Body","muted")
    r.text(419,y+163,"Padded classifier input",8.8,"Body","muted")
    y+=198
    y=r.para(44,y,w,"The nine-chord website baseline combines an eight-chord MobileNetV2 with an F-specific route. Its maximum output score must reach 0.40 for a known chord. The upload timeline needs two matching known samples to accept a change and places the boundary at the first sample. An unknown result clears the chord immediately. Each chord links to a standard reference fingering and a playback time.")
    y=r.section(y+17,"What the baselines established")
    y=r.table(y,[["Initial approach","Correct","Evaluation unit"],["Hand landmarks","5/63","Supplied images"],
                 ["Intensity features","46/63","Same supplied images"],["Intensity and edge density, 3-NN","48/63","Same supplied images"]],
              [242,85,197],right=(1,))
    y=r.para(44,y+11,w,"These images had already been inspected. A separate background-only control scored 48/48 on frames cut from the same recordings. This motivated keeping whole performers and recordings together in subsequent comparisons.",size=10)
    y=r.section(y+17,"What we carried forward from the midterm")
    y=r.para(44,y,w,"The C/G/D hand-geometry model recognized 25/30 tutorial holds over three chords. On nine chords, the website baseline recognized 15/27 holds from three performers. A separate unreleased ConvNeXt model reached 17/27 on those same known holds. Each result keeps its original vocabulary and denominator.")
    y=r.para(44,y+8,w,"The neural implementation uses "+
             linked("Torchvision MobileNetV2","https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html")+
             " for training and "+linked("ONNX Runtime Web","https://onnxruntime.ai/docs/tutorials/web/")+" for browser inference.",size=9.2,fill="muted")
    assert y<741

    r.start("Three training experiments after midterm")
    y=r.para(44,116,w,"We held the architecture, ImageNet initialization, RGB input size and ten outputs fixed. The classes were G, C, D, A, E, Em, Am, Dm, F and unknown. The reference set contained 224 labeled holds from nine players. Balanced sampling selected by chord, player and hold to limit the influence of adjacent frames.")
    y=r.section(y+15,"One score per sustained chord")
    y=r.para(44,y,w,"Two validation players each performed all nine chords. We averaged the frame probabilities within each hold and counted the hold once, including wrong and unknown outcomes. We used these 18 holds to choose checkpoints. Earlier research models had already seen these sources. The historical 27 holds were a separate, previously exposed development check.",size=10.25)
    y+=14
    names=["Website baseline","Reference","10   Add reviewed data","11   Normalize lighting","12   Stage fine-tuning","Reference repeat","12   Schedule repeat"]
    data=[["Training condition","Seed","Jared","YB","Total","Macro F1"]]
    for name,row in zip(names,scores):
        data.append([name,row["Seed"],row["Jared"],row["YBPlaysMusic"],row["Correct"],f"{row['Macro F1']:.3f}"])
    y=r.table(y,data,[188,49,61,57,75,94],[25]+[24]*7,right=(1,2,3,4,5))
    y=r.para(44,y+9,w,"Macro F1 averages the per-chord F1 scores across the nine target chords. Both validation players had one hold per class.",size=9.2,leading=12.5,fill="muted")
    y=r.para(44,y+15,w,"<b>10. More training examples.</b> Thirty reviewed holds from four additional players raised the training set to 254 holds. The correct count stayed at 3/18 and macro F1 rose from 0.089 to 0.136.",size=10.2)
    y=r.para(44,y+9,w,"<b>11. Normalize crop brightness.</b> We centered each crop’s mean brightness on the expanded data. Jared improved to 3/9 while YB fell to 0/9. The overall count stayed at 3/18.",size=10.2)
    y=r.para(44,y+9,w,"<b>12. Change the training schedule.</b> A validation-loss tiebreak selected the original 224 holds with standard normalization. We trained the classifier head, then the last feature blocks, then the full network. Over a 24-epoch budget, validation selected epochs 11 and 12 for the two seeds. Both recognized 4/18 holds.",size=10.2)
    y=r.para(44,y+12,w,"Six fits ran on a hosted Google Colab Tesla T4. Independent inference from the selected seed-581 checkpoint reproduced all 45 decisions across both evaluation sets.",size=9.6,fill="muted")
    assert y<744

    r.start("What the early evaluations taught us")
    y=r.para(44,117,w,"On the same 27 historical holds, staged training recognized 7/27 (25.9%) and the website baseline recognized 15/27 (55.6%). On its 18 validation holds, the staged model recognized both G holds, one A and one F. It missed every C, D, E, Em, Am and Dm. A single additional correct chord therefore overstates the breadth of its improvement.")
    y=r.section(y+20,"What a learner sees when the model misses")
    r.photo(OUT/"assets/live-studio.png",44,y,254,121,"The live studio shows Will playing G major. The reference diagram says G major while the website model calls the marked hand region Em at 0.70 seconds.")
    yy=r.para(312,y,256,"Will played G. At 0.70 seconds the nine-chord website model called it E minor. The G major diagram on the right is the shape the visitor chose. The label over the video comes from running the classifier on the pixels inside the box.",size=10)
    yy=r.para(312,yy+7,256,"Our staged nine-chord model recognized G on this recording. On Will’s A minor take it chose A major. We keep these single-player examples separate from our player-held-out scores.",size=9.8)
    y=max(y+128,yy)
    y=r.section(y+12,"Lessons and future work")
    y=r.para(44,y,w,"<b>Balance the physical examples.</b> In the original training set, G had 60 holds and E had five. Drawing classes equally cannot create new fingerings, camera angles or people. Adding identifiable performers for the weak chords is a better test of data coverage than extracting more frames from an existing hold.")
    y=r.para(44,y+9,w,"<b>Choose a comparable benchmark.</b> Anand, Menta and Cortez reported 88.07% on 218 five-chord fretboard photos. Their lighting experiment motivated our brightness iteration. Kristian et al. reported 83% on 115 examples across 14 classes. We checked our own models on Anand and colleagues’ photographs before trying a narrower vocabulary on video.")
    y=r.para(44,y+10,w,f"{linked('Anand et al., Can a Camera Read Your Chord?',PAPER)}     {linked('Kristian et al., ECTI-CIT (2024)',ECTI)}",size=9.3)
    tested_photos = read(TEN_TRAIN_DIR/"published_photo_comparison.json")
    m = tested_photos["models"]
    y=r.section(y+15,"How the models did on the authors’ photographs")
    def photo_score(model, mode):
        result = m[model][mode]
        return score_text(result["correct"],result["total"])
    y=r.para(44,y,w,"On the authors’ 218 labeled photographs, with scores restricted to C, D, Em, F and G, the website recognized "+photo_score("website","five_class_forced_choice")+", our guitar warm start "+photo_score("guitar-warm-start","five_class_forced_choice")+", and the model trained with published photos "+photo_score("published-fretboards","five_class_forced_choice")+". With its native vocabulary and unknown threshold the website scored "+photo_score("website","native_vocabulary")+". Some instructors also appeared in project training footage. Each photo counted once. "+linked("External photo comparison",REPO+"/blob/main/results/award_training_2026_12_03/published_photo_comparison.json"),size=9.9,leading=13.4)
    next_dir = ROOT / "results/award_confirmation_2026_12_03"
    if len(evaluations) == 1 and (next_dir / "freeze.json").is_file():
        next_freeze = read(next_dir / "freeze.json")
        n = next_freeze["holds"]
        y=r.section(y+17,"A separate confirmation cohort")
        y=r.para(44,y,w,f"We reserved {n} separately formed holds from {next_freeze['players']} additional instructors. Each performs every chord once. The new 75% threshold is {required(n)}/{n}. In this report the cohort is frozen and unscored. "+linked("Confirmation protocol",REPO+"/tree/main/results/award_confirmation_2026_12_03"),size=10.15)
    assert y<742

    expanded_path = ROOT/"results/award_training_2026_12_03/inputs.json"
    if expanded_path.is_file():
        ten_inputs = read(expanded_path)
        train = ten_inputs["counts"]["train"]
        holdout = ten_inputs["counts"]["validation"]
        r.start("Expanding the vocabulary to B minor")
        y=r.para(44,117,w,"The original website recognizes nine chord labels and an unknown state. B minor adds a common shape that typically uses a barre. To test the larger vocabulary, we prepared an eleven-output training set containing ten named chords plus unknown and pinned the saved eight-chord MobileNetV2 backbone from the existing website.")
        y=r.section(y+16,"Where the training examples came from")
        y=r.table(y,[["Source pool","Training images","Examples included"],
                     ["Project recordings",f"{train['images_by_pool']['project']:,}","Previously labeled project data, including explicitly identified B minor examples"],
                     ["Albert annotations",train["images_by_pool"]["annotated"],"Hand rectangles from two photographed sessions grouped under one source family"],
                     ["Published photographs",f"{train['images_by_pool']['published']:,}","The original authors’ training split plus individual B minor source photos"],
                     ["Total",f"{train['fields']:,}",f"{train['groups']:,} labeled hold or photo groups"]],[131,99,294],[26,40,40,40,31],right=(1,))
        y=r.para(44,y+13,w,"We incorporated 1,041 training images from Anand, Menta and Cortez’s published five-chord fretboard set and 34 B minor images from dduka’s training split. The source families and hashes accompany the preparation code. The published photo filenames do not identify every performer. The known player labels were checked across splits, but anonymous photographs limit global identity certainty.")
        y=r.para(44,y+8,w,f"{linked('Anand et al. dataset (CC BY-SA 4.0)',ANAND_DATA)}   /   {linked('dduka guitar-chords','https://huggingface.co/datasets/dduka/guitar-chords')}   /   {linked('Albert hand annotations','https://github.com/LincLabUCCS/Albert')}",size=9.2)
        y=r.section(y+18,"Which ten-chord recipe advanced?")
        y=r.para(44,y,w,f"Both fits used the project’s guitar-trained weights, the same 18 epochs, and a hosted Google Colab T4. The development set had {holdout['groups']} holds, including three B minor. We chose the best epoch by mean recall across the ten chords, then log loss.")
        warm, published = training
        y=r.table(y+12,[["Training condition","Best epoch","Correct development holds"],
                         ["Guitar warm start",warm["epoch"],score_text(warm["validation"]["correct"],warm["validation"]["total"])],
                         ["Add published fretboard photos",published["epoch"],score_text(published["validation"]["correct"],published["validation"]["total"])]],
                  [233,102,189],[26,29,29],right=(1,2))
        y=r.para(44,y+10,w,"Adding the published photos reduced the development count by one. The guitar warm start won the registered selection rule. We scored that single checkpoint and the existing website model on the same new recordings.",size=10)
        y=r.para(44,y+7,w,linked("Ten-chord training notebook",TEN_TRAIN)+"    /    "+linked("Development receipts and selection rule",REPO+"/tree/main/results/award_training_2026_12_03"),size=9.2)
        assert y<742

    for round_number, evaluation in enumerate(evaluations, 1):
        if round_number == 2 and head:
            head_training_page(r,head)
        evaluation_page(r, evaluation, round_number)
    if five:
        five_chord_page(r,five)
        if five["design"]:
            five_confirmation_page(r,five)
    if expanded:
        expanded_pages(r,expanded,five)
    if shapes:
        shape_pages(r,shapes,expanded)
    if views:
        view_pages(r,views,diversity)

    if diversity and FINAL_RESULTS.is_file():
        final_comparisons(r)

    r.start("Team, milestones and reproducibility")
    y=r.section(124,"Project milestones")
    last_run = "Completed six original fits, two 18-epoch runs and the final linear head on Colab. Scored the two separate held-out cohorts." if head else "Completed six nine-chord and two ten-chord fits on Colab. Scored the frozen 60-hold test and recorded the demo."
    stage = ("Trained four paired five-chord recipes in Colab and scored the selected model on three new players." if five and five["test"] else
             "Trained four paired five-chord recipes in Colab." if five and five["fit"] else
             "Prepared a paired five-chord study with real unsupported-chord examples.")
    if expanded:
        stage="Compared four five-chord recipes, expanded the data and trained five more. Scored each selected model on a separate set of new players."
    if shapes:
        stage="Compared four original, five expanded and two matched-camera/control fits. Scored each selected model on a separate five-chord cohort."
    if views:
        stage="Compared four five-chord studies covering data, supervision, matched cameras and paired crops. Each winner faced a different set of new players."
    if diversity:
        stage="Compared five-chord fits, added players, tested two fixed-weight changes and kept the nine-chord website."
    y=r.table(y,[["When","Milestone"],["Through Nov 9","Built our image and geometry baselines, trained eight-chord classifiers and implemented upload and export."],["Nov 9–20","Added F, established the 27-hold benchmark and submitted our midterm on iterations 1–9."],["Dec 3",last_run],["Dec 4",stage],["Dec 6","In-person Demo Day, noon–5 p.m. All three of us present the working demo and slides."],["Dec 10","Final experiments and report, code, demonstration video and slides due on Gradescope."]],[99,425],[24,34,34,34,32,34,36])
    y=r.section(y+18,"Member duties")
    for name,email,role in TEAM:
        y=r.para(44,y,w,f"<b>{escape(name)}</b>   {escape(role)}.",size=10.3)+4
    y=r.section(y+12,"Supporting materials")
    y=r.para(44,y,w,"Our code and notebooks document the model, hardware, five original team clips and per-hold decisions. "+backup_summary(),size=9.8,leading=13.3)
    y=r.para(44,y+9,w,"    /    ".join([linked('Project code',REPO),linked('Website',SITE),linked('Working Colab',LAB),linked('Recorded-clip notebook',REPLAY)]),size=9.7)
    if head:
        y=r.para(44,y+4,w,linked("Final source-balanced Colab",HEAD_TRAIN),size=9.7)
    y=r.section(y+16,"AI assistance")
    y=r.para(44,y,w,"We used OpenAI Codex to research related work, implement training and evaluation code, run comparisons, build website and notebook components, and draft our report and slides. Our project includes AI-generated code and prose. We cite the saved predictions, run records and submitted midterm behind the reported counts. Will recorded the five original audience-game examples.",size=10.0)
    assert y<741
    r.save()


def backup_summary():
    return ("Our 72-second backup opens in the live studio. The G/Em prediction starts at 0:08, upload at 0:17, "
            "Colab iterations at 0:26 and our first five-chord test at 0:35. The game starts at 0:52, reveals A minor at 1:01 and shows the QR code at 1:08.")


TEAM_QA = """## If someone asks

- **Is that really running live?** The performance is a recorded clip. The browser crops and classifies the actual frames as they play. Move the box or pause on a frame to see what the model reads.
- **Why did the other study get 88%?** They used five chords including F, plus a dedicated fretboard detector, and measured still photos. We copied the crop and lighting ideas into our MobileNetV2 and counted video holds from new guitarists once per hold.
- **Why include the G miss?** It makes the model’s input visible. It also shows why we built an editor. A person can correct the call and keep the timing the model produced.
- **What does the tab tell us?** It’s a standard way to play each recognized chord. We infer the chord label from the picture and map it to a reference fingering.
"""


def build_notes(evaluations, training, head=None, five=None, expanded=None, shapes=None, views=None, diversity=None):
    a=evaluations[0]["decision"]
    b=evaluations[-1]["decision"]
    source_urls=[e["source"] for e in evaluations]+[HEAD_TRAIN,FIVE_TRAIN]
    first_score=f"{a['full_correct']}/{a['full_total']}"
    first_control=f"{a['control_full_correct']}/{a['full_total']}"
    next_score=f"{b['full_correct']}/{b['full_total']}"
    next_control=f"{b['control_full_correct']}/{b['full_total']}"
    fit=five["fit"] if five else None
    five_status="We then narrowed the vocabulary to five open chords and compared hand and fretboard crops."
    if fit:
        fv=fit["validation"]
        five_status=(f"On five chords, {fit['selected'].replace('-',' / ')} led development at {fv['correct']} of {fv['total']} target holds. "
                     f"It named a supported chord on {fv['other_false_accepts']} of {fv['other_total']} unsupported holds.")
    if five and five["test"]:
        d=five["test"]["decision"]
        targets,other=d["primary"],d["controls"]
        five_status=(f"Our focused model got {targets['candidate_correct']} of {targets['total']} and the website got {targets['website_correct']}. "
                     f"Our model named one of the five on {other['candidate_false_accepts']} of {other['total']} unsupported chords. "
                     f"The website did that {other['website_false_accepts']} times. "+five_action(five["test"]))
    speakers=[
      ("0:00–0:25","Will","Why we built Fret",
       "When I learn a song from a guitar video, I keep pausing to see where the player puts each finger. We built Fret to give the player a first draft of the chords. Start with a shape you can recognize, watch what our model sees, then decide what you would keep on the chord sheet.",
       "Open the live studio on the laptop. We use recorded clips. Share computer sound when projecting over Zoom."),
      ("0:25–1:20","Amiel","Watch the model read a recorded hand",
       "On Will’s G clip the model called this frame E minor. Now pick E major and then E minor. Watch the dot on the G string disappear. Try another chord and play its recording. The outlined box is the image our model sees. The time and the chord beside it update as the recording plays. Pause and open the crop. What part of the guitar gives away where the hand sits?",
       "Let someone choose a chord. Open the studio on the G recording from slide 2. Switch between E and Em or play the audience’s pick, then show the 224-pixel crop. Read the model’s current call as it appears. The diagram is an instructional reference."),
      ("1:20–2:10","Will","Turn a mistake into a playable sheet",
       "In Transcribe I can bring my own video. I mark the fretting hand and the nearby neck, then ask Fret to create tabs. The classifier uses the picture. It samples five times a second and joins consecutive matching predictions. On our saved G major example the nine-chord model called it E minor. I can jump to that point, change the chord, replay it and download the result. The diagram gives one common way to play it.",
       "Use the prepared G clip in Transcribe. Seek to its segment, select the correct chord and show Download .txt."),
      ("2:10–3:15","Sachith","What our training changes taught us",
       "At midterm, our website got fifteen of twenty-seven chord holds from three guitarists. For the final we kept MobileNetV2. On two other development players our reference got three of eighteen. Adding thirty training holds gave three again. Adjusting brightness still gave three and the gains went to one player. Gradually unfreezing the network got four on two seeds. The website got five. Adding B minor let us ask a harder question. A guitar warm start scored seven of twenty-one in development. Adding published fretboard photos gave six. We took the warm start forward.",
       "Point to the three changed rows on slide 4. Explain that a sustained chord is one example even when the video supplies five frames."),
      ("3:15–4:20","Sachith, then Amiel","What held up on new players",
       f"Sachith: On the first sixty performances, our ten-chord warm start got {first_score} and the website got {first_control}. The model called F twenty-nine times. We kept the guitar features and fitted a new classifier that gave each source a fairer share of training. On thirty performances by three different guitarists, that model got {next_score} and the website got {next_control}. Amiel: "+five_status+" We show the result for each vocabulary separately. A clear clip on this screen is one example. A release decision needs performances from people the model has not seen.",
       "Open Results. Compare candidate and website on the same recordings. State the five-chord outcome from the slide, then switch to Game."),
      ("4:20–5:00","Amiel, then Will","Let the room play",
       "Amiel: Here is the last challenge. Watch the hand or use the clue. Which do you think Will played: A major, A minor or E minor? I’ll give you five seconds. The answer is A minor. On this recording our saved nine-chord website model got it right, and the earlier staged model guessed A major. Will: You can scan to try another take or bring your own recording. Which prediction would you like to inspect?",
       "Open Take 05 in Game with its answer hidden. Collect a show of hands or let people vote on their phones. Wait five seconds and reveal. Save the last divisional minute for questions."),
    ]
    if expanded:
        prior=five["test"]["decision"]
        d=expanded["test"]["decision"]
        t,o=d["primary"],d["controls"]
        result=expanded["fit"]["validation"]
        chosen=EXPANDED_ARMS[expanded["fit"]["selected"]]
        speakers[3]=("2:10–3:15","Sachith","How one failure changed our training",
            f"After midterm we kept MobileNetV2. We first tried adding examples, changing brightness and unfreezing the network in stages. The gains were small. After trying ten chords, we focused on a five-chord practice set. That first model called all three A minor examples E or E minor. We increased training from {expanded['inputs']['initial_rows']['train']:,} to {expanded['inputs']['split_counts']['train']:,} images. We tested whether naming similar outside chords during training, or mirroring the fretboard, would help. On development, our selected recipe got {result['correct']} of {result['total']} target grips and falsely accepted {result['other_false_accepts']} of {result['other_total']} outside grips.",
            f"Point to the five rows and the selected recipe, {chosen}. Emphasize that these holds were used to choose a checkpoint.")
        speakers[4]=("3:15–4:20","Sachith, then Amiel","What held up on new players",
            f"Sachith: Each row uses new guitarists. Our first ten-chord model got {first_score}, then our refitted model got {next_score} on its own new set, tying the website. The first five-chord model got {prior['primary']['candidate_correct']} of {prior['primary']['total']} but guessed a target chord on {prior['controls']['candidate_false_accepts']} of {prior['controls']['total']} unsupported grips. Amiel: On the latest test our expanded model got {t['candidate_correct']} of {t['total']}. The website got {t['website_correct']} on those same holds. We needed {t['target']} for 75 percent. When a different chord was playing, the expanded model guessed one of our five {o['candidate_false_accepts']} times in {o['total']} tries. The website did that {o['website_false_accepts']} times. "+expanded_action(expanded),
            "Open Results. Point to the complete paired test and the unsupported controls, then lead the last audience game.")
        if (views or shapes or expanded)["public_model_is_candidate"]:
            speakers[1]=(speakers[1][0],speakers[1][1],speakers[1][2],
                "This slide shows the older nine-chord model calling Will’s G an E minor. Now watch the selected five-chord model run in the studio. Pick E and then E minor. Watch the dot on the G string disappear. Pause on a frame and inspect the outlined pixels before reading its new prediction.",
                "Give the audience the current prediction from the live clip. The slide documents the earlier website model.")
    if shapes:
        tv=shapes["fit"]["comparison"]
        prefix=five["test"]["decision"]["primary"]
        mid=expanded["test"]["decision"]["primary"]
        latest=shapes["test"]["decision"]
        z,oc=latest["primary"],latest["controls"]
        speakers[3]=("2:10–3:15","Sachith","How one failure changed our training",
            f"Our first five-chord model called all three A minor controls E or E minor. We kept MobileNetV2 and tried five recipes on {expanded['inputs']['split_counts']['train']:,} images. These included learning outside chords by name and mirroring the fretboard. Our next experiment added {shapes['inputs']['added_training_rows']} handbook photos. We compared ordinary batches with batches that showed E, E minor and A minor on the same guitar from the same camera angle. On development the ordinary batches got {tv[0]['correct']} of {tv[0]['total']} target grips, and the matched batches got {tv[1]['correct']} of {tv[1]['total']}. We also counted how often each guessed a target on an outside chord.",
            "Use the five-row training table and the comparison beneath it. Each sustained grip contributes one vote. Two published photos of the same fingering share a hold.")
        speakers[4]=("3:15–4:20","Sachith, then Amiel","What held up on new players",
            f"Sachith: The first two rows cover our ten-chord tests. Then we tested five chords on three independent groups. On the first, our model got {prefix['candidate_correct']} of {prefix['total']} and the website got {prefix['website_correct']}. On the second, the expanded model got {mid['candidate_correct']} of {mid['total']} and the website got {mid['website_correct']}. Amiel: On the third, the selected model got {z['candidate_correct']} of {z['total']}. The website got {z['website_correct']} on those same grips. We needed {z['target']} for 75 percent. On {oc['total']} outside chords, the model guessed a target {times(oc['candidate_false_accepts'])} and the website did that {times(oc['website_false_accepts'])}. "+expanded_action(shapes),
            "Use the complete third comparison, then open the audience game. Each row pairs the candidate with the website on that row’s musicians.")
        repeats=latest["replication"]
        if repeats["total"]:
            t0,n0,h0,s0,c0=speakers[4]
            speakers[4]=(t0,n0,h0,s0+f" We also report {repeats['total']} verified repeat grips separately.",
                         c0+f" If asked, the repeats scored {repeats['candidate_correct']}/{repeats['total']} for the candidate and {repeats['website_correct']}/{repeats['total']} for the website.")
    if views:
        split=views["split"]; comparison=views["fit"]["comparison"]
        d=views["test"]["decision"]; t,o,rr=d["primary"],d["controls"],d["replication"]
        speakers[3]=("2:10–3:15","Sachith","Would a second view of the same grip help?",
            f"Our first five-chord model repeatedly mistook A minor for E or E minor. We tried more data, naming outside chords and showing different shapes in the same camera. Then we asked if the model needed two views of the same grip during training. We reserved two more players for development and kept {split['split_counts']['train']:,} fitting images. Both recipes saw the same image draws and the same random changes. One saw the wide fretboard twice. The other also saw the tight hand view when we had one. The browser still gets only the wide view. In development the wide recipe got {comparison[0]['correct']} of {comparison[0]['total']} and the paired recipe got {comparison[1]['correct']} of {comparison[1]['total']}.",
            "Point to both the target recognition and unsupported false accepts on slide 4. The development musicians helped us select the checkpoint.")
        speakers[4]=("3:15–4:20","Sachith, then Amiel","What held up on new players",
            f"Sachith: Each row is a complete study of those same five chords on a fresh group of guitarists. Read across a row to compare our selected model with the website. Our first candidate got 18 of 30. The next got 13 of 30, then the same-camera study got 9 of 15 on its balanced primary group. Amiel: In our latest study the selected model got {t['candidate_correct']} of {t['total']} and the website got {t['website_correct']}. We needed {t['target']} for 75 percent. On {o['total']} outside chords, the model guessed one of our five {times(o['candidate_false_accepts'])}, and the website {times(o['website_false_accepts'])}. "+expanded_action(views),
            "Point to the primary denominator and the unsupported controls. "+
            (f"On {rr['total']} separate repeat grips the candidate got {rr['candidate_correct']} and the website got {rr['website_correct']}. " if rr["total"] else "")+
            "Open the game with the answer hidden before the last audience turn.")
    if diversity:
        fit=diversity["fit"]; di=diversity["inputs"]; d=diversity["test"]["decision"]
        t,o=d["primary"],d["controls"]; v=views["test"]["decision"]
        speakers[3]=("2:10–3:15","Sachith","What happened when we added guitarists?",
            f"Our first five-chord model mistook every A minor control for E or E minor. We tried naming outside chords, matching shapes on the same camera, and training on tight and wide crops from the same frame. For the last experiment we added {di['additional_training_holds']} previously scored holds from six more guitarists. Those six became training players. In each batch, 24 of 32 examples stayed exactly the same. The last eight slots showed the same chords, played by either our original musicians or the six additional ones. Both fits got 16 of 31 targets on development. The broader group made one fewer false accept and won our selection rule. Its browser export matched all 49 development decisions.",
            "Point to the two rows. Development selected the checkpoint. The final recording set was still unopened.")
        speakers[4]=("3:15–4:20","Sachith, then Amiel","One hold short",
            f"Sachith: We registered our last two models before scoring three new guitarists. Each played all five target chords twice, for {t['total']} holds, plus {o['total']} controls. The website got {t['website_correct']} of {t['total']}. The model trained with two crop views got {v['primary']['candidate_correct']}. The model trained with six more musicians got {t['candidate_correct']}, or {100*t['candidate_correct']/t['total']:.1f} percent. Amiel: That is {t['candidate_correct']-t['website_correct']} more correct holds than the website on the exact same recordings. It also guessed a named chord on {o['candidate_false_accepts']} unsupported holds, the same number as the website. We needed {t['target']} correct to reach 75 percent. We kept the nine-chord website model. You can see why that matters by trying the next clip yourself.",
            "Point to 22/30 and 23 required. If asked about 25/30, it forces one of the five names on every target and removes the model’s ability to abstain. The two candidates used the same new participants. Open Game with its answer hidden.")
    if FINAL_RESULTS.is_file():
        speakers=read(OUT/"final_demo_story.json")["speakers"]
    notes=("# Fret demo-day speaking guide\n\nSunday, December 6 is in person from noon to 5 p.m. All three of us attend and speak. We have a five-minute presentation and one minute for questions in the divisional slot. "
           "Before our turn, open the local slides, [Performance]("+SITE+"/), the G upload clip and the backup MP4. Check projector or Zoom audio. Our audience can participate without a guitar.\n")
    for timing,name,title,speech,cue in speakers:
        notes+=f"\n## {timing}  {name} — {title}\n\n{speech}\n\n*Presenter cue.* {cue}\n"
    notes+=("\n## Playback and course submission\n\n"+backup_summary()+" "
            "Open the [local video](Fret_Demo_Backup.mp4), [captions](Fret_Demo_Captions.vtt) and [transcript](Fret_Demo_Transcript.txt) before presenting. "
            "The [PDF slide deck](Group26_Demo_Slides.pdf) also opens offline. The same prerecorded demo can accompany the December 10 Gradescope submission. Include the final report, code, slides and supporting materials. "
            "Staff allow experiments to continue after Demo Day through the report deadline. [Working demo and slides]("+ED+"8562669) · [Final deadline and timeline]("+ED+"8573373) · [Video reuse]("+ED+"8584698)\n"
            "\n## Peer participation\n\nEach of us evaluates the other teams in the division, asks at least one question at another demo and completes the finalist award ballot. "
            "If a team tests people or scenes it did not train on, ask which predictions changed most. [Demo Day schedule]("+ED+"8536152) · [In-person attendance]("+ED+"8443624) · [How to explain iterations]("+ED+"8530234)\n")
    notes+="\n"+TEAM_QA
    notes+=f"\n[Working notebook and final two comparisons]({LAB})\n"
    notes+=f"\n[Studio]({SITE}/#live-studio) · [Transcribe]({SITE}/#transcribe) · [Results]({SITE}/#project) · [Game]({SITE}/?take=take-05#challenge) · [Five-chord notebook]({FIVE_TRAIN})\n"
    if expanded:
        notes+=f"\n[Expanded training notebook]({expanded['notebook']})\n"
    if shapes:
        notes+=f"\n[Matched-camera training notebook]({shapes['notebook']}) · [Executed matched-camera cell]({SHAPES_EXECUTED})\n"
    if views:
        notes+=f"\n[Paired-view training notebook]({views['notebook']}) · [Executed paired-view cell]({VIEWS_EXECUTED})\n"
    if diversity:
        notes+=f"\n[Six-guitarist training notebook]({DIVERSITY_NOTEBOOK}) · [Executed training]({DIVERSITY_EXECUTED}) · [Joint model evaluation]({JOINT_EXECUTED})\n"
    # The final studio edition has its own timed guide and embedded video cues.
    if not FINAL_RESULTS.is_file():
        (OUT/"Demo_speaking_guide.md").write_text(notes)
    (WORK/"speaking.json").write_text(json.dumps(speakers,ensure_ascii=False,indent=2))
    slide=dict(title="How the models did on new guitarists",subtitle="Each row compares models on the same sustained performances",
               first_candidate=first_score,first_website=first_control,second_candidate=next_score,second_website=next_control,
               five_status=five_status,title_game="Can you name Will’s chord?",
               sources=source_urls,development="Both seeds gained one correct hold with staged fine-tuning. We then tried adding B minor.")
    if five and five["test"]:
        d=five["test"]["decision"]
        t,o=d["primary"],d["controls"]
        slide["five_test"]={"candidate":f"{t['candidate_correct']}/{t['total']}","website":f"{t['website_correct']}/{t['total']}"}
        slide["five_status"]=(f"We needed {t['target']}/{t['total']}. On {o['total']} unsupported holds, the candidate guessed one of the five "
                              f"{o['candidate_false_accepts']} times and the website {o['website_false_accepts']} times.")
        slide["sources"].append(REPO+"/tree/main/results/five_confirmation_2026_12_04")
    if expanded:
        t=expanded["test"]["decision"]["primary"]
        o=expanded["test"]["decision"]["controls"]
        slide["expanded_fits"]=[[EXPANDED_ARMS[row["name"]],f"{row['correct']}/{row['total']}",
                                 f"{row['other_false_accepts']}/{row['other_total']}"] for row in expanded["fit"]["comparison"]]
        slide["selected_arm"]=EXPANDED_ARMS[expanded["fit"]["selected"]]
        slide["expanded_test"]={"candidate":f"{t['candidate_correct']}/{t['total']}","website":f"{t['website_correct']}/{t['total']}"}
        slide["expanded_training_images"]=expanded["inputs"]["split_counts"]["train"]
        slide["five_status"]=(f"The expanded model needed {t['target']}/{t['total']} for 75%. It guessed a target on {o['candidate_false_accepts']}/{o['total']} "
                              f"unsupported holds. The website did that on {o['website_false_accepts']}/{o['total']}.")
        slide["sources"].extend([expanded["notebook"],REPO+"/tree/main/results/five_expanded_2026_12_04",
                                 REPO+"/tree/main/results/five_confirmation_more_2026_12_04"])
    if shapes:
        shape_rows=shapes["fit"]["comparison"]
        sd=shapes["test"]["decision"]; t,o=sd["primary"],sd["controls"]
        slide["shape_test"]={"candidate":f"{t['candidate_correct']}/{t['total']}","website":f"{t['website_correct']}/{t['total']}"}
        slide["shape_training"]=(f"Follow-up development scores were {shape_rows[0]['correct']}/{shape_rows[0]['total']} for ordinary batches "
                                 f"and {shape_rows[1]['correct']}/{shape_rows[1]['total']} for same-camera batches.")
        slide["five_status"]=(f"The final model needed {t['target']}/{t['total']} to reach 75%. It guessed a target on {o['candidate_false_accepts']}/{o['total']} "
                              f"unsupported grips. The website did so on {o['website_false_accepts']}/{o['total']}.")
        slide["sources"].extend([shapes["notebook"],SHAPES_EXECUTED,REPO+"/tree/main/results/five_shapes_2026_12_04",
                                 REPO+"/tree/main/results/five_confirmation_shapes_2026_12_04"])
    if views:
        rows=views["fit"]["comparison"]; split=views["split"]
        d=views["test"]["decision"]; t,o=d["primary"],d["controls"]
        slide["view_fits"]=[[VIEWS_ARMS[r["name"]],f"{r['correct']}/{r['total']}", f"{r['other_false_accepts']}/{r['other_total']}"] for r in rows]
        slide["view_rows"]=split["split_counts"]["train"]
        slide["view_selected"]=VIEWS_ARMS[views["fit"]["selected"]]
        slide["view_test"]={"candidate":f"{t['candidate_correct']}/{t['total']}","website":f"{t['website_correct']}/{t['total']}"}
        slide["title"]="What held up across four groups of guitarists?"
        slide["subtitle"]="Each row pairs the five-chord candidate and the nine-chord website on the same new players"
        slide["five_status"]=(f"The final model needed {t['target']}/{t['total']} to reach 75%. It guessed a target on {o['candidate_false_accepts']}/{o['total']} "
                              f"unsupported grips. The website did so on {o['website_false_accepts']}/{o['total']}.")
        slide["sources"].extend([views["notebook"],VIEWS_EXECUTED,REPO+"/tree/main/results/"+VIEWS_DIR.name,REPO+"/tree/main/results/"+VIEWS_TEST_DIR.name])
    if diversity:
        d=diversity["test"]["decision"]; t,o=d["primary"],d["controls"]
        slide["diversity_fits"]=[[DIVERSITY_ARMS[r["name"]],f"{r['correct']}/{r['total']}",f"{r['other_false_accepts']}/{r['other_total']}"] for r in diversity["fit"]["comparison"]]
        slide["diversity_rows"]=diversity["inputs"]["split_counts"]["train"]
        slide["joint_rows"]=[["Nine-chord website",f"{t['website_correct']}/{t['total']}",f"{o['website_false_accepts']}/{o['total']}"],
                             ["Paired crops",slide["view_test"]["candidate"],f"{views['test']['decision']['controls']['candidate_false_accepts']}/{o['total']}"],
                             ["Six additional guitarists",f"{t['candidate_correct']}/{t['total']}",f"{o['candidate_false_accepts']}/{o['total']}"]]
        slide["title"]=f"{t['candidate_correct']} of {t['total']} grips on three new guitarists"
        slide["subtitle"]="Both candidates and the website saw the same 30 targets and nine unsupported chords"
        slide["five_status"]=(f"{100*t['candidate_correct']/t['total']:.1f}% accuracy, eight more correct holds than the website. "
                              f"We needed {t['target']}/{t['total']} to release. We kept the nine-chord website model.")
        slide["sources"].extend([DIVERSITY_NOTEBOOK,DIVERSITY_EXECUTED,JOINT_EXECUTED,REPO+"/tree/main/results/"+DIVERSITY_DIR.name])
    (WORK/"release-for-slides.json").write_text(json.dumps(slide,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", type=Path, default=TEST_DIR, help="Directory of the original frozen score receipts")
    cli.add_argument("--training", type=Path, default=TEN_TRAIN_DIR, help="Directory containing the two ten-chord Colab run receipts")
    cli.add_argument("--confirmation", type=Path, default=CONFIRM_DIR if (CONFIRM_DIR/"decision.json").is_file() else None, help="Additional receipt directory for a separately frozen set of guitarists")
    cli.add_argument("--five-training",type=Path,default=FIVE_DIR,help="Directory of the latest five-chord Colab selection")
    cli.add_argument("--expanded-training",type=Path,default=EXPANDED_DIR,help="Expanded five-recipe Colab output")
    cli.add_argument("--expanded-confirmation",type=Path,default=EXPANDED_TEST_DIR,help="Fresh expanded study results")
    cli.add_argument("--expanded-notebook",default=EXPANDED_NOTEBOOK,help="URL of the team's executed expanded notebook")
    cli.add_argument("--shapes-training",type=Path,default=SHAPES_DIR,help="Same-camera and ordinary Colab outputs")
    cli.add_argument("--shapes-confirmation",type=Path,default=SHAPES_TEST_DIR,help="Fresh same-camera study results")
    cli.add_argument("--shapes-notebook",default=SHAPES_NOTEBOOK,help="URL of the team's executed same-camera training notebook")
    cli.add_argument("--views-training",type=Path,default=VIEWS_DIR,help="Wide and paired-view Colab outputs")
    cli.add_argument("--views-confirmation",type=Path,default=VIEWS_TEST_DIR,help="Fresh paired-view study results")
    cli.add_argument("--views-notebook",default=VIEWS_NOTEBOOK,help="URL of the team's paired-view training notebook")
    args=cli.parse_args()
    scores=check_scores()
    evaluations = [read_evaluation(args.evaluation.resolve())]
    head = None
    if args.confirmation:
        confirmation = read_evaluation(args.confirmation.resolve())
        if (confirmation["freeze"]["manifest_sha256"] == evaluations[0]["freeze"]["manifest_sha256"]
                or set(confirmation["player_ids"]) & set(evaluations[0]["player_ids"])):
            raise ValueError("A separate confirmation needs a different frozen manifest and different performers.")
        evaluations.append(confirmation)
        head = read_head_training(confirmation)
    training = read_training(args.training.resolve())
    selected = max(training, key=lambda run: (run["validation"]["balanced_accuracy"], -run["validation"]["nll"]))
    first = evaluations[0]["decision"]
    if selected["recipe"] != first["candidate"] or selected["weights_sha256"] != first["checkpoint_sha256"]:
        raise ValueError("The first test checkpoint differs from the registered validation winner.")
    font_setup()
    prepare_photos()
    five = five_training(args.five_training.resolve()) if (FIVE_DIR/"inputs.json").is_file() else None
    expanded = read_expanded(args.expanded_training.resolve(),args.expanded_confirmation.resolve(),args.expanded_notebook)
    if expanded and (not five or not five["test"]):
        raise ValueError("The expanded report requires the first five-chord results that motivated it.")
    shapes=read_expanded(args.shapes_training.resolve(),args.shapes_confirmation.resolve(),args.shapes_notebook,matched=True)
    if shapes and not expanded:
        raise ValueError("The same-camera study requires the expanded study it follows.")
    views=read_views(args.views_training.resolve(),args.views_confirmation.resolve(),args.views_notebook)
    if views and not shapes:
        raise ValueError("The paired-view report requires the prior same-camera evaluation.")
    diversity=read_diversity(DIVERSITY_DIR,args.views_confirmation.resolve(),views)
    build_report(scores,evaluations,training,head,five,expanded,shapes,views,diversity)
    build_notes(evaluations,training,head,five,expanded,shapes,views,diversity)
    print(OUT/"Group26_Final_Project_Report.pdf")
