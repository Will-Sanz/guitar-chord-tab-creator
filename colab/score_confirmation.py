"""Score one development-selected linear head and the deployed ONNX on the frozen confirmation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colab.score_frozen_test import onnx_logits, write_receipt
from colab.ten_chord_study import LABELS, initialize
from supervised_model import normalized, sha256


def tally(holds):
    c, n = sum(h['truth']==h['predicted'] for h in holds), len(holds)
    z=1.959963984540054
    den=1+z*z/n
    center=(c/n+z*z/(2*n))/den
    half=z*((c/n*(1-c/n)/n+z*z/(4*n*n))**.5)/den
    def grouped(key):
        groups=sorted({h[key] for h in holds})
        return {g:[sum(h['truth']==h['predicted'] for h in holds if h[key]==g),sum(h[key]==g for h in holds)] for g in groups}
    return {'correct':c,'total':n,'accuracy':c/n,'wilson95':[max(0.,center-half),min(1.,center+half)],
            'by_chord':grouped('truth'),'by_player':grouped('player')}


def score(rows, logits, order):
    p=np.exp(logits-logits.max(axis=1,keepdims=True)); p/=p.sum(axis=1,keepdims=True)
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['player'],r['hold'],r['chord']].append(i)
    if set(Counter((p,c) for p,_,c in groups).values())!={1} or any(len(g)!=5 for g in groups.values()):
        raise ValueError('Every player/chord needs one five-frame hold')
    holds=[]
    for (player,hold,truth), ix in sorted(groups.items()):
        probs=p[ix].mean(axis=0); conf=float(probs.max()); pred=order[int(probs.argmax())] if conf>=.40 else 'unknown'
        holds.append({'hold':hold,'player':player,'truth':truth,'predicted':pred,'confidence':conf,'frames':5})
    return {'ten_chords':tally(holds),'original_nine':tally([h for h in holds if h['truth']!='Bm']),'holds':holds}


def main(pixels):
    folder=ROOT/'results/award_confirmation_2026_12_03'; study=ROOT/'results/award_followup_2026_12_03'
    protocol=json.loads((study/'preregistration.json').read_text()); fit=json.loads((study/'training.json').read_text())
    start=json.loads((folder/'freeze.json').read_text()); model_info=json.loads((ROOT/'web/model.json').read_text())
    for path,expected in [(folder/'manifest.json',protocol['confirmation_manifest_sha256']),
                          (folder/'protocol.md',start['protocol_sha256']), (pixels/'rows.json',start['rows_json_sha256']),
                          (pixels/'fields.npy',start['fields_npy_sha256']), (study/'head.npz',fit['head_sha256']),
                          (ROOT/'colab/source_balanced_head.py',protocol['training_code_sha256']),
                          (Path(__file__),protocol['scoring_code_sha256']),
                          (ROOT/'web'/model_info['file'],protocol['control_onnx_sha256'])]:
        if sha256(path)!=expected: raise ValueError(f'Registered bytes differ for {path.name}')
    if fit['code_sha256']!=protocol['training_code_sha256'] or fit['supplement_sha256']!=protocol['supplement_sha256'] or fit['confirmation_used_for_selection']:
        raise ValueError('Unexpected training identity')
    rows=json.loads((pixels/'rows.json').read_bytes()); fields=np.load(pixels/'fields.npy',allow_pickle=False)
    if fields.shape!=(150,224,224,3) or len(rows)!=150 or set(r['chord'] for r in rows)!=set(LABELS[:-1]):
        raise ValueError('Incomplete confirmation cohort')
    if any(hashlib.sha256(image.tobytes()).hexdigest()!=row['sha256'] for image,row in zip(fields,rows)):
        raise ValueError('A fixed hand crop changed')
    torch.set_num_threads(2)
    anchor=ROOT/'results/eight_chord_teachers_2026_11_09/finetuned.pt'
    if sha256(anchor)!=fit['primary_weights_sha256']: raise ValueError('Backbone mismatch')
    student,_=initialize(anchor)
    with np.load(study/'head.npz',allow_pickle=False) as head, torch.no_grad():
        student.classifier.weight.copy_(torch.from_numpy(head['weight'])); student.classifier.bias.copy_(torch.from_numpy(head['bias']))
    student.eval()
    with torch.inference_mode():
        logits=np.concatenate([student(torch.from_numpy(normalized(fields[i:i+12]))).numpy() for i in range(0,len(fields),12)])
    candidate=score(rows,logits,LABELS); control=score(rows,onnx_logits(ROOT/'web'/model_info['file'],fields),model_info['labels'])
    if candidate['ten_chords']['total']!=30 or candidate['original_nine']['total']!=27 or set(n for _,n in candidate['ten_chords']['by_player'].values())!={10}:
        raise ValueError('Wrong hold denominators')
    for name, record, digest in [('source-balanced-head',candidate,fit['head_sha256']),('website-baseline',control,protocol['control_onnx_sha256'])]:
        record.update(model=name,weights_sha256=digest,manifest_sha256=protocol['confirmation_manifest_sha256'],cutoff=.4)
        write_receipt(folder/(name+'-score.json'),record)
    passed=candidate['ten_chords']['correct']>=23 and candidate['original_nine']['correct']>=control['original_nine']['correct']
    decision={'candidate':candidate['ten_chords']['correct'],'control':control['ten_chords']['correct'],'total':30,
              'candidate_core':candidate['original_nine']['correct'],'control_core':control['original_nine']['correct'],'core_total':27,
              'target':23,'passes_confirmation':passed,'head_sha256':fit['head_sha256'],'manifest_sha256':protocol['confirmation_manifest_sha256']}
    write_receipt(folder/'decision.json',decision)
    print(json.dumps(decision,indent=2))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('pixels',type=Path)
    main(parser.parse_args().pixels)
