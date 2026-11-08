import json,sys
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path.cwd()))
from hand_unet import PosePredictor
from supervised_model import sha256
root=Path('results/ta_feedback_2026_11_08');old=Path('results/pose_checkpoint_diagnostic');work=Path('scratch/pose_checkpoint_diagnostic')
torch.set_num_threads(4);model=PosePredictor(root/'pose_fit/pose.pt')
refs=json.loads((old/'references_frozen.json').read_text());frozen=json.loads((old/'frozen_inputs.json').read_text());hashes={r['id']:r['input_448_sha256'] for r in frozen['inputs']}
assert sha256(old/'references_frozen.json')==frozen['reference_sha256']
assert len(refs)==24
records=[];predictions=[]
for ref in refs:
 p=work/'crops'/f"{ref['id']}_448.png";assert sha256(p)==hashes[ref['id']]
 rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB);xy=model.predict_rgb(rgb)
 a,b,c,d=ref['hand_bbox'];side=max(c-a,d-b)*1.25;xy=(xy-224)*side/448+[(a+c)/2,(b+d)/2]
 predictions.append({'id':ref['id'],'points':xy.tolist()})
 for key,value in ref['points'].items():
  if value is None or int(key)==0:continue
  error=float(np.linalg.norm(xy[int(key)]-value)/max(c-a,d-b))
  records.append({'id':ref['id'],'joint':int(key),'normalized_error':error,'hit_10':error<=.1,'hit_20':error<=.2})
result={'frames':len(refs),'fingertip_references':len(records),'hits_10':sum(r['hit_10'] for r in records),'hits_20':sum(r['hit_20'] for r in records),'median_error':float(np.median([r['normalized_error'] for r in records])),
'warning':'Existing provisional AI references, reused development diagnostic; not human or acoustic ground truth. Input fields identical to earlier comparison.',
'checkpoint_sha256':sha256(root/'pose_fit/pose.pt'),'references_sha256':sha256(old/'references_frozen.json'),'points':records,'predictions':predictions}
(root/'pose_guitar_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['points','predictions']})
