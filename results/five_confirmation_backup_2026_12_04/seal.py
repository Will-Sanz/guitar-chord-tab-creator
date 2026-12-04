"""Verify the private held-out frames and bind all prior training/test inventories before scoring."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from zipfile import ZipFile
import hashlib, io, json
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ASSET=ROOT/'scratch/five_confirmation_backup/five-chord-confirmation.zip'
EXPECTED_DESIGN='69d339794af76c301a4ec6295d97d126d689bbd31aa6bb1472b6478ca22ef654'
EXPECTED_MANIFEST='6da72faaf2bcacef5ee75ac70f17c67d1c48397d057a72d2ccfd93fe58dc4294'
EXPECTED_ARCHIVE='629b5bf8f02165908d037c1608cfa943cfe587de3e07ada71e7c33d08f92158e'
PRIOR=['award_test_2026_12_03','award_confirmation_2026_12_03','five_confirmation_2026_12_04',
       'five_confirmation_more_2026_12_04','five_confirmation_shapes_2026_12_04','five_confirmation_views_2026_12_04','five_confirmation_next_2026_12_04']
TRAIN={'expanded':('scratch/five_expanded/five-chord-expanded.zip','results/five_expanded_2026_12_04/inputs.json'),
       'supplement':('scratch/shape_pairs/ku-handbook-training.zip','results/five_shape_pairs_2026_12_04/supplement.json'),
       'matched':('scratch/shape_pairs/five-chord-matched-inputs.zip','results/five_shapes_2026_12_04/inputs.json'),
       'diversity':('scratch/five_diversity/five-chord-diversity-inputs.zip','results/five_diversity_2026_12_04/inputs.json'),
       'more':('scratch/five_more/fitting.zip','results/five_more_2026_12_04/inputs.json')}
sha=lambda b:hashlib.sha256(b).hexdigest()
def file_sha(p):
    digest=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def video(s):return parse_qs(urlparse(str(s)).query).get('v',[s])[0]

def seal():
    m=read(HERE/'manifest.json'); design=read(HERE/'design.json'); overlap=read(HERE/'overlap.json')
    assert file_sha(HERE/'design.json')==m['design_sha256']==EXPECTED_DESIGN
    assert file_sha(HERE/'manifest.json')==EXPECTED_MANIFEST
    assert file_sha(ASSET)==overlap['archive_sha256']==EXPECTED_ARCHIVE
    assert file_sha(HERE/'original-design.json')==design['prior_design_sha256']
    required={'old_60','old_30','first_five_confirmation','second_five_confirmation','third_five_confirmation',
              'fourth_five_confirmation','fifth_five_confirmation','new_expanded_training_and_development','ku-handbook-training',
              'five-chord-matched-inputs','five-chord-diversity-inputs','fitting'}
    assert required<=set(overlap['references_by_pool'])
    assert not overlap['reference_named_player_intersection'] and not overlap['reference_source_video_intersection']
    assert not overlap['statistics'].get('exact_matches') and not overlap['strong_affine_matches']
    assert not overlap['statistics'].get('global_candidate_pairs'), 'Inspect any global threshold hits before sealing.'
    assert m['people']=={r['player']:r['name'] for r in design['performers']}
    names={s.casefold() for s in (*m['people'],*m['people'].values(),*(s['channel'] for s in design['performers']))}
    recordings={s['id'] for s in m['sources']}
    bound={}
    for key,(asset,receipt) in TRAIN.items():
        info=read(ROOT/receipt); actual=file_sha(ROOT/asset);assert actual==info['archive_sha256']
        assert not names & {str(x).casefold() for v in ('training_players','development_players','player_aliases') for x in info.get(v,[])}
        assert not recordings & {video(x) for v in ('training_sources','development_sources') for x in info.get(v,[])}
        bound[key+'_training_archive_sha256']=actual;bound[key+'_training_inputs_receipt_sha256']=file_sha(ROOT/receipt)
    prior={}
    for key in PRIOR:
        path=ROOT/'results'/key/'manifest.json'; old=read(path);people=old.get('people',old.get('players',{}))
        previous=(*people,*people.values(),*(s.get('channel_id','') for s in old['sources']))
        assert not names&{str(x).casefold() for x in previous} and not recordings&{s['id'] for s in old['sources']}
        prior[key]=file_sha(path)
    holds={r['hold']:r for r in m['holds']};assert len(holds)==len(m['holds'])==39
    for pid in m['people']:
        observed=Counter((r['original_chord'],r['repetition']) for r in m['holds'] if r['player']==pid)
        assert observed==Counter([(c,i) for c in m['targets'] for i in (1,2)]+[(c,1) for c in m['controls']])
    frames=defaultdict(list); owner={}
    with ZipFile(ASSET) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert z.read('manifest.json')==(HERE/'manifest.json').read_bytes()
        raw=z.read('rows.json'); rows=json.loads(raw)
        for r in rows:
            item=holds[r['hold']]
            assert all(r[k]==item[k] for k in ('player','source','camera','chord','original_chord','repetition','primary'))
            frames[r['hold']].append(r['seconds'])
            for key,encoded,decoded in [('file','sha256','rgb_sha256'),('fretboard_file','fretboard_sha256','fretboard_rgb_sha256')]:
                b=z.read(r[key]);image=Image.open(io.BytesIO(b))
                assert image.mode=='RGB' and image.size==(224,224) and sha(b)==r[encoded] and sha(image.tobytes())==r[decoded]
                assert owner.setdefault(r[decoded],r['hold'])==r['hold'], 'A physical hold shares an exact frame with another.'
        assert len(rows)==195 and all(frames[k]==v['frame_times'] for k,v in holds.items())
    actual=Counter(r['original_chord'] for r in m['holds']); primary=sum(r['primary'] for r in m['holds'])
    assert primary==30 and len(holds)-primary==9 and m['positive_cutoff']==23
    receipt=dict(archive=ASSET.relative_to(ROOT).as_posix(),archive_sha256=EXPECTED_ARCHIVE,bytes=ASSET.stat().st_size,
        design_sha256=EXPECTED_DESIGN,original_design_sha256=design['prior_design_sha256'],manifest_sha256=EXPECTED_MANIFEST,
        rows_sha256=sha(raw),target_classes=m['targets'],control_classes=m['controls'],primary_target_holds=30,
        replication_target_holds=0,control_holds=9,holds=39,frames=195,matched_crops=390,source_recordings=len(recordings),players=3,
        primary_by_chord={c:actual[c] for c in m['targets']},replication_by_chord={},controls_by_chord={c:actual[c] for c in m['controls']},
        holds_by_performer={p:{'primary':10,'replication':0,'control':3} for p in m['people'].values()},
        frozen_utc=datetime.now(timezone.utc).isoformat(),overlap_sha256=file_sha(HERE/'overlap.json'),
        overlap_reference_distinct_images=overlap['distinct_reference_images'],prior_test_manifest_sha256=prior,**bound,
        exact_matches=0,global_hash_candidate_pairs=0,strong_affine_matches=0,within_cohort_exact_between_holds=0,
        protocol_amendment=design['eligibility_amendment'],
        visual_review='Reviewed all 39 holds in the original recording and the start, middle and end of both extracted views. The displayed chord diagrams, printed names, inset and instruction captions remain outside the crops. Compared the closest historical visual neighbors manually.',
        technical_review='Verified every physical hold, five ordered timestamps per hold, source IDs, both 224-square RGB crop hashes, each PNG digest, ZIP CRCs, and original source video hashes. Matched artist IDs, names, aliases and recording IDs against the cumulative rosters. Private images remain outside Git.',
        prior_material_scope='Seven prior full test manifests are listed explicitly, together with broader prior training, development, pilot and anonymous-photo references in the image audit.',
        release_scoring='At least 23 of 30 complete target holds, strictly more than the original website, and no more target-name calls on the nine registered unsupported controls. One decision per five-frame hold. Primary results contain all 15 second formations.',
        limitations='Three teachers each contribute repeated performances, and anonymous historical photo subjects cannot be verified by name. Distinct crops and near-duplicate checks do not resolve those unknown identities.',
        reproduction={'prepare':'python colab/prepare_five_confirmation.py results/five_confirmation_backup_2026_12_04 scratch/five_confirmation_backup scratch/five_confirmation_backup/five-chord-confirmation.zip','overlap':'python results/five_confirmation_backup_2026_12_04/overlap_audit.py --expanded-training scratch/five_expanded/five-chord-expanded.zip --additional-training scratch/shape_pairs/ku-handbook-training.zip --additional-training scratch/shape_pairs/five-chord-matched-inputs.zip --additional-training scratch/five_diversity/five-chord-diversity-inputs.zip --additional-training scratch/five_more/fitting.zip'})
    destination=HERE/'freeze.json'
    if destination.exists():
        existing=read(destination);receipt['frozen_utc']=existing['frozen_utc'];assert receipt==existing
    else:destination.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(EXPECTED_ARCHIVE,EXPECTED_MANIFEST,file_sha(destination),receipt['overlap_reference_distinct_images'])
if __name__=='__main__':seal()
