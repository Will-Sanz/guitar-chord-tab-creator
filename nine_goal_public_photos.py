"""Prepare one variant per public photo stem; never treat stems as people."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check
from nine_goal_native import native_hand_field
from nine_goal_train import WORK
from supervised_model import sha256
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11')
ZIP_SHA = '257f37df3702498117998e076db35e78b90191d8f92d013a6585655ce203aa1c'
CLASSES = {'a_chord': 'A', 'am_chord': 'Am', 'c_chord': 'C', 'd_chord': 'D', 'e_chord': 'E', 'f_chord': 'F', 'g_chord': 'G'}


def group_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or len(p.parts) != 3:
        raise ValueError('Unexpected archive path')
    return p.parts[1], re.sub(r' \((\d+)(?:_\d+)?\)$', r' \1', p.stem)


def main():
    assert group_name('data/c_chord/C (289_0).jpeg') == group_name('data/c_chord/C (289_3).jpeg')
    assert group_name('data/c_chord/C (289_0).jpeg') != group_name('data/c_chord/C (290_0).jpeg')
    try: group_name('../c_chord/file.jpg')
    except ValueError: pass
    else: raise AssertionError('Traversal accepted')
    target = WORK / 'public_photo_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve public photo preparation')
    archive = WORK / 'kaggle_nathan_v1.zip'
    assert sha256(archive) == ZIP_SHA
    meta = json.loads((WORK / 'kaggle_nathansmallcalder_guitar-chords-dataset_view.json').read_text())
    assert meta['currentVersionNumber'] == 1 and meta['licenseName'] == 'Database: Open Database, Contents: Database Contents'
    assets_check(); cv2.setNumThreads(2); estimator = JointEstimator()
    groups = defaultdict(list); fields = []; rows = []; seen = {}; exclusions = []
    with zipfile.ZipFile(archive) as z:
        assert sum(i.file_size for i in z.infolist()) == 215620572
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'): continue
            folder, stem = group_name(item.filename)
            if item.file_size > 20_000_000 or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unexpected image size or symbolic link')
            if folder in CLASSES: groups[folder, stem].append(item.filename)
        for (folder, stem), names in sorted(groups.items()):
            name = min(names); blob = z.read(name)
            bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError('Unreadable photo')
            field, available = native_hand_field(bgr, (0, 0, 1, 1), estimator)
            digest = hashlib.sha256(field.tobytes()).hexdigest(); chord = CLASSES[folder]
            if digest in seen:
                if seen[digest] != chord: raise ValueError('Contradictory duplicate labels')
                exclusions.append(name); continue
            seen[digest] = chord; fields.append(field)
            rows.append({'chord': chord, 'corpus': 'kaggle_nathan_v1', 'instructor_id': 'unresolved_public_person',
                'group': folder + '/' + stem, 'member': name, 'source_sha256': hashlib.sha256(blob).hexdigest(),
                'prepared_sha256': digest, 'native_alignment_available': bool(available), 'variants_in_group': len(names)})
            if len(rows) % 200 == 0: print('Prepared public photos', len(rows), flush=True)
    fields = np.stack(fields); assert fields.shape[1:] == (224, 224, 3)
    np.savez_compressed(target, images=fields)
    save(WORK / 'public_photo_rows.json', rows)
    save(OUT / 'public_photo_freeze.json', {'source': 'https://www.kaggle.com/datasets/nathansmallcalder/guitar-chords-dataset',
        'version': 1, 'license_reported': meta['licenseName'], 'creator': meta['creatorName'], 'zip_sha256': ZIP_SHA,
        'input_sha256': sha256(target), 'rows_sha256': sha256(WORK / 'public_photo_rows.json'),
        'code_sha256': sha256(__file__), 'native_preprocessor_sha256': sha256('nine_goal_native.py'),
        'class_counts': dict(Counter(r['chord'] for r in rows)), 'fields': len(rows),
        'exact_prepared_duplicates_excluded': exclusions, 'admitted': False,
        'limits': 'Provider-reported database/content license; individual original image attribution and actor identities unavailable. Filename groups are not performers. Missing Em/Dm; training candidates only, not an independent benchmark.'})
    rng = np.random.default_rng(581)
    for page in range(3):
        sheet = Image.new('RGB', (7 * 168, 6 * 184), 'white'); draw = ImageDraw.Draw(sheet)
        for col, chord in enumerate(CLASSES.values()):
            ids = np.flatnonzero([r['chord'] == chord for r in rows])
            for row, index in enumerate(rng.choice(ids, 6, replace=False)):
                sheet.paste(Image.fromarray(fields[index]).resize((166, 166)), (168 * col, 184 * row + 18))
                draw.text((168 * col + 3, 184 * row + 2), f'{chord}: {index}', fill='black')
        sheet.save(WORK / f'public_photo_review_{page}.jpg')
    print('Candidate photos', len(rows), 'ready for admission review', flush=True)


if __name__ == '__main__': main()
