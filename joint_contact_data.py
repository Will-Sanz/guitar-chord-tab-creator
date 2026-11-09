"""Read bounded scientific annotations without executing dataset pickle globals."""
import io
import json
import pickle
from pathlib import Path
import tarfile

import cv2
import numpy as np
from chord_geometry import transform_points
from supervised_model import sha256


def read_annotation(data, dimensions=3):
    if len(data) > 200_000:
        raise ValueError('Annotation exceeds the expected hand-pose size')
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError('Unsupported annotation format')
    if shape != () or dtype != np.dtype(object):
        raise ValueError('Expected the documented scalar annotation dictionary')

    class ScientificOnly(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'numpy' and name in ('ndarray', 'dtype'):
                return getattr(np, name)
            if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
                return np.core.multiarray._reconstruct
            raise ValueError('Unsupported dataset pickle global: ' + module + '.' + name)

    value = ScientificOnly(stream).load()
    if not isinstance(value, np.ndarray) or value.shape != () or value.dtype != object:
        raise ValueError('Invalid annotation container')
    value = value.item()
    if not isinstance(value, dict) or not set(value) <= {'left', 'right'}:
        raise ValueError('Expected left/right hand annotations')
    for points in value.values():
        if not isinstance(points, np.ndarray) or points.shape != (21, dimensions) or not np.issubdtype(points.dtype, np.number):
            raise ValueError('Expected 21 xy/confidence joint annotations')
        if not np.isfinite(points).all() or np.any((points[:, -1] < 0) | (points[:, -1] > 1)):
            raise ValueError('Invalid joint coordinates or confidence')
    return value


def project(points, transform, intrinsics):
    p = np.asarray(points, float)
    matrix = np.asarray(transform, float)
    intrinsics = np.asarray(intrinsics, float)
    if p.shape != (21, 4) or matrix.shape != (4, 4) or intrinsics.shape != (8,) or not all(np.isfinite(x).all() for x in (p, matrix, intrinsics)):
        raise ValueError('Invalid exocentric projection inputs')
    camera = np.c_[p[:, :3], np.ones(21)] @ matrix.T
    k = np.array([[intrinsics[0], 0, intrinsics[2]], [0, intrinsics[1], intrinsics[3]], [0, 0, 1.]])
    xy, _ = cv2.fisheye.projectPoints(camera[None, :, :3], np.zeros(3), np.zeros(3), k, intrinsics[4:])
    return np.c_[xy.reshape(21, 2), p[:, 3] * (camera[:, 2] > 0)]


def crop_hand(rgb, xy, confidence):
    h, w = rgb.shape[:2]
    valid = (confidence >= .5) & (xy >= 0).all(1) & (xy < [w, h]).all(1)
    if valid.sum() < 16:
        return None
    lo, hi = xy[valid].min(0), xy[valid].max(0)
    side = float((hi - lo).max()) * 1.5
    if side < 30:
        return None
    scale = 127 / side
    matrix = np.c_[np.eye(2) * scale, 63.5 - (lo + hi) / 2 * scale]
    crop = cv2.warpAffine(rgb, matrix, (128, 128), borderValue=(124, 116, 104))
    xy = transform_points(xy, matrix)
    valid &= (xy >= 0).all(1) & (xy <= 127).all(1)
    return crop, xy.astype(np.float32), valid, matrix


def prepare_contact4d(archive, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    expected = 'd546ee7ce79aaa95351673fff99a30ed49c45a7e03c0a7d68365a5ace47f6dd2'
    if sha256(archive) != expected:
        raise ValueError('Pinned Contact4D archive checksum mismatch')
    images, points, valid, contacts, contact_valid, rows = [], [], [], [], [], []
    with tarfile.open(archive) as tar:
        base = '001_session_01/'
        annotations = json.loads(tar.extractfile(base + 'processed_data/finger_contact/annotations.json').read())
        annotations = {int(k): v for k, v in annotations.items()}
        for camera in ('cam01', 'cam05', 'cam09', 'cam13'):
            with np.load(io.BytesIO(tar.extractfile(base + f'processed_data/camera_params/{camera}/rgb.npz').read()), allow_pickle=False) as z:
                ids, matrices, intrinsics = z['frame_ids'], z['world_to_camera'], z['intrinsics']
            lookup = {int(frame): i for i, frame in enumerate(ids)}
            for frame in range(1, 301, 3):
                # Temporal gaps separate monitoring partitions across every camera.
                split = 'train' if frame <= 180 else 'valid' if 211 <= frame <= 240 else 'reserve' if frame >= 271 else None
                if split is None or frame not in annotations:
                    continue
                name = base + f'exo/{camera}/images/{frame:05d}.jpg'
                encoded = tar.extractfile(name).read()
                rgb = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
                pose = read_annotation(tar.extractfile(base + f'processed_data/hand_pose3d/{frame:05d}.npy').read(), 4)
                i = lookup[frame]
                for side, p in pose.items():
                    xyv = project(p, matrices[i], intrinsics[i])
                    result = crop_hand(rgb, xyv[:, :2], xyv[:, 2])
                    if result is None:
                        continue
                    crop, xy, mask, matrix = result
                    keys = [side + '_' + finger for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')]
                    known = [key in annotations[frame] for key in keys]
                    target = [annotations[frame].get(key, False) for key in keys]
                    if any(type(v) is not bool for v in target):
                        raise ValueError('Expected explicit source contact booleans')
                    images.append(crop); points.append(xy); valid.append(mask); contacts.append(target); contact_valid.append(known)
                    rows.append({'source': 'Contact4D', 'frame': frame, 'camera': camera, 'side': side, 'split': split,
                                 'image': name, 'matrix': matrix.tolist(), 'pose_reference': 'post-corrective 3D joints projected with released fisheye calibration'})
    if not images or not any(r['split'] == 'valid' for r in rows):
        raise ValueError('Insufficient paired pose/contact examples')
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images), points=np.stack(points), valid=np.stack(valid),
                        contacts=np.array(contacts, np.float32), contact_valid=np.array(contact_valid, bool))
    (output / 'manifest.json').write_text(json.dumps(rows, indent=2) + '\n')
    (output / 'provenance.json').write_text(json.dumps({'archive_sha256': expected, 'inputs_sha256': sha256(output / 'inputs.npz'),
        'manifest_sha256': sha256(output / 'manifest.json'), 'partitions': {s: sum(r['split'] == s for r in rows) for s in ('train', 'valid', 'reserve')},
        'limits': 'One furniture-assembly sequence/subject; views are correlated. Monitoring split is temporal, not person-independent. Contacts are generic object contact, not guitar presses. Assisted hand fields.'}, indent=2) + '\n')


def prepare_guitar(root, output):
    from chord_geometry import mediapipe_points
    from vision import make_detector
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    images, contacts, rows, excluded = [], [], [], []
    downloads = json.loads((root / 'kaggle_frames_manifest.json').read_text())
    with make_detector() as detector:
        for row in downloads:
            if 'error' in row:
                raise ValueError('Incomplete guitar download')
            path = root / 'kaggle_frames' / row['name']
            if sha256(path) != row['sha256']:
                raise ValueError('Guitar image changed')
            source, frame = map(int, path.stem.split('_'))
            label_path = root / f'kaggle_labels/tablature_dataset/tablature_dataset/tablature_labels/{source}.npy'
            label = np.load(label_path, allow_pickle=False)[frame]
            if label.shape != (4, 3) or not np.isin(label[:, 0], [0, 1, 2]).all():
                raise ValueError('Invalid guitar contact targets')
            if not np.all((label[:, 0] == 0) == ((label[:, 1] == 0) & (label[:, 2] == 0))):
                raise ValueError('Press/cell annotation inconsistency')
            bgr = cv2.imread(str(path)); h, w = bgr.shape[:2]
            field = bgr[int(.4*h):, int(.45*w):, ::-1].copy()
            pose = mediapipe_points(field, detector)
            result = crop_hand(field, pose, np.ones(21)) if pose is not None else None
            if result is None:
                excluded.append({'image': row['name'], 'reason': 'No usable detected fretting-hand field'})
                continue
            image, _, _, matrix = result
            images.append(image); contacts.append(np.r_[0, label[:, 0] > 0])
            rows.append({'source': 'Guitar Transcription Dataset', 'recording': source, 'frame': frame,
                         'image': row['name'], 'image_sha256': row['sha256'], 'split': 'valid' if source in (3, 12, 20) else 'train',
                         'joint_targets_available': False, 'contact_crop': 'MediaPipe-assisted hand field inside fixed right-side guitar ROI',
                         'matrix_in_field': matrix.tolist(), 'label_sha256': sha256(label_path)})
    if not any(r['split'] == 'train' for r in rows) or not any(r['split'] == 'valid' for r in rows):
        raise ValueError('Insufficient guitar contact crops')
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images), points=np.zeros((len(rows), 21, 2), np.float32),
                        valid=np.zeros((len(rows), 21), bool), contacts=np.array(contacts, np.float32),
                        contact_valid=np.tile([False, True, True, True, True], (len(rows), 1)))
    (output / 'manifest.json').write_text(json.dumps(rows, indent=2) + '\n')
    (output / 'provenance.json').write_text(json.dumps({'inputs_sha256': sha256(output / 'inputs.npz'),
        'manifest_sha256': sha256(output / 'manifest.json'), 'partitions': {s: sum(r['split'] == s for r in rows) for s in ('train', 'valid')},
        'excluded': excluded, 'limitations': 'No guitar joint pixel GT. One person/setup in previews; recording-level monitoring is not person-independent. Uses press state only; string/fret fields retained at source, not invented into pixel targets. Zero-only recording 24 excluded as uninformative. One middle frame per five-frame hold.'}, indent=2) + '\n')
