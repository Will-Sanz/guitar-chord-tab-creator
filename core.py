"""Small, testable visual features and classification; no pretrained chord model."""
from collections import Counter, deque
import cv2
import numpy as np

CHORDS = ('G', 'C', 'D', 'Em', 'Am')
FINGERINGS = {'G':'320003', 'C':'x32010', 'D':'xx0232', 'Em':'022000', 'Am':'x02210'}
UNKNOWN = 'unknown'


def normalize_landmarks(points):
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError('Expected 21 finite xyz landmarks')
    p = p - p[0]
    scale = np.linalg.norm(p[9])
    if scale < 1e-6:
        raise ValueError('Degenerate palm size')
    p /= scale
    flat = p.reshape(-1)
    return flat / max(float(np.linalg.norm(flat)), 1e-6)


def edge_features(bgr, points):
    """Canny (blur, gradients, NMS, hysteresis), then spatial edge density."""
    h, w = bgr.shape[:2]
    xy = np.asarray(points)[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    padding = np.maximum((hi-lo)*0.15, 0.02)
    x0,y0 = np.floor((lo-padding)*[w,h]).astype(int)
    x1,y1 = np.ceil((hi+padding)*[w,h]).astype(int)
    crop = bgr[max(0,y0):min(h,y1), max(0,x0):min(w,x1)]
    if crop.size == 0:
        raise ValueError('Hand crop lies outside frame')
    gray = cv2.cvtColor(cv2.resize(crop, (64,64)), cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 1.0)
    edges = cv2.Canny(blur, 50, 100, L2gradient=True)
    cells = edges.reshape(8,8,8,8).mean(axis=(1,3)).reshape(-1).astype(np.float32)
    return cells / max(float(np.linalg.norm(cells)), 1e-6), edges


def knn(train_x, train_y, query, k=3):
    x, q = np.asarray(train_x), np.asarray(query)
    y = np.asarray(train_y)
    if x.ndim != 2 or q.shape != (x.shape[1],) or len(x) != len(y) or not len(x):
        raise ValueError('Invalid training data or query dimensions')
    if k < 1 or not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError('k must be positive and features must be finite')
    distances = np.linalg.norm(x-q, axis=1)
    ids = np.argsort(distances, kind='stable')[:min(k,len(x))]
    counts = Counter(y[ids].tolist())
    # Resolve equal vote counts in favor of the closest supporting example.
    label = max(y[ids].tolist(), key=lambda c: counts[c])
    return str(label), counts[label]/len(ids), float(distances[ids[0]])


class VoteFilter:
    """Causal filter; missing evidence clears history rather than inventing a chord."""
    def __init__(self, window=5):
        if window < 1:
            raise ValueError('window must be positive')
        self.history = deque(maxlen=window)

    def update(self, label):
        if label == UNKNOWN:
            self.history.clear()
            return UNKNOWN
        self.history.append(label)
        counts = Counter(self.history)
        return max(reversed(self.history), key=lambda c: counts[c])


def metrics(truth, predicted, labels=CHORDS):
    if len(truth) != len(predicted) or not len(truth):
        raise ValueError('Expected matching nonempty label sequences')
    columns = list(labels) + [UNKNOWN]
    matrix = np.zeros((len(labels),len(columns)), dtype=int)
    for actual, pred in zip(truth,predicted):
        if actual not in labels or pred not in columns:
            raise ValueError('Unexpected class label')
        matrix[list(labels).index(actual), columns.index(pred)] += 1
    f1 = []
    for i in range(len(labels)):
        tp = int(matrix[i,i]); denom = int(matrix[i,:].sum()+matrix[:,i].sum())
        f1.append(2*tp/denom if denom else 0.0)
    return {'n':len(truth), 'accuracy':float(np.trace(matrix)/len(truth)),
            'macro_f1':float(np.mean(f1)), 'labels':list(labels),
            'prediction_columns':columns, 'confusion_matrix':matrix.tolist(),
            'per_class_f1':dict(zip(labels,f1))}


def reference_tab(label):
    if label not in FINGERINGS:
        return ''
    return '\n'.join(f'{s}|--{f}--' for s,f in zip(('e','B','G','D','A','E'), FINGERINGS[label][::-1]))


def appearance_features(bgr):
    """Direct image descriptor: normalized intensity and a Canny edge-density grid.

    shortcut: fixed framing, not viewpoint-invariant; replace with calibrated fretboard
    rectification when a multi-take dataset with geometric annotations is available.
    """
    if bgr is None or bgr.ndim!=3 or bgr.shape[2]!=3 or not bgr.size:
        raise ValueError('Expected a nonempty BGR image')
    gray=cv2.cvtColor(cv2.resize(bgr,(128,128)),cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),1.0)
    edge=cv2.Canny(blur,50,100,L2gradient=True)
    intensity=cv2.resize(blur,(16,16),interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    intensity-=intensity.mean();intensity/=max(float(np.linalg.norm(intensity)),1e-6)
    density=edge.reshape(16,8,16,8).mean(axis=(1,3)).astype(np.float32).reshape(-1)
    density/=max(float(np.linalg.norm(density)),1e-6)
    return intensity,density,edge
