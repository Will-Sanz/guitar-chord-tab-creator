"""Frozen public hand joints and explicit, uncalibrated finger/board relationships."""
from pathlib import Path
import cv2
import numpy as np
from chord_geometry import finger_features,transform_points

ASSETS=Path('scratch/guifir_model_20261109/assets')
FEATURE_SIZE=281


def hand_transform(box):
    box=np.asarray(box,float)
    if box.shape!=(4,)or not np.isfinite(box).all()or np.any(box[2:]<=box[:2]):raise ValueError('Invalid hand box')
    center=(box[:2]+box[2:])/2;side=float(np.max(box[2:]-box[:2])*1.25)
    return np.array([[256/side,0,128-center[0]*256/side],[0,256/side,128-center[1]*256/side]],np.float32)


def decode_joints(x,y,matrix):
    if x.shape!=(1,21,512)or y.shape!=x.shape or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('Unexpected Hand5 SimCC outputs')
    xy=np.c_[x[0].argmax(1),y[0].argmax(1)].astype(np.float32)/2
    score=np.minimum(x[0].max(1),y[0].max(1)).clip(0,1)
    return np.c_[transform_points(xy,cv2.invertAffineTransform(matrix)),score].astype(np.float32)


class JointEstimator:
    def __init__(self,assets=ASSETS):
        import onnxruntime as ort
        assets=Path(assets)
        self.hand=cv2.dnn.readNetFromONNX(str(assets/'hand5.onnx'))
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.detector=ort.InferenceSession(str(assets/'detector.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.last_reason=None

    def detect(self,rgb):
        h,w=rgb.shape[:2];scale=320/max(h,w);nw,nh=round(w*scale),round(h*scale)
        field=np.full((320,320,3),114,np.uint8);field[:nh,:nw]=cv2.resize(rgb[...,::-1],(nw,nh))
        field=(field.astype(np.float32)-[103.53,116.28,123.675])/[57.375,57.12,58.395]
        out=self.detector.run(None,{self.detector.get_inputs()[0].name:field.transpose(2,0,1)[None].astype(np.float32)})
        det=next(x for x in out if x.ndim==3 and x.shape[-1]==5)[0]
        det=det[det[:,4]>=.3].copy()
        if not len(det):return None
        det[:,:4]/=scale;det[:,[0,2]]=det[:,[0,2]].clip(0,w);det[:,[1,3]]=det[:,[1,3]].clip(0,h)
        areas=np.prod(np.maximum(det[:,2:4]-det[:,:2],0),axis=1)
        if areas.max()<16:return None
        # The input field is already centered on the fretting hand; wide-scene identity is unverified.
        return det[int(np.argmax(areas*det[:,4])),:4]

    def predict(self,rgb,box=None):
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or not rgb.size:raise ValueError('Expected uint8 RGB field')
        if box is None:box=self.detect(rgb)
        if box is None:self.last_reason='no_hand';return None
        matrix=hand_transform(box);field=cv2.warpAffine(rgb,matrix,(256,256))
        field=(field.astype(np.float32)-[123.675,116.28,103.53])/[58.395,57.12,57.375]
        self.hand.setInput(field.transpose(2,0,1)[None].astype(np.float32));out=self.hand.forward(self.hand.getUnconnectedOutLayersNames())
        names=self.hand.getUnconnectedOutLayersNames();values=dict(zip(names,out))
        points=decode_joints(values['simcc_x'],values['simcc_y'],matrix)
        if np.linalg.norm(points[9,:2]-points[0,:2])<3 or np.mean(points[[0,5,9,13,17],2])<.15:
            self.last_reason='degenerate_or_low_score_pose';return None
        self.last_reason=None;return points


def board_relationships(rgb,points):
    """Relative visible grid evidence; no absolute nut/fret or physical-contact claim."""
    p=np.asarray(points,np.float32)
    if p.shape!=(21,3)or not np.isfinite(p).all():raise ValueError('Expected 21 xy/score joints')
    h,w=rgb.shape[:2];scale=min(1.,512/max(h,w));small=cv2.resize(rgb,(max(2,round(w*scale)),max(2,round(h*scale))))
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY);segments=cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:return np.zeros(FEATURE_SIZE,np.float32),False,{'reason':'no_board_lines'}
    segments=segments.reshape(-1,2,2)/scale;delta=segments[:,1]-segments[:,0];length=np.linalg.norm(delta,axis=1);angles=np.arctan2(delta[:,1],delta[:,0])%np.pi
    # Fret/string crossings split LSD segments; aggregate aligned short pieces before fitting the board axis.
    keep=length>=max(5,max(h,w)*.015)
    if keep.sum()<2:return np.zeros(FEATURE_SIZE,np.float32),False,{'reason':'too_few_long_lines'}
    a=angles[keep];weight=length[keep];distance=np.abs((a[:,None]-a[None,:]+np.pi/2)%np.pi-np.pi/2);support=distance<np.deg2rad(12);group=support[int(np.argmax(support@weight))]
    direction=np.angle(np.sum(weight[group]*np.exp(2j*a[group])))/2;u=np.array([np.cos(direction),np.sin(direction)])
    if u[0]<0:u=-u
    v=np.array([-u[1],u[0]]);parallel=np.abs((angles-direction+np.pi/2)%np.pi-np.pi/2)<np.deg2rad(12)
    parallel&=keep
    if parallel.sum()<2:return np.zeros(FEATURE_SIZE,np.float32),False,{'reason':'no_supported_axis'}
    ends=segments[parallel].reshape(-1,2);tx=ends@u;ty=ends@v;x0,x1=np.quantile(tx,[.05,.95]);y0,y1=np.quantile(ty,[.1,.9]);width=y1-y0
    if width<3 or x1-x0<12:return np.zeros(FEATURE_SIZE,np.float32),False,{'reason':'degenerate_board_span'}
    mid=segments.mean(1);mx=mid@u;my=mid@v
    perpendicular=(np.abs((angles-direction)%np.pi-np.pi/2)<np.deg2rad(15))&(length>=width*.5)&(my>=y0-width*.3)&(my<=y1+width*.3)&(mx>=x0)&(mx<=x1)
    wires=[]
    for x in sorted(mx[perpendicular]):
        if not wires or x-wires[-1]>=3:wires.append(float(x))
    gaps=np.diff(wires);gap=float(np.median(gaps))if len(gaps)else (x1-x0)/12
    if gap<3:gap=(x1-x0)/12
    xy=np.c_[(p[:,:2]@u-x0)/gap,(p[:,:2]@v-y0)/width*5]
    tips=xy[[4,8,12,16,20]];dist=tips[:,1,None]-np.arange(6)[None]
    cells=np.array([(f+.5,s)for s in range(6)for f in range(20)])
    d=((xy[[8,12,16,20],None]-cells[None])/[.6,.7])**2
    occupancy=(np.exp(-d.sum(2)/2)*p[[8,12,16,20],2,None]).max(0)
    stats=np.array([u[0],u[1],width/max(h,w),gap/max(h,w),min(len(wires),20)/20,parallel.sum()/max(len(segments),1)])
    features=np.r_[finger_features(p[:,:2]),xy.ravel().clip(-12,30),p[:,2],dist.ravel().clip(-12,12),occupancy,stats].astype(np.float32)
    assert features.shape==(FEATURE_SIZE,)and np.isfinite(features).all()
    return features,True,{'axis':u.tolist(),'origin':[float(x0),float(y0)],'width':float(width),'gap':gap,'wires':wires,'hand_points':p.tolist(),'contact_verified':False,'absolute_frets_verified':False,'reason':None}


class GeometryEncoder:
    def __init__(self,assets=ASSETS):self.joints=JointEstimator(assets)

    def encode(self,rgb):
        points=self.joints.predict(rgb)
        if points is None:return np.zeros(FEATURE_SIZE,np.float32),False,{'reason':self.joints.last_reason}
        values,available,details=board_relationships(rgb,points);details['hand_points']=points.tolist()
        return values,available,details
