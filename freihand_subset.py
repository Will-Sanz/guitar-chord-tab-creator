"""Read a bounded subset of the official ZIP using verified HTTP byte ranges."""
import io
import json
from pathlib import Path
import zipfile
import hashlib
import requests
import numpy as np
from PIL import Image
from finger_fret_pose import letterbox
from chord_geometry import transform_points
from supervised_model import sha256
from train_basic_chords import save
from nine_joint_specialists import ROOT

URL='https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip'
WORK=Path('scratch/freihand_subset_20261112')
OUT=ROOT/'freihand_pretrain_2026_11_12'


class RangeFile(io.RawIOBase):
    def __init__(self,url,size,session=None,block_size=1024*1024,max_bytes=160*1024*1024):
        self.url=url; self.size=size; self.pos=0; self.session=session or requests.Session()
        self.block_size=block_size; self.max_bytes=max_bytes; self.downloaded=0; self.cache={}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset if whence==2 else -1
        if position<0: raise ValueError('Invalid ZIP seek')
        self.pos=position; return position

    def read(self,size=-1):
        end=min(self.size,self.pos+size if size>=0 else self.size); chunks=[]
        while self.pos<end:
            block=self.pos//self.block_size; start=block*self.block_size; stop=min(start+self.block_size,self.size)
            if block not in self.cache:
                if self.downloaded+stop-start>self.max_bytes: raise ValueError('Subset download byte budget exceeded')
                r=self.session.get(self.url,headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'},timeout=30,stream=True)
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{stop-1}/{self.size}':
                    r.close()
                    raise ValueError('Server did not honor requested archive range')
                content=r.raw.read(stop-start+1); r.close()
                if len(content)!=stop-start: raise ValueError('Truncated archive range')
                self.cache[block]=content; self.downloaded+=len(content)
            count=min(end,stop)-self.pos; chunks.append(self.cache[block][self.pos-start:self.pos-start+count]); self.pos+=count
        return b''.join(chunks)


def project(xyz,k):
    xyz=np.asarray(xyz,float); k=np.asarray(k,float)
    if xyz.shape!=(21,3) or k.shape!=(3,3) or not np.isfinite(xyz).all() or not np.isfinite(k).all() or np.any(xyz[:,2]<=0):
        raise ValueError('Invalid FreiHAND projection inputs')
    uv=xyz@k.T
    return uv[:,:2]/uv[:,2:]


def prepare():
    WORK.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    if (OUT/'inputs.json').exists(): raise FileExistsError('Preserve first subset')
    remote=RangeFile(URL,3881833583,max_bytes=96*1024*1024); images=[]; points=[]; masks=[]; rows=[]
    with zipfile.ZipFile(remote) as archive:
        names=archive.namelist()
        def locate(suffix):
            found=[name for name in names if name==suffix or name.endswith('/'+suffix)]
            if len(found)!=1: raise ValueError('Missing or ambiguous archive member: '+suffix)
            if archive.getinfo(found[0]).file_size>100*1024*1024: raise ValueError('Unexpectedly large annotation member')
            return found[0]
        xyz_bytes=archive.read(locate('training_xyz.json')); k_bytes=archive.read(locate('training_K.json'))
        xyz=json.loads(xyz_bytes); intrinsics=json.loads(k_bytes)
        assert len(xyz)==len(intrinsics)==32560
        members=[name for name in names if '/training/rgb/' in '/'+name and name.endswith('.jpg') and 3*32560<=int(Path(name).stem)<4*32560]
        members.sort(key=lambda name:archive.getinfo(name).header_offset)
        assert len(members)==32560
        slots=np.concatenate([np.arange(start,start+64) for start in np.linspace(0,len(members)-64,8,dtype=int)])
        assert len(set(slots))==512
        for slot in slots:
            member=members[slot]; index=int(Path(member).stem)-3*32560
            encoded=archive.read(member); rgb=np.asarray(Image.open(io.BytesIO(encoded)).convert('RGB'))
            assert rgb.shape==(224,224,3)
            image,matrix=letterbox(rgb); uv=project(xyz[index],intrinsics[index]); q=transform_points(uv[[8,12,16,20]],matrix)
            p=np.zeros((11,20,2),np.float32); valid=np.zeros((11,20),bool); p[:4,0]=q
            valid[:4,0]=((q>=0)&(q<128)).all(1)
            images.append(image); points.append(p); masks.append(valid)
            rows.append({'training_id':int(index),'variant':'auto','archive_member':member,'jpeg_sha256':hashlib.sha256(encoded).hexdigest(),
                         'visible_status':'Unknown; mask means projected in-frame, not measured visibility or contact'})
            if len(rows)%128==0: print('prepared',len(rows),'fields; downloaded MiB',round(remote.downloaded/1024**2,1),flush=True)
    np.savez_compressed(WORK/'inputs.npz',images=np.stack(images),points=np.stack(points),valid=np.stack(masks))
    save(WORK/'rows.json',rows)
    save(OUT/'inputs.json',{'url':URL,'archive_size':remote.size,'range_bytes_downloaded':remote.downloaded,'download_cap_bytes':remote.max_bytes,
        'unique_training_samples':512,'selection':'Eight fixed windows of64 across archive-offset-sorted auto-variant members;512 distinct training IDs, no official evaluation data',
        'prior_attempt':'Original ID-spaced subset hit160MiB retrieval cap because archive storage order is scattered. No dataset/checkpoint saved; retry96MiB, cumulative upper bound256MiB.',
        'mapping':'Project with official K; index/middle/ring/little tips at8/12/16/20. No fret/string labels, no availability/visibility supervision.',
        'license':'Official research-only, noncommercial, cite Zimmermann et al. ICCV2019. Raw data/weights local.',
        'xyz_json_sha256':hashlib.sha256(xyz_bytes).hexdigest(),'K_json_sha256':hashlib.sha256(k_bytes).hexdigest(),
        'inputs_sha256':sha256(WORK/'inputs.npz'),'rows_sha256':sha256(WORK/'rows.json'),'code_sha256':sha256(__file__),
        'limits':'Eight windows are not verified distinct performers; no guitar/press-contact labels. Projected anatomical tips differ from Albert marker convention.'})
    print('Subset complete;',round(remote.downloaded/1024**2,1),'MiB downloaded',flush=True)


if __name__=='__main__': prepare()
