"""Extract the bounded guitar sample from the official version1 download."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import zipfile


def prepare(archive,output):
    output=Path(output)
    if (output/'kaggle_frames_manifest.json').exists():raise FileExistsError('Retain the original sample')
    records=[]
    with zipfile.ZipFile(archive)as z:
        for member in z.infolist():
            name=PurePosixPath(member.filename)
            if name.is_absolute()or '..'in name.parts or '\\'in member.filename or ':'in member.filename:raise ValueError('Unsafe dataset path')
            label='tablature_labels'in name.parts and name.suffix=='.npy'
            frame=False
            if 'tablature_frames'in name.parts and name.suffix=='.png':
                source,index=map(int,name.stem.split('_'));frame=source<24 and index%5==2
            if not label and not frame and name.name!='timestamps.csv':continue
            if member.file_size>10_000_000:raise ValueError('Unexpected sample size')
            data=z.read(member)
            path=output/('kaggle_frames'if frame else 'kaggle_labels')/(name.name if frame else name)
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            if frame:records.append({'name':name.name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    if len(records)!=388:raise ValueError('Release differs from the audited388-frame sample')
    (output/'kaggle_frames_manifest.json').write_text(json.dumps(sorted(records,key=lambda r:r['name']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');p.add_argument('output');a=p.parse_args();prepare(a.archive,a.output)
