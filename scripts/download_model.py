"""Download Google's versioned MediaPipe Hand Landmarker asset."""
from pathlib import Path
import hashlib
import urllib.request

URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
DEST = Path(__file__).resolve().parents[1]/'models/hand_landmarker.task'

def main():
    DEST.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL,timeout=60) as response:
        blob=response.read()
    if hashlib.sha256(blob).hexdigest()!='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1':
        raise ValueError('Model checksum does not match the tested version')
    temp=DEST.with_suffix('.download')
    temp.write_bytes(blob)
    temp.replace(DEST)
    print(f'{DEST.name}: {len(blob)} bytes; sha256={hashlib.sha256(blob).hexdigest()}')

if __name__=='__main__':
    main()
