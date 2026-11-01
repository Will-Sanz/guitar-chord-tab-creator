"""Export the V5 tutorial-only appearance model and demonstrate its transfer limits."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from online_experiment import check_source, extract, evaluate, validate_protocol
from predict import load_model, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    protocol = json.loads((ROOT/'data/online_pilot/protocol_v5.json').read_text())
    if protocol.get('valid_for_evaluation') is False:
        raise ValueError('Protocol is marked invalid for evaluation')
    validate_protocol(protocol['intervals'])
    used = {r['video'] for r in protocol['intervals']}
    hashes = {s['video']:check_source(ROOT/s['video'],s)
              for s in protocol['online_sources']+protocol['local_sources'] if s['video'] in used}
    assert set(hashes) == used
    samples, features, _ = extract(protocol['intervals'])
    result, _ = evaluate(samples, features['tight_edges'])
    reference = json.loads((ROOT/'results/online_pilot_v5/metrics.json').read_text())
    assert result == reference['results']['tight_edges'], 'Benchmark changed; investigate before export'
    train = [i for i,r in enumerate(samples) if r['split']=='train']
    assert len(train)==72 and {samples[i]['creator_group'] for i in train}=={'andy_stocks','tony_valley'}
    args.output.mkdir(parents=True)
    model = args.output/'tutorial_edges.npz'
    np.savez_compressed(model,x=features['tight_edges'][train],
                        y=np.array([samples[i]['chord'] for i in train]),edge_weight=1.,k=3)
    x,y,weight,k = load_model(model)
    assert np.array_equal(x,features['tight_edges'][train]) and len(y)==72 and weight==1. and k==3
    parts=[]
    for chord in ('G','C','D'):
        source = ROOT/f'data/recorded_strums/clips/{chord}_strum3.mp4'
        folder = args.output/chord
        # No smoothing or vote rejection: keep the same classification settings as the benchmark.
        stats = run(source,folder,model,(.45,.10,.83,.73),window=1,min_vote=0.)
        part=args.output/f'{chord}_annotated.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n',
            '-i',str(folder/'annotated.mp4'),'-i',str(source),'-map','0:v:0','-map','1:a:0',
            '-c:v','libx264','-crf','20','-preset','fast','-pix_fmt','yuv420p',
            '-c:a','aac','-af','apad','-shortest','-movflags','+faststart',str(part)],check=True)
        # Keep the per-frame outputs; H.264 supersedes the intermediate silent video.
        (folder/'annotated.mp4').unlink()
        parts.append(part)
        with (folder/'predictions.csv').open() as stream:
            assert len(list(csv.DictReader(stream)))==stats['frames']
    listing=args.output/'concat.txt'
    listing.write_text(''.join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','concat','-safe','0',
                    '-i',str(listing),'-c','copy','-movflags','+faststart',str(args.output/'tutorial_transfer_demo.mp4')],check=True)
    listing.unlink()
    (args.output/'model_card.json').write_text(json.dumps({
        'protocol':'data/online_pilot/protocol_v5.json','source_sha256':hashes,
        'training_rows':[samples[i] for i in train], 'benchmark':result,
        'feature':'512D normalized intensity + Canny density, tight ROI, edge_weight1, 3NN',
        'demo':'Edited G/C/D third-strum clips. Full-frame-rate runtime illustration, not an additional accuracy estimate or a continuous progression.',
        'limitations':'Development benchmark only; G fails. Manual ROI, standard tuning/no capo, closed vocabulary, no calibrated confidence. Tutorial videos excluded from demo.',
        'default_model_replaced':False},indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
