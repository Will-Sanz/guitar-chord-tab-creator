import csv
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import experiment
from core import CHORDS, appearance_features
from predict import crop_roi, load_model, run
from prepare_clips import validate_rows

class PipelineTests(unittest.TestCase):
    def test_roi_boundaries(self):
        frame=np.zeros((20,30,3),np.uint8)
        crop,box=crop_roi(frame,(0,.5,1,1))
        self.assertEqual(crop.shape,(10,30,3));self.assertEqual(box,(0,10,30,20))
        for roi in [(0,0,0,1),(-.1,0,1,1),(0,0,1,2),(0,0,float('nan'),1)]:
            with self.assertRaises(ValueError):crop_roi(frame,roi)
    def test_appearance_is_finite_on_blank(self):
        gray,edges,_=appearance_features(np.zeros((10,10,3),np.uint8))
        self.assertTrue(np.isfinite(gray).all());self.assertEqual(edges.sum(),0)
    def test_model_rejects_wrong_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.npz';np.savez(p,x=np.ones((5,3)),y=np.array(CHORDS),edge_weight=1,k=3)
            with self.assertRaises(ValueError):load_model(p)
    def test_model_supports_declared_subset_and_rejects_unknown_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'pilot.npz'
            np.savez(p,x=np.ones((3,512)),y=np.array(['G','C','D']),edge_weight=1,k=3)
            self.assertEqual(load_model(p)[1].tolist(),['G','C','D'])
            for labels in (['G','C','H'],['G','G','G'],[['G'],['C'],['D']]):
                np.savez(p,x=np.ones((3,512)),y=np.array(labels),edge_weight=1,k=3)
                with self.assertRaises(ValueError):load_model(p)
    def test_online_demo_rejects_invalid_protocol_before_writing(self):
        from scripts.build_online_demo import main
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'demo'
            with patch.object(sys,'argv',['build_online_demo','--output',str(output)]), \
                 patch.object(Path,'read_text',return_value='{"valid_for_evaluation":false}'):
                with self.assertRaisesRegex(ValueError,'invalid for evaluation'):main()
            self.assertFalse(output.exists())
    def test_duplicate_video_split_rejected(self):
        with self.assertRaises(ValueError):validate_rows([])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.mp4';p.write_bytes(b'fixture')
            rows=[{'video':str(p),'chord':'C','split':s,'start':'0','end':'1'} for s in ('train','test')]
            with self.assertRaises(ValueError):validate_rows(rows)
            q=Path(tmp)/'copy.mp4';q.write_bytes(p.read_bytes());rows[1]['video']=str(q)
            with self.assertRaises(ValueError):validate_rows(rows)
    def test_exact_pixel_leakage_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=np.zeros((10,10,3),np.uint8)
            cv2.imwrite(str(root/'a.png'),image);cv2.imwrite(str(root/'b.png'),image)
            rows=[{'path':'a.png','split':'train'},{'path':'b.png','split':'test'}]
            with patch.object(experiment,'ROOT',root):kept,removed=experiment.remove_overlap(rows)
            self.assertEqual([r['split'] for r in kept],['test']);self.assertEqual(removed,['a.png'])
    def test_video_roundtrip_frame_count_unknown_and_outputs(self):
        # Synthetic fixture checks I/O and rejection only, never recognition accuracy.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'blank.avi'
            out=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,64))
            self.assertTrue(out.isOpened())
            for _ in range(6):out.write(np.zeros((64,64,3),np.uint8))
            out.release()
            model=root/'model.npz'
            np.savez(model,x=np.zeros((3,512),np.float32),y=np.array(['G','C','D']),edge_weight=1.,k=3)
            stats=run(video,root/'out',model,(0,0,1,1))
            self.assertEqual(stats['frames'],6);self.assertEqual(stats['accepted_frames'],0)
            self.assertEqual(stats['supported_chords'],['G','C','D'])
            with (root/'out/predictions.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),6);self.assertEqual({r['smoothed_chord'] for r in rows},{'unknown'})
            times=[float(r['seconds']) for r in rows];self.assertTrue(all(b>a for a,b in zip(times,times[1:])))
            self.assertEqual(json.loads((root/'out/timeline.json').read_text())[0]['chord'],'unknown')
            cap=cv2.VideoCapture(str(root/'out/annotated.mp4'));self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),6);cap.release()
            with self.assertRaises(FileExistsError):run(video,root/'out',model,(0,0,1,1))

    def test_flat_colored_frames_rejected_but_spatial_structure_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model.npz'
            np.savez(model,x=np.zeros((3,512),np.float32),y=np.array(['G','C','D']),edge_weight=1.,k=3)
            for name,structured in [('flat_red',False),('structured',True)]:
                frame=np.full((64,64,3),(0,0,255),np.uint8)
                if structured:frame[:,32:]=(255,255,255)
                video=root/f'{name}.avi'
                writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,64))
                self.assertTrue(writer.isOpened())
                for _ in range(3):writer.write(frame)
                writer.release()
                stats=run(video,root/name,model,(0,0,1,1),window=1,min_vote=0.)
                self.assertEqual(stats['accepted_frames'],3 if structured else 0)
                with (root/name/'predictions.csv').open() as stream:rows=list(csv.DictReader(stream))
                self.assertEqual({r['raw_chord'] for r in rows},{'G'} if structured else {'unknown'})

    def test_recordings_to_model_to_video_cli(self):
        # End-to-end plumbing fixture; its synthetic scores are not research results.
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[];rng=np.random.default_rng(42)
            for split in ('train','valid','test'):
                for chord in CHORDS:
                    video=root/f'{split}_{chord}.avi'
                    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,64))
                    self.assertTrue(writer.isOpened())
                    frame=rng.integers(0,256,(64,64,3),dtype=np.uint8)
                    for _ in range(10):writer.write(frame)
                    writer.release()
                    rows.append(dict(video=str(video),chord=chord,split=split,start=0,end=.9))
            with (root/'clips.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
            def command(*args):
                result=subprocess.run([sys.executable,*map(str,args)],cwd=repo,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
            command('prepare_clips.py',root/'clips.csv','--roi',0,0,1,1,'--output',root/'frames')
            self.assertEqual(len(json.loads((root/'frames/manifest.json').read_text())),30)
            command('appearance_experiment.py','--manifest',root/'frames/manifest.json',
                    '--results',root/'metrics','--model',root/'model.npz')
            model=load_model(root/'model.npz')
            command('predict.py',rows[-1]['video'],'--model',root/'model.npz',
                    '--roi',0,0,1,1,'--output',root/'prediction')
            self.assertEqual(json.loads((root/'prediction/summary.json').read_text())['frames'],10)

if __name__=='__main__':unittest.main()
