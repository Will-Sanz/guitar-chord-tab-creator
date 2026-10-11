import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from scripts.export_strums import export,probe,digest

ROOT=Path(__file__).resolve().parents[1]

class RecordingTests(unittest.TestCase):
    def test_export_preserves_audio_timing_source_and_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'C.MOV'
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i','color=c=blue:s=64x64:r=30:d=1',
                '-f','lavfi','-i','sine=frequency=220:duration=1','-c:v','libx264','-c:a','aac','-shortest',str(source)],check=True)
            before=digest(source)
            segments=root/'segments.csv';segments.write_text('source_video,chord,strum,start_seconds,end_seconds\nC.MOV,C,1,0.1,0.7\n')
            rows=export(root,segments,root/'out')
            self.assertEqual(digest(source),before)
            self.assertEqual(rows[0]['source_sha256'],before)
            self.assertFalse(rows[0]['independent_take'])
            self.assertAlmostEqual(rows[0]['duration_seconds'],.6,delta=.1)
            self.assertEqual(rows[0]['source_group'],'C')
            with self.assertRaises(FileExistsError):export(root,segments,root/'out')
    def test_export_rejects_parent_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);segments=root/'segments.csv'
            segments.write_text('source_video,chord,strum,start_seconds,end_seconds\n../C.MOV,C,1,0,1\n')
            with self.assertRaises(ValueError):export(root,segments,root/'out')
            self.assertFalse((root/'out').exists())
    def test_recorded_intervals_do_not_overlap_and_retain_parent_groups(self):
        rows=json.loads((ROOT/'data/recorded_strums/clips/manifest.json').read_text())
        self.assertEqual(len(rows),15)
        for chord in ('G','C','D','Em','Am'):
            clips=sorted((r for r in rows if r['chord']==chord),key=lambda r:r['start_seconds'])
            self.assertEqual([r['strum'] for r in clips],['1','2','3'])
            self.assertEqual(len({r['source_sha256'] for r in clips}),1)
            self.assertTrue(all(b['start_seconds']>=a['end_seconds'] for a,b in zip(clips,clips[1:])))
            self.assertTrue(all(r['independent_take'] is False for r in clips))

if __name__=='__main__':unittest.main()
