import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import experiment


class CacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.image=self.root/'frame.png'
        cv2.imwrite(str(self.image),np.zeros((12,12,3),np.uint8))
        self.model=self.root/'hand_landmarker.task'
        self.model.write_bytes(b'hand model version one')
        for name in ('core.py','vision.py'):
            (self.root/name).write_text('feature version one\n')
        self.rows=[{'path':'frame.png','chord':'C','split':'train','take':0}]
        for target,name,value in ((experiment,'ROOT',self.root),(experiment.vision,'MODEL',self.model)):
            patcher=patch.object(target,name,value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_image_content_change_invalidates_cache_without_manifest_hash(self):
        before=experiment.cache_key(self.rows)
        cv2.imwrite(str(self.image),np.full((12,12,3),255,np.uint8))
        self.assertNotEqual(before,experiment.cache_key(self.rows))

    def test_hand_model_content_change_invalidates_cache(self):
        before=experiment.cache_key(self.rows)
        self.model.write_bytes(b'hand model version two')
        self.assertNotEqual(before,experiment.cache_key(self.rows))

    def test_each_feature_source_change_invalidates_cache(self):
        for name in ('core.py','vision.py'):
            with self.subTest(source=name):
                before=experiment.cache_key(self.rows)
                (self.root/name).write_text('feature version two\n')
                self.assertNotEqual(before,experiment.cache_key(self.rows))

    def test_row_metadata_is_canonical_and_still_part_of_identity(self):
        before=experiment.cache_key(self.rows)
        reordered=[dict(reversed(list(self.rows[0].items())))]
        self.assertEqual(before,experiment.cache_key(reordered))
        changed=[{**self.rows[0],'chord':'G'}]
        self.assertNotEqual(before,experiment.cache_key(changed))

    def test_changed_inputs_require_refresh_before_extraction_or_writes(self):
        (self.root/'data').mkdir()
        (self.root/'results').mkdir()
        (self.root/'data/image_manifest.json').write_text(json.dumps(self.rows))
        cache=self.root/'results/image_features.npz'
        for source in (self.image,self.model,self.root/'core.py',self.root/'vision.py'):
            with self.subTest(source=source.name):
                np.savez(cache,key=experiment.cache_key(self.rows),landmarks=np.zeros((1,63)),edges=np.zeros((1,64)),seconds=0.)
                before=cache.read_bytes()
                source.write_bytes(source.read_bytes()+b'\nchanged input')
                with patch.object(sys,'argv',['experiment.py']),patch.object(experiment,'make_detector') as detector:
                    with self.assertRaisesRegex(ValueError,'--refresh'):
                        experiment.main()
                detector.assert_not_called()
                self.assertEqual(before,cache.read_bytes())
                self.assertFalse((self.root/'models').exists())

    def test_legacy_cache_requires_refresh_before_extraction_or_writes(self):
        (self.root/'data').mkdir()
        (self.root/'results').mkdir()
        (self.root/'data/image_manifest.json').write_text(json.dumps(self.rows))
        legacy=hashlib.sha256(json.dumps(self.rows,sort_keys=True).encode()).hexdigest()
        cache=self.root/'results/image_features.npz'
        np.savez(cache,key=legacy,landmarks=np.zeros((1,63)),edges=np.zeros((1,64)),seconds=0.)
        before=cache.read_bytes()
        with patch.object(sys,'argv',['experiment.py']),patch.object(experiment,'make_detector') as detector:
            with self.assertRaisesRegex(ValueError,'--refresh'):
                experiment.main()
        detector.assert_not_called()
        self.assertEqual(before,cache.read_bytes())
        self.assertFalse((self.root/'models').exists())


if __name__=='__main__':unittest.main()
