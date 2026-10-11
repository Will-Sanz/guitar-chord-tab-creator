import unittest
import numpy as np
from audio_check import STRINGS, check_tuning, chord_evidence

class AudioTests(unittest.TestCase):
    def tone(self,hz,duration=1.0):
        t=np.arange(int(22050*duration))/22050
        # Harmonics mimic a pitched string; this is a synthetic correctness test.
        return sum(.2/n*np.sin(2*np.pi*hz*n*t) for n in (1,2,3))
    def test_tuner_in_tune(self):
        result=check_tuning(self.tone(110),22050,'A2')
        self.assertEqual(result['status'],'in_tune');self.assertLess(abs(result['cents']),5)
    def test_tuner_flat_and_sharp(self):
        for cents,label in [(-25,'flat'),(25,'sharp')]:
            with self.subTest(cents=cents):
                r=check_tuning(self.tone(110*2**(cents/1200)),22050,'A2')
                self.assertEqual(r['status'],label);self.assertLess(abs(r['cents']-cents),7)
    def test_tuner_all_six_strings(self):
        for string,hz in STRINGS.items():
            with self.subTest(string=string):
                r=check_tuning(self.tone(hz),22050,string)
                self.assertEqual(r['status'],'in_tune')
    def test_tuner_silence_and_short_audio(self):
        self.assertEqual(check_tuning(np.zeros(22050),22050,'E2')['status'],'insufficient_signal')
        self.assertEqual(check_tuning(np.ones(10),22050,'E2')['status'],'insufficient_signal')
    def test_c_major_audio_evidence(self):
        audio=self.tone(261.6256,2)+self.tone(329.6276,2)+self.tone(391.9954,2)
        rows=chord_evidence(audio,22050)
        self.assertEqual(len(rows),2);self.assertEqual(rows[0]['best_candidate'],'C')
    def test_audio_silence_unknown(self):
        self.assertEqual(chord_evidence(np.zeros(22050),22050)[0]['estimate'],'unknown')

if __name__=='__main__':unittest.main()

class ReferenceAudioTests(unittest.TestCase):
    def test_published_standard_tuning_reference(self):
        from pathlib import Path
        import librosa
        source=Path(__file__).resolve().parents[1]/'data/audio/standard_stimmung.ogg'
        y,sr=librosa.load(source,sr=22050)
        for string,start in zip(STRINGS,[.3,2.3,4.3,6.3,8.3,10.3]):
            with self.subTest(string=string):
                r=check_tuning(y[int(start*sr):int((start+1)*sr)],sr,string)
                self.assertEqual(r['status'],'in_tune')
