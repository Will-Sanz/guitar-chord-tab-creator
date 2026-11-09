"""Reuse the expanded protocol with the predeclared fixed-field fallback."""
import argparse
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from joint_contact_field import FieldPredictor

spec=importlib.util.spec_from_file_location('expanded_contact_runner',Path(__file__).resolve().parents[1]/'joint_contact_expanded_2026_11_09/run.py')
experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)
experiment.ROOT=Path(__file__).resolve().parent;experiment.Predictor=FieldPredictor

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['calibrate','score']);a=p.parse_args()
    experiment.calibrate()if a.command=='calibrate'else experiment.score()
