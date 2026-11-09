"""Run the frozen relationship experiment with detected-fret-interval geometry."""
import argparse
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from guifir_grid import RefinedPredictor

spec=importlib.util.spec_from_file_location('guifir_relationship_runner',Path(__file__).resolve().parents[1]/'guifir_geometry_2026_11_09/run.py');experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)
experiment.ROOT=Path(__file__).resolve().parent;experiment.RelationshipPredictor=RefinedPredictor

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['calibrate','score']);a=p.parse_args();experiment.calibrate()if a.command=='calibrate'else experiment.score()
