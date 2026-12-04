"""Compare this held-out cohort with the retained historical and newly expanded image pools."""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("scratch/five_confirmation_backup")


def audit(expanded, extra):
    old = HERE.parent / "five_confirmation_more_2026_12_04" / "overlap_audit.py"
    module = importlib.util.spec_from_file_location("previous_confirmation_overlap", old)
    previous = importlib.util.module_from_spec(module)
    module.loader.exec_module(previous)
    retained = previous.previous_inputs

    def references():
        yield from retained()
        yield from previous.frames(
            "scratch/five_confirmation_more/five-chord-confirmation.zip",
            "second_five_confirmation", paired=True,
        )
        yield from previous.frames(
            "scratch/five_confirmation_shapes/five-chord-confirmation.zip",
            "third_five_confirmation", paired=True,
        )
        yield from previous.frames("scratch/five_confirmation_views/five-chord-confirmation.zip", "fourth_five_confirmation", paired=True)
        yield from previous.frames("scratch/five_confirmation_next/five-chord-confirmation.zip", "fifth_five_confirmation", paired=True)
        for supplement in extra:
            yield from previous.frames(supplement, supplement.stem, paired=True)

    previous.PUBLIC = HERE
    previous.BASE = BASE
    previous.EXPANDED = expanded
    previous.previous_inputs = references
    previous.run()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expanded-training", type=Path, required=True)
    cli.add_argument("--additional-training", type=Path, action="append", default=[])
    args = cli.parse_args()
    audit(args.expanded_training, args.additional_training)
