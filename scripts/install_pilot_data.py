"""Install the pilot dataset from a locally mounted or synced Drive folder."""
import argparse
from pathlib import Path
import shutil
from uuid import uuid4

from train_pilot import DEFAULT_DATA, verify


def install(source, destination):
    rows, source_hash = verify(source)
    if destination.exists():
        _, current_hash = verify(destination)
        if current_hash != source_hash:
            raise ValueError(f"{destination} contains a different verified dataset. Choose a new --destination.")
        print(f"Dataset is already installed at {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    # A normal sibling directory inherits the project folder's Windows permissions.
    stage = destination.with_name(f".{destination.name}-{uuid4().hex}.partial")
    stage.mkdir()
    try:
        files = {"manifest.csv", *(row[kind] for row in rows for kind in ("image", "mask"))}
        for name in ("summary.json", "dispositions.csv", "contour_repairs.csv",
                     "outline_repairs.csv", "training_deduplication.csv"):
            if (source / name).is_file():
                files.add(name)
        for name in sorted(files):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        _, copied_hash = verify(stage)
        if copied_hash != source_hash:
            raise ValueError("The Drive manifest changed during copying")
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Installed dataset at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Drive folder containing manifest.csv")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    try:
        install(args.source.resolve(), args.destination.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
