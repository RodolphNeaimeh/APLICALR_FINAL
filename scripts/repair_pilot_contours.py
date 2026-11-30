"""Recover fragmented outlines in the published pilot from its native masks."""
import argparse
from collections import Counter
import json

import cv2
import numpy as np

from prepare_dataset import (
    check_pair, fill_fragmented_contours, letterbox, png, read_csv, read_png,
    run_path, stage_run, write_csv,
)


def repair(pilot):
    rows = read_csv(pilot / "manifest.csv")
    summary = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    changes = []
    with stage_run(pilot) as staged:
        for row in rows:
            key = row["sample"]
            filename = key + ".png"
            image, ih = read_png(pilot / row["image"])
            old, mh = read_png(pilot / row["mask"])
            if (ih, mh) != (row["image_sha256"], row["mask_sha256"]):
                raise ValueError(f"Pilot file changed: {key}")
            source = run_path(row["source_run"])
            native, mask, native_ih, native_mh = check_pair(source / "images" / filename,
                                                           source / "masks" / filename, {0, 255})
            if (native_ih, native_mh) != (row["source_image_sha256"], row["source_mask_sha256"]):
                raise ValueError(f"Native source file changed: {key}")
            fixed = fill_fragmented_contours(mask)
            _, resized, bounds = letterbox(native, (fixed > 0).astype(np.uint8), summary["size"])
            if ",".join(map(str, bounds)) != row["content_box"] or resized.shape != old.shape:
                raise ValueError(f"Unexpected image geometry: {key}")
            updated = old | resized
            added = int(np.count_nonzero(updated != old))
            if not added:
                continue
            row["previous_mask_sha256"] = mh
            row["mask_sha256"] = png(staged / row["mask"], updated)
            row["mask_repair"] = "fragmented_contour_fill_provisional"
            saved, digest = read_png(staged / row["mask"])
            if digest != row["mask_sha256"] or not np.array_equal(saved, updated):
                raise ValueError(f"Failed to verify repaired mask: {key}")
            changes.append({"sample": key, "split": row["split"], "pixels_added": added,
                            "previous_mask_sha256": mh, "mask_sha256": digest})
        if not changes:
            print("No additional interiors to fill")
            return
        write_csv(staged / "manifest.csv", rows)
        report = "contour_repairs.csv"
        write_csv(staged / report, changes)
        summary["provisional_contour_repairs"] = dict(Counter(row["split"] for row in changes))
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"changed": len(changes), "by_split": summary["provisional_contour_repairs"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=run_path)
    repair(parser.parse_args().pilot)
