"""Fill incomplete outline masks in existing candidate runs and their pilot."""
import argparse
import json

import cv2
import numpy as np

from prepare_dataset import (
    approximate_outline_interiors, check_pair, letterbox, png, read_csv,
    read_png, run_path, stage_run, write_csv,
)


def repair_candidates(run):
    report = "extraction.csv" if (run / "extraction.csv").is_file() else "candidates.csv"
    rows = read_csv(run / report)
    reviews = {row["sample"]: row for row in read_csv(run / "review.csv")}
    log = run / "outline_repairs.csv"
    changes = {row["sample"]: row for row in read_csv(log)} if log.exists() else {}
    current = 0
    with stage_run(run) as staged:
        for row in rows:
            if row["status"] != "review":
                continue
            key = row["sample"]
            if key in changes:
                continue
            name = key + ".png"
            image, mask, ih, mh = check_pair(run / "images" / name, run / "masks" / name, {0, 255})
            if (ih, mh) != (row["image_sha256"], row["mask_sha256"]):
                raise ValueError(f"Source mismatch: {key}")
            filled = approximate_outline_interiors(mask)
            added = int(np.count_nonzero(filled != mask))
            if not added:
                continue
            review = reviews[key]
            if review["decision"].strip():
                raise ValueError(f"Existing review decision needs reconciliation: {key}")
            new_hash = png(staged / "masks" / name, filled)
            review["mask_sha256"] = row["mask_sha256"] = new_hash
            row["outline_fill"] = "approximate_provisional"
            if "mask_pixels" in row:
                row["mask_pixels"] = int(np.count_nonzero(filled))
                row["flags"] = "|".join(filter(None, (row["flags"], "outline_fill_approximate")))
            preview, _ = read_png(run / "previews" / name)
            overlay = image.copy()
            overlay[filled != 0] = (0, 255, 255)
            overlay = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
            width = preview.shape[1] // 3
            preview[:, 2 * width:] = cv2.resize(
                overlay, (width, preview.shape[0]), interpolation=cv2.INTER_AREA)
            cv2.putText(preview, "Filled mask", (2 * width + 8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            preview_hash = png(staged / "previews" / name, preview)
            if "preview_sha256" in row:
                row["preview_sha256"] = preview_hash
            changes[key] = {"sample": key, "pixels_added": added,
                            "previous_mask_sha256": mh, "mask_sha256": new_hash}
            current += 1
        if current:
            write_csv(staged / report, rows)
            write_csv(staged / "review.csv", list(reviews.values()))
            write_csv(staged / log.name, list(changes.values()))
    print(run.name, current, flush=True)


def sync_pilot(pilot):
    rows = read_csv(pilot / "manifest.csv")
    summary = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    by_source = {}
    for source in {row["source_run"] for row in rows}:
        log = run_path(source) / "outline_repairs.csv"
        by_source[source] = {r["sample"]: r for r in read_csv(log)} if log.exists() else {}
    changed = []
    with stage_run(pilot) as staged:
        for row in rows:
            key = row["sample"]
            change = by_source[row["source_run"]].get(key)
            if not change or row["source_mask_sha256"] == change["mask_sha256"]:
                continue
            if row["source_mask_sha256"] != change["previous_mask_sha256"]:
                raise ValueError(f"Unexpected source history: {key}")
            source = run_path(row["source_run"])
            name = key + ".png"
            native, mask, ih, mh = check_pair(source / "images" / name,
                                               source / "masks" / name, {0, 255})
            if (ih, mh) != (row["source_image_sha256"], change["mask_sha256"]):
                raise ValueError(f"Source mismatch: {key}")
            old, before = read_png(pilot / row["mask"])
            if before != row["mask_sha256"]:
                raise ValueError(f"Pilot mask changed: {key}")
            _, resized, bounds = letterbox(native, (mask > 0).astype(np.uint8), summary["size"])
            if ",".join(map(str, bounds)) != row["content_box"]:
                raise ValueError(f"Geometry mismatch: {key}")
            updated = old | resized
            row["source_mask_sha256"] = row["candidate_mask_sha256"] = mh
            row["previous_mask_sha256"] = before
            row["mask_sha256"] = png(staged / row["mask"], updated)
            row["mask_repair"] = "outline_fill_approximate_provisional"
            changed.append({"sample": key, "split": row["split"],
                            "pixels_added": int(np.count_nonzero(updated != old)),
                            "previous_mask_sha256": before, "mask_sha256": row["mask_sha256"]})
        if changed:
            write_csv(staged / "manifest.csv", rows)
            write_csv(staged / "outline_repairs.csv", changed)
    print(pilot.name, len(changed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=run_path)
    parser.add_argument("candidates", type=run_path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for candidate in args.candidates:
        repair_candidates(candidate)
    sync_pilot(args.pilot)
