"""Remove closely matching training pairs within each source video."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json

import numpy as np
from skimage.metrics import structural_similarity

from prepare_dataset import read_csv, read_png, run_path, stage_run, write_csv

MIN_SSIM = 0.94
MIN_ACTIVE_SSIM = 0.85
MAX_ACTIVE_MAE = 10.5
MIN_MASK_IOU = 0.92
SOURCE_PRIORITY = {"provisional_screenshot": 0, "provisional_automatic": 1,
                   "provisional_tracked": 2}


def compare(a, b, mask_a, mask_b):
    if a.shape != b.shape:
        return None
    active = (a > 25) | (b > 25)
    if not np.any(active):
        return None
    mae = float(np.abs(a.astype(np.int16) - b)[active].mean())
    if mae > MAX_ACTIVE_MAE:
        return None
    ssim, local = structural_similarity(a, b, data_range=255, full=True)
    active_ssim = float(local[active].mean())
    if ssim < MIN_SSIM or active_ssim < MIN_ACTIVE_SSIM:
        return None
    union = np.count_nonzero(mask_a | mask_b)
    iou = np.count_nonzero(mask_a & mask_b) / union if union else 0
    return {"ssim": round(float(ssim), 5), "active_ssim": round(active_ssim, 5),
            "active_mae": round(mae, 5), "mask_iou": round(iou, 5)}


def deduplicate(pilot):
    manifest = read_csv(pilot / "manifest.csv")
    report = pilot / "training_deduplication.csv"
    if report.exists():
        raise FileExistsError(report)
    dispositions = read_csv(pilot / "dispositions.csv")
    summary = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    by_video = defaultdict(list)
    for row in manifest:
        if row["split"] != "train":
            continue
        image, ih = read_png(pilot / row["image"])
        mask, mh = read_png(pilot / row["mask"])
        if (ih, mh) != (row["image_sha256"], row["mask_sha256"]) or not np.any(mask):
            raise ValueError(f"Invalid training pair: {row['sample']}")
        x, y, w, h = map(int, row["content_box"].split(","))
        by_video[row["video"]].append((row, image[y:y+h, x:x+w], mask != 0))

    removed, findings = {}, []
    for video, pairs in sorted(by_video.items()):
        similar = defaultdict(dict)
        conflicts = set()
        for (row_a, a, mask_a), (row_b, b, mask_b) in combinations(pairs, 2):
            metrics = compare(a, b, mask_a, mask_b)
            if metrics is None:
                continue
            key_a, key_b = row_a["sample"], row_b["sample"]
            if metrics["mask_iou"] < MIN_MASK_IOU:
                conflicts.update((key_a, key_b))
                findings.append({"video": video, "sample": key_a, "other_sample": key_b,
                                 "decision": "review_mask_disagreement", **metrics})
                continue
            similar[key_a][key_b] = similar[key_b][key_a] = metrics

        ordered = sorted((row for row, _, _ in pairs), key=lambda row: (
            row["sample"] not in conflicts, SOURCE_PRIORITY.get(row["decision"], 3), row["sample"]))
        kept = set()
        for row in ordered:
            key = row["sample"]
            matches = kept & similar[key].keys()
            if key in conflicts or not matches:
                kept.add(key)
                continue
            other = max(matches, key=lambda match: (
                similar[key][match]["mask_iou"], similar[key][match]["active_ssim"], match))
            removed[key] = row
            findings.append({"video": video, "sample": key, "other_sample": other,
                             "decision": "removed_near_duplicate", **similar[key][other]})

    fields = ["video", "sample", "other_sample", "decision", "ssim",
              "active_ssim", "active_mae", "mask_iou"]
    with stage_run(pilot) as staged:
        kept_rows = [row for row in manifest if row["sample"] not in removed]
        for row in removed.values():
            for kind in ("image", "mask"):
                path = staged / row[kind]
                expected = staged / "train" / f"{kind}s" / f"{row['sample']}.png"
                if path != expected:
                    raise ValueError(f"Unexpected training path: {path}")
                path.unlink()
        for row in dispositions:
            if row["sample"] in removed:
                row["status"] = "excluded_near_duplicate"
        summary["counts"] = Counter(row["status"] for row in dispositions)
        summary["splits"] = Counter(row["split"] for row in kept_rows)
        summary["training_deduplication"] = {
            "removed": len(removed),
            "mask_disagreement_pairs": sum(r["decision"] == "review_mask_disagreement" for r in findings),
            "min_ssim": MIN_SSIM, "min_active_ssim": MIN_ACTIVE_SSIM,
            "max_active_mae": MAX_ACTIVE_MAE, "min_mask_iou": MIN_MASK_IOU,
        }
        write_csv(staged / "manifest.csv", kept_rows)
        write_csv(staged / "dispositions.csv", dispositions)
        write_csv(staged / report.name, findings, fields)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"splits": summary["splits"], **summary["training_deduplication"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=run_path)
    deduplicate(parser.parse_args().pilot)
