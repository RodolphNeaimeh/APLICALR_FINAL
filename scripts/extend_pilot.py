"""Add provisional screenshot and tracked masks to the training split of a pilot."""
import argparse
from collections import Counter
import json

import cv2
import numpy as np

from prepare_dataset import check_pair, letterbox, png, read_csv, read_png, run_path, stage_run, write_csv


def extend(pilot, source):
    manifest = read_csv(pilot / "manifest.csv")
    dispositions = read_csv(pilot / "dispositions.csv")
    summary = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    if summary.get("split_unit") != "video" or summary.get("label_status") != "provisional":
        raise ValueError("Expected a provisional video-level pilot")
    existing = {row["sample"] for row in manifest}
    completed = {row["sample"] for row in manifest if row.get("source_run") == source.name}
    deferred = {row["sample"] for row in dispositions if row["status"].startswith("review_")}
    names = set(existing)
    additions = []
    held_out = []
    hashes = set()
    for row in manifest:
        image, checksum = read_png(pilot / row["image"])
        if checksum != row["image_sha256"] or read_png(pilot / row["mask"])[1] != row["mask_sha256"]:
            raise ValueError(f"Pilot checksum mismatch: {row['sample']}")
        hashes.add(checksum)
        if row["split"] in {"val", "test"}:
            held_out.append(cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA).astype(np.int16))
    for candidate in read_csv(source / "candidates.csv"):
        key, video, origin = (candidate[field] for field in ("sample", "video", "origin"))
        if key in completed or key in deferred:
            continue
        if key != f"{video}_frame_{int(candidate['frame']):05d}" or not key.replace("_", "").isalnum() or key in names:
            raise ValueError(f"Invalid or duplicate source sample: {key}")
        if origin not in {"screenshot", "tracked"} or candidate["status"] != "review":
            raise ValueError(f"Unexpected candidate type: {key}")
        if summary["video_splits"].get(video, "train") != "train":
            raise ValueError(f"Video already belongs to a held-out split: {video}")
        filename = f"{key}.png"
        image, mask, image_hash, mask_hash = check_pair(source / "images" / filename,
                                                        source / "masks" / filename, {0, 255})
        if (image_hash, mask_hash) != (candidate["image_sha256"], candidate["mask_sha256"]):
            raise ValueError(f"Source checksum mismatch: {key}")
        image, encoded, bounds = letterbox(image, (mask > 0).astype(np.uint8), summary["size"])
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        resized = cv2.resize(labels.astype(np.float64), tuple(bounds[2:]), interpolation=cv2.INTER_NEAREST_EXACT)
        if not np.any(encoded) or np.unique(labels).size != np.unique(resized).size:
            dispositions.append({"sample": key, "status": "review_resize_component_loss"})
            continue
        thumbnail = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA).astype(np.int16)
        if any(np.abs(thumbnail - other).mean() <= 1.5 for other in held_out):
            dispositions.append({"sample": key, "status": "review_possible_held_out_duplicate"})
            continue
        names.add(key)
        additions.append(({
            "sample": key, "video": video, "split": "train",
            "decision": f"provisional_{origin}", "notes": "Visual review pending",
            "original_index": candidate["frame"], "source_image_sha256": image_hash,
            "candidate_mask_sha256": mask_hash, "source_mask_sha256": mask_hash,
            "content_box": ",".join(map(str, bounds)), "source_run": source.name,
            "anchor_frame": candidate["anchor_frame"], "screenshot": candidate["screenshot"],
        }, image, encoded))
    if not additions:
        print("No new candidates to add")
        return
    for row in manifest:
        if not row.get("source_run"):
            row["source_run"] = summary["source_run"]
    with stage_run(pilot) as staged:
        for row, image, mask in additions:
            filename = row["sample"] + ".png"
            for kind, data in (("image", image), ("mask", mask)):
                row[kind] = f"train/{kind}s/{filename}"
                row[f"{kind}_sha256"] = png(staged / row[kind], data)
                saved, checksum = read_png(staged / row[kind])
                if checksum != row[f"{kind}_sha256"] or not np.array_equal(saved, data):
                    raise ValueError(f"Could not verify staged {kind} for {filename}")
            if row["image_sha256"] in hashes:
                (staged / row["image"]).unlink()
                (staged / row["mask"]).unlink()
                dispositions.append({"sample": row["sample"], "status": "review_duplicate"})
                continue
            hashes.add(row["image_sha256"])
            dispositions.append({"sample": row["sample"], "status": "provisional"})
            summary["video_splits"][row["video"]] = "train"
            manifest.append(row)
        summary["counts"] = Counter(row["status"] for row in dispositions)
        summary["splits"] = Counter(row["split"] for row in manifest)
        summary["additional_source_runs"] = sorted(set(summary.get("additional_source_runs", [])) | {source.name})
        write_csv(staged / "manifest.csv", manifest)
        write_csv(staged / "dispositions.csv", dispositions)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=run_path)
    parser.add_argument("source", type=run_path)
    args = parser.parse_args()
    extend(args.pilot, args.source)
