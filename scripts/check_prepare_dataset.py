"""Exercise export with synthetic data and verify a real extraction run."""
import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from config import ANNOTATED_DIR, BASE, get_roi_coordinates
from prepare_dataset import RUNS, check_pair, export, fill_contours, mask_from_pair, png, read_csv, read_png, sample_video, write_csv


def check_mask_extraction():
    original = np.full((100, 100, 3), 40, dtype=np.uint8)
    original[20, 20] = (0, 180, 0)
    annotated = original.copy()
    annotated[30, 30] = (0, 180, 0)
    cv2.rectangle(annotated, (42, 27), (50, 35), (0, 180, 0), 1)
    mask, strokes, source, outside, weak, repaired = mask_from_pair(
        original, annotated, get_roi_coordinates(annotated, 1))
    assert mask[30, 30] == 255 and mask[31, 46] == 255
    assert mask[20, 20] == 0 and source == 1
    assert strokes > 1 and outside == 0 and weak == 1 and not repaired


def check_contour_gaps():
    strokes = np.zeros((55, 75), np.uint8)
    cv2.rectangle(strokes, (4, 8), (24, 34), 255, 1)
    strokes[8, 11:14] = 0
    cv2.rectangle(strokes, (38, 8), (63, 34), 255, 1)
    strokes[8, 40:61] = 0
    for x in range(6, 24, 3):
        strokes[34, x] = 0
    strokes[45, 12] = 255
    filled, repaired = fill_contours(strokes)
    assert repaired and filled[20, 14] == 255 and filled[20, 48] == 255
    assert filled[45, 12] == 255 and filled[45, 13] == 0
    assert np.all(filled[strokes != 0] == 255)



def check_extraction(root):
    report = read_csv(root / "extraction.csv")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert report and len(report) == summary["counts"]["processed"]
    assert not any(v.get("error") or v.get("decode_count_warning") for v in summary["videos"])
    assert len({row["sample"] for row in report}) == len(report)
    saved = {row["sample"] for row in report if row["status"] == "review"}
    assert len(saved) == summary["counts"]["review"]
    assert len(report) - len(saved) == summary["counts"]["rejected"]
    for folder in ("images", "masks", "previews"):
        assert {p.stem for p in (root / folder).iterdir()} == saved
    for row in report:
        if row["status"] == "rejected":
            continue
        filename = f"{row['sample']}.png"
        _, mask, image_hash, mask_hash = check_pair(root / "images" / filename,
                                                     root / "masks" / filename, {0, 255})
        assert image_hash == row["image_sha256"]
        assert mask_hash == row["mask_sha256"]
        assert np.count_nonzero(mask) == int(row["mask_pixels"])
        assert read_png(root / "previews" / filename)[1] == row["preview_sha256"]
    print(f"Verified {len(saved)} stored image, mask and preview triplets")


def check_reproducibility(root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    video = summary["videos"][0]
    expected = [row for row in read_csv(root / "extraction.csv") if row["video"] == video["video"]]
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        for folder in ("images", "masks", "previews"):
            (scratch / folder).mkdir()
        measured, info = sample_video(scratch, int(video["video"][5:]), BASE / video["original"],
                                      ANNOTATED_DIR / video["annotated"], summary["step"],
                                      summary["search_radius"])
        assert video == info
        assert len(expected) == len(measured) > 0
        for saved, reproduced in zip(expected, measured):
            assert saved == {field: str(reproduced.get(field, "")) for field in saved}
    print(f"Reproduced {len(expected)} source rows and PNG checksums from {video['video']}")


def check_export():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        source.mkdir()
        for folder in ("images", "masks", "previews"):
            (source / folder).mkdir()
        rows, groups, reviews = [], [], []
        for i, split in enumerate(("train", "val", "test")):
            video, index = f"Image{i:03d}", 0
            key = f"{video}_frame_{index:05d}"
            image = np.full((64, 96, 3), 50 + i * 60, dtype=np.uint8)
            mask = np.zeros((64, 96), np.uint8)
            mask[20:35, 30:45] = 255
            hashes = {f"{kind}_sha256": png(source / folder / f"{key}.png", data)
                      for kind, folder, data in (("image", "images", image),
                                                  ("mask", "masks", mask),
                                                  ("preview", "previews", image))}
            rows.append({"sample": key, "video": video, "status": "review", "roi": "0,96,0,64",
                         "annotated_index": index, "original_index": index, **hashes})
            groups.append({"video": video, "patient_id": f"patient-{i}", "split": split})
            reviews.append({"sample": key, "image_sha256": hashes["image_sha256"],
                            "mask_sha256": hashes["mask_sha256"], "decision": "approve",
                            "reviewer": "synthetic test", "notes": ""})
        corrected = source / "corrected_masks"
        corrected.mkdir()
        key = reviews[2]["sample"]
        mask[15:20, 30:45] = 255
        reviews[2]["mask_sha256"] = png(corrected / f"{key}.png", mask)
        reviews[2]["decision"] = "approve_corrected"
        write_csv(source / "extraction.csv", rows)
        write_csv(source / "review.csv", reviews)
        write_csv(source / "groups.csv", groups)
        (source / "summary.json").write_text('{"videos": []}', encoding="utf-8")
        options = SimpleNamespace(size=64)
        first, second = root / "first", root / "second"
        export(source, first, options)
        export(source, second, options)
        manifest = read_csv(first / "manifest.csv")
        assert manifest == read_csv(second / "manifest.csv") and len(manifest) == 3
        for row in manifest:
            image, _ = read_png(first / row["image"])
            exported_mask, _ = read_png(first / row["mask"])
            assert image.shape == exported_mask.shape == (64, 64)
            assert set(np.unique(exported_mask)) == {0, 1}
        png(corrected / f"{key}.png", np.zeros_like(mask))
        try:
            export(source, root / "changed", options)
        except ValueError as exc:
            assert "signed review" in str(exc)
        else:
            raise AssertionError("Changed reviewed mask was accepted")
        png(corrected / f"{key}.png", mask)
        groups[1]["patient_id"] = groups[0]["patient_id"]
        write_csv(source / "groups.csv", groups)
        try:
            export(source, root / "leaking", options)
        except ValueError as exc:
            assert "different splits" in str(exc)
        else:
            raise AssertionError("Cross-split patient assignment was accepted")
        assert not (root / "leaking").exists()
        print("Verified deterministic synthetic export and patient leakage protection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    check_mask_extraction()
    check_contour_gaps()
    check_export()
    if args.run:
        check_extraction(RUNS / args.run)
        if args.reproduce:
            check_reproducibility(RUNS / args.run)
