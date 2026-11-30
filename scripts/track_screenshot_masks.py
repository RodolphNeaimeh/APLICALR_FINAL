"""Match annotated screenshots and track their outlines into nearby video frames."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from config import BASE
from prepare_dataset import fill_contours, png, read_png, run_path, video, write_csv

SCALE = 0.5
MAX_RADIUS = 30
STEP = 5


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def correlation(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / norm) if norm else 0.0


def describe(detector, image, mask=None):
    points, descriptors = detector.detectAndCompute(image, mask)
    return np.float32([point.pt for point in points]), descriptors


def find_match(query, screen, red, region, frames, descriptors):
    matcher = cv2.BFMatcher()
    points, codes = query
    if codes is None or len(codes) < 2:
        return []
    ranked = []
    for index, (target, fingerprints) in enumerate(descriptors):
        if fingerprints is None or len(fingerprints) < 2:
            continue
        matches = [pair[0] for pair in matcher.knnMatch(codes, fingerprints, k=2)
                   if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(matches) < 10:
            continue
        start = np.float32([points[m.queryIdx] for m in matches])
        end = np.float32([target[m.trainIdx] for m in matches])
        matrix, inliers = cv2.estimateAffinePartial2D(start, end, ransacReprojThreshold=2)
        if matrix is None or int(inliers.sum()) < 10:
            continue
        extent = np.ptp(start[inliers.ravel() != 0], axis=0)
        if np.any(extent < 25) or abs(matrix[0, 1]) > 0.05 or not 0.25 < matrix[0, 0] < 1.1:
            continue
        frame = frames[index]
        x, y, w, h = region
        patch = screen[y:y+h, x:x+w]
        transform = matrix.copy()
        transform[:, 2] += transform[:, :2] @ np.array([x, y])
        sampled = cv2.warpAffine(frame, transform, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        good = (patch > 20) & (red[y:y+h, x:x+w] == 0)
        if good.sum() < 1000:
            continue
        score = correlation(patch[good], sampled[good])
        ranked.append((score, index, matrix, int(inliers.sum())))
    return sorted(ranked, key=lambda item: (-item[0], item[1]))


def track_step(a, b, mask):
    region = cv2.dilate(mask, np.ones((25, 25), np.uint8))
    seeds = cv2.goodFeaturesToTrack(a, 120, 0.01, 4, mask=region)
    if seeds is None or len(seeds) < 10:
        return None
    params = {"winSize": (19, 19), "maxLevel": 2}
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, seeds, None, **params)
    if moved is None:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **params)
    if back is None:
        return None
    good = (ok.ravel() != 0) & (returned.ravel() != 0) & (
        np.linalg.norm(back.reshape(-1, 2) - seeds.reshape(-1, 2), axis=1) <= 1.0)
    if good.sum() < max(10, len(seeds) * 0.55):
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(seeds[good], moved[good], ransacReprojThreshold=1.5)
    if matrix is None or inliers.mean() < 0.7 or not 0.94 < np.linalg.norm(matrix[0, :2]) < 1.06:
        return None
    return np.vstack((matrix, (0, 0, 1)))


def propagate(frames, index, mask):
    height, width = mask.shape
    support = cv2.dilate(mask, np.ones((13, 13), np.uint8)) > 0
    anchor = frames[index][support]
    for direction in (-1, 1):
        current = mask
        accumulated = np.eye(3)
        for distance in range(1, MAX_RADIUS + 1):
            target = index + direction * distance
            if not 0 <= target < len(frames):
                break
            transform = track_step(frames[target-direction], frames[target], current)
            if transform is None:
                break
            accumulated = transform @ accumulated
            if not 0.8 < np.linalg.norm(accumulated[0, :2]) < 1.25:
                break
            registered = cv2.warpAffine(frames[target], accumulated[:2], (width, height),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            score = correlation(anchor, registered[support])
            if score < 0.83:
                break
            current = cv2.warpAffine(mask, accumulated[:2], (width, height), flags=cv2.INTER_NEAREST)
            if np.count_nonzero(current) < np.count_nonzero(mask) * 0.6:
                break
            if distance % STEP == 0 and correlation(frames[target][support], anchor) < 0.995:
                yield target, current, score


def analyze(path, screenshots, output):
    with video(path) as cap:
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(gray(frame), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))
    if not frames:
        raise ValueError(f"No decoded frames in {path.name}")
    detector = cv2.SIFT_create(nfeatures=420)
    descriptors = [describe(detector, frame) for frame in frames]
    findings, anchors, candidates = [], [], {}
    height, width = frames[0].shape
    for shot in screenshots:
        image, _ = read_png(shot)
        blue, green, red = cv2.split(image[:, :, :3])
        strokes = ((red.astype(np.int16) - np.maximum(blue, green)) >= 18).astype(np.uint8) * 255
        screen = gray(image[:, :, :3])
        h, w = screen.shape
        region = (w//8, h//8, w*3//4, h*3//4)
        allow = cv2.bitwise_not(cv2.dilate(strokes, np.ones((9, 9), np.uint8)))
        ranked = find_match(describe(detector, screen, allow), screen, strokes, region, frames, descriptors)
        row = {"video": path.stem, "screenshot": shot.name, "status": "unmatched"}
        findings.append(row)
        if not ranked:
            continue
        score, start, matrix, inliers = ranked[0]
        margin = score - ranked[1][0] if len(ranked) > 1 else 1.0
        row.update(frame=start, correlation=round(score, 5), margin=round(margin, 5), inliers=inliers)
        if score < 0.82 or margin < 0.012:
            row["status"] = "uncertain_match"
            continue
        filled, repaired = fill_contours(strokes)
        row["small_contour_gap_repaired"] = repaired
        mask = cv2.warpAffine(filled, matrix, (width, height), flags=cv2.INTER_NEAREST)
        if np.count_nonzero(filled) < 1.5 * np.count_nonzero(strokes) or not np.any(mask):
            row["status"] = "outline_needs_review"
            continue
        row["status"] = "anchor_candidate"
        anchors.append((start, mask, shot))
        candidates.setdefault(start, ("screenshot", start, mask, shot, score))
    for start, mask, shot in anchors:
        for index, tracked, score in propagate(frames, start, mask):
            previous = candidates.get(index)
            if previous is None or (previous[0] == "tracked" and score > previous[4]):
                candidates[index] = ("tracked", start, tracked, shot, score)

    records = []
    with video(path) as cap:
        for index in range(len(frames)):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Unexpected decode failure in {path.name} at {index}")
            if index not in candidates:
                continue
            origin, start, mask, shot, score = candidates[index]
            name = f"{path.stem}_frame_{index:05d}.png"
            h, w = image.shape[:2]
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
            overlay = image.copy()
            overlay[mask > 0] = (0, 255, 255)
            overlay = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
            screenshot, _ = read_png(shot)
            preview = np.hstack([cv2.resize(panel[:, :, :3], (420, 260), interpolation=cv2.INTER_AREA)
                                 for panel in (image, screenshot, overlay)])
            for panel, label in enumerate(("Video frame", "Anchor screenshot", f"{origin} mask")):
                cv2.putText(preview, label, (panel*420 + 8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
            records.append({"sample": Path(name).stem, "video": path.stem, "frame": index,
                            "origin": origin, "anchor_frame": start, "screenshot": shot.name,
                            "correlation": round(score, 5), "status": "review",
                            "image_sha256": png(output / "images" / name, image),
                            "mask_sha256": png(output / "masks" / name, mask),
                            "preview": f"previews/{name}"})
            png(output / "previews" / name, preview)
    return findings, records


def write_review_queue(output, samples):
    fields = ["sample", "video", "origin", "anchor_frame", "preview",
              "image_sha256", "mask_sha256", "decision", "reviewer", "notes"]
    rows = sorted(samples, key=lambda row: (row["origin"] != "screenshot", row["sample"]))
    write_csv(output / "review.csv",
              [{key: row.get(key, "") for key in fields} for row in rows], fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=run_path)
    output = parser.parse_args().output
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    output.mkdir(parents=True)
    for name in ("images", "masks", "previews"):
        (output / name).mkdir()
    matches, samples = [], []
    for folder in sorted(BASE.parent.iterdir()):
        screenshots = sorted(folder.glob("*.png"))
        videos = sorted(folder.glob("*.mp4"))
        if not screenshots or len(videos) != 1:
            continue
        report, records = analyze(videos[0], screenshots, output)
        matches.extend(report)
        samples.extend(records)
        print(videos[0].stem, dict(Counter(x["status"] for x in report)),
              dict(Counter(x["origin"] for x in records)), flush=True)
    write_csv(output / "screenshot_matches.csv", matches)
    write_csv(output / "candidates.csv", samples,
              ["sample", "video", "frame", "origin", "anchor_frame", "screenshot",
               "correlation", "status", "image_sha256", "mask_sha256", "preview"])
    write_review_queue(output, samples)
    summary = {"screenshots": Counter(x["status"] for x in matches),
               "candidates": Counter(x["origin"] for x in samples),
               "accepted_for_training": 0}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
