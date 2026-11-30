"""Extract review candidates, audit legacy pairs and export reviewed labels."""
import argparse
import csv
import hashlib
import json
import shutil
from uuid import uuid4
from collections import Counter, deque
from contextlib import contextmanager

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from config import ANNOTATED_DIR, BASE, DATA_DIR, FRAME_STEP, LOWER_GREEN
from config import SSIM_THRESHOLD, UPPER_GREEN, VIDEO_IDS, get_roi_coordinates

RUNS = DATA_DIR / "06_dataset" / "runs"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
KERNEL = np.ones((7, 7), np.uint8)
MIN_GREEN_CHROMA = 15
MIN_GREEN_GAIN = 12


@contextmanager
def stage_run(run):
    """Replace a run using sibling directories with normal inherited permissions."""
    token = uuid4().hex
    staged = run.with_name(f".{run.name}.staging-{token}")
    backup = run.with_name(f".{run.name}.backup-{token}")
    staged.mkdir()
    try:
        shutil.copytree(run, staged, dirs_exist_ok=True)
        yield staged
        run.rename(backup)
        try:
            staged.rename(run)
        except OSError:
            backup.rename(run)
            raise
        shutil.rmtree(backup)
    finally:
        if staged.exists():
            shutil.rmtree(staged)



def write_csv(path, rows, fields=None):
    columns = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def png(path, image):
    ok, payload = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    payload = payload.tobytes()
    path.write_bytes(payload)
    return digest(payload)


def read_png(path):
    payload = path.read_bytes()
    if not payload.startswith(PNG_SIGNATURE):
        raise ValueError(f"Expected PNG: {path.name}")
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}")
    return image, digest(payload)


def green(frame):
    return cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), LOWER_GREEN, UPPER_GREEN)


def crop(frame, roi):
    x1, x2, y1, y2 = roi
    return frame[y1:y2, x1:x2]


def thumbnail(gray, size=(48, 48)):
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def features(frame, roi):
    region = crop(frame, roi)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return thumbnail(gray, (192, 144)), thumbnail(green(region), (192, 144)) > 0


def alignment(original, annotated):
    gray_o, green_o = original
    gray_a, green_a = annotated
    colored = cv2.dilate((green_o | green_a).astype(np.uint8), KERNEL)
    valid = (colored == 0) & ((gray_o > 20) | (gray_a > 20))
    if np.count_nonzero(valid) < valid.size * 0.10 or np.std(gray_o[valid]) < 8:
        return -1.0
    _, score_map = structural_similarity(gray_o, gray_a, data_range=255, full=True)
    return float(score_map[valid].mean())


def green_chroma(frame):
    blue, channel, red = cv2.split(frame)
    return channel.astype(np.int16) - np.maximum(blue, red)


def fill_enclosed(strokes):
    padded = np.pad(strokes, 1)
    cv2.floodFill(padded, None, (0, 0), 127, flags=4)
    return np.where(padded[1:-1, 1:-1] == 127, 0, 255).astype(np.uint8)


def fill_fragmented_contours(strokes, radii=(2, 4, 6, 8)):
    """Recover interiors when a visible outline is broken into pixel fragments."""
    result = fill_enclosed(strokes)
    for radius in radii:
        diameter = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        padded = np.pad(result, radius)
        expanded = cv2.dilate(padded, kernel)
        enclosed = fill_enclosed(expanded)
        holes = cv2.subtract(enclosed, expanded)
        if not np.any(holes):
            continue
        restored = cv2.erode(enclosed, kernel)
        # Restrict additions to recovered holes and their immediate boundary.
        nearby = cv2.dilate(holes, kernel)
        recovered = cv2.bitwise_and(restored, nearby)
        result |= recovered[radius:-radius, radius:-radius]
    return result


def approximate_outline_interiors(strokes):
    """Fill broken loops and approximate incomplete, outline-shaped clusters."""
    filled = fill_fragmented_contours(strokes)
    # Remove already-solid regions before grouping nearby thin fragments.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    thin = cv2.subtract(filled, cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel))
    nearby = cv2.dilate(thin, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(nearby)
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        box = np.s_[y:y+height, x:x+width]
        points = cv2.findNonZero(((labels[box] == label) & (thin[box] != 0)).astype(np.uint8))
        if points is None or len(points) < 8:
            continue
        _, _, span_x, span_y = cv2.boundingRect(points)
        if min(span_x, span_y) < 7 or max(span_x, span_y) > 5 * min(span_x, span_y):
            continue
        hull = cv2.convexHull(points)
        area = cv2.contourArea(hull)
        if area < 35 or not 0.06 <= len(points) / area <= 0.55:
            continue
        patch = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(patch, hull, 255)
        if np.count_nonzero(patch & filled[box]) > 0.55 * np.count_nonzero(patch):
            continue
        filled[box] |= patch
    return filled


def fill_contours(strokes, max_gap=4):
    """Fill closed loops and repair short gaps within a single stroke component."""
    filled = fill_enclosed(strokes)
    original = filled.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    kernel = np.ones((max_gap + 1, max_gap + 1), np.uint8)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if min(width, height) < 2 * max_gap + 1 or area < 2 * max_gap:
            continue
        box = np.s_[y:y + height, x:x + width]
        component = ((labels[box] == label) * 255).astype(np.uint8)
        padded = np.pad(component, max_gap)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
        interior = ((fill_enclosed(closed) != 0) & (closed == 0))
        interior = interior[max_gap:-max_gap, max_gap:-max_gap]
        new_interior = interior & (original[box] == 0)
        if not np.any(new_interior):
            continue
        # Keep the repaired interior and only the portions of the bridge at its edge.
        border = cv2.dilate(new_interior.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
        bridge = closed[max_gap:-max_gap, max_gap:-max_gap] != 0
        filled[box][new_interior | (border & bridge)] = 255
    filled = approximate_outline_interiors(filled)
    return filled, not np.array_equal(original, filled)


def mask_from_pair(original, annotated, roi):
    source_green = green(original)
    added = green(annotated)
    chroma_original, chroma_annotated = green_chroma(original), green_chroma(annotated)
    source_green[chroma_original < MIN_GREEN_CHROMA] = 0
    weak = ((added != 0) & ((chroma_annotated < MIN_GREEN_CHROMA)
                           | (chroma_annotated - chroma_original < MIN_GREEN_GAIN)))
    added[weak | (cv2.dilate(source_green, KERNEL) != 0)] = 0
    strokes = crop(added, roi)
    filled, repaired = fill_contours(strokes)
    mask = np.zeros_like(added)
    crop(mask, roi)[:] = filled
    stroke_pixels = int(np.count_nonzero(strokes))
    source_pixels = int(np.count_nonzero(crop(source_green, roi)))
    outside_pixels = int(np.count_nonzero(added)) - stroke_pixels
    weak_pixels = int(np.count_nonzero(crop(weak, roi)))
    return mask, stroke_pixels, source_pixels, outside_pixels, weak_pixels, repaired


def remove_image001_line(mask, video_name, frame_index):
    """Remove the recurring dashed line verified in the lower right of Image001."""
    if video_name != "Image001" or frame_index not in range(60, 91, 5) or mask.shape != (646, 1044):
        return 0
    region = mask[294:346, 610:780]
    y, x = np.indices(region.shape)
    corridor = np.abs((y + 294) - (306 + 0.21 * (x + 610 - 622))) <= 8
    removed = int(np.count_nonzero(region[corridor]))
    region[corridor] = 0
    return removed


def mask_flags(mask):
    pixels = np.count_nonzero(mask)
    flags = []
    if not pixels:
        return ["empty_mask"]
    if pixels < mask.size * 0.001:
        flags.append("small_mask")
    if pixels > mask.size * 0.15:
        flags.append("large_mask")
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if np.any(stats[1:, cv2.CC_STAT_AREA] < 50):
        flags.append("small_components")
    return flags


@contextmanager
def video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {path.name}")
        yield capture
    finally:
        capture.release()


def metadata(capture):
    return {
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": capture.get(cv2.CAP_PROP_FPS),
    }


def sample_video(output, video_id, original_path, annotated_path, step, window):
    name = f"Image{video_id:03d}"
    rows = []
    nearby = deque()
    previous = deque(maxlen=8)
    original_count = 0
    original_eof = False
    annotated_count = 0
    with video(original_path) as original, video(annotated_path) as annotated:
        info_o, info_a = metadata(original), metadata(annotated)
        if min(info_o["fps"], info_a["fps"]) <= 0:
            raise ValueError("Invalid video frame rate")
        ratio = info_o["fps"] / info_a["fps"]
        while True:
            ok, frame = annotated.read()
            if not ok:
                break
            index = annotated_count
            annotated_count += 1
            if index % step:
                continue
            roi = get_roi_coordinates(frame, video_id)
            center = round(index * ratio)
            while not original_eof and original_count <= center + window:
                ok, source = original.read()
                if not ok:
                    original_eof = True
                    break
                if source.shape == frame.shape and original_count >= center - window:
                    nearby.append((original_count, source, features(source, roi)))
                original_count += 1
            while nearby and nearby[0][0] < center - window:
                nearby.popleft()

            key = f"{name}_frame_{index:05d}"
            row = {"sample": key, "video": name, "annotated_index": index, "status": "rejected"}
            rows.append(row)
            target = features(frame, roi)
            ranked = sorted(
                ((alignment(item[2], target), item[0], item[1]) for item in nearby
                 if item[1].shape == frame.shape),
                key=lambda item: (-item[0], abs(item[1] - center), item[1]),
            )
            if not ranked:
                row["flags"] = "no_same_size_match"
                continue
            score, match, source = ranked[0]
            margin = score - ranked[1][0] if len(ranked) > 1 else None
            row.update(original_index=match, ssim=round(score, 8),
                       ssim_margin="" if margin is None else round(margin, 8))
            if score < SSIM_THRESHOLD:
                row["flags"] = "low_alignment_score"
                continue
            mask, strokes, source_green, outside, weak, repaired = mask_from_pair(source, frame, roi)
            removed = remove_image001_line(mask, name, index)
            flags = mask_flags(mask)
            if removed:
                flags.append("image001_line_removed")
            if repaired:
                flags.append("small_contour_gap_repaired")
            if weak and not strokes:
                flags.append("weak_color_signal")
            if match != center:
                flags.append("nonzero_alignment_offset")
            if margin is None or margin < 0.002:
                flags.append("ambiguous_alignment")
            if window and abs(match - center) == window:
                flags.append("alignment_at_search_edge")
            if source_green:
                flags.append("possible_annotation_in_input_roi")
            if outside:
                flags.append("green_outside_roi")
            roi_mask = crop(mask, roi)
            if any(np.any(edge) for edge in (roi_mask[0], roi_mask[-1], roi_mask[:, 0], roi_mask[:, -1])):
                flags.append("mask_touches_roi_boundary")
            mask_pixels = int(np.count_nonzero(mask))
            if strokes and mask_pixels < 1.25 * strokes:
                flags.append("little_enclosed_area")
            view = thumbnail(cv2.cvtColor(crop(source, roi), cv2.COLOR_BGR2GRAY)).astype(np.int16)
            duplicates = [prior for prior, pixels in previous
                          if np.abs(view - pixels).mean() <= 1.5]
            if duplicates:
                flags.append("near_duplicate_in_recent_samples")
            previous.append((key, view))
            row.update(status="review", flags="|".join(flags), mask_pixels=mask_pixels,
                       stroke_pixels=strokes, source_green_pixels=source_green,
                       outside_green_pixels=outside, weak_green_pixels=weak, near_duplicate_of="|".join(duplicates),
                       roi=",".join(map(str, roi)))
            row["image_sha256"] = png(output / "images" / f"{key}.png", source)
            row["mask_sha256"] = png(output / "masks" / f"{key}.png", mask)
            overlay = source.copy()
            overlay[mask > 0] = (0, 255, 255)
            overlay = cv2.addWeighted(source, 0.6, overlay, 0.4, 0)
            panels = []
            for panel, title in ((source, "Original"), (frame, "Annotated"), (overlay, "Candidate mask")):
                height, width = panel.shape[:2]
                preview = thumbnail(panel, (480, round(height * 480 / width)))
                cv2.putText(preview, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                panels.append(preview)
            row["preview_sha256"] = png(output / "previews" / f"{key}.png", np.hstack(panels))
        while not original_eof:
            ok, _ = original.read()
            if not ok:
                break
            original_count += 1
    info = {"video": name, "original": original_path.name, "annotated": annotated_path.name,
            "original_metadata": info_o, "annotated_metadata": info_a,
            "original_decoded": original_count, "annotated_decoded": annotated_count,
            "decode_count_warning": (not min(original_count, annotated_count)
                                     or original_count != info_o["frames"]
                                     or annotated_count != info_a["frames"])}
    return rows, info


def check_pair(image_path, mask_path, values):
    image, image_hash = read_png(image_path)
    mask, mask_hash = read_png(mask_path)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an 8-bit three-channel input")
    if mask.dtype != np.uint8 or mask.ndim != 2 or image.shape[:2] != mask.shape:
        raise ValueError("Expected an 8-bit single-channel mask matching the input dimensions")
    if not set(np.unique(mask)).issubset(values):
        raise ValueError("Invalid mask values")
    return image, mask, image_hash, mask_hash


def audit_legacy(output):
    for suffix in ("", "_v2"):
        images = {p.name: p for p in (DATA_DIR / "03_extracted" / f"original_frames{suffix}").glob("*") if p.is_file()}
        masks = {p.name: p for p in (DATA_DIR / "05_annotations" / f"masks{suffix}").glob("*") if p.is_file()}
        if not images and not masks:
            continue
        rows = []
        seen = {}
        for name in sorted(images.keys() | masks.keys()):
            row = {"filename": name, "status": "error"}
            try:
                if name not in images or name not in masks:
                    raise ValueError("missing_image" if name not in images else "missing_mask")
                image, mask, _, _ = check_pair(images[name], masks[name], {0, 255})
                flags = mask_flags(mask)
                key = digest(image.tobytes())
                if key in seen:
                    flags.append(f"exact_duplicate_of:{seen[key]}")
                seen.setdefault(key, name)
                row.update(status="structural_pass" if not flags else "review",
                           width=image.shape[1], height=image.shape[0],
                           mask_pixels=int(np.count_nonzero(mask)), flags="|".join(flags))
            except (OSError, ValueError, cv2.error) as exc:
                row["flags"] = str(exc)
            rows.append(row)
        write_csv(output / f"legacy_audit{suffix}.csv", rows)


def extract(output, args):
    output.mkdir(parents=True)
    for folder in ("images", "masks", "previews"):
        (output / folder).mkdir()
    audit_legacy(output)
    rows, videos = [], []
    for video_id in VIDEO_IDS:
        name = f"Image{video_id:03d}"
        matches = sorted(ANNOTATED_DIR.glob(f"{name} *.mp4"))
        if len(matches) != 1:
            videos.append({"video": name, "error": "missing_or_ambiguous_annotated_video"})
            continue
        try:
            samples, info = sample_video(output, video_id, BASE / f"{name}.mp4",
                                         matches[0], args.step, args.window)
            rows.extend(samples)
            videos.append(info)
        except ValueError as exc:
            videos.append({"video": name, "error": str(exc)})
    write_csv(output / "extraction.csv", rows)
    fields = ["sample", "image_sha256", "mask_sha256", "decision", "reviewer", "notes"]
    write_csv(output / "review.csv", [
        {field: row[field] for field in fields[:3]}
        for row in rows if row["status"] == "review"
    ], fields)
    write_csv(output / "groups.csv", [{"video": f"Image{i:03d}"} for i in VIDEO_IDS],
              ["video", "patient_id", "split"])
    summary = {
        "step": args.step, "search_radius": args.window, "ssim_threshold": SSIM_THRESHOLD,
        "opencv": cv2.__version__, "numpy": np.__version__, "videos": videos,
        "counts": {"processed": len(rows), "accepted": 0, "rejected": sum(
            row["status"] == "rejected" for row in rows),
            "review": sum(row["status"] == "review" for row in rows)},
        "flags": Counter(flag for row in rows for flag in row["flags"].split("|") if flag),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["counts"]))
    if not rows or any(item.get("error") or item.get("decode_count_warning") for item in videos):
        raise ValueError("Extraction reported source errors; see summary.json")



def letterbox(image, mask, size):
    h, w = mask.shape
    scale = min(size / h, size / w)
    shape = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - shape[0]) // 2, (size - shape[1]) // 2
    region = np.s_[top:top + shape[1], left:left + shape[0]]
    output_image = np.zeros((size, size), np.uint8)
    output_mask = np.zeros((size, size), mask.dtype)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    output_image[region] = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    output_mask[region] = cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST_EXACT)
    return output_image, output_mask, [left, top, *shape]


def unique_rows(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f"Blank or duplicate {field}: {key}")
        result[key] = row
    return result


def pilot_inputs(candidates, reviews, val_video, test_video):
    videos = {row["video"] for row in candidates.values()}
    if val_video == test_video or not {val_video, test_video} <= videos:
        raise ValueError("Select two distinct source videos for validation and test")
    groups = {video: {"patient_id": "", "split": "val" if video == val_video
                      else "test" if video == test_video else "train"}
              for video in sorted(videos)}
    selected = {}
    for key, row in candidates.items():
        if row["status"] != "review" or row["flags"] or not int(row["mask_pixels"]):
            continue
        if key in reviews and reviews[key]["decision"].strip():
            continue
        selected[key] = {"decision": "provisional_automatic", "reviewer": "",
                         "notes": "No extraction QC flags; individual visual review pending",
                         "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"]}
    return groups, selected


def export(source, output, args):
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    candidates = unique_rows(read_csv(source / "extraction.csv"), "sample")
    reviews = unique_rows(read_csv(source / "review.csv"), "sample")
    pilot = getattr(args, "command", "") == "export-pilot"
    if pilot:
        groups, reviews = pilot_inputs(candidates, reviews, args.val_video, args.test_video)
    else:
        groups = unique_rows(read_csv(source / "groups.csv"), "video")
        patient_splits = {}
        for row in groups.values():
            patient, split = row["patient_id"].strip().casefold(), row["split"].strip()
            if not patient and not split:
                continue
            if not patient or split not in {"train", "val", "test"}:
                raise ValueError("Each assigned video needs a confirmed patient ID and a valid split")
            if patient_splits.setdefault(patient, split) != split:
                raise ValueError(f"Patient assigned to different splits: {patient}")

    valid = []
    previews = {"train": [], "val": [], "test": []}
    dispositions = []
    exact = {}
    for key, review in sorted(reviews.items()):
        row = candidates.get(key)
        if row is None or row["status"] != "review" or key != f"{row['video']}_frame_{int(row['annotated_index']):05d}" or not key.isascii() or not key.replace("_", "").isalnum():
            raise ValueError(f"Unknown review candidate: {key}")
        decision = review["decision"].strip()
        if not pilot and (decision not in {"", "approve", "approve_corrected", "reject"}
                          or (decision and not review["reviewer"].strip())):
            raise ValueError(f"Invalid or unsigned decision for {key}")
        if decision not in {"approve", "approve_corrected", "provisional_automatic"}:
            dispositions.append({"sample": key, "status": decision or "review"})
            continue
        group = groups[row["video"]]
        split = group["split"].strip()
        if split not in previews:
            raise ValueError(f"Missing confirmed split for {row['video']}")
        image, mask, image_hash, mask_hash = check_pair(
            source / "images" / f"{key}.png", source / "masks" / f"{key}.png", {0, 255})
        if (image_hash != row["image_sha256"] or image_hash != review["image_sha256"]
                or mask_hash != row["mask_sha256"]):
            raise ValueError(f"File differs from the reviewed pair: {key}")
        if decision == "approve_corrected":
            mask, mask_hash = read_png(source / "corrected_masks" / f"{key}.png")
            if mask.dtype != np.uint8 or mask.shape != image.shape[:2] or not set(np.unique(mask)).issubset({0, 255}):
                raise ValueError(f"Invalid corrected binary mask: {key}")
        if mask_hash != review["mask_sha256"]:
            raise ValueError(f"Mask differs from the signed review: {key}")
        input_color = (green(image) != 0) & (green_chroma(image) >= MIN_GREEN_CHROMA)
        if not np.any(mask) or np.count_nonzero(crop(input_color, tuple(map(int, row["roi"].split(","))))) >= 20:
            raise ValueError(f"Empty mask or possible annotation in input ROI: {key}")
        if digest((source / "previews" / f"{key}.png").read_bytes()) != row["preview_sha256"]:
            raise ValueError(f"Review preview changed: {key}")
        image, encoded, bounds = letterbox(image, (mask > 0).astype(np.uint8), args.size)
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        _, _, width, height = bounds
        resized_labels = cv2.resize(labels.astype(np.float64), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        if (not np.any(encoded) or not np.array_equal(np.unique(labels[mask > 0]),
                                                      np.unique(resized_labels[resized_labels > 0]))):
            raise ValueError(f"Resize removes a component in {key}; select a larger --size")
        fingerprint = digest(image.tobytes())
        if fingerprint in exact:
            raise ValueError(f"Exact duplicate input: {key} and {exact[fingerprint]}")
        exact[fingerprint] = key
        left, top, width, height = bounds
        view = thumbnail(image[top:top + height, left:left + width]).astype(np.int16)
        for other_split, entries in previews.items():
            if split == other_split:
                continue
            for other, pixels in entries:
                if np.abs(view - pixels).mean() <= 1.5:
                    raise ValueError(f"Possible cross-split duplicate: {key} and {other}")
        previews[split].append((key, view))
        valid.append(({"sample": key, "video": row["video"], "patient_id": group["patient_id"],
                       "split": split, "reviewer": review["reviewer"], "notes": review["notes"], "decision": decision,
                       "original_index": row["original_index"], "annotated_index": row["annotated_index"],
                       "source_image_sha256": image_hash, "candidate_mask_sha256": row["mask_sha256"], "source_mask_sha256": mask_hash,
                       "content_box": ",".join(map(str, bounds))}, image, encoded))
        dispositions.append({"sample": key, "status": "provisional" if pilot else "accepted"})

    if not all(previews.values()):
        raise ValueError("Need screened pairs in all three video splits" if pilot else
                         "Need approved pairs in three disjoint patient splits")
    if any(v.get("error") or v.get("decode_count_warning") for v in summary["videos"]):
        raise ValueError("Resolve source video errors and decode warnings before export")

    # Stage beside the destination so consumers never see a partial dataset.
    staging = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    staging.mkdir()
    for split in previews:
        for folder in ("images", "masks"):
            (staging / split / folder).mkdir(parents=True)
    for row, image, mask in valid:
        split = row["split"]
        filename = f"{row['sample']}.png"
        row["image"] = f"{split}/images/{filename}"
        row["mask"] = f"{split}/masks/{filename}"
        row["image_sha256"] = png(staging / row["image"], image)
        row["mask_sha256"] = png(staging / row["mask"], mask)
        saved_image, saved_image_hash = read_png(staging / row["image"])
        saved_mask, saved_mask_hash = read_png(staging / row["mask"])
        if (not np.array_equal(saved_image, image) or not np.array_equal(saved_mask, mask)
                or (saved_image_hash, saved_mask_hash) != (row["image_sha256"], row["mask_sha256"])):
            raise RuntimeError(f"Export verification failed for {filename}")
    write_csv(staging / "manifest.csv", [row for row, _, _ in valid])
    dispositions.extend({"sample": key, "status": "reject" if row["status"] == "rejected" else "review"}
                        for key, row in candidates.items() if key not in reviews)
    write_csv(staging / "dispositions.csv", dispositions)
    stats = {"counts": Counter(row["status"] for row in dispositions),
             "splits": {split: len(entries) for split, entries in previews.items()},
             "size": args.size, "classes": {"0": "background", "1": "reviewed_green_annotation"},
             "source_run": source.name}
    if pilot:
        stats.update(split_unit="video", patient_overlap="unknown", label_status="provisional",
                     video_splits={video: group["split"] for video, group in groups.items()},
                     classes={"0": "background", "1": "nerve"})
    (staging / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    staging.rename(output)
    print(json.dumps(stats))


def run_path(name):
    if not name or not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
        raise argparse.ArgumentTypeError("Use an ASCII run name with letters, numbers, hyphens or underscores")
    return RUNS / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("extract")
    scan.add_argument("output", type=run_path)
    scan.add_argument("--step", type=int, default=FRAME_STEP)
    scan.add_argument("--window", type=int, default=4)
    build = commands.add_parser("export")
    build.add_argument("source", type=run_path)
    build.add_argument("output", type=run_path)
    build.add_argument("--size", type=int, default=512)
    pilot = commands.add_parser("export-pilot")
    pilot.add_argument("source", type=run_path)
    pilot.add_argument("output", type=run_path)
    pilot.add_argument("--size", type=int, default=512)
    pilot.add_argument("--val-video", required=True)
    pilot.add_argument("--test-video", required=True)
    args = parser.parse_args()
    try:
        if args.command == "extract":
            if args.step < 1 or not 1 <= args.window <= 30:
                raise ValueError("Use a positive frame step and a search radius of 1–30 frames")
            extract(args.output, args)
        else:
            if args.size < 32 or args.size % 32:
                raise ValueError("Use a positive image size divisible by 32")
            export(args.source, args.output, args)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
