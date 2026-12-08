"""Select a pilot threshold on Image010, then compare it with 0.5 on Image012."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from train_pilot import DEFAULT_DATA, build_model, make_loader, verify

THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
METRICS = ("dice", "iou", "precision", "recall", "area_ratio")


def save_preview(path, image, target, prediction, baseline):
    grayscale = (image * 255).astype(np.uint8)
    overlay = np.repeat(grayscale[:, :, None], 3, axis=2)
    overlay[target & prediction] = (48, 220, 100)
    overlay[target & ~prediction] = (255, 215, 65)
    overlay[~target & prediction & baseline] = (255, 80, 85)
    overlay[~target & prediction & ~baseline] = (235, 85, 235)
    height, width = grayscale.shape
    canvas = Image.new("RGB", (2 * width, height + 44))
    canvas.paste(Image.fromarray(grayscale), (0, 44))
    canvas.paste(Image.fromarray(overlay), (width, 44))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Ultrasound", fill="white")
    draw.text((width + 8, 8), "Green: overlap   Yellow: missed reference", fill="white")
    draw.text((width + 8, 24), "Red: false positive at 0.5   Magenta: added false positive", fill="white")
    canvas.save(path)


def evaluate(torch, model, loader, device, outputs):
    frames = {threshold: [] for threshold in outputs}
    with torch.inference_mode():
        for images, targets, valid, names in loader:
            probabilities = model(images.to(device)).sigmoid().cpu().numpy()
            targets = targets.numpy()[:, 0].astype(bool)
            valid = valid.numpy()[:, 0].astype(bool)
            for image, probability, target, content, name in zip(
                images.numpy()[:, 0], probabilities[:, 0], targets, valid, names
            ):
                target = target & content
                reference_pixels = int(target.sum())
                baseline = (probability >= 0.5) & content
                for threshold, output in outputs.items():
                    prediction = (probability >= threshold) & content
                    predicted_pixels = int(prediction.sum())
                    overlap = int((prediction & target).sum())
                    frames[threshold].append({
                        "sample": name,
                        "dice": 2 * overlap / (predicted_pixels + reference_pixels),
                        "iou": overlap / (predicted_pixels + reference_pixels - overlap),
                        "precision": overlap / predicted_pixels if predicted_pixels else 0.0,
                        "recall": overlap / reference_pixels,
                        "area_ratio": predicted_pixels / reference_pixels,
                        "predicted_pixels": predicted_pixels,
                        "reference_pixels": reference_pixels,
                        "false_positive_pixels": predicted_pixels - overlap,
                    })
                    if output is not None:
                        save_preview(output / "previews" / f"{name}.png",
                                     image, target, prediction, baseline)
    return frames


def summarize(frames):
    return {"samples": len(frames), **{
        metric: mean(frame[metric] for frame in frames) for metric in METRICS
    }}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    import torch

    rows, manifest_hash = verify(args.data)
    for split, expected_video in (("val", "Image010"), ("test", "Image012")):
        if {row["video"] for row in rows if row["split"] == split} != {expected_video}:
            raise ValueError(f"Expected only {expected_video} in {split}")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint["smoke"] or checkpoint["manifest_sha256"] != manifest_hash:
        raise ValueError("Use a full pilot checkpoint trained on this verified dataset")
    model = build_model(torch.nn, torch).to(device)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    metadata = {
        "checkpoint_epoch": checkpoint["epoch"],
        "manifest_sha256": manifest_hash,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(device),
        "torch_version": torch.__version__,
    }

    sweep = args.results / "threshold-sweep"
    baseline_output = args.results / "test-threshold-0.5"
    selected_output = args.results / "test-threshold-selected"
    for output in (sweep, baseline_output, selected_output):
        if output.exists():
            raise FileExistsError(output)
    sweep.mkdir(parents=True)
    validation = make_loader(torch, args.data, rows, "val", 2, 17)
    frames = evaluate(torch, model, validation, device, dict.fromkeys(THRESHOLDS))
    summaries = [{"threshold": threshold, **summarize(scores)}
                 for threshold, scores in frames.items()]
    selected = max(summaries, key=lambda row: (row["dice"], row["threshold"]))["threshold"]
    write_json(sweep / "metrics.json", {
        **metadata, "scope": "validation video Image010", "selected_threshold": selected,
        "selection_rule": "Highest mean frame Dice, with ties going to the higher threshold",
        "thresholds": summaries,
    })
    print(f"Selected {selected} on Image010", flush=True)

    for output in (baseline_output, selected_output):
        (output / "previews").mkdir(parents=True)
    test = make_loader(torch, args.data, rows, "test", 2, 17)
    frames = evaluate(torch, model, test, device, {0.5: baseline_output, selected: selected_output})
    for threshold, output in ((0.5, baseline_output), (selected, selected_output)):
        scores = frames[threshold]
        write_json(output / "metrics.json", {
            **metadata, "scope": "held-out video Image012", "threshold": threshold,
            **summarize(scores),
        })
        with (output / "per_frame.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
    if selected == 0.5:
        from shutil import copyfile

        for preview in (selected_output / "previews").glob("*.png"):
            copyfile(preview, baseline_output / "previews" / preview.name)


if __name__ == "__main__":
    main()
