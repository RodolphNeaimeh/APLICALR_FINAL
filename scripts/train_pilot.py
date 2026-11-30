"""Verify, train and evaluate the APLICALR nerve segmentation pilot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/06_dataset/runs/group-a-pilot"
SPLITS = {"train": 156, "val": 18, "test": 19}


def read_pair(root, row):
    with Image.open(root / row["image"]) as image, Image.open(root / row["mask"]) as mask:
        if image.mode != "L" or mask.mode != "L" or image.size != (512, 512) or mask.size != image.size:
            raise ValueError(f"Expected matching 512x512 grayscale files for {row['sample']}")
        return np.array(image), np.array(mask)


def verify(root):
    path = root / "manifest.csv"
    manifest_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["split"] for row in rows) != SPLITS:
        raise ValueError("Unexpected split counts for this pilot")
    found, groups = set(), {}
    for row in rows:
        key, split, video = row["sample"], row["split"], row["video"]
        if key in found or not key.replace("_", "").isalnum() or groups.setdefault(video, split) != split:
            raise ValueError(f"Invalid sample or video crosses splits: {key}")
        found.add(key)
        for kind in ("image", "mask"):
            if row[kind] != f"{split}/{kind}s/{key}.png":
                raise ValueError(f"Unexpected {kind} path for {key}")
            if hashlib.sha256((root / row[kind]).read_bytes()).hexdigest() != row[f"{kind}_sha256"]:
                raise ValueError(f"Checksum mismatch: {row[kind]}")
        _, mask = read_pair(root, row)
        x, y, w, h = map(int, row["content_box"].split(","))
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 512 or y + h > 512:
            raise ValueError(f"Invalid content box for {key}")
        if set(np.unique(mask)) != {0, 1} or mask.sum() != mask[y:y+h, x:x+w].sum():
            raise ValueError(f"Expected populated 0/1 mask inside content box: {key}")
    print(f"Verified {dict(SPLITS)} in {root}", flush=True)
    return rows, manifest_hash


def build_model(nn, torch):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(4, o),
                             nn.ReLU(), nn.Conv2d(o, o, 3, padding=1, bias=False),
                             nn.GroupNorm(4, o), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList(block(i, o) for i, o in ((1, 16), (16, 32), (32, 64)))
            self.pool = nn.MaxPool2d(2)
            self.center = block(64, 128)
            self.up = nn.ModuleList(nn.ConvTranspose2d(i, o, 2, stride=2)
                                    for i, o in ((128, 64), (64, 32), (32, 16)))
            self.decoders = nn.ModuleList(block(2 * o, o) for o in (64, 32, 16))
            self.output = nn.Conv2d(16, 1, 1)

        def forward(self, image):
            skips = []
            for block in self.encoders:
                image = block(image)
                skips.append(image)
                image = self.pool(image)
            image = self.center(image)
            for up, block, skip in zip(self.up, self.decoders, reversed(skips)):
                image = block(torch.cat((up(image), skip), dim=1))
            return self.output(image)

    return UNet()


def make_loader(torch, root, rows, split, batch, seed, limit=None):
    selected = [row for row in rows if row["split"] == split][:limit]

    class Pairs(torch.utils.data.Dataset):
        def __len__(self):
            return len(selected)

        def __getitem__(self, index):
            row = selected[index]
            image, mask = read_pair(root, row)
            x, y, w, h = map(int, row["content_box"].split(","))
            valid = np.zeros_like(mask)
            valid[y:y+h, x:x+w] = 1
            return (torch.from_numpy(image[None]).float() / 255,
                    torch.from_numpy(mask[None]).float(), torch.from_numpy(valid[None]).float(),
                    row["sample"])

    return torch.utils.data.DataLoader(Pairs(), batch_size=batch, shuffle=split == "train",
                                       generator=torch.Generator().manual_seed(seed))


def scores(torch, prediction, target, valid):
    pred = (prediction >= 0.5).float() * valid
    actual = target * valid
    intersection = (pred * actual).flatten(1).sum(1)
    sizes = pred.flatten(1).sum(1) + actual.flatten(1).sum(1)
    return 2 * intersection / sizes, intersection / (sizes - intersection)


def preview(path, image, target, prediction):
    panels = [Image.fromarray(np.uint8(x[0].detach().cpu().numpy() * 255)).convert("RGB")
              for x in (image, target, prediction)]
    canvas = Image.new("RGB", (1536, 540))
    draw = ImageDraw.Draw(canvas)
    for i, (name, panel) in enumerate(zip(("Ultrasound", "Reference mask", "Prediction"), panels)):
        canvas.paste(panel, (512 * i, 28))
        draw.text((512 * i + 8, 8), name, fill="white")
    canvas.save(path)


def run_epoch(torch, nn, model, loader, device, optimizer=None, output=None):
    model.train(optimizer is not None)
    loss_sum = 0.0
    metrics = []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, valid, names in loader:
            x, y, valid = (t.to(device) for t in (x, y, valid))
            logits = model(x)
            probabilities = logits.sigmoid()
            bce = (nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
                   * valid).sum() / valid.sum()
            numerator = 2 * (probabilities * y * valid).flatten(1).sum(1)
            denominator = ((probabilities + y) * valid).flatten(1).sum(1)
            loss = bce + (1 - (numerator + 1) / (denominator + 1)).mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach()) * len(names)
            dice, iou = scores(torch, probabilities.detach(), y, valid)
            for i, (name, d, j) in enumerate(zip(names, dice.tolist(), iou.tolist())):
                metrics.append({"sample": name, "dice": d, "iou": j})
                if output is not None:
                    preview(output / f"{name}.png", x[i], y[i],
                            (probabilities[i] >= 0.5).float() * valid[i])
    return {"loss": loss_sum / len(metrics), "dice": float(np.mean([m["dice"] for m in metrics])),
            "iou": float(np.mean([m["iou"] for m in metrics]))}, metrics


def train(args, torch, nn, device, rows, manifest_hash):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(nn, torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    training = make_loader(torch, args.data, rows, "train", args.batch_size, args.seed,
                           limit=4 if args.smoke else None)
    validation = (None if args.smoke else
                  make_loader(torch, args.data, rows, "val", args.batch_size, args.seed))
    args.output.mkdir(parents=True, exist_ok=False)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        train_stats, _ = run_epoch(torch, nn, model, training, device, optimizer)
        monitor, _ = run_epoch(torch, nn, model, validation or training, device)
        history.append({"epoch": epoch, "train": train_stats,
                        "smoke_fit" if args.smoke else "validation": monitor})
        print(json.dumps(history[-1]), flush=True)
        if monitor["dice"] > best:
            best = monitor["dice"]
            torch.save({"weights": model.state_dict(), "manifest_sha256": manifest_hash,
                        "smoke": args.smoke, "epoch": epoch, "validation_dice": best},
                       args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.smoke:
        sample_dir = args.output / "previews"
        sample_dir.mkdir()
        run_epoch(torch, nn, model, training, device, output=sample_dir)


def evaluate(args, torch, nn, device, rows, manifest_hash):
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint["smoke"] or checkpoint["manifest_sha256"] != manifest_hash:
        raise ValueError("Use a full pilot checkpoint trained on this verified dataset")
    model = build_model(nn, torch).to(device)
    model.load_state_dict(checkpoint["weights"])
    test = make_loader(torch, args.data, rows, "test", args.batch_size, 0)
    args.output.mkdir(parents=True, exist_ok=False)
    panels = args.output / "previews"
    panels.mkdir()
    stats, metrics = run_epoch(torch, nn, model, test, device, output=panels)
    stats.update(scope="held-out video Image012", samples=len(metrics), checkpoint_epoch=checkpoint["epoch"])
    (args.output / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with (args.output / "per_frame.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample", "dice", "iou"])
        writer.writeheader()
        writer.writerows(metrics)
    print(json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    training = commands.add_parser("train")
    testing = commands.add_parser("evaluate")
    for command in (training, testing):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=2)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--seed", type=int, default=17)
    training.add_argument("--smoke", action="store_true")
    testing.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    rows, manifest_hash = verify(args.data)
    if args.command == "verify":
        return
    if args.batch_size < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("Batch size and epochs must be positive")
    try:
        import torch
        from torch import nn
    except ImportError:
        parser.error("Install PyTorch for the lab PC using the instructions in LAB-START.md")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot see the GPU. Check the lab driver and PyTorch build.")
    device = torch.device(args.device)
    print(f"PyTorch {torch.__version__}; device: {torch.cuda.get_device_name() if args.device == 'cuda' else device}",
          flush=True)
    if args.command == "train":
        train(args, torch, nn, device, rows, manifest_hash)
    else:
        evaluate(args, torch, nn, device, rows, manifest_hash)


if __name__ == "__main__":
    main()
