"""Prioritize candidate masks using technical flags from the extraction report."""
import argparse
from collections import Counter

from prepare_dataset import read_csv, run_path, write_csv


def priority(row):
    flags = set(row["flags"].split("|")) - {""}
    if row["status"] != "review":
        return "4_alignment_rejected"
    if "empty_mask" in flags:
        return "3_empty_mask"
    if flags:
        return "2_inspect_flag"
    return "1_inspect_first"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=run_path)
    args = parser.parse_args()
    rows = []
    for row in read_csv(args.run / "extraction.csv"):
        sample = row["sample"]
        rows.append({
            "priority": priority(row),
            "sample": sample,
            "video": row["video"],
            "mask_pixels": row.get("mask_pixels", ""),
            "flags": row["flags"],
            "preview": f"previews/{sample}.png" if row["status"] == "review" else "",
        })
    rows.sort(key=lambda row: (row["priority"], row["sample"]))
    output = args.run / "review_queue.csv"
    write_csv(output, rows)
    print(output.name, dict(Counter(row["priority"] for row in rows)))


if __name__ == "__main__":
    main()
