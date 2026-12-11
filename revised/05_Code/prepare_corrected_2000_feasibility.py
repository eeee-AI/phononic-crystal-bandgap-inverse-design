"""Select a reproducible 2,000-record corrected-gap feasibility subset.

This experiment uses 1,400 training, 300 validation, and 300 test records.
Selections are stratified by corrected center-frequency decile *within* each
pre-existing seed-42 full-data partition, so no record crosses partitions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/first_gap_gt1000_retrain_20261114"
OUT = ROOT / "outputs/feasibility_corrected_20261116/small_2000_total"
REQUESTED = {"train": 1400, "validation": 300, "test": 300}
PICK_SEED = 20261116


def read_rows() -> dict[str, tuple[list[str], str]]:
    by_stem: dict[str, tuple[list[str], str]] = {}
    with (SOURCE / "first_gap_training_compat.csv").open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) != 12 or row[0] in by_stem:
                raise ValueError("Malformed or duplicate corrected training row")
            by_stem[row[0]] = (row, row[0])
    if len(by_stem) != 4516:
        raise ValueError(f"Expected 4516 corrected samples, got {len(by_stem)}")
    return by_stem


def largest_remainder_alloc(counts: list[int], total: int) -> list[int]:
    raw = [total * count / sum(counts) for count in counts]
    alloc = [int(value) for value in raw]
    remaining = total - sum(alloc)
    for index in sorted(range(len(counts)), key=lambda i: (raw[i] - alloc[i], counts[i]), reverse=True)[:remaining]:
        alloc[index] += 1
    assert sum(alloc) == total and all(a <= c for a, c in zip(alloc, counts))
    return alloc


def select_stratified(rows: list[list[str]], number: int, seed: int) -> list[list[str]]:
    centers = np.array([float(row[10]) for row in rows])
    edges = np.quantile(centers, np.linspace(0.1, 0.9, 9))
    bins: dict[int, list[list[str]]] = defaultdict(list)
    for row in rows:
        bin_no = int(np.searchsorted(edges, float(row[10]), side="right"))
        bins[bin_no].append(row)
    groups = [bins[i] for i in range(10)]
    alloc = largest_remainder_alloc([len(group) for group in groups], number)
    rng = random.Random(seed)
    chosen = [row for group, n in zip(groups, alloc) for row in rng.sample(group, n)]
    return sorted(chosen, key=lambda row: row[0])


def main() -> None:
    source_hash = hashlib.sha256((SOURCE / "first_gap_training_compat.csv").read_bytes()).hexdigest()
    records = read_rows()
    partitions: dict[str, list[list[str]]] = defaultdict(list)
    with (SOURCE / "split_seed42.csv").open("r", newline="", encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            stem, split = item["image_stem"], item["split"]
            if stem not in records:
                raise ValueError(f"Split references an absent corrected image: {stem}")
            partitions[split].append(records[stem][0])
    if {k: len(v) for k, v in partitions.items()} != {"train": 3161, "validation": 677, "test": 678}:
        raise ValueError("The full-data seed-42 split has changed")
    selected = {
        split: select_stratified(partitions[split], count, PICK_SEED + i)
        for i, (split, count) in enumerate(REQUESTED.items())
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "selected_2000_compat.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for split in REQUESTED:
            writer.writerows(selected[split])
    with (OUT / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_stem", "center_hz", "width_hz", "physical_lower_band"])
        for split in REQUESTED:
            for row in selected[split]:
                writer.writerow([split, row[0], row[10], row[11], row[7]])
    info = {
        "source_sha256": source_hash,
        "selection_seed": PICK_SEED,
        "selection_rule": "Center-frequency decile stratification within each fixed seed-42 full-data partition",
        "counts": {k: len(v) for k, v in selected.items()},
        "note": "This is 2,000 total records, not 2,000 training records; two models share exactly this subset.",
    }
    (OUT / "selection_audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
