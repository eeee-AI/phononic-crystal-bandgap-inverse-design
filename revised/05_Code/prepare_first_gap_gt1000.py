"""Filter the first positive corrected gap to width > 1000 Hz, then split."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import random
import shutil


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs" / "first_gap_retrain_20261114"
OUT = ROOT / "outputs" / "first_gap_gt1000_retrain_20261114"
IMAGE_DIR = ROOT / "数据处理" / "128x128"
THRESHOLD_HZ = 1000.0
SEED = 42


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows, header=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        if header:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(file)
            writer.writerows(rows)


def main():
    base_audit = json.loads((BASE / "dataset_audit.json").read_text(encoding="utf-8"))
    all_src = BASE / "all_corrected_gaps_dedup.csv"
    first_src = BASE / "first_positive_gap_per_structure.csv"
    fields, all_rows = read_csv(all_src)
    first_fields, first_rows = read_csv(first_src)
    assert fields == first_fields and len(all_rows) == 13446 and len(first_rows) == 4947
    assert all(row["gap_rank"] == "1" for row in first_rows)
    selected = [row for row in first_rows if float(row["width_hz"]) > THRESHOLD_HZ]
    assert all(float(row["width_hz"]) > THRESHOLD_HZ for row in selected)
    assert len({row["case_key"] for row in selected}) == len(selected)
    for row in selected:
        assert (IMAGE_DIR / f'{row["image_stem"]}.png').is_file()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(all_src, OUT / all_src.name)
    write_csv(OUT / "first_gap_width_gt1000_hz.csv", fields, selected)
    compat = [
        [r["image_stem"], r["r0"], r["r1"], r["r2"], r["t0"], r["t1"], r["t2"],
         r["physical_lower_band"], r["lower_edge_hz"], r["upper_edge_hz"],
         r["center_hz"], r["width_hz"]]
        for r in selected
    ]
    write_csv(OUT / "first_gap_training_compat.csv", [], compat, header=False)
    shuffled = selected.copy()
    random.Random(SEED).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    split_by_case = {}
    for i, row in enumerate(shuffled):
        split_by_case[row["case_key"]] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    split_rows = [
        {"case_key": r["case_key"], "image_stem": r["image_stem"], "split": split_by_case[r["case_key"]],
         "center_hz": r["center_hz"], "width_hz": r["width_hz"]}
        for r in selected
    ]
    write_csv(OUT / "split_seed42.csv", list(split_rows[0]), split_rows)
    audit = {
        "source_files_sha256": base_audit["source_files"],
        "all_gap_rows": len(all_rows),
        "first_positive_gap_structures_before_filter": len(first_rows),
        "threshold_rule": "Select the first positive gap by lowest physical_lower_band, then retain only width_hz > 1000.0 Hz. Do not substitute a later gap when the first is too narrow.",
        "threshold_hz_exclusive": THRESHOLD_HZ,
        "first_gap_exactly_1000_hz_excluded": sum(float(r["width_hz"]) == THRESHOLD_HZ for r in first_rows),
        "selected_first_gap_rows": len(selected),
        "excluded_width_le_1000_hz": len(first_rows) - len(selected),
        "image_matches": len(selected),
        "sampled_k_points": 22,
        "first_gap_lower_band_distribution": dict(sorted(Counter(int(r["physical_lower_band"]) for r in selected).items())),
        "split": {"seed": SEED, "train": n_train, "validation": n_val, "test": n - n_train - n_val},
        "training_compat_columns": ["image_stem", "r0", "r1", "r2", "t0", "t1", "t2", "physical_lower_band", "lower_edge_hz", "upper_edge_hz", "center_hz", "width_hz"],
    }
    (OUT / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("source_files_sha256", "training_compat_columns")}, ensure_ascii=False, indent=2))
    print("training CSV SHA-256", sha256((OUT / "first_gap_training_compat.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
