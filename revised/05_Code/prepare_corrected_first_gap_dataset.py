"""Combine corrected Bloch-gap CSVs and prepare a leakage-free first-gap dataset."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import random


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = Path(r"D:\桌面\inp")
IMAGE_DIR = ROOT / "数据处理" / "128x128"
OUT_DIR = ROOT / "outputs" / "first_gap_retrain_20261114"
SOURCE_GLOB = "all_corrected_gaps-*.csv"
EXTRA_FIELDS = ["gap_rank", "image_stem", "source_files"]
SEED = 42


def read_sources():
    source_paths = sorted(SOURCE_DIR.glob(SOURCE_GLOB))
    if len(source_paths) != 6:
        raise RuntimeError(f"Expected 6 input CSVs, found {len(source_paths)}: {source_paths}")
    fieldnames = None
    by_key = {}
    sources_by_key = defaultdict(set)
    input_count = 0
    for path in source_paths:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            elif reader.fieldnames != fieldnames:
                raise ValueError(f"Header differs in {path}")
            for row in reader:
                input_count += 1
                key = (row["case_key"], int(row["physical_lower_band"]))
                previous = by_key.get(key)
                if previous is not None and previous != row:
                    raise ValueError(f"Conflicting duplicate case/band in {path}: {key}")
                by_key[key] = row
                sources_by_key[key].add(path.name)
    return source_paths, fieldnames, by_key, sources_by_key, input_count


def image_stem(model_name):
    if not (model_name.startswith("model_") and model_name.endswith("_c3d6")):
        raise ValueError(f"Unexpected canonical model name: {model_name}")
    return model_name[len("model_") : -len("_c3d6")]


def validate(rows):
    params_to_case = {}
    case_to_params = {}
    for row in rows:
        case = row["case_key"]
        param = row["param_key"]
        if case in case_to_params and case_to_params[case] != param:
            raise ValueError(f"One case has conflicting parameters: {case}")
        if param in params_to_case and params_to_case[param] != case:
            raise ValueError(f"One parameter set has multiple cases: {param}")
        case_to_params[case] = param
        params_to_case[param] = case
        lower_band = int(row["physical_lower_band"])
        upper_band = int(row["physical_upper_band"])
        lo = float(row["lower_edge_hz"])
        hi = float(row["upper_edge_hz"])
        center = float(row["center_hz"])
        width = float(row["width_hz"])
        relative = float(row["relative_width_percent"])
        if upper_band != lower_band + 1 or width <= 0 or lo < 0:
            raise ValueError(f"Invalid gap definition: {row}")
        if not math.isclose(hi - lo, width, abs_tol=0.011):
            raise ValueError(f"Width mismatch: {row}")
        if not math.isclose((hi + lo) / 2, center, abs_tol=0.011):
            raise ValueError(f"Center mismatch: {row}")
        if not math.isclose(100 * width / center, relative, abs_tol=0.001):
            raise ValueError(f"Relative width mismatch: {row}")
        if int(row["sampled_k_points"]) != 22:
            raise ValueError(f"Unexpected sampled k-point count: {row}")
        if not (IMAGE_DIR / f'{row["image_stem"]}.png').is_file():
            raise FileNotFoundError(f'Missing hole image: {row["image_stem"]}.png')


def write_csv(path, fieldnames, rows, header=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        if header:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(stream)
            writer.writerows(rows)


def main():
    paths, fields, by_key, sources_by_key, n_input = read_sources()
    rows = []
    for key, original in by_key.items():
        row = dict(original)
        row["image_stem"] = image_stem(row["canonical_model"])
        row["source_files"] = ";".join(sorted(sources_by_key[key]))
        rows.append(row)
    rows.sort(key=lambda r: (r["case_key"], int(r["physical_lower_band"])))
    for index, row in enumerate(rows):
        row["gap_rank"] = 1 if index == 0 or row["case_key"] != rows[index - 1]["case_key"] else rows[index - 1]["gap_rank"] + 1
    validate(rows)
    first_rows = [row for row in rows if row["gap_rank"] == 1]
    if len({row["case_key"] for row in first_rows}) != len(first_rows):
        raise AssertionError("First-gap table is not one row per independent case")
    output_fields = list(fields) + EXTRA_FIELDS
    write_csv(OUT_DIR / "all_corrected_gaps_dedup.csv", output_fields, rows)
    write_csv(OUT_DIR / "first_positive_gap_per_structure.csv", output_fields, first_rows)

    # The original model loader expects a headerless CSV with image stem in
    # column 0 and a single target in column 10. Column 11 supports width.
    compat = [
        [r["image_stem"], r["r0"], r["r1"], r["r2"], r["t0"], r["t1"], r["t2"],
         r["physical_lower_band"], r["lower_edge_hz"], r["upper_edge_hz"],
         r["center_hz"], r["width_hz"]]
        for r in first_rows
    ]
    write_csv(OUT_DIR / "first_gap_training_compat.csv", [], compat, header=False)

    shuffled = first_rows.copy()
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
        for r in first_rows
    ]
    write_csv(OUT_DIR / "split_seed42.csv", list(split_rows[0]), split_rows)

    audit = {
        "source_directory": str(SOURCE_DIR),
        "source_files": {p.name: {"sha256": sha256(p.read_bytes()).hexdigest()} for p in paths},
        "definition": "The first positive complete gap for each unique case_key, ordered by physical_lower_band; not necessarily the gap between bands 1 and 2.",
        "input_gap_rows": n_input,
        "exact_duplicate_gap_rows_removed": n_input - len(rows),
        "deduplicated_gap_rows": len(rows),
        "unique_structures_with_positive_gap": len(first_rows),
        "missing_images": 0,
        "sampled_k_points": 22,
        "first_gap_lower_band_distribution": dict(sorted(Counter(int(r["physical_lower_band"]) for r in first_rows).items())),
        "split": {"seed": SEED, "train": n_train, "validation": n_val, "test": n - n_train - n_val},
        "training_compat_columns": ["image_stem", "r0", "r1", "r2", "t0", "t1", "t2", "physical_lower_band", "lower_edge_hz", "upper_edge_hz", "center_hz", "width_hz"],
    }
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("source_files", "training_compat_columns")}, ensure_ascii=False, indent=2))
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
