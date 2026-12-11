"""Replay the original corrected-label preparation without running FEM.

The original three preparation scripts are imported unchanged. Only their
input/output locations are configured here. Original hole images are required
for the original scripts' image-existence checks; they are not in the minimal
six-case archive. The output directory must be new.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


CODE = Path(__file__).resolve().parent


def load_original(name):
    spec = importlib.util.spec_from_file_location(name, CODE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = args.image_dir.resolve()
    output = args.output.resolve()
    if not images.is_dir():
        raise FileNotFoundError(images)
    if output.exists():
        raise FileExistsError("Use a new output directory: " + str(output))

    sources = CODE / "dataset_sources"
    recorded = json.loads((sources / "source_dataset_audit.json").read_text(encoding="utf-8"))
    for filename, info in recorded["source_files"].items():
        actual = hashlib.sha256((sources / filename).read_bytes()).hexdigest()
        if actual != info["sha256"]:
            raise ValueError("Source CSV checksum mismatch: " + filename)

    first = load_original("prepare_corrected_first_gap_dataset")
    filtered = load_original("prepare_first_gap_gt1000")
    subset = load_original("prepare_corrected_2000_feasibility")
    first.SOURCE_DIR = sources
    first.IMAGE_DIR = images
    first.OUT_DIR = output / "first_gap_retrain_20261114"
    filtered.BASE = first.OUT_DIR
    filtered.OUT = output / "first_gap_gt1000_retrain_20261114"
    filtered.IMAGE_DIR = images
    subset.SOURCE = filtered.OUT
    subset.OUT = output / "feasibility_corrected_20261116" / "small_2000_total"
    first.main()
    filtered.main()
    subset.main()

    references = [
        (filtered.OUT, CODE / "outputs/first_gap_gt1000_retrain_20261114",
         ["first_gap_width_gt1000_hz.csv", "first_gap_training_compat.csv", "split_seed42.csv"]),
        (subset.OUT, CODE / "outputs/feasibility_corrected_20261116/small_2000_total",
         ["selected_2000_compat.csv", "split_manifest.csv"]),
    ]
    matches = []
    for rebuilt, original, names in references:
        for name in names:
            actual = hashlib.sha256((rebuilt / name).read_bytes()).hexdigest()
            expected = hashlib.sha256((original / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError("Rebuilt data differ from archived reference: " + name)
            matches.append({"file": str((rebuilt / name).relative_to(output)),
                            "sha256": actual, "identical_to_reference": True})
    report = {"verified_files": matches,
              "first_positive_gap_structures": 4947,
              "width_gt_1000_hz_structures": 4516,
              "full_split": {"train": 3161, "validation": 677, "test": 678},
              "subset_split": {"train": 1400, "validation": 300, "test": 300},
              "fem_rerun": False}
    (output / "rebuild_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("All five reconstructed label/split files match the archived references byte-for-byte.")


if __name__ == "__main__":
    main()
