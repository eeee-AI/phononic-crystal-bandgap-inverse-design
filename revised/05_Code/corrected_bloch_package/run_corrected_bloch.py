"""Recompute corrected in-plane Bloch gaps from the existing model_* INPs.

Copy this script and verified_params_30000.csv to each machine, then run:
python run_corrected_bloch.py

The script uses the existing mesh; it does not remesh or relabel old .dat files.
It computes all positive M-Gamma-X-M path-sampled gaps (no 1000-Hz cutoff).
Old numbered INPs are removed only after every unique calculation and CSV check
has succeeded. Run with --preflight to inspect the inventory without Abaqus.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile


# ============================ CONFIG: edit here ============================
# Empty means auto-detect exactly one of 5_19, 30, 40, 50 beside the package
# or under C:\Users\pc\Desktop. If a machine has more than one, specify its folder here.
INPUT_ROOTS: list[Path] = []
AUTO_INPUT_NAMES = ("5_19", "30", "40", "50")
DESKTOP_ROOT = Path(r"C:\Users\pc\Desktop")
PARAMS_FILE = Path(__file__).resolve().with_name("verified_params_30000.csv")
# None saves to C:\Users\pc\Desktop\results_<input_folder>.
OUTPUT_ROOT: Path | None = None
ABAQUS_COMMAND = Path(r"D:\SIMULIA\Commands\abaqus.bat")
# Optional final merge on one computer after copying results_* to the desktop.
MERGE_RESULT_ROOTS: list[Path] = []
MERGED_OUTPUT_ROOT = DESKTOP_ROOT / "merged_results"
FINAL_DATASET_ZIP = DESKTOP_ROOT / "corrected_bandgap_dataset.zip"

LATTICE_A_MM = 33.0
MAX_PARALLEL_JOBS = 1       # Keep at one until shared Abaqus license capacity is confirmed.
CPUS_PER_JOB = 1
KEEP_ODB = False            # .dat files are always retained.
DELETE_OLD_NUMBERED_INPS_AFTER_SUCCESS = False
# ===========================================================================

# SHA256 of the normalized LAST 30,000 nonblank lines of the verified
# D:\桌面\网络对比\params.txt. The similarly named 代码交付\params_30000.txt is NOT
# the matching parameter block for the meshes examined in D:\桌面\5_19.
EXPECTED_PARAMS_SHA256 = "5abcc27ab6b7ad6bfd9ecbb8c354db1863dac4e2183c26711c39408bc06f6ac9"
PROTOCOL = "in_plane_bloch_corrected_path_u2_unpinned_v1"
MESH_RE = re.compile(r"^model_(?P<area>\d+)_(?P<idx>\d{5})_c3d6_node_element\.inp$", re.I)
GAP_FIELDS = [
    "case_key", "canonical_model", "original_idx", "area_bin_percent",
    "r0", "r1", "r2", "t0", "t1", "t2", "param_key",
    "physical_lower_band", "physical_upper_band", "lower_edge_hz",
    "upper_edge_hz", "center_hz", "width_hz", "relative_width_percent",
    "lower_edge_k_point", "upper_edge_k_point", "sampled_k_points",
]


class AbaqusLicenseError(RuntimeError):
    """Abaqus could not check out a solver license; stop the whole batch."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def resolved_input_roots() -> list[Path]:
    if INPUT_ROOTS:
        return [p.resolve() for p in INPUT_ROOTS]
    package_dir = Path(__file__).resolve().parent
    parents = (package_dir, package_dir.parent, DESKTOP_ROOT)
    found: dict[str, Path] = {}
    for parent in parents:
        for name in AUTO_INPUT_NAMES:
            candidate = (parent / name).resolve()
            if candidate.is_dir() and next(candidate.rglob("model_*_c3d6_node_element.inp"), None):
                found[str(candidate).casefold()] = candidate
    if len(found) != 1:
        raise ValueError(
            "Auto-detection expected exactly one populated 5_19/30/40/50 folder; "
            f"found {list(found.values())}. Edit INPUT_ROOTS in the CONFIG block."
        )
    return list(found.values())


def resolved_output_root(roots: list[Path]) -> Path:
    if OUTPUT_ROOT is not None:
        return OUTPUT_ROOT.resolve()
    suffix = roots[0].name if len(roots) == 1 else "combined"
    return (DESKTOP_ROOT / f"results_{suffix}").resolve()


def resolved_abaqus_command() -> Path:
    if ABAQUS_COMMAND.is_file():
        return ABAQUS_COMMAND.resolve()
    located = shutil.which("abaqus") or shutil.which("abaqus.bat")
    if located:
        return Path(located).resolve()
    raise FileNotFoundError(f"Abaqus command not found at {ABAQUS_COMMAND} or on PATH")


def read_verified_params(path: Path) -> tuple[dict[int, tuple[str, ...]], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Verified params file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as stream:
        lines = list(deque((line.strip() for line in stream if line.strip()), maxlen=30000))
    if len(lines) != 30000:
        raise ValueError("The verified parameter block must contain exactly 30,000 rows")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    if digest != EXPECTED_PARAMS_SHA256:
        raise ValueError(
            "Parameter block hash mismatch. Use the last 30,000 rows of "
            "D:\\桌面\\网络对比\\params.txt, NOT 代码交付\\params_30000.txt. "
            f"Observed SHA256: {digest}"
        )
    result: dict[int, tuple[str, ...]] = {}
    for expected_idx, line in enumerate(lines, 1):
        fields = line.split(",")
        if len(fields) != 7 or fields[0] != str(expected_idx):
            raise ValueError(f"Malformed parameter row {expected_idx}: {line[:120]}")
        values = tuple(fields[1:])
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError(f"Non-finite parameter at index {expected_idx}")
        result[expected_idx] = values
    return result, digest


def template_properties(path: Path) -> tuple[str, int]:
    source = path.read_text(encoding="ascii", errors="ignore")
    material = re.search(r"^\*Material\b.*?(?=^\*Step\b)", source,
                         flags=re.I | re.M | re.S)
    freq = re.search(r"^\*Frequency[^\n]*\n\s*(\d+)", source, flags=re.I | re.M)
    if not material or not freq:
        raise ValueError(f"Missing material or frequency step in {path}")
    mode_count = int(freq.group(1))
    if mode_count < 4 or mode_count % 2:
        raise ValueError(f"Unexpected numerical mode count {mode_count} in {path}")
    normalized = "".join(material.group(0).lower().split())
    material_hash = hashlib.sha256(normalized.encode("ascii")).hexdigest()
    return material_hash, mode_count


def discover(params: dict[int, tuple[str, ...]], roots: list[Path]) -> list[dict]:
    sources: list[dict] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"INPUT_ROOT does not exist: {root}")
        for mesh in root.rglob("model_*_c3d6_node_element.inp"):
            mesh = mesh.resolve()
            if mesh in seen:
                continue
            seen.add(mesh)
            match = MESH_RE.fullmatch(mesh.name)
            if not match:
                raise ValueError(f"Unrecognized model/parameter filename: {mesh}")
            idx = int(match.group("idx"))
            if idx not in params:
                raise ValueError(f"No verified parameter row for model {mesh.name}")
            prefix = mesh.name.removesuffix("_node_element.inp")
            expected = [mesh.with_name(f"{prefix}_{i}.inp") for i in range(1, 22)]
            missing = [str(p) for p in expected if not p.is_file()]
            if missing:
                raise ValueError(f"Missing legacy numbered INPs for {prefix}: {missing[:3]}")
            actual_numbers = set()
            for p in mesh.parent.glob(prefix + "_*.inp"):
                m = re.fullmatch(re.escape(prefix) + r"_(\d+)\.inp", p.name)
                if m:
                    actual_numbers.add(int(m.group(1)))
            if actual_numbers != set(range(1, 22)):
                raise ValueError(f"Unexpected numbered INPs for {prefix}: {sorted(actual_numbers)}")
            material_hash, modes = template_properties(expected[0])
            values = params[idx]
            param_key = ",".join(values)
            mesh_hash = sha256_file(mesh)
            key_text = f"{PROTOCOL}|{LATTICE_A_MM:.12g}|{mesh_hash}|{material_hash}|{modes}"
            case_key = hashlib.sha256(key_text.encode("ascii")).hexdigest()
            sources.append({
                "model": prefix, "original_idx": idx,
                "area_bin_percent": int(match.group("area")),
                "source_dir": str(mesh.parent), "source_mesh": str(mesh),
                "source_template": str(expected[0]),
                "legacy_inps": [str(p) for p in expected],
                "legacy_stamps": [(p.stat().st_size, p.stat().st_mtime_ns) for p in expected],
                "mesh_sha256": mesh_hash, "material_sha256": material_hash,
                "mode_count": modes, "case_key": case_key,
                "param_key": param_key,
                **dict(zip(("r0", "r1", "r2", "t0", "t1", "t2"), values)),
            })
    if not sources:
        raise ValueError("No complete model_*_c3d6 INP families were found")
    sources.sort(key=lambda row: (row["original_idx"], row["model"]))
    return sources


def validate_dedup(sources: list[dict]) -> dict[str, list[dict]]:
    by_param: dict[str, list[dict]] = {}
    by_mesh: dict[str, list[dict]] = {}
    for row in sources:
        by_param.setdefault(row["param_key"], []).append(row)
        by_mesh.setdefault(row["case_key"], []).append(row)
    for param_key, members in by_param.items():
        if len({m["case_key"] for m in members}) != 1:
            raise ValueError(f"Same six parameters have different mesh/material: {param_key}")
    for case_key, members in by_mesh.items():
        if len({m["param_key"] for m in members}) != 1:
            raise ValueError(f"Same mesh/material has conflicting six parameters: {case_key}")
        if len({m["area_bin_percent"] for m in members}) != 1:
            raise ValueError(f"Same mesh has conflicting area-bin labels: {case_key}")
    return by_mesh


def k_path() -> list[tuple[float, float]]:
    edge = math.pi / LATTICE_A_MM
    m, gamma, x = (edge, edge), (0.0, 0.0), (edge, 0.0)

    def segment(start, end, skip_first):
        return [(start[0] + (end[0] - start[0]) * i / 7,
                 start[1] + (end[1] - start[1]) * i / 7)
                for i in range(1 if skip_first else 0, 8)]

    result = segment(m, gamma, False) + segment(gamma, x, True) + segment(x, m, True)
    if len(result) != 22 or result[-1] != m:
        raise AssertionError("Incorrect M-Gamma-X-M sampling")
    return result


def boundary_phase(first: str, second: str, kx: float, ky: float) -> float:
    if "real_fix" in second:
        if first.startswith(("real_right", "imag_right")) and first.endswith("_end"):
            return (kx + ky) * LATTICE_A_MM
        if first.startswith(("real_right", "imag_right")) and first.endswith("_0"):
            return kx * LATTICE_A_MM
        if first.startswith(("real_left", "imag_left")) and first.endswith("_end"):
            return ky * LATTICE_A_MM
    if first.startswith(("real_right", "imag_right")) and second.startswith("real_left"):
        return kx * LATTICE_A_MM
    if first.startswith(("real_top", "imag_top")) and second.startswith("real_bottom"):
        return ky * LATTICE_A_MM
    raise ValueError(f"Unrecognized Bloch boundary equation: {first} / {second}")


def corrected_input(template_lines: list[str], kx: float, ky: float) -> str:
    if not template_lines or not template_lines[0].lower().startswith("*include"):
        raise ValueError("Legacy INP must begin with *Include")
    output = ["*Include, input=mesh.inp"]
    equations = 0
    pin_rows = 0
    index = 1
    while index < len(template_lines):
        line = template_lines[index]
        if line.strip().lower() == "*equation":
            if index + 2 >= len(template_lines) or template_lines[index + 1].strip() != "3":
                raise ValueError("Only three-term Abaqus *Equation rows are supported")
            fields = [part.strip() for part in template_lines[index + 2].split(",")]
            if len(fields) != 9:
                raise ValueError("Unexpected Abaqus *Equation field count")
            first, dof, second = fields[0], int(fields[1]), fields[3]
            if dof not in (1, 2) or int(fields[4]) != dof:
                raise ValueError("Unexpected Bloch equation component")
            angle = boundary_phase(first, second, kx, ky)
            cosine, sine = math.cos(angle), math.sin(angle)
            if first.startswith("real_"):
                fields[5], fields[8] = f"{-cosine:.12g}", f"{sine:.12g}"
            elif first.startswith("imag_"):
                fields[5], fields[8] = f"{-sine:.12g}", f"{-cosine:.12g}"
            else:
                raise ValueError(f"Unexpected equation side: {first}")
            fields[2] = "1.0"
            fields[7] = str(dof)  # Fix the legacy real-U2 / imaginary-U1 mismatch.
            output.extend(("*Equation", "3", ", ".join(fields)))
            equations += 1
            index += 3
            continue
        compact = line.replace(" ", "").strip().lower()
        if compact in ("real_fix,1,2", "imag_fix,1,2"):
            pin_rows += 1  # Do not artificially pin the Bloch corner in U1/U2.
        else:
            output.append(line)
        index += 1
    if equations == 0 or pin_rows != 2:
        raise ValueError(f"Unexpected legacy equations/pin rows: {equations}/{pin_rows}")
    return "\n".join(output) + "\n"


def prepare_case(source: dict, case_dir: Path) -> list[Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    local_mesh = case_dir / "mesh.inp"
    if not local_mesh.exists():
        shutil.copy2(source["source_mesh"], local_mesh)
    if sha256_file(local_mesh) != source["mesh_sha256"]:
        raise ValueError(f"Copied mesh changed or is corrupted: {local_mesh}")
    original_template = case_dir / "original_template.inp"
    if not original_template.exists():
        shutil.copy2(source["source_template"], original_template)
    template = original_template.read_text(encoding="ascii").splitlines()
    inputs = []
    for point, (kx, ky) in enumerate(k_path(), 1):
        inp = case_dir / f"k{point:02d}.inp"
        expected_text = corrected_input(template, kx, ky)
        if inp.exists():
            if inp.read_text(encoding="ascii") != expected_text:
                raise ValueError(f"Existing corrected INP has changed: {inp}")
        else:
            inp.write_text(expected_text, encoding="ascii")
        inputs.append(inp)
    return inputs


def read_frequencies(dat: Path, expected_modes: int) -> list[float]:
    text = dat.read_text(encoding="ascii", errors="ignore")
    headers = list(re.finditer(r"MODE NO\s+EIGENVALUE", text))
    if not headers:
        raise ValueError(f"No eigenfrequency table in {dat}")
    frequencies = []
    for line in text[headers[-1].end():].splitlines():
        cells = line.split()
        if len(cells) >= 4 and re.fullmatch(r"\d+\*?", cells[0]):
            try:
                frequencies.append(float(cells[3]))  # CYCLES/TIME (Hz).
            except ValueError:
                if frequencies:
                    break
        elif frequencies:
            break
    if len(frequencies) != expected_modes or not all(map(math.isfinite, frequencies)):
        raise ValueError(f"Expected {expected_modes} finite modes in {dat}; got {len(frequencies)}")
    return frequencies


def successful_sta(sta: Path) -> bool:
    return sta.is_file() and "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore")


def run_point(inp: Path, abaqus: Path, modes: int) -> list[float]:
    dat, sta = inp.with_suffix(".dat"), inp.with_suffix(".sta")
    if dat.is_file() and successful_sta(sta):
        try:
            return read_frequencies(dat, modes)
        except ValueError:
            pass
    if inp.with_suffix(".lck").exists():
        raise RuntimeError(f"Abaqus lock exists; verify no live job before retrying: {inp}")
    # Only remove stale products in this newly created case directory, never source files.
    for suffix in (".dat", ".sta", ".odb", ".sim", ".prt", ".com", ".pac", ".stt", ".msg", ".log"):
        stale = inp.with_suffix(suffix)
        if stale.is_file():
            stale.unlink()
    command = [str(abaqus), f"job={inp.stem}", f"input={inp.name}",
               f"cpus={CPUS_PER_JOB}", "interactive"]
    stdout = inp.with_suffix(".stdout.log")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with stdout.open("wb") as stream:
        finished = subprocess.run(command, cwd=inp.parent, stdout=stream,
                                  stderr=subprocess.STDOUT, creationflags=creationflags,
                                  check=False)
    if finished.returncode != 0 or not successful_sta(sta):
        detail = stdout.read_text(errors="replace")[-700:]
        message = f"Abaqus failed for {inp.name}: {detail}"
        if re.search(r"license[^\r\n]*not available", detail, flags=re.I):
            raise AbaqusLicenseError(message)
        raise RuntimeError(message)
    result = read_frequencies(dat, modes)
    if not KEEP_ODB:
        for suffix in (".odb", ".sim", ".prt", ".com", ".pac", ".stt"):
            product = inp.with_suffix(suffix)
            if product.is_file():
                product.unlink()
    return result


def calculate_gaps(source: dict, all_modes: list[list[float]]) -> tuple[list[dict], float]:
    expected = source["mode_count"]
    if len(all_modes) != 22 or any(len(row) != expected for row in all_modes):
        raise ValueError("Incomplete 22-point corrected k path")
    pair_spread = max(abs(row[i] - row[i + 1])
                      for row in all_modes for i in range(0, expected, 2))
    if pair_spread > 5.0:
        raise ValueError(f"Doubled-real eigenmode pairing failed: {pair_spread:.3f} Hz")
    gaps = []
    for lower_band in range(1, expected // 2):
        lo = [max(row[2 * lower_band - 2:2 * lower_band]) for row in all_modes]
        hi = [min(row[2 * lower_band:2 * lower_band + 2]) for row in all_modes]
        lower_edge, upper_edge = max(lo), min(hi)
        width = upper_edge - lower_edge
        if width <= 0:  # No arbitrary 1000-Hz minimum gap filter.
            continue
        center = (lower_edge + upper_edge) / 2
        gaps.append({
            "case_key": source["case_key"], "canonical_model": source["model"],
            "original_idx": source["original_idx"],
            "area_bin_percent": source["area_bin_percent"],
            **{name: source[name] for name in ("r0", "r1", "r2", "t0", "t1", "t2", "param_key")},
            "physical_lower_band": lower_band,
            "physical_upper_band": lower_band + 1,
            "lower_edge_hz": lower_edge, "upper_edge_hz": upper_edge,
            "center_hz": center, "width_hz": width,
            "relative_width_percent": 100 * width / center if center else "",
            "lower_edge_k_point": lo.index(lower_edge) + 1,
            "upper_edge_k_point": hi.index(upper_edge) + 1,
            "sampled_k_points": 22,
        })
    return gaps, pair_spread


def cached_result_is_valid(result: dict, source: dict, case_dir: Path) -> bool:
    try:
        if result.get("protocol") != PROTOCOL or result.get("case_key") != source["case_key"]:
            return False
        frequencies = []
        for point in range(1, 23):
            stem = case_dir / f"k{point:02d}"
            dat, sta = stem.with_suffix(".dat"), stem.with_suffix(".sta")
            if not successful_sta(sta):
                return False
            frequencies.append(read_frequencies(dat, source["mode_count"]))
        calculated, _ = calculate_gaps(source, frequencies)
        saved = result["gaps"]
        if len(calculated) != len(saved):
            return False
        by_band = {row["physical_lower_band"]: row for row in saved}
        for row in calculated:
            old = by_band[row["physical_lower_band"]]
            if any(abs(row[name] - old[name]) > 0.001
                   for name in ("lower_edge_hz", "upper_edge_hz", "width_hz")):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def export_datasets(out: Path, groups: dict[str, list[dict]], records: dict[str, dict]) -> None:
    summary, all_gaps, widest = [], [], []
    for key, members in sorted(groups.items()):
        record = records.get(key)
        if not record:
            continue
        summary.append(record["summary"])
        all_gaps.extend(record["gaps"])
        if record["gaps"]:
            widest.append(max(record["gaps"], key=lambda row: (row["width_hz"], -row["physical_lower_band"])))
    write_csv(out / "structure_summary.csv",
              ["case_key", "canonical_model", "original_idx", "area_bin_percent",
               "r0", "r1", "r2", "t0", "t1", "t2", "param_key",
               "mesh_sha256", "mode_count", "sampled_k_points", "gap_count",
               "max_pair_spread_hz", "status"], summary)
    write_csv(out / "all_corrected_gaps.csv", GAP_FIELDS, all_gaps)
    write_csv(out / "widest_corrected_gap.csv", GAP_FIELDS, widest)


def make_cleanup_plan(sources: list[dict], roots: list[Path], out: Path,
                      config: dict, records: dict[str, dict]) -> dict:
    items = []
    for row in sources:
        for path, stamp in zip(row["legacy_inps"], row["legacy_stamps"]):
            items.append({"path": path, "model": row["model"],
                          "size": stamp[0], "mtime_ns": stamp[1]})
    if len(items) != 21 * len(sources):
        raise AssertionError("Unexpected number of legacy INPs")
    outputs = ("structure_summary.csv", "all_corrected_gaps.csv",
               "widest_corrected_gap.csv", "source_manifest.csv", "unique_params.csv")
    return {
        "config": config, "input_roots": [str(root) for root in roots],
        "items": items, "csv_sha256": {name: sha256_file(out / name) for name in outputs},
        "positive_gaps": sum(len(r["gaps"]) for r in records.values()),
        "structures_without_positive_gap": sum(not r["gaps"] for r in records.values()),
    }


def finish_cleanup(plan: dict, out: Path, completed: Path) -> int:
    roots = [Path(p).resolve() for p in plan["input_roots"]]
    for name, expected_hash in plan["csv_sha256"].items():
        if sha256_file(out / name) != expected_hash:
            raise ValueError(f"Output CSV changed; refusing legacy cleanup: {out / name}")
    validated = []
    for item in plan["items"]:
        path = Path(item["path"]).resolve()
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(f"Refusing to remove path outside INPUT_ROOTS: {path}")
        if not re.fullmatch(re.escape(item["model"]) + r"_(?:[1-9]|1\d|2[01])\.inp", path.name):
            raise ValueError(f"Refusing to remove unexpected filename: {path}")
        if path.is_file():
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (item["size"], item["mtime_ns"]):
                raise ValueError(f"Legacy INP changed; deletion aborted: {path}")
        validated.append(path)
    # Missing items are allowed here only to resume an interrupted cleanup.
    for path in validated:
        if path.is_file():
            path.unlink()
    write_json(completed, {**plan["config"],
                           "legacy_inps_removed": len(validated),
                           "positive_gaps": plan["positive_gaps"],
                           "structures_without_positive_gap": plan["structures_without_positive_gap"]})
    return len(validated)


def merge_completed_outputs() -> int:
    roots = [p.resolve() for p in MERGE_RESULT_ROOTS]
    if not roots:
        roots = sorted((DESKTOP_ROOT / f"results_{name}").resolve()
                       for name in AUTO_INPUT_NAMES
                       if (DESKTOP_ROOT / f"results_{name}" / "COMPLETE.json").is_file())
    if not roots:
        raise ValueError("No completed results_* folders found; set MERGE_RESULT_ROOTS")
    merged = MERGED_OUTPUT_ROOT.resolve()
    if any(merged == p or merged.is_relative_to(p) or p.is_relative_to(merged) for p in roots):
        raise ValueError("MERGED_OUTPUT_ROOT must be separate from each machine output")
    all_manifest: dict[str, dict] = {}
    unique: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    gaps: dict[tuple[str, str], dict] = {}
    expected_params_hash = None
    for root in roots:
        complete = root / "COMPLETE.json"
        if not complete.is_file():
            raise ValueError(f"Machine output is incomplete: {root}")
        info = json.loads(complete.read_text(encoding="utf-8"))
        if info["protocol"] != PROTOCOL or info["a_mm"] != LATTICE_A_MM:
            raise ValueError(f"Protocol/lattice mismatch in {root}")
        if expected_params_hash is None:
            expected_params_hash = info["params_sha256"]
        if info["params_sha256"] != expected_params_hash:
            raise ValueError(f"Different parameter mapping in {root}")
        for row in read_csv(root / "source_manifest.csv"):
            old = all_manifest.get(row["model"])
            if old and (old["case_key"], old["param_key"]) != (row["case_key"], row["param_key"]):
                raise ValueError(f"Conflicting source model across machines: {row['model']}")
            all_manifest[row["model"]] = row
        for row in read_csv(root / "unique_params.csv"):
            key = row["case_key"]
            old = unique.get(key)
            if old and (old["mesh_sha256"], old["param_key"], old["material_sha256"]) != \
                    (row["mesh_sha256"], row["param_key"], row["material_sha256"]):
                raise ValueError(f"Conflicting duplicate model: {key}")
            if not old or int(row["original_idx"]) < int(old["original_idx"]):
                unique[key] = row
        for row in read_csv(root / "structure_summary.csv"):
            key = row["case_key"]
            old = summary.get(key)
            if old and (old["gap_count"], old["param_key"]) != (row["gap_count"], row["param_key"]):
                raise ValueError(f"Conflicting structure summary: {key}")
            summary.setdefault(key, row)
        for row in read_csv(root / "all_corrected_gaps.csv"):
            key = (row["case_key"], row["physical_lower_band"])
            old = gaps.get(key)
            if old:
                for field in ("lower_edge_hz", "upper_edge_hz", "center_hz", "width_hz"):
                    if abs(float(old[field]) - float(row[field])) > 1.0:
                        raise ValueError(f"Inconsistent {field} for duplicate structure {key}")
            else:
                gaps[key] = row
    if set(unique) != set(summary):
        raise ValueError("Merged unique-params and summary keys differ")
    param_to_case = {}
    for case_key, row in unique.items():
        old_key = param_to_case.setdefault(row["param_key"], case_key)
        if old_key != case_key:
            raise ValueError("The same six parameters map to different meshes/materials across machines")
    for key in unique:
        if sum(gap_key[0] == key for gap_key in gaps) != int(summary[key]["gap_count"]):
            raise ValueError(f"Merged gap count does not match summary for {key}")
    manifest_rows = sorted(all_manifest.values(), key=lambda r: (int(r["original_idx"]), r["model"]))
    unique_rows = sorted(unique.values(), key=lambda r: (int(r["original_idx"]), r["model"]))
    summary_rows = sorted(summary.values(), key=lambda r: (int(r["original_idx"]), r["canonical_model"]))
    gap_rows = sorted(gaps.values(), key=lambda r: (int(r["original_idx"]), int(r["physical_lower_band"])))
    for row in summary_rows + gap_rows:
        canonical = unique[row["case_key"]]
        row["canonical_model"] = canonical["model"]
        row["original_idx"] = canonical["original_idx"]
    summary_rows.sort(key=lambda r: (int(r["original_idx"]), r["canonical_model"]))
    gap_rows.sort(key=lambda r: (int(r["original_idx"]), int(r["physical_lower_band"])))
    widest = {}
    for row in gap_rows:
        key = row["case_key"]
        if key not in widest or float(row["width_hz"]) > float(widest[key]["width_hz"]):
            widest[key] = row
    merged.mkdir(parents=True, exist_ok=True)
    write_csv(merged / "source_manifest.csv", list(manifest_rows[0]), manifest_rows)
    write_csv(merged / "unique_params.csv", list(unique_rows[0]), unique_rows)
    write_csv(merged / "structure_summary.csv", list(summary_rows[0]), summary_rows)
    write_csv(merged / "all_corrected_gaps.csv", GAP_FIELDS, gap_rows)
    write_csv(merged / "widest_corrected_gap.csv", GAP_FIELDS, list(widest.values()))
    write_json(merged / "MERGED_COMPLETE.json", {
        "protocol": PROTOCOL, "params_sha256": expected_params_hash,
        "machine_outputs": [str(p) for p in roots],
        "source_models": len(manifest_rows), "unique_structures": len(unique_rows),
        "positive_gaps": len(gap_rows),
    })
    package_files = (
        "source_manifest.csv", "unique_params.csv", "structure_summary.csv",
        "all_corrected_gaps.csv", "widest_corrected_gap.csv", "MERGED_COMPLETE.json",
    )
    final_zip = FINAL_DATASET_ZIP.resolve()
    if final_zip.parent != DESKTOP_ROOT.resolve():
        raise ValueError("FINAL_DATASET_ZIP must be directly on the desktop")
    temporary_zip = final_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in package_files:
            archive.write(merged / name, arcname=name)
    os.replace(temporary_zip, final_zip)
    print(f"MERGED: {len(manifest_rows)} original models, {len(unique_rows)} unique "
          f"structures, {len(gap_rows)} positive gaps. Final package: {final_zip}", flush=True)
    return 0


def main() -> int:
    if sys.argv[1:] == ["--merge"]:
        return merge_completed_outputs()
    args = list(sys.argv[1:])
    tail_unique = 0
    if "--last-unique" in args:
        option = args.index("--last-unique")
        if option + 1 >= len(args):
            raise ValueError("--last-unique requires a positive integer")
        try:
            tail_unique = int(args[option + 1])
        except ValueError as exc:
            raise ValueError("--last-unique requires a positive integer") from exc
        if tail_unique < 1:
            raise ValueError("--last-unique must be positive")
        del args[option:option + 2]
    if args not in ([], ["--preflight"], ["--smoke-test"]):
        raise ValueError("Options: --preflight, --smoke-test, --last-unique N, or --merge")
    preflight = args == ["--preflight"]
    smoke_test = args == ["--smoke-test"]
    roots = resolved_input_roots()
    out = resolved_output_root(roots)
    if tail_unique:
        out = out.with_name(f"{out.name}_tail{tail_unique}")
    if any(out == root or out.is_relative_to(root) or root.is_relative_to(out) for root in roots):
        raise ValueError("OUTPUT_ROOT must be a separate sibling directory, not a parent/child of input")
    if LATTICE_A_MM <= 0 or MAX_PARALLEL_JOBS < 1 or CPUS_PER_JOB < 1:
        raise ValueError("Invalid lattice or worker configuration")
    completed = out / "COMPLETE.json"
    cleanup_path = out / "CLEANUP_READY.json"
    if completed.is_file() and not preflight:
        info = json.loads(completed.read_text(encoding="utf-8"))
        if info["input_roots"] != [str(p) for p in roots]:
            raise ValueError("COMPLETE.json belongs to different INPUT_ROOTS")
        print(f"Already complete: {info['unique_structures']} unique structures, "
              f"{info['legacy_inps_removed']} old INPs removed. Output: {out}", flush=True)
        return 0
    if cleanup_path.is_file() and not preflight:
        plan = json.loads(cleanup_path.read_text(encoding="utf-8"))
        if plan["input_roots"] != [str(p) for p in roots]:
            raise ValueError("CLEANUP_READY.json belongs to different INPUT_ROOTS")
        count = finish_cleanup(plan, out, completed)
        print(f"Completed interrupted cleanup of {count} legacy INPs.", flush=True)
        return 0
    params, param_digest = read_verified_params(PARAMS_FILE)
    sources = discover(params, roots)
    groups = validate_dedup(sources)
    if tail_unique:
        if tail_unique >= len(groups):
            raise ValueError(f"--last-unique {tail_unique} must be smaller than "
                             f"the {len(groups)} unique groups in the folder")
        # The normal batch processes sorted(case_key), so this is its exact
        # final N unique structures, not the final N source filenames.
        selected = set(sorted(groups)[-tail_unique:])
        sources = [row for row in sources if row["case_key"] in selected]
        groups = {key: members for key, members in groups.items() if key in selected}
        print(f"Selected the last {tail_unique} unique groups in normal processing order; "
              f"output={out}. Legacy source INPs will be retained.", flush=True)
    canonical = {key: min(members, key=lambda m: (m["original_idx"], m["model"]))
                 for key, members in groups.items()}
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(
        (PROTOCOL + "|" + param_digest + "|" + "|".join(
            row["model"] + ":" + row["case_key"] for row in sources
        )).encode("utf-8")
    ).hexdigest()
    config_path = out / "RUN_CONFIG.json"
    config = {
        "protocol": PROTOCOL, "fingerprint": fingerprint,
        "input_roots": [str(p) for p in roots],
        "params_file": str(PARAMS_FILE.resolve()), "params_sha256": param_digest,
        "a_mm": LATTICE_A_MM, "source_models": len(sources),
        "unique_structures": len(groups), "k_points_per_structure": 22,
    }
    if config_path.is_file():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fingerprint:
            raise ValueError(f"OUTPUT_ROOT already belongs to a different batch: {out}")
    else:
        write_json(config_path, config)
    manifest = []
    for row in sources:
        base = {k: row[k] for k in (
            "model", "original_idx", "area_bin_percent", "r0", "r1", "r2",
            "t0", "t1", "t2", "param_key", "mesh_sha256", "material_sha256",
            "mode_count", "case_key", "source_mesh", "source_template")}
        base["canonical_model"] = canonical[row["case_key"]]["model"]
        base["duplicate_of_local_canonical"] = int(row["model"] != base["canonical_model"])
        manifest.append(base)
    fields = list(manifest[0])
    write_csv(out / "source_manifest.csv", fields, manifest)
    unique_rows = [row for row in manifest if row["duplicate_of_local_canonical"] == 0]
    write_csv(out / "unique_params.csv", fields, unique_rows)
    print(f"Preflight: {len(sources)} source models; {len(groups)} unique parameter/mesh "
          f"groups; {22 * len(groups)} Abaqus jobs; outputs in {out}", flush=True)
    if preflight:
        print("Preflight only: no Abaqus jobs started and no source INP deleted.", flush=True)
        return 0
    abaqus = resolved_abaqus_command()
    if smoke_test:
        for key in sorted(groups):
            source = canonical[key]
            inputs = prepare_case(source, out / "cases" / key)
            for inp in inputs:
                dat, sta = inp.with_suffix(".dat"), inp.with_suffix(".sta")
                if dat.is_file() and successful_sta(sta):
                    try:
                        read_frequencies(dat, source["mode_count"])
                        continue
                    except ValueError:
                        pass
                frequencies = run_point(inp, abaqus, source["mode_count"])
                print(f"SMOKE TEST PASSED: {source['model']} {inp.stem}; "
                      f"{len(frequencies)} frequencies parsed; no source INP deleted.", flush=True)
                return 0
        print("SMOKE TEST SKIPPED: every k point is already complete; "
              "no new Abaqus job was run.", flush=True)
        return 0
    records = {}
    for key in groups:
        result_path = out / "cases" / key / "result.json"
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if cached_result_is_valid(result, canonical[key], result_path.parent):
                records[key] = result
    export_datasets(out, groups, records)
    failures = []
    for count, key in enumerate(sorted(groups), 1):
        source = canonical[key]
        if key in records:
            print(f"[{count}/{len(groups)}] cached {source['model']}", flush=True)
            continue
        case_dir = out / "cases" / key
        try:
            inputs = prepare_case(source, case_dir)
            frequencies = [None] * len(inputs)
            with ThreadPoolExecutor(max_workers=MAX_PARALLEL_JOBS) as pool:
                futures = {pool.submit(run_point, inp, abaqus,
                                       source["mode_count"]): i
                           for i, inp in enumerate(inputs)}
                try:
                    for future in as_completed(futures):
                        frequencies[futures[future]] = future.result()
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            if any(row is None for row in frequencies):
                raise ValueError("At least one corrected k point has no frequency data")
            gaps, pair_spread = calculate_gaps(source, frequencies)
            result = {
                "protocol": PROTOCOL, "case_key": key,
                "summary": {
                    "case_key": key, "canonical_model": source["model"],
                    "original_idx": source["original_idx"],
                    "area_bin_percent": source["area_bin_percent"],
                    **{n: source[n] for n in ("r0", "r1", "r2", "t0", "t1", "t2", "param_key")},
                    "mesh_sha256": source["mesh_sha256"],
                    "mode_count": source["mode_count"], "sampled_k_points": 22,
                    "gap_count": len(gaps), "max_pair_spread_hz": pair_spread,
                    "status": "complete",
                },
                "gaps": gaps,
            }
            write_json(case_dir / "result.json", result)
            records[key] = result
            export_datasets(out, groups, records)
            print(f"[{count}/{len(groups)}] {source['model']}: "
                  f"{len(gaps)} positive gaps, pair spread {pair_spread:.5g} Hz", flush=True)
        except AbaqusLicenseError as exc:
            print(f"FATAL LICENSE: {exc}\nStopping this batch immediately; "
                  "source INPs were NOT deleted.", file=sys.stderr, flush=True)
            return 3
        except Exception as exc:
            failures.append({"case_key": key, "canonical_model": source["model"],
                             "error": repr(exc)})
            write_csv(out / "run_failures.csv", ["case_key", "canonical_model", "error"], failures)
            print(f"[{count}/{len(groups)}] FAILED {source['model']}: {exc}",
                  file=sys.stderr, flush=True)
    if failures or len(records) != len(groups):
        print(f"Incomplete: {len(records)}/{len(groups)} unique structures. "
              "Rerun the same command to resume. Source INPs were NOT deleted.", flush=True)
        return 1
    write_csv(out / "run_failures.csv", ["case_key", "canonical_model", "error"], [])
    # Re-read the three exported CSVs before touching legacy files.
    for name, expected_rows in (("structure_summary.csv", len(groups)),
                                ("all_corrected_gaps.csv", sum(len(r["gaps"]) for r in records.values())),
                                ("widest_corrected_gap.csv", sum(bool(r["gaps"]) for r in records.values()))):
        with (out / name).open("r", newline="", encoding="utf-8-sig") as stream:
            actual_rows = sum(1 for _ in csv.DictReader(stream))
        if actual_rows != expected_rows:
            raise ValueError(f"CSV row-count check failed for {name}: {actual_rows} != {expected_rows}")
    if DELETE_OLD_NUMBERED_INPS_AFTER_SUCCESS and not tail_unique:
        plan = make_cleanup_plan(sources, roots, out, config, records)
        write_json(cleanup_path, plan)
        removed = finish_cleanup(plan, out, completed)
    else:
        removed = 0
        write_json(completed, {**config, "legacy_inps_removed": 0,
                               "positive_gaps": sum(len(r["gaps"]) for r in records.values()),
                               "structures_without_positive_gap": sum(not r["gaps"] for r in records.values())})
    print(f"COMPLETE: {len(groups)} unique structures; {removed} old numbered INPs removed. "
          f"Corrected .dat and CSVs: {out}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise SystemExit(2)
