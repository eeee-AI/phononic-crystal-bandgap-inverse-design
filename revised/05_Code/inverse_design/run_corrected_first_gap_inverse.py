"""Pilot inverse design for the corrected *first positive* Bloch bandgap.

This keeps the paper's two-target DE objective and residual-feedback logic,
but never runs the legacy (incorrect) Bloch INPs. The sixth nominal hole
parameter t2 is fixed because the original image/mesh generator ignores it.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "revised" / "05_Code"
INVERSE = CODE / "inverse_design"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(INVERSE))

import inverse_design_core as core
from surrogate_runtime import PhysicsBoundaryConvNeXt
from geometry_filter_runtime import attach_cbam_to_resnet18


DATA = CODE / "outputs" / "first_gap_gt1000_retrain_20261114"
FIRST_GAP_CSV = DATA / "first_gap_width_gt1000_hz.csv"
CENTER_CKPT = ROOT / "weights" / "center_frequency_full.pt"
WIDTH_CKPT = ROOT / "weights" / "bandgap_width_full.pt"
DEFAULT_OUTPUT = ROOT / "inverse_design_output"
PARAMS = ("r0", "r1", "r2", "t0", "t1", "t2")


def load_rows() -> list[dict]:
    with FIRST_GAP_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["case_key"] for r in rows}) != len(rows):
        raise ValueError("First-gap CSV is empty or contains duplicate case keys")
    if any(int(r["gap_rank"]) != 1 or float(r["width_hz"]) <= 1000 for r in rows):
        raise ValueError("Input CSV does not contain only first positive gaps above 1000 Hz")
    return rows


def load_physics_model(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint.get("args", {})
    if saved.get("variant") != "full" or saved.get("image_size") != 128:
        raise ValueError(f"Unexpected checkpoint configuration: {path}")
    model = PhysicsBoundaryConvNeXt(pretrained=False,
                                    dropout=float(saved.get("dropout", 0.12)))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, float(checkpoint["target_mean"]), float(checkpoint["target_std"])


class FirstGapSearch(core.Search):
    def __init__(self, rows: list[dict], device: torch.device, args):
        self.device, self.args = device, args
        self.models = (load_physics_model(args.center_ckpt, device),
                       load_physics_model(args.width_ckpt, device))
        self.transform = transforms.Compose((transforms.ToTensor(),
                                             transforms.Normalize([0.5], [0.5])))
        self.geometry_filter = models.resnet18(weights=None)
        self.geometry_filter = attach_cbam_to_resnet18(self.geometry_filter)
        self.geometry_filter.fc = torch.nn.Linear(self.geometry_filter.fc.in_features, 2)
        self.geometry_filter.load_state_dict(torch.load(args.geometry_filter, map_location="cpu", weights_only=True))
        self.geometry_filter.to(device).eval()
        self.geometry_transform = transforms.Compose((
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ))
        self.reference = np.array([[float(r[k]) for k in PARAMS[:5]] for r in rows])
        self.width_range = (min(float(r["width_hz"]) for r in rows),
                            max(float(r["width_hz"]) for r in rows))
        self.scale = np.array([13.2, 13.2, 13.2, 0.75, 0.75])
        self.tree = cKDTree(self.reference / self.scale)
        distances, _ = self.tree.query(self.reference / self.scale, k=6)
        self.trust_limit = float(np.quantile(distances[:, 5], 0.95))
        self.bounds = [(0.2, 13.2)] * 3 + [(0.05, 0.80)] * 2
        self.target_f = float(args.target_center)
        self.target_w = float(args.target_width)
        self.trace = []
        self.cache = {}
        self.evaluation_count = 0

    def pick(self, round_id: int) -> list[dict]:
        """Keep a reserve of low-scoring candidates for failed FEM evaluations."""
        requested = self.args.candidates
        self.args.candidates = requested + self.args.pool_extra
        try:
            return super().pick(round_id)
        finally:
            self.args.candidates = requested

    @torch.inference_mode()
    def predict(self, image):
        tensor = self.transform(image.convert("L")).unsqueeze(0).to(self.device)
        result = [float(model(tensor).item() * std + mean)
                  for model, mean, std in self.models]
        return result[0], result[1]

    @torch.inference_mode()
    def geometry_valid_probability(self, image) -> float:
        tensor = self.geometry_transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        return float(torch.softmax(self.geometry_filter(tensor), dim=1)[0, 1].item())

    def evaluate(self, z, record=True):
        self.evaluation_count += 1
        if self.evaluation_count % 1000 == 0:
            print(f"[DE] {self.evaluation_count} objective evaluations", flush=True)
        key = tuple(np.round(z, 5))
        if key in self.cache:
            return self.cache[key]
        x = np.r_[np.asarray(z, dtype=float), self.args.fixed_t2]
        if min(abs(x[0] - x[1]), abs(x[0] - x[2]), abs(x[1] - x[2])) < 0.1:
            return 1e8, None
        curve = core.curve_for(x)
        polygon = Polygon(curve)
        if not polygon.is_valid or polygon.area <= 0:
            return 1e8, None
        area = polygon.area / 1089 * 100
        if not 20.0 <= area < 69.0:
            return 1e7 + 1e5 * min(abs(area - 20), abs(area - 69)), None
        if np.max(np.abs(curve)) > 15.01:
            return 1e8, None
        trust_d = float(self.tree.query(z / self.scale, k=5)[0][-1])
        image = core.render(curve)
        geometry_valid_probability = self.geometry_valid_probability(image)
        if geometry_valid_probability < self.args.geometry_threshold:
            self.cache[key] = (1e8, None)
            return self.cache[key]
        pred_f, pred_w = self.predict(image)
        pred_w = float(np.clip(pred_w, *self.width_range))
        relative_gap = pred_w / max(abs(pred_f), 1.0)
        rbg_penalty = self.args.rbg_penalty * max(0.0, self.args.min_rbg - relative_gap)
        trust_penalty = self.args.trust_penalty * max(0.0, trust_d / max(self.trust_limit, 1e-6) - 1.0)
        score = (abs(pred_f - self.target_f)
                 + 2.0 * abs(pred_w - self.target_w)
                 + rbg_penalty
                 + trust_penalty)
        payload = {"params": x.tolist(), "area_percent": area,
                   "geometry_valid_probability": geometry_valid_probability,
                   "rbg_penalty": rbg_penalty,
                   "trust_penalty": trust_penalty,
                   "pred_center_hz": pred_f, "pred_width_hz": pred_w,
                   "trust_distance": trust_d, "score": float(score)}
        result = float(score), payload
        self.cache[key] = result
        if record:
            self.trace.append(payload)
        return result


def select_first_gap(gaps: list[dict]):
    return min(gaps, key=lambda g: int(g["physical_lower_band"])) if gaps else None


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def refresh_all_candidate_results(output: Path) -> None:
    completed = []
    for result_file in sorted(output.glob("round_*/candidate_results.json")):
        rows = json.loads(result_file.read_text(encoding="utf-8"))
        completed.extend(row for row in rows if "round" in row and
                         ("fem_joint_error" in row or "failure" in row or "image" in row))
    write_json(output / "all_candidate_results.json", completed)


def apply_calibration(search: FirstGapSearch, chosen: list[dict], args) -> tuple[dict, float, float]:
    valid = [x for x in chosen if "fem_joint_error" in x]
    if not valid:
        raise ValueError("No first-positive FEM bandgap to calibrate from")
    mean_f = float(np.mean([abs(x["fem_center_hz"] - args.target_center) for x in valid]))
    mean_w = float(np.mean([abs(x["fem_width_hz"] - args.target_width) for x in valid]))
    best = min(valid, key=lambda x: x.get("fem_objective_value", x["fem_joint_error"]))
    if getattr(args, "calibration_residual", "best") == "topk_mean":
        # A signed cohort residual preserves the direction of the correction.
        residual_f = args.target_center - float(np.mean([x["fem_center_hz"] for x in valid]))
        residual_w = args.target_width - float(np.mean([x["fem_width_hz"] for x in valid]))
    else:
        residual_f = args.target_center - best["fem_center_hz"]
        residual_w = args.target_width - best["fem_width_hz"]
    if mean_f > args.trigger_center_fraction * args.target_center:
        search.target_f += float(np.clip(.6 * residual_f, -2500, 2500))
    if mean_w > args.trigger_width_fraction * args.target_width:
        search.target_w += float(np.clip(.6 * residual_w, -1500, 1500))
    search.target_f = float(np.clip(search.target_f, args.target_center - 9000, args.target_center + 9000))
    search.target_w = float(np.clip(search.target_w, args.target_width - 5000, args.target_width + 5000))
    return best, mean_f, mean_w


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--run-abaqus", action="store_true")
    p.add_argument("--target-center", type=float, required=True)
    p.add_argument("--target-width", type=float, required=True)
    p.add_argument("--trigger-center-fraction", type=float, default=0.015)
    p.add_argument("--trigger-width-fraction", type=float, default=0.03)
    p.add_argument("--success-center-fraction", type=float, default=0.03)
    p.add_argument("--success-width-fraction", type=float, default=0.06)
    p.add_argument("--center-ckpt", type=Path, default=CENTER_CKPT)
    p.add_argument("--width-ckpt", type=Path, default=WIDTH_CKPT)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--candidates", type=int, default=3)
    p.add_argument("--pool-extra", type=int, default=0)
    p.add_argument("--popsize", type=int, default=6)
    p.add_argument("--maxiter", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calibration-residual", choices=("best", "topk_mean"), default="best",
                   help="Use the FEM-best candidate or signed Top-K mean residual for target updates")
    p.add_argument("--fixed-t2", type=float, default=0.5)
    p.add_argument("--trust-penalty", type=float, default=8000)
    p.add_argument("--min-rbg", type=float, default=0.03)
    p.add_argument("--rbg-penalty", type=float, default=200000)
    p.add_argument("--geometry-filter", type=Path,
                   default=ROOT / "weights" / "geometry_filter_cbam.pth")
    p.add_argument("--geometry-threshold", type=float, default=0.65)
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--abaqus", type=Path, default=Path(r"D:\SIMULIA\Commands\abaqus.bat"))
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--parallel-jobs", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reuse-round1-from", type=Path,
                   help="Reuse ten FEM-verified round-1 candidates from a matching run")
    p.add_argument("--stop-on-convergence", action="store_true")
    p.add_argument("--require-first-trigger", action="store_true",
                   help="Screen out a case after round 1 unless a Top-K mean error exceeds a calibration threshold")
    p.add_argument("--pause-after-verified", type=int, default=0,
                   help="Operational pilot: pause after this many verified candidates before completing Top-K")
    p.add_argument("--mesh-timeout", type=int, default=240)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.candidates < 1 or args.rounds < 1 or args.parallel_jobs < 1 or args.pool_extra < 0:
        raise ValueError("candidates, rounds and parallel-jobs must be positive")
    if args.pause_after_verified < 0 or args.pause_after_verified >= args.candidates:
        raise ValueError("pause-after-verified must be zero or smaller than candidates")
    if not (0 < args.trigger_center_fraction < 1 and 0 < args.trigger_width_fraction < 1
            and 0 < args.success_center_fraction < 1 and 0 < args.success_width_fraction < 1):
        raise ValueError("Relative calibration and success thresholds must lie in (0, 1)")
    for path in (FIRST_GAP_CSV, args.center_ckpt, args.width_ckpt, args.geometry_filter,
                 core.GENERATOR, args.python):
        if not path.exists():
            raise FileNotFoundError(path)
    rows = load_rows()
    nearby = sum(abs(float(r["center_hz"]) - args.target_center) <= args.success_center_fraction * args.target_center
                 and abs(float(r["width_hz"]) - args.target_width) <= args.success_width_fraction * args.target_width
                 for r in rows)
    print(f"[preflight] {len(rows)} unique corrected first-gap records; "
          f"{nearby} records meet {100 * args.success_center_fraction:g}%/"
          f"{100 * args.success_width_fraction:g}% target tolerance; "
          f"target={args.target_center:.1f}/{args.target_width:.1f} Hz", flush=True)
    if args.preflight:
        return 0
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    search = FirstGapSearch(rows, device, args)
    if args.reuse_round1_from is not None:
        source = args.reuse_round1_from.resolve()
        source_protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        source_results = source / "round_01" / "candidate_results.json"
        source_candidates = json.loads(source_results.read_text(encoding="utf-8"))
        if (source_protocol["target_center_hz"] != args.target_center
                or source_protocol["target_width_hz"] != args.target_width
                or source_protocol["de_population"] != args.popsize * 5
                or source_protocol["de_maxiter"] != args.maxiter
                or source_protocol["top_k_per_round"] != args.candidates
                or sum("fem_joint_error" in x for x in source_candidates) < args.candidates):
            raise ValueError("Source round 1 is incomplete or uses a different DE/FEM protocol")
        destination = args.output / "round_01"
        if args.output.exists():
            if not args.resume or not (destination / "candidate_results.json").is_file():
                raise FileExistsError(f"Comparison output already exists: {args.output}")
        else:
            destination.mkdir(parents=True)
            shutil.copy2(source_results, destination / "candidate_results.json")
        args.resume = True
    if (args.output / "protocol.json").exists() and not args.resume:
        raise FileExistsError(f"Output already contains an experiment; use --resume: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "target_center_hz": args.target_center, "target_width_hz": args.target_width,
        "labels": "first positive gap on corrected 22-point M-Gamma-X-M path; width >1000 Hz training filter",
        "center_checkpoint": str(args.center_ckpt), "width_checkpoint": str(args.width_ckpt),
        "geometry_filter": str(args.geometry_filter),
        "geometry_valid_probability_threshold": args.geometry_threshold,
        "min_relative_bandgap": args.min_rbg,
        "relative_bandgap_shortfall_penalty": args.rbg_penalty,
        "trust_distance_definition": "Fifth-nearest training point in scaled five-parameter space",
        "trust_distance_scale": search.scale.tolist(),
        "trust_distance_limit_95th_percentile": search.trust_limit,
        "trust_penalty_coefficient": args.trust_penalty,
        "surrogate_width_clip_range_hz": list(search.width_range),
        "de_population": args.popsize * 5, "de_maxiter": args.maxiter,
        "lambda_f": 1.0, "lambda_W": 2.0, "mutation": "0.5-1.0", "CR": 0.7,
        "gamma_f": 0.6, "gamma_W": 0.6,
        "mean_error_update_thresholds_hz": {"center": args.trigger_center_fraction * args.target_center,
                                             "width": args.trigger_width_fraction * args.target_width},
        "success_tolerances": {"center_percent": 100 * args.success_center_fraction,
                               "width_percent": 100 * args.success_width_fraction},
        "top_k_per_round": args.candidates, "rounds": args.rounds,
        "reserve_candidates_per_round": args.pool_extra,
        "fixed_t2": args.fixed_t2,
        "t2_note": "Legacy geometry generator does not use t2; held fixed for honest pilot reporting.",
        "corrected_bloch_points_per_candidate": 22,
        "cpus_per_job": args.cpus, "parallel_jobs": args.parallel_jobs,
        "run_abaqus": args.run_abaqus,
    }
    if args.require_first_trigger:
        protocol["require_first_trigger"] = True
    if args.calibration_residual != "best":
        protocol["calibration_residual_source"] = args.calibration_residual
    if args.reuse_round1_from is not None:
        protocol["reused_round_1_results_from"] = str(source_results)
    if args.resume and (args.output / "protocol.json").is_file():
        previous = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
        if previous != protocol:
            resource_only = dict(previous)
            resource_only["cpus_per_job"] = protocol["cpus_per_job"]
            resource_only["parallel_jobs"] = protocol["parallel_jobs"]
            if (previous.get("run_abaqus") is True and resource_only == protocol):
                history_path = args.output / "compute_resource_history.json"
                history = (json.loads(history_path.read_text(encoding="utf-8"))
                           if history_path.is_file() else [])
                history.append({"previous": previous, "continued_with": protocol})
                write_json(history_path, history)
                write_json(args.output / "protocol.json", protocol)
                print("[resume] Only Abaqus CPU/parallel settings changed; scientific protocol preserved", flush=True)
            else:
                prepared_only = (previous.get("run_abaqus") is False
                                 and protocol["run_abaqus"] is True
                                 and previous.get("rounds", 0) <= protocol["rounds"])
                comparable = dict(previous)
                comparable["run_abaqus"] = True
                comparable["rounds"] = protocol["rounds"]
                # No Abaqus job was launched during INP preparation, so the
                # execution-only CPU settings can be chosen at continuation.
                comparable["cpus_per_job"] = protocol["cpus_per_job"]
                comparable["parallel_jobs"] = protocol["parallel_jobs"]
                if not prepared_only or comparable != protocol:
                    raise ValueError("Resume protocol differs from the original experiment")
                write_json(args.output / "preparation_history.json", previous)
                write_json(args.output / "protocol.json", protocol)
                print("[resume] Continuing a matching INP-only dry run with FEM verification", flush=True)
    else:
        write_json(args.output / "protocol.json", protocol)
    for round_id in range(1, args.rounds + 1):
        round_started = time.perf_counter()
        round_target_f, round_target_w = search.target_f, search.target_w
        print(f"[round {round_id}] surrogate targets center={search.target_f:.1f}, "
              f"width={search.target_w:.1f} Hz", flush=True)
        round_dir = args.output / f"round_{round_id:02d}"
        round_dir.mkdir(exist_ok=True)
        results_file = round_dir / "candidate_results.json"
        chosen = (json.loads(results_file.read_text(encoding="utf-8"))
                  if args.resume and results_file.is_file() else search.pick(round_id))
        for item in chosen:
            if ("surrogate_center_target_hz" in item and
                abs(item["surrogate_center_target_hz"] - round_target_f) > 1e-6):
                raise ValueError(f"Resume center target changed in round {round_id}")
            if ("surrogate_width_target_hz" in item and
                abs(item["surrogate_width_target_hz"] - round_target_w) > 1e-6):
                raise ValueError(f"Resume width target changed in round {round_id}")
            item["surrogate_center_target_hz"] = round_target_f
            item["surrogate_width_target_hz"] = round_target_w
        write_json(results_file, chosen)
        for rank, item in enumerate(chosen, 1):
            if args.run_abaqus and sum("fem_joint_error" in x for x in chosen) >= args.candidates:
                break
            item["round"], item["rank"] = round_id, rank
            if "fem_joint_error" not in item and "failure" not in item:
                candidate_started = time.perf_counter()
                try:
                    prepared = Path(item.get("corrected_inp_dir", ""))
                    if (prepared.parent.parent == round_dir
                            and (prepared / "mesh.inp").is_file()
                            and all((prepared / f"k{point:02d}.inp").is_file()
                                    for point in range(1, 23))):
                        inp_dir = prepared
                    else:
                        inp_dir = core.build_corrected_inputs(item, round_dir, rank, args)
                    print(f"[candidate {rank}] predicted {item['pred_center_hz']:.1f}/"
                          f"{item['pred_width_hz']:.1f} Hz; INPs={inp_dir}", flush=True)
                    if args.run_abaqus:
                        gaps = core.solve_candidate(item, inp_dir, args)
                        item["all_corrected_gaps"] = gaps
                        selected = select_first_gap(gaps)
                        if selected is None:
                            item["failure"] = "no positive first bandgap"
                        elif float(selected["width_hz"]) <= 1000.0:
                            item["failure"] = "first positive bandgap is outside the >1000 Hz training-label domain"
                        else:
                            item["fem_center_hz"] = selected["center_hz"]
                            item["fem_width_hz"] = selected["width_hz"]
                            item["fem_lower_band"] = selected["physical_lower_band"]
                            item["fem_joint_error"] = (abs(selected["center_hz"] - args.target_center)
                                                       + 2 * abs(selected["width_hz"] - args.target_width))
                            item["fem_objective_value"] = (item["fem_joint_error"]
                                + args.rbg_penalty * max(0.0, args.min_rbg - selected["width_hz"] / max(abs(selected["center_hz"]), 1.0))
                                + item.get("trust_penalty", args.trust_penalty * max(
                                    0.0, item["trust_distance"] / max(search.trust_limit, 1e-6) - 1.0)))
                            meets_success = (abs(selected["center_hz"] - args.target_center) <= args.success_center_fraction * args.target_center
                                             and abs(selected["width_hz"] - args.target_width) <= args.success_width_fraction * args.target_width)
                            item["meets_success_tolerance"] = meets_success
                            if (args.success_center_fraction == 0.03
                                    and args.success_width_fraction == 0.06):
                                item["meets_3pct_6pct"] = meets_success
                        print(f"[candidate {rank}] first-positive FEM {item.get('fem_center_hz')}/"
                              f"{item.get('fem_width_hz')} Hz, rank {item.get('fem_lower_band')}", flush=True)
                except core.corrected.AbaqusLicenseError:
                    write_json(results_file, chosen)
                    raise
                except Exception as exc:
                    item["failure"] = f"{type(exc).__name__}: {exc}"
                    print(f"[candidate {rank}] FAILED {item['failure']}", flush=True)
                finally:
                    item["candidate_wall_seconds"] = time.perf_counter() - candidate_started
            write_json(results_file, chosen)
            refresh_all_candidate_results(args.output)
            if (args.run_abaqus and args.pause_after_verified
                    and sum("fem_joint_error" in x for x in chosen) >= args.pause_after_verified):
                print(f"[pilot pause] {args.pause_after_verified} FEM-valid candidates saved; "
                      "resume without --pause-after-verified to complete the Top-K round", flush=True)
                return 0
        if not args.run_abaqus:
            print("[stop] Corrected INPs prepared; no FEM feedback without --run-abaqus.", flush=True)
            break
        valid = [x for x in chosen if "fem_joint_error" in x]
        if len(valid) < args.candidates:
            raise RuntimeError(f"Only {len(valid)}/{args.candidates} FEM-valid candidates in round {round_id}")
        best, mean_f, mean_w = apply_calibration(search, valid[:args.candidates], args)
        calibration_triggered = (mean_f > args.trigger_center_fraction * args.target_center
                                 or mean_w > args.trigger_width_fraction * args.target_width)
        print(f"[round {round_id}] best FEM {best['fem_center_hz']:.1f}/"
              f"{best['fem_width_hz']:.1f} Hz; mean errors {mean_f:.1f}/{mean_w:.1f} Hz", flush=True)
        write_json(args.output / "latest_progress.json", {
            "completed_round": round_id, "best_candidate": best,
            "round_mean_center_error_hz": mean_f, "round_mean_width_error_hz": mean_w,
            "calibration_triggered": calibration_triggered,
            "next_surrogate_center_hz": search.target_f,
            "next_surrogate_width_hz": search.target_w,
            "round_wall_seconds": time.perf_counter() - round_started,
        })
        write_json(round_dir / "round_summary.json", {
            "round": round_id,
            "surrogate_center_target_hz": round_target_f,
            "surrogate_width_target_hz": round_target_w,
            "next_surrogate_center_target_hz": search.target_f,
            "next_surrogate_width_target_hz": search.target_w,
            "mean_abs_center_error_hz": mean_f,
            "mean_abs_width_error_hz": mean_w,
            "calibration_triggered": calibration_triggered,
            "best_candidate_rank": best["rank"],
            "round_wall_seconds": time.perf_counter() - round_started,
        })
        if args.require_first_trigger and round_id == 1 and not calibration_triggered:
            print("[screen-out] Round-1 Top-K mean errors did not exceed either calibration threshold", flush=True)
            break
        if (args.stop_on_convergence
                and mean_f <= args.trigger_center_fraction * args.target_center
                and mean_w <= args.trigger_width_fraction * args.target_width
                and best.get("meets_success_tolerance", best.get("meets_3pct_6pct", False))):
            print(f"[stop] Top-{args.candidates} mean errors meet both calibration thresholds", flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
