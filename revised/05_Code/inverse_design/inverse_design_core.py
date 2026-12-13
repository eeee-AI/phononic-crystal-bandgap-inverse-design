"""Shared geometry, differential-evolution and corrected FEM helpers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv, hashlib, io, json, shutil, subprocess, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "revised" / "05_Code"
DATA_DIR = CODE / "数据处理"
BLOCH_DIR = CODE / "corrected_bloch_package"
GENERATOR = DATA_DIR / "generate_full_process.py"
PARAMS = ("r0", "r1", "r2", "t0", "t1", "t2")
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(BLOCH_DIR))
import calculate_full_area as geometry
import run_corrected_bloch as corrected



def curve_for(x: np.ndarray) -> np.ndarray:
    points = geometry.generate_square_control_points(*map(float, x[:3]))
    curve = geometry.create_closed_bezier_curve(points, tuple(map(float, x[3:6])))
    return geometry.scale_curve_to_envelope(curve, 30)

def render(curve: np.ndarray, dpi: int = 150) -> Image.Image:
    # Match calculate_full_area.plot_full_curve and resize its 600-pixel PNG.
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    ax.add_patch(plt.Rectangle((-16.5, -16.5), 33, 33,
                               fill=False, edgecolor="black", linewidth=1))
    ax.plot(curve[:, 0], curve[:, 1], "b-", linewidth=2)
    ax.fill(curve[:, 0], curve[:, 1], "lightblue", alpha=0.4)
    ax.set_xlim(-16.5, 16.5)
    ax.set_ylim(-16.5, 16.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buffer.seek(0)
    with Image.open(buffer) as raw:
        return raw.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)

class Search:


    def objective(self, z):
            return self.evaluate(z)[0]


    def pick(self, round_id: int) -> list[dict]:
            self.trace = []
            self.cache = {}
            result = differential_evolution(
                self.objective, self.bounds, strategy="best1bin", popsize=self.args.popsize,
                maxiter=self.args.maxiter, mutation=(0.5, 1.0), recombination=0.7,
                seed=self.args.seed + round_id, polish=False, disp=False,
            )
            print(f"[round {round_id}] DE evaluations={result.nfev}, best score={result.fun:.1f}", flush=True)
            chosen = []
            seen = set()
            for item in sorted(self.trace, key=lambda x: x["score"]):
                key = tuple(np.round(item["params"], 4))
                if key in seen:
                    continue
                seen.add(key)
                if any(np.linalg.norm((np.array(item["params"][:5]) -
                                       np.array(other["params"][:5])) / self.scale) < 0.06
                       for other in chosen):
                    continue
                chosen.append(item)
                if len(chosen) == self.args.candidates:
                    break
            if len(chosen) != self.args.candidates:
                raise RuntimeError("DE did not produce enough diverse legal candidates")
            return chosen


def write_sector(curve: np.ndarray, path: Path):
    points = [[16.5, 0.0]]
    points.extend([[float(x), float(y)] for x, y in curve
                   if x >= -1e-8 and y >= -1e-8 and y <= x + 1e-8])
    points.append([16.5, 16.5])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y"))
        writer.writerows(points)

def build_corrected_inputs(candidate: dict, round_dir: Path, rank: int, args) -> Path:
    stem = f"inverse_r{candidate['round']:02d}_c{rank:02d}"
    area = int(candidate["area_percent"])
    curve = curve_for(np.asarray(candidate["params"]))
    candidate_dir = round_dir / stem
    candidate_dir.mkdir(parents=True, exist_ok=True)
    image = candidate_dir / f"{area}_{stem}.png"
    sector = candidate_dir / f"{area}_{stem}_sector.txt"
    render(curve).save(image)
    write_sector(curve, sector)
    legacy = candidate_dir / "legacy_generated_do_not_run"
    legacy.mkdir(exist_ok=True)
    code = ("import sys; sys.path.insert(0, " + repr(str(DATA_DIR)) + "); "
            "import generate_full_process; generate_full_process.process_sector_file("
            + repr(str(sector)) + ", output_dir=" + repr(str(legacy)) + ")")
    command = [str(args.python), "-c", code]
    with (candidate_dir / "mesh_generation.log").open("wb") as stream:
        completed = subprocess.run(command, cwd=candidate_dir, stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=args.mesh_timeout)
    if completed.returncode:
        raise RuntimeError(f"Mesh generation failed: {candidate_dir / 'mesh_generation.log'}")
    meshes = list(legacy.glob("*_c3d6_node_element.inp"))
    templates = [p for p in legacy.glob("*_c3d6_*.inp")
                 if p.name.rsplit("_", 1)[-1].removesuffix(".inp").isdigit()]
    if len(meshes) != 1 or len(templates) != 21:
        raise RuntimeError(f"Expected 1 mesh and 21 legacy templates: {candidate_dir}")
    corrected_dir = candidate_dir / "corrected_22_kpoints"
    corrected_dir.mkdir(exist_ok=True)
    shutil.copy2(meshes[0], corrected_dir / "mesh.inp")
    template = templates[0].read_text(encoding="ascii").splitlines()
    for point, (kx, ky) in enumerate(corrected.k_path(), 1):
        (corrected_dir / f"k{point:02d}.inp").write_text(
            corrected.corrected_input(template, kx, ky), encoding="ascii")
    candidate["image"] = str(image)
    candidate["corrected_inp_dir"] = str(corrected_dir)
    return corrected_dir

def solve_candidate(candidate: dict, inp_dir: Path, args) -> list[dict]:
    corrected.CPUS_PER_JOB = args.cpus
    all_modes = [None] * 22

    def run_point_with_retry(inp: Path) -> list[float]:
        try:
            return corrected.run_point(inp, args.abaqus, 20)
        except corrected.AbaqusLicenseError:
            raise
        except RuntimeError as exc:
            # Abaqus occasionally fails to launch under concurrent load. A
            # successful k-point is cached by run_point; retry only transient
            # launcher/solver errors, never a locked or malformed input.
            transient = ("Invalid platform", "unknown exception",
                         "Standard Analysis exited with an error")
            if not any(marker in str(exc) for marker in transient):
                raise
            time.sleep(5)
            return corrected.run_point(inp, args.abaqus, 20)

    with ThreadPoolExecutor(max_workers=args.parallel_jobs) as pool:
        jobs = {pool.submit(run_point_with_retry, inp_dir / f"k{point:02d}.inp"):
                point for point in range(1, 23)}
        done = 0
        for future in as_completed(jobs):
            point = jobs[future]
            all_modes[point - 1] = future.result()
            done += 1
            if done % 5 == 0 or done == 22:
                print(f"  {Path(inp_dir).parent.name}: {done}/22 k points", flush=True)
    x = candidate["params"]
    source = {"case_key": hashlib.sha256(json.dumps(x).encode()).hexdigest(),
              "model": Path(inp_dir).parent.name, "original_idx": -1,
              "area_bin_percent": int(candidate["area_percent"]),
              **dict(zip(PARAMS, x)), "param_key": ",".join(f"{v:.6f}" for v in x),
              "mode_count": 20}
    gaps, spread = corrected.calculate_gaps(source, all_modes)
    if spread > 5:
        raise ValueError(f"Mode-pair spread {spread} Hz")
    return gaps