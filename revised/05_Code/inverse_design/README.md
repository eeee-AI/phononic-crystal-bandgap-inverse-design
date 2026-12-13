# Inverse design

`run_corrected_first_gap_inverse.py` implements surrogate-guided differential-evolution search, FEM candidate verification and residual calibration. The six published target cases and their verified inputs/outputs are in `revised/archives/`.

After `python revised/unpack_data.py` and `python weights/restore_weights.py`, install the packages in `requirements.txt` and configure Abaqus. Example:

```bash
python revised/05_Code/inverse_design/run_corrected_first_gap_inverse.py --target-center 40000 --target-width 10000 --run-abaqus --abaqus /path/to/abaqus --center-ckpt weights/center_frequency_full.pt --width-ckpt weights/bandgap_width_full.pt --geometry-filter weights/geometry_filter_cbam.pth
```

The workflow uses the first positive gap labels wider than 1,000 Hz and samples 22 points on M-Gamma-X-M. Set a fresh `--output` directory for each run. Abaqus and its solver license are required for FEM verification.
