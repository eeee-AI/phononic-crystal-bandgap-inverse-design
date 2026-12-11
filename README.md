# Phononic Crystal Bandgap Inverse Design

Materials for *Inverse Design of Customized Bandgap Characteristics in Phononic Crystals Using Boundary-Enhanced Surrogate Models*.

## Files

- `revised/05_Code/`: geometry, meshing, corrected Bloch calculations, dataset preparation and result verification.
- `revised/02_Data/`: Excel and CSV results for the six supplementary cases.
- `revised/archives/`: dataset tables and six cases' INP, DAT and CAE files.
- `weights/`: full-data optimized center-frequency and bandgap-width model checkpoints.

## Quick start

Python 3.10 or later:

```bash
pip install -r requirements.txt
python revised/unpack_data.py
python revised/verify_tables.py
python revised/05_Code/verify_six_cases.py
python weights/restore_weights.py
```

The weight utility merges the binary parts into `center_frequency_full.pt` and `bandgap_width_full.pt` and verifies their checksums.

To recalculate a supplied structure with Abaqus:

```bash
python revised/05_Code/run_archived_inputs.py C01_40_10 --output new_fem_output --abaqus abaqus --cpus 2
```

Please cite the associated article when using these materials.
