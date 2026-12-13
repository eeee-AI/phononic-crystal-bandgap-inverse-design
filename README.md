# Phononic Crystal Bandgap Inverse Design

Materials for *Inverse Design of Customized Bandgap Characteristics in Phononic Crystals Using Boundary-Enhanced Surrogate Models*.

## Files

- `revised/05_Code/`: dataset preparation, geometry, corrected Bloch calculation, inverse-design search and verification.
- `revised/02_Data/`: Excel and CSV results for the six supplementary cases.
- `revised/archives/`: dataset tables and six cases’ INP, DAT and CAE files.
- `weights/`: full-data optimized regression checkpoints and geometry-validity weights.

## Quick start

Python 3.10 or later:

```bash
pip install -r requirements.txt
python revised/unpack_data.py
python revised/verify_tables.py
python revised/05_Code/verify_six_cases.py
python weights/restore_weights.py
```

Run inverse design with `revised/05_Code/inverse_design/README.md`.
