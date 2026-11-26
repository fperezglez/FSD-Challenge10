# Challenge 10 – JPEG Double-Compression Forensics

This repository contains the material for Challenge 10 of the **Data Forensics and Security** course.

## Files

- `run_all.py` – Python script to run the experiment.
- `lena.tif` – Original Lena image.
- `lena_forged.jpg` – Forged Lena image containing an inserted region.

## Requirements

Python 3 with the following packages:

- NumPy
- Matplotlib
- Pillow
- SciPy

## How to run

1. Download or clone this repository.
2. Open `run_all.py` in Spyder.
3. Check that the two image files are in the same folder as the script.
4. Edit the parameters at the beginning of the script.
5. Run the script.

You can choose between three DCT coefficient configurations (1, 6 or 63 coefficients), select the reference image, and choose the coefficient used to plot the histograms.

## Objective

Investigate whether JPEG double-compression traces can help localize a forged region by comparing DCT coefficient statistics and examining the resulting likelihood maps.

**No ground-truth mask is used.**
