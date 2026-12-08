# Finger Motor Imagery Dataset — Spectral Analysis Suite

Analysis pipeline accompanying the dataset descriptor:

> Damm, L. M., Jiang, D., & Demosthenous, A. *Sequential and Random Cue
> Ordered Finger Motor Imagery Dataset.* (Frontiers in Neuroscience,
> [year/DOI])
>
> **Dataset:** Random and Sequential Order Finger Motor Imagery, UCL
> Research Data Repository, version 2.0
> (https://rdr.ucl.ac.uk/articles/dataset/Random_and_Sequential_Order_Finger_Motor_Imagery/33332307),
> licensed CC0

This single script (`DATAREPORT.py`) performs **one preprocessing pass per
recording** that feeds every figure and every CSV, so all outputs share
identical parameters, montage, exclusions, and analysis windows. It
regenerates all validation figures, tables, and quality-control metrics
reported in the paper.

## Requirements

- Python 3.9+
- numpy, scipy, matplotlib
- MNE-Python >= 1.0 (`pip install mne`)

Tested with [Python version, MNE version — **fill in**].

## Usage

1. Download the BIDS-formatted dataset (v2.0) from the link above and
   unpack it locally.
2. Run the script:
3.  When prompted (`Dataset Location:`), enter the path to the unpacked
   BIDS root directory (the folder containing `sub-01/`, …, `sub-20/`,
   `participants.tsv`, etc.).

No command-line arguments are needed. All outputs are written to
`<BIDS_ROOT>/derivatives/psd_suite/`.

**Expected data layout:** the script looks for
`sub-XX/eeg/sub-XX_task-{random|sequential}_run-YY_eeg.edf` for
subjects 1–20, runs 1–2, in both cue-order conditions. Event onsets are
read from the EDF annotations (written per BIDS `events.tsv`); if no
annotations are present, the embedded stimulus channel (`STI 014`) is
used and onsets are detected from value transitions.

## What it does

For every recording:

1. Drop stimulus and reference channels; keep the 62 EEG channels.
2. Apply the standard extended 10-10 montage (`standard_1005`).
3. Bandpass filter 3–45 Hz.
4. Compute report-only per-channel QC metrics (before re-referencing).
5. Drop any manually configured bad channels.
6. Common-average reference the remaining EEG channels.

Event-locked spectral windows are then computed per cue onset:

- **Pre-cue rest window:** −2.0 to 0.0 s
- **Post-cue imagery window:** 0.5 to 3.5 s

Power spectra are estimated with Welch PSDs (Hann window, 1024 samples
≈ 2 s at 512 Hz, 50 % overlap), averaged across trials and runs within
each participant before group averaging. Band-limited changes are
reported for mu (8–13 Hz) and beta (13–30 Hz) as the relative power
change 100 × (post − pre) / pre (%).

### QC philosophy

`channel_metrics.csv` is **report-only**: nothing is removed
automatically. A channel is flagged as suspect if the robust z-score of
its standard deviation across the cap exceeds |z| > 5, or if its standard
deviation is below 5 % of the cap median (flat). Because channel
variance is strongly topography-dependent and electrode impedance varies
between subjects and sessions, flags are expected to appear in nearly
every recording; interpret them descriptively, not as exclusion
criteria.

**Exclusions are explicit and reproducible** via two configuration
variables in the script:

- `SKIP_RUNS` — whole recordings to exclude, e.g. `[(17, 'random', 2)]`
- `MANUAL_BADS` — per-recording bad-channel lists, e.g.
  `{(17, 'random', 1): ['AF9', 'T7']}`

Bad channels are removed *before* common-average referencing. Running
the suite once with empty exclusions and once with exclusions filled
from `channel_metrics.csv` constitutes the "does the pattern persist
after QC" sensitivity check.

Recordings whose EEG channel set differs from the modal (most common)
channel set across the dataset are skipped, ensuring a common spatial
layout for group-level topographies.

### Sensorimotor ROI

Participant-level statistics use a 21-channel sensorimotor region of
interest (C1–C6, Cz, CP1–CP6, CPz, FC1–FC6, FCz). Bootstrap 95 %
confidence intervals use 10,000 participant resamples with a fixed seed
(`BOOT_SEED = 12345`), so reported CIs are exactly reproducible.

## Outputs

All written to `<BIDS_ROOT>/derivatives/psd_suite/`.

### Figures

| File | Contents |
|------|----------|
| `figA_topo_grandaverage.png` | Grand-average ERD topographies (rows: cue order; columns: band) |
| `figB_topo_per_finger.png` | Grand-average topographies per cued finger (rows) × band × cue order (columns) |
| `figC_roi_consistency.png` | Per-subject sensorimotor-ROI mu/beta change; group mean + bootstrap CI; paired random−sequential difference |
| `figD_pre_post.png` | Within-subject normalised pre- vs post-cue power per condition (scaling-artefact check) |
| `figE_psd_pre_vs_post_grandaverage.png` | Grand-average PSD at the central electrode, pre vs post, per cue order |
| `figF_psd_per_subject.png` | Per-subject PSD small multiples |

Paper correspondence: Figure 1 combines `figA` + `figD`;
Supplementary figures use `figB` (per-finger maps), `figC`
(ROI consistency), `figE` (grand-average PSD per cue order), and
`figF` (per-subject spectra); Supplementary QC and ROI tables are
generated from the CSVs below (by the accompanying
`csv_to_latex_tables.py`).

### CSVs

| File | Contents |
|------|----------|
| `band_power_per_run.csv` | Pooled per-run, per-channel band power (subject, task, run, band, channel, pre, post, pct) |
| `finger_power_per_run.csv` | Per-finger equivalent (+ cue, finger) |
| `channel_metrics.csv` | Report-only per-channel QC descriptors |
| `roi_summary.csv` | Per-subject ROI averages |
| `stats_summary.csv` | Group ROI statistics with bootstrap 95 % CIs |
| `cz_psd_diagnostic.csv` | Per-subject/condition mu+beta dB at the central electrode, pre vs post |

## Configuration

Parameters are defined in the `CONFIGURATION` block at the top of the
script: analysis windows (`PRE`, `POST`), frequency bands (`BANDS`),
filter cut-offs, Welch segment length, minimum usable windows per run,
QC thresholds, ROI channel list, bootstrap settings, and the central
electrode preference. Defaults reproduce all results reported in the
paper.

## Known data caveat

Three participants (S17–S19) show prominent, regularly spaced (~10 Hz)
spectral peaks with participant-specific offsets, consistent with
aliased high-frequency interference of electronic origin rather than
neural activity. The affected recordings were retained in the paper's
analyses; the per-subject PSD figure allows users to identify and, if
desired, exclude or down-weight them in their own analyses.



## License
MIT 

## Contact

Laura M. Damm — laura.damm.23@ucl.ac.uk
Bioelectronics Group, Department of Electronic and Electrical
Engineering, University College London
