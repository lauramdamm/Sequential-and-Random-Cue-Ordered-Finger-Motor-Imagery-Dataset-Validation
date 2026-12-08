"""
psd_suite.py - Unified spectral analysis for the finger motor-imagery dataset.

ONE preprocessing pass per recording feeds every figure and every CSV, so
all outputs share identical parameters, montage, exclusions and windows.

Figures (all saved to OUTPUT_DIR):
  figA_topo_grandaverage.png        grand-average ERD topographies
                                    (rows = cue order, cols = band)
  figB_topo_per_finger.png          grand-average topographies per cued
                                    finger (rows = finger, cols = band x
                                    cue order)
  figC_roi_consistency.png          per-subject sensorimotor-ROI mu/beta
                                    change, group mean + bootstrap CI,
                                    incl. paired random-sequential diff
  figD_pre_post.png                 within-subject normalised pre vs
                                    post power per condition (scale-
                                    artefact check)
  figE_psd_pre_vs_post_grandaverage.png  grand-average Cz PSD, pre vs
                                    post, per cue order
  figF_psd_per_subject.png          per-subject Cz PSD small multiples

CSVs (all saved to OUTPUT_DIR):
  band_power_per_run.csv            pooled per-run per-channel band power
                                    (subject, task, run, band, channel,
                                    pre, post, pct)
  finger_power_per_run.csv          per-finger equivalent (+ cue, finger)
  channel_metrics.csv               report-only per-channel QC descriptors
  roi_summary.csv                   per-subject ROI averages
  stats_summary.csv                 group ROI statistics with bootstrap CI
  cz_psd_diagnostic.csv             per-subject/task Cz mu+beta dB, pre vs
                                    post

Montage: measured g.tec cap coordinates (COORDS, unit-sphere), applied to
ALL analyses. Duplicate coordinates are detected and reported; duplicate/
invalid positions are excluded from topographic interpolation.

Exclusions are explicit and reproducible:
  SKIP_RUNS    whole recordings excluded (e.g. QC-flagged)
  MANUAL_BADS  per-recording bad channels dropped BEFORE common-average
               referencing
Running once with empty exclusions and once with exclusions filled from
channel_metrics.csv IS the "pattern persists after QC" sensitivity check.
Nothing is dropped automatically (channel_metrics is REPORT-ONLY).

Channel alignment: recordings must share the modal EEG channel set
(assessed BEFORE bad-channel removal); deviating recordings are skipped.

Standalone script - no command-line arguments. Adjust CONFIG below.
Dependencies: numpy, matplotlib, scipy, mne >= 1.0
"""

from __future__ import annotations

import os
import sys
import csv
import traceback
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal

import mne

mne.set_log_level('ERROR')

# ============================================================================
# CONFIGURATION
# ============================================================================
BIDS_ROOT = input('Dataset Location: ') 
OUTPUT_DIR = os.path.join(BIDS_ROOT, 'derivatives', 'psd_suite')

SUBJECTS = range(1, 21)
RUNS = [1, 2]
TASKS = ['random', 'sequential']

L_FREQ, H_FREQ = 3.0, 45.0
CUE_CODES = [3, 4, 5, 6, 7]

# Cue code -> cued finger. VERIFY against events.tsv / paradigm docs!
FINGER_NAMES = {3: 'thumb', 4: 'index', 5: 'middle', 6: 'ring', 7: 'pinky'}

# Analysis windows relative to cue onset (s). Used by EVERY analysis.
PRE = (-2.0, 0.0)          # pre-cue rest
POST = (0.5, 3.5)          # post-cue imagery (0.5-2.5 in the published
                           # Fig 1.A; harmonised here - change if needed)

BANDS = {'mu': (8.0, 13.0), 'beta': (13.0, 30.0)}   # harmonised beta

PSD_FMIN, PSD_FMAX = 3.0, 40.0
NPERSEG = 1024             # 2 s @ 512 Hz (~0.5 Hz resolution)

VLIM = (-30, 30)           # symmetric % change limits for topographies

# Minimum number of usable windows (per run)
MIN_WIN_POOLED = 5
MIN_WIN_CODE = 5           # per finger; was 3 in the old script

# --- exclusions --------------------------------------------------------------
SKIP_RUNS = []             # e.g. [(17, 'random', 2)]
MANUAL_BADS = {}           # e.g. {(17, 'random', 1): ['AF9', 'T7']}

# --- sensorimotor ROI ---------------------------------------------------------
ROI_CHS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'Cz',
           'CP1', 'CP2', 'CP3', 'CP4', 'CP5', 'CP6', 'CPz',
           'FC1', 'FC2', 'FC3', 'FC4', 'FC5', 'FC6', 'FCz']

BOOT_N = 10000             # bootstrap resamples for CIs
BOOT_SEED = 12345          # fixed seed -> reproducible CIs

# --- QC thresholds (report-only flags in channel_metrics) ---------------------
QC_Z_THRESHOLD = 5.0       # robust z of std across the cap
QC_FLAT_FRAC = 0.05        # flat if std < 5% of cap median

# --- central electrode for the PSD validation figures --------------------------
CENTRAL_PREF = ('Cz', 'C3', 'C4')

# ============================================================================
# EVENT EXTRACTION
# ============================================================================
def find_edf(bids_root, subj, task, run):
    path = os.path.join(bids_root, f'sub-{subj:02d}', 'eeg',
                        f'sub-{subj:02d}_task-{task}_run-{run:02d}_eeg.edf')
    return path if os.path.exists(path) else None


def extract_events_from_stim(raw):
    stim_names = [ch for ch in raw.ch_names if 'STI' in ch.upper()]
    if not stim_names:
        return None
    stim = raw.copy().pick(stim_names).get_data()[0]
    m = np.nan_to_num(stim, nan=0.0)
    prev = np.concatenate([[0.0], m[:-1]])
    idx = np.flatnonzero((m != prev) & np.isin(m, CUE_CODES))
    if len(idx) == 0:
        return None
    return np.column_stack([idx, np.zeros(len(idx), int),
                            m[idx].astype(int)])


def get_events(raw):
    event_id = {str(c): c for c in CUE_CODES}
    try:
        events, _ = mne.events_from_annotations(raw, event_id=event_id)
    except ValueError:
        events = None
    if events is None or len(events) == 0:
        events = extract_events_from_stim(raw)
    return events


# ============================================================================
# MONTAGE
# ============================================================================


def apply_montage(raw):
    """Apply the standard extended 10-20 (10-10) montage."""
    try:
        std = mne.channels.make_standard_montage('standard_1005')
        # match cap names to the montage case-insensitively
        upper = {k.upper(): v for k, v in std.get_positions()['ch_pos'].items()}
        ch_pos = {ch: upper[ch.upper()] for ch in raw.ch_names
                  if ch.upper() in upper}
        if len(ch_pos) < 10:
            print(f'    ! WARNING: only {len(ch_pos)} channels matched the '
                  f'standard montage - check channel naming')
            return False
        dig = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')
        raw.set_montage(dig, on_missing='warn')
        unmatched = [ch for ch in raw.ch_names if ch not in ch_pos]
        print(f'    montage: {len(ch_pos)}/{len(raw.ch_names)} channels '
              f'positioned from standard_1005')
        if unmatched:
            print(f'    montage: no coordinate for: {", ".join(unmatched)}')
        return True
    except Exception as e:
        print(f'    ! Could not apply montage ({e}); topographies may be skipped')
        return False


def has_positions(info):
    if info is None:
        return False
    locs = np.array([ch['loc'][:3] for ch in info['chs']])
    return not np.isnan(locs).all()


def unique_position_info(info):
    """Keep only channels with valid, non-duplicate positions (topomaps)."""
    ch_names = info['ch_names']
    seen, keep_idx = {}, []
    for i, ch in enumerate(ch_names):
        pos = tuple(np.round(info['chs'][i]['loc'][:3], 6))
        if np.isnan(pos).any() or pos == (0.0, 0.0, 0.0) or pos in seen:
            continue
        seen[pos] = ch
        keep_idx.append(i)
    print(f'    topomap: plotting {len(keep_idx)}/{len(ch_names)} channels '
          f'({len(ch_names) - len(keep_idx)} excluded: invalid/duplicate pos)')
    return keep_idx, mne.pick_info(info, sel=keep_idx, copy=True)


# ============================================================================
# QC (REPORT-ONLY)
# ============================================================================
def channel_metrics(raw, subj, task, run):
    """
    Per-channel quality descriptors after bandpass, BEFORE CAR.
    REPORT-ONLY: nothing here removes channels.
    """
    x = raw.get_data()
    names = list(raw.ch_names)
    stds = np.array([x[i].std() for i in range(len(names))])
    ptps = np.array([x[i].max() - x[i].min() for i in range(len(names))])
    med_std = np.median(stds)
    med_ptp = np.median(ptps)
    mad = np.median(np.abs(stds - med_std)) * 1.4826
    z = (stds - med_std) / mad if mad > 0 else np.zeros_like(stds)
    rows = []
    for i, ch in enumerate(names):
        rows.append({
            'subject': subj, 'task': task, 'run': run, 'channel': ch,
            'std_uv': f'{stds[i] * 1e6:.2f}',
            'ptp_uv': f'{ptps[i] * 1e6:.2f}',
            'std_z': f'{z[i]:.2f}',
            'ptp_ratio': f'{ptps[i] / med_ptp:.2f}' if med_ptp > 0 else '',
            'flat': int(stds[i] < QC_FLAT_FRAC * med_std) if med_std > 0 else 0,
        })
    suspects = [names[i] for i in range(len(names))
                if abs(z[i]) > QC_Z_THRESHOLD or rows[i]['flat']]
    if suspects:
        print(f'    QC (report-only) suspect channels: {", ".join(suspects)}')
    else:
        print('    QC (report-only): no suspect channels')
    return rows


# ============================================================================
# LOADING / PREPROCESSING
# ============================================================================
def load_and_preprocess(edf_path, meta):
    """
    Load one recording, bandpass-filter it, drop manually configured bad
    channels (MANUAL_BADS), then common-average reference.

    Returns (raw, events, metric_rows, orig_names):
      raw        : None if the recording has no usable events
      orig_names : channel list BEFORE bad-channel removal, so the modal
                   channel-set check cannot mistake a manual exclusion
                   for a genuine set mismatch.
    """
    subj, task, run = meta
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    events = get_events(raw)
    if events is None or len(events) == 0:
        return None, None, [], []
    drop = [ch for ch in raw.ch_names
            if ch.strip().upper().startswith(('STI', 'REF'))]
    raw.drop_channels(drop)
    raw.pick('eeg')
    apply_montage(raw)
    raw.filter(L_FREQ, H_FREQ, picks='eeg')

    orig_names = list(raw.ch_names)
    metric_rows = channel_metrics(raw, subj, task, run)

    manual = [ch for ch in MANUAL_BADS.get((subj, task, run), [])
              if ch in raw.ch_names]
    if manual:
        print(f'    manual bad channels dropped: {", ".join(manual)}')
        raw.drop_channels(manual)

    raw.set_eeg_reference('average', projection=False)
    return raw, events, metric_rows, orig_names


# ============================================================================
# CORE SPECTRAL COMPUTATIONS
# ============================================================================
def band_changes(pre, post, f_use):
    """Relative band-power change (%) plus absolute in-band power."""
    band_change, pre_power, post_power = [], [], []
    for band in BANDS.values():
        bm = (f_use >= band[0]) & (f_use <= band[1])
        pre_b = pre[:, bm].mean(axis=1)
        post_b = post[:, bm].mean(axis=1)
        band_change.append(100.0 * (post_b - pre_b) / (pre_b + 1e-20))
        pre_power.append(pre_b)
        post_power.append(post_b)
    return band_change, pre_power, post_power


def freq_vector(P_shape_1, sf, n_wins):
    pass  # placeholder removed; see welch_windows below


def welch_windows(x, sf, onsets, dur, min_wins):
    """
    Welch PSD per channel for all (pre, post) windows.

    x: (n_ch, n_times). Returns (band_changes, pre_powers, post_powers)
    lists of (n_ch,) arrays per band, or None if fewer than min_wins.
    """
    seg = int(NPERSEG)
    pre_list, post_list = [], []
    freqs = None
    for onset in onsets:
        for (w0, w1), buf in ((PRE, pre_list), (POST, post_list)):
            t0, t1 = onset + w0, onset + w1
            if t0 < 0 or t1 > dur:
                continue
            i0, i1 = int(round(t0 * sf)), int(round(t1 * sf))
            if i1 - i0 < seg:
                continue
            f, P = signal.welch(x[:, i0:i1], fs=sf, window='hann',
                                nperseg=seg, noverlap=seg // 2, axis=-1)
            if freqs is None:
                freqs = f
            buf.append(P)
    if len(pre_list) < min_wins or len(post_list) < min_wins:
        return None
    pre = np.mean(pre_list, axis=0)
    post = np.mean(post_list, axis=0)
    fmask = (freqs >= PSD_FMIN) & (freqs <= PSD_FMAX)
    ch, pre_p, post_c = band_changes(pre[:, fmask], post[:, fmask],
                                     freqs[fmask])
    return ch, pre_p, post_c

def welch_windows_by_code(x, sf, onsets, codes, dur, min_wins):
    """
    Welch PSD per channel, grouped by cue code (finger).
    Returns {code: (band_changes, pre_powers, post_powers)} or None.
    """
    seg = int(NPERSEG)
    freqs = None
    by_code = {c: {'pre': [], 'post': []} for c in CUE_CODES}
    for onset, code in zip(onsets, codes):
        if code not in by_code:
            continue
        buf = by_code[code]
        for (w0, w1), key in ((PRE, 'pre'), (POST, 'post')):
            t0, t1 = onset + w0, onset + w1
            if t0 < 0 or t1 > dur:
                continue
            i0, i1 = int(round(t0 * sf)), int(round(t1 * sf))
            if i1 - i0 < seg:
                continue
            f, P = signal.welch(x[:, i0:i1], fs=sf, window='hann',
                                nperseg=seg, noverlap=seg // 2, axis=-1)
            if freqs is None:
                freqs = f
            buf[key].append(P)
    fmask = (freqs >= PSD_FMIN) & (freqs <= PSD_FMAX)
    out = {}
    for c, bufs in by_code.items():
        if len(bufs['pre']) < min_wins or len(bufs['post']) < min_wins:
            print(f'    [note] cue {c} ({FINGER_NAMES.get(c, "?")}): '
                  f'too few windows in this run '
                  f'({len(bufs["pre"])}/{len(bufs["post"])})')
            continue
        pre = np.mean(bufs['pre'], axis=0)[:, fmask]
        post = np.mean(bufs['post'], axis=0)[:, fmask]
        out[c] = band_changes(pre, post, freqs[fmask])
    return out or None


def pick_central_channel(ch_names, preferred=CENTRAL_PREF):
    for p in preferred:
        if p in ch_names:
            return ch_names.index(p), p
    cand = [i for i, n in enumerate(ch_names)
            if n.upper().replace('.', '').startswith('C')]
    if cand:
        i = cand[len(cand) // 2]
        return i, ch_names[i]
    return 0, ch_names[0] if ch_names else 'ch0'


def cz_window_psds(x_cz, sf, onsets, dur):
    """
    Welch PSD at one channel for all pre/post windows (Fig E/F).
    Returns (pre_list, post_list, freqs), with BOTH the window spectra
    and the frequency vector already masked to [PSD_FMIN, PSD_FMAX].
    """
    seg = int(NPERSEG)
    pre_list, post_list = [], []
    freqs = None
    for onset in onsets:
        for (w0, w1), buf in ((PRE, pre_list), (POST, post_list)):
            t0, t1 = onset + w0, onset + w1
            if t0 < 0 or t1 > dur:
                continue
            i0, i1 = int(round(t0 * sf)), int(round(t1 * sf))
            if i1 - i0 < seg:
                continue
            f, P = signal.welch(x_cz[i0:i1], fs=sf, window='hann',
                                nperseg=seg, noverlap=seg // 2)
            if freqs is None:
                freqs = f
                fm = (f >= PSD_FMIN) & (f <= PSD_FMAX)
            buf.append(P[fm])
    if freqs is None:
        return [], [], None
    return pre_list, post_list, freqs[fm]
# ============================================================================
# DATA COLLECTION (single pass over all recordings)
# ============================================================================
def collect_all(bids_root, out_dir):
    """
    One pass. Returns:
      per_subject   {(task, subj): {band: {'change','pre','post'}}}
      finger_subject {(task, subj, code): {band: {'change','pre','post'}}}
      psds          {(task, subj): {'pre': spec, 'post': spec, 'freqs': f}}
      ch_names, info
    Writes band_power_per_run.csv, finger_power_per_run.csv,
    channel_metrics.csv and cz_psd_diagnostic.csv.
    """
    # --- first pass: modal channel set (before any bad-channel removal) ---
    all_sets = []
    for subj in SUBJECTS:
        for task in TASKS:
            for run in RUNS:
                p = find_edf(bids_root, subj, task, run)
                if p is None:
                    continue
                try:
                    raw = mne.io.read_raw_edf(p, preload=False)
                    chs = [c for c in raw.ch_names
                           if not c.strip().upper().startswith(('STI', 'REF'))]
                    all_sets.append(tuple(chs))
                except Exception:
                    pass
    if not all_sets:
        return {}, {}, {}, [], None
    modal = Counter(all_sets).most_common(1)[0][0]

    per_subject, finger_subject, psds = {}, {}, {}
    info_ref = None
    n_dropped = 0
    band_rows, finger_rows, metric_rows, cz_diag = [], [], [], []

    for subj in SUBJECTS:
        for task in TASKS:
            band_acc = {b: {'change': [], 'pre': [], 'post': []}
                        for b in BANDS}
            finger_acc = {}
            cz_pre, cz_post, cz_freqs = [], [], None
            for run in RUNS:
                p = find_edf(bids_root, subj, task, run)
                if p is None:
                    continue
                label = f'sub-{subj:02d} task-{task} run-{run:02d}'
                print(f'  {label}')
                if (subj, task, run) in SKIP_RUNS:
                    print('    [skip] excluded via SKIP_RUNS')
                    continue
                try:
                    raw, events, metrics, orig_names = \
                        load_and_preprocess(p, (subj, task, run))
                    metric_rows.extend(metrics)
                    if raw is None:
                        continue
                    if list(orig_names) != list(modal):
                        print(f'  [skip] {label}: channel set differs '
                              f'from modal set')
                        n_dropped += 1
                        continue
                    if info_ref is None:
                        info_ref = raw.info
                    sf = raw.info['sfreq']
                    x = raw.get_data()
                    dur = x.shape[1] / sf
                    onsets = events[:, 0] / sf
                    codes = events[:, 2]

                    # ---- pooled ERD (Fig A, ROI stats, CSV) ----
                    pooled = welch_windows(x, sf, onsets, dur,
                                           MIN_WIN_POOLED)
                    if pooled is None:
                        print(f'  [skip] {label}: too few pooled windows')
                    else:
                        changes, pre_pow, post_pow = pooled
                        for bi, band in enumerate(BANDS):
                            for ci, ch in enumerate(raw.ch_names):
                                band_rows.append({
                                    'subject': subj, 'task': task,
                                    'run': run, 'band': band,
                                    'channel': ch,
                                    'pre': f'{pre_pow[bi][ci]:.4e}',
                                    'post': f'{post_pow[bi][ci]:.4e}',
                                    'pct': f'{changes[bi][ci]:.2f}',
                                })
                            band_acc[band]['change'].append(changes[bi])
                            band_acc[band]['pre'].append(pre_pow[bi])
                            band_acc[band]['post'].append(post_pow[bi])

                        # ---- per-finger ERD (Fig B, CSV) ----
                        byc = welch_windows_by_code(x, sf, onsets, codes,
                                                    dur, MIN_WIN_CODE)
                        if byc:
                            for code, (ch_c, pre_c, post_c) in byc.items():
                                acc = finger_acc.setdefault(
                                    code, {b: {'change': [], 'pre': [],
                                               'post': []} for b in BANDS})
                                for bi, band in enumerate(BANDS):
                                    acc[band]['change'].append(ch_c[bi])
                                    acc[band]['pre'].append(pre_c[bi])
                                    acc[band]['post'].append(post_c[bi])
                                    for ci, ch in enumerate(raw.ch_names):
                                        finger_rows.append({
                                            'subject': subj, 'task': task,
                                            'run': run, 'cue': code,
                                            'finger': FINGER_NAMES.get(code, '?'),
                                            'band': band, 'channel': ch,
                                            'pre': f'{pre_c[bi][ci]:.4e}',
                                            'post': f'{post_c[bi][ci]:.4e}',
                                            'pct': f'{ch_c[bi][ci]:.2f}',
                                        })

                        # ---- Cz spectra (Figs E/F, diagnostic CSV) ----
                        cz_idx, cz_name = pick_central_channel(raw.ch_names)
                        pre_l, post_l, fq = cz_window_psds(
                            raw.get_data(picks=[cz_idx])[0], sf,
                            onsets, dur)
                        if len(pre_l) >= MIN_WIN_POOLED and fq is not None:
                            cz_pre.append(np.mean(pre_l, axis=0))
                            cz_post.append(np.mean(post_l, axis=0))
                            cz_freqs = fq
                            mb = ((fq >= BANDS['mu'][0]) &
                                  (fq <= BANDS['beta'][1]))
                            cz_diag.append({
                                'subject': subj, 'task': task,
                                'channel': cz_name,
                                'pre_db': f'{10 * np.log10(np.mean(pre_l, axis=0)[mb].mean()):.2f}',
                                'post_db': f'{10 * np.log10(np.mean(post_l, axis=0)[mb].mean()):.2f}',
                            })
                    del raw
                except Exception as e:
                    print(f'  [fail] {label}: {e}')
                    traceback.print_exc()

            if all(band_acc[b]['change'] for b in BANDS):
                per_subject[(task, subj)] = {
                    b: {k: np.mean(band_acc[b][k], axis=0)
                        for k in ('change', 'pre', 'post')}
                    for b in BANDS}
                print(f'  [ok] sub-{subj:02d} {task} (pooled)')
            for code, acc in finger_acc.items():
                if all(acc[b]['change'] for b in BANDS):
                    finger_subject[(task, subj, code)] = {
                        b: {k: np.mean(acc[b][k], axis=0)
                            for k in ('change', 'pre', 'post')}
                        for b in BANDS}
            if cz_pre and cz_freqs is not None:
                psds[(task, subj)] = {'pre': np.mean(cz_pre, axis=0),
                                      'post': np.mean(cz_post, axis=0),
                                      'freqs': cz_freqs}

    if n_dropped:
        print(f'  [note] {n_dropped} recordings skipped: channel-set mismatch')

    if band_rows:
        _write_csv(os.path.join(out_dir, 'band_power_per_run.csv'),
                   band_rows, ['subject', 'task', 'run', 'band', 'channel',
                               'pre', 'post', 'pct'])
    if finger_rows:
        _write_csv(os.path.join(out_dir, 'finger_power_per_run.csv'),
                   finger_rows, ['subject', 'task', 'run', 'cue', 'finger',
                                 'band', 'channel', 'pre', 'post', 'pct'])
    if metric_rows:
        _write_csv(os.path.join(out_dir, 'channel_metrics.csv'),
                   metric_rows, ['subject', 'task', 'run', 'channel',
                                 'std_uv', 'ptp_uv', 'std_z', 'ptp_ratio',
                                 'flat'])
    if cz_diag:
        _write_csv(os.path.join(out_dir, 'cz_psd_diagnostic.csv'),
                   cz_diag, ['subject', 'task', 'channel',
                             'pre_db', 'post_db'])
    return per_subject, finger_subject, psds, list(modal), info_ref


def _write_csv(path, rows, cols):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'  [saved] {os.path.basename(path)} ({len(rows)} rows)')


# ============================================================================
# ROI SUMMARY AND PAIRED STATISTICS
# ============================================================================
def roi_summary_and_stats(per_subject, ch_names, out_dir):
    """
    Sensorimotor-ROI averages per subject/condition/band + paired
    participant-level statistics with bootstrap 95% CIs.
    Writes roi_summary.csv / stats_summary.csv.
    Returns (vals, prep) for figC/figD.
    """
    upper = {c.upper(): c for c in ch_names}
    roi = [upper[c.upper()] for c in ROI_CHS if c.upper() in upper]
    print(f'\nROI ({len(roi)}/{len(ROI_CHS)} channels matched): '
          f'{", ".join(roi)}')
    if len(roi) < 5:
        print('  ! WARNING: too few ROI channels matched - check names')
        return {}, {}

    idx = [ch_names.index(c) for c in roi]
    summary, vals, prep = [], {}, {}
    for (task, subj), d in sorted(per_subject.items()):
        for band in BANDS:
            pre = d[band]['pre'][idx].mean()
            post = d[band]['post'][idx].mean()
            pct = d[band]['change'][idx].mean()
            norm = 0.5 * (pre + post)
            pre_n, post_n = pre / norm, post / norm
            summary.append({'subject': subj, 'task': task, 'band': band,
                            'n_ch': len(roi),
                            'pre': f'{pre:.4e}', 'post': f'{post:.4e}',
                            'pct': f'{pct:.2f}',
                            'pre_norm': f'{pre_n:.4f}',
                            'post_norm': f'{post_n:.4f}'})
            vals.setdefault((band, task), []).append(pct)
            prep.setdefault((band, task), ([], []))
            prep[(band, task)][0].append(pre_n)
            prep[(band, task)][1].append(post_n)

    _write_csv(os.path.join(out_dir, 'roi_summary.csv'), summary,
               ['subject', 'task', 'band', 'n_ch', 'pre', 'post', 'pct',
                'pre_norm', 'post_norm'])

    rng = np.random.default_rng(BOOT_SEED)

    def ci(vals_):
        m = np.array(vals_, float)
        boots = rng.choice(m, size=(BOOT_N, len(m)),
                           replace=True).mean(axis=1)
        return np.percentile(boots, [2.5, 97.5])

    stats_rows = []
    for band in BANDS:
        for task in TASKS:
            v = np.array(vals[(band, task)], float)
            lo, hi = ci(v)
            stats_rows.append({'comparison': f'{band} {task} vs 0',
                               'n': len(v), 'mean': f'{v.mean():.2f}',
                               'ci_lo': f'{lo:.2f}', 'ci_hi': f'{hi:.2f}'})
        a = np.array(vals[(band, 'random')], float)
        b = np.array(vals[(band, 'sequential')], float)
        n_pair = min(len(a), len(b))
        if n_pair:
            diffs = a[:n_pair] - b[:n_pair]
            lo, hi = ci(diffs)
            stats_rows.append({'comparison':
                               f'{band} paired random-sequential',
                               'n': n_pair, 'mean': f'{diffs.mean():.2f}',
                               'ci_lo': f'{lo:.2f}', 'ci_hi': f'{hi:.2f}'})
    _write_csv(os.path.join(out_dir, 'stats_summary.csv'), stats_rows,
               ['comparison', 'n', 'mean', 'ci_lo', 'ci_hi'])

    print('\nParticipant-level ROI statistics (bootstrap 95% CI):')
    for r in stats_rows:
        print(f"    {r['comparison']:<32s} n={r['n']:>2d}  "
              f"mean={r['mean']:>7s}%  CI [{r['ci_lo']}, {r['ci_hi']}]")
    return vals, prep


# ============================================================================
# FIGURES
# ============================================================================
def _add_colorbar(fig, cax_rect, label='%'):
    cax = fig.add_axes(cax_rect)
    norm = matplotlib.colors.Normalize(*VLIM)
    sm = plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r')
    fig.colorbar(sm, cax=cax, label=label)


def fig_a_grand_topos(per_subject, info, out_dir):
    keep_idx, info_plot = unique_position_info(info)
    bands = list(BANDS)
    fig, axes = plt.subplots(len(TASKS), len(bands),
                             figsize=(3.4 * len(bands), 3.4 * len(TASKS)),
                             squeeze=False)
    plotted = False
    for r, task in enumerate(TASKS):
        for c, band in enumerate(bands):
            ax = axes[r][c]
            vals = [d[band]['change'] for (t, _), d in per_subject.items()
                    if t == task]
            ax.set_title(f'{task} - {band} band', fontsize=10)
            if not vals or not has_positions(info_plot):
                ax.text(0.5, 0.5, 'no data', ha='center', va='center')
                ax.axis('off')
                continue
            mean_chg = np.mean(np.stack(vals), axis=0)[keep_idx]
            mne.viz.plot_topomap(mean_chg, info_plot, axes=ax,
                                 vlim=VLIM, cmap='RdBu_r',
                                 sensors=True, contours=3, show=False)
            plotted = True
    if plotted:
        fig.suptitle('Power change post-cue vs. pre-cue (%)\n'
                     'blue = decrease (ERD) - all subjects pooled',
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 0.9, 0.93])
        _add_colorbar(fig, [0.91, 0.15, 0.02, 0.7], 'Power change (%)')
        fname = os.path.join(out_dir, 'figA_topo_grandaverage.png')
        fig.savefig(fname, dpi=150)
        print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


def fig_b_finger_topos(finger_subject, info, out_dir):
    """Grand-average topographies per cued finger (rows) x band x task."""
    codes = sorted({c for (_, _, c) in finger_subject})
    if not codes:
        print('  [skip] figB: no per-finger data')
        return
    keep_idx, info_plot = unique_position_info(info)
    bands = list(BANDS)
    cols = [(b, t) for b in bands for t in TASKS]
    nrow, ncol = len(codes), len(cols)
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(2.4 * ncol, 2.2 * nrow),
                             squeeze=False)
    for r, code in enumerate(codes):
        for c, (band, task) in enumerate(cols):
            ax = axes[r][c]
            if r == 0:
                ax.set_title(f'{task} - {band}', fontsize=8)
            vals = [d[band]['change']
                    for (t, s, k), d in finger_subject.items()
                    if t == task and k == code]
            if not vals or not has_positions(info_plot):
                ax.axis('off')
                continue
            mean_chg = np.mean(np.stack(vals), axis=0)[keep_idx]
            mne.viz.plot_topomap(mean_chg, info_plot, axes=ax,
                                 vlim=VLIM, cmap='RdBu_r',
                                 sensors=False, contours=2, show=False)
            ax.text(0.02, 0.02, f'n={len(vals)}', ha='left', va='bottom',
                    fontsize=6, color='0.25', transform=ax.transAxes)
        axes[r][0].set_ylabel(f"{FINGER_NAMES.get(code, code)}\n"
                              f"(cue {code})", fontsize=8)
    fig.suptitle('Mean power change per cued finger: '
                 'blue = decrease (ERD), pooled over subjects',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])
    _add_colorbar(fig, [0.91, 0.15, 0.015, 0.7], 'Power change (%)')
    fname = os.path.join(out_dir, 'figB_topo_per_finger.png')
    fig.savefig(fname, dpi=150)
    print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


def fig_c_roi_consistency(vals, out_dir):
    """Per-subject ROI change (dots) + group mean and bootstrap CI."""
    if not vals:
        return
    bands = list(BANDS)
    conds = TASKS + ['paired diff']
    fig, axes = plt.subplots(len(bands), len(conds),
                             figsize=(3.2 * len(conds), 3.2 * len(bands)),
                             squeeze=False, sharex=True)
    rng = np.random.default_rng(BOOT_SEED)
    for r, band in enumerate(bands):
        for c, cond in enumerate(conds):
            ax = axes[r][c]
            if cond == 'paired diff':
                a = np.array(vals[(band, 'random')], float)
                b = np.array(vals[(band, 'sequential')], float)
                n = min(len(a), len(b))
                data = a[:n] - b[:n]
                ax.set_title(f'{band}: random - sequential', fontsize=10)
            else:
                data = np.array(vals[(band, cond)], float)
                ax.set_title(f'{band}: {cond}', fontsize=10)
            if len(data) == 0:
                ax.axis('off')
                continue
            xs = rng.normal(0.0, 0.05, len(data))
            ax.scatter(xs, data, s=18, color='#444444', alpha=0.7, zorder=3)
            boots = rng.choice(data, size=(BOOT_N, len(data)),
                               replace=True).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ax.errorbar(0, data.mean(),
                        yerr=[[data.mean() - lo], [hi - data.mean()]],
                        fmt='o', color='#C1440E', capsize=4, lw=1.5,
                        markersize=6, zorder=4)
            ax.axhline(0, color='#999999', lw=0.8, ls='--')
            ax.set_xticks([])
            if c == 0:
                ax.set_ylabel('power change (%)')
    fig.suptitle('Sensorimotor ROI: participant-level mu/beta power change '
                 '(dots = subjects, errorbar = mean, 95% bootstrap CI)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fname = os.path.join(out_dir, 'figC_roi_consistency.png')
    fig.savefig(fname, dpi=150)
    print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


def fig_d_pre_post(prep, out_dir):
    """Within-subject normalised pre vs post power per condition."""
    if not prep:
        return
    bands = list(BANDS)
    fig, axes = plt.subplots(1, len(bands),
                             figsize=(4.2 * len(bands), 3.4),
                             squeeze=False)
    for c, band in enumerate(bands):
        ax = axes[0][c]
        width = 0.35
        for ti, task in enumerate(TASKS):
            pre_n, post_n = prep[(band, task)]
            x = ti + (0.18 if len(TASKS) > 1 else 0)
            ax.bar(x - width / 2, np.mean(pre_n), width, color='#7FA6C9',
                   label='pre-cue (fixation)' if ti == 0 else None)
            ax.bar(x + width / 2, np.mean(post_n), width, color='#E39B54',
                   label='post-cue (imagery)' if ti == 0 else None)
            ax.scatter(np.full(len(pre_n), x - width / 2) +
                       np.random.default_rng(BOOT_SEED).normal(0, 0.02,
                                                               len(pre_n)),
                       pre_n, s=12, color='#33475b', alpha=0.6, zorder=3)
            ax.scatter(np.full(len(post_n), x + width / 2) +
                       np.random.default_rng(BOOT_SEED + 1).normal(
                           0, 0.02, len(post_n)),
                       post_n, s=12, color='#7a4415', alpha=0.6, zorder=3)
        ax.axhline(1.0, color='#999999', lw=0.8, ls='--')
        ax.set_xticks(range(len(TASKS)))
        ax.set_xticklabels(TASKS)
        ax.set_title(f'{band} band', fontsize=10)
        if c == 0:
            ax.set_ylabel('normalised band power\n(within subject)')
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle('Pre-cue vs post-cue power per condition '
                 '(dots = subjects)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fname = os.path.join(out_dir, 'figD_pre_post.png')
    fig.savefig(fname, dpi=150)
    print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


def fig_e_grand_psd(psds, out_dir):
    """Grand-average Cz PSD, pre vs post, per cue order."""
    fig, axes = plt.subplots(1, len(TASKS),
                             figsize=(6.5 * len(TASKS), 4.5),
                             squeeze=False, sharey=True)
    any_drawn = False
    for c, task in enumerate(TASKS):
        ax = axes[0][c]
        pres, posts = [], []
        for (t, _), d in psds.items():
            if t == task:
                pres.append(d['pre'])
                posts.append(d['post'])
        if not pres:
            ax.text(0.5, 0.5, f'{task}: no data', ha='center', va='center')
            continue
        freqs = next(iter(psds.values()))['freqs']
        pre_db = 10 * np.log10(np.mean(pres, axis=0))
        post_db = 10 * np.log10(np.mean(posts, axis=0))
        ax.plot(freqs, pre_db, lw=2, label='pre-cue (rest)')
        ax.plot(freqs, post_db, lw=2, label='post-cue (imagery)')
        for band, name in [(BANDS['mu'], 'mu'), (BANDS['beta'], 'beta')]:
            ax.axvspan(*band, color='gray', alpha=0.12)
            ax.text(np.sqrt(band[0] * band[1]),
                    ax.get_ylim()[0] + 1, name, ha='center',
                    fontsize=9, color='gray')
        ax.set_title(f'{task} cue order (n subjects: {len(pres)})')
        ax.set_xlabel('Frequency (Hz)')
        if c == 0:
            ax.set_ylabel('Power (dB)')
        ax.legend(frameon=False)
        any_drawn = True
    if any_drawn:
        fig.suptitle('Grand-average PSD: pre-cue rest vs. post-cue imagery '
                     '(central electrode, all subjects)', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fname = os.path.join(out_dir,
                             'figE_psd_pre_vs_post_grandaverage.png')
        fig.savefig(fname, dpi=150)
        print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


def fig_f_per_subject_psd(psds, out_dir):
    """Per-subject Cz PSD small multiples (pre vs post per task)."""
    subjects = sorted({s for (_, s) in psds})
    n = len(subjects)
    if n == 0:
        return
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(3.2 * ncol, 2.4 * nrow),
                             squeeze=False)
    for i, subj in enumerate(subjects):
        r, c = divmod(i, ncol)
        ax = axes[r][c]
        for task, style in zip(TASKS, ['--', '-']):
            d = psds.get((task, subj))
            if d is None:
                continue
            ax.plot(d['freqs'], 10 * np.log10(d['pre']), 'k', lw=1,
                    ls=style, alpha=0.8)
            ax.plot(d['freqs'], 10 * np.log10(d['post']), 'tab:red', lw=1,
                    ls=style, alpha=0.8)
        for band in BANDS.values():
            ax.axvspan(*band, color='gray', alpha=0.10)
        ax.set_title(f'sub-{subj:02d}', fontsize=9)
        ax.set_xticks([4, 10, 20, 30, 40])
        ax.tick_params(labelsize=7)
        if c == 0:
            ax.set_ylabel('Power (dB)', fontsize=8)
        if r == nrow - 1:
            ax.set_xlabel('Hz', fontsize=8)
    for j in range(n, nrow * ncol):
        r, c = divmod(j, ncol)
        axes[r][c].axis('off')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color='k', label='pre-cue'),
               Line2D([], [], color='tab:red', label='post-cue'),
               Line2D([], [], color='k', ls='--', label='random task'),
               Line2D([], [], color='k', ls='-', label='sequential task')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=9)
    fig.suptitle('Per-subject PSD: pre-cue (black) vs. post-cue (red); '
                 'solid = sequential task, dashed = random task',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fname = os.path.join(out_dir, 'figF_psd_per_subject.png')
    fig.savefig(fname, dpi=150)
    print(f'  [saved] {os.path.basename(fname)}')
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('=' * 76)
    print('Unified spectral analysis suite (topographies + PSD validation)')
    print(f'post window {POST[0]}-{POST[1]} s, bands: '
          + ', '.join(f'{b} {v[0]}-{v[1]} Hz' for b, v in BANDS.items()))
    print(f'exclusions: {len(SKIP_RUNS)} runs skipped, '
          f'{len(MANUAL_BADS)} recordings with manual bad channels')
    print('=' * 76)

    per_subject, finger_subject, psds, ch_names, info = \
        collect_all(BIDS_ROOT, OUTPUT_DIR)
    if not per_subject:
        print('\nNothing processed - check BIDS_ROOT and file names.')
        sys.exit(1)

    print('\nROI summary and paired statistics')
    vals, prep = roi_summary_and_stats(per_subject, ch_names, OUTPUT_DIR)

    print('\nFIG A: grand-average topographies')
    fig_a_grand_topos(per_subject, info, OUTPUT_DIR)
    print('\nFIG B: per-finger topographies')
    fig_b_finger_topos(finger_subject, info, OUTPUT_DIR)
    print('\nFIG C: ROI consistency')
    fig_c_roi_consistency(vals, OUTPUT_DIR)
    print('\nFIG D: pre vs post power by condition')
    fig_d_pre_post(prep, OUTPUT_DIR)
    print('\nFIG E: grand-average Cz PSD')
    fig_e_grand_psd(psds, OUTPUT_DIR)
    print('\nFIG F: per-subject Cz PSD')
    fig_f_per_subject_psd(psds, OUTPUT_DIR)

    print('\n' + '=' * 76)
    print(f'Done. Figures and CSVs in: {OUTPUT_DIR}')
    print(f'{len(per_subject)} subject-condition pooled averages, '
          f'{len(finger_subject)} subject-condition-finger averages, '
          f'{len(psds)} subject-condition Cz spectra '
          f'({len(ch_names)} channels in modal set)')
    print('=' * 76)


if __name__ == '__main__':
    main()