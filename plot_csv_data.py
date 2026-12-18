"""
plot_csv_data.py

Analysis + plotting helpers for transport-measurement CSV files
(PPMS/MultiVu-style logs).

Design philosophy
------------------
For every measurement type (R(T), I(V), ...) there are two functions:

    1. An "analyze_*" function: pure data wrangling / math. It reads
       the CSV, picks out the relevant columns, and returns a plain
       dict of numpy arrays. It never touches matplotlib.

    2. A "plot_*" function: takes the dict produced by the analyze_*
       function and draws it on a (given or new) matplotlib Axes.
       This is the *only* place that knows about colors, markers,
       labels, fonts, etc.

All purely cosmetic / journal-style choices (fonts, line widths,
tick direction, default colors...) live in `set_paper_style()` and
the small `_default_*_style()` helpers below, so the look of every
figure can be changed from one place without touching any analysis
code.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import re
import glob

import warnings

from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import linregress

# Samples per sweep direction in the rack I(V) files (one temperature = one
# forward + one backward sweep sharing the turnaround point -> 2N-1 rows).
DEFAULT_POINTS_PER_SWEEP = 201

# ---------------------------------------------------------------------------
# LIA channel helpers (phase-corrected dV/dI)
# ---------------------------------------------------------------------------
# Channel strings are of the form "X1", "R2", "Y3", … .  The trailing digit
# is the LIA number and selects the corresponding theta column (theta1, …).
# Defaults used throughout the module when the user does not override them:
#   dI → X1   (LIA 1, X-channel)
#   dV → R2   (LIA 2, R-channel)

def _parse_lia_channel(ch, role="signal"):
    """
    Parse a LIA channel specifier into (column_name, theta_column, lia_number).

    Accepts:
      - str  "X1", "R2", "Y3", "theta2"  (case-insensitive)
      - int  1, 2, 3  → interpreted as legacy integer LIA index
                       (role="dI" → Xn, role="dV" → Rn)

    Returns
    -------
    col : str
        DataFrame column name (e.g. "X1", "R2").
    theta_col : str
        Matching phase column (e.g. "theta1").
    lia : int
        LIA number (1, 2, …).
    """
    if isinstance(ch, (int, np.integer)):
        n = int(ch)
        if n < 1:
            raise ValueError(f"LIA number must be ≥ 1 (got {n})")
        if role == "dI":
            return f"X{n}", f"theta{n}", n
        if role == "dV":
            return f"R{n}", f"theta{n}", n
        return f"R{n}", f"theta{n}", n

    s = str(ch).strip()
    m = re.match(r"(?i)^(X|Y|R|theta)(\d+)$", s)
    if not m:
        raise ValueError(
            f"Invalid LIA channel '{ch}'. Expected e.g. 'X1', 'R2', 'Y3' "
            f"or an integer LIA index."
        )
    prefix = m.group(1).upper() if m.group(1).lower() != "theta" else "theta"
    n = int(m.group(2))
    if prefix == "theta":
        # user passed the phase column itself – treat as R-channel of that LIA
        return f"R{n}", f"theta{n}", n
    col = f"{prefix}{n}"
    return col, f"theta{n}", n


def _phase_corrected_dVdI(dI_V, dV_V, theta_dI_deg, theta_dV_deg, R_sense):
    """
    Phase-corrected differential resistance (MATLAB transcription).

        R1   = dI_V / cos(theta_dI * π/180)
        dVdI = R_sense * dV_V / R1 * sign(cos((theta_dV - theta_dI)*π/180))

    Parameters
    ----------
    dI_V, dV_V : array-like
        Raw LIA voltages (V) for the dI and dV channels.
    theta_dI_deg, theta_dV_deg : array-like
        Phase angles in degrees.
    R_sense : float
        Sense resistor (Ω) converting dI voltage to physical current.

    Returns
    -------
    dVdI : ndarray
        Differential resistance in Ω.  Invalid points are NaN.
    """
    th1 = np.deg2rad(np.asarray(theta_dI_deg, dtype=float))
    th2 = np.deg2rad(np.asarray(theta_dV_deg, dtype=float))
    X1 = np.asarray(dI_V, dtype=float)
    R2 = np.asarray(dV_V, dtype=float)
    R_s = float(R_sense)

    with np.errstate(divide="ignore", invalid="ignore"):
        R1 = X1 / np.cos(th1)
        dVdI = R_s * R2 / R1 * np.sign(np.cos(th2 - th1))

    bad = (~np.isfinite(dVdI)) | (np.abs(R1) < 1e-30)
    return np.where(bad, np.nan, dVdI)


def _parse_dI_T_range_arg(raw):
    """
    Normalise CLI ``--dI-T-range`` into an internal policy.

    Returns
    -------
    None
        Flag omitted → use measured dI at every temperature.
    "none"
        Explicitly no usable dI → dV-only plotting.
    (T_lo, T_hi) : tuple of float
        Trusted window for measured dI; average+MAD outside.
    """
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        tokens = [str(x).strip() for x in raw]
    else:
        tokens = [str(raw).strip()]
    if len(tokens) == 1 and tokens[0].lower() in ("none", "nan", "null"):
        return "none"
    if len(tokens) == 2:
        try:
            lo, hi = float(tokens[0]), float(tokens[1])
        except ValueError as exc:
            raise ValueError(
                "--dI-T-range expects two floats T_LO T_HI, or the token 'none'."
            ) from exc
        if lo > hi:
            lo, hi = hi, lo
        return (lo, hi)
    raise ValueError(
        "--dI-T-range expects two floats T_LO T_HI, or the token 'none' "
        f"(got {tokens!r})."
    )


def _mad_clean_spectrum(y, window=11, mad_thresh=5.0):
    """
    Remove sharp magnitude spikes from a 1-D spectrum via rolling-median MAD.

    Used on the averaged dI spectrum produced by ``--dI-T-range``.  Low-T
    traces often contain dense sourcemeter-step peaks that survive averaging
    and would dominate dV/dI at higher T.  Flagged points are replaced by the
    local median so the overall magnitude of dI is preserved.

    Parameters
    ----------
    y : array-like
        Spectrum values (may contain NaN).
    window : int
        Odd-length rolling window for the local median / MAD (default 11).
    mad_thresh : float
        Points with |y − med| > mad_thresh · scale are treated as peaks
        (default 5.0, consistent with the module's outlier_thresh).
        scale = max(1.4826·MAD, 1e-3·median|y|) so flat baselines with
        rare spikes are still cleaned.

    Returns
    -------
    cleaned : ndarray
        Spectrum with peaks replaced by the local median.
    n_cleaned : int
        Number of points that were replaced.
    """
    y = np.asarray(y, dtype=float).copy()
    n = len(y)
    if n < 3:
        return y, 0

    w = int(window)
    if w < 3:
        w = 3
    if w % 2 == 0:
        w += 1
    half = w // 2

    # Rolling median (NaN-aware) via a simple loop — n is at most a few
    # hundred points for a typical IV sweep, so this is fine.
    med = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = y[lo:hi]
        finite = seg[np.isfinite(seg)]
        if len(finite):
            med[i] = np.median(finite)

    resid = y - med
    finite_resid = resid[np.isfinite(resid)]
    if len(finite_resid) < 3:
        return y, 0

    mad = float(np.median(np.abs(finite_resid)))
    finite_y = y[np.isfinite(y)]
    y_scale = float(np.median(np.abs(finite_y))) if len(finite_y) else 0.0

    # Robust scale: 1.4826 · MAD ≈ σ for Gaussian noise.  Floor at a small
    # fraction of the spectrum magnitude so that a nearly-flat baseline with
    # rare large spikes (MAD ≈ 0) still triggers cleaning.
    scale = max(
        1.4826 * mad if np.isfinite(mad) else 0.0,
        1e-3 * y_scale if np.isfinite(y_scale) else 0.0,
    )
    if scale < 1e-30:
        return y, 0

    peak_mask = np.isfinite(resid) & (np.abs(resid) > mad_thresh * scale)
    n_cleaned = int(np.count_nonzero(peak_mask))
    if n_cleaned:
        y[peak_mask] = med[peak_mask]
    return y, n_cleaned


# ==================================================================
# Style / display helpers
# (the only section that should contain rcParams, default colors,
#  fonts, etc. — analysis functions below must never reference this)
# ==================================================================

def set_paper_style():
    """Apply a consistent, publication-quality matplotlib style.

    Call this once, near the top of your plotting script, before
    creating any figures. Mirrors the look used in `paper_figure.py`
    (serif font, STIX math font, thin frames, inward ticks).
    """
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.bbox": "tight",
    })

def _default_RT_branch_colors():
    """Default branch colors for R(T) plots."""
    return {"cooldown": "tab:blue", "warmup": "tab:red"}

def _fit_color(show_branches, dataset_color):
    """Return an appropriate color for a linear fit overlay line.
 
    When cooldown and warmup branches are drawn with *different*
    colors, the fit line must use a third color so the viewer cannot
    mistake it for either branch.  Black ('k') is chosen as a neutral
    default because it is never a branch color in the default palette.
 
    When only a single color is used for the data (branches not split),
    the fit inherits that same color so the line and its data remain
    visually linked.
 
    Parameters
    ----------
    show_branches : bool
        True when cooldown/warmup are drawn in different colors.
    dataset_color : str
        The color used to draw the scatter data for this dataset.
    """
    return "k" if show_branches else dataset_color

def _scale_fit_for_plot(fit, R_ref):
    """Return a copy of a fit dict whose polynomial is scaled by 1/R_ref.

    Used when overlaying a fit (computed on raw R in Ohm) onto a
    normalised R/R_ref plot. When R_ref == 1 the original dict is
    returned unchanged.
    """
    if R_ref == 1.0:
        return fit
    scaled = dict(fit)
    scaled["poly"] = np.poly1d([fit["slope"] / R_ref, fit["intercept"] / R_ref])
    return scaled

# ==================================================================
# CSV loading — one public entry point, one private loader per
# instrument format.  Adding a new format later means writing a new
# _load_csv_<name> function and adding its key to load_csv's dispatch
# dict; nothing else in the module needs to change.
# ==================================================================

def _load_csv_ppms(csv_path):
    """Load a PPMS / MultiVu-style measurement CSV.

    Rows are sorted by 'Time Stamp (sec)' if that column is present,
    so downstream functions can assume chronological order.
    Column names are returned as-is (PPMS naming conventions).
    """
    df = pd.read_csv(csv_path)
    if "Time Stamp (sec)" in df.columns:
        df = df.sort_values("Time Stamp (sec)").reset_index(drop=True)
    return df

def _load_csv_rack(csv_path, mode="rt", **kwargs):
    """Unified loader for rack data. Modes are cleanly separated."""
    df = pd.read_csv(csv_path)

    if mode == "rt":
        # R(T) mode - needs current scaling
        signal_col = kwargs.get("signal_col")
        current = kwargs.get("current")
        if current is None:
            raise ValueError("R(T) mode requires 'current' (source current in Amperes).")
        V_col = signal_col or f"R{kwargs.get('channel', 2)}"
        if V_col not in df.columns:
            raise ValueError(f"Column '{V_col}' not found for R(T).")
        return pd.DataFrame({
            "Temperature (K)": df["Tsample"].astype(float).values,
            "Bridge 1 Resistivity (Ohm)": df[V_col].astype(float).values / current,
            "Bridge 1 Std. Dev. (Ohm)": 0.0,
        })

    elif mode == "iv":
        # I(V) mode.  Channels may be given as strings ("X1", "R2") or
        # legacy integers (1 → X1 for dI, 2 → R2 for dV).
        ch_dV_raw = kwargs.get("channel_dV", "R2")
        ch_dI_raw = kwargs.get("channel_dI", "X1")
        dV_col, theta_dV_col, _ = _parse_lia_channel(ch_dV_raw, role="dV")
        dI_col, theta_dI_col, _ = _parse_lia_channel(ch_dI_raw, role="dI")

        # Backward-compat: explicit --phase-channel still overrides the
        # theta column associated with the dV channel.
        phase_col = kwargs.get("phase_channel") or theta_dV_col

        def _col_or_nan(name):
            if name in df.columns:
                return df[name].astype(float).values
            return np.full(len(df), np.nan)

        return pd.DataFrame({
            "Current (A)": df["Is"].astype(float).values,
            "Voltage (V)": df["Vdmm"].astype(float).values,
            "dV": _col_or_nan(dV_col),
            "dI": _col_or_nan(dI_col),
            "theta_dV": _col_or_nan(theta_dV_col),
            "theta_dI": _col_or_nan(theta_dI_col),
            "Tsample": df["Tsample"].astype(float).values,
            "phase": _col_or_nan(phase_col),          # kept for diagnostics
            "phase_channel": phase_col,
            "dV_col": dV_col,
            "dI_col": dI_col,
            "theta_dV_col": theta_dV_col,
            "theta_dI_col": theta_dI_col,
        })

    else:
        raise ValueError(f"Unknown mode: {mode}")

_LOADERS = {
    "ppms": _load_csv_ppms,
    "rack": _load_csv_rack,
}

def load_csv(csv_path, source="ppms", current=None, channel=2, signal_col=None):
    """Load a transport-measurement CSV file from any supported instrument."""
    if source not in _LOADERS:
        raise ValueError(f"Unknown source '{source}'.")
    if source == "rack":
        if current is None:
            raise ValueError("source='rack' requires the 'current' parameter.")
        if signal_col is None:
            signal_col = f"R{channel}"
        return _load_csv_rack(csv_path, signal_col=signal_col, current=current)
    return _load_csv_ppms(csv_path)

def parse_hall_mr_comments(comments_path):
    """Parse a Hall/MR measurement comments .txt file.
 
    The comments file is produced alongside the .mat/.csv data and
    records which LIA channel measures the Hall vs. longitudinal voltage,
    the input resistance, AC frequency, sensitivity and time constant.
 
    Parameters
    ----------
    comments_path : str
        Full path to the *_comments.txt file.
 
    Returns
    -------
    dict with keys (where parseable):
        'hall_lia'    : int, LIA number measuring Hall (transverse) voltage
        'mr_lia'      : int, LIA number measuring longitudinal (MR) voltage
        'R_input_Ohm' : float, input resistance (Ω) → I = V_source / R_input
        'freq_Hz'     : float, LIA AC excitation frequency (Hz)
        'sensitivity_V': float, LIA voltage sensitivity (V)
        'time_const_s' : float, LIA time constant (s)
        'raw'         : list[str], every line verbatim (for manual inspection)
 
    Notes
    -----
    The parser uses flexible regex matching; it does not require a fixed
    format.  Lines it cannot parse are silently stored under 'raw'.
    """
    info = {'raw': []}
    if not os.path.isfile(comments_path):
        warnings.warn(
            f"Comments file not found: {comments_path}. "
            "Proceeding without metadata.", UserWarning, stacklevel=2
        )
        return info
 
    with open(comments_path, 'r') as fh:
        for line in fh:
            info['raw'].append(line.rstrip())
 
    for line in info['raw']:
        lo = line.lower()
        # Hall LIA assignment e.g. "LIA1 → Hall" or "Hall: LIA 2"
        m = re.search(r'lia\s*(\d)\s*[\-\→:]+\s*hall', lo)
        if m:
            info['hall_lia'] = int(m.group(1))
        m = re.search(r'hall\s*[\-\→:]+\s*lia\s*(\d)', lo)
        if m:
            info['hall_lia'] = int(m.group(1))
        # MR / longitudinal LIA assignment
        m = re.search(r'lia\s*(\d)\s*[\-\→:]+\s*(mr|long|magneto|xx|rxx)', lo)
        if m:
            info['mr_lia'] = int(m.group(1))
        m = re.search(r'(mr|long|magneto|xx|rxx)\s*[\-\→:]+\s*lia\s*(\d)', lo)
        if m:
            info['mr_lia'] = int(m.group(2))
        # Input resistance
        m = re.search(r'input\s*resist[a-z]*\s*[:\=]\s*([\d\.eE\+\-]+)', lo)
        if m:
            try:
                info['R_input_Ohm'] = float(m.group(1))
            except ValueError:
                pass
        # Frequency
        m = re.search(r'freq[a-z]*\s*[:\=]\s*([\d\.eE\+\-]+)', lo)
        if m:
            try:
                info['freq_Hz'] = float(m.group(1))
            except ValueError:
                pass
 
    return info

def _remove_channel_spikes(df, sigma_thresh=5.0, min_channels=3):
    """Detect and remove isolated spikes common to multiple lock-in channels.

    A "circuit spike" appears as a single-point outlier that is anomalously
    far from its two immediate neighbours compared with the typical step size,
    AND this anomaly is consistent across at least `min_channels` of the R,
    X, and theta columns. Detected spike values are replaced by linear
    interpolation from the neighbouring points.

    Detection metric for channel array x at index i:
        spike_score[i] = |x[i] − (x[i−1] + x[i+1])/2| / median(|Δx|)

    Cross-channel consistency ensures instrument noise in one channel is not
    mistaken for a real spike; genuine circuit artefacts affect every channel
    simultaneously at the same field value.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw rack CSV (from pd.read_csv), before column extraction.
    sigma_thresh : float
        spike_score threshold (default 5). Lower → more aggressive removal.
    min_channels : int
        Minimum number of channels that must flag the same index for it to
        be classified as a spike (default 3).

    Returns
    -------
    pandas.DataFrame
        Cleaned copy of df with spike indices linearly interpolated.
    """
    df = df.copy()
    n = len(df)
    if n < 3:
        return df

    probe_cols = [c for c in
                  ['X1', 'R1', 'theta1', 'X2', 'R2', 'theta2',
                   'X3', 'R3', 'theta3']
                  if c in df.columns]
    if not probe_cols:
        return df

    spike_votes = np.zeros(n, dtype=int)

    for col in probe_cols:
        x = df[col].to_numpy(dtype=float)
        if np.all(np.isnan(x)) or np.all(x == x[0]):
            continue                        # constant / all-NaN: skip

        # Expected value at each interior point = midpoint of its neighbours
        mid = np.empty(n)
        mid[:] = np.nan
        mid[1:-1] = (x[:-2] + x[2:]) / 2.0

        deviation = np.abs(x - mid)
        deviation[0] = 0.0                 # endpoints cannot be assessed
        deviation[-1] = 0.0

        # Robust scale: median of |first differences| (ignores NaN)
        diffs = np.abs(np.diff(x[np.isfinite(x)]))
        if len(diffs) == 0:
            continue
        scale = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.0
        if scale < 1e-30:
            continue

        spike_votes += (deviation / scale > sigma_thresh).astype(int)

    spike_idx = np.where(spike_votes >= min_channels)[0]
    # Exclude endpoints (cannot interpolate them)
    spike_idx = spike_idx[(spike_idx > 0) & (spike_idx < n - 1)]

    if len(spike_idx) > 0:
        H_col = 'Hsample' if 'Hsample' in df.columns else None
        H_vals = (df[H_col].to_numpy()[spike_idx] if H_col else spike_idx)
        print(f"  [spikes] {len(spike_idx)} spike(s) detected and removed "
              f"at H ≈ {H_vals.tolist()} "
              f"({'Oe' if H_col else 'index'})")
        # Interpolate ALL columns at spike positions (not just probe channels)
        for col in df.columns:
            x = df[col].to_numpy(dtype=float).copy()
            for idx in spike_idx:
                x[idx] = (x[idx - 1] + x[idx + 1]) / 2.0
            df[col] = x

    return df
 
def load_hall_mr_csv(csv_path, hall_n, mr_n, hall_col='R', mr_col='R'):
    """Load one Hall/MR field-sweep CSV file from the custom rack.
 
    Each file contains one complete sweep direction
    (−Hmax→+Hmax  or  +Hmax→−Hmax).  Forward and backward sweeps are
    stored in separate files; use two calls and pass both results to
    ``analyze_hall_mr``.
 
    Parameters
    ----------
    csv_path : str
    hall_n : int
        LIA channel number (1–3) measuring the Hall (transverse) voltage.
    mr_n : int
        LIA channel number measuring the longitudinal (MR) voltage.
    hall_col : {'X', 'R'}
        Voltage channel: 'R' → magnitude (default, correct for this setup);
        'X' → in-phase component.
    mr_col : {'X', 'R'}
 
    Returns
    -------
    dict
        'H_Oe'         : ndarray, field in Oe (chronological)
        'Vy_V'         : ndarray, Hall voltage (V)
        'Vx_V'         : ndarray, longitudinal voltage (V)
        'theta_H_deg'  : ndarray, Hall LIA phase (degrees)
        'theta_MR_deg' : ndarray, MR LIA phase (degrees)
        'T_K'          : ndarray, sample temperature (K)
        'sweep_dir'    : 'forward' or 'backward'
        'H_max_Oe'     : float, maximum |H| recorded
        'n_pts'        : int
        'hall_col_name', 'mr_col_name', 'csv_path'
    """
    df = pd.read_csv(csv_path)
    df = _remove_channel_spikes(df)
 
    hall_col_name = f"{hall_col}{hall_n}"
    mr_col_name   = f"{mr_col}{mr_n}"
    ph_hall_name  = f"theta{hall_n}"
    ph_mr_name    = f"theta{mr_n}"
 
    for col in (hall_col_name, mr_col_name, 'Tsample', 'Hsample'):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {csv_path}. "
                f"Available columns: {df.columns.tolist()}"
            )
 
    H  = df['Hsample'].to_numpy(dtype=float)
    Vy = df[hall_col_name].to_numpy(dtype=float)
    Vx = df[mr_col_name].to_numpy(dtype=float)
    T  = df['Tsample'].to_numpy(dtype=float)
    th_H  = (df[ph_hall_name].to_numpy(dtype=float)
             if ph_hall_name in df.columns else np.full(len(H), np.nan))
    th_MR = (df[ph_mr_name].to_numpy(dtype=float)
             if ph_mr_name in df.columns else np.full(len(H), np.nan))
 
    sweep_dir = 'forward' if np.nanmean(np.diff(H)) > 0 else 'backward'
 
    return {
        'H_Oe':          H,
        'Vy_V':          Vy,
        'Vx_V':          Vx,
        'theta_H_deg':   th_H,
        'theta_MR_deg':  th_MR,
        'T_K':           T,
        'sweep_dir':     sweep_dir,
        'H_max_Oe':      float(np.nanmax(np.abs(H))),
        'n_pts':         len(H),
        'hall_col_name': hall_col_name,
        'mr_col_name':   mr_col_name,
        'csv_path':      csv_path,
    }

# ==========================================================================
# 1. PHYSICAL CONSTANTS — Hall / MR
#    Add this block after the existing _LOADERS dict definition.
# ==========================================================================
 
_HALL_e        = 1.602176634e-19   # C
_HALL_mu_B     = 9.2740100783e-24  # J/T (Bohr magneton)
_HALL_Oe_to_T  = 1e-4              # 1 Oe = 1e-4 T (free-space convention)
_HALL_A3_to_m3 = 1e-30             # Å³ → m³
_HALL_Ohm_m_to_uOhm_cm = 1e8      # Ω·m → µΩ·cm (standard cuprate unit)
 
# Default V_cell/Z for Bi-2201 (Bi₂Sr₂CuO₆₊δ), tetragonal subcell Z=2
# a ≈ 3.79 Å, c ≈ 24.6 Å → V ≈ 353 Å³, V/Z ≈ 177 Å³/Cu
# Ref: Nat. Commun. 2025, arXiv:2411.06603; pull lattice params from your
# crystal's own characterisation for better precision (±25–30% otherwise).
_BI2201_VCELL_PER_Z_A3 = 177.5    # Å³ per Cu

# ==================================================================
# R(T): resistance vs. temperature
# ==================================================================

def _RT_columns(bridge):
    """Column names used by the instrument for a given bridge number.

    Bridge 1 was acquired with area = 1, so its 'Resistivity' column
    is already a resistance in Ohm. Other bridges (if ever used) are
    logged in Ohm-m and would need an actual area/length to convert
    to a resistance.
    """
    if bridge == 1:
        return ("Bridge 1 Resistivity (Ohm)", "Bridge 1 Std. Dev. (Ohm)")
    return (f"Bridge {bridge} Resistivity (Ohm-m)",
            f"Bridge {bridge} Std. Dev. (Ohm-m)")

def analyze_RT(data_source, bridge=1, area_correction=1.0,
                split_branches=True, dropna=True, skip_points=0,
                source="ppms", current=None, channel=2, signal_col=None):
    """Extract R(T) data from a transport CSV file.

    Parameters
    ----------
    data_source : str or pandas.DataFrame
        Path to the .csv file, or an already-loaded DataFrame
        (e.g. from `load_csv`) if you want to reuse it for several
        analyses without re-reading the file.
    bridge : int
        Which bridge channel to use (1-4). Only bridge 1 is currently
        wired up to area = 1 in the acquisition software; see
        `_RT_columns`.
    area_correction : float
        Multiplicative factor applied to the raw column value, in
        case you ever need to rescale a resistivity into a
        resistance (R = rho * area_correction). Defaults to 1.0,
        i.e. no correction, which is correct for bridge 1.
    split_branches : bool
        If True, the sweep is split into a 'cooldown' and a 'warmup'
        branch using robust local-slope detection (see
        ``_label_RT_branches``).  Handles both cold→warm→cold and
        warm→cold→warm cycles.  Set to False for unidirectional sweeps.
    dropna : bool
        Drop rows where resistance or temperature is missing
        (e.g. bridges that were not actually connected/measured).
    skip_points : int
        Number of points to discard from the *start* of the
        chronological run before any other processing. Use this to
        drop the initial excitation-current calibration points
        (taken while searching for a good SNR, all at the starting
        temperature) so they don't show up as a cluster of noisy
        points in the plot. Inspect 'Bridge N Excitation (uA)' in the
        raw file to figure out how many points that calibration took.

    Returns
    -------
    dict with keys:
        'T'      : ndarray, temperature (K)
        'R'      : ndarray, resistance (Ohm)
        'dR'     : ndarray, standard deviation of R (Ohm)
        'branch' : ndarray of str, 'cooldown'/'warmup' for each point
                   (only present if split_branches=True)
        'bridge' : int, the bridge number used
    """
    df = (data_source if isinstance(data_source, pd.DataFrame)
        else load_csv(data_source, source=source,
                    current=current, channel=channel, signal_col=signal_col))

    res_col, err_col = _RT_columns(bridge)

    cols = ["Temperature (K)", res_col, err_col]
    sub = df[cols].copy()
    if skip_points:
        sub = sub.iloc[skip_points:].reset_index(drop=True)
    if dropna:
        sub = sub.dropna(subset=[res_col]).reset_index(drop=True)

    # Reference point for normalization: prefer a high-T point (normal state)
    # Fall back to first point if no high-T data is available
    T = sub["Temperature (K)"].to_numpy(dtype=float)
    R = sub[res_col].to_numpy(dtype=float) * area_correction
    dR = sub[err_col].to_numpy(dtype=float) * area_correction

    if len(T) > 0:
        # Try to find a reference near the highest temperature (normal state)
        T_max = float(np.max(T))
        T_ref_candidate = int(round(T_max))
        mask_ref = np.abs(T - T_ref_candidate) <= 2.0  # wider window for sparse data
        if np.any(mask_ref):
            R_ref = float(np.mean(R[mask_ref]))
            T_ref = T_ref_candidate
        else:
            # Fallback to first point
            T_ref = int(round(float(T[0])))
            mask_ref = np.abs(T - T_ref) <= 1.0
            R_ref = float(np.mean(R[mask_ref])) if np.any(mask_ref) else float(R[0])
    else:
        T_ref = 0
        R_ref = 1.0
    R_norm  = R  / R_ref
    dR_norm = dR / R_ref

    result = {
        "T": T, "R": R, "dR": dR,
        "T_ref": T_ref, "R_ref": R_ref,
        "R_norm": R_norm, "dR_norm": dR_norm,
        "bridge": bridge,
        "source": source,
        "signal_col": signal_col,
    }

    if split_branches and len(T) > 0:
        result["branch"] = _label_RT_branches(T)

    return result


def _label_RT_branches(T, min_run=8, tol_frac=0.15):
    """
    Label each sample as 'cooldown' (T decreasing) or 'warmup' (T increasing).

    Works for both cold→warm→cold (e.g. 2 K → 300 K → 2 K) and
    warm→cold→warm (e.g. 300 K → 2 K → 300 K) cycles.

    Strategy
    --------
    1. Build a robust local slope sign with plateau tolerance and a
       rolling majority vote (``min_run``) so sensor noise / hold
       plateaus do not create spurious flips.
    2. Locate the primary *turnaround* index: the sample where the
       smoothed direction changes and stays changed for at least
       ``min_run`` consecutive steps.  That index splits the series
       into two contiguous branches.
    3. If no clear turnaround is found the whole series is labelled
       with the dominant direction (single branch).

    Parameters
    ----------
    T : array-like
        Temperature time series (chronological).
    min_run : int
        Minimum consecutive points that must share a sign of dT before a
        direction change is accepted (default 8).
    tol_frac : float
        Plateaus with |dT| smaller than ``tol_frac * median(|dT|)`` inherit
        the current branch instead of flipping (default 0.15).

    Returns
    -------
    branch : ndarray of str
        'cooldown' or 'warmup' for every sample.
    """
    T = np.asarray(T, dtype=float)
    n = len(T)
    branch = np.full(n, "warmup", dtype=object)
    if n < 3:
        return branch

    dT = np.diff(T)
    abs_dT = np.abs(dT)
    finite = abs_dT[np.isfinite(abs_dT) & (abs_dT > 0)]
    med = float(np.median(finite)) if len(finite) else 0.0
    tol = tol_frac * med if med > 0 else 0.0

    # Sign of each step: +1 warming, -1 cooling, 0 plateau
    signs = np.zeros(n - 1, dtype=int)
    signs[dT > tol] = 1
    signs[dT < -tol] = -1

    # Propagate plateaus from nearest non-zero neighbour (forward then back)
    last = 0
    for i in range(len(signs)):
        if signs[i] != 0:
            last = signs[i]
        elif last != 0:
            signs[i] = last
    last = 0
    for i in range(len(signs) - 1, -1, -1):
        if signs[i] != 0:
            last = signs[i]
        elif last != 0:
            signs[i] = last

    # Smooth direction with a majority vote over min_run samples
    win = max(3, int(min_run))
    half = win // 2
    smooth = signs.copy()
    for i in range(len(signs)):
        lo = max(0, i - half)
        hi = min(len(signs), i + half + 1)
        seg = signs[lo:hi]
        nz = seg[seg != 0]
        if len(nz):
            smooth[i] = 1 if np.sum(nz) > 0 else (-1 if np.sum(nz) < 0 else smooth[i])

    # Find the primary turnaround: first index where the smoothed sign
    # flips and the new sign persists for >= min_run consecutive steps.
    # Prefer the flip closest to the global extremum of T (typical
    # cool-down/warm-up apex), falling back to the first sustained flip.
    turnaround = None
    candidates = []
    i = 0
    while i < len(smooth) - 1:
        if smooth[i] != 0 and smooth[i + 1] != 0 and smooth[i] != smooth[i + 1]:
            new_sign = smooth[i + 1]
            run = 1
            j = i + 1
            while j < len(smooth) and smooth[j] == new_sign:
                run += 1
                j += 1
            if run >= win:
                # point index after the last step of the old direction
                candidates.append(i + 1)
            i = j
        else:
            i += 1

    if candidates:
        # Prefer turnaround nearest the global T max or min (apex of loop)
        T_ext_idx = int(np.nanargmax(T) if (np.nanmax(T) - T[0]) > (T[0] - np.nanmin(T))
                        else np.nanargmin(T))
        turnaround = min(candidates, key=lambda c: abs(c - T_ext_idx))

    if turnaround is not None and 0 < turnaround < n:
        # Two contiguous branches split at the turnaround index
        s0 = smooth[max(0, turnaround - 1)]
        if s0 == 0:
            s0 = smooth[0] if smooth[0] != 0 else 1
        s1 = -s0
        branch[:turnaround] = "warmup" if s0 >= 0 else "cooldown"
        branch[turnaround:] = "warmup" if s1 >= 0 else "cooldown"
    else:
        # Single dominant direction
        for i in range(n - 1):
            branch[i] = "warmup" if smooth[i] >= 0 else "cooldown"
        branch[-1] = branch[-2] if n > 1 else "warmup"

    return branch

def _draw_RT(ax, T, R, dR, show_errorbars, color, marker, markersize,
             label, plot_points_line=False, **kwargs):
    """Low-level draw step shared by both branches/no-branches cases."""
    base_ms = markersize if markersize is not None else plt.rcParams["lines.markersize"]
    if plot_points_line:
        ms = 0.7 * float(base_ms)
        fmt = "o-"
        lw = kwargs.pop("lw", 0.8)
        if show_errorbars:
            ax.errorbar(T, R, yerr=dR, fmt=fmt, color=color, ms=ms, lw=lw,
                        label=label, **kwargs)
        else:
            ax.plot(T, R, fmt, color=color, ms=ms, lw=lw, label=label, **kwargs)
    else:
        ms = base_ms
        if show_errorbars:
            ax.errorbar(T, R, yerr=dR, fmt=marker, color=color, ms=ms,
                        label=label, **kwargs)
        else:
            ax.plot(T, R, marker, color=color, ms=ms, label=label, **kwargs)

def plot_RT(data, ax=None, show_errorbars=False, show_branches=False,
            normalized=False, color="k", branch_colors=None, marker="o",
            markersize=None, label=None, xlabel=r"Temperature (K)",
            ylabel=None, legend=None, plot_points_line=False, **kwargs):
    """Plot R(T) data produced by `analyze_RT`.

    Parameters
    ----------
    data : dict
        Output of `analyze_RT`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new figure/axes is created if omitted.
    show_errorbars : bool
        Draw error bars from `data['dR']` if True, otherwise a plain
        marker/line plot.
    show_branches : bool
        If True (and `data` contains branch info), the cooldown and
        warmup branches are drawn separately with different colors,
        which is useful to check for thermal hysteresis. If False,
        all points are drawn together in one color, in their
        original chronological order (so the cooldown->warmup loop
        is still traced correctly if you connect the markers).
    normalized : bool
        If True, plot R/R(T_ref) instead of R, where T_ref is the
        initial measurement temperature rounded to the nearest integer
        (stored in data['T_ref'] by analyze_RT). The y-axis label is
        updated automatically to show the reference temperature.
    color : str
        Color used when show_branches=False.
    branch_colors : dict, optional
        {'cooldown': color, 'warmup': color}, used when
        show_branches=True. Defaults to `_default_RT_branch_colors()`.
    marker : str
        Marker/format string passed to errorbar/plot.
    markersize : float, optional
        Overrides rcParams['lines.markersize'] if given.
    label : str, optional
        Legend label (or label prefix when show_branches=True).
    xlabel, ylabel : str
        Axis labels (override if you want different units/wording).
    legend : bool, optional
        Whether to draw a legend. Defaults to True if a label was
        given, False otherwise.
    **kwargs :
        Passed through to ax.errorbar / ax.plot for extra
        customization (e.g. linestyle, alpha, zorder...).

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots()

    # Select which arrays to draw based on normalization flag
    R_key  = "R_norm"  if normalized else "R"
    dR_key = "dR_norm" if normalized else "dR"

    if ylabel is None:
        if normalized:
            T_ref = data.get("T_ref", "?")
            ylabel = rf"$R/R({T_ref}\,\mathrm{{K}})$"
        else:
            ylabel = r"Resistance ($\Omega$)"

    if show_branches and "branch" in data:
        colors = branch_colors or _default_RT_branch_colors()
        for branch_name in ("cooldown", "warmup"):
            mask = data["branch"] == branch_name
            if not np.any(mask):
                continue
            lbl = f"{label} ({branch_name})" if label else branch_name.capitalize()
            _draw_RT(ax, data["T"][mask], data[R_key][mask], data[dR_key][mask],
                      show_errorbars, colors[branch_name], marker, markersize,
                      lbl, plot_points_line=plot_points_line, **kwargs)
    else:
        _draw_RT(ax, data["T"], data[R_key], data[dR_key], show_errorbars,
                  color, marker, markersize, label,
                  plot_points_line=plot_points_line, **kwargs)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    draw_legend = legend if legend is not None else bool(label) or show_branches
    if draw_legend:
        ax.legend(loc="upper right")

    if created_fig:
        fig.tight_layout()

    return ax

# ==================================================================
# I(V) and dV/dI: Loading and Plotting
# ==================================================================


def _label_iv_branches(I, window=3, points_per_sweep=None):
    """Label each point as forward or backward.

    Preferred mode (``points_per_sweep`` set, e.g. 201):
        First ``points_per_sweep`` samples → "forward";
        the remainder → "backward".  This matches fixed-length
        instrument sweeps and avoids ΔI mis-labelling.

    Fallback (``points_per_sweep`` is None or ≤ 0):
        Local sign of smoothed ΔI (3-point window by default):
        ΔI ≥ 0 → "forward", ΔI < 0 → "backward".

    Returns
    -------
    branch : ndarray of str
    is_bf : bool
    """
    I = np.asarray(I, dtype=float)
    n = len(I)
    branch = np.full(n, "forward", dtype=object)
    if n < 2:
        return branch, False

    n_fwd = int(points_per_sweep) if points_per_sweep is not None else 0
    if n_fwd > 0:
        # Fixed-length with shared turnaround: F=[0,N), B starts at N-1.
        # In a single flat array we cannot duplicate the shared sample, so
        # index N-1 stays labelled forward and [N, end) is backward.
        # (segment_multi_t_iv duplicates the shared row into both branches.)
        if n_fwd >= n:
            branch[:] = "forward"
            return branch, False
        branch[:n_fwd] = "forward"
        branch[n_fwd:] = "backward"
        d_mean = float(np.nanmean(np.diff(I[:n_fwd]))) if n_fwd > 1 else 0.0
        if d_mean < 0:
            warnings.warn(
                "First points_per_sweep block has mean ΔI < 0 (current decreasing). "
                "Labels still follow file order (first=forward, rest=backward).",
                UserWarning, stacklevel=2,
            )
        return branch, True

    # --- legacy: sign of smoothed ΔI ---
    dI = np.diff(I)
    w = int(window) if window is not None else 3
    if w < 1:
        w = 1
    if w % 2 == 0:
        w += 1

    if w == 1 or len(dI) < w:
        slope = dI
    else:
        kernel = np.ones(w, dtype=float) / w
        slope = np.convolve(dI, kernel, mode='same')

    labels_steps = np.where(slope >= 0, "forward", "backward")
    branch[0] = labels_steps[0]
    branch[1:] = labels_steps

    is_bf = bool(np.any(branch == "forward") and np.any(branch == "backward"))
    return branch, is_bf


def analyze_IV_dVdI(data_source, channel_dV="R2", channel_dI="X1", source="rack",
                    current=None, phase_channel=None, di_sense_R=1e3,
                    points_per_sweep=DEFAULT_POINTS_PER_SWEEP):
    """Extract I(V) and phase-corrected dV/dI data from a rack CSV.

    The lock-in dI channel is recorded as a *voltage* (V) across a sense
    resistor ``di_sense_R`` (default 1 kΩ).  Physical AC current is
    recovered after phase correction:

        R1   = dI_V / cos(θ_dI)
        dVdI = R_sense · dV_V / R1 · sign(cos(θ_dV − θ_dI))

    ``channel_dV`` / ``channel_dI`` accept strings such as ``"R2"``,
    ``"X1"`` (preferred) or legacy integer LIA indices.

    Returns a dict with:
        'I', 'V', 'dV', 'dI' (physical A, phase-corrected), 'dI_V' (raw LIA V),
        'dVdI' (Ohm), 'T', 'branch', 'is_bf', 'phase', 'phase_channel',
        'theta_dI', 'theta_dV', 'di_sense_R', 'channel_dV', 'channel_dI'
    """
    df = _load_csv_rack(
        data_source, mode="iv",
        channel_dV=channel_dV, channel_dI=channel_dI,
        phase_channel=phase_channel,
    )

    I = df["Current (A)"].to_numpy(dtype=float)
    V = df["Voltage (V)"].to_numpy(dtype=float)
    dV = df["dV"].to_numpy(dtype=float)
    dI_V = df["dI"].to_numpy(dtype=float)          # raw LIA voltage (V)
    T = df["Tsample"].to_numpy(dtype=float)
    theta_dI = df["theta_dI"].to_numpy(dtype=float)
    theta_dV = df["theta_dV"].to_numpy(dtype=float)
    phase = df["phase"].to_numpy(dtype=float) if "phase" in df.columns else theta_dV

    R_s = float(di_sense_R) if di_sense_R is not None else 1e3
    if R_s <= 0:
        raise ValueError(f"di_sense_R must be > 0 (got {R_s})")

    # Phase-corrected dV/dI (Ω) and effective physical dI (A)
    dVdI = _phase_corrected_dVdI(dI_V, dV, theta_dI, theta_dV, R_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Effective AC current consistent with the phase-corrected ratio
        dI = np.where(np.abs(dVdI) > 1e-30, dV / dVdI, np.nan)

    # Forward / backward from local sign of ΔI (smoothed)
    branch, is_bf = _label_iv_branches(
        I, window=3, points_per_sweep=points_per_sweep,
    )

    dV_col = df["dV_col"].iloc[0] if "dV_col" in df.columns else str(channel_dV)
    dI_col = df["dI_col"].iloc[0] if "dI_col" in df.columns else str(channel_dI)

    return {
        "I": I,
        "V": V,
        "dV": dV,
        "dI": dI,              # effective physical current (A)
        "dI_V": dI_V,          # raw LIA voltage (V)
        "dVdI": dVdI,          # Ohm (phase-corrected)
        "T": T,
        "phase": phase,
        "phase_channel": df["phase_channel"].iloc[0] if "phase_channel" in df.columns else phase_channel,
        "theta_dI": theta_dI,
        "theta_dV": theta_dV,
        "di_sense_R": R_s,
        "channel_dV": dV_col,
        "channel_dI": dI_col,
        "branch": branch,
        "source": source,
        "is_bf": is_bf,
    }

def load_multi_iv_files(pattern_or_list, channel_dV="R2", channel_dI="X1"):
    if isinstance(pattern_or_list, str):
        expanded = os.path.expanduser(pattern_or_list)
        files = glob.glob(expanded)
    else:
        files = pattern_or_list if isinstance(pattern_or_list, list) else [pattern_or_list]
    
    files = [f for f in files if f.endswith('.csv')]
    
    datasets = []
    for f in sorted(files):
        match = re.search(r'_(\d+\.?\d*)K_', f)
        T = float(match.group(1)) if match else None
        data = analyze_IV_dVdI(f, channel_dV=channel_dV, channel_dI=channel_dI)
        data['T_mean'] = T or np.mean(data['T'])
        data['filename'] = f
        datasets.append(data)

    if datasets:
        bf_statuses = [d.get('is_bf', False) for d in datasets]
        if not all(x == bf_statuses[0] for x in bf_statuses):
            raise ValueError("All files must be either Forward-only or BF measurements. Mixed types detected.")
        print(f"Loaded {len(datasets)} files. BF mode: {bf_statuses[0]}")
    
    return datasets

_IC_LINE_SPECS = [
    ("Ic+_f_mA", +1, "k",       "-",  r"$I_c^+$ F"),
    ("Ic-_f_mA", -1, "k",       "--", r"$I_c^-$ F"),
    ("Ic+_b_mA", +1, "tab:red", "-",  r"$I_c^+$ B"),
    ("Ic-_b_mA", -1, "tab:red", "--", r"$I_c^-$ B"),
]
_IC_EFF_SPECS = [
    ("Ic_eff+_f_mA", "orange",   r"$I_{c,\mathrm{eff}}$"),
    ("Ir_eff+_b_mA", "darkblue", r"$I_{r,\mathrm{eff}}$"),
]


def _draw_rn_shading(axes, ic_params, plot_type="iv", data_T=None):
    """Shade the high-bias |I| window used for the R_N linear fit.

    Window: |I| > rn_criterion · max|I|  (stored as rn_I_lo_A in ic_params).
    Drawn only on iv / dvdI axes, and **only** when this temperature is the
    one used to define Rn (``T ≈ Rn_from_T_K``).  That avoids grey bands on
    every single-T diagnostic when Rn was taken from a reference segment
    near Tc−2.
    """
    if not ic_params or plot_type not in ("iv", "dvdI"):
        return
    # Gate on Rn reference temperature
    rn_from = ic_params.get("Rn_from_T_K", np.nan)
    if rn_from is not None and np.isfinite(rn_from) and data_T is not None and np.isfinite(data_T):
        if abs(float(data_T) - float(rn_from)) > 0.05:  # ~50 mK tolerance
            return
    elif rn_from is not None and np.isfinite(rn_from) and data_T is None:
        # Caller did not pass T → be conservative: only shade if T_K matches
        t_k = ic_params.get("T_K", np.nan)
        if np.isfinite(t_k) and abs(float(t_k) - float(rn_from)) > 0.05:
            return
    I_lo = ic_params.get("rn_I_lo_A", np.nan)
    if I_lo is None or not np.isfinite(I_lo) or I_lo <= 0:
        return
    I_max = ic_params.get("I_max_A", np.nan)
    x_lo = abs(float(I_lo)) * 1e3  # A → mA
    x_hi = (abs(float(I_max)) * 1e3 if np.isfinite(I_max) and I_max > 0 else 1e6)
    for ax in axes:
        ylim = ax.get_ylim()
        ax.axvspan(-x_hi, -x_lo, color="0.85", alpha=0.35, zorder=0,
                   label=r"$R_n$ window" if ax is axes[0] else None)
        ax.axvspan(+x_lo, +x_hi, color="0.85", alpha=0.35, zorder=0)
        ax.set_ylim(ylim)


def _draw_ic_lines(axes, ic_params, show_ic_lines=False, show_ic_eff=False):
    """Draw Ic+/- (F/B) and effective Ic / Ir vertical lines on every axis in `axes`.

    Shared by the merged and the split-sweep I(V) plots.  Duplicate lines
    (same position/style) are labelled only once for the legend.
    """
    if not ic_params:
        return
    if show_ic_lines:
        drawn = set()
        for key, sign, c, ls, lbl in _IC_LINE_SPECS:
            val = ic_params.get(key, np.nan)
            if val is None or not np.isfinite(val):
                continue
            x = sign * abs(float(val))
            tag = (round(x, 6), ls, c)
            for ax in axes:
                ax.axvline(x, color=c, ls=ls, lw=1.0, alpha=0.85,
                           label=(lbl if tag not in drawn else None))
            drawn.add(tag)
    if show_ic_eff:
        for key, c, lbl in _IC_EFF_SPECS:
            val = ic_params.get(key, np.nan)
            if val is None or not np.isfinite(val):
                continue
            for ax in axes:
                ax.axvline(+abs(float(val)), color=c, ls=":", lw=1.4,
                           alpha=0.95, label=lbl)


def plot_IV_dVdI(data, ax=None, plot_type="iv", show_branches=True, color="k",
                 marker="o", markersize=None, label=None, figsize=None,
                 ic_params=None, show_ic_eff=False, show_ic_lines=False,
                 plot_points_line=False, **kwargs):
    """Plot I(V) related quantities with paper style and figsize support.

    Forward sweep is always black; backward is tab:red when branches are shown.
    If ``show_ic_eff`` and ``ic_params`` contain effective values, draw
    orange (Ic_eff) and dark-blue (Ir_eff) vertical lines.
    """
    set_paper_style()

    created_fig = ax is None
    if created_fig:
        if figsize is None:
            figsize = (12.0, 8.5)
        fig, ax = plt.subplots(figsize=(figsize[0]/2.54, figsize[1]/2.54))

    I_ma = np.asarray(data["I"], dtype=float) * 1e3
    V_mv = np.asarray(data["V"], dtype=float) * 1e3
    dV_uv = np.asarray(data["dV"], dtype=float) * 1e6
    dI_A = np.asarray(data["dI"], dtype=float)

    if plot_type == "iv":
        x, y = I_ma, V_mv
        xlabel = "Current (mA)"
        ylabel = "Voltage (mV)"
    elif plot_type == "dvdI":
        if data.get("dV_only"):
            # No usable dI → plot LIA dV instead of dV/dI
            x, y = I_ma, dV_uv
            xlabel = "Current (mA)"
            ylabel = r"dV ($\mu$V)  [dV-only]"
        else:
            x, y = I_ma, np.asarray(data["dVdI"], dtype=float)  # Ohm
            xlabel = "Current (mA)"
            ylabel = r"dV/dI ($\Omega$)"
    elif plot_type == "dv":
        x, y = I_ma, dV_uv
        xlabel = "Current (mA)"
        ylabel = r"dV ($\mu$V)"
    elif plot_type == "di":
        x, y = I_ma, dI_A
        xlabel = "Current (mA)"
        ylabel = "dI (A)"
    elif plot_type == "t":
        x, y = I_ma, np.asarray(data["T"], dtype=float)
        xlabel = "Current (mA)"
        ylabel = "Temperature (K)"
    elif plot_type == "phase":
        x, y = I_ma, np.asarray(data.get("phase", np.full_like(I_ma, np.nan)), dtype=float)
        xlabel = "Current (mA)"
        ylabel = r"Phase ($\theta$) (deg)"
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")

    # Uni-directional IV loops (no --IV-BF): the first sample of each
    # segment is an artefact of the rack jumping from +I_max of the
    # previous loop to -I_max of the next.  Drop it for IV / dV / dI /
    # dV/dI diagnostic plots so the real transition is visible.
    n_pts = len(x)
    keep = np.ones(n_pts, dtype=bool)
    if (
        not data.get("is_bf", False)
        and plot_type in ("iv", "dvdI", "dv", "di")
        and n_pts > 1
    ):
        keep[0] = False
    x = x[keep]
    y = y[keep]

    # Forward = black, backward = red (merged plot)
    base_ms = markersize if markersize is not None else 3
    if plot_points_line:
        ms = 0.7 * float(base_ms)
        fmt = "o-"
        lw = kwargs.pop("lw", 0.8)
    else:
        ms = base_ms
        fmt = marker
        lw = kwargs.pop("lw", None)

    def _plt(xx, yy, c, lbl):
        kw = dict(kwargs)
        if lw is not None:
            kw["lw"] = lw
        ax.plot(xx, yy, fmt, color=c, ms=ms, label=lbl, **kw)

    if show_branches and "branch" in data:
        colors = {"forward": "k", "backward": "tab:red"}
        branch_arr = np.asarray(data["branch"])[keep]
        for b_name in ["forward", "backward"]:
            mask = branch_arr == b_name
            if not np.any(mask):
                continue
            _plt(x[mask], y[mask], colors[b_name], b_name.capitalize())
    else:
        _plt(x, y, color, label)

    if ic_params is not None and plot_type in ("iv", "dvdI", "phase"):
        _t = None
        if data is not None:
            _t = data.get("T_mean", data.get("T_setpoint", np.nan))
            if isinstance(_t, np.ndarray):
                _t = float(np.nanmean(_t)) if np.any(np.isfinite(_t)) else np.nan
            try:
                _t = float(_t)
            except (TypeError, ValueError):
                _t = np.nan
        _draw_rn_shading([ax], ic_params, plot_type=plot_type, data_T=_t)
        _draw_ic_lines([ax], ic_params, show_ic_lines, show_ic_eff)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction='in', top=True, right=True, labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    if label or show_branches or show_ic_eff or show_ic_lines:
        ax.legend(
            frameon=False, fontsize=8,
            loc="center left", bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
        )
    if created_fig:
        fig.tight_layout()
    return ax


def plot_IV_split_sweeps(data, plot_type="iv", ic_params=None,
                         figsize=None, colors=None, show_ic_eff=False,
                         show_ic_lines=False, plot_points_line=False):
    """Two-row figure: forward (top, black) and backward (bottom, red).

    Optional Ic+/- guide lines from ``ic_params``.  With ``show_ic_eff``,
    also draw orange Ic_eff and dark-blue Ir_eff on both panels.
    """
    set_paper_style()
    if figsize is None:
        figsize = (12.0, 12.0)
    fig, (ax_f, ax_b) = plt.subplots(
        2, 1, sharex=True,
        figsize=(figsize[0] / 2.54, figsize[1] / 2.54),
        constrained_layout=True,
    )

    if "branch" not in data or not data.get("is_bf", False):
        plot_IV_dVdI(data, ax=ax_f, plot_type=plot_type, show_branches=True,
                     ic_params=ic_params, show_ic_eff=show_ic_eff,
                     show_ic_lines=show_ic_lines,
                     plot_points_line=plot_points_line)
        ax_b.set_visible(False)
        return fig, (ax_f, ax_b)

    I_ma = np.asarray(data["I"], dtype=float) * 1e3
    branch = np.asarray(data["branch"])

    if plot_type == "iv":
        y = np.asarray(data["V"], dtype=float) * 1e3
        ylabel = "Voltage (mV)"
    elif plot_type == "dvdI":
        y = np.asarray(data["dVdI"], dtype=float)
        ylabel = r"dV/dI ($\Omega$)"
    elif plot_type == "dv":
        y = np.asarray(data["dV"], dtype=float) * 1e6
        ylabel = r"dV ($\mu$V)"
    elif plot_type == "di":
        y = np.asarray(data["dI"], dtype=float)
        ylabel = "dI (A)"
    elif plot_type == "t":
        y = np.asarray(data["T"], dtype=float)
        ylabel = "Temperature (K)"
    elif plot_type == "phase":
        y = np.asarray(data.get("phase", np.full_like(I_ma, np.nan)), dtype=float)
        ylabel = r"Phase ($\theta$) (deg)"
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")

    colors = colors or {"forward": "k", "backward": "tab:red"}
    if plot_points_line:
        fmt, ms, lw = "o-", 2.1, 0.8
    else:
        fmt, ms, lw = "o", 3, None

    for ax, bname in ((ax_f, "forward"), (ax_b, "backward")):
        m = branch == bname
        if not np.any(m):
            ax.text(0.5, 0.5, f"No {bname} data", transform=ax.transAxes,
                    ha="center", va="center")
        else:
            kw = {"ms": ms, "label": bname.capitalize()}
            if lw is not None:
                kw["lw"] = lw
            ax.plot(I_ma[m], y[m], fmt, color=colors[bname], **kw)
        ax.set_ylabel(ylabel)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)

    ax_b.set_xlabel("Current (mA)")
    ax_f.set_title(f"{plot_type}: forward (top) / backward (bottom)")

    if ic_params is None:
        try:
            ic_params = compute_iv_parameters(data)
        except Exception:
            ic_params = {}

    if plot_type in ("iv", "dvdI", "phase"):
        _t = data.get("T_mean", data.get("T_setpoint", np.nan)) if data else np.nan
        if isinstance(_t, np.ndarray):
            _t = float(np.nanmean(_t)) if np.any(np.isfinite(_t)) else np.nan
        try:
            _t = float(_t)
        except (TypeError, ValueError):
            _t = np.nan
        _draw_rn_shading((ax_f, ax_b), ic_params, plot_type=plot_type, data_T=_t)
        _draw_ic_lines((ax_f, ax_b), ic_params, show_ic_lines, show_ic_eff)

    # Single combined legend to the right of the whole figure
    handles, labels = [], []
    for ax in (ax_f, ax_b):
        h, lab = ax.get_legend_handles_labels()
        for hi, li in zip(h, lab):
            if li not in labels:
                handles.append(hi)
                labels.append(li)
    if handles:
        fig.legend(
            handles, labels,
            frameon=False, fontsize=7,
            loc="center left", bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
        )

    return fig, (ax_f, ax_b)


def plot_iv_diagnostics(data, base_name="", figsize=(12.0, 8.5),
                        split_sweeps=False, ic_params=None, show_ic_eff=False,
                        show_ic_lines=False, include_phase=False,
                        plot_points_line=False):
    """Save standard IV diagnostic PDFs.

    If ``split_sweeps`` and the data are bidirectional, also save a
    two-row forward/backward figure per plot type (with Ic guide lines).
    ``show_ic_eff`` adds effective Ic / Ir lines on iv, dvdI, and phase plots.
    ``include_phase`` also saves phase vs I (merged and optionally split).
    """
    set_paper_style()
    types = ['iv', 'dvdI', 'dv', 'di', 't']
    if include_phase:
        types = types + ['phase']
    for t in types:
        fig, ax = plt.subplots(figsize=(figsize[0]/2.54, figsize[1]/2.54))
        plot_IV_dVdI(
            data, ax=ax, plot_type=t, show_branches=True, figsize=figsize,
            ic_params=ic_params, show_ic_eff=show_ic_eff,
            show_ic_lines=show_ic_lines,
            plot_points_line=plot_points_line,
        )
        fig.savefig(f"{base_name}_{t}.pdf", bbox_inches="tight")
        plt.close(fig)

    if split_sweeps and data.get('is_bf', False):
        tall = (figsize[0], max(figsize[1] * 1.6, 10.0))
        if ic_params is None:
            try:
                ic_params = compute_iv_parameters(data)
            except Exception:
                ic_params = {}
        for t in types:
            fig, _ = plot_IV_split_sweeps(
                data, plot_type=t, ic_params=ic_params, figsize=tall,
                show_ic_eff=show_ic_eff, show_ic_lines=show_ic_lines,
                plot_points_line=plot_points_line,
            )
            path = f"{base_name}_{t}_split.pdf"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
        print(f"Saved diagnostic + split-sweep plots for {base_name}")
    else:
        if split_sweeps and not data.get('is_bf', False):
            print(f"  [split-sweeps] skipped — no backward branch in {base_name}")
        print(f"Saved diagnostic plots for {base_name}")

def _i_edges(I, I_lo=None, I_hi=None):
    """Cell edges along current for pcolormesh (flat shading).

    Outer edges snap to the global current range so every strip fills the
    full horizontal width (no white left/right borders).
    """
    if len(I) == 1:
        w = 1e-3
        left, right = I[0] - w, I[0] + w
        mid = np.array([])
    else:
        mid = 0.5 * (I[:-1] + I[1:])
        left = I[0] - (mid[0] - I[0])
        right = I[-1] + (I[-1] - mid[-1])
    if I_lo is not None:
        left = min(left, float(I_lo))
    if I_hi is not None:
        right = max(right, float(I_hi))
    if len(I) == 1:
        return np.array([left, right])
    return np.concatenate([[left], mid, [right]])


def _dvdi_strips(datasets, to_x=None, branch=None):
    """Per-temperature (x_sorted, Z_sorted, T_set) strips for the 2D map.

    Z is dV/dI (Ω) by default, or the LIA dV voltage when the segment is in
    ``dV_only`` mode (no usable dI).

    Parameters
    ----------
    branch : None | 'forward' | 'backward'
        If set, only points belonging to that IV branch are included
        (requires each dataset to carry a ``branch`` array).

    x is the current in mA (or ``to_x(I_mA)`` if given, e.g. current density).
    Returns (strips, list_of_Z_arrays, z_is_dV).
    """
    strips, all_Z = [], []
    n_dV_only = 0
    n_used = 0
    for d in datasets:
        I = np.asarray(d["I"], dtype=float) * 1e3
        if d.get("dV_only"):
            Z = np.asarray(d["dV"], dtype=float)
            n_dV_only += 1
        else:
            Z = np.asarray(d["dVdI"], dtype=float)
        Tset = float(d.get("T_setpoint", d.get("T_mean", np.nan)))
        m = np.isfinite(I) & np.isfinite(Z)
        if branch is not None and "branch" in d:
            br = np.asarray(d["branch"])
            if br.size == len(I):
                m = m & (br == branch)
        if np.count_nonzero(m) < 2 or not np.isfinite(Tset):
            continue
        x = I[m] if to_x is None else np.asarray(to_x(I[m]), dtype=float)
        Z = Z[m]
        order = np.argsort(x)
        strips.append((x[order], Z[order], Tset))
        all_Z.append(Z[order])
        n_used += 1
    z_is_dV = n_dV_only > 0 and n_dV_only >= n_used and n_used > 0
    return strips, all_Z, z_is_dV


def _strip_height(datasets, T_step=None):
    """Strip height ΔT (K) and the array of valid setpoints."""
    Ts = np.array([float(d.get("T_setpoint", d.get("T_mean", np.nan)))
                   for d in datasets], dtype=float)
    Ts_valid = Ts[np.isfinite(Ts)]
    if T_step is not None and float(T_step) > 0:
        dT = float(T_step)
    elif len(Ts_valid) >= 2:
        dT = float(np.median(np.diff(np.unique(Ts_valid))))
    else:
        dT = 0.5
    if not np.isfinite(dT) or dT <= 0:
        dT = 0.5
    return dT, Ts_valid


def _save_dvdi_map(strips, all_Z, dT, Ts_valid, out_path,
                   x_label=r"Current (mA)", clim_pct=(2, 98), title=None,
                   z_is_dV=False, ic_points=None, point_label=r"$I_c$"):
    """Draw the filled-strip intensity map (one strip per setpoint) and save it.

    Colour scale is dV/dI (Ω) by default, or the LIA dV voltage when
    ``z_is_dV`` is True (no usable dI / ``--dI-T-range none``).

    Parameters
    ----------
    ic_points : list of (x, T[, method]) or None
        Optional Ic/Ir markers overlaid on the map (``--map-I-IcPoints``).
        ``x`` must be in the same units as the map x-axis.
        Optional third element is the method string
        (``jump_dvdi`` / ``rho_eff`` / ``manual``) for colour coding.
    point_label : str
        Default legend label when method is not given (``$I_c$`` or ``$I_r$``).
    """
    all_Z = np.concatenate(all_Z)
    z_name = "dV" if z_is_dV else "dV/dI"
    z_unit = "V" if z_is_dV else "Ω"
    cbar_label = r"dV (V)" if z_is_dV else r"dV/dI ($\Omega$)"
    print(f"  {all_Z.size:,} points from {len(strips)} temperature strip(s)  "
          f"(no binning, ΔT strip = {dT:g} K, quantity={z_name})")
    vmin, vmax = np.nanpercentile(all_Z, list(clim_pct))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(all_Z)), float(np.nanmax(all_Z))
    print(f"  {z_name} colour range ({clim_pct[0]}–{clim_pct[1]}th pct): "
          f"{vmin:.3g} – {vmax:.3g} {z_unit}")

    set_paper_style()
    fig, ax = plt.subplots(figsize=(12.0 / 2.54, 8.5 / 2.54),
                           constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    I_lo = float(min(np.min(x) for x, _, _ in strips))
    I_hi = float(max(np.max(x) for x, _, _ in strips))

    im = None
    for x, Z, Tset in strips:
        im = ax.pcolormesh(
            _i_edges(x, I_lo=I_lo, I_hi=I_hi),
            np.array([Tset - 0.5 * dT, Tset + 0.5 * dT]),
            Z.reshape(1, -1),
            cmap=cmap, vmin=vmin, vmax=vmax,
            shading="flat", rasterized=True,
        )
    fig.colorbar(im, ax=ax, label=cbar_label)

    # Optional Ic/Ir markers (--map-I-IcPoints)
    # Colour by detection method when provided as (x, T, method).
    _METHOD_STYLE = {
        "jump_dvdi": dict(color="white", markeredgecolor="k",
                          label=r"$I_{c}$ jump"),
        "rho_eff": dict(color="orange", markeredgecolor="k",
                        label=r"$I_{c,\mathrm{eff}}$"),
        "manual": dict(color="cyan", markeredgecolor="k",
                       label=r"$I_{c}$ manual"),
    }
    if ic_points:
        by_method = {}
        for item in ic_points:
            if len(item) >= 3:
                xp, Tp, method = item[0], item[1], str(item[2] or "rho_eff")
            else:
                xp, Tp, method = item[0], item[1], "_default"
            if not (np.isfinite(xp) and np.isfinite(Tp)):
                continue
            by_method.setdefault(method, ([], []))
            by_method[method][0].append(float(xp))
            by_method[method][1].append(float(Tp))
        for method, (xs, ys) in by_method.items():
            if not xs:
                continue
            st = _METHOD_STYLE.get(method, dict(
                color="white", markeredgecolor="k", label=point_label))
            lbl = st.get("label", point_label)
            if method == "_default":
                lbl = point_label
            ax.plot(xs, ys, "o", color=st["color"], ms=5.0, mew=0.9,
                    markeredgecolor=st["markeredgecolor"], alpha=0.40,
                    zorder=5, label=lbl)
        ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Temperature (K)", fontsize=11)
    ax.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=11)
    ax.set_xlim(I_lo, I_hi)
    ax.set_ylim(float(np.nanmin(Ts_valid)) - 0.5 * dT,
                float(np.nanmax(Ts_valid)) + 0.5 * dT)
    ax.margins(0)
    ax.set_axisbelow(False)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_iv_overlay(datasets, branch, title, path, figsize):
    """Overlay V(I) of all temperatures; ``branch`` = None | 'forward' | 'backward'."""
    fig, ax = plt.subplots(figsize=(figsize[0] / 2.54, figsize[1] / 2.54))
    colors = plt.cm.tab10(np.linspace(0, 1, len(datasets)))
    for c, d in zip(colors, datasets):
        m = (np.ones(len(d["I"]), dtype=bool) if branch is None
             else np.asarray(d["branch"]) == branch)
        ax.plot(d["I"][m] * 1e3, d["V"][m] * 1e3, color=c,
                label=f"{d['T_mean']:.1f} K")
    ax.set_xlabel("Current (mA)")
    ax.set_ylabel("Voltage (mV)")
    ax.set_title(title)
    ax.legend(title="Temperature")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _sample_stem(filepath):
    """Strip trailing IVmap / temperature-grid tags from a multi-T filename.

    Example: ``261013_Bf1_IVmap_1mA_2to35K_0.5Kstep_001`` → ``261013_Bf1``.
    Falls back to the full basename stem if no IVmap / to*K marker is found.
    """
    stem = os.path.splitext(os.path.basename(filepath))[0]
    for tag in ("_IVmap", "_ivmap", "_IV_map"):
        i = stem.find(tag)
        if i > 0:
            return stem[:i]
    # e.g. ..._2to35K_... without IVmap
    m = re.search(r"(?i)_\d+(?:\.\d+)?to\d+(?:\.\d+)?k", stem)
    if m and m.start() > 0:
        return stem[:m.start()]
    return stem


def _load_ic_points_csv(path):
    """Load Ic/Ir points from an Ic_T_data.csv-style file.

    Returns dict T_K → {Ic, Ir, method} with currents in mA.
    """
    import csv as _csv
    out = {}
    with open(path, "r", newline="") as fh:
        reader = _csv.DictReader(fh)
        for row in reader:
            try:
                T = float(row.get("T_K") or row.get("T") or "")
            except (TypeError, ValueError):
                continue
            def _f(*keys):
                for k in keys:
                    s = (row.get(k) or "").strip()
                    if s:
                        try:
                            return float(s)
                        except ValueError:
                            pass
                return np.nan
            Ic = _f("Ic_active_mA", "Ic_mA", "Ic")
            Ir = _f("Ir_active_mA", "Ir_mA", "Ir")
            method = (row.get("Ic_definition") or "").strip() or "manual"
            if not np.isfinite(Ic) and not np.isfinite(Ir):
                continue
            out[float(T)] = {"Ic": Ic, "Ir": Ir, "method": method}
    return out


def _plot_temp_from_multi_t(datasets, T_req, figsize=(12.0, 8.5), iv_bf=False):
    """Interactive V(I) + dV/dI(I) diagnostic for the closest setpoint to T_req."""
    Ts = np.array([
        float(d.get("T_setpoint", d.get("T_mean", np.nan)))
        for d in datasets
    ], dtype=float)
    if not np.any(np.isfinite(Ts)):
        print("  [plot-temp-T] no finite setpoints.")
        return
    idx = int(np.nanargmin(np.abs(Ts - float(T_req))))
    d = datasets[idx]
    T_act = float(Ts[idx])
    print(f"  [plot-temp-T] requested {T_req:g} K → closest setpoint "
          f"{T_act:g} K (interactive)")
    set_paper_style()
    # Prefer existing diagnostics if available
    try:
        plot_iv_diagnostics(
            d, base_name=f"T{T_act:g}K_temp", figsize=figsize,
            split_sweeps=False, include_phase=False,
        )
    except Exception:
        pass
    # Always open an interactive figure for visual Ic/Ir inspection
    fig, axes = plt.subplots(1, 2, figsize=(figsize[0] / 2.54 * 1.6,
                                            figsize[1] / 2.54))
    I_ma = np.asarray(d["I"], dtype=float) * 1e3
    V_mv = np.asarray(d["V"], dtype=float) * 1e3
    dVdI = np.asarray(d.get("dVdI", np.full_like(I_ma, np.nan)), dtype=float)
    br = np.asarray(d["branch"]) if "branch" in d else None
    is_bf = bool(iv_bf or d.get("is_bf", False))

    def _draw(ax, y, ylabel):
        if is_bf and br is not None and br.size == len(I_ma):
            for bname, ls, col in (("forward", "-", "k"),
                                   ("backward", "--", "tab:red")):
                m = br == bname
                if np.any(m):
                    ax.plot(I_ma[m], y[m], ls, color=col, lw=0.9,
                            label=bname.capitalize())
        else:
            ax.plot(I_ma, y, "k-", lw=0.9)
        ax.set_xlabel("Current (mA)")
        ax.set_ylabel(ylabel)
        ax.tick_params(direction="in", top=True, right=True)
        if is_bf:
            ax.legend(frameon=False, fontsize=9)

    _draw(axes[0], V_mv, "Voltage (mV)")
    if d.get("dV_only"):
        y2 = np.asarray(d.get("dV", np.full_like(I_ma, np.nan))) * 1e6
        _draw(axes[1], y2, r"dV ($\mu$V) [dV-only]")
    else:
        _draw(axes[1], dVdI, r"dV/dI ($\Omega$)")
    fig.suptitle(f"T = {T_act:g} K  (interactive Ic/Ir check)", fontsize=11)
    fig.tight_layout()
    plt.show()


def plot_VI_at_Ts(datasets, T_list, out_path, figsize=(12.0, 8.5),
                  branch=None, cmap_name="turbo", zoom=None,
                  iv_bf=False):
    """V(I) overlay for a discrete list of temperatures, coloured by T.

    Each requested T is matched to the closest setpoint in ``datasets``.
    Colour uses the full setpoint range of the loaded multi-T file so that
    the same T always maps to the same colour across figures.

    When data are bidirectional (``iv_bf`` / ``is_bf``):
      * forward = solid line, backward = dashed (same colour).
      * ``branch`` restricts to one sweep (for --split-sweeps output).

    ``zoom`` : (Imin, Imax) in mA, or None for the full current range.
    """
    if not datasets or not T_list:
        return
    Ts_all = np.array([
        float(d.get("T_setpoint", d.get("T_mean", np.nan)))
        for d in datasets
    ], dtype=float)
    finite = np.isfinite(Ts_all)
    if not np.any(finite):
        print("  [plot-VI-Ts] no finite setpoints — skipped.")
        return
    T_min = float(np.nanmin(Ts_all[finite]))
    T_max = float(np.nanmax(Ts_all[finite]))
    try:
        cmap = plt.colormaps[cmap_name]
    except (AttributeError, KeyError):
        cmap = plt.get_cmap(cmap_name)

    def _color(T):
        if T_max <= T_min:
            return cmap(0.5)
        return cmap((float(T) - T_min) / (T_max - T_min))

    set_paper_style()
    fig, ax = plt.subplots(figsize=(figsize[0] / 2.54, figsize[1] / 2.54),
                           constrained_layout=True)
    used = []
    for T_req in T_list:
        idx = int(np.nanargmin(np.abs(Ts_all - float(T_req))))
        d = datasets[idx]
        T_act = float(d.get("T_setpoint", d.get("T_mean", T_req)))
        c = _color(T_act)
        is_bf = bool(iv_bf or d.get("is_bf", False))
        I_all = np.asarray(d["I"], dtype=float) * 1e3
        V_all = np.asarray(d["V"], dtype=float) * 1e3
        br = np.asarray(d["branch"]) if "branch" in d else None

        def _mask_for(bname):
            m = np.ones(len(I_all), dtype=bool)
            if br is not None and br.size == len(I_all):
                if bname is not None:
                    m = br == bname
                elif branch is not None:
                    m = br == branch
            if not is_bf and np.count_nonzero(m) > 1:
                m = m.copy()
                first = np.where(m)[0]
                if len(first):
                    m[first[0]] = False
            return m

        if branch is not None:
            # single branch (split-sweeps output)
            m = _mask_for(branch)
            ls = "--" if branch == "backward" else "-"
            ax.plot(I_all[m], V_all[m], ls, color=c, lw=0.9,
                    label=f"{T_act:.2g} K")
        elif is_bf and br is not None and br.size == len(I_all):
            # both branches: F solid, B dashed, same colour; one legend entry
            m_f = _mask_for("forward")
            m_b = _mask_for("backward")
            ax.plot(I_all[m_f], V_all[m_f], "-", color=c, lw=0.9,
                    label=f"{T_act:.2g} K")
            ax.plot(I_all[m_b], V_all[m_b], "--", color=c, lw=0.9,
                    label="_nolegend_")
        else:
            m = _mask_for(None)
            ax.plot(I_all[m], V_all[m], "-", color=c, lw=0.9,
                    label=f"{T_act:.2g} K")
        used.append(T_act)

    ax.set_xlabel("Current (mA)", fontsize=11)
    ax.set_ylabel("Voltage (mV)", fontsize=11)
    if zoom is not None and len(zoom) >= 2:
        ax.set_xlim(float(zoom[0]), float(zoom[1]))
    ax.legend(frameon=False, fontsize=9, title="T",
              loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.tick_params(direction="in", top=True, right=True, labelsize=9)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}  (T = {', '.join(f'{t:.3g}' for t in used)} K)")


def plot_multi_temp_iv(datasets, output_prefix="multi_temp", figsize=(12.0, 8.5)):
    """I(V) overlay(s) and 2D dV/dI map for several temperatures (figsize in cm)."""
    set_paper_style()
    is_bf = datasets[0].get('is_bf', False) if datasets else False

    if not is_bf:
        _plot_iv_overlay(datasets, None, "I(V) at different temperatures",
                         f"{output_prefix}_IV_overlay.pdf", figsize)
    else:
        for b in ("forward", "backward"):
            _plot_iv_overlay(
                datasets, b,
                f"I(V) at different temperatures ({b.capitalize()} sweep)",
                f"{output_prefix}_IV_{b}.pdf", figsize)

    dT, Ts_valid = _strip_height(datasets)
    strips, all_Z, z_is_dV = _dvdi_strips(datasets)
    if strips:
        map_title = "dV Intensity Map" if z_is_dV else "dV/dI Intensity Map"
        map_name = (f"{output_prefix}_dV_map.pdf" if z_is_dV
                    else f"{output_prefix}_dVdI_map.pdf")
        _save_dvdi_map(strips, all_Z, dT, Ts_valid, map_name,
                       title=map_title, z_is_dV=z_is_dV)
    print(f"Saved multi-T plots: {output_prefix}_*.pdf")


def plot_2d_dvdi_map_from_single_file(
        filepath, channel_dV="R2", channel_dI="X1",
        clim_pct=(2, 98), T_max=None, di_sense_R=1e3,
        T_step=None, T_initial=None, T_final=None,
        points_per_sweep=DEFAULT_POINTS_PER_SWEEP, phase_channel=None,
        map_J=False, area_um2=None, iv_bf=False, dI_T_range=None,
        split_sweeps=False, do_map=True,
        map_IcRn=False, ic_points_by_T=None, params_by_T=None,
        datasets=None,
        ):
    """2D dV/dI intensity map from a multi-T rack IV file.

    Uses the same temperature-grid + fixed-sweep segmentation as per-T
    analysis (``segment_multi_t_iv``).  **Every** measured point is used
    (no averaging / binning of dV/dI).  Each setpoint ``T_k`` is drawn as a
    filled strip spanning ``[T_k - ΔT/2, T_k + ΔT/2]``.

    When ``split_sweeps`` is True and the data are bidirectional
    (``--IV-BF``), two maps are written: one for the forward sweep and
    one for the backward sweep, instead of a single overlayed map.

    When ``do_map`` is False the file is still segmented (datasets are
    returned for per-T analysis) but no map PDF is written.

    ``map_IcRn``: additionally write a map with x = I · R_n (mV).
    ``ic_points_by_T``: dict T → Ic (mA) for ``--map-I-points`` markers.
    ``params_by_T``: dict T → params dict (provides R_n for IcRn maps).

    Returns the list of per-temperature datasets (so that the per-T analysis
    can reuse them instead of segmenting the file a second time), or None if
    nothing could be plotted.
    """
    if datasets is None:
        print("Loading multi-T file (grid segmentation, all points)...")
        datasets = segment_multi_t_iv(
            filepath, channel_dV=channel_dV, channel_dI=channel_dI,
            T_max=T_max, T_step=T_step, T_initial=T_initial, T_final=T_final,
            points_per_sweep=points_per_sweep, phase_channel=phase_channel,
            di_sense_R=di_sense_R, min_points=3, iv_bf=iv_bf,
            dI_T_range=dI_T_range,
        )
    if not datasets:
        print("  No temperature segments — map not produced.")
        return None

    if not do_map and not map_IcRn:
        print("  [--map-I/--map-IcRn not set] skipping 2D intensity map.")
        return datasets

    dT, Ts_valid = _strip_height(datasets, T_step)
    base = os.path.splitext(os.path.basename(filepath))[0]
    z_tag = None  # set after first strip build

    # Detect whether bidirectional branches are present
    has_bf = False
    if iv_bf or split_sweeps:
        for d in datasets:
            br = d.get("branch")
            if br is not None:
                br = np.asarray(br)
                if np.any(br == "forward") and np.any(br == "backward"):
                    has_bf = True
                    break

    def _ic_pts_for(to_x_fn, x_is_mA=True, branch_filter=None):
        """Build (x, T, method) list from ic_points_by_T for the current x-axis.

        ``ic_points_by_T`` values may be a float (Ic mA) or a dict with keys
        ``Ic``, ``Ir``, ``method``.  For backward maps use Ir when available.
        """
        if not ic_points_by_T:
            return None
        pts = []
        for T_key, val in ic_points_by_T.items():
            method = "rho_eff"
            if isinstance(val, dict):
                method = str(val.get("method", "rho_eff") or "rho_eff")
                if branch_filter == "backward":
                    I_mA = val.get("Ir", val.get("Ic", np.nan))
                else:
                    I_mA = val.get("Ic", np.nan)
            else:
                I_mA = val
            if not np.isfinite(I_mA):
                continue
            x = float(I_mA)
            if to_x_fn is not None:
                x = float(to_x_fn(np.array([float(I_mA)]))[0])
            pts.append((x, float(T_key), method))
        return pts or None

    def _write_one(branch_filter, suffix, to_x, x_label, tag_extra=""):
        nonlocal z_tag
        strips, all_Z, z_is_dV = _dvdi_strips(
            datasets, to_x, branch=branch_filter)
        if not strips:
            print(f"  No finite map points for branch={branch_filter!r} "
                  f"— map not produced.")
            return
        if z_tag is None:
            z_tag = "dV" if z_is_dV else "dVdI"
            if z_is_dV:
                print("  [map] dV-only mode (no usable dI) — colour scale is LIA dV.")
            else:
                print(f"  dI sense R = "
                      f"{float(di_sense_R) if di_sense_R else 1e3:g} Ω  "
                      f"(dV/dI in Ω)")
        out = f"{base}_{z_tag}_map"
        if tag_extra:
            out += tag_extra
        if suffix:
            out += suffix
        out += ".pdf"
        title = None
        if branch_filter is not None:
            title = f"{branch_filter.capitalize()} sweep"
        ic_pts = _ic_pts_for(to_x, x_is_mA=(to_x is None),
                             branch_filter=branch_filter)
        plabel = (r"$I_r$" if branch_filter == "backward" else r"$I_c$")
        _save_dvdi_map(strips, all_Z, dT, Ts_valid, out,
                       x_label=x_label, clim_pct=clim_pct, z_is_dV=z_is_dV,
                       title=title, ic_points=ic_pts, point_label=plabel)
        print(f"Saved: {out}")

    def _run_axis(to_x, x_label, tag_extra=""):
        if split_sweeps and has_bf:
            print(f"  [split-sweeps] writing separate F/B maps"
                  f"{' (' + tag_extra.strip('_') + ')' if tag_extra else ''}.")
            _write_one("forward", "_F", to_x, x_label, tag_extra)
            _write_one("backward", "_B", to_x, x_label, tag_extra)
        else:
            if split_sweeps and not has_bf:
                print("  [split-sweeps] skipped for map — no backward branch.")
            _write_one(None, "", to_x, x_label, tag_extra)

    # --- standard I or J map ---
    if do_map:
        to_x, x_label, tag = None, r"Current (mA)", ""
        if map_J:
            if area_um2 is None or not np.isfinite(area_um2) or area_um2 <= 0:
                raise ValueError(
                    "--map-J requires a positive --area (µm²) to convert I → J."
                )
            to_x = lambda I_mA: I_mA / (float(area_um2) * 1e-2)
            x_label = r"Current density (kA/cm$^2$)"
            tag = "_J"
        _run_axis(to_x, x_label, tag)

    # --- IcRn map: x = I[mA] * Rn[mOhm] * 1e-3 = I·Rn in mV ---
    if map_IcRn:
        # Build per-setpoint Rn lookup (mOhm)
        rn_by_T = {}
        if params_by_T:
            for Tk, p in params_by_T.items():
                rn = (p or {}).get("Rn_mean_mOhm", np.nan)
                if np.isfinite(rn) and rn > 0:
                    rn_by_T[float(Tk)] = float(rn)
        # Fallback: fit Rn on each dataset if params missing
        if not rn_by_T:
            for d in datasets:
                Tk = float(d.get("T_setpoint", d.get("T_mean", np.nan)))
                if not np.isfinite(Tk):
                    continue
                I = np.asarray(d["I"], dtype=float)
                V = np.asarray(d["V"], dtype=float)
                I_max = float(np.nanmax(np.abs(I))) if len(I) else 0.0
                if I_max <= 0:
                    continue
                hb = np.abs(I) > 0.5 * I_max
                if np.count_nonzero(hb) < 3:
                    continue
                try:
                    slope, _, _, _, _ = linregress(I[hb], V[hb])
                    rn_mOhm = float(slope) * 1000.0
                    if np.isfinite(rn_mOhm) and rn_mOhm > 0:
                        rn_by_T[Tk] = rn_mOhm
                except Exception:
                    continue
        if not rn_by_T:
            print("  [map-IcRn] no usable Rn — map skipped.")
        else:
            # Median Rn as a global scale when a setpoint has no Rn
            rn_med = float(np.median(list(rn_by_T.values())))

            def _to_IcRn(I_mA, Tset=None):
                # Called per-strip via a closure that captures T — see below
                return I_mA  # placeholder; real transform done strip-wise

            # Custom strip build: x = I_mA * Rn_mOhm * 1e-3  → mV
            def _strips_IcRn(branch_filter):
                strips, all_Z = [], []
                n_dV_only = 0
                n_used = 0
                for d in datasets:
                    Tk = float(d.get("T_setpoint", d.get("T_mean", np.nan)))
                    rn = rn_by_T.get(Tk, rn_med)
                    I = np.asarray(d["I"], dtype=float) * 1e3  # mA
                    if d.get("dV_only"):
                        Z = np.asarray(d["dV"], dtype=float)
                        n_dV_only += 1
                    else:
                        Z = np.asarray(d["dVdI"], dtype=float)
                    m = np.isfinite(I) & np.isfinite(Z)
                    if branch_filter is not None and "branch" in d:
                        br = np.asarray(d["branch"])
                        if br.size == len(I):
                            m = m & (br == branch_filter)
                    if np.count_nonzero(m) < 2 or not np.isfinite(Tk):
                        continue
                    x = I[m] * rn * 1e-3  # mA * mOhm * 1e-3 = mV
                    Z = Z[m]
                    order = np.argsort(x)
                    strips.append((x[order], Z[order], Tk))
                    all_Z.append(Z[order])
                    n_used += 1
                z_is_dV = n_dV_only > 0 and n_dV_only >= n_used and n_used > 0
                return strips, all_Z, z_is_dV

            def _write_IcRn(branch_filter, suffix):
                strips, all_Z, z_is_dV = _strips_IcRn(branch_filter)
                if not strips:
                    print(f"  [map-IcRn] no points for branch={branch_filter!r}")
                    return
                out = f"{base}_{'dV' if z_is_dV else 'dVdI'}_map_IcRn"
                if suffix:
                    out += suffix
                out += ".pdf"
                # Ic/Ir points in IcRn units
                ic_pts = None
                if ic_points_by_T:
                    ic_pts = []
                    for Tk, val in ic_points_by_T.items():
                        method = "rho_eff"
                        if isinstance(val, dict):
                            method = str(val.get("method", "rho_eff") or "rho_eff")
                            if branch_filter == "backward":
                                I_mA = val.get("Ir", val.get("Ic", np.nan))
                            else:
                                I_mA = val.get("Ic", np.nan)
                        else:
                            I_mA = val
                        if not np.isfinite(I_mA):
                            continue
                        rn = rn_by_T.get(float(Tk), rn_med)
                        ic_pts.append(
                            (float(I_mA) * rn * 1e-3, float(Tk), method))
                title = ("IcRn map" if branch_filter is None
                         else f"IcRn map ({branch_filter})")
                plabel = (r"$I_r$" if branch_filter == "backward"
                          else r"$I_c$")
                _save_dvdi_map(
                    strips, all_Z, dT, Ts_valid, out,
                    x_label=r"$I R_n$ (mV)", clim_pct=clim_pct,
                    z_is_dV=z_is_dV, title=title, ic_points=ic_pts,
                    point_label=plabel,
                )
                print(f"Saved: {out}")

            if split_sweeps and has_bf:
                _write_IcRn("forward", "_F")
                _write_IcRn("backward", "_B")
            else:
                _write_IcRn(None, "")

    return datasets


# ==================================================================
# I(V) and dV/dI: Data Analysis and Numerical Calculations
# ==================================================================

# ==================================================================
# dI/dV analysis for superconducting gap extraction
#
# Physical picture
# ----------------
# In a current-biased V(I) measurement:
#   - I is the independent (swept) variable → uniform spacing
#   - V is the output → not uniform
#   - dV/dI  = differential resistance (high in resistive state, ~0 in SC state)
#   - dI/dV  = differential conductance (Riedel peaks appear here)
#
# The Riedel singularity (Josephson pair tunneling) appears as a peak
# in dI/dV at |V| = 2Δ/e.  For a weak-link / SNS junction, Multiple
# Andreev Reflection (MAR) produces additional features at |V| = 2Δ/(n·e)
# for n = 2, 3, ... The main gap is extracted from the n=1 peak (highest |V|).
#
# The superconducting branch (|V| ≈ 0 for |I| < Ic) must be excluded
# before computing dI/dV because 1/(dV/dI) → ∞ there.
# ==================================================================

def analyze_didv(data, smooth_window=11, smooth_poly=3,
                  sc_voltage_threshold_mV=0.1,
                  peak_prominence_rel=0.15,
                  n_mar_peaks=3):
    """Compute dI/dV from current-biased V(I) data and find gap features.

    Uses a Savitzky-Golay filter to simultaneously smooth and differentiate
    V(I) — the standard approach for noisy spectroscopy data. The Riedel
    peak (and MAR subharmonics) are located with scipy.signal.find_peaks on
    the resistive branch only.

    Parameters
    ----------
    data : dict
        Must contain:
          'I'      : ndarray, current in Amperes (the swept quantity)
          'V'      : ndarray, measured voltage in Volts
        Optionally:
          'branch' : ndarray of 'forward'/'backward' per point
          'is_bf'  : bool, True if both branches are present
    smooth_window : int, optional
        Savitzky-Golay window length (must be odd). Defaults to ~5% of
        the number of points (minimum 11). Increase for noisier data.
    smooth_poly : int
        Polynomial order for the SG filter (default 3). Must be less
        than smooth_window.
    sc_voltage_threshold_mV : float
        Points with |V| < this threshold (mV) are considered to be on
        the superconducting branch and are excluded from dI/dV
        (avoids the 1/(dV/dI≈0) divergence). Default: 0.1 mV.
    peak_prominence_rel : float
        Minimum peak prominence as a fraction of the maximum dI/dV on
        the resistive branch. Increase to suppress noise peaks (0–1).
    n_mar_peaks : int
        How many MAR sub-harmonic peaks to search for (n=1 is the
        main gap at 2Δ, n=2 at Δ, etc.). Default: 3.

    Returns
    -------
    dict with keys:
        'I_sorted', 'V_mV', 'dVdI_Ohm', 'dIdV_mA_per_mV'
            Arrays on the sorted-I grid (full data, including SC branch).
        'V_res_mV', 'dIdV_res'
            Arrays restricted to the resistive branch (|V| > threshold)
            where peak-finding is done.
        'peaks_V_mV', 'peaks_dIdV'
            Voltage and dI/dV values at each detected peak (sorted by
            decreasing |V|, i.e. n=1 first).
        'gap_V_mV'
            Estimated gap voltage = voltage of the highest-|V| peak.
            None if no peaks found.
        'Delta_meV'
            Estimated gap energy = gap_V_mV / 2 (for a symmetric S-I-S
            junction where V_gap = 2Δ/e). For MAR in an SNS junction
            this is still a reasonable first estimate. None if no peaks.
        'smooth_window'
            Actual window length used (for reproducibility reporting).
        'branches_processed' : list of branch names analyzed
    """
    I = np.asarray(data["I"], dtype=float)
    V = np.asarray(data["V"], dtype=float)
    branch_arr = np.asarray(data.get("branch", np.full(len(I), "all")))
    is_bf = data.get("is_bf", False)

    # ---- sort by current (SG filter requires uniform independent variable) --
    order = np.argsort(I)
    I_s = I[order]
    V_s = V[order]
    b_s = branch_arr[order]

    # Convert to working units
    V_mV = V_s * 1e3       # mV
    I_mA = I_s * 1e3       # mA

    # ---- Savitzky-Golay window selection ------------------------------------
    n = len(I_s)
    if smooth_window is None:
        smooth_window = max(11, n // 20)
    if smooth_window % 2 == 0:
        smooth_window += 1          # must be odd
    smooth_window = min(smooth_window, n - 1 if (n - 1) % 2 == 1 else n - 2)
    if smooth_poly >= smooth_window:
        smooth_poly = smooth_window - 1

    # ---- dV/dI via SG derivative (smooth + differentiate simultaneously) ----
    # delta = spacing of the independent variable (I in mA)
    dI_step = float(np.median(np.diff(I_mA)))
    if abs(dI_step) < 1e-12:
        raise ValueError(
            "Current step size is effectively zero — check that 'I' is "
            "the swept (source) variable, not the measured one."
        )

    # savgol_filter(y, window, poly, deriv=1, delta=dx) returns dy/dx
    dVdI_mV_per_mA = savgol_filter(
        V_mV, smooth_window, smooth_poly,
        deriv=1, delta=abs(dI_step)
    )   # units: mV/mA = Ω

    # ---- restrict to resistive branch for dI/dV ----------------------------
    # In the SC branch dV/dI ≈ 0 → 1/(dV/dI) diverges and carries no
    # gap information; exclude those points.
    res_mask = np.abs(V_mV) > sc_voltage_threshold_mV
    V_res = V_mV[res_mask]
    dVdI_res = dVdI_mV_per_mA[res_mask]

    # Safe inversion: only where dV/dI is reliably non-zero
    safe = np.abs(dVdI_res) > 1e-6        # mV/mA = Ω; avoids divide-by-zero
    dIdV_res = np.full(dVdI_res.shape, np.nan)
    dIdV_res[safe] = 1.0 / dVdI_res[safe]  # 1/Ω = mA/mV (conductance)

    # ---- peak finding in dI/dV vs |V| (positive half only for symmetry) ----
    pos_mask = V_res > 0
    V_pos = V_res[pos_mask]
    dIdV_pos = dIdV_res[pos_mask]

    peaks_V, peaks_dIdV = np.array([]), np.array([])
    gap_V_mV = None
    Delta_meV = None

    if np.any(np.isfinite(dIdV_pos)):
        baseline = np.nanmedian(dIdV_pos)
        max_val  = np.nanmax(dIdV_pos)
        prominence_abs = peak_prominence_rel * (max_val - baseline)

        peak_idx, props = find_peaks(
            np.nan_to_num(dIdV_pos, nan=baseline),
            prominence=max(prominence_abs, 1e-9),
            distance=max(3, n // 100),      # minimum separation between peaks
        )

        if len(peak_idx) > 0:
            # Sort by decreasing V: n=1 (2Δ) is the rightmost peak
            order_p = np.argsort(V_pos[peak_idx])[::-1]
            peak_idx_sorted = peak_idx[order_p][:n_mar_peaks]
            peaks_V    = V_pos[peak_idx_sorted]
            peaks_dIdV = dIdV_pos[peak_idx_sorted]
            gap_V_mV   = float(peaks_V[0])        # highest-V peak = n=1
            Delta_meV  = gap_V_mV / 2.0           # Δ = e·V/2 for SIS

    branches = ["all"] if not is_bf else list(np.unique(b_s))

    return {
        "I_sorted":        I_s,
        "V_mV":            V_mV,
        "dVdI_Ohm":        dVdI_mV_per_mA,   # mV/mA = Ω
        "dIdV_mA_per_mV":  np.where(
                               np.abs(dVdI_mV_per_mA) > 1e-6,
                               1.0 / dVdI_mV_per_mA,
                               np.nan
                           ),
        "V_res_mV":        V_res,
        "dIdV_res":        dIdV_res,
        "peaks_V_mV":      peaks_V,
        "peaks_dIdV":      peaks_dIdV,
        "gap_V_mV":        gap_V_mV,
        "Delta_meV":       Delta_meV,
        "smooth_window":   smooth_window,
        "sc_threshold_mV": sc_voltage_threshold_mV,
        "branches_processed": branches,
    }

def plot_didv(result, ax=None, show_peaks=True, xlim=None,
               ylabel=r"d$I$/d$V$ (mA/mV)",
               xlabel="Voltage (mV)",
               color="tab:blue", peak_color="tab:red",
               legend=True):
    """Plot dI/dV vs V from the output of `analyze_didv`.

    Parameters
    ----------
    result : dict
        Output of `analyze_didv`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; new figure created if omitted.
    show_peaks : bool
        Mark the detected Riedel/MAR peaks with vertical lines.
    xlim : (float, float), optional
        x-axis limits in mV. Defaults to the full voltage range.
    color : str
        Colour for the dI/dV curve.
    peak_color : str
        Colour for peak markers.
    legend : bool
        Whether to draw a legend.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(constrained_layout=True)

    V_plot    = result["V_res_mV"]
    dIdV_plot = result["dIdV_res"]

    # Clip extreme outliers for display only (does not affect analysis)
    finite = np.isfinite(dIdV_plot)
    if np.any(finite):
        lo, hi = np.nanpercentile(dIdV_plot[finite], [1, 99])
        margin = (hi - lo) * 0.2
        dIdV_display = np.clip(dIdV_plot, lo - margin, hi + margin)
    else:
        dIdV_display = dIdV_plot

    ax.plot(V_plot, dIdV_display, color=color, lw=0.8, label="d$I$/d$V$")
    # Negative branch by symmetry
    ax.plot(-V_plot, dIdV_display, color=color, lw=0.8, alpha=0.5)

    if show_peaks and len(result["peaks_V_mV"]) > 0:
        for n_idx, (V_pk, dIdV_pk) in enumerate(
            zip(result["peaks_V_mV"], result["peaks_dIdV"]), start=1
        ):
            lbl = (rf"$2\Delta/e$ ≈ {V_pk:.3f} mV  →  $\Delta$ ≈ {V_pk/2:.3f} meV"
                   if n_idx == 1
                   else rf"MAR $n={n_idx}$: {V_pk:.3f} mV")
            ax.axvline( V_pk, color=peak_color, ls="--", lw=0.9, label=lbl)
            ax.axvline(-V_pk, color=peak_color, ls="--", lw=0.9)

        ax.axvspan(
            -result["sc_threshold_mV"], result["sc_threshold_mV"],
            color="gray", alpha=0.12, label="SC branch (excluded)"
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if legend:
        ax.legend(fontsize=7, frameon=False)

    if created_fig:
        plt.tight_layout()

    return ax


def _parse_ic_dvdi_ranges(raw):
    """Parse --ic-dvdi-range into a list of (lo, hi) float pairs.

    Accepts repeated pairs from argparse nargs='+', e.g.
        --ic-dvdi-range 1 10 20 25  →  [(1,10), (20,25)]
    or a single pair.  Returns None if raw is None / empty.
    """
    if not raw:
        return None
    vals = [float(v) for v in raw]
    if len(vals) % 2 != 0:
        raise ValueError(
            "--ic-dvdi-range expects an even number of floats "
            "(pairs of lo, hi). Got: " + str(raw)
        )
    ranges = []
    for i in range(0, len(vals), 2):
        lo, hi = vals[i], vals[i + 1]
        if hi < lo:
            lo, hi = hi, lo
        ranges.append((lo, hi))
    return ranges


def _in_ic_dvdi_range(x, ranges):
    """True if x lies in any [lo, hi] of *ranges* (inclusive).

    If ranges is None / empty → False (Ic_eff used everywhere by default).
    """
    if not ranges or x is None or not np.isfinite(x):
        return False
    for lo, hi in ranges:
        if lo <= x <= hi:
            return True
    return False


def compute_iv_parameters(data, area_um2=1.0, rn_criterion=0.5, ic_span=10,
                         outlier_thresh=5.0, advanced=False, diff_threshold=0.001,
                         figsize=None, ic_I_min=None, ic_I_max=None,
                         rn_override_mOhm=None, rn_from_T_K=None,
                         advanced_outdir=None, advanced_quiet=False,
                         ic_rho_frac=0.03, rho_k_noise=3.0, rho_smooth=5,
                         rho_persist=3, rho_imin_frac=0.02,
                         pre_jump_offset=0, use_jump_ic=True):
    """Compute Ic, Jc, R_N, Jc*R_N from I(V) data.
 
    Parameters
    ----------
    ic_I_min, ic_I_max : float or None
        Absolute-current window (Amperes) for the Ic search.  Only points with
        ic_I_min ≤ |I| ≤ ic_I_max are considered (each bound optional).
        Use this to ignore circuit-switching artefacts at very large |I|.
    rn_criterion : float
        Fraction of max |I| (not |V|) defining the high-bias window for the
        R_N linear fit: |I| > rn_criterion · max|I|.
    ic_rho_frac : float
        Normalised-voltage criterion for the effective Ic / Ir and for the
        fallback: Ic is the first |I| where
            rho(I) = V(I) / (I · R_N)  >  ic_rho_frac
        (and stays above for `rho_persist` consecutive points).
    rho_k_noise : float
        The threshold is max(ic_rho_frac, rho_k_noise · σ_V / (I · R_N)), so
        voltage noise at small |I| cannot trigger the criterion.
    rho_smooth : int
        Median-filter length applied to V(I) before evaluating rho.
        Affects only the rho-criterion Ic_eff path inside this function;
        raw dV/dI used for 2D intensity maps is never smoothed by this.
    rho_persist : int
        Number of consecutive points that must satisfy rho > threshold.
    rho_imin_frac : float
        Points with |I| < rho_imin_frac · max|I| are ignored (rho is ill
        defined for I → 0).
    """
    I = np.asarray(data['I'], dtype=float)
    V = np.asarray(data['V'], dtype=float)
    dVdI = data.get('dVdI', None)
    is_bf = data.get('is_bf', False)
    branch = data.get('branch', np.full(len(I), "forward", dtype=object))
 
    results = {
        'T_K': round(np.mean(data.get('T', np.nan)),2),
        'is_bf': is_bf,
        'ic_I_min_A': ic_I_min,
        'ic_I_max_A': ic_I_max,
        'ic_rho_frac': ic_rho_frac,
        'pre_jump_offset': int(pre_jump_offset),
        'use_jump_ic': bool(use_jump_ic),
    }
 
    # ------------------------------------------------------------------
    # R_N FIRST (needed by the rho criterion for the effective Ic / Ir and
    # for the fallback).  Definition unchanged: linear fit of V(I) in the
    # high-bias window |I| > rn_criterion · max|I|, per polarity, averaged.
    # Optional override: Rn precomputed at T ≈ Tc−2 K (rn_override_mOhm).
    # ------------------------------------------------------------------
    def fit_Rn(I_seg, V_seg, criterion):
        if len(I_seg) < 5:
            return np.nan
        I_max = float(np.nanmax(np.abs(I_seg)))
        if not np.isfinite(I_max) or I_max < 1e-30:
            return np.nan
        high_bias = np.abs(I_seg) > criterion * I_max
        if np.sum(high_bias) < 3:
            return np.nan
        slope, _, _, _, _ = linregress(I_seg[high_bias], V_seg[high_bias])
        return slope
 
    I_abs_all = np.abs(I)
    I_max_A = float(np.nanmax(I_abs_all)) if np.any(np.isfinite(I_abs_all)) else np.nan
    results['rn_criterion'] = float(rn_criterion)
    results['I_max_A'] = I_max_A
    # High-bias window used for Rn: |I| > rn_criterion · max|I|
    results['rn_I_lo_A'] = (
        float(rn_criterion) * I_max_A
        if np.isfinite(I_max_A) and I_max_A > 0 else np.nan
    )

    if rn_override_mOhm is not None and np.isfinite(rn_override_mOhm):
        results['Rn+_mOhm'] = np.nan
        results['Rn-_mOhm'] = np.nan
        results['Rn_mean_mOhm'] = float(rn_override_mOhm)
        results['Rn_from_T_K'] = rn_from_T_K
    else:
        pos = I > 0
        results['Rn+_mOhm'] = (
            fit_Rn(I[pos], V[pos], rn_criterion) * 1000 if np.any(pos) else np.nan
        )
        neg = I < 0
        results['Rn-_mOhm'] = (
            fit_Rn(I[neg], V[neg], rn_criterion) * 1000 if np.any(neg) else np.nan
        )
        results['Rn_mean_mOhm'] = np.nanmean(
            [results['Rn+_mOhm'], results['Rn-_mOhm']]
        )
        results['Rn_from_T_K'] = results.get('T_K', np.nan)
 
    Rn_ohm = results['Rn_mean_mOhm'] * 1e-3   # slope*1000 -> mOhm, back to Ohm
 
    # Optional absolute-current window for Ic search
    I_abs = np.abs(I)
    ic_window = np.ones(len(I), dtype=bool)
    if ic_I_min is not None:
        ic_window &= I_abs >= float(ic_I_min)
    if ic_I_max is not None:
        ic_window &= I_abs <= float(ic_I_max)
 
    # Signal for transition detection
    signal = dVdI if dVdI is not None and not np.all(np.isnan(dVdI)) else np.abs(V)
 
    def find_ic_in_direction(I_seg, signal_seg, direction_sign=1, span=10,
                               outlier_threshold=5.0, diff_threshold=0.001,
                               pre_jump_offset=0):
        """Locate Ic via a peak-weighted jump score in the signal.
 
        For each sliding window on the chosen polarity:
          1. MAD-based outlier rejection (same as before).
          2. Build normalised weights from proximity to the global peak
             of |signal| on this polarity:
                 w_i = |s_i| / max|s|   ∈ [0, 1]
             so points near the largest dV/dI (or |V|) peak dominate.
          3. Weighted step:
                 δ_i = |s_{i+1}·w_{i+1} − s_i·w_i|
             A true SC→normal (or reverse) transition produces a large
             rise/fall of dV/dI *near the peak*, so those steps get both
             a large |Δs| and large weights → highest score.
          4. Sum δ_i (optionally only those above diff_threshold) and pick
             the window with the maximum score.  Points are ordered by
             increasing |I| so the SC branch is at low indices; Ic is
             taken at (best_centre − pre_jump_offset), still in the SC
             state (default offset 3 points).  Correct for both polarities
             and both F/B sweeps (switching and retrapping).
 
        Weighting makes the detector much less sensitive to the absolute
        scale of dV/dI across temperatures, so a single span /
        diff_threshold works better over a multi-T set.
        """
        if len(I_seg) < 2 * span:
            # Too short for a robust jump search → let caller use fallback
            return np.nan
        if direction_sign > 0:
            mask = I_seg > 0
        else:
            mask = I_seg < 0
        if not np.any(mask):
            return np.nan
        I_dir = np.asarray(I_seg[mask], dtype=float)
        sig_dir = np.asarray(signal_seg[mask], dtype=float)

        # Run the sliding-window detector twice — once with |I| ascending
        # and once with |I| descending — then average.  An odd point count
        # makes the window centre land on neighbouring samples in the two
        # orientations; averaging removes that half-point bias so Ic and Ir
        # agree when the physical currents are equal.
        def _scan_once(I_arr, s_arr, ascending=True):
            order = np.argsort(np.abs(I_arr))
            if not ascending:
                order = order[::-1]
            I_o = I_arr[order]
            s_o = s_arr[order]
            peak = float(np.nanmax(np.abs(s_o)))
            if not np.isfinite(peak) or peak < 1e-30:
                peak = 1.0
            max_change = -1.0
            best_idx = None
            n = len(s_o)
            for i in range(max(n - span, 0)):
                window = s_o[i:i + span + 1]
                median = np.nanmedian(window)
                mad = np.nanmedian(np.abs(window - median))
                if not np.isfinite(mad) or mad == 0:
                    mad = 1e-10
                outliers = np.abs(window - median) > outlier_threshold * mad
                outliers = outliers | ~np.isfinite(window)
                clean = window[~outliers]
                if len(clean) < 3:
                    continue
                w = np.clip(np.abs(clean) / peak, 0.0, 1.0)
                weighted = clean * w
                deltas = np.abs(np.diff(weighted))
                if diff_threshold is not None and diff_threshold > 0:
                    deltas = deltas[deltas > diff_threshold]
                change = float(np.sum(deltas)) if len(deltas) else 0.0
                if change > max_change:
                    max_change = change
                    best_idx = i + span // 2
            if best_idx is None or max_change <= 0:
                return np.nan
            # Step toward SC: lower |I|
            # After ascending sort, SC is low index; after descending, high.
            off = max(0, int(pre_jump_offset))
            if ascending:
                bi = int(np.clip(best_idx - off, 0, len(I_o) - 1))
            else:
                bi = int(np.clip(best_idx + off, 0, len(I_o) - 1))
            return abs(float(I_o[bi]))

        v_asc = _scan_once(I_dir, sig_dir, ascending=True)
        v_dsc = _scan_once(I_dir, sig_dir, ascending=False)
        vals = [v for v in (v_asc, v_dsc) if v is not None and np.isfinite(v)]
        if not vals:
            return np.nan
        return float(np.mean(vals))
 
    # Overall Ic+ / Ic-
    # ic_window (ic_I_min / ic_I_max) applies only to the primary jump search.
    # The rho criterion always sees the full current range so the SC region
    # remains visible.
    sig_arr = np.asarray(signal, dtype=float)
    I_ic = I[ic_window]
    sig_ic = sig_arr[ic_window]
 
    V_arr = np.asarray(V, dtype=float)
 
    # ------------------------------------------------------------------
    # NEW: normalised-voltage (rho) criterion — used for the effective
    # Ic / Ir and as the fallback of the jump detector.
    #     rho(I) = V(I) / (I · R_N)
    # rho ≈ 0 in the SC state and ≈ 1 in the normal state at *every* T, so a
    # single dimensionless threshold works over the full temperature range.
    # ------------------------------------------------------------------
    def _ic_rho_criterion(I_seg, V_seg, direction_sign=1, frac=None):
        """Return (Ic_abs_A, method).
 
        method:
          'rho_crit'      — first |I| with rho > threshold (persistent)
          'rho_resistive' — already above threshold at the lowest valid |I|
                            (no SC state, T ≳ Tc)  → Ic = 0
          None            — not determinable (NaN returned)
        """
        frac = ic_rho_frac if frac is None else frac
        if not (np.isfinite(Rn_ohm) and Rn_ohm > 0):
            return np.nan, None
        I_seg = np.asarray(I_seg, dtype=float)
        V_seg = np.asarray(V_seg, dtype=float)
        # Map the requested polarity onto the positive axis
        s = 1.0 if direction_sign >= 0 else -1.0
        I_p, V_p = s * I_seg, s * V_seg
        m = (I_p > 0) & np.isfinite(I_p) & np.isfinite(V_p)
        if np.sum(m) < 2 * rho_persist:
            return np.nan, None
        o = np.argsort(I_p[m])
        i = I_p[m][o]
        v = V_p[m][o]
        v = median_filter(v, size=rho_smooth, mode='nearest')
 
        # Robust noise estimate of V from successive differences
        dv = np.diff(v)
        sigma = 1.4826 * np.median(np.abs(dv - np.median(dv))) / np.sqrt(2)
 
        rho = v / (i * Rn_ohm)
        thr = np.maximum(frac, rho_k_noise * sigma / (i * Rn_ohm))
        valid = i > rho_imin_frac * i.max()
        if not np.any(valid):
            return np.nan, None
        over = valid & (rho > thr)
 
        if rho[valid][0] > thr[valid][0]:
            return 0.0, 'rho_resistive'
        for j in np.flatnonzero(over):
            if np.all(over[j:j + rho_persist]):
                return float(i[j]), 'rho_crit'
        return np.nan, None
 
    def _resolve_ic(I_win, sig_win, I_full, V_full,
                     direction_sign, span, out_thr, d_thr,
                     pre_jump_offset=0, force_rho=False):
        """Jump-based Ic inside the ic_I_min/max window; fallback = rho criterion
        on the *full* (unrestricted) data.
 
        Returns (Ic_abs_A, method) where method is
          None             — jump detector (dV/dI jump)
          'rho_crit'       — rho > ic_rho_frac criterion
          'rho_resistive'  — already resistive at lowest |I| (Ic = 0)
 
        If force_rho is True the jump layer is skipped and only the rho
        criterion is used (used when the setpoint is outside --ic-dvdi-range).
        """
        I_win = np.asarray(I_win, dtype=float)
        sig_win = np.asarray(sig_win, dtype=float)
        I_full = np.asarray(I_full, dtype=float)
        V_full = np.asarray(V_full, dtype=float)
 
        # --- layer 1: jump search (windowed) ---
        if (not force_rho) and len(I_win) > 0:
            val = find_ic_in_direction(
                I_win, sig_win, direction_sign=direction_sign,
                span=span, outlier_threshold=out_thr, diff_threshold=d_thr,
                pre_jump_offset=pre_jump_offset,
            )
            if val is not None and np.isfinite(val):
                return float(val), None
 
        # --- layer 2: rho-criterion fallback (unrestricted data) ---
        if len(I_full) == 0:
            return np.nan, None
        fb, method = _ic_rho_criterion(I_full, V_full, direction_sign=direction_sign)
        if fb is not None and np.isfinite(fb):
            return float(fb), method
 
        return np.nan, None
 
    results['Ic_fallback'] = {}

    # Branch masks (full data for fallbacks / effective; window for jump)
    if is_bf:
        fwd = branch == "forward"
        bwd = branch == "backward"
        fwd_win = fwd & ic_window
        bwd_win = bwd & ic_window
    else:
        fwd = bwd = fwd_win = bwd_win = None

    # ------------------------------------------------------------------
    # Effective Ic / Ir ALWAYS from the rho criterion (unrestricted I).
    # When use_jump_ic is False (no --ic-dvdi-range membership), this is
    # the *only* critical-current evaluation performed — the jump
    # detector is skipped entirely to save time.
    # ------------------------------------------------------------------
    if is_bf:
        ic_eff, fb_ie = _ic_rho_criterion(I[fwd], V_arr[fwd], direction_sign=1)
        ir_eff, fb_re = _ic_rho_criterion(I[bwd], V_arr[bwd], direction_sign=1)
        results['Ic_eff+_f_mA'] = ic_eff * 1000 if np.isfinite(ic_eff) else np.nan
        results['Ir_eff+_b_mA'] = ir_eff * 1000 if np.isfinite(ir_eff) else np.nan
        results['Ic_eff_method'] = fb_ie
        results['Ir_eff_method'] = fb_re
    else:
        ic_eff, fb_ie = _ic_rho_criterion(I, V_arr, direction_sign=1)
        results['Ic_eff+_f_mA'] = ic_eff * 1000 if np.isfinite(ic_eff) else np.nan
        results['Ir_eff+_b_mA'] = np.nan
        results['Ic_eff_method'] = fb_ie
        results['Ir_eff_method'] = None

    if not use_jump_ic:
        # No dV/dI jump search: only effective quantities are defined.
        results['Ic+_f_mA'] = np.nan
        results['Ic-_f_mA'] = np.nan
        results['Ic+_b_mA'] = np.nan
        results['Ic-_b_mA'] = np.nan
        results['Ic_definition'] = 'rho_eff'
    elif is_bf:
        Ic_plus_fwd, fb_pf = _resolve_ic(
            I[fwd_win], sig_arr[fwd_win],
            I[fwd], V_arr[fwd],
            1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )
        Ic_minus_fwd, fb_mf = _resolve_ic(
            I[fwd_win], sig_arr[fwd_win],
            I[fwd], V_arr[fwd],
            -1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )
        Ic_plus_bwd, fb_pb = _resolve_ic(
            I[bwd_win], sig_arr[bwd_win],
            I[bwd], V_arr[bwd],
            1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )
        Ic_minus_bwd, fb_mb = _resolve_ic(
            I[bwd_win], sig_arr[bwd_win],
            I[bwd], V_arr[bwd],
            -1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )

        results['Ic+_f_mA'] = Ic_plus_fwd * 1000 if np.isfinite(Ic_plus_fwd) else np.nan
        results['Ic-_f_mA'] = Ic_minus_fwd * 1000 if np.isfinite(Ic_minus_fwd) else np.nan
        results['Ic+_b_mA'] = Ic_plus_bwd * 1000 if np.isfinite(Ic_plus_bwd) else np.nan
        results['Ic-_b_mA'] = Ic_minus_bwd * 1000 if np.isfinite(Ic_minus_bwd) else np.nan
        results['Ic_fallback'].update({
            'Ic+_f_mA': fb_pf,
            'Ic-_f_mA': fb_mf,
            'Ic+_b_mA': fb_pb,
            'Ic-_b_mA': fb_mb,
        })
        results['Ic_definition'] = 'jump_dvdi'
    else:
        # Uni-directional: report +/- on the single sweep as _f for convenience
        Ic_plus, fb_p = _resolve_ic(
            I_ic, sig_ic, I, V_arr,
            1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )
        Ic_minus, fb_m = _resolve_ic(
            I_ic, sig_ic, I, V_arr,
            -1, ic_span, outlier_thresh, diff_threshold,
            pre_jump_offset=pre_jump_offset, force_rho=False,
        )
        results['Ic+_f_mA'] = Ic_plus * 1000 if np.isfinite(Ic_plus) else np.nan
        results['Ic-_f_mA'] = Ic_minus * 1000 if np.isfinite(Ic_minus) else np.nan
        results['Ic+_b_mA'] = np.nan
        results['Ic-_b_mA'] = np.nan
        results['Ic_fallback'].update({
            'Ic+_f_mA': fb_p, 'Ic-_f_mA': fb_m,
        })
        results['Ic_definition'] = 'jump_dvdi'

    # Jc from switching current Ic+_f (effective Jc is Jc_eff_kA/cm2)
    ic_for_jc = results.get('Ic+_f_mA', np.nan)
    results['Jc_kA/cm2'] = (
        ic_for_jc / (area_um2 * 1e-2)
        if np.isfinite(ic_for_jc) and area_um2 and area_um2 > 0
        else np.nan
    )
 
    # Ic * R_N  (switching Ic+_f) and effective counterparts
    ic_sw = results.get('Ic+_f_mA', np.nan)
    ic_eff_mA = results.get('Ic_eff+_f_mA', np.nan)
    rn_m = results.get('Rn_mean_mOhm', np.nan)
    results['IcRn_mV'] = (
        ic_sw * rn_m * 1e-3
        if np.isfinite(ic_sw) and np.isfinite(rn_m) else np.nan
    )
    results['Jc_eff_kA/cm2'] = (
        ic_eff_mA / (area_um2 * 1e-2)
        if np.isfinite(ic_eff_mA) and area_um2 and area_um2 > 0
        else np.nan
    )
    results['IcRn_eff_mV'] = (
        ic_eff_mA * rn_m * 1e-3
        if np.isfinite(ic_eff_mA) and np.isfinite(rn_m) else np.nan
    )
    results['JcRn_V/m2'] = (
        results['Jc_kA/cm2'] * rn_m * 1e-4
        if np.isfinite(results.get('Jc_kA/cm2', np.nan)) and np.isfinite(rn_m)
        else np.nan
    )
 
    # === Advanced Analysis (Stewart–McCumber, C, ω_p, Q) ===
    # Requires bidirectional data (forward + backward).
    # Ir/Ic = (4/π) / sqrt(β_c)  →  β_c = [(4/π)(Ic/Ir)]²
    # β_c = (2e/ℏ) Ic Rn² C     →  C = β_c ℏ / (2e Ic Rn²)
    # ω_p = sqrt(2e Ic / (ℏ C)),  f_p = ω_p/(2π),  Q = sqrt(β_c)
    if advanced:
        if is_bf:
            asym_fwd = 100 * (
                (abs(results.get('Ic+_f_mA', np.nan)) - abs(results.get('Ic-_b_mA', np.nan)))
                / (abs(results.get('Ic+_f_mA', np.nan)) + abs(results.get('Ic-_b_mA', np.nan)))
            ) if (
                np.isfinite(results.get('Ic+_f_mA', np.nan))
                and np.isfinite(results.get('Ic-_b_mA', np.nan))
                and (abs(results.get('Ic+_f_mA', 0)) + abs(results.get('Ic-_b_mA', 0))) > 0
            ) else np.nan
            results['Diode_Efficiency_%'] = asym_fwd
 
        _e = 1.602176634e-19
        _hbar = 1.054571817e-34
 
        def _stewart_mccumber(Ic_mA, Ir_mA, Rn_mOhm, area_um2_):
            """Return dict of beta_c, C_uF/cm2, f_p_GHz, Q; NaN if incomplete."""
            out = {
                'beta_c': np.nan, 'C_uF/cm2': np.nan,
                'f_p_GHz': np.nan, 'Q': np.nan,
            }
            # NEW: Ic must be > 0 (rho criterion can return Ic = 0 near Tc)
            if not (np.isfinite(Ic_mA) and abs(Ic_mA) > 1e-12
                    and np.isfinite(Ir_mA) and abs(Ir_mA) > 1e-12
                    and np.isfinite(Rn_mOhm) and Rn_mOhm > 0):
                return out
            Ic_A = abs(float(Ic_mA)) * 1e-3
            Ir_A = abs(float(Ir_mA)) * 1e-3
            Rn = float(Rn_mOhm) * 1e-3  # Ohm
            beta_c = (4.0 * Ic_A / (np.pi * Ir_A)) ** 2
            out['beta_c'] = beta_c
            out['Q'] = float(np.sqrt(beta_c))
            # C from β_c = (2e/ℏ) Ic Rn² C
            C = beta_c * _hbar / (2.0 * _e * Ic_A * Rn ** 2)  # Farad
            if area_um2_ is None or not np.isfinite(area_um2_) or area_um2_ <= 0:
                out['C_uF/cm2'] = np.nan
            else:
                area_cm2 = float(area_um2_) * 1e-8
                out['C_uF/cm2'] = (C * 1e6) / area_cm2
            # plasma frequency
            if C > 0 and np.isfinite(C):
                omega_p = np.sqrt(2.0 * _e * Ic_A / (_hbar * C))
                out['f_p_GHz'] = float(omega_p / (2.0 * np.pi) / 1e9)
            return out
 
        Rn_m = results.get('Rn_mean_mOhm', np.nan)
        area_ok = area_um2 is not None and np.isfinite(area_um2) and area_um2 > 0
 
        if is_bf:
            # From jump/rho-fallback Ic+_f and retrapping Ic+_b
            sm = _stewart_mccumber(
                results.get('Ic+_f_mA', np.nan),
                results.get('Ic+_b_mA', np.nan),
                Rn_m, area_um2 if area_ok else None,
            )
            results['beta_c'] = sm['beta_c']
            results['Q'] = sm['Q']
            results['C_uF/cm2'] = sm['C_uF/cm2']
            results['f_p_GHz'] = sm['f_p_GHz']
 
            # From effective Ic / Ir
            sm_e = _stewart_mccumber(
                results.get('Ic_eff+_f_mA', np.nan),
                results.get('Ir_eff+_b_mA', np.nan),
                Rn_m, area_um2 if area_ok else None,
            )
            results['beta_c_eff'] = sm_e['beta_c']
            results['Q_eff'] = sm_e['Q']
            results['C_eff_uF/cm2'] = sm_e['C_uF/cm2']
            results['f_p_eff_GHz'] = sm_e['f_p_GHz']
 
            if not area_ok:
                warnings.warn(
                    "--advanced capacitance density (C_uF/cm2) requires a positive "
                    "--area (µm²); leaving C_* as NaN.",
                    UserWarning, stacklevel=2,
                )
        set_paper_style()
 
        result = analyze_didv(
            data,
            smooth_window=21,
            sc_voltage_threshold_mV=0.1,
            peak_prominence_rel=0.15,
        )
 
        # Store gap / MAR info for logs
        gap_v = result.get("gap_V_mV", np.nan)
        delta = result.get("Delta_meV", np.nan)
        peaks = result.get("peaks_V_mV", [])
        results["gap_V_mV"] = float(gap_v) if gap_v is not None and np.isfinite(gap_v) else np.nan
        results["Delta_meV"] = float(delta) if delta is not None and np.isfinite(delta) else np.nan
        results["peaks_V_mV"] = list(peaks) if peaks is not None else []
 
        if not advanced_quiet:
            gv = results["gap_V_mV"]
            dm = results["Delta_meV"]
            print(f"Gap voltage: {gv:.3f} mV" if np.isfinite(gv) else "Gap voltage: nan")
            print(f"Gap energy Δ: {dm:.3f} meV" if np.isfinite(dm) else "Gap energy Δ: nan")
            print(f"All peaks (n=1,2,...): {results['peaks_V_mV']} mV")
 
        fig, axes = plt.subplots(1, 2, figsize=(17/2.54, 6/2.54), constrained_layout=True)
        plot_didv(result, ax=axes[0])
        if result.get("gap_V_mV") is not None and np.isfinite(result["gap_V_mV"]):
            plot_didv(
                result, ax=axes[1],
                xlim=(-result["gap_V_mV"] * 1.5, result["gap_V_mV"] * 1.5),
            )
 
        out_dir = advanced_outdir if advanced_outdir else "."
        os.makedirs(out_dir, exist_ok=True)
        didv_path = os.path.join(out_dir, "didv_gap.pdf")
        fig.savefig(didv_path, bbox_inches="tight")
        plt.close(fig)
        results["didv_plot"] = didv_path
        if not advanced_quiet:
            print(f"Saved dI/dV gap plot → {didv_path}")
    return results


# ==================================================================
# Generic "zoom-in" helpers
#
# These are plot-type agnostic display helpers: they work with any
# analyze_*/plot_* pair, not just R(T). They never touch the analysis
# functions above -- they just call an existing plot_* function again
# with the x-axis (and matching y-axis) restricted to a sub-range.
# ==================================================================

def _autoscale_y_to_xrange(ax, x, y, xmin, xmax, pad_frac=0.1):
    """Rescale an Axes' y-limits to fit only the data whose x falls
    inside [xmin, xmax]. Purely cosmetic helper used by zoom panels."""
    mask = (x >= xmin) & (x <= xmax)
    if not np.any(mask):
        return
    ymin, ymax = float(np.min(y[mask])), float(np.max(y[mask]))
    span = ymax - ymin if ymax > ymin else (abs(ymax) if ymax else 1.0)
    pad = pad_frac * span
    ax.set_ylim(ymin - pad, ymax + pad)

def plot_zoomed(plot_func, data, x_key, y_key, xlim, ax=None,
                 autoscale_y=True, y_pad_frac=0.1, **plot_kwargs):
    """Draw `data` with `plot_func` restricted to a given x-range.

    This is the building block for "zoomed-in" figures (e.g. around
    Tc or T_CDW for an R(T) curve): it just calls an existing plot_*
    function (e.g. `plot_RT`) and then narrows the x-limits, rescaling
    the y-axis to fit only the data that remains visible.

    Parameters
    ----------
    plot_func : callable
        Any plot_* function with signature plot_func(data, ax=..., **kwargs),
        e.g. `plot_RT`.
    data : dict
        Output of the matching analyze_* function (e.g. `analyze_RT`).
    x_key, y_key : str
        Keys in `data` holding the x/y arrays. Only used to compute
        sensible y-limits for the zoom window (e.g. 'T'/'R' for R(T));
        never used by the analysis itself.
    xlim : (float, float)
        (xmin, xmax) window to zoom into, e.g. (4, 10) to zoom around
        a 7 K transition.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (e.g. one panel of a bigger figure). A new
        standalone figure/axes is created if omitted.
    autoscale_y : bool
        If True, the y-axis is rescaled to fit only the data inside
        `xlim` (instead of inheriting the full-range y-limits).
    y_pad_frac : float
        Fractional padding added above/below the autoscaled y-range.
    **plot_kwargs :
        Forwarded to `plot_func` (color, label, show_errorbars, ...).

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots()

    plot_func(data, ax=ax, **plot_kwargs)
    ax.set_xlim(*xlim)

    if autoscale_y:
        x = np.asarray(data[x_key])
        y = np.asarray(data[y_key])
        _autoscale_y_to_xrange(ax, x, y, *xlim, pad_frac=y_pad_frac)

    if created_fig:
        fig.tight_layout()

    return ax

# ==================================================================
# Linear fit helpers — generic analysis + display
#
# `fit_linear` is pure analysis (no matplotlib). It works for any
# analyze_* data dict, not just R(T): the same function will serve an
# Ohmic I(V) region check later.  `fit_linear_RT` is a thin R(T)-
# specific wrapper that picks the right keys. `plot_linear_fit` is
# the matching display helper: it overlays the fitted line on an
# existing Axes, extrapolated across the *full current x-limits* of
# that Axes (not just the fit window). That extrapolation is the key
# feature: fit R(T) in a clean normal-state window, then overlay onto
# a zoom around T_CDW — the CDW onset appears as a deviation from the
# straight line.
# ==================================================================

def fit_linear(data, x_key, y_key, x_range, err_key=None, weighted=True,
                branch=None):
    """Fit y = slope*x + intercept over a window of x.

    Parameters
    ----------
    data : dict
        An analyze_* output dict (e.g. from `analyze_RT`).
    x_key, y_key : str
        Keys in `data` holding the x/y arrays to fit, e.g. 'T'/'R'.
    x_range : (float, float)
        (xmin, xmax) window over which to perform the fit.
    err_key : str, optional
        Key in `data` holding the y-error array (e.g. 'dR'), used
        for inverse-sigma weighting if `weighted=True`.
    weighted : bool
        If True and `err_key` is given, weight each point by 1/dR,
        skipping any points with dR <= 0 or NaN. Falls back to an
        unweighted fit if no usable errors are found.
    branch : str, optional
        If `data` has a 'branch' entry (e.g. 'cooldown'/'warmup' from
        `analyze_RT`) and you want to fit only one of them, name it
        here. None uses all points in `x_range` regardless of branch.

    Returns
    -------
    dict with keys:
        'slope'          : float, fit slope (Ohm/K for R(T))
        'slope_err'      : float, 1-sigma uncertainty on slope
        'intercept'      : float, fit intercept (y at x=0, i.e. R(T=0))
        'intercept_err'  : float, 1-sigma uncertainty on intercept
        'n_points'       : int, number of points used in the fit
        'x_range'        : (float, float), the window actually used
        'x_fit', 'y_fit' : ndarrays of the x, y data points used
        'poly'           : numpy.poly1d, callable as poly(x) -> predicted y
    """
    x = np.asarray(data[x_key], dtype=float)
    y = np.asarray(data[y_key], dtype=float)

    mask = (x >= x_range[0]) & (x <= x_range[1]) & ~np.isnan(x) & ~np.isnan(y)
    if branch is not None and "branch" in data:
        mask &= (np.asarray(data["branch"]) == branch)

    x_fit, y_fit = x[mask], y[mask]
    if len(x_fit) < 2:
        raise ValueError(
            f"Not enough points in range {x_range} to fit a line "
            f"(found {len(x_fit)}). Check --fit-range and --fit-branch."
        )

    w = None
    if weighted and err_key is not None and err_key in data:
        dy = np.asarray(data[err_key], dtype=float)[mask]
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(dy > 0, 1.0 / dy, 0.0)
        if not np.any(w > 0):
            w = None  # no usable errors -> fall back to unweighted

    coeffs, cov = np.polyfit(x_fit, y_fit, deg=1, w=w, cov=True)
    slope, intercept = coeffs
    slope_err, intercept_err = np.sqrt(np.diag(cov))

    return {
        "slope":          float(slope),
        "slope_err":      float(slope_err),
        "intercept":      float(intercept),
        "intercept_err":  float(intercept_err),
        "n_points":       int(np.sum(mask)),
        "x_range":        tuple(x_range),
        "x_fit":          x_fit,
        "y_fit":          y_fit,
        "poly":           np.poly1d(coeffs),
    }

def fit_linear_RT(data, T_range, weighted=True, branch=None):
    """Linear fit of R(T) over a temperature window.

    Convenience wrapper around `fit_linear` that picks the right
    keys ('T', 'R', 'dR') for an `analyze_RT` output dict.

    Typical uses:
      - Fit the normal-state region just above Tc to verify Ohmic
        behaviour and read off the residual resistance R(T→0).
      - Fit a clean region away from T_CDW, then extrapolate the
        result onto a zoom panel around the transition to make the
        CDW onset visible as a deviation from the fitted line.

    Parameters
    ----------
    data : dict
        Output of `analyze_RT`.
    T_range : (float, float)
        (Tmin, Tmax) temperature window for the fit (in K).
    weighted : bool
        Weight each point by 1/dR (inverse-sigma). Recommended: the
        calibration-current points at the start of the run have much
        larger dR than the actual measurement points, so weighting
        prevents them from biasing the fit even if skip_points is not
        set large enough.
    branch : {'cooldown', 'warmup', None}
        Restrict the fit to one branch. Useful if cooldown and warmup
        show a hysteretic offset near a transition: fitting only one
        branch gives a cleaner baseline.

    Returns
    -------
    dict — see `fit_linear` for the full key list.
    """
    return fit_linear(data, x_key="T", y_key="R", x_range=T_range,
                       err_key="dR", weighted=weighted, branch=branch)

# ==================================================================
# Superconducting transition temperature
# ==================================================================

def analyze_dRdT_RT(data):
    """Compute dR/dT and determine Tc from the maximum dR/dT.

    The derivative is calculated independently for each branch when
    branch information is available.

    Parameters
    ----------
    data : dict
        Output of analyze_RT().

    Returns
    -------
    dict
        'dRdT' :
            dR/dT evaluated at the original data points.

        'Tc_branches' :
            Dictionary containing Tc from max(dR/dT) for each branch.

        'Tc' :
            Mean Tc of all valid branches.

        'T_max_dRdT' :
            Temperature corresponding to max(dR/dT) for each branch.

        'max_dRdT' :
            Maximum derivative for each branch.
    """
    T = np.asarray(data["T"], dtype=float)
    R = np.asarray(data["R"], dtype=float)

    dRdT = np.full(T.shape, np.nan, dtype=float)

    if "branch" in data:
        branches = (
            ("cooldown", data["branch"] == "cooldown"),
            ("warmup", data["branch"] == "warmup"),
        )
    else:
        branches = (
            ("all", np.ones(T.shape, dtype=bool)),
        )

    Tc_branches = {}
    T_max_dRdT = {}
    max_dRdT = {}

    for branch_name, branch_mask in branches:

        idx = np.flatnonzero(
            branch_mask
            & np.isfinite(T)
            & np.isfinite(R)
        )

        if len(idx) < 2:
            continue

        T_branch = T[idx]
        R_branch = R[idx]

        # Sort by temperature so the derivative is evaluated with
        # increasing temperature.
        order = np.argsort(T_branch)

        T_sorted = T_branch[order]
        R_sorted = R_branch[order]

        # Repeated temperature values can occur in real measurements.
        # Average R at identical T values before differentiating.
        T_unique, inverse = np.unique(
            T_sorted,
            return_inverse=True,
        )

        if len(T_unique) < 2:
            continue

        R_sum = np.bincount(
            inverse,
            weights=R_sorted,
        )

        R_count = np.bincount(inverse)

        R_unique = R_sum / R_count

        # Numerical derivative dR/dT.
        derivative = np.gradient(
            R_unique,
            T_unique,
        )

        # Put the derivative back onto the original data points.
        dRdT[idx] = np.interp(
            T_branch,
            T_unique,
            derivative,
        )

        # Tc = temperature at maximum dR/dT.
        i_max = int(np.nanargmax(derivative))

        Tc_value = float(T_unique[i_max])
        maximum_derivative = float(derivative[i_max])

        Tc_branches[branch_name] = Tc_value
        T_max_dRdT[branch_name] = Tc_value
        max_dRdT[branch_name] = maximum_derivative

    valid_tc = list(Tc_branches.values())

    if valid_tc:
        Tc = float(np.mean(valid_tc))
    else:
        Tc = None

    return {
        "dRdT": dRdT,
        "Tc_branches": Tc_branches,
        "Tc": Tc,
        "T_max_dRdT": T_max_dRdT,
        "max_dRdT": max_dRdT,
    }

def plot_dRdT_RT(
    data,
    drdt_data,
    ax,
    show_branches=False,
    branch_colors=None,
    label=None,
    color="tab:green",
    linewidth=1.2,
):
    """Plot dR/dT on a secondary y-axis of an R(T) plot.

    Parameters
    ----------
    data : dict
        Output of analyze_RT().

    drdt_data : dict
        Output of analyze_dRdT_RT().

    ax : matplotlib.axes.Axes
        Main R(T) axes.

    show_branches : bool
        If True, plot cooldown and warmup derivatives separately.

    branch_colors : dict, optional
        Colors used for cooldown/warmup.

    label : str, optional
        Dataset label.

    color : str
        Derivative color when branches are not shown.

    linewidth : float
        Line width of derivative curve.

    Returns
    -------
    matplotlib.axes.Axes
        The secondary derivative axis.
    """
    ax_drdt = ax.twinx()

    T = np.asarray(data["T"], dtype=float)
    dRdT = np.asarray(drdt_data["dRdT"], dtype=float)

    if show_branches and "branch" in data:

        colors = branch_colors or _default_RT_branch_colors()

        for branch_name in ("cooldown", "warmup"):

            mask = (
                (data["branch"] == branch_name)
                & np.isfinite(T)
                & np.isfinite(dRdT)
            )

            if not np.any(mask):
                continue

            branch_label = (
                f"{label} dR/dT ({branch_name})"
                if label
                else f"dR/dT ({branch_name})"
            )

            ax_drdt.plot(
                T[mask],
                dRdT[mask],
                "-",
                color=colors[branch_name],
                linewidth=linewidth,
                label=branch_label,
            )

    else:

        mask = (
            np.isfinite(T)
            & np.isfinite(dRdT)
        )

        derivative_label = (
            f"{label} dR/dT"
            if label
            else r"$dR/dT$"
        )

        ax_drdt.plot(
            T[mask],
            dRdT[mask],
            "-",
            color="r",
            linewidth=linewidth,
            label=derivative_label,
        )

    ax_drdt.set_ylabel(
        r"$dR/dT$ ($\Omega$/K)"
    )

    # Keep the derivative axis synchronized with the R(T) x-axis.
    ax_drdt.set_xlim(ax.get_xlim())

    # Combine R(T) and dR/dT legends.
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax_drdt.get_legend_handles_labels()

    if handles1 or handles2:
        # one combined legend on the twin axis (drawn above the dR/dT curve);
        # drop the R(T)-only legend so the two do not overlap
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax_drdt.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="upper right",
            frameon=False,
            fontsize=7,
        )

    return ax_drdt

def _find_Tc_crossing(T_sorted, R_sorted, R_threshold):
    """Find T where R crosses R_threshold upward (SC → normal state).

    Operates on arrays already sorted by ascending T. Returns Tc
    rounded to 0.1 K, or None if no crossing is found.

    When noise causes multiple crossings (e.g. R flickering around
    zero in the SC state), the *highest-T* crossing is returned --
    that is the physical SC→normal transition, not a noise spike.
    """
    below = R_sorted < R_threshold
    # Indices where R goes from below to above threshold as T increases
    crossings = np.where(below[:-1] & ~below[1:])[0]
    if len(crossings) == 0:
        return None
    # Highest-T crossing = last entry in ascending-T-sorted array
    i = crossings[-1]
    T1, T2 = float(T_sorted[i]), float(T_sorted[i + 1])
    R1, R2 = float(R_sorted[i]), float(R_sorted[i + 1])
    if R2 == R1:
        Tc = (T1 + T2) / 2.0
    else:
        Tc = T1 + (T2 - T1) * (R_threshold - R1) / (R2 - R1)
    return round(Tc, 1)

def find_Tc_RT(data, criterion=0.5, T_normal_range=None):
    """Determine the superconducting transition temperature Tc from R(T).

    Tc is defined as the temperature at which R drops to `criterion`
    times the normal-state resistance R_normal. The crossing is found
    by linear interpolation between consecutive data points, giving
    0.1 K precision.

    If branch information is present ('cooldown' / 'warmup'), Tc is
    computed independently for each branch and the mean is reported.

    Common `criterion` values used in the literature:
      0.9  →  onset  (resistance just starts to drop)
      0.5  →  midpoint (default, most widely reported)
      0.1  →  near-zero (resistance almost fully suppressed)

    Parameters
    ----------
    data : dict
        Output of `analyze_RT`.
    criterion : float
        Fraction of R_normal that defines Tc (default 0.5).
    T_normal_range : (float, float), optional
        Temperature window (K) over which to compute the mean
        normal-state R, e.g. (8, 20) for NbSe2 just above Tc.
        **Strongly recommended**: if omitted, R_normal falls back to
        the mean R in the top quartile of the measured T range, which
        is only appropriate if the measurement starts in the normal
        state at a temperature well above Tc.

    Returns
    -------
    dict with keys:
        'Tc'             : float or None, mean Tc across branches (K)
        'Tc_branches'    : dict mapping branch name → Tc (K) or None
        'criterion'      : float, the criterion fraction used
        'R_normal'       : float, normal-state R used for the threshold
        'R_threshold'    : float, criterion × R_normal
        'T_normal_range' : tuple or None, the range used for R_normal
        'n_normal_points': int, number of points used to compute R_normal
    """
    T = np.asarray(data["T"], dtype=float)
    R = np.asarray(data["R"], dtype=float)

    # ---- determine R_normal ----
    if T_normal_range is not None:
        mask_n = (T >= T_normal_range[0]) & (T <= T_normal_range[1])
        if not np.any(mask_n):
            raise ValueError(
                f"No data points found in T_normal_range {T_normal_range}. "
                f"Data spans {T.min():.1f}–{T.max():.1f} K."
            )
    else:
        # Fallback: top quartile of the measured T range
        T_cutoff = np.percentile(T, 75)
        mask_n = T >= T_cutoff
        warnings.warn(
            "T_normal_range not specified; using mean R in the top quartile "
            f"of the measured T range (T ≥ {T_cutoff:.1f} K) as R_normal. "
            "Pass T_normal_range=(Tmin, Tmax) for a reliable result.",
            UserWarning, stacklevel=2,
        )

    R_normal = float(np.mean(R[mask_n]))
    n_normal = int(np.sum(mask_n))
    R_threshold = criterion * R_normal

    # ---- find Tc per branch ----
    Tc_branches = {}

    if "branch" in data:
        branch_arr = np.asarray(data["branch"])
        for branch_name in ("cooldown", "warmup"):
            mask_b = branch_arr == branch_name
            if not np.any(mask_b):
                continue
            T_b = T[mask_b]
            R_b = R[mask_b]
            order = np.argsort(T_b)
            Tc_branches[branch_name] = _find_Tc_crossing(
                T_b[order], R_b[order], R_threshold
            )
    else:
        order = np.argsort(T)
        Tc_branches["all"] = _find_Tc_crossing(T[order], R[order], R_threshold)

    valid = [v for v in Tc_branches.values() if v is not None]
    Tc_mean = round(float(np.mean(valid)), 1) if valid else None

    return {
        "Tc":              Tc_mean,
        "Tc_branches":     Tc_branches,
        "criterion":       criterion,
        "R_normal":        R_normal,
        "R_threshold":     R_threshold,
        "T_normal_range":  T_normal_range,
        "n_normal_points": n_normal,
    }

def plot_linear_fit(fit, ax, x_range=None, color="k", ls="--", lw=1.0,
                     label=None, show_fit_window=True, **kwargs):
    """Overlay a linear fit produced by `fit_linear` / `fit_linear_RT`
    onto an existing Axes.
 
    The line is drawn (and optionally extrapolated) over `x_range`.
    By default `x_range` matches the *current x-limits of the Axes*,
    so if you call this on a zoom panel after `plot_zoomed`, the fit
    is automatically stretched across the full zoom window -- even if
    it was only computed over a narrower temperature range. That
    extrapolation is what makes a CDW bump (or any other deviation
    from Ohmic behaviour) stand out clearly against the fitted
    normal-state baseline.
 
    Parameters
    ----------
    fit : dict
        Output of `fit_linear` or `fit_linear_RT`.
    ax : matplotlib.axes.Axes
        Axes to draw on (must already exist with sensible x-limits if
        you rely on the default x_range behaviour).
    x_range : (float, float), optional
        Range over which to draw the line. Defaults to the current
        x-limits of `ax`.
    color : str
        Colour for the fit line and the shaded fit-window band.
        When only a single data colour is used in the plot, pass the
        same colour so the fit stays visually linked to the data.
        When cooldown/warmup branches are shown with *different*
        colours, pass a neutral colour (e.g. 'k') so the fit is not
        confused with either branch. The helper `_fit_color(show_branches,
        dataset_color)` encodes this rule and is used by the CLI runner.
    ls : str
        Line style (default: '--' dashed, distinguishes the fit from
        the data markers).
    lw : float
        Line width.
    label : str, optional
        Legend label. Auto-generates a "slope / intercept" string if
        not given.
    show_fit_window : bool
        If True, lightly shade the x-window that was actually used to
        compute the fit, making it easy to see how far the line is
        being extrapolated beyond the fitted region.
    **kwargs :
        Forwarded to ax.plot.
 
    Returns
    -------
    ax
    """
    if x_range is None:
        x_range = ax.get_xlim()
 
    x = np.linspace(x_range[0], x_range[1], 300)
    y = fit["poly"](x)
 
    if label is None:
        s, ds = fit["slope"], fit["slope_err"]
        b, db = fit["intercept"], fit["intercept_err"]
        label = (rf"linear fit: $\alpha={s:.3g}\pm{ds:.1g}$ $\Omega$/K, "
                  rf"$R_0={b:.3g}\pm{db:.1g}$ $\Omega$")
 
    ax.plot(x, y, ls=ls, lw=lw, color=color, marker="none", label=label, **kwargs)
 
    if show_fit_window:
        # Clip the shaded band to the axes' current x-limits before
        # calling axvspan. Without clipping, a fit range that extends
        # beyond the zoom window (e.g. fit over 12–300 K on a 2–20 K
        # panel) causes matplotlib to silently expand the x-axis to
        # fit the full span, de-zooming the panel and making the fit
        # line invisible. The clip ensures axvspan never draws outside
        # what is already visible; if the fit window doesn't intersect
        # the zoom at all, nothing is drawn.
        view_lo, view_hi = ax.get_xlim()
        span_lo = max(fit["x_range"][0], view_lo)
        span_hi = min(fit["x_range"][1], view_hi)
        if span_lo < span_hi:
            ax.axvspan(span_lo, span_hi, color=color, alpha=0.08, lw=0,
                        label="_nolegend_")
 
    return ax

def compute_RRR_RT(data, T_low, window=0.5):
    """Compute the Residual Resistance Ratio (RRR) from R(T) data.

    RRR = R(T_high) / R(T_low)

    T_high is the initial measurement temperature (rounded to the
    nearest integer K), already stored in data['T_ref'] by
    `analyze_RT`. T_low is a user-supplied temperature just above Tc
    (e.g. 8 K for NbSe2 with Tc ≈ 7 K), rounded to the nearest
    integer for display. R at each temperature is computed as the mean
    over a symmetric window of ±`window` K to average out noise.

    Parameters
    ----------
    data : dict
        Output of `analyze_RT`. Must contain 'T', 'R', 'T_ref',
        'R_ref' (all produced by analyze_RT automatically).
    T_low : float
        Temperature just above Tc for the denominator, e.g. 8.0.
        Rounded to the nearest integer for display purposes.
    window : float
        Half-width in K of the averaging window around T_low
        (default: 0.5 K). Increase if few points fall near T_low.

    Returns
    -------
    dict with keys:
        'RRR'        : float, R(T_high) / R(T_low)
        'R_high'     : float, R at T_high (= data['R_ref'])
        'R_low'      : float, mean R in [T_low - window, T_low + window]
        'T_high'     : int, rounded initial temperature (K)
        'T_low'      : int, rounded T_low (K)
        'n_pts_low'  : int, number of points used to compute R_low
    """
    T = np.asarray(data["T"], dtype=float)
    R = np.asarray(data["R"], dtype=float)

    T_low_rounded = int(round(float(T_low)))
    mask_low = np.abs(T - T_low_rounded) <= window
    if not np.any(mask_low):
        raise ValueError(
            f"No data points found within {window} K of T_low = {T_low_rounded} K "
            f"(data spans {T.min():.1f}–{T.max():.1f} K). "
            f"Try a larger --rrr-window."
        )

    R_low      = float(np.mean(R[mask_low]))
    n_pts_low  = int(np.sum(mask_low))
    R_high     = data["R_ref"]
    T_high     = data["T_ref"]

    return {
        "RRR":       R_high / R_low,
        "R_high":    R_high,
        "R_low":     R_low,
        "T_high":    T_high,
        "T_low":     T_low_rounded,
        "n_pts_low": n_pts_low,
    }

# ==========================================================================
# 3. ANALYSIS HELPERS for Hall and MG measurement
# ==========================================================================

def _trim_H_plateau(H, *arrays, min_plateau_pts=3, tol_frac=0.005):
    """Remove the constant-field plateau that the PPMS holds after reaching
    the target field, keeping only the first point at the plateau value.
 
    Strategy (from measurement notes): "when the final field value is
    reached for more than two consecutive points, the scan should finish
    at the first value reached."
 
    Parameters
    ----------
    H : array-like
        Field values in chronological order.
    *arrays : array-like
        Co-arrays to trim consistently with H.
    min_plateau_pts : int
        Minimum consecutive near-zero-ΔH points that define a plateau.
    tol_frac : float
        |ΔH| threshold as a fraction of the median active-sweep step.
 
    Returns
    -------
    tuple : (H_trimmed, *arrays_trimmed)
    """
    H_arr = np.asarray(H, dtype=float)
    n = len(H_arr)
    if n < min_plateau_pts + 1:
        return (H_arr,) + tuple(np.asarray(a) for a in arrays)
 
    dH = np.abs(np.diff(H_arr))
    active = dH[dH > dH.max() * 0.01]
    med_dH = float(np.median(active)) if len(active) else float(dH.max())
    if med_dH < 1e-12:
        med_dH = 1.0
    threshold = tol_frac * med_dH
 
    # Walk backward to find where the end-plateau begins
    plateau_start = n          # default: no plateau
    consec = 0
    for i in range(n - 1, 0, -1):
        if dH[i - 1] < threshold:
            consec += 1
        else:
            if consec >= min_plateau_pts:
                plateau_start = i + 1   # first index of plateau
            break
    else:
        if consec >= min_plateau_pts:
            plateau_start = n - consec
 
    if plateau_start < n:
        print(f"  [trim] removed {n - plateau_start} plateau point(s) "
              f"at H ≈ {H_arr[plateau_start]:.0f} Oe")
 
    sl = slice(0, plateau_start)
    return (H_arr[sl],) + tuple(np.asarray(a)[sl] for a in arrays)
 
def _interp_to_grid(H_raw, vals_raw, H_grid):
    """Sort H_raw and interpolate vals_raw onto H_grid."""
    order = np.argsort(H_raw)
    return np.interp(H_grid, H_raw[order], np.asarray(vals_raw)[order])
 
def _antisymmetrize(H_grid, rho):
    """Odd-in-H part: ρ^odd(H) = [ρ(+H) − ρ(−H)] / 2.
 
    H_grid must span both positive and negative values.  Returns
    (H_pos, rho_odd_pos, H_full, rho_odd_full) where H_full is the
    full ±H grid and rho_odd_full is antisymmetric by construction.
    """
    pos = H_grid > 0
    neg = H_grid < 0
    H_pos   = H_grid[pos]
    rho_pos = rho[pos]
    # |H| values and ρ values on the negative branch, ascending in |H|
    H_neg_abs = np.abs(H_grid[neg])[::-1]
    rho_neg   = rho[neg][::-1]
    rho_at_negH = np.interp(H_pos, H_neg_abs, rho_neg)
    rho_odd_pos = (rho_pos - rho_at_negH) / 2.0
    H_full       = np.concatenate([-H_pos[::-1],  H_pos])
    rho_odd_full = np.concatenate([-rho_odd_pos[::-1], rho_odd_pos])
    return H_pos, rho_odd_pos, H_full, rho_odd_full
 
def _symmetrize(H_grid, rho):
    """Even-in-H part: ρ^even(H) = [ρ(+H) + ρ(−H)] / 2."""
    pos = H_grid > 0
    neg = H_grid < 0
    H_pos   = H_grid[pos]
    rho_pos = rho[pos]
    H_neg_abs = np.abs(H_grid[neg])[::-1]
    rho_neg   = rho[neg][::-1]
    rho_at_negH = np.interp(H_pos, H_neg_abs, rho_neg)
    rho_even_pos = (rho_pos + rho_at_negH) / 2.0
    H_full        = np.concatenate([-H_pos[::-1],  H_pos])
    rho_even_full = np.concatenate([rho_even_pos[::-1], rho_even_pos])
    return H_pos, rho_even_pos, H_full, rho_even_full

# ==========================================================================
# 4. Main analysis function Hall and MG measurement
# ==========================================================================
def _detect_H_irr_from_phase(H_sorted, theta_sorted,
                               window=7, std_threshold=5.0,
                               min_normal_frac=0.9):
    """Detect H_irr from lock-in phase stability (legacy helper).

    Prefer ``_detect_H_irr`` which combines magnitude and phase.
    """
    n = len(H_sorted)
    if n < 2 * window + 2:
        return None
    valid = np.isfinite(theta_sorted)
    if not np.any(valid):
        return None
    local_std = np.full(n, np.inf)
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        vals = theta_sorted[lo:hi]
        finite_vals = vals[np.isfinite(vals)]
        if len(finite_vals) >= 3:
            local_std[i] = float(np.std(finite_vals))
    is_stable = local_std < std_threshold
    for i in range(n):
        if is_stable[i]:
            remaining = is_stable[i:]
            if np.mean(remaining) >= min_normal_frac:
                return float(H_sorted[i])
    return None


def _detect_H_irr(H_sorted, R_sorted=None, theta_sorted=None,
                  plateau_frac=0.90, min_normal_frac=0.85,
                  phase_window=7, phase_std_thresh=10.0,
                  smooth_pts=11, min_contrast=2.0,
                  min_normal_field_frac=0.15, min_normal_field_Oe=3000.0):
    """Robust irreversibility-field detection combining magnitude & phase.

    Primary criterion: smoothed |R| reaches plateau_frac of high-field median
    and stays there, *and* low-field |R| is clearly smaller (contrast).
    Secondary: phase rolling-std becomes quiet.

    Returns None (→ always-SC) when:
      * neither magnitude nor phase finds a normal-state region, or
      * a candidate H_irr leaves too little field range for a useful
        high-field fit (min_normal_field_frac of H_max, and at least
        min_normal_field_Oe).
    """
    n = len(H_sorted)
    if n < 10:
        return None

    H_max = float(np.nanmax(H_sorted)) if n else 0.0

    H_irr_mag = None
    if R_sorted is not None and np.any(np.isfinite(R_sorted)):
        R = np.asarray(R_sorted, dtype=float)
        k = max(3, int(smooth_pts) | 1)
        kernel = np.ones(k) / k
        R_pad = np.pad(R, (k // 2, k // 2), mode='edge')
        R_s = np.convolve(R_pad, kernel, mode='valid')
        if len(R_s) != n:
            R_s = R_s[:n]

        hi_mask = H_sorted >= 0.8 * H_max
        if not np.any(hi_mask):
            hi_mask = np.ones(n, dtype=bool)
        R_high = float(np.nanmedian(np.abs(R_s[hi_mask])))

        # Low-field reference (SC residual / noise floor)
        lo_mask = H_sorted <= 0.2 * H_max
        if not np.any(lo_mask):
            lo_mask = np.arange(n) < max(3, n // 10)
        R_low = float(np.nanmedian(np.abs(R_s[lo_mask])))

        # Require a real rise from low to high field — without it the
        # "plateau" is just a flat SC residual and must not be trusted.
        contrast_ok = (
            np.isfinite(R_high) and abs(R_high) >= 1e-30
            and (R_low < 1e-30 or (R_high / max(R_low, 1e-30)) >= min_contrast)
        )

        if contrast_ok:
            thresh = plateau_frac * abs(R_high)
            above = np.abs(R_s) >= thresh
            for i in range(n):
                if above[i] and np.mean(above[i:]) >= min_normal_frac:
                    H_irr_mag = float(H_sorted[i])
                    break

    H_irr_phase = None
    if theta_sorted is not None and np.any(np.isfinite(theta_sorted)):
        H_irr_phase = _detect_H_irr_from_phase(
            H_sorted, theta_sorted,
            window=phase_window,
            std_threshold=phase_std_thresh,
            min_normal_frac=min_normal_frac,
        )

    # Prefer phase when it says "no normal state" and magnitude alone
    # only found a candidate very near H_max (classic false positive
    # when the sample is still SC at the highest field).
    candidates = []
    if H_irr_mag is not None:
        candidates.append(H_irr_mag)
    if H_irr_phase is not None:
        candidates.append(H_irr_phase)

    if not candidates:
        return None

    if H_irr_mag is not None and H_irr_phase is not None:
        H_irr = max(H_irr_mag, H_irr_phase)
    elif H_irr_phase is not None:
        H_irr = H_irr_phase
    else:
        H_irr = H_irr_mag
        # Magnitude-only: reject if the normal-state window is tiny
        # (likely still SC; plateau was noise or a weak residual).
        normal_span = H_max - H_irr
        if (normal_span < min_normal_field_Oe
                or (H_max > 0 and normal_span / H_max < min_normal_field_frac)):
            return None

    # Final window-size check for any accepted candidate
    normal_span = H_max - H_irr
    if (normal_span < min_normal_field_Oe
            or (H_max > 0 and normal_span / H_max < min_normal_field_frac)):
        return None

    return H_irr

def analyze_hall_mr(fwd_source, bwd_source=None,
                     hall_n=1, mr_n=2, hall_col='R', mr_col='R',
                     current=1e-6,
                     t=1e-9, w=None, l=None,
                     V_cell_per_Z_A3=_BI2201_VCELL_PER_Z_A3,
                     fit_H_range_Oe=None,
                     rho_xx0_field_Oe=None,
                     ryx_fit_mode='normal',
                     T_label=None,
                     n_grid=500):
    """Full Hall and magnetoresistance analysis for one temperature scan.
 
    Implements: raw voltage → resistivity → antisymmetrize/symmetrize →
    linear R_H fit → n_H, p, µ_H, cot(θ_H) → ΔR/R₀ → modified Kohler.
 
    Physical note (Protocol v2, §2.2)
    ----------------------------------
    The antisymmetrization removes even-in-H contamination (contact
    misalignment).  It does NOT remove the Nernst signal (odd in H,
    like the Hall signal); verify T stability across the sweep and check
    for non-zero ρ_yx(H→0) as a Nernst diagnostic.
 
    How the final ρ_yx is obtained
    ------------------------------
    * If only a forward sweep is supplied: interpolate onto a common H grid,
      then antisymmetrize → ρ_yx^odd.
    * If both forward and backward sweeps are supplied: each sweep is first
      interpolated onto the *same* common H grid; the two ρ_yx grids are
      *averaged*, and only then is the average antisymmetrized.  Averaging
      first suppresses slow thermal drift.  Independently antisymmetrized
      fwd and bwd traces are also stored (``ryx_odd_fwd_full``,
      ``ryx_odd_bwd_full``) for hysteresis checks via
      ``plot_hall_antisym_fwd_bwd``.
 
    Parameters
    ----------
    fwd_source : str or dict
        Forward sweep (−Hmax→+Hmax): CSV path or dict from
        ``load_hall_mr_csv``.
    bwd_source : str or dict, optional
        Backward sweep (+Hmax→−Hmax).  When provided, fwd and bwd are
        averaged on the common H grid before symmetrization to suppress
        time-dependent thermal drift.
    hall_n : int
        LIA channel number for the Hall (transverse) voltage (1–3).
    mr_n : int
        LIA channel number for the longitudinal (MR) voltage.
    hall_col, mr_col : {'X', 'R'}
        Voltage channel: 'R' = magnitude (default); 'X' = in-phase.
    current : float
        Source current in Amperes.
    t : float
        Sample thickness in metres.  Required for ρ_yx = (V_y/I)·t.
    w : float, optional
        Sample width in metres.  Required for ρ_xx = (V_x/I)·(t·w/l).
        If None, ρ_xx = (V_x/I)·t  (sheet resistance × t).
    l : float, optional
        Voltage-probe separation in metres.
    V_cell_per_Z_A3 : float
        Unit-cell volume per Cu atom in Å³.  Default: Bi-2201 literature
        value (177.5 Å³).  Pull from your crystal's own characterisation
        for <25% precision on p.
    fit_H_range_Oe : (float, float), optional
        Positive-H window (Oe) for the linear R_H fit: R_H = ρ_yx^odd/B.
        Overrides the auto window from H_irr when supplied.
    rho_xx0_field_Oe : float
        Field (Oe) at which to evaluate ρ_xx for the µ_H denominator.
        Default: 0 (zero-field limit, appropriate in the normal state).
        If the sample is SC at H=0, set this to a field above H_irr(T).
        Always taken in the normal-state region when H_irr is known —
        independent of ryx_fit_mode.
    ryx_fit_mode : {'normal', 'full'}
        'normal' (default): fit ρ_yx only above H_irr (normal-state window
        shared with ρ_xx diagnostics).  If no normal state is found the
        Hall fit is skipped (always_sc).
        'full': fit ρ_yx over the entire positive-H range (or
        fit_H_range_Oe if given), even when the sample is SC at low field.
        Reliability checks still apply.  Quantities that mix ρ_yx and ρ_xx
        (µ_H, cot θ_H) still use ρ_xx evaluated in the normal regime.
    T_label : str or float, optional
        Temperature label; defaults to mean(Tsample).
    n_grid : int
        Points in the common H interpolation grid (default 500).
 
    Returns
    -------
    dict — keys described inline.
    """
    # ── 1. Load ────────────────────────────────────────────────────────────
    fwd = (fwd_source if isinstance(fwd_source, dict)
           else load_hall_mr_csv(fwd_source, hall_n, mr_n, hall_col, mr_col))
    bwd = None
    if bwd_source is not None:
        bwd = (bwd_source if isinstance(bwd_source, dict)
               else load_hall_mr_csv(bwd_source, hall_n, mr_n, hall_col, mr_col))
 
    # ── 2. Trim field plateaus ─────────────────────────────────────────────
    H_f, Vy_f, Vx_f, T_f, thH_f, thMR_f = _trim_H_plateau(
        fwd['H_Oe'], fwd['Vy_V'], fwd['Vx_V'], fwd['T_K'],
        fwd['theta_H_deg'], fwd['theta_MR_deg']
    )
    if bwd is not None:
        H_b, Vy_b, Vx_b, T_b, thH_b, thMR_b = _trim_H_plateau(
            bwd['H_Oe'], bwd['Vy_V'], bwd['Vx_V'], bwd['T_K'],
            bwd['theta_H_deg'], bwd['theta_MR_deg']
        )
 
    T_nominal = float(np.nanmean(T_f))
    if T_label is None:
        T_label = f"{T_nominal:.1f} K"
 
    # ── 3. Common H grid ───────────────────────────────────────────────────
    H_lo = float(np.nanmin(H_f))
    H_hi = float(np.nanmax(H_f))
    if bwd is not None:
        H_lo = max(H_lo, float(np.nanmin(H_b)))
        H_hi = min(H_hi, float(np.nanmax(H_b)))
    H_grid = np.linspace(H_lo, H_hi, n_grid)
 
    # ── 4. Resistivities ───────────────────────────────────────────────────
    geom_xx = t * (w / l) if (w is not None and l is not None) else t
    ryx_f = (Vy_f / current) * t
    rxx_f = (Vx_f / current) * geom_xx
 
    ryx_g_fwd = _interp_to_grid(H_f, ryx_f, H_grid)
    rxx_g_fwd = _interp_to_grid(H_f, rxx_f, H_grid)
    ryx_g = ryx_g_fwd.copy()
    rxx_g = rxx_g_fwd.copy()
 
    ryx_g_bwd = None
    rxx_g_bwd = None
    if bwd is not None:
        ryx_b = (Vy_b / current) * t
        rxx_b = (Vx_b / current) * geom_xx
        ryx_g_bwd = _interp_to_grid(H_b, ryx_b, H_grid)
        rxx_g_bwd = _interp_to_grid(H_b, rxx_b, H_grid)
        # Average first (suppresses thermal drift), then antisymmetrize below
        ryx_g = (ryx_g_fwd + ryx_g_bwd) / 2.0
        rxx_g = (rxx_g_fwd + rxx_g_bwd) / 2.0
 
    # ── 5. Antisymmetrize Hall, symmetrize MR ─────────────────────────────
    ryx_odd_fwd_full = None
    ryx_odd_bwd_full = None
    H_asym_fwd = H_asym_bwd = None
    rxx_even_fwd_full = None
    rxx_even_bwd_full = None
    H_sym_fwd = H_sym_bwd = None

    if np.any(H_grid < 0) and np.any(H_grid > 0):
        H_pos, ryx_odd_pos, H_asym, ryx_odd = _antisymmetrize(H_grid, ryx_g)
        H_pos, rxx_even_pos, H_sym,  rxx_even = _symmetrize(H_grid, rxx_g)
        _, _, H_asym_fwd, ryx_odd_fwd_full = _antisymmetrize(H_grid, ryx_g_fwd)
        _, _, H_sym_fwd,  rxx_even_fwd_full = _symmetrize(H_grid, rxx_g_fwd)
        if ryx_g_bwd is not None:
            _, _, H_asym_bwd, ryx_odd_bwd_full = _antisymmetrize(H_grid, ryx_g_bwd)
            _, _, H_sym_bwd,  rxx_even_bwd_full = _symmetrize(H_grid, rxx_g_bwd)
    else:
        warnings.warn(
            "H sweep does not cross zero; antisymmetrization not possible. "
            "Raw ρ_yx and ρ_xx are returned without symmetrization.",
            UserWarning, stacklevel=2
        )
        H_pos       = np.abs(H_grid)
        ryx_odd_pos = ryx_g
        H_asym      = H_grid
        ryx_odd     = ryx_g
        H_pos       = H_grid
        rxx_even_pos = rxx_g
        H_sym        = H_grid
        rxx_even     = rxx_g
 
    B_pos = H_pos * _HALL_Oe_to_T

    # ── 5b. Auto-detect H_irr (magnitude + phase) ──
    _user_supplied_fit_range  = fit_H_range_Oe is not None
    _user_supplied_rho_ref    = rho_xx0_field_Oe is not None and rho_xx0_field_Oe > 0

    always_sc = False

    pos_mask_f = H_f > 0
    if np.any(pos_mask_f):
        _H_det   = H_f[pos_mask_f]
        _ord_det = np.argsort(_H_det)
        _H_det_s = _H_det[_ord_det]
        _R_det_s = np.abs(Vx_f[pos_mask_f][_ord_det])
        _th_det_s = (thMR_f[pos_mask_f][_ord_det]
                     if not np.all(np.isnan(thMR_f)) else None)
        _thH_det_s = (thH_f[pos_mask_f][_ord_det]
                      if not np.all(np.isnan(thH_f)) else None)

        H_irr_detected = _detect_H_irr(
            _H_det_s, R_sorted=_R_det_s, theta_sorted=_th_det_s,
        )
        if H_irr_detected is None and _thH_det_s is not None:
            H_irr_detected = _detect_H_irr(
                _H_det_s, R_sorted=np.abs(Vy_f[pos_mask_f][_ord_det]),
                theta_sorted=_thH_det_s,
            )
    else:
        H_irr_detected = None
        warnings.warn(
            "No positive-H points available; cannot auto-detect H_irr. "
            "Pass --fit-H-range manually.",
            UserWarning, stacklevel=2
        )

    ryx_fit_mode = str(ryx_fit_mode).lower().strip()
    if ryx_fit_mode not in ('normal', 'full'):
        raise ValueError(
            f"ryx_fit_mode must be 'normal' or 'full', got {ryx_fit_mode!r}"
        )

    H_max_pos = float(H_pos.max()) if len(H_pos) > 0 else 0.0

    if not _user_supplied_fit_range:
        if ryx_fit_mode == 'normal':
            if H_irr_detected is not None:
                fit_H_range_Oe = (H_irr_detected, H_max_pos)
                print(f"  [auto] H_irr ≈ {H_irr_detected:.0f} Oe "
                      f"(magnitude+phase); "
                      f"ρ_yx fit range (normal) "
                      f"[{H_irr_detected:.0f}, {H_max_pos:.0f}] Oe")
            else:
                always_sc = True
                print(
                    f"\n  ⚠  No normal state detected across the entire "
                    f"measured field range — sample appears SC at all measured "
                    f"fields.  With ryx_fit_mode='normal', R_H cannot be "
                    f"extracted at T = {T_label}.\n"
                    f"  Raw ρ_yx and ρ_xx are still computed and returned "
                    f"for plotting.  Use --ryx-fit-mode full to force a "
                    f"full-range ρ_yx fit."
                )
        else:  # full
            fit_H_range_Oe = (0.0, H_max_pos)
            if H_irr_detected is None:
                always_sc = True
                print(
                    f"  [auto] No normal state detected (always_sc).  "
                    f"ryx_fit_mode='full' → ρ_yx fit over full positive-H "
                    f"range [0, {H_max_pos:.0f}] Oe."
                )
            else:
                print(f"  [auto] H_irr ≈ {H_irr_detected:.0f} Oe; "
                      f"ryx_fit_mode='full' → ρ_yx fit over "
                      f"[0, {H_max_pos:.0f}] Oe (not restricted to normal).")
    elif H_irr_detected is None:
        always_sc = True
        print(
            f"  ⚠  No normal state detected; user-supplied fit_H_range "
            f"{fit_H_range_Oe} will still be used for ρ_yx."
        )

    # ρ_xx reference field: ALWAYS preferred in the normal regime
    if not _user_supplied_rho_ref:
        if H_irr_detected is not None:
            rho_xx0_field_Oe = H_irr_detected
            print(f"  [auto] ρ_xx reference field set to H_irr = "
                  f"{H_irr_detected:.0f} Oe (normal regime)")
        elif not always_sc:
            rho_xx0_field_Oe = 0.0
        else:
            rho_xx0_field_Oe = None  # no reliable normal-state ρ_xx

    # Closest-to-H=0 *raw* data points (not interpolated) for hysteresis
    def _closest_to_zero_raw(H_arr, Vx, Vy, current, geom_xx, t_m):
        """Return (H_Oe, rxx_Ohm_m, ryx_Ohm_m) at the raw point nearest H=0."""
        if H_arr is None or len(H_arr) == 0:
            return np.nan, np.nan, np.nan
        H_arr = np.asarray(H_arr, dtype=float)
        Vx = np.asarray(Vx, dtype=float)
        Vy = np.asarray(Vy, dtype=float)
        finite = np.isfinite(H_arr)
        if not np.any(finite):
            return np.nan, np.nan, np.nan
        idx = int(np.nanargmin(np.abs(H_arr[finite])))
        # map back to original index
        finite_idx = np.where(finite)[0][idx]
        H0 = float(H_arr[finite_idx])
        rxx0 = float((Vx[finite_idx] / current) * geom_xx) if np.isfinite(Vx[finite_idx]) else np.nan
        ryx0 = float((Vy[finite_idx] / current) * t_m) if np.isfinite(Vy[finite_idx]) else np.nan
        return H0, rxx0, ryx0

    H0_fwd, rxx0_fwd, ryx0_fwd = _closest_to_zero_raw(
        H_f, Vx_f, Vy_f, current, geom_xx, t)
    if bwd is not None:
        H0_bwd, rxx0_bwd, ryx0_bwd = _closest_to_zero_raw(
            H_b, Vx_b, Vy_b, current, geom_xx, t)
    else:
        H0_bwd = rxx0_bwd = ryx0_bwd = np.nan
    dH0_abs = (abs(H0_fwd - H0_bwd)
               if np.isfinite(H0_fwd) and np.isfinite(H0_bwd) else np.nan)

    # ── 6–8. Derived quantities, fit, and summary ──────────────────────────
    R_H = R_H_err = RH_offset = np.nan
    n_H_m3 = n_H_cm3 = p = mu_H_SI = mu_H_cm2 = np.nan
    cot_theta_scalar = cot_theta_at_ref = H_ref_Oe = np.nan
    rxx_ref = np.nan
    ryx_at_ref_Ohm_m = np.nan
    fit_mask = np.zeros(len(H_pos), dtype=bool)

    with np.errstate(divide='ignore', invalid='ignore'):
        cot_theta = np.where(
            np.abs(ryx_odd_pos) > 1e-20,
            rxx_even_pos / np.abs(ryx_odd_pos),
            np.nan
        )

    # R_H fit: allowed whenever we have a fit window (normal or full mode)
    _do_RH_fit = (
        fit_H_range_Oe is not None
        or ryx_fit_mode == 'full'
        or not always_sc
    )
    if _do_RH_fit:
        # ── 6. R_H linear fit ─────────────────────────────────────────────
        if fit_H_range_Oe is not None:
            fit_mask = ((H_pos >= fit_H_range_Oe[0]) &
                        (H_pos <= fit_H_range_Oe[1]))
        else:
            fit_mask = np.ones(len(H_pos), dtype=bool)

        n_fit = int(np.sum(fit_mask))
        if n_fit < 2:
            print(
                f"  ⚠  fit_H_range_Oe={fit_H_range_Oe} gives only {n_fit} "
                f"point(s) — skipping R_H fit."
            )
        else:
            coeffs, cov = np.polyfit(
                B_pos[fit_mask], ryx_odd_pos[fit_mask], deg=1, cov=True
            )
            R_H       = float(coeffs[0])
            R_H_err   = float(np.sqrt(cov[0, 0]))
            RH_offset = float(coeffs[1])

            # Carrier density, doping
            if abs(R_H) > 1e-20:
                n_H_m3  = 1.0 / (_HALL_e * R_H)
                n_H_cm3 = n_H_m3 * 1e-6
                V_cell_m3 = V_cell_per_Z_A3 * _HALL_A3_to_m3
                p = abs(n_H_m3) * V_cell_m3 - 1.0

            # ρ_xx at reference field (ALWAYS normal-regime preference)
            if rho_xx0_field_Oe is not None:
                _ref_H = float(rho_xx0_field_Oe)
                rxx_ref = float(np.interp(_ref_H, H_pos, rxx_even_pos))
                if abs(rxx_ref) > 1e-20 and abs(R_H) > 1e-30:
                    mu_H_SI  = abs(R_H) / abs(rxx_ref)
                    mu_H_cm2 = mu_H_SI * 1e4
                else:
                    warnings.warn(
                        f"ρ_xx ≈ 0 at the reference field ({_ref_H:.0f} Oe) — "
                        "µ_H cannot be computed.",
                        UserWarning, stacklevel=2
                    )
            else:
                rxx_ref = np.nan
                # no normal-state ρ_xx → µ_H unavailable even if R_H is finite

                        # ── cot(θ_H) from fitted ρ_yx (immune to low-field noise) ──────
            # Using the raw antisymmetrised ryx_odd to compute cot_theta is
            # unreliable when the Hall signal is a tiny fraction of the total
            # measured voltage (e.g. <1% at 200K in Bi-2201). Interpolation
            # offsets between the fwd/bwd H grids introduce noise at low H that
            # dominates ryx_odd there, driving cot_theta → ∞ at sign crossings
            # and wildly inflating any mean.
            # Fix: use the fitted ryx = R_H × B + offset (smooth, high-field
            # constrained) evaluated at H_ref = the maximum field in the fit
            # window, where the Hall SNR is largest.
            H_ref_Oe = float(H_pos[fit_mask].max())
            B_ref    = H_ref_Oe * _HALL_Oe_to_T
            ryx_fit_at_ref = R_H * B_ref + RH_offset
            rxx_at_ref     = float(np.interp(H_ref_Oe, H_pos, rxx_even_pos))

            if abs(ryx_fit_at_ref) > 1e-20:
                cot_theta_scalar  = rxx_at_ref / abs(ryx_fit_at_ref)
                cot_theta_at_ref  = cot_theta_scalar   # same quantity, consistent
            else:
                cot_theta_scalar = cot_theta_at_ref = np.nan
            ryx_at_ref_Ohm_m = ryx_fit_at_ref   # store for multi-T plot

            # ── Reliability gate ──────────────────────────────────────────
            # Reject fits that are statistically useless so they do not
            # pollute multi-T plots (e.g. tiny normal-state window near Tc
            # → enormous R_H_err).
            _rel_err = (abs(R_H_err / R_H) if abs(R_H) > 1e-30 else np.inf)
            _span_Oe = float(H_pos[fit_mask].max() - H_pos[fit_mask].min())
            _min_pts = 8
            _max_rel_err = 0.5   # |σ_RH / RH| > 50 % → discard
            _min_span_Oe = 3000.0

            unreliable = (
                n_fit < _min_pts
                or _rel_err > _max_rel_err
                or _span_Oe < _min_span_Oe
            )
            if unreliable:
                print(
                    f"  ⚠  R_H fit unreliable — excluding from multi-T "
                    f"analysis\n"
                    f"     n_fit={n_fit} (min {_min_pts}),  "
                    f"|σ/RH|={_rel_err:.2g} (max {_max_rel_err}),  "
                    f"window={_span_Oe:.0f} Oe (min {_min_span_Oe:.0f} Oe)\n"
                    f"     R_H, n_H, p, µ_H, cot θ_H set to NaN."
                )
                R_H = R_H_err = RH_offset = np.nan
                n_H_m3 = n_H_cm3 = p = mu_H_SI = mu_H_cm2 = np.nan
                cot_theta_scalar = cot_theta_at_ref = H_ref_Oe = np.nan
                rxx_ref = np.nan
                ryx_at_ref_Ohm_m = np.nan

    # ── 7. MR quantities ──────────────────────────────────────────────────
    rxx0 = float(np.interp(0.0, H_sym, rxx_even))
    if abs(rxx0) > 1e-20 and not always_sc:
        MR = (rxx_even_pos - rxx0) / abs(rxx0)
    else:
        MR = np.full_like(rxx_even_pos, np.nan)

    with np.errstate(divide='ignore', invalid='ignore'):
        tan2_theta = np.where(
            np.abs(cot_theta) > 1e-10, 1.0 / cot_theta**2, np.nan
        )
 
    # ── 8. Console summary ────────────────────────────────────────────────
    to_uOcm = _HALL_Ohm_m_to_uOhm_cm

    def _fmt(v, spec='.4g'):
        """Format a scalar; return 'N/A' for NaN/inf/None."""
        if v is None:
            return 'N/A'
        try:
            return f'{v:{spec}}' if np.isfinite(float(v)) else 'N/A'
        except (TypeError, ValueError):
            return 'N/A'

    _ref_H_display = (f"{rho_xx0_field_Oe:.0f} Oe"
                      if rho_xx0_field_Oe is not None else "N/A (always SC)")
    _hirr_display  = (f"{H_irr_detected:.0f} Oe"
                      if H_irr_detected is not None else "not detected (always SC)")

    print(
        f"\n{'─'*62}\n"
        f"  Hall/MR — T = {T_label}   "
        f"({'fwd+bwd' if bwd is not None else 'fwd only'})\n"
        f"{'─'*62}\n"
        f"  H_irr (mag+ph) : {_hirr_display}\n"
        f"  H fit range    : {fit_H_range_Oe}\n"
        f"  R_H            = {_fmt(R_H)} m³/C\n"
        f"  Fit offset     = {_fmt(RH_offset * to_uOcm if np.isfinite(RH_offset) else np.nan)} µΩ·cm\n"
        f"  n_H            = {_fmt(n_H_cm3)} cm⁻³\n"
        f"  p (doping)     = {_fmt(p)}\n"
        f"  µ_H            = {_fmt(mu_H_cm2)} cm²/(V·s)\n"
        f"  ρ_xx (ref H)   = {_fmt(rxx_ref * to_uOcm if np.isfinite(rxx_ref) else np.nan)} µΩ·cm"
        f"  (ref H = {_ref_H_display})\n"
        f"  ⟨cot θ_H⟩     = {_fmt(cot_theta_scalar)}\n"
        f"{'─'*62}"
    )
 
    return {
        # ── Common-grid arrays ────────────────────────────────────────────
        'H_grid_Oe':       H_grid,
        'ryx_grid_Ohm_m':  ryx_g,
        'rxx_grid_Ohm_m':  rxx_g,
        # ── Processed: antisymmetrized Hall ─────────────────────────────
        'H_pos_Oe':        H_pos,
        'H_asym_Oe':       H_asym,
        'ryx_odd_pos':     ryx_odd_pos,    # Ω·m, positive-H half
        'ryx_odd_full':    ryx_odd,        # Ω·m, ±H (from averaged grid)
        'ryx_at_ref_Ohm_m':   ryx_at_ref_Ohm_m,
        'B_pos_T':         B_pos,
        # Independently antisymmetrized fwd / bwd (hysteresis check)
        'ryx_odd_fwd_full': ryx_odd_fwd_full,
        'ryx_odd_bwd_full': ryx_odd_bwd_full,
        'H_asym_fwd_Oe':    H_asym_fwd,
        'H_asym_bwd_Oe':    H_asym_bwd,
        # Independently symmetrized fwd / bwd ρ_xx
        'rxx_even_fwd_full': rxx_even_fwd_full,
        'rxx_even_bwd_full': rxx_even_bwd_full,
        'H_sym_fwd_Oe':     H_sym_fwd,
        'H_sym_bwd_Oe':     H_sym_bwd,
        # Closest-to-H=0 raw-point hysteresis diagnostics
        'rxx0_fwd_Ohm_m':  rxx0_fwd,
        'rxx0_bwd_Ohm_m':  rxx0_bwd,
        'ryx0_fwd_Ohm_m':  ryx0_fwd,
        'ryx0_bwd_Ohm_m':  ryx0_bwd,
        'H0_fwd_Oe':       H0_fwd,
        'H0_bwd_Oe':       H0_bwd,
        'dH0_abs_Oe':      dH0_abs,
        # ── Processed: symmetrized MR ────────────────────────────────────
        'H_sym_Oe':        H_sym,
        'rxx_even_pos':    rxx_even_pos,   # Ω·m
        'rxx_even_full':   rxx_even,       # Ω·m
        # ── Hall quantities ──────────────────────────────────────────────
        'R_H_m3_C':        R_H,
        'R_H_err_m3_C':    R_H_err,
        'RH_offset_Ohm_m': RH_offset,
        'n_H_m3':          n_H_m3,
        'n_H_cm3':         n_H_cm3,
        'p_doping':        p,
        'mu_H_m2_Vs':      mu_H_SI,
        'mu_H_cm2_Vs':     mu_H_cm2,
        'cot_theta_H':     cot_theta,      # array vs H_pos
        'cot_theta_scalar': cot_theta_scalar,
        'cot_theta_at_Href': cot_theta_at_ref,
        'H_ref_Oe':        H_ref_Oe,
        'H_irr_Oe':       H_irr_detected,   # auto-detected or None
        'always_sc':      always_sc,         # True if no normal state found
        'hall_reliable':  bool(np.isfinite(R_H)),  # False → exclude from multi-T
        'fit_mask':       fit_mask,
        # ── MR quantities ────────────────────────────────────────────────
        'MR':              MR,             # ΔR/R₀, dimensionless
        'tan2_theta_H':    tan2_theta,     # for modified Kohler
        'rxx0_Ohm_m':      rxx0,
        'rxx_ref_Ohm_m':   rxx_ref,
        # ── Raw trimmed data (for diagnostic raw-voltage plots) ──────────
        'fwd_H_Oe':        H_f,
        'fwd_Vy_V':        Vy_f,
        'fwd_Vx_V':        Vx_f,
        'fwd_T_K':         T_f,
        'fwd_theta_H':     thH_f,
        'fwd_theta_MR':    thMR_f,
        'has_bwd':         bwd is not None,
        'bwd_H_Oe':        H_b  if bwd is not None else None,
        'bwd_Vy_V':        Vy_b if bwd is not None else None,
        'bwd_Vx_V':        Vx_b if bwd is not None else None,
        'bwd_T_K':         T_b  if bwd is not None else None,
        'bwd_theta_H':     thH_b  if bwd is not None else None,
        'bwd_theta_MR':    thMR_b if bwd is not None else None,
        # ── Metadata ────────────────────────────────────────────────────
        'T_nominal_K':     T_nominal,
        'T_label':         str(T_label),
        'current_A':       current,
        't_m':             t,
        'w_m':             w,
        'l_m':             l,
        'V_cell_per_Z_A3': V_cell_per_Z_A3,
        'fit_H_range_Oe':  fit_H_range_Oe,
        'rho_xx0_field_Oe': rho_xx0_field_Oe,
        'ryx_fit_mode':    ryx_fit_mode,
        'geom_factor':     geom_xx,
    }
# Fitting for the costheta

def fit_cot_theta_vs_T2(results_list, exponent=1.70):
    """Fit cot(θ_H) = α·T^n + β  (default n=2)."""
    T_arr  = np.array([r['T_nominal_K']     for r in results_list])
    ct_arr = np.array([r['cot_theta_scalar'] for r in results_list])

    finite = np.isfinite(ct_arr) & np.isfinite(T_arr)
    n_valid = int(np.sum(finite))

    if n_valid < 2:
        warnings.warn(
            f"Only {n_valid} temperature(s) with finite cot(θ_H) — "
            f"cannot fit α·T^{exponent:g} + β.", UserWarning
        )
        return {
            'T_K': T_arr, 'cot_theta': ct_arr,
            'Tn': T_arr**exponent, 'exponent': exponent,
            'alpha': np.nan, 'alpha_err': np.nan,
            'beta':  np.nan, 'beta_err':  np.nan,
            'poly':  None,   'R2':        np.nan,
            'n_valid': n_valid,
        }

    Tn = T_arr[finite]**exponent
    ct = ct_arr[finite]
    coeffs, cov = np.polyfit(Tn, ct, deg=1, cov=True)
    alpha, beta = float(coeffs[0]), float(coeffs[1])
    alpha_err   = float(np.sqrt(cov[0, 0]))
    beta_err    = float(np.sqrt(cov[1, 1]))
    ct_fit = np.polyval(coeffs, Tn)
    ss_res = np.sum((ct - ct_fit)**2)
    ss_tot = np.sum((ct - ct.mean())**2)
    R2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    print(
        f"\n  cot(θ_H) = α·T^{exponent:g} + β  [{n_valid} temperatures used]\n"
        f"  α = {alpha:.4g} ± {alpha_err:.2g}  K^{{-{exponent:g}}}\n"
        f"  β = {beta:.4g}  ± {beta_err:.2g}\n"
        f"  R² = {R2:.4f}"
    )
    return {
        'T_K': T_arr, 'cot_theta': ct_arr,
        'Tn': T_arr**exponent, 'exponent': exponent,
        'alpha': alpha, 'alpha_err': alpha_err,
        'beta': beta, 'beta_err': beta_err,
        'poly': np.poly1d(coeffs), 'R2': R2,
        'n_valid': n_valid,
    }

# ==========================================================================
# 6. PLOTTING FUNCTIONS
# ==========================================================================
 
def _to_uOhm_cm(rho_Ohm_m):
    """Ω·m → µΩ·cm (standard resistivity unit for cuprates in literature)."""
    return rho_Ohm_m * _HALL_Ohm_m_to_uOhm_cm
 
 
def plot_hall_raw(result, show_T=False, axes=None, figsize=None, colors=None):
    """Plot raw Hall (V_y), MR (V_x), phase (θ_H and θ_MR), and optionally
    Tsample, all stacked vertically and sharing the x-axis.

    Panel order (top to bottom):
      0 — V_y (Hall voltage)
      1 — V_x (MR / longitudinal voltage)
      2 — Phase: θ_Hall (solid) and θ_MR (dashed) in the same panel
      3 — T_sample  (only when show_T=True)
    """
    nc = 4 if show_T else 3
    c  = colors or {'fwd': 'tab:blue', 'bwd': 'tab:red'}

    if axes is None:
        w    = (figsize[0] if figsize else 8.6) / 2.54
        h_pp = (figsize[1] if figsize else 4.5) / 2.54   # height per panel
        fig, axes = plt.subplots(nc, 1, figsize=(w, h_pp * nc),
                                  sharex=True, constrained_layout=True)
    else:
        fig = axes[0].get_figure()

    def _plot_pair(ax, H_fwd, y_fwd, H_bwd, y_bwd, ylabel,
                    fwd_label='Forward', bwd_label='Backward',
                    fwd_ls='-', bwd_ls='-', fwd_alpha=1.0, bwd_alpha=0.7):
        ax.plot(H_fwd, y_fwd, color=c['fwd'], lw=0.8,
                ls=fwd_ls, label=fwd_label, alpha=fwd_alpha)
        if H_bwd is not None and y_bwd is not None:
            ax.plot(H_bwd, y_bwd, color=c['bwd'], lw=0.8,
                    ls=bwd_ls, label=bwd_label, alpha=bwd_alpha)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=6, loc='best')

    H_fwd_T = result['fwd_H_Oe'] * 1e-4
    H_bwd_T = (result['bwd_H_Oe'] * 1e-4
               if result['has_bwd'] and result.get('bwd_H_Oe') is not None
               else None)

    # Panel 0 — V_y
    _plot_pair(axes[0], H_fwd_T, result['fwd_Vy_V'],
               H_bwd_T, result.get('bwd_Vy_V'),
               r'$V_y$ (Hall, V)')

    # Panel 1 — V_x
    _plot_pair(axes[1], H_fwd_T, result['fwd_Vx_V'],
               H_bwd_T, result.get('bwd_Vx_V'),
               r'$V_x$ (MR, V)')

    # Panel 2 — Phase (both Hall and MR channels on the same panel)
    ax_ph = axes[2]
    th_H_fwd  = result.get('fwd_theta_H')
    th_MR_fwd = result.get('fwd_theta_MR')
    th_H_bwd  = result.get('bwd_theta_H')
    th_MR_bwd = result.get('bwd_theta_MR')

    if th_H_fwd is not None and np.any(np.isfinite(th_H_fwd)):
        ax_ph.plot(H_fwd_T, th_H_fwd, color=c['fwd'], lw=0.8, ls='-',
                   label=r'$\theta_H$ fwd')
        if H_bwd_T is not None and th_H_bwd is not None:
            ax_ph.plot(H_bwd_T, th_H_bwd, color=c['bwd'], lw=0.8, ls='-',
                       label=r'$\theta_H$ bwd', alpha=0.7)
    if th_MR_fwd is not None and np.any(np.isfinite(th_MR_fwd)):
        ax_ph.plot(H_fwd_T, th_MR_fwd, color=c['fwd'], lw=0.8, ls='--',
                   label=r'$\theta_{MR}$ fwd', alpha=0.8)
        if H_bwd_T is not None and th_MR_bwd is not None:
            ax_ph.plot(H_bwd_T, th_MR_bwd, color=c['bwd'], lw=0.8, ls='--',
                       label=r'$\theta_{MR}$ bwd', alpha=0.6)
    ax_ph.set_ylabel(r"Phase ($\theta$) (deg)")
    ax_ph.legend(fontsize=6, loc='best', ncol=2)
    # Shade where phase is random → SC state (std > 20°) on fwd branch
    if th_MR_fwd is not None and np.any(np.isfinite(th_MR_fwd)):
        window = 7
        n = len(th_MR_fwd)
        local_std = np.array([
            np.std(th_MR_fwd[max(0, i-window):min(n, i+window+1)])
            for i in range(n)
        ])
        sc_mask = local_std > 20.0   # same threshold as _detect_H_irr_from_phase
        if np.any(sc_mask):
            ax_ph.fill_between(H_fwd_T, ax_ph.get_ylim()[0], ax_ph.get_ylim()[1],
                                where=sc_mask, color='gray', alpha=0.15,
                                label='SC (unstable phase)')

    # Panel 3 — T_sample (optional)
    if show_T:
        _plot_pair(axes[3], H_fwd_T, result['fwd_T_K'],
                   H_bwd_T, result.get('bwd_T_K'),
                   r'$T_{\rm sample}$ (K)')

    # x-axis label on bottom panel only
    axes[nc - 1].set_xlabel(r'$\mu_0 H$ (T)')

    return fig, axes
 
 
def plot_hall_antisym(result, ax=None, color='tab:blue',
                       fit_color='k', figsize=None):
    """Plot antisymmetrized ρ_yx^odd(H) with the linear R_H fit overlay.
 
    Parameters
    ----------
    result : dict
        Output of analyze_hall_mr.
    ax : Axes, optional
    color : str
        Colour for the data.
    fit_color : str
        Colour for the fit line (should differ from data for clarity).
 
    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    # Data in µΩ·cm vs Tesla
    H_T  = result['H_asym_Oe'] * 1e-4
    ryx  = _to_uOhm_cm(result['ryx_odd_full'])
    ax.plot(H_T, ryx, color=color, lw=0.9, label=r'$\rho_{yx}^{\rm odd}(H)$')
 
    # R_H fit (positive half only, extended across full range for display)
    R_H    = result['R_H_m3_C']
    offset = result['RH_offset_Ohm_m']
    H_fit  = result['H_asym_Oe'] * 1e-4  # same axis as plot
    if np.isfinite(R_H):
        ryx_fit_uOcm = _to_uOhm_cm(R_H * H_fit + offset)
        if result['fit_H_range_Oe'] is not None:
            lo, hi = [v * 1e-4 for v in result['fit_H_range_Oe']]
            ax.axvspan(lo, hi, color=fit_color, alpha=0.08, lw=0)
        ax.plot(H_fit, ryx_fit_uOcm, color=fit_color, ls='--', lw=1.0,
                label=(rf"$R_H = {R_H*1e9:.3g}$ mm³/C"))
 
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$\rho_{yx}^{\rm odd}$ ($\mu\Omega\cdot$cm)')
    ax.legend()
 
    if created:
        ax.set_title(f"T = {result['T_label']}")
    return ax
  
def plot_hall_antisym_fwd_bwd(result, ax=None, figsize=None,
                              color_fwd='tab:blue', color_bwd='tab:red'):
    """Overlay independently antisymmetrized ρ_yx of fwd and bwd sweeps.

    Useful to check for hysteresis (possible vortex dynamics in the
    transverse voltage).  The analysis uses the antisymmetrization of the
    *averaged* grid; this plot shows the two sweeps before that average.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    if result.get('ryx_odd_fwd_full') is not None and result.get('H_asym_fwd_Oe') is not None:
        H_T = result['H_asym_fwd_Oe'] * 1e-4
        ryx = _to_uOhm_cm(result['ryx_odd_fwd_full'])
        ax.plot(H_T, ryx, color=color_fwd, lw=0.9, label=r'fwd $\rho_{yx}^{\rm odd}$')
    if result.get('ryx_odd_bwd_full') is not None and result.get('H_asym_bwd_Oe') is not None:
        H_T = result['H_asym_bwd_Oe'] * 1e-4
        ryx = _to_uOhm_cm(result['ryx_odd_bwd_full'])
        ax.plot(H_T, ryx, color=color_bwd, lw=0.9, label=r'bwd $\rho_{yx}^{\rm odd}$')
    elif not result.get('has_bwd'):
        ax.text(0.5, 0.5, 'No backward sweep supplied',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=9, color='gray')

    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$\rho_{yx}^{\rm odd}$ ($\mu\Omega\cdot$cm)')
    ax.legend()
    if created:
        ax.set_title(f"T = {result['T_label']}  (fwd vs bwd antisym)")
    return ax

def plot_rho_xx_fwd_bwd(result, ax=None, figsize=None,
                        color_fwd='tab:blue', color_bwd='tab:red',
                        xlim=None, show_raw_points=True):
    """Overlay independently symmetrized ρ_xx of fwd and bwd sweeps.

    Parameters
    ----------
    xlim : (float, float), optional
        Field limits in Oe for a zoomed view (e.g. near H=0).
        When set, the y-axis is scaled to the data inside that window only.
    show_raw_points : bool
        If True (default), overlay the raw measured ρ_xx points (converted
        from voltage) on top of the symmetrized interpolation lines — most
        useful in the zoomed near-H=0 view.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    y_for_scale = []
    current = result.get('current_A', 1e-6)
    geom = result.get('geom_factor', result.get('t_m', 1e-9))

    def _raw_rxx_points(H_raw, Vx_raw):
        if H_raw is None or Vx_raw is None:
            return None, None
        H_raw = np.asarray(H_raw, dtype=float)
        Vx_raw = np.asarray(Vx_raw, dtype=float)
        rxx = (Vx_raw / current) * geom
        rxx_u = _to_uOhm_cm(rxx)
        return H_raw, rxx_u

    # Symmetrized interpolation lines
    if result.get('rxx_even_fwd_full') is not None and result.get('H_sym_fwd_Oe') is not None:
        H_Oe = np.asarray(result['H_sym_fwd_Oe'], dtype=float)
        rxx = _to_uOhm_cm(result['rxx_even_fwd_full'])
        ax.plot(H_Oe * 1e-4, rxx, color=color_fwd, lw=0.9,
                label=r'fwd $\rho_{xx}^{\rm even}$')
        if xlim is not None:
            m = (H_Oe >= xlim[0]) & (H_Oe <= xlim[1]) & np.isfinite(rxx)
            if np.any(m):
                y_for_scale.append(rxx[m])
        else:
            finite = rxx[np.isfinite(rxx)]
            if len(finite):
                y_for_scale.append(finite)

    if result.get('rxx_even_bwd_full') is not None and result.get('H_sym_bwd_Oe') is not None:
        H_Oe = np.asarray(result['H_sym_bwd_Oe'], dtype=float)
        rxx = _to_uOhm_cm(result['rxx_even_bwd_full'])
        ax.plot(H_Oe * 1e-4, rxx, color=color_bwd, lw=0.9,
                label=r'bwd $\rho_{xx}^{\rm even}$')
        if xlim is not None:
            m = (H_Oe >= xlim[0]) & (H_Oe <= xlim[1]) & np.isfinite(rxx)
            if np.any(m):
                y_for_scale.append(rxx[m])
        else:
            finite = rxx[np.isfinite(rxx)]
            if len(finite):
                y_for_scale.append(finite)
    elif not result.get('has_bwd'):
        ax.text(0.5, 0.5, 'No backward sweep supplied',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=9, color='gray')

    # Raw data points on top (especially for zoom)
    if show_raw_points:
        H_f, rxx_f = _raw_rxx_points(result.get('fwd_H_Oe'), result.get('fwd_Vx_V'))
        if H_f is not None:
            if xlim is not None:
                m = (H_f >= xlim[0]) & (H_f <= xlim[1]) & np.isfinite(rxx_f)
            else:
                m = np.isfinite(rxx_f) & np.isfinite(H_f)
            if np.any(m):
                ax.plot(H_f[m] * 1e-4, rxx_f[m], 'o', color=color_fwd,
                        ms=3, mew=0.4, mec='k', alpha=0.85, zorder=5,
                        label='fwd raw' if xlim is not None else None)
                y_for_scale.append(rxx_f[m])
        if result.get('has_bwd'):
            H_b, rxx_b = _raw_rxx_points(result.get('bwd_H_Oe'), result.get('bwd_Vx_V'))
            if H_b is not None:
                if xlim is not None:
                    m = (H_b >= xlim[0]) & (H_b <= xlim[1]) & np.isfinite(rxx_b)
                else:
                    m = np.isfinite(rxx_b) & np.isfinite(H_b)
                if np.any(m):
                    ax.plot(H_b[m] * 1e-4, rxx_b[m], 's', color=color_bwd,
                            ms=3, mew=0.4, mec='k', alpha=0.85, zorder=5,
                            label='bwd raw' if xlim is not None else None)
                    y_for_scale.append(rxx_b[m])

    if xlim is not None:
        ax.set_xlim(xlim[0] * 1e-4, xlim[1] * 1e-4)

    if y_for_scale:
        y_all = np.concatenate([np.asarray(y, dtype=float).ravel() for y in y_for_scale])
        y_all = y_all[np.isfinite(y_all)]
        if len(y_all):
            y_lo, y_hi = float(np.min(y_all)), float(np.max(y_all))
            if y_hi > y_lo:
                pad = 0.05 * (y_hi - y_lo)
            else:
                pad = 0.05 * (abs(y_hi) + 1e-30)
            ax.set_ylim(y_lo - pad, y_hi + pad)

    if xlim is None or (xlim[0] <= 0 <= xlim[1]):
        ax.axvline(0, color='gray', lw=0.5, ls=':')

    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$\rho_{xx}$ ($\mu\Omega\cdot$cm)')
    ax.legend(fontsize=7)
    if created:
        title = f"T = {result['T_label']}  (fwd vs bwd)"
        if xlim is not None:
            title += f"  zoom [{xlim[0]:.0f},{xlim[1]:.0f}] Oe"
        ax.set_title(title)
    return ax

def plot_drxx_dH_intensity(results_list, ax=None, figsize=None):
    """Colour plot of T vs μ₀H with intensity = dρ_xx/dH (mΩ·cm/T).

    Built from the symmetrized ρ_xx of each single-T analysis.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 12.0) / 2.54
        h = (figsize[1] if figsize else 8.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    Ts, Hs, dRdHs = [], [], []
    for r in results_list:
        T = r.get('T_nominal_K', np.nan)
        H_Oe = np.asarray(r.get('H_sym_Oe', []), dtype=float)
        rxx = np.asarray(r.get('rxx_even_full', []), dtype=float)  # Ω·m
        if len(H_Oe) < 5 or not np.isfinite(T):
            continue
        H_T = H_Oe * 1e-4
        # ρ in mΩ·cm: 1 Ω·m = 1e5 mΩ·cm
        rxx_mOcm = rxx * 1e5
        order = np.argsort(H_T)
        H_T = H_T[order]
        rxx_mOcm = rxx_mOcm[order]
        dr = np.gradient(rxx_mOcm, H_T)
        Ts.append(np.full_like(H_T, T))
        Hs.append(H_T)
        dRdHs.append(dr)

    if not Ts:
        ax.text(0.5, 0.5, 'No data for dρ_xx/dH intensity',
                transform=ax.transAxes, ha='center')
        return ax

    H_all = np.concatenate(Hs)
    T_all = np.concatenate(Ts)
    Z_all = np.concatenate(dRdHs)
    finite = np.isfinite(H_all) & np.isfinite(T_all) & np.isfinite(Z_all)
    H_all, T_all, Z_all = H_all[finite], T_all[finite], Z_all[finite]

    # Bin onto a regular grid for pcolormesh
    nH = min(300, max(50, len(np.unique(np.round(H_all, 4)))))
    nT = max(len(results_list) * 2, 10)
    H_edges = np.linspace(H_all.min(), H_all.max(), nH + 1)
    T_edges = np.linspace(T_all.min(), T_all.max(), nT + 1)
    # Use nearest-T rows: for each result, fill H-bins
    H_c = 0.5 * (H_edges[:-1] + H_edges[1:])
    T_c = 0.5 * (T_edges[:-1] + T_edges[1:])
    grid = np.full((len(T_c), len(H_c)), np.nan)
    for r in results_list:
        T = r.get('T_nominal_K', np.nan)
        H_Oe = np.asarray(r.get('H_sym_Oe', []), dtype=float)
        rxx = np.asarray(r.get('rxx_even_full', []), dtype=float)
        if len(H_Oe) < 5 or not np.isfinite(T):
            continue
        H_T = H_Oe * 1e-4
        rxx_mOcm = rxx * 1e5
        order = np.argsort(H_T)
        H_T, rxx_mOcm = H_T[order], rxx_mOcm[order]
        dr = np.gradient(rxx_mOcm, H_T)
        iT = int(np.argmin(np.abs(T_c - T)))
        for h, z in zip(H_T, dr):
            if not np.isfinite(z):
                continue
            iH = int(np.clip(np.searchsorted(H_edges, h) - 1, 0, len(H_c) - 1))
            grid[iT, iH] = z

    vmax = np.nanpercentile(np.abs(grid), 98) if np.any(np.isfinite(grid)) else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    pcm = ax.pcolormesh(H_edges, T_edges, grid, shading='flat',
                        cmap='viridis', vmin=-vmax, vmax=vmax)
    cb = plt.colorbar(pcm, ax=ax, pad=0.02)
    cb.set_label(r'$d\rho_{xx}/dH$ (m$\Omega\cdot$cm/T)')
    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$T$ (K)')
    ax.set_title(r'$d\rho_{xx}/dH$ intensity')
    return ax


def plot_drxx_dH_FFT_intensity(results_list, ax=None, figsize=None):
    """Colour plot of T vs frequency with intensity = |FFT(dρ_xx/dH)|.

    For each temperature, dρ_xx/dH is interpolated onto a uniform 1/H grid
    and Fourier-transformed (SdH-style).  Amplitude is in arbitrary units.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 12.0) / 2.54
        h = (figsize[1] if figsize else 8.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    spectra = []  # list of (T, freqs_T, amp)
    for r in results_list:
        T = r.get('T_nominal_K', np.nan)
        H_Oe = np.asarray(r.get('H_sym_Oe', []), dtype=float)
        rxx = np.asarray(r.get('rxx_even_full', []), dtype=float)
        if len(H_Oe) < 20 or not np.isfinite(T):
            continue
        H_T = np.abs(H_Oe) * 1e-4
        rxx_mOcm = rxx * 1e5
        # positive-H only for 1/H transform
        mask = (H_T > 0.1) & np.isfinite(rxx_mOcm)  # avoid H~0
        if np.sum(mask) < 20:
            continue
        H_T = H_T[mask]
        rxx_mOcm = rxx_mOcm[mask]
        order = np.argsort(H_T)
        H_T, rxx_mOcm = H_T[order], rxx_mOcm[order]
        # unique H
        _, uniq = np.unique(np.round(H_T, 6), return_index=True)
        H_T, rxx_mOcm = H_T[uniq], rxx_mOcm[uniq]
        if len(H_T) < 20:
            continue
        invH = 1.0 / H_T
        order = np.argsort(invH)
        invH, rxx_s = invH[order], rxx_mOcm[order]
        # uniform 1/H grid
        n = min(512, max(64, len(invH) * 2))
        invH_u = np.linspace(invH.min(), invH.max(), n)
        rxx_u = np.interp(invH_u, invH, rxx_s)
        dr = np.gradient(rxx_u, invH_u)
        dr = dr - np.nanmean(dr)
        window = np.hanning(len(dr))
        spec = np.fft.rfft(dr * window)
        amp = np.abs(spec)
        # frequency in Tesla (since dx = d(1/H) in T^-1)
        d_invH = invH_u[1] - invH_u[0]
        freqs = np.fft.rfftfreq(len(dr), d=d_invH)
        # skip zero-freq
        spectra.append((T, freqs[1:], amp[1:]))

    if not spectra:
        ax.text(0.5, 0.5, 'No data for FFT intensity',
                transform=ax.transAxes, ha='center')
        return ax

    # Common frequency axis
    f_max = max(s[1].max() for s in spectra)
    f_grid = np.linspace(0, f_max, 200)
    T_vals = np.array([s[0] for s in spectra])
    order = np.argsort(T_vals)
    T_vals = T_vals[order]
    grid = np.full((len(T_vals), len(f_grid)), np.nan)
    for i, idx in enumerate(order):
        _, fr, am = spectra[idx]
        grid[i, :] = np.interp(f_grid, fr, am, left=np.nan, right=np.nan)

    if len(T_vals) == 1:
        T_edges = np.array([T_vals[0] - 1, T_vals[0] + 1])
    else:
        # midpoints for pcolormesh
        dT = np.diff(T_vals)
        T_edges = np.concatenate([
            [T_vals[0] - dT[0] / 2],
            0.5 * (T_vals[:-1] + T_vals[1:]),
            [T_vals[-1] + dT[-1] / 2],
        ])
    f_edges = np.concatenate([
        [f_grid[0] - (f_grid[1] - f_grid[0]) / 2],
        0.5 * (f_grid[:-1] + f_grid[1:]),
        [f_grid[-1] + (f_grid[-1] - f_grid[-2]) / 2],
    ])

    vmax = np.nanpercentile(grid, 99) if np.any(np.isfinite(grid)) else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    pcm = ax.pcolormesh(f_edges, T_edges, grid, shading='flat',
                        cmap='viridis', vmin=0, vmax=vmax)
    cb = plt.colorbar(pcm, ax=ax, pad=0.02)
    cb.set_label('Amplitude (a.u.)')
    ax.set_xlabel(r'Frequency $F$ (T)')
    ax.set_ylabel(r'$T$ (K)')
    ax.set_title(r'FFT of $d\rho_{xx}/dH$ vs $1/H$')
    return ax

def plot_rho_xx(result, ax=None, color='tab:blue', figsize=None):
    """Plot symmetrized ρ_xx^even(H) vs field.
 
    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    H_T  = result['H_sym_Oe'] * 1e-4
    rxx  = _to_uOhm_cm(result['rxx_even_full'])
    ax.plot(H_T, rxx, color=color, lw=0.9,
            label=r'$\rho_{xx}^{\rm even}(H)$')
 
    rxx0_display = _to_uOhm_cm(result['rxx0_Ohm_m'])
    ax.axhline(rxx0_display, color='gray', ls=':', lw=0.7,
               label=rf'$\rho_{{xx}}(0)={rxx0_display:.3g}\ \mu\Omega\cdot$cm')
 
    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$\rho_{xx}^{\rm even}$ ($\mu\Omega\cdot$cm)')
    ax.legend()
 
    if created:
        ax.set_title(f"T = {result['T_label']}")
    return ax
 
 
def plot_MR_hall(result, ax=None, color='tab:blue', figsize=None):
    """Plot normalised magnetoresistance ΔR/R₀ vs field.
 
    Named plot_MR_hall to avoid collision with any existing plot_MR.
 
    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    H_T = result['H_pos_Oe'] * 1e-4
    MR  = result['MR']
    ax.plot(H_T, MR * 100, color=color, lw=0.9,
            label=rf"$T={result['T_label']}$")
 
    ax.axhline(0, color='gray', ls=':', lw=0.5)
    ax.set_xlabel(r'$\mu_0 H$ (T)')
    ax.set_ylabel(r'$\Delta\rho/\rho_0$ (%)')
    ax.legend()
 
    if created:
        ax.set_title(f"T = {result['T_label']}")
    return ax
 
 
# ── Multi-temperature plot helpers ─────────────────────────────────────────
def _filter_reliable_hall(results_list):
    """Return (T, values...) masks for temperatures with a reliable Hall fit.

    A result is kept when ``hall_reliable`` is True (or absent, for
    backward compatibility) and the primary Hall scalar is finite.
    """
    keep = []
    for r in results_list:
        reliable = r.get('hall_reliable', True)
        if reliable is False:
            keep.append(False)
            continue
        if r.get('always_sc', False):
            keep.append(False)
            continue
        keep.append(np.isfinite(r.get('R_H_m3_C', np.nan)))
    return np.asarray(keep, dtype=bool)


def _exclude_RH_error_outliers(results_list, keep, z_thresh=4.0):
    """Drop temperatures whose R_H_err is an extreme outlier vs the rest.

    Uses a robust MAD criterion on log(|σ_RH|).  Points already excluded
    by ``keep`` are ignored when estimating the typical error scale.
    """
    keep = keep.copy()
    errs = np.array([
        abs(r.get('R_H_err_m3_C', np.nan)) for r in results_list
    ], dtype=float)
    valid = keep & np.isfinite(errs) & (errs > 0)
    if np.sum(valid) < 3:
        return keep
    log_e = np.log10(errs[valid])
    med = np.median(log_e)
    mad = np.median(np.abs(log_e - med))
    if mad < 1e-12:
        # all similar — use a mild absolute factor vs the median error
        med_err = np.median(errs[valid])
        for i, r in enumerate(results_list):
            if not keep[i]:
                continue
            e = abs(r.get('R_H_err_m3_C', np.nan))
            if np.isfinite(e) and e > 20.0 * med_err:
                keep[i] = False
                print(
                    f"  [multi-T] excluding T={r['T_nominal_K']:.1f} K — "
                    f"R_H_err={e:.3g} is >> median {med_err:.3g}"
                )
        return keep
    # modified z-score
    for i, r in enumerate(results_list):
        if not keep[i]:
            continue
        e = abs(r.get('R_H_err_m3_C', np.nan))
        if not np.isfinite(e) or e <= 0:
            keep[i] = False
            continue
        z = abs(np.log10(e) - med) / (1.4826 * mad)
        if z > z_thresh:
            keep[i] = False
            print(
                f"  [multi-T] excluding T={r['T_nominal_K']:.1f} K — "
                f"R_H_err outlier (log-MAD z={z:.1f} > {z_thresh})"
            )
    return keep

def plot_RH_vs_T(results_list, ax=None, figsize=None, color='tab:blue'):
    """R_H vs temperature from a list of single-T results.
 
    Returns ax.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    keep = _filter_reliable_hall(results_list)
    keep = _exclude_RH_error_outliers(results_list, keep)

    T   = np.array([r['T_nominal_K'] for r in results_list])
    RH  = np.array([r['R_H_m3_C']   for r in results_list]) * 1e9  # → mm³/C
    RHe = np.array([r['R_H_err_m3_C'] for r in results_list]) * 1e9

    if np.any(keep):
        ax.errorbar(T[keep], RH[keep], yerr=RHe[keep],
                    fmt='o', color=color, ms=4, capsize=3)
    n_excl = int(np.sum(~keep))
    if n_excl > 0:
        excl = [f"{r['T_nominal_K']:.0f}K" for r, k in zip(results_list, keep) if not k]
        ax.annotate(
            f"excluded: {', '.join(excl)}",
            xy=(0.02, 0.97), xycoords='axes fraction',
            va='top', fontsize=6, color='gray'
        )
    ax.axhline(0, color='gray', ls=':', lw=0.5)
    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(r'$R_H$ (mm³/C)')
    ax.set_title(r'Hall coefficient $R_H(T)$')
    return ax
 
 
def plot_nH_vs_T(results_list, ax=None, figsize=None, color='tab:orange'):
    """Carrier density n_H vs T.
 
    Returns ax.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    keep = _filter_reliable_hall(results_list)
    keep = _exclude_RH_error_outliers(results_list, keep)

    T  = np.array([r['T_nominal_K'] for r in results_list])
    nH = np.array([r['n_H_cm3']     for r in results_list])

    if np.any(keep):
        ax.plot(T[keep], nH[keep], 'o', color=color, ms=4)
    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(r'$n_H$ (cm$^{-3}$)')
    ax.set_title(r'Hall carrier density $n_H(T)$')
    return ax
 
 
def plot_muH_vs_T(results_list, ax=None, figsize=None, color='tab:green'):
    """Hall mobility µ_H vs T.
 
    Returns ax.
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    keep = _filter_reliable_hall(results_list)
    keep = _exclude_RH_error_outliers(results_list, keep)

    T  = np.array([r['T_nominal_K']  for r in results_list])
    mu = np.array([r['mu_H_cm2_Vs']  for r in results_list])

    if np.any(keep):
        ax.plot(T[keep], mu[keep], 'o', color=color, ms=4)
    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(r'$\mu_H$ (cm²/V·s)')
    ax.set_title(r'Hall mobility $\mu_H(T)$')
    return ax
 
 
def plot_cot_theta_vs_T2(results_list, cot_fit=None, ax=None,
                         figsize=None, color='tab:purple',
                         exponent=None):
    """cot(θ_H) vs T^n.  If exponent is None, take it from cot_fit (else 2)."""
    if exponent is None:
        exponent = cot_fit.get('exponent', 2.0) if cot_fit else 2.0
    
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    T   = np.array([r['T_nominal_K']     for r in results_list])
    ct  = np.array([r['cot_theta_scalar'] for r in results_list])

    # Explicit NaN filter — do NOT rely on matplotlib to hide NaN markers
    finite = np.isfinite(ct) & np.isfinite(T)
    if not np.any(finite):
        ax.set_xlabel(r'$T^2$ (K²)')
        ax.set_ylabel(r'$\cot\theta_H$')
        ax.set_title(r'$\cot\theta_H$ vs $T^2$  (no valid data)')
        return ax

    ax.plot(T[finite]**exponent, ct[finite], 'o', color=color, ms=4,
            label=r'$\cot\theta_H$')

    if cot_fit is not None and cot_fit['poly'] is not None:
        Tn_max = (T[finite]**exponent).max()
        Tn_plot = np.linspace(0, Tn_max * 1.05, 300)
        ax.plot(Tn_plot, cot_fit['poly'](Tn_plot), color='k', ls='--', lw=1.0,
                label=(rf"$\alpha T^{{{exponent:g}}}+\beta$,  "
                       rf"$R^2={cot_fit['R2']:.3f}$"))

    ax.set_xlabel(rf'$T^{{{exponent:g}}}$ (K$^{{{exponent:g}}}$)')
    ax.set_ylabel(r'$\cot\theta_H$')
    ax.set_title(rf'$\cot\theta_H \propto T^{{{exponent:g}}}$')
    ax.legend()
    return ax
 
 
def plot_kohler(results_list, axes=None, figsize=None):
    """Plain and modified (quadrature) Kohler plots from multi-T results.
 
    Two panels:
      Left : ΔR/R₀ vs (H/ρ_xx)²  — plain Kohler (expected to fail in cuprates)
      Right: ΔR/R₀ vs tan²(θ_H)  — modified Kohler (tends to hold)
 
    Returns
    -------
    fig, axes
    """
    if axes is None:
        w = (figsize[0] if figsize else 17.8) / 2.54
        h = (figsize[1] if figsize else 7)   / 2.54
        fig, axes = plt.subplots(1, 2, figsize=(w, h), constrained_layout=True)
    else:
        fig = axes[0].get_figure()
 
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
 
    for i, r in enumerate(results_list):
        c = colors[i % len(colors)]
        lbl = r['T_label']
        H_T  = r['H_pos_Oe'] * 1e-4
        MR   = r['MR']
        rxx0 = abs(_to_uOhm_cm(r['rxx0_Ohm_m'])) or np.nan
 
        # Plain Kohler: x = (H / ρ_xx0)²  in units (T / µΩ·cm)²
        x_kohler = (H_T / rxx0)**2
        axes[0].plot(x_kohler, MR * 100, lw=0.8, color=c, label=lbl)
 
        # Modified Kohler: x = tan²(θ_H)
        tan2 = r['tan2_theta_H']
        finite = np.isfinite(tan2) & np.isfinite(MR)
        if np.any(finite):
            axes[1].plot(tan2[finite], MR[finite] * 100,
                         lw=0.8, color=c, label=lbl)
 
    axes[0].set_xlabel(r'$(H/\rho_0)^2$  (T/µΩ·cm)²')
    axes[0].set_ylabel(r'$\Delta\rho/\rho_0$ (%)')
    axes[0].set_title('Plain Kohler')
    axes[0].legend(fontsize=6)
 
    axes[1].set_xlabel(r'$\tan^2\theta_H$')
    axes[1].set_ylabel(r'$\Delta\rho/\rho_0$ (%)')
    axes[1].set_title('Modified (quadrature) Kohler')
    axes[1].legend(fontsize=6)
 
    return fig, axes
 
 
def plot_HT_scaling(results_list, ax=None, figsize=None):
    """H/T scaling plot: ΔR/T vs H/T for each temperature.
 
    Data collapse onto a single curve tests the quadrature
    two-scattering-rate form τ⁻¹ ∝ √[(aT)² + (b·µ_B·H)²], which
    produces H-linear MR at high field (Protocol §4.2).
 
    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7)  / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
 
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
 
    for i, r in enumerate(results_list):
        T   = r['T_nominal_K']
        c   = colors[i % len(colors)]
        H_T = r['H_pos_Oe'] * 1e-4    # Tesla
        MR  = r['MR']
        finite = np.isfinite(MR)
        if not np.any(finite):
            continue
        ax.plot(H_T[finite] / T, MR[finite] * 100 / T,
                color=c, lw=0.8, label=r['T_label'])
 
    ax.set_xlabel(r'$H/T$  (T/K)')
    ax.set_ylabel(r'$(\Delta\rho/\rho_0)/T$  (%/K)')
    ax.set_title(r'$H/T$ scaling — quadrature MR test')
    ax.legend(fontsize=6)
 
    if created:
        plt.tight_layout()
    return ax

def plot_rxx_vs_T(results_list, ax=None, figsize=None, color='tab:blue'):
    """ρ_xx(H_ref) vs T with a linear fit (expected for strange-metal cuprates).

    ρ_xx is taken at the reference field used for each temperature's analysis
    (H_irr for SC-at-low-H temperatures, H→0 for fully-normal temperatures),
    so it represents the normal-state longitudinal resistivity.

    Parameters
    ----------
    results_list : list of dict
        Multi-T outputs of analyze_hall_mr.

    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    T    = np.array([r['T_nominal_K']    for r in results_list])
    rxx  = np.array([r['rxx_ref_Ohm_m']  for r in results_list])

    finite = np.isfinite(rxx) & np.isfinite(T)
    rxx_uOcm = _to_uOhm_cm(rxx)

    ax.plot(T[finite], rxx_uOcm[finite], 'o', color=color, ms=4, zorder=3,
            label=r'$\rho_{xx}(H_{\rm ref})$')

    # Linear fit: ρ_xx = A·T + B  (strange-metal / bad-metal T-linear scattering)
    if np.sum(finite) >= 2:
        coeffs, cov = np.polyfit(T[finite], rxx_uOcm[finite], deg=1, cov=True)
        A, B     = float(coeffs[0]), float(coeffs[1])
        A_err    = float(np.sqrt(cov[0, 0]))
        T_fit    = np.linspace(T[finite].min(), T[finite].max(), 300)
        ax.plot(T_fit, np.polyval(coeffs, T_fit), color='k', ls='--', lw=1.0,
                label=rf'$A\cdot T+B$,  $A={A:.3g}\pm{A_err:.1g}$ µΩ·cm/K')
        print(
            f"\n  ρ_xx(T) linear fit:\n"
            f"  A (dρ/dT)  = {A:.4g} ± {A_err:.2g}  µΩ·cm/K\n"
            f"  B (T=0)    = {B:.4g}  µΩ·cm\n"
            f"  [excludes {np.sum(~finite)} NaN temperatures]"
        )

    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(r'$\rho_{xx}(H_{\rm ref})$ (µΩ·cm)')
    ax.set_title(r'Longitudinal resistivity $\rho_{xx}$ vs $T$')
    ax.legend()
    return ax

def compute_T_star(results_list=None, T=None, rho=None,
                   y_threshold=0.95, high_T_frac=0.4,
                   rho_unit='Ohm_m'):
    """Estimate the pseudogap onset temperature T* from ρ(T) or R(T).

    Accepts either:
      • results_list : list of Hall analyze_hall_mr dicts
        (uses T_nominal_K, rxx_ref_Ohm_m), or
      • T, rho       : explicit arrays (any common length).

    rho_unit : {'Ohm_m', 'uOhm_cm', 'Ohm'}
        Unit of the resistivity/resistance series.  'Ohm_m' is converted
        to µΩ·cm for the fit display; 'Ohm' is left as resistance
        (scale-invariant for the normalised y-curve).

    Algorithm (unchanged):
    1. Linear-fit the high-T subset: ρ = a·T + ρ₀.
    2. y(T) = (ρ − ρ₀)/(a·T)  → 1 in the T-linear regime.
    3. Constrained log model:
           y = 1                     (T ≥ T₀)
           y = 1 − B·ln(T₀/T)        (T <  T₀),  B ≥ 0
       T* ≡ T₀.
    """
    if results_list is not None:
        T   = np.array([r['T_nominal_K']   for r in results_list], dtype=float)
        rho = np.array([r['rxx_ref_Ohm_m'] for r in results_list], dtype=float)
        rho_unit = 'Ohm_m'
    else:
        if T is None or rho is None:
            raise ValueError("compute_T_star: pass results_list or both T and rho")
        T   = np.asarray(T, dtype=float)
        rho = np.asarray(rho, dtype=float)

    finite = np.isfinite(T) & np.isfinite(rho) & (T > 0)
    T, rho = T[finite], rho[finite]

    empty = {
        'T_star_K': np.nan, 'T_star_err_K': np.nan,
        'a': np.nan, 'a_err': np.nan, 'rho0': np.nan,
        'y': np.array([]), 'T': T, 'poly': None,
        'fit_A': np.nan, 'fit_B': np.nan, 'fit_T0': np.nan,
        'y_threshold': y_threshold, 'rxx_uOhm_cm': np.array([]),
        'rho_unit': rho_unit,
    }
    if len(T) < 2:
        print("  [T*] fewer than 2 finite ρ(T)/R(T) points — cannot estimate T*.")
        return empty

    order = np.argsort(T)
    T, rho = T[order], rho[order]

    # Working series in "display" units (µΩ·cm for resistivity, Ohm for resistance)
    if rho_unit == 'Ohm_m':
        rxx_u = rho * _HALL_Ohm_m_to_uOhm_cm
        unit_str = 'µΩ·cm'
    elif rho_unit == 'uOhm_cm':
        rxx_u = rho
        unit_str = 'µΩ·cm'
    else:  # 'Ohm' — pure resistance; y is scale-invariant
        rxx_u = rho
        unit_str = 'Ω'


    # ── High-T linear fit for a = dρ/dT ────────────────────────────────
    n_hi = max(2, int(np.ceil(high_T_frac * len(T))))
    n_hi = min(n_hi, len(T))
    hi = slice(-n_hi, None)
    if n_hi >= 3:
        coeffs_lin, cov_lin = np.polyfit(T[hi], rxx_u[hi], deg=1, cov=True)
        a_err = float(np.sqrt(cov_lin[0, 0]))
    else:
        coeffs_lin = np.polyfit(T[hi], rxx_u[hi], deg=1)
        a_err = np.nan
    a    = float(coeffs_lin[0])
    rho0 = float(coeffs_lin[1])

    with np.errstate(divide='ignore', invalid='ignore'):
        y = (rxx_u - rho0) / (a * T)

    # ── Constrained log model via grid search over T₀ ─────────────────
    # y_fit = 1                     (T ≥ T₀)
    # y_fit = 1 - B·ln(T₀/T)        (T < T₀),  B ≥ 0
    #
    # For a fixed T₀ the optimal B is analytic:
    #   points above T₀ contribute (y_i − 1)²
    #   points below: minimise Σ[y_i − 1 + B·ln(T₀/T_i)]²
    #     → B = Σ(1−y_i)·L_i  /  Σ L_i²    with L_i = ln(T₀/T_i)
    #     (then clamp B ≥ 0)

    T_lo = float(T.min())
    T_hi = float(T.max())
    # Allow T₀ slightly outside the measured window for extrapolation
    T0_grid = np.unique(np.concatenate([
        np.linspace(max(T_lo * 0.5, 1.0), T_hi * 1.5, 400),
        T,  # always test the data abscissae themselves
    ]))

    best = {'rss': np.inf, 'T0': np.nan, 'B': np.nan}

    for T0 in T0_grid:
        if T0 <= 0:
            continue
        below = T < T0
        above = ~below
        rss = 0.0
        B = 0.0

        if np.any(above):
            rss += float(np.sum((y[above] - 1.0) ** 2))

        if np.any(below):
            L = np.log(T0 / T[below])          # > 0
            # avoid degenerate L≈0 (T very close to T₀)
            valid = L > 1e-12
            if np.any(valid):
                Lv = L[valid]
                yv = y[below][valid]
                denom = float(np.sum(Lv ** 2))
                if denom > 0:
                    B = float(np.sum((1.0 - yv) * Lv) / denom)
                B = max(B, 0.0)
                rss += float(np.sum((yv - (1.0 - B * Lv)) ** 2))
                # points with L≈0 treated as on the plateau
                if np.any(~valid):
                    rss += float(np.sum((y[below][~valid] - 1.0) ** 2))
            else:
                rss += float(np.sum((y[below] - 1.0) ** 2))

        if rss < best['rss']:
            best = {'rss': rss, 'T0': float(T0), 'B': float(B)}

    T0 = best['T0']
    B  = best['B']
    A  = 1.0   # plateau value (for API compatibility with earlier A - B ln T)

    def y_fit(t):
        t = np.asarray(t, dtype=float)
        out = np.ones_like(t, dtype=float)
        mask = t < T0
        if np.any(mask) and B > 0:
            out[mask] = 1.0 - B * np.log(T0 / t[mask])
        return out

    # T* ≡ T₀ (onset of departure from the plateau)
    T_star = T0

    # Also compute the y_threshold crossing on the fitted curve (T < T₀)
    # 1 - B·ln(T₀/T_cross) = y_threshold
    # → T_cross = T₀ · exp(−(1 − y_threshold)/B)
    T_cross = np.nan
    if B > 1e-12 and y_threshold < 1.0:
        T_cross = T0 * np.exp(-(1.0 - y_threshold) / B)

    resid = y - y_fit(T)
    rms = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else np.nan
    # dy/dT |_{T*} : just below T₀ the slope is B/T₀
    slope = (B / T0) if (np.isfinite(T0) and T0 > 0) else np.nan
    T_star_err = abs(rms / slope) if (np.isfinite(slope) and abs(slope) > 1e-12) else np.nan

    a_err_str = f"{a_err:.2g}" if np.isfinite(a_err) else "n/a"
    ts_err_str = f"{T_star_err:.1f}" if np.isfinite(T_star_err) else "n/a"
    cross_str = f"{T_cross:.1f} K" if np.isfinite(T_cross) else "n/a"
    print(
        f"\n  T* (pseudogap) estimate:\n"
        f"  a = dρ/dT  = {a:.4g} ± {a_err_str}  {unit_str}/K  "
        f"(from {n_hi} high-T points)\n"
        f"  ρ₀ / R₀    = {rho0:.4g}  {unit_str}\n"
        f"  constrained log fit:\n"
        f"    y = 1                     (T ≥ T₀)\n"
        f"    y = 1 − B·ln(T₀/T)        (T <  T₀)\n"
        f"    T₀ = {T0:.1f} K ,  B = {B:.4g}\n"
        f"  T* (≡ T₀)  = {T_star:.1f} ± {ts_err_str} K\n"
        f"  y={y_threshold} crossing on fit: {cross_str}\n"
    )

    return {
        'T_star_K': T_star, 'T_star_err_K': T_star_err,
        'T_cross_K': T_cross,
        'a': a, 'a_err': a_err, 'rho0': rho0,
        'y': y, 'T': T,
        'poly': None,
        'y_fit': y_fit,
        'fit_A': A, 'fit_B': B, 'fit_T0': T0,
        'y_threshold': y_threshold, 'rxx_uOhm_cm': rxx_u,
        'rho_unit': rho_unit, 'unit_str': unit_str,
    }


def plot_T_star(results_list=None, tstar_result=None, ax=None, figsize=None,
                color='tab:purple'):
    """Plot (ρ − ρ₀)/(a T) vs T and mark T*."""
    if tstar_result is None:
        if results_list is None:
            raise ValueError("plot_T_star: provide results_list or tstar_result")
        tstar_result = compute_T_star(results_list)

    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    T = tstar_result['T']
    y = tstar_result['y']
    if len(T) == 0 or len(y) == 0:   # <2 usable points: nothing to draw
        return ax

    unit = tstar_result.get('unit_str', 'µΩ·cm')
    y_lbl = r'$(R-R_0)/(aT)$' if unit == 'Ω' else r'$(\rho-\rho_0)/(aT)$'
    ax.plot(T, y, 'o', color=color, ms=4, zorder=3, label=y_lbl)

    y_fit = tstar_result.get('y_fit')
    if y_fit is not None and len(T) > 0:
        # Extend slightly below lowest T to show extrapolation
        t_min = max(T.min() * 0.7, 1.0)
        t_max = T.max() * 1.05
        T_fit = np.linspace(t_min, t_max, 500)
        ax.plot(T_fit, y_fit(T_fit), 'k--', lw=1.0,
                label=r'constrained $1 - B\ln(T_0/T)$')

    ax.axhline(1.0, color='gray', ls=':', lw=0.6, alpha=0.7)
    ax.axhline(tstar_result['y_threshold'], color='gray', ls=':', lw=0.7)

    Ts = tstar_result['T_star_K']
    if np.isfinite(Ts):
        err = tstar_result['T_star_err_K']
        err_str = f"{err:.1f}" if np.isfinite(err) else "?"
        ax.axvline(Ts, color='tab:red', ls='--', lw=1.0,
                   label=rf"$T^*={Ts:.1f}\pm{err_str}$ K")

    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(y_lbl)
    ax.set_title(r'Pseudogap scaling — $T^*$')
    ax.legend()
    return ax


def plot_ryx_vs_T(results_list, ax=None, figsize=None, color='tab:green'):
    """ρ_yx (fitted Hall signal) vs T — no fit, for visual inspection.

    ρ_yx is taken from the R_H linear fit evaluated at H_ref (the maximum
    field in the fit window), so it is immune to the low-field antisymmetri-
    sation noise that plagues the raw ryx_odd at small Hall-to-misalignment
    signal ratios.

    Returns
    -------
    ax
    """
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    T    = np.array([r['T_nominal_K']       for r in results_list])
    ryx  = np.array([r['ryx_at_ref_Ohm_m']  for r in results_list])

    finite = np.isfinite(ryx) & np.isfinite(T)
    ryx_uOcm = _to_uOhm_cm(ryx)

    ax.plot(T[finite], ryx_uOcm[finite], 'o', color=color, ms=4,
            label=r'$\rho_{yx}(H_{\rm ref})$ from R_H fit')

    ax.axhline(0, color='gray', ls=':', lw=0.5)
    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(r'$\rho_{yx}(H_{\rm ref})$ (µΩ·cm)')
    ax.set_title(r'Hall resistivity $\rho_{yx}$ vs $T$ (fitted, at $H_{\rm ref}$)')
    ax.legend()
    if created:
        plt.tight_layout()
    return ax

# ==================================================================
# Command-line interface
#
# Each plot type gets one (parser-builder, runner) pair registered in
# PLOT_TYPES below. Adding a new measurement type later (I-V, etc.)
# means writing its own analyze_*/plot_* functions above, plus one
# more entry here -- main() itself never needs to change.
# ==================================================================


def rt_series_for_T_star(data, branch=None, thickness_m=None,
                         width_m=None, length_m=None, area_m2=None,
                         T_min=None, T_max=None):
    """Build (T, rho_or_R, rho_unit) from an analyze_RT dict.

    Geometry (optional), matching the Hall convention:
        geom = t * (w/l)  if w and l given
             = t          if only thickness
             = area/l     if area (cross-section) and length given
             = None       -> use raw R in Ohm (y-curve still valid)

    branch : None | 'cooldown' | 'warmup'
        If set and data has branches, restrict to that branch.
    T_min, T_max : float or None
        Inclusive temperature window (K).  Used to exclude the
        superconducting region below Tc (and optionally a margin).
    """
    T = np.asarray(data['T'], dtype=float)
    R = np.asarray(data['R'], dtype=float)
    if branch is not None and 'branch' in data:
        m = data['branch'] == branch
        T, R = T[m], R[m]

    finite = np.isfinite(T) & np.isfinite(R) & (T > 0)
    T, R = T[finite], R[finite]
    if T_min is not None:
        m = T >= float(T_min)
        T, R = T[m], R[m]
    if T_max is not None:
        m = T <= float(T_max)
        T, R = T[m], R[m]

    # Resolve geometric factor → resistivity in Ohm·m if possible
    geom = None
    if thickness_m is not None and width_m is not None and length_m is not None:
        if length_m > 0:
            geom = float(thickness_m) * (float(width_m) / float(length_m))
    elif thickness_m is not None:
        geom = float(thickness_m)
    elif area_m2 is not None and length_m is not None and length_m > 0:
        geom = float(area_m2) / float(length_m)

    if geom is not None and geom > 0:
        rho = R * geom          # Ohm * m = Ohm·m  (bar geometry)
        return T, rho, 'Ohm_m'
    return T, R, 'Ohm'



def plot_RT_vs_T_linear(T, rho, rho_unit='Ohm', ax=None, figsize=None,
                        color='tab:blue', label=None):
    """R(T) or rho(T) with a high-T linear overlay (RT analogue of plot_rxx_vs_T)."""
    created = ax is None
    if created:
        w = (figsize[0] if figsize else 8.6) / 2.54
        h = (figsize[1] if figsize else 7.0) / 2.54
        fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)

    T = np.asarray(T, dtype=float)
    rho = np.asarray(rho, dtype=float)
    finite = np.isfinite(T) & np.isfinite(rho)
    T, rho = T[finite], rho[finite]

    if rho_unit == 'Ohm_m':
        y = rho * _HALL_Ohm_m_to_uOhm_cm
        ylab = r'$\rho$ ($\mu\Omega\cdot$cm)'
        unit = 'uOhm_cm'
    elif rho_unit == 'uOhm_cm':
        y = rho
        ylab = r'$\rho$ ($\mu\Omega\cdot$cm)'
        unit = 'uOhm_cm'
    else:
        y = rho
        ylab = r'$R$ ($\Omega$)'
        unit = 'Ohm'

    default_lbl = r'$\rho(T)$' if unit != 'Ohm' else r'$R(T)$'
    ax.plot(T, y, 'o', color=color, ms=2, zorder=3,
            label=label or default_lbl)

    if len(T) >= 2:
        coeffs, cov = np.polyfit(T, y, deg=1, cov=True)
        A, B = float(coeffs[0]), float(coeffs[1])
        A_err = float(np.sqrt(cov[0, 0]))
        T_fit = np.linspace(T.min(), T.max(), 300)
        ax.plot(T_fit, np.polyval(coeffs, T_fit), 'k--', lw=1.0,
                label=rf'$A\cdot T+B$,  $A={A:.3g}\pm{A_err:.1g}$')
        print(
            f"\n  R(T)/rho(T) linear fit:\n"
            f"  A (d/dT) = {A:.4g} ± {A_err:.2g}  {unit}/K\n"
            f"  B (T=0)  = {B:.4g}  {unit}"
        )

    ax.set_xlabel(r'$T$ (K)')
    ax.set_ylabel(ylab)
    ax.set_title(r'Longitudinal $R(T)$ / $\rho(T)$')
    ax.legend(loc="upper right")
    return ax


def _add_RT_parser(subparsers):
    """Define the `RT` subcommand: arguments + help text only."""

    p = subparsers.add_parser(
        "RT",
        help="Resistance vs. Temperature",
    )

    p.add_argument(
        "csv_files",
        nargs="+",
        help="One or more measurement CSV file(s) to plot together",
    )

    p.add_argument(
        "--bridge",
        type=int,
        default=1,
        help="Bridge channel to use (default: 1)",
    )

    p.add_argument(
        "--errorbars",
        action="store_true",
        help="Plot with error bars (default: off)",
    )
    p.add_argument(
        "--plot-points-line",
        action="store_true",
        help="Plot half-size circles connected by a line",
    )

    p.add_argument(
        "--branches",
        action="store_true",
        help="Color cooldown/warmup branches separately",
    )

    p.add_argument(
        "--no-split",
        action="store_true",
        help="Do not split data into cooldown/warmup branches",
    )

    p.add_argument(
        "--skip-points",
        type=int,
        default=0,
        help=(
            "Discard this many points from the start of the run "
            "(e.g. excitation-current SNR calibration points)"
        ),
    )

    p.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help=(
            "Legend label(s), one per CSV file "
            "(defaults to each file's name)"
        ),
    )

    p.add_argument(
        "-o",
        "--output",
        default="RT_plot.pdf",
        help="Output figure path (default: RT_plot.pdf)",
    )

    p.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        default=(12.0, 8.5),
        metavar=("WIDTH_CM", "HEIGHT_CM"),
        help="Figure size in cm (default: 8.6 6.0)",
    )

    p.add_argument(
        "--zoom",
        nargs=2,
        type=float,
        action="append",
        metavar=("XMIN", "XMAX"),
        default=None,
        help=(
            "Also produce a zoomed-in version of the plot "
            "restricted to [XMIN, XMAX] (in K). Repeatable "
            "for multiple windows, e.g.: "
            "--zoom 2 12 --zoom 25 40. "
            "Each zoom is saved with a '_zoom_XMIN-XMAX' suffix."
        ),
    )

    p.add_argument(
        "--fit-range",
        nargs=2,
        type=float,
        metavar=("TMIN", "TMAX"),
        default=None,
        help=(
            "Temperature window (K) for a weighted linear fit "
            "to the normal-state R(T). Fit results are always "
            "printed to stdout. Use --show-fit-on to also draw "
            "the line on specific panels."
        ),
    )

    p.add_argument(
        "--fit-branch",
        choices=["cooldown", "warmup"],
        default=None,
        help=(
            "Restrict the linear fit to one branch "
            "(default: use all points in the fit window)"
        ),
    )

    p.add_argument(
        "--show-fit-on",
        nargs="+",
        default=None,
        metavar="PANEL",
        help=(
            "Panel(s) on which to draw the linear fit line. "
            "Use 'main' for the full-range plot and/or "
            "'zoom1', 'zoom2', ... referring to the --zoom "
            "windows."
        ),
    )

    p.add_argument(
        "--find-tc",
        action="store_true",
        help=(
            "Determine the superconducting Tc by finding where R "
            "drops to a fraction (--tc-criterion) of the normal-state R. "
            "If branches are present, Tc is computed per branch "
            "and averaged."
        ),
    )

    p.add_argument(
        "--tc-criterion",
        type=float,
        default=0.5,
        metavar="FRACTION",
        help=(
            "Fraction of R_normal that defines Tc "
            "(default: 0.5 = midpoint). Use 0.9 for onset, "
            "0.1 for near-zero resistance."
        ),
    )

    p.add_argument(
        "--tc-normal-range",
        nargs=2,
        type=float,
        metavar=("TMIN", "TMAX"),
        default=None,
        help=(
            "Temperature window (K) for computing the normal-state "
            "resistance R_normal."
        ),
    )

    # --------------------------------------------------------------
    # New dR/dT analysis
    # --------------------------------------------------------------
    p.add_argument(
        "--drdt",
        action="store_true",
        help=(
            "For a single R(T) dataset, plot dR/dT on a secondary "
            "y-axis and determine Tc from the temperature where "
            "dR/dT is maximum. If branches are present, Tc is "
            "computed independently for cooldown and warmup and "
            "their mean is printed. The same dR/dT curve is also "
            "shown in all --zoom panels."
        ),
    )

    p.add_argument(
        "--normalized",
        action="store_true",
        help=(
            "Plot R/R(T_ref) instead of R. Applies to the main "
            "plot and all zoom panels."
        ),
    )

    p.add_argument(
        "--rrr",
        action="store_true",
        help=(
            "Compute and print the Residual Resistance Ratio "
            "RRR = R(T_high) / R(T_low)."
        ),
    )

    p.add_argument(
        "--rrr-temp",
        type=float,
        default=None,
        metavar="T_LOW",
        help=(
            "Temperature just above Tc for the RRR denominator, "
            "in K. Required when --rrr is used."
        ),
    )

    p.add_argument(
        "--rrr-window",
        type=float,
        default=10,
        metavar="DT",
        help=(
            "Half-width in K of the averaging window around "
            "--rrr-temp when computing R_low."
        ),
    )

    p.add_argument(
        "--source",
        choices=["ppms", "rack"],
        default="rack",
        help=(
            "Instrument that produced the CSV file(s): "
            "'ppms' for PPMS/MultiVu, "
            "'rack' for the custom rack with lock-in amplifier."
        ),
    )

    p.add_argument(
        "--current",
        type=float,
        default=None,
        metavar="AMPS",
        help=(
            "Source current in Amperes. Required when "
            "--source rack is used. Resistance is calculated "
            "as R = V / I."
        ),
    )

    p.add_argument(
        "--channel",
        type=int,
        default=2,
        choices=[1, 2, 3],
        metavar="{1,2,3}",
        help=(
            "Lock-in amplifier channel to read from the rack CSV "
            "(1→R1, 2→R2, 3→R3). Default: 2."
        ),
    )

    p.add_argument(
        "--rack-signals",
        nargs="*",
        default=None,
        help=(
            "For source='rack', specify multiple signal columns "
            "and optional legends, e.g. "
            "'X1:Josephson' 'R2:bottom_flake' X2:top_flake. "
            "Each item is 'col' or 'col:legend'."
        ),
    )


    p.add_argument(
        '--T-star', action='store_true',
        help='Estimate pseudogap T* from R(T) (same analysis as Hall ρ_xx) '
             'and save R(T)/ρ(T) + T* scaling plots.',
    )
    p.add_argument(
        '--T-star-branch', choices=['both', 'cooldown', 'warmup'],
        default='both',
        help='Which R(T) branch to use for T* (default: both).',
    )
    p.add_argument(
        '--T-star-range', nargs=2, type=float, default=None,
        metavar=('TMIN', 'TMAX'),
        help='Explicit temperature window (K) for the T* fit. '
             'Overrides automatic Tc-based windowing.',
    )
    p.add_argument(
        '--T-star-Tc-offset', type=float, default=0.0, metavar='DK',
        help='When auto-windowing: fit only T >= Tc + offset (K). '
             'Default 0 (start at Tc). Typical: 5–20 K above Tc.',
    )
    p.add_argument(
        '--area', type=float, default=None, metavar='UM2',
        help='Cross-section area in µm² for converting R→ρ '
             '(needs --length). ρ = R · (A/L).',
    )
    p.add_argument(
        '--length', type=float, default=None, metavar='UM',
        help='Voltage-lead distance in µm (with --area or Hall-like geometry).',
    )
    p.add_argument(
        '--thickness', type=float, default=None, metavar='M',
        help='Film/crystal thickness in metres for ρ = R·t·(w/l) or ρ = R·t.',
    )
    p.add_argument(
        '--width', type=float, default=None, metavar='M',
        help='Sample width in metres (with --thickness and --length).',
    )

    return p



def _parse_iv_temp_grid_from_filename(filepath):
    """Extract T_initial, T_final, T_step from a multi-T IV filename.

    Recognises patterns such as:
        2to35K, 2to35k, 2.5to40K
        0.5Kstep, 0.5kstep, 1Kstep

    Returns
    -------
    dict with optional keys 'T_initial', 'T_final', 'T_step' (floats, K).
    """
    name = os.path.basename(str(filepath))
    out = {}
    m = re.search(r'(?i)(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)\s*k', name)
    if m:
        out['T_initial'] = float(m.group(1))
        out['T_final'] = float(m.group(2))
    m = re.search(r'(?i)(\d+(?:\.\d+)?)\s*k\s*step', name)
    if m:
        out['T_step'] = float(m.group(1))
    return out


def _check_grid_fit(n_total, n_pps, n_grid=None, iv_bf=True):
    """Warn when the number of file rows does not fit the temperature grid.

    One temperature uses stride = 2N-1 rows (forward + backward sharing the
    turnaround point).  If the grid end (T_final) is known the file must hold
    exactly n_grid · stride rows; otherwise the row count must at least be a
    multiple of stride.  When a different points-per-sweep would make the file
    fit exactly, that value is suggested.
    """
    stride = (2 * n_pps - 1) if iv_bf else n_pps
    if n_grid is not None:
        if n_total == n_grid * stride:
            return True
        msg = (f"file has {n_total} rows but the grid expects {n_grid} setpoints "
               f"× {stride} rows = {n_grid * stride} (points_per_sweep={n_pps}).")
        N_imp = (n_total / n_grid + 1.0) / 2.0 if iv_bf else n_total / n_grid
        if N_imp > 1 and abs(N_imp - round(N_imp)) < 1e-9 and int(round(N_imp)) != n_pps:
            msg += (f" The file fits the grid exactly with "
                    f"--points-per-sweep {int(round(N_imp))}.")
        else:
            msg += (f" That is {n_total / stride:.2f} complete temperatures: either the "
                    "measurement is incomplete or --T-initial/--T-final/--T-step/"
                    "--points-per-sweep do not match the file.")
    else:
        if n_total % stride == 0:
            return True
        msg = (f"file has {n_total} rows, not a multiple of {stride} rows/T "
               f"(points_per_sweep={n_pps}); last temperature is incomplete or "
               "--points-per-sweep is wrong.")
    print(f"  [segment] ⚠ WARNING: row count does not fit the grid: {msg}")
    return False


def _fmt_T_list(Ts, max_items=6):
    items = [f"{t:g}" for t in Ts]
    if len(items) <= max_items:
        return ", ".join(items)
    return ", ".join(items[:3]) + " … " + ", ".join(items[-2:]) + f"  ({len(items)} setpoints)"


def _report_segment_issues(n_setpoints, n_usable, missing, fwd_only, dropped,
                           off_grid, tol_T, n_pps):
    """One clear per-temperature data-quality summary after segmentation."""
    if n_usable == n_setpoints and not (fwd_only or dropped or off_grid):
        print(f"  [segment] data check: all {n_setpoints} setpoints complete "
              f"(F+B, Tsample within ±{tol_T:g} K of setpoint)")
        return
    print(f"  [segment] data check: {n_usable}/{n_setpoints} setpoints usable")
    if missing:
        print(f"    ⚠ no data (file ended before): {_fmt_T_list(missing)} K")
    if fwd_only:
        print(f"    ⚠ forward sweep only (backward incomplete): "
              f"{_fmt_T_list(fwd_only)} K  → no Ir_eff, β_c, split-sweep plots")
    if dropped:
        print(f"    ⚠ dropped (too few points / no current range): "
              f"{_fmt_T_list(dropped)} K")
    if off_grid:
        worst = max(off_grid, key=lambda x: abs(x[1]))
        print(f"    ⚠ mean Tsample differs from the setpoint by > {tol_T:g} K in "
              f"{len(off_grid)} segment(s) (worst: {worst[1]:+.2f} K at "
              f"{worst[0]:g} K) → segments are probably misaligned; check "
              f"--points-per-sweep (now {n_pps}), --T-initial and --T-step")


def segment_multi_t_iv(filepath, channel_dV="R2", channel_dI="X1",
                       T_max=None, T_step=None, T_initial=None, T_final=None,
                       min_points=30, phase_channel=None, di_sense_R=1e3,
                       points_per_sweep=DEFAULT_POINTS_PER_SWEEP, T_round=None,
                       iv_bf=False, dI_T_range=None):
    """Split a multi-T rack IV file into per-temperature F+B datasets.

    Data placement does **not** use measured Tsample rounding.  Instead:

    1. Resolve the temperature grid:
       ``T_k = T_initial + k * T_step``, k = 0, 1, ... until ``T_final``
       (and/or ``T_max`` if given).
       Missing values are filled from the filename
       (e.g. ``2to35K_0.5Kstep`` → 2, 35, 0.5).
       ``T_round`` is accepted only as a deprecated alias of ``T_step``.

    2. Walk the file chronologically.  Each temperature uses
       ``2N - 1`` samples with a **shared turnaround** point:
       F = N points, B = N points, last F ≡ first B (not stored twice).

    3. Assign consecutive (F, B) pairs to setpoints ``T_k``.

    Phase-corrected dV/dI is always computed (see ``_phase_corrected_dVdI``).

    When ``dI_T_range=(T_lo, T_hi)`` is supplied, only temperatures inside
    that window use their measured dI.  Outside the window the average
    point-to-point dI spectrum (computed on the reliable window, MAD-cleaned
    to remove sharp sourcemeter-step peaks, and mapped onto each outer-T
    current grid) is used instead.  A terminal message reports how many
    temperatures fall into each category and how many peaks were cleaned.

    Measured Tsample is still stored for diagnostics but does not decide
    which points belong to which temperature.

    Returns
    -------
    list of dict
    """
    # --- resolve temperature grid ---
    meta = _parse_iv_temp_grid_from_filename(filepath)
    if T_step is None and T_round is not None:
        T_step = T_round  # backward-compatible alias
    if T_step is None:
        T_step = meta.get('T_step')
    if T_initial is None:
        T_initial = meta.get('T_initial')
    if T_final is None:
        T_final = meta.get('T_final')

    if T_step is None or T_step <= 0:
        raise ValueError(
            "Temperature step unknown. Pass --T-step (K) or encode it in the "
            "filename as e.g. '0.5Kstep'."
        )
    if T_initial is None:
        raise ValueError(
            "T_initial unknown. Pass --T-initial (K) or encode it in the "
            "filename as e.g. '2to35K'."
        )

    T_step = float(T_step)
    T_initial = float(T_initial)
    T_final_f = float(T_final) if T_final is not None else None
    T_max_f = float(T_max) if T_max is not None else None
    # Inclusive upper bound for setpoints
    T_stop = T_final_f
    if T_max_f is not None:
        T_stop = T_max_f if T_stop is None else min(T_stop, T_max_f)

    # Build setpoint list: T_initial, T_initial+step, ... <= T_stop (if set)
    setpoints = []
    for k in range(10001):
        Tk = round(T_initial + k * T_step, 6)
        if T_stop is not None and Tk > T_stop + 1e-9:
            break
        setpoints.append(Tk)

    n_pps = int(points_per_sweep) if points_per_sweep is not None else 0
    if n_pps <= 0:
        raise ValueError(
            "points_per_sweep must be > 0 for grid-based multi-T segmentation."
        )

    df = _load_csv_rack(filepath, mode="iv",
                        channel_dV=channel_dV, channel_dI=channel_dI,
                        phase_channel=phase_channel)
    df = df.copy().reset_index(drop=True)
    n_total = len(df)
    R_s = float(di_sense_R) if di_sense_R is not None else 1e3
    stride = (2 * n_pps - 1) if iv_bf else n_pps
    if T_final_f is not None:      # full grid of the measurement (before --T-max)
        n_grid = int(np.floor((T_final_f - T_initial) / T_step + 1e-9)) + 1
        _check_grid_fit(n_total, n_pps, n_grid, iv_bf)
    else:
        _check_grid_fit(n_total, n_pps, None, iv_bf)
        setpoints = setpoints[:int(np.ceil(n_total / stride))]

    print(
        f"  [segment] T grid: {T_initial:g} → "
        f"{(T_stop if T_stop is not None else T_final_f or '?')} K  "
        f"step={T_step:g} K  ({len(setpoints)} setpoints)  "
        f"N_sweep={n_pps}  file_rows={n_total}"
    )

    # Parse dI reliability policy (None | "none" | (T_lo, T_hi))
    dI_policy = _parse_dI_T_range_arg(dI_T_range)
    dI_lo = dI_hi = None
    dV_only_all = False
    if dI_policy == "none":
        dV_only_all = True
        print(
            "  [dI-T-range] no usable dI at any temperature (policy=none).  "
            "dV/dI will not be formed; maps and diagnostics plot dV only."
        )
    elif isinstance(dI_policy, tuple):
        dI_lo, dI_hi = dI_policy
        print(
            f"  [dI-T-range] reliable dI window: [{dI_lo:g}, {dI_hi:g}] K.  "
            f"Outside this window the average dI spectrum from the window "
            f"(MAD-cleaned to remove sharp sourcemeter peaks) will be mapped "
            f"onto each temperature's current grid."
        )

    def _pack(sub, branch, is_bf, T_set, use_measured_dI=True,
              avg_dI_I=None, avg_dI_val=None, dV_only=False):
        I = sub["Current (A)"].to_numpy(dtype=float)
        if len(I) < min_points or (np.nanmax(I) - np.nanmin(I) < 1e-9):
            return None
        V = sub["Voltage (V)"].to_numpy(dtype=float)
        dV = sub["dV"].to_numpy(dtype=float)
        dI_V = sub["dI"].to_numpy(dtype=float)
        T = sub["Tsample"].to_numpy(dtype=float)
        theta_dI = (
            sub["theta_dI"].to_numpy(dtype=float)
            if "theta_dI" in sub.columns
            else np.zeros(len(I))
        )
        theta_dV = (
            sub["theta_dV"].to_numpy(dtype=float)
            if "theta_dV" in sub.columns
            else np.zeros(len(I))
        )
        phase = (
            sub["phase"].to_numpy(dtype=float)
            if "phase" in sub.columns
            else theta_dV
        )

        if dV_only:
            # No usable dI: keep dV, leave dI / dVdI undefined
            dI = np.full(len(I), np.nan)
            dVdI = np.full(len(I), np.nan)
        elif use_measured_dI:
            dVdI = _phase_corrected_dVdI(dI_V, dV, theta_dI, theta_dV, R_s)
            with np.errstate(divide="ignore", invalid="ignore"):
                dI = np.where(np.abs(dVdI) > 1e-30, dV / dVdI, np.nan)
        else:
            # Map the average dI spectrum onto this temperature's current grid
            if avg_dI_I is None or avg_dI_val is None or len(avg_dI_I) < 2:
                dVdI = np.full(len(I), np.nan)
                dI = np.full(len(I), np.nan)
            else:
                dI = np.interp(I, avg_dI_I, avg_dI_val,
                               left=np.nan, right=np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dVdI = np.where(np.abs(dI) > 1e-30, dV / dI, np.nan)

        return {
            "I": I, "V": V, "dV": dV, "dI": dI, "dI_V": dI_V, "dVdI": dVdI,
            "T": T, "phase": phase,
            "phase_channel": (
                sub["phase_channel"].iloc[0]
                if "phase_channel" in sub.columns else phase_channel
            ),
            "theta_dI": theta_dI, "theta_dV": theta_dV,
            "di_sense_R": R_s,
            "channel_dV": str(channel_dV), "channel_dI": str(channel_dI),
            "branch": branch, "source": "rack", "is_bf": is_bf,
            "T_mean": float(T_set),
            "T_setpoint": float(T_set),
            "T_label": f"{float(T_set):.1f}",
            "n_forward": int(np.sum(branch == "forward")),
            "n_backward": int(np.sum(branch == "backward")),
            "dI_from_average": (not use_measured_dI) and (not dV_only),
            "dV_only": bool(dV_only),
        }

    datasets = []
    # Shared turnaround: the last sample of F is the first sample of B
    # (instrument does not record that point twice).  Per temperature:
    #   F = rows [i0, i0+N)
    #   B = rows [i0+N-1, i0+N-1+N)   # includes shared endpoint
    #   stride = 2N - 1
    if iv_bf:
        print(f"  [segment] IV-BF: shared turnaround, stride={stride} rows/T  "
              f"(F={n_pps}, B={n_pps}, 1 shared)")
    else:
        print(f"  [segment] forward-only IV: stride={stride} rows/T")
    tol_T = max(0.25 * T_step, 0.05)
    missing, fwd_only, dropped, off_grid = [], [], [], []
    reliable_packs = []   # (I, dI_physical) from the dI-T-range window

    for k, T_set in enumerate(setpoints):
        i0 = k * stride
        if i0 >= n_total:
            missing = list(setpoints[k:])
            break

        i_f1 = min(i0 + n_pps, n_total)
        i_b0 = i_f1 - 1 if i_f1 > i0 else i_f1   # shared last-F / first-B
        i_b1 = min(i_b0 + n_pps, n_total)
        fwd = df.iloc[i0:i_f1]
        bwd = (df.iloc[i_b0:i_b1] if (iv_bf and i_b0 < n_total)
               else df.iloc[0:0])

        if iv_bf and len(bwd) >= max(min_points, n_pps // 2):
            # concat keeps the shared row in both branches (duplicate index ok)
            sub = pd.concat([fwd, bwd], axis=0)
            branch = np.array(
                ["forward"] * len(fwd) + ["backward"] * len(bwd),
                dtype=object,
            )
            is_bf = True
        else:
            sub = fwd
            branch = np.full(len(fwd), "forward", dtype=object)
            is_bf = False
            if iv_bf:
                fwd_only.append(T_set)

        if dV_only_all:
            in_window = False
            packed = _pack(sub, branch, is_bf, T_set, dV_only=True)
        else:
            in_window = (
                dI_lo is None
                or (dI_lo - 1e-9 <= T_set <= dI_hi + 1e-9)
            )
            # When a window is set, outer temperatures are marked for later
            # average mapping (use_measured_dI=False); they get dI_from_average.
            packed = _pack(
                sub, branch, is_bf, T_set,
                use_measured_dI=in_window if dI_lo is not None else True,
            )
        if packed is None:
            dropped.append(T_set)
            continue
        if (not dV_only_all) and in_window and dI_lo is not None:
            # Collect reliable (I, dI) for later averaging
            mask = np.isfinite(packed["I"]) & np.isfinite(packed["dI"])
            if np.count_nonzero(mask) >= 2:
                reliable_packs.append(
                    (packed["I"][mask].copy(), packed["dI"][mask].copy())
                )
        dev = float(np.nanmean(packed["T"]) - T_set) if np.any(np.isfinite(packed["T"])) else np.nan
        packed["T_dev_K"] = dev
        if np.isfinite(dev) and abs(dev) > tol_T:
            off_grid.append((T_set, dev))
        datasets.append(packed)

    # Build average dI spectrum from the reliable window and re-pack outer Ts
    if dI_lo is not None and reliable_packs:
        # Use a common current grid spanning the union of all reliable I ranges
        I_min = min(p[0].min() for p in reliable_packs)
        I_max = max(p[0].max() for p in reliable_packs)
        n_grid_pts = max(len(p[0]) for p in reliable_packs)
        I_common = np.linspace(I_min, I_max, n_grid_pts)
        dI_stack = []
        for I_r, dI_r in reliable_packs:
            order = np.argsort(I_r)
            dI_interp = np.interp(I_common, I_r[order], dI_r[order],
                                  left=np.nan, right=np.nan)
            dI_stack.append(dI_interp)
        avg_dI = np.nanmean(np.vstack(dI_stack), axis=0)

        # MAD peak cleaning: low-T spectra often contain sharp dI spikes from
        # denser sourcemeter steps.  Those spikes survive the average and would
        # dominate dV/dI at high T.  Replace them with a local median baseline
        # so only the overall magnitude of dI is preserved.
        avg_dI, n_peaks_cleaned = _mad_clean_spectrum(
            avg_dI, window=11, mad_thresh=5.0,
        )

        good = np.isfinite(avg_dI)
        avg_dI_I = I_common[good]
        avg_dI_val = avg_dI[good]

        n_outer = 0
        for i, d in enumerate(datasets):
            if d.get("dI_from_average", False):
                # Re-compute with the average spectrum
                I = d["I"]
                dV = d["dV"]
                dI_mapped = np.interp(I, avg_dI_I, avg_dI_val,
                                      left=np.nan, right=np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dVdI_mapped = np.where(
                        np.abs(dI_mapped) > 1e-30, dV / dI_mapped, np.nan
                    )
                d["dI"] = dI_mapped
                d["dVdI"] = dVdI_mapped
                n_outer += 1
        n_inner = len(datasets) - n_outer
        print(
            f"  [dI-T-range] {n_inner} temperature(s) used measured dI; "
            f"{n_outer} temperature(s) used average dI spectrum from "
            f"[{dI_lo:g}, {dI_hi:g}] K "
            f"({len(reliable_packs)} spectra averaged, "
            f"{n_peaks_cleaned} MAD peak(s) cleaned)."
        )
    elif dI_lo is not None:
        # Window was requested but nothing usable inside it → fall back to dV-only
        print(
            "  [dI-T-range] WARNING: no usable spectra inside the requested "
            f"window [{dI_lo:g}, {dI_hi:g}] K — switching all temperatures to "
            "dV-only (no dV/dI)."
        )
        for d in datasets:
            d["dI"] = np.full_like(d["I"], np.nan, dtype=float)
            d["dVdI"] = np.full_like(d["I"], np.nan, dtype=float)
            d["dI_from_average"] = False
            d["dV_only"] = True
    elif dV_only_all:
        n_dv = sum(1 for d in datasets if d.get("dV_only"))
        print(
            f"  [dI-T-range] {n_dv} temperature(s) in dV-only mode "
            "(no dV/dI formed)."
        )

    _report_segment_issues(len(setpoints), len(datasets), missing, fwd_only,
                           dropped, off_grid, tol_T, n_pps)
    return datasets


def _pick_rn_reference_segment(datasets, tc_for_rn):
    """Return (index, T_mean) of the first segment with T_mean <= tc_for_rn − 2.

    Raises ValueError if none exists.
    """
    if tc_for_rn is None:
        return None, None
    target = float(tc_for_rn) - 2.0
    candidates = []
    for i, d in enumerate(datasets):
        Tm = float(d.get('T_mean', np.nanmean(d.get('T', [np.nan]))))
        if np.isfinite(Tm) and Tm <= target + 1e-9:
            candidates.append((i, Tm))
    if not candidates:
        raise ValueError(
            f"--tc-for-rn={tc_for_rn:g} K requires a data segment with "
            f"T <= {target:g} K (Tc−2). None found among "
            f"{len(datasets)} segment(s)."
        )
    # Prefer the highest T still <= Tc−2 (closest to the definition)
    candidates.sort(key=lambda x: -x[1])
    i_best, T_best = candidates[0]
    Ts_all = np.unique([float(d.get('T_mean', np.nan)) for d in datasets])
    Ts_all = Ts_all[np.isfinite(Ts_all)]
    dT = float(np.median(np.diff(Ts_all))) if len(Ts_all) >= 2 else 1.0
    if "T_setpoint" in datasets[i_best] and target - T_best > 1.5 * dT:
        print(f"  [Rn] ⚠ WARNING: no segment near Tc−2 = {target:g} K; using the "
              f"nearest lower temperature {T_best:g} K ({target - T_best:.2f} K below). "
              f"Data above {float(np.max(Ts_all)):g} K are missing or the segmentation "
              f"is misaligned (see the [segment] data check).")
    return i_best, T_best


_IV_ADVANCED_KEYS = {
    'beta_c', 'Q', 'C_uF/cm2', 'f_p_GHz',
    'beta_c_eff', 'Q_eff', 'C_eff_uF/cm2', 'f_p_eff_GHz',
    'Diode_Efficiency_%',
    'gap_V_mV', 'Delta_meV', 'peaks_V_mV', 'didv_plot',
}
_IV_DEFAULT_ORDER = [
    'T_K', 'is_bf', 'Ic_definition',
    'Ic+_f_mA', 'Ic-_f_mA', 'Ic+_b_mA', 'Ic-_b_mA',
    'Ic_eff+_f_mA', 'Ir_eff+_b_mA', 'Ic_eff_method', 'Ir_eff_method',
    'Rn+_mOhm', 'Rn-_mOhm', 'Rn_mean_mOhm', 'Rn_from_T_K',
    'Jc_kA/cm2', 'Jc_eff_kA/cm2', 'IcRn_mV', 'IcRn_eff_mV',
    'JcRn_V/m2',
]
_IV_ADVANCED_ORDER = [
    'Diode_Efficiency_%',
    'beta_c', 'Q', 'C_uF/cm2', 'f_p_GHz',
    'beta_c_eff', 'Q_eff', 'C_eff_uF/cm2', 'f_p_eff_GHz',
    'gap_V_mV', 'Delta_meV', 'peaks_V_mV', 'didv_plot',
]


def _ic_method_note(key, params):
    """Human-readable note on how an Ic / Rn entry of ``params`` was obtained."""
    frac = params.get('ic_rho_frac')
    frac_s = f"{frac:g}" if isinstance(frac, (int, float)) and np.isfinite(frac) else "?"
    if key in ('Ic_eff+_f_mA', 'Ir_eff+_b_mA'):
        m = params.get('Ic_eff_method' if key.startswith('Ic') else 'Ir_eff_method')
        if m == 'rho_crit':
            return f"  (V/(Rn·I) > {frac_s}, always)"
        if m == 'rho_resistive':
            return "  (resistive at lowest |I| → Ic = 0)"
        return ""
    if key == 'Rn_mean_mOhm':
        rt = params.get('Rn_from_T_K')
        if rt is not None and np.isfinite(rt) and abs(rt - params.get('T_K', rt)) > 0.05:
            return f"  (calculated from {rt:.2f} K data)"
        return ""
    m = (params.get("Ic_fallback") or {}).get(key)
    if m == 'rho_crit':
        return f"  (fallback: V/(Rn·I) > {frac_s})"
    if m == 'rho_resistive':
        return "  (fallback: resistive at lowest |I| → Ic = 0)"
    return ""


def _format_param_line(key, val, params, width=22, indent="  ", sep=" = "):
    """One formatted ``key = value  (note)`` line (log file and terminal)."""
    if isinstance(val, float):
        if not np.isfinite(val):
            return f"{indent}{key:{width}s}{sep}nan"
        txt = f"{val:.6g}"
    else:
        txt = str(val)
    return f"{indent}{key:{width}s}{sep}{txt}{_ic_method_note(key, params)}"


def _write_params_block(fh, params, advanced):
    """Write the analysis-results sections of a per-T ``analysis.log``."""
    def_keys = [k for k in _IV_DEFAULT_ORDER if k in params]
    def_keys += [k for k in params
                 if k not in _IV_DEFAULT_ORDER
                 and k not in _IV_ADVANCED_KEYS and k != 'Ic_fallback']
    fh.write("\n--- analysis results (default) ---\n")
    for k in def_keys:
        fh.write(_format_param_line(k, params[k], params) + "\n")
    if advanced:
        adv_keys = [k for k in _IV_ADVANCED_ORDER if k in params]
        adv_keys += [k for k in params
                     if k in _IV_ADVANCED_KEYS and k not in _IV_ADVANCED_ORDER]
        fh.write("\n--- advanced analysis ---\n")
        for k in adv_keys:
            fh.write(_format_param_line(k, params[k], params) + "\n")


def run_per_T_iv_from_multi_t_file(filepath, channel_dV="R2", channel_dI="X1",
                                   T_max=None, T_step=None, T_initial=None,
                                   T_final=None, min_points=30,
                                   out_root="singles", figsize=(12.0, 8.5),
                                   do_analyze=True, area_um2=1.0,
                                   rn_criterion=0.5, ic_span=10,
                                   outlier_thresh=5.0, diff_threshold=0.001,
                                   advanced=False, ic_I_min=None, ic_I_max=None,
                                   split_sweeps=False, show_ic_eff=False,
                                   tc_for_rn=None, include_phase=False,
                                   phase_channel=None, di_sense_R=1e3,
                                   points_per_sweep=DEFAULT_POINTS_PER_SWEEP, plot_points_line=False,
                                   show_ic_lines=True,
                                   ic_rho_frac=0.03, datasets=None,
                                   label_key="T_label", label_suffix="K",
                                   extra_log=None, iv_bf=False,
                                   ic_dvdi_ranges=None, pre_jump_offset=0,
                                   range_axis="T", dI_T_range=None):
    """Per-temperature IV diagnostics + parameter logs under ``singles/``.

    Layout
    ------
    singles/
      10.0K/
        analysis.log
        10.0K_iv.pdf
        10.0K_dvdI.pdf
        ...
      10.5K/
        ...
    """
    if datasets is None:
        datasets = segment_multi_t_iv(
            filepath, channel_dV=channel_dV, channel_dI=channel_dI,
            T_max=T_max, T_step=T_step, T_initial=T_initial, T_final=T_final,
            min_points=min_points,
            phase_channel=phase_channel, di_sense_R=di_sense_R,
            points_per_sweep=points_per_sweep, iv_bf=iv_bf,
            dI_T_range=dI_T_range,
        )
    else:  # reuse the map segmentation (it used min_points=3)
        datasets = [d for d in datasets if len(d["I"]) >= min_points]
    if not datasets:
        print("  [per-T] no temperature segments found "
              f"(T_step={T_step}, T_initial={T_initial}, T_max={T_max}, "
              f"min_points={min_points})")
        return []

    os.makedirs(out_root, exist_ok=True)
    print(f"  [per-T] {len(datasets)} temperature segment(s) → {out_root}/")

    # Rn reference at T ≈ Tc−2 (if requested)
    rn_override = None
    rn_from_T = None
    rn_ref_idx = None
    if tc_for_rn is not None and do_analyze:
        rn_ref_idx, rn_from_T = _pick_rn_reference_segment(datasets, tc_for_rn)
        ref = datasets[rn_ref_idx]
        ref_params = compute_iv_parameters(
            ref, area_um2=area_um2, rn_criterion=rn_criterion,
            ic_span=ic_span, outlier_thresh=outlier_thresh,
            diff_threshold=diff_threshold, advanced=False,
            figsize=figsize, ic_I_min=ic_I_min, ic_I_max=ic_I_max,
            advanced_quiet=True, ic_rho_frac=ic_rho_frac,
            pre_jump_offset=pre_jump_offset, use_jump_ic=False,
        )
        rn_override = ref_params.get('Rn_mean_mOhm', np.nan)
        if not np.isfinite(rn_override):
            raise ValueError(
                f"Rn fit failed on reference segment T={rn_from_T:.2f} K "
                f"(tc_for_rn={tc_for_rn:g})."
            )
        print(f"  [Rn] reference T={rn_from_T:.2f} K  "
              f"Rn_mean={rn_override:.6g} mOhm  (Tc={tc_for_rn:g}, Tc−2)")

    all_params = []
    if ic_dvdi_ranges and (ic_I_min is None and ic_I_max is None):
        warnings.warn(
            "Ic dV/dI jump method requested via --ic-dvdi-range without "
            "--ic-I-min / --ic-I-max. A current search window is strongly "
            "advised to avoid spurious jumps at large |I|.",
            UserWarning, stacklevel=2,
        )
        print("  ⚠  --ic-dvdi-range active without --ic-I-min/--ic-I-max; "
              "a search window is advised.")

    for i, data in enumerate(datasets):
        T_lab = data[label_key]
        if iv_bf and not data.get("is_bf", False):
            print(f"    ⚠ T = {T_lab} K: forward sweep only (n_backward = "
                  f"{data.get('n_backward', 0)}) — no Ir_eff, β_c or split-sweep plots")
        folder = os.path.join(out_root, f"{T_lab}{label_suffix}")
        os.makedirs(folder, exist_ok=True)
        base_name = os.path.join(folder, f"{T_lab}{label_suffix}")

        params = {}
        if do_analyze:
            use_override = rn_override is not None and i != rn_ref_idx
            # Axis value for --ic-dvdi-range membership
            if range_axis == "H":
                axis_val = data.get("H_x_Oe", np.nan)
            else:
                axis_val = data.get("T_mean", np.nan)
                if not np.isfinite(axis_val):
                    try:
                        axis_val = float(T_lab)
                    except (TypeError, ValueError):
                        axis_val = np.nan
            use_jump = _in_ic_dvdi_range(axis_val, ic_dvdi_ranges)
            params = compute_iv_parameters(
                data, area_um2=area_um2, rn_criterion=rn_criterion,
                ic_span=ic_span, outlier_thresh=outlier_thresh,
                diff_threshold=diff_threshold, advanced=advanced,
                figsize=figsize,
                ic_I_min=ic_I_min, ic_I_max=ic_I_max,
                rn_override_mOhm=(rn_override if use_override else None),
                rn_from_T_K=(rn_from_T if use_override else None),
                advanced_outdir=folder,
                advanced_quiet=True, ic_rho_frac=ic_rho_frac,
                pre_jump_offset=pre_jump_offset,
                use_jump_ic=use_jump,
            )
            all_params.append(params)

        # Plotting: jump-range → jump Ic lines only; else → Ic_eff lines.
        # show_ic_lines=False means --no-ic-lines → suppress both families.
        # Ic_eff is always computed and stored in the log for comparison.
        _def = (params or {}).get("Ic_definition", "rho_eff")
        if show_ic_lines:
            _show_lines = (_def == "jump_dvdi")
            _show_eff = (_def == "rho_eff")
        else:
            _show_lines = False
            _show_eff = False
        plot_iv_diagnostics(
            data, base_name=base_name, figsize=figsize,
            split_sweeps=split_sweeps, ic_params=params or None,
            show_ic_eff=_show_eff, show_ic_lines=_show_lines,
            include_phase=include_phase,
            plot_points_line=plot_points_line,
        )

        # Persist dV/dI vs I for later map reconstruction (Fraunhofer, etc.)
        # Forward current sweep only; two columns: I(A), dV/dI(Ohm).
        dvdi_path = os.path.join(folder, "dVdI.dat")
        try:
            br = np.asarray(data.get("branch", np.array([])))
            if br.size == len(data["I"]) and np.any(br == "forward"):
                m = br == "forward"
            else:
                m = np.ones(len(data["I"]), dtype=bool)
            I_out = np.asarray(data["I"], dtype=float)[m]
            Z_out = np.asarray(data["dVdI"], dtype=float)[m]
            order = np.argsort(I_out)
            I_out, Z_out = I_out[order], Z_out[order]
            with open(dvdi_path, "w", encoding="utf-8") as fh:
                fh.write("# Current_A    dVdI_Ohm\n")
                for ii, zz in zip(I_out, Z_out):
                    if np.isfinite(ii) and np.isfinite(zz):
                        fh.write(f"{ii:.10g}  {zz:.10g}\n")
                    elif np.isfinite(ii):
                        fh.write(f"{ii:.10g}  nan\n")
        except Exception as exc:
            print(f"    ⚠ could not write {dvdi_path}: {exc}")

        # Log file
        log_path = os.path.join(folder, "analysis.log")
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write("IV single-T analysis (from multi-T map file)\n")
            fh.write(f"{'='*60}\n")
            fh.write(f"source_file : {os.path.abspath(filepath)}\n")
            fh.write(f"{label_key:12s}: {T_lab}{' K' if label_suffix == 'K' else ''}\n")
            fh.write(f"T_mean      : {data['T_mean']:.4f} K\n")
            if extra_log is not None:
                extra_log(fh, data)
            fh.write(f"n_points    : {len(data['I'])}\n")
            fh.write(f"is_bf       : {data.get('is_bf')}\n")
            fh.write("data_status : " + ("complete (F+B)" if data.get('is_bf') else
                     f"forward only, n_backward = {data.get('n_backward', 0)}") + "\n")
            fh.write(f"T_dev (mean Tsample − setpoint) : {data.get('T_dev_K', float('nan')):+.3f} K\n")
            fh.write(f"I range (A) : {np.nanmin(data['I']):.6g} … "
                     f"{np.nanmax(data['I']):.6g}\n")
            fh.write("\n--- input parameters ---\n")
            fh.write(f"channel_dV     = {channel_dV}\n")
            fh.write(f"channel_dI     = {channel_dI}\n")
            fh.write(f"di_sense_R    = {di_sense_R} Ohm  (dI_A = V_LIA / R; dV/dI in Ohm)\n")
            fh.write(f"T_max          = {T_max}\n")
            fh.write(f"T_step         = {T_step} K\n")
            fh.write(f"T_initial      = {T_initial} K\n")
            fh.write(f"T_final        = {T_final} K\n")
            fh.write(f"min_points     = {min_points}\n")
            fh.write(f"area_um2       = {area_um2}\n")
            fh.write(f"ic_span        = {ic_span}\n")
            fh.write(f"outlier_thresh = {outlier_thresh}\n")
            fh.write(f"diff_threshold = {diff_threshold}\n")
            fh.write(f"ic_I_min (A)   = {ic_I_min}\n")
            fh.write(f"ic_I_max (A)   = {ic_I_max}\n")
            fh.write(f"rn_criterion   = {rn_criterion}  (|I| > crit·max|I|)\n")
            fh.write(f"points_per_sweep = {points_per_sweep}\n")
            fh.write(f"advanced       = {advanced}\n")
            fh.write(f"ic_rho_frac    = {ic_rho_frac}  (Ic_eff: V/(Rn·I) > frac)\n")
            fh.write(f"pre_jump_offset = {pre_jump_offset}\n")
            fh.write(f"ic_dvdi_ranges = {ic_dvdi_ranges}\n")
            if params:
                ic_def = params.get("Ic_definition", "rho_eff")
                fh.write("\n--- Ic definition for this run ---\n")
                if ic_def == "jump_dvdi":
                    fh.write("  USE_IC       : Ic  (dV/dI jump method)\n")
                    fh.write("  USE_IC_EFF   : no  (stored for reference only)\n")
                    fh.write("  Ic_definition: jump_dvdi\n")
                else:
                    fh.write("  USE_IC       : no\n")
                    fh.write("  USE_IC_EFF   : Ic_eff  (rho criterion)\n")
                    fh.write("  Ic_definition: rho_eff\n")
                _write_params_block(fh, params, advanced)
            fh.write(f"\nplots saved as {base_name}_*.pdf\n")
            fh.write(f"dVdI data    : {os.path.join(folder, 'dVdI.dat')}\n")
            if advanced and params.get("didv_plot"):
                fh.write(f"dI/dV gap plot : {params['didv_plot']}\n")

        print(f"    {label_key.split('_')[0]} = {T_lab}{label_suffix}  →  {folder}/")

    return all_params


# ==================================================================
# Fraunhofer pattern: multi-H IV files  (IV mode, --multi-h-file)
#
# File layout assumed (same convention as the multi-T files):
#   * one IV loop per field value, 2N-1 rows with a shared turnaround
#     (N = --points-per-sweep): current forward (N rows) + backward (N rows)
#   * H is stepped from H0 to H1 in steps of --H-step.  With --BF the
#     file continues with the backward H sweep H1 -> H0 (same H values,
#     reversed order, H1 measured again).
# The "Hsample" channel is NOT used as the field value when --H-range is
# given (too noisy); it is only used to estimate the field error/noise.
# ==================================================================

_OE_TO_MT = 0.1  # 1 Oe = 1e-4 T = 0.1 mT (same convention as the Hall code)


def _edges_from_centers(c, fallback_width=1.0):
    """Cell edges for pcolormesh from sorted cell centres."""
    c = np.asarray(c, dtype=float)
    if len(c) == 1:
        w = float(fallback_width) if fallback_width and fallback_width > 0 else 1.0
        return np.array([c[0] - 0.5 * w, c[0] + 0.5 * w])
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid,
                           [c[-1] + (c[-1] - mid[-1])]])


def _detect_H_turnaround(H_means, min_frac=0.25):
    """Index of the last forward segment if the H trend reverses, else None."""
    H = np.asarray(H_means, dtype=float)
    n = len(H)
    if n < 6 or not np.any(np.isfinite(H)):
        return None
    k = max(2, n // 5)
    s = np.sign(np.nanmedian(np.diff(H[:k + 1])))
    if s == 0 or not np.isfinite(s):
        return None
    i = int(np.nanargmax(s * H))
    span = s * (H[i] - H[0])
    drop = s * (H[i] - H[-1])
    if i < n - 1 and span > 0 and drop > min_frac * span:
        return i
    return None


def segment_multi_h_iv(filepath, channel_dV="R2", channel_dI="X1", H_step=None,
                       H_range=None, H_max=None, BF=False, min_points=30,
                       phase_channel="theta2", di_sense_R=1e3,
                       points_per_sweep=DEFAULT_POINTS_PER_SWEEP, iv_bf=False):
    """Split a multi-H rack IV file into one F+B (current) dataset per field.

    Returns a list of dicts compatible with ``compute_iv_parameters`` /
    ``plot_iv_diagnostics`` plus the H bookkeeping keys:
        H_x_Oe        field used for plotting (nominal from --H-step if set, else mean)
        H_nominal_Oe  nearest --H-step grid value (NaN if --H-step omitted)
        H_mean_Oe, H_std_Oe, H_sem_Oe, H_dev_Oe (mean - nominal),
        H_min_Oe, H_max_Oe, n_H_pts, H_branch ('fwd'/'bwd'), H_label, seg_index
    """
    n_pps = int(points_per_sweep) if points_per_sweep is not None else 0
    if n_pps <= 0:
        raise ValueError("points_per_sweep must be > 0 for multi-H segmentation.")
    if H_range is not None and len(H_range) != 2:
        raise ValueError("--H-range takes exactly two values (Oe): H_lo H_hi.")
    stride = (2 * n_pps - 1) if iv_bf else n_pps

    df = _load_csv_rack(filepath, mode="iv", channel_dV=channel_dV,
                        channel_dI=channel_dI, phase_channel=phase_channel)
    df = df.copy().reset_index(drop=True)
    H_raw = pd.read_csv(filepath, usecols=["Hsample"])["Hsample"].to_numpy(dtype=float)
    n_total = len(df)
    if len(H_raw) != n_total:
        raise ValueError("Row count mismatch between IV columns and Hsample.")
    n_seg = n_total // stride
    if n_seg == 0:
        raise ValueError(f"File has {n_total} rows; need at least {stride} "
                         f"for one IV loop (iv_bf={iv_bf}).")
    leftover = n_total - n_seg * stride
    R_s = float(di_sense_R) if di_sense_R else 1e3

    print(f"  [segment-H] file_rows={n_total}  N_sweep={n_pps}  "
          f"IV-BF={iv_bf}  stride={stride}  -> {n_seg} IV loop(s)"
          + (f"  ({leftover} leftover rows ignored)" if leftover else ""))

    H_mean_all = np.array([np.nanmean(H_raw[k * stride:(k + 1) * stride])
                           for k in range(n_seg)])
    H_nom = np.full(n_seg, np.nan)
    hbranch = np.full(n_seg, "ign", dtype=object)

    # Branch labels from the measured Hsample trend (shared turnaround
    # is automatic: the extreme is the last fwd / first bwd point).
    # --H-range is applied later as a *plot/analysis window*, not as the
    # measurement grid definition.
    #
    # Important: without --BF, every kept segment is labelled "fwd" so that
    # no IV loop is discarded as "bwd".  A false mid-sweep turnaround
    # detection would otherwise silently drop half the Ic points.
    i_turn = _detect_H_turnaround(H_mean_all)
    if not BF:
        hbranch[:] = "fwd"
        if i_turn is not None:
            print(f"  [segment-H] H turnaround detected at segment {i_turn} "
                  f"(Hmean ≈ {H_mean_all[i_turn]:.4g} Oe) but --BF not set: "
                  f"all {n_seg} loops kept as forward (use --BF for two panels).")
        i_turn = None  # no shared-turnaround duplication without BF
    elif i_turn is not None:
        hbranch[:i_turn + 1] = "fwd"
        hbranch[i_turn + 1:] = "bwd"
        print(f"  [segment-H] H turnaround at segment {i_turn} "
              f"(Hmean ≈ {H_mean_all[i_turn]:.4g} Oe); "
              f"fwd={i_turn + 1}, bwd={n_seg - i_turn - 1}")
    else:
        half = n_seg // 2
        hbranch[:half] = "fwd"
        hbranch[half:] = "bwd"
        print("  [segment-H] WARNING: no H turnaround detected in "
              "Hsample; --BF splits the file in two equal halves.")

    # Optional nominal grid from --H-step using the measured H span
    if H_step is not None and float(H_step) > 0:
        step = float(H_step)
        H_valid = H_mean_all[np.isfinite(H_mean_all)]
        if len(H_valid):
            H_lo_m = float(np.min(H_valid))
            H_hi_m = float(np.max(H_valid))
            # Snap to a regular grid covering the measured span
            n0 = int(np.floor(H_lo_m / step - 1e-9))
            n1 = int(np.ceil(H_hi_m / step + 1e-9))
            grid = step * np.arange(n0, n1 + 1)
            for k in range(n_seg):
                if not np.isfinite(H_mean_all[k]):
                    continue
                H_nom[k] = float(grid[np.argmin(np.abs(grid - H_mean_all[k]))])
            print(f"  [segment-H] nominal grid from --H-step={step:g} Oe "
                  f"(measured span {H_lo_m:.4g} … {H_hi_m:.4g} Oe)")

    has_bwd = bool(np.any(hbranch == "bwd"))
    n_bwd = int(np.sum(hbranch == "bwd"))
    if has_bwd and not BF:
        print(f"  [segment-H] NOTE: a backward H-sweep measurement exists in "
              f"this file ({n_bwd} IV loops). Only the forward H sweep is "
              f"analysed/plotted; use --BF to include the backward sweep.")
    if BF and not has_bwd:
        print("  [segment-H] WARNING: --BF set but no backward H sweep was "
              "found in the file.")

    datasets = []
    n_skip_hmax = 0
    for k in range(n_seg):
        b = hbranch[k]
        if b == "ign" or (b == "bwd" and not BF):
            continue
        i0 = k * stride
        Hs = H_raw[i0:i0 + stride]
        Hs_f = Hs[np.isfinite(Hs)]
        H_mean = float(np.mean(Hs_f)) if len(Hs_f) else np.nan
        H_std = float(np.std(Hs_f, ddof=1)) if len(Hs_f) > 1 else np.nan
        H_sem = H_std / np.sqrt(len(Hs_f)) if np.isfinite(H_std) else np.nan
        H_nominal = float(H_nom[k])
        # Map / Ic axis uses the physical mean Hsample so each IV loop keeps
        # a unique field position.  Snapping to --H-step (nominal) collapsed
        # neighbouring loops onto the same x and hid Ic markers.
        # Nominal remains available as H_nominal_Oe for logs / bookkeeping.
        H_x = H_mean
        if not np.isfinite(H_x):
            continue
        if H_max is not None and abs(H_x) > float(H_max) + 1e-9:
            n_skip_hmax += 1
            continue
        if H_range is not None:
            H_lo = min(float(H_range[0]), float(H_range[1]))
            H_hi = max(float(H_range[0]), float(H_range[1]))
            # Window on the physical field (mean Hsample), independent of
            # whether the map axis later uses nominal or --H-mean.
            H_for_window = H_mean if np.isfinite(H_mean) else H_x
            if H_for_window < H_lo - 1e-9 or H_for_window > H_hi + 1e-9:
                n_skip_hmax += 1  # reuse counter for window skips
                continue

        fwd = df.iloc[i0:i0 + n_pps]
        bwd = (df.iloc[i0 + n_pps - 1:i0 + stride] if iv_bf
               else df.iloc[0:0])
        if iv_bf and len(bwd) >= max(min_points, n_pps // 2):
            sub = pd.concat([fwd, bwd], axis=0)
            branch = np.array(["forward"] * len(fwd) + ["backward"] * len(bwd),
                              dtype=object)
            is_bf = True
        else:
            sub = fwd
            branch = np.full(len(fwd), "forward", dtype=object)
            is_bf = False

        I = sub["Current (A)"].to_numpy(dtype=float)
        if len(I) < min_points or (np.nanmax(I) - np.nanmin(I) < 1e-9):
            continue
        V = sub["Voltage (V)"].to_numpy(dtype=float)
        dV = sub["dV"].to_numpy(dtype=float)
        dI_V = sub["dI"].to_numpy(dtype=float)
        T = sub["Tsample"].to_numpy(dtype=float)
        theta_dI = (sub["theta_dI"].to_numpy(dtype=float)
                    if "theta_dI" in sub.columns else np.zeros(len(I)))
        theta_dV = (sub["theta_dV"].to_numpy(dtype=float)
                    if "theta_dV" in sub.columns else np.zeros(len(I)))
        phase = (sub["phase"].to_numpy(dtype=float) if "phase" in sub.columns
                 else theta_dV)
        dVdI = _phase_corrected_dVdI(dI_V, dV, theta_dI, theta_dV, R_s)
        with np.errstate(divide="ignore", invalid="ignore"):
            dI = np.where(np.abs(dVdI) > 1e-30, dV / dVdI, np.nan)
        T_mean = float(np.nanmean(T))
        lab = f"H{H_x:+.1f}Oe"
        if BF:
            lab += "_Hfwd" if b == "fwd" else "_Hbwd"
        datasets.append({
            "I": I, "V": V, "dV": dV, "dI": dI, "dI_V": dI_V, "dVdI": dVdI,
            "T": T, "phase": phase, "phase_channel": phase_channel,
            "theta_dI": theta_dI, "theta_dV": theta_dV,
            "di_sense_R": R_s, "channel_dV": str(channel_dV),
            "channel_dI": str(channel_dI),
            "branch": branch, "source": "rack",
            "is_bf": is_bf,
            "T_mean": T_mean, "T_label": f"{T_mean:.1f}",
            "n_forward": int(np.sum(branch == "forward")),
            "n_backward": int(np.sum(branch == "backward")),
            # --- H bookkeeping ---
            "H_x_Oe": float(H_x), "H_nominal_Oe": H_nominal,
            "H_mean_Oe": H_mean, "H_std_Oe": H_std, "H_sem_Oe": H_sem,
            "H_dev_Oe": (H_mean - H_nominal) if np.isfinite(H_nominal) else np.nan,
            "H_min_Oe": float(np.min(Hs_f)) if len(Hs_f) else np.nan,
            "H_max_Oe": float(np.max(Hs_f)) if len(Hs_f) else np.nan,
            "n_H_pts": int(len(Hs_f)),
            "H_branch": str(b), "H_label": lab, "seg_index": k,
            "H_from_range": False,  # H-range is a keep-window, not a grid source
        })

    if n_skip_hmax:
        bits = []
        if H_max is not None:
            bits.append(f"--H-max={H_max:g}")
        if H_range is not None:
            bits.append(f"--H-range [{min(H_range):g}, {max(H_range):g}]")
        print(f"  [segment-H] skipped {n_skip_hmax} loop(s) outside "
              + (" / ".join(bits) if bits else "window") + " Oe")

    # Shared turnaround: the last forward segment is also the first of the
    # return sweep and is not measured twice.  Duplicate it into the bwd
    # branch so both intensity-map panels show that field point.
    if BF:
        fwd_ds = [d for d in datasets if d["H_branch"] == "fwd"]
        bwd_ds = [d for d in datasets if d["H_branch"] == "bwd"]
        if fwd_ds and bwd_ds and i_turn is not None:
            # last fwd by segment index
            turn = max(fwd_ds, key=lambda d: d.get("seg_index", -1))
            H_turn = turn.get("H_x_Oe", np.nan)
            already = any(
                abs(d.get("H_x_Oe", np.nan) - H_turn) < 1e-6
                for d in bwd_ds if np.isfinite(d.get("H_x_Oe", np.nan))
            )
            if not already and np.isfinite(H_turn):
                dup = dict(turn)
                dup["H_branch"] = "bwd"
                dup["H_label"] = f"H{H_turn:+.1f}Oe_Hbwd"
                datasets.append(dup)
                print(f"  [segment-H] shared turnaround {H_turn:g} Oe "
                      f"copied into backward sweep for the map")

    print(f"  [segment-H] {len(datasets)} IV loop(s) kept "
          f"(forward: {sum(d['H_branch'] == 'fwd' for d in datasets)}, "
          f"backward: {sum(d['H_branch'] == 'bwd' for d in datasets)})")
    return datasets


def _format_H_noise_report(datasets):
    """Human-readable summary of the Hsample noise (terminal / general analysis)."""
    lines = ["  [H-noise] estimated from the 'Hsample' channel "
             "(all points of each IV loop):"]
    for br, name in (("fwd", "forward"), ("bwd", "backward")):
        sub = [d for d in datasets if d["H_branch"] == br]
        if not sub:
            continue
        std = np.array([d["H_std_Oe"] for d in sub], dtype=float)
        dev = np.array([d["H_dev_Oe"] for d in sub], dtype=float)
        ptp = np.array([d["H_max_Oe"] - d["H_min_Oe"] for d in sub], dtype=float)
        lines.append(f"    {name} sweep ({len(sub)} loops)")
        lines.append(f"      within-loop std : mean {np.nanmean(std):.3g} Oe, "
                     f"max {np.nanmax(std):.3g} Oe  "
                     f"({np.nanmean(std) * _OE_TO_MT:.3g} mT mean)")
        lines.append(f"      within-loop p-p : mean {np.nanmean(ptp):.3g} Oe, "
                     f"max {np.nanmax(ptp):.3g} Oe")
        if np.any(np.isfinite(dev)):
            lines.append(f"      <Hsample> - H_nominal : mean {np.nanmean(dev):.3g} Oe, "
                         f"rms {np.sqrt(np.nanmean(dev ** 2)):.3g} Oe, "
                         f"max |.| {np.nanmax(np.abs(dev)):.3g} Oe")
    return "\n".join(lines)


def _write_H_log_block(fh, d):
    """Extra block for analysis.log of every single-H IV analysis."""
    fh.write("\n--- H-field info (multi-H file) ---\n")
    fh.write(f"H_branch        : {d['H_branch']}  (field sweep direction)\n")
    src = ("nominal from --H-range/--H-step" if d.get("H_from_range")
           else "mean of Hsample")
    fh.write(f"H_used          : {d['H_x_Oe']:.4f} Oe = "
             f"{d['H_x_Oe'] * _OE_TO_MT:.4f} mT  ({src})\n")
    if np.isfinite(d["H_nominal_Oe"]):
        fh.write(f"H_nominal       : {d['H_nominal_Oe']:.4f} Oe\n")
    fh.write(f"Hsample_mean    : {d['H_mean_Oe']:.4f} Oe\n")
    fh.write(f"Hsample_std     : {d['H_std_Oe']:.4g} Oe  "
             f"({d['H_std_Oe'] * _OE_TO_MT:.4g} mT)  [field noise within loop]\n")
    fh.write(f"Hsample_sem     : {d['H_sem_Oe']:.4g} Oe  (std/sqrt(n))\n")
    fh.write(f"Hsample_min/max : {d['H_min_Oe']:.4f} / {d['H_max_Oe']:.4f} Oe\n")
    if np.isfinite(d["H_dev_Oe"]):
        fh.write(f"Hsample-H_nom   : {d['H_dev_Oe']:.4g} Oe  [offset of measured vs intended field]\n")
    fh.write(f"n_Hsample_pts   : {d['n_H_pts']}\n")


def plot_Fraunhofer_dvdi_map(datasets, output, BF=False, full_I=False,
                             figsize=(12.0, 8.5), clim_pct=(2, 98),
                             params_list=None, show_ic_eff=False,
                             H_step=None, I_range_A=None, Rn_Ohm=None):
    """Intensity map: x = mu0 H (mT), y = current (or I·Rn), colour = dV/dI.

    For each field the *forward current sweep* is used (one value per I).
    Only I > 0 is drawn unless ``full_I``.  With ``BF`` two stacked panels
    (forward H sweep on top, backward H sweep below) share the x axis and
    the colour scale.

    Gaps on the common current grid (different I steps between loops) are
    filled by 1-D linear interpolation along I; the mean number of filled
    cells per IV is printed.  ``I_range_A`` is an optional (I_min,) or
    (I_min, I_max) in Amperes constraining the plotted current window.

    If ``Rn_Ohm`` is given (normal-state resistance in Ohm):
      * y-axis is I·Rn in mV
      * colour is (dV/dI)/Rn  (dimensionless)
      * Ic overlays are also converted to I·Rn (mV)
    """
    set_paper_style()
    branches = ["fwd", "bwd"] if BF else ["fwd"]
    cols = {}
    for b in branches:
        idx = [i for i, d in enumerate(datasets) if d["H_branch"] == b]
        if idx:
            cols[b] = idx
    if not cols:
        print("  [map-H] no data to plot.")
        return

    use_rn = Rn_Ohm is not None and float(Rn_Ohm) > 0
    Rn = float(Rn_Ohm) if use_rn else None

    def _get_IZ(d):
        m = (np.asarray(d["branch"]) == "forward")
        I_A = np.asarray(d["I"], dtype=float)[m]
        Z_ohm = np.asarray(d["dVdI"], dtype=float)[m]
        keep = np.isfinite(I_A) & np.isfinite(Z_ohm)
        if not full_I:
            keep &= I_A > 0
        I_A, Z_ohm = I_A[keep], Z_ohm[keep]
        if use_rn:
            # y: I·Rn in mV;  colour: (dV/dI)/Rn dimensionless
            y = I_A * Rn * 1e3
            z = Z_ohm / Rn
        else:
            y = I_A * 1e6          # µA
            z = Z_ohm              # Ohm
        return y, z

    used = [i for idx in cols.values() for i in idx]
    I_all, Z_all = [], []
    for i in used:
        I, Z = _get_IZ(datasets[i])
        I_all.append(I)
        Z_all.append(Z)
    if not any(len(I) for I in I_all):
        print("  [map-H] no finite current points - map not produced.")
        return
    I_ref = max(I_all, key=len)
    I_ref = np.unique(np.round(I_ref, 6))

    # Optional current window (Amperes → plot units)
    if I_range_A is not None and len(I_range_A) >= 1:
        a_lo = float(I_range_A[0])
        if len(I_range_A) >= 2 and I_range_A[1] is not None:
            a_hi = float(I_range_A[1])
        else:
            # recover max |I| from plot units
            ymax = float(np.nanmax(np.abs(np.concatenate(
                [a for a in I_all if len(a)]))))
            a_hi = (ymax / (Rn * 1e3)) if use_rn else (ymax * 1e-6)
        if a_hi < a_lo:
            a_lo, a_hi = a_hi, a_lo
        if use_rn:
            i_lo, i_hi = a_lo * Rn * 1e3, a_hi * Rn * 1e3
        else:
            i_lo, i_hi = a_lo * 1e6, a_hi * 1e6
        I_ref = I_ref[(I_ref >= i_lo - 1e-9) & (I_ref <= i_hi + 1e-9)]
        print(f"  [map-H] I window: {a_lo:.4g} – {a_hi:.4g} A"
              + (f"  →  {i_lo:.4g} – {i_hi:.4g} mV (I·Rn)" if use_rn
                 else f"  →  {i_lo:.4g} – {i_hi:.4g} µA"))

    if len(I_ref) < 2:
        print("  [map-H] fewer than 2 current points - map not produced.")
        return
    I_edges = _edges_from_centers(I_ref)
    Zc = np.concatenate([z for z in Z_all if len(z)])
    vmin, vmax = np.nanpercentile(Zc, list(clim_pct))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(Zc)), float(np.nanmax(Zc))
    if use_rn:
        print(f"  [map-H] Rn = {Rn:g} Ohm;  {Zc.size:,} points; "
              f"(dV/dI)/Rn colour range ({clim_pct[0]}-{clim_pct[1]}th pct): "
              f"{vmin:.4g} - {vmax:.4g}")
    else:
        print(f"  [map-H] {Zc.size:,} points; dV/dI colour range "
              f"({clim_pct[0]}-{clim_pct[1]}th pct): {vmin:.3f} - {vmax:.3f} Ohm")

    nrow = len(cols)
    w, h = figsize[0] / 2.54, figsize[1] / 2.54
    fig, axes = plt.subplots(nrow, 1, sharex=True, constrained_layout=True,
                             figsize=(w, h * (1.0 if nrow == 1 else 1.6)))
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("jet")
    x_lo, x_hi = np.inf, -np.inf
    im = None
    fallback_w = (float(H_step) * _OE_TO_MT) if H_step else 1.0
    fill_counts = []

    # Bright overlay colours for contrast on jet
    c_ic = "#00FF00"       # bright green — jump Ic
    c_ic_eff = "#FFFFFF"   # white — Ic_eff
    c_ir_eff = "#00FFFF"   # cyan — Ir_eff

    def _fill_gaps_1d(col):
        """Linear-interpolate NaNs along the current axis; return n_filled."""
        col = np.asarray(col, dtype=float).copy()
        n = len(col)
        good = np.isfinite(col)
        n_miss = int(np.count_nonzero(~good))
        if n_miss == 0 or not np.any(good):
            return col, 0
        idx = np.arange(n)
        col[~good] = np.interp(idx[~good], idx[good], col[good])
        # do not extrapolate beyond measured ends — restore edge NaNs
        first, last = int(np.argmax(good)), int(n - 1 - np.argmax(good[::-1]))
        if first > 0:
            col[:first] = np.nan
        if last < n - 1:
            col[last + 1:] = np.nan
        n_filled = int(np.count_nonzero(np.isfinite(col) & ~good))
        return col, n_filled

    def _ic_to_y(ic_mA):
        """Convert Ic in mA to plot y units (µA or I·Rn in mV)."""
        arr = np.asarray(ic_mA, dtype=float)
        if use_rn:
            return arr * Rn          # mA * Ohm = mV
        return arr * 1e3             # mA → µA

    for ax, (b, idx) in zip(axes, cols.items()):
        x = np.array([datasets[i]["H_x_Oe"] for i in idx], dtype=float) * _OE_TO_MT
        order = np.argsort(x)
        idx = [idx[o] for o in order]
        x = x[order]
        # Tiny jitter for exact numeric duplicates so pcolormesh edges stay
        # strictly increasing (otherwise a whole column can vanish).
        for j in range(1, len(x)):
            if np.isfinite(x[j]) and np.isfinite(x[j - 1]) and x[j] <= x[j - 1]:
                x[j] = x[j - 1] + 1e-6
        grid = np.full((len(I_ref), len(idx)), np.nan)
        for j, i in enumerate(idx):
            I, Z = _get_IZ(datasets[i])
            if len(I) == 0:
                fill_counts.append(0)
                continue
            ii = np.digitize(I, I_edges) - 1
            ok = (ii >= 0) & (ii < len(I_ref))
            # last write wins if several samples fall in one bin
            for k, z in zip(ii[ok], Z[ok]):
                grid[k, j] = z
            grid[:, j], n_f = _fill_gaps_1d(grid[:, j])
            fill_counts.append(n_f)
        H_edges = _edges_from_centers(x, fallback_w)
        im = ax.pcolormesh(H_edges, I_edges, np.ma.masked_invalid(grid),
                           cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="flat", rasterized=True)
        x_lo, x_hi = min(x_lo, H_edges[0]), max(x_hi, H_edges[-1])
        if use_rn:
            ax.set_ylabel(r"$I R_n$ (mV)")
        else:
            ax.set_ylabel(r"Current ($\mu$A)")
        ax.set_ylim(I_edges[0], I_edges[-1])
        ax.margins(0)
        if BF:
            ax.text(0.02, 0.96, "H forward" if b == "fwd" else "H backward",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=7, color="w",
                    path_effects=[])

        if params_list is not None:
            xs, ic_jump, ic_eff, ir_eff = [], [], [], []
            for j, i in enumerate(idx):
                p = params_list[i] if i < len(params_list) else {}
                xs.append(x[j])
                defn = p.get("Ic_definition", "rho_eff")
                if defn == "jump_dvdi":
                    ic_jump.append(p.get("Ic+_f_mA", np.nan))
                    ic_eff.append(np.nan)
                else:
                    ic_jump.append(np.nan)
                    ic_eff.append(p.get("Ic_eff+_f_mA", np.nan))
                ir_eff.append(p.get("Ir_eff+_b_mA", np.nan))
            xs = np.asarray(xs)
            ic_jump = _ic_to_y(ic_jump)
            ic_eff = _ic_to_y(ic_eff)
            ir_eff = _ic_to_y(ir_eff)
            mj = np.isfinite(ic_jump)
            me = np.isfinite(ic_eff)
            mr = np.isfinite(ir_eff)
            handles_labels = []
            if np.any(mj):
                h, = ax.plot(xs[mj], ic_jump[mj], "o-", color=c_ic, ms=2.0, lw=0.8,
                             label=r"$I_c$")
                handles_labels.append((h, r"$I_c$"))
            if np.any(me):
                h, = ax.plot(xs[me], ic_eff[me], "o-", color=c_ic_eff, ms=2.0, lw=0.8,
                             label=r"$I_{c,\mathrm{eff}}$")
                handles_labels.append((h, r"$I_{c,\mathrm{eff}}$"))
            if show_ic_eff and np.any(mr):
                h, = ax.plot(xs[mr], ir_eff[mr], "o-", color=c_ir_eff, ms=2.0, lw=0.8,
                             label=r"$I_{r,\mathrm{eff}}$")
                handles_labels.append((h, r"$I_{r,\mathrm{eff}}$"))
            if handles_labels:
                leg = ax.legend(loc="upper right", fontsize=6, frameon=False)
                for txt in leg.get_texts():
                    txt.set_color("white")

    if fill_counts:
        avg_fill = float(np.mean(fill_counts))
        print(f"  [map-H] gap-fill along I: mean {avg_fill:.2f} cells/IV "
              f"(of {len(I_ref)} I bins; "
              f"{100.0 * avg_fill / max(len(I_ref), 1):.2f}% of each column)")

    axes[-1].set_xlabel(r"$\mu_0 H$ (mT)")
    axes[-1].set_xlim(x_lo, x_hi)
    cbar_label = (r"$(dV/dI)/R_n$" if use_rn else r"dV/dI ($\Omega$)")
    fig.colorbar(im, ax=list(axes), label=cbar_label)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved: {output}")



def _fmt_array_cell(arr, prec=8):
    """Space-separated floats for a single CSV cell (no commas)."""
    a = np.asarray(arr, dtype=float)
    parts = []
    for v in a:
        if np.isfinite(v):
            parts.append(f"{v:.{prec}g}")
        else:
            parts.append("nan")
    return " ".join(parts)


def save_multi_h_summary_csv(path, datasets, params_list=None):
    """Write one row per H loop: field bookkeeping + Ic (if analysed).

    Full dV/dI(I) curves are stored as ``dVdI.dat`` inside each
    ``singles/<Hlabel>/`` folder by the per-H analysis; Fraunhofer_analysis
    should read those files rather than this CSV for intensity backgrounds.
    """
    rows = []
    for i, d in enumerate(datasets):
        p = params_list[i] if params_list is not None and i < len(params_list) else {}
        rows.append({
            "H_Oe": d.get("H_x_Oe"),
            "H_nominal_Oe": d.get("H_nominal_Oe"),
            "H_mean_Oe": d.get("H_mean_Oe"),
            "H_std_Oe": d.get("H_std_Oe"),
            "H_sem_Oe": d.get("H_sem_Oe"),
            "H_branch": d.get("H_branch"),
            "H_label": d.get("H_label"),
            "Ic+_f_mA": p.get("Ic+_f_mA", np.nan),
            "Ic_eff+_f_mA": p.get("Ic_eff+_f_mA", np.nan),
            "Ir_eff+_b_mA": p.get("Ir_eff+_b_mA", np.nan),
            "Ic_definition": p.get("Ic_definition", ""),
            "Rn_mean_mOhm": p.get("Rn_mean_mOhm", np.nan),
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  [multi-H] summary CSV saved: {os.path.abspath(path)}  "
          f"({len(rows)} field points)")
    return path


def _run_multi_h_file(args):
    """Driver for ``IV --multi-h-file``."""
    set_paper_style()
    filepath = args.multi_h_file
    H_range = tuple(args.H_range) if getattr(args, "H_range", None) else None
    H_step = getattr(args, "H_step", None)
    H_max = getattr(args, "H_max", None)
    BF = bool(getattr(args, "BF", False))
    full_I = bool(getattr(args, "full_I", False))
    use_H_mean = bool(getattr(args, "H_mean", False))
    pps = getattr(args, "points_per_sweep", DEFAULT_POINTS_PER_SWEEP)
    iv_bf = bool(getattr(args, "IV_BF", False))
    I_range_A = getattr(args, "dvdi_plot_I_range", None)

    print(f"Running Fraunhofer (multi-H) analysis: {filepath}")
    datasets = segment_multi_h_iv(
        filepath,
        channel_dV=args.channel_dV, channel_dI=args.channel_dI,
        H_step=H_step, H_range=H_range, H_max=H_max, BF=BF,
        min_points=getattr(args, "min_points", 30),
        phase_channel=getattr(args, "phase_channel", "theta2"),
        di_sense_R=getattr(args, "di_sense_R", 1e3),
        points_per_sweep=pps, iv_bf=iv_bf,
    )
    if not datasets:
        print("  No H segments - nothing to do.")
        return

    # Axis is always mean Hsample (set at segmentation). --H-mean is a no-op.
    print(f"  [H] x axis = mean Hsample per IV loop ({len(datasets)} loops)")
    if H_range is not None:
        print(f"  [H] --H-range window: [{min(H_range):g}, {max(H_range):g}] Oe")
    print(_format_H_noise_report(datasets))

    params_list = None
    if getattr(args, "per_H_analysis", False):
        print("Running per-field single IV analysis...")
        params_list = run_per_T_iv_from_multi_t_file(
            filepath,
            channel_dV=args.channel_dV, channel_dI=args.channel_dI,
            min_points=getattr(args, "min_points", 30),
            out_root=getattr(args, "singles_dir", "singles"),
            figsize=tuple(args.figsize),
            do_analyze=True,
            area_um2=args.area,
            rn_criterion=args.rn_criterion,
            ic_span=args.ic_span,
            outlier_thresh=args.outlier_thresh,
            diff_threshold=args.diff_threshold,
            advanced=getattr(args, "advanced", False),
            ic_I_min=getattr(args, "ic_I_min", None),
            ic_I_max=getattr(args, "ic_I_max", None),
            split_sweeps=getattr(args, "split_sweeps", False),
            show_ic_eff=True,  # always available; definition per-H via ranges
            tc_for_rn=getattr(args, "tc_for_rn", None),
            include_phase=getattr(args, "phase", False),
            phase_channel=getattr(args, "phase_channel", "theta2"),
            di_sense_R=getattr(args, "di_sense_R", 1e3),
            points_per_sweep=pps,
            plot_points_line=getattr(args, "plot_points_line", False),
            show_ic_lines=not getattr(args, "no_ic_lines", False),
            ic_rho_frac=getattr(args, "ic_rho_frac", 0.03),
            datasets=datasets, label_key="H_label", label_suffix="",
            extra_log=_write_H_log_block, iv_bf=iv_bf,
            ic_dvdi_ranges=_parse_ic_dvdi_ranges(getattr(args, "ic_dvdi_range", None)),
            pre_jump_offset=getattr(args, "ic_pre_jump_offset", 0),
            range_axis="H",
        )

    base = os.path.splitext(os.path.basename(filepath))[0]
    csv_path = f"{base}_multiH_data.csv"
    save_multi_h_summary_csv(csv_path, datasets, params_list=params_list)

    Rn_Ohm = getattr(args, "Rn", None)
    out = f"{base}_dVdI_H_map" + ("_fullI" if full_I else "")
    if Rn_Ohm is not None:
        out += "_IcRn"
    out += ".pdf"
    plot_Fraunhofer_dvdi_map(
        datasets, out, BF=BF, full_I=full_I, figsize=tuple(args.figsize),
        params_list=params_list,
        show_ic_eff=params_list is not None,
        H_step=H_step,
        I_range_A=I_range_A,
        Rn_Ohm=Rn_Ohm,
    )


def _add_IV_dVdI_parser(subparsers):
    p = subparsers.add_parser("IV", help="I(V) and dV/dI analysis")
    p.add_argument('csv_files', nargs='*', default=[], 
                       help='Input CSV file(s) for single file mode')
    p.add_argument("--multi-temp", type=str, nargs='?', const='',
                    help="Run multi-temperature analysis. Provide glob pattern (required)," \
                    " e.g. '~/PhD/scripts/260626_NbSe2_IV_*K*_004_processed.csv'")
    p.add_argument("--channel-dV", type=str, default="R2",
                    help="LIA channel for dV, e.g. 'R2', 'X2', 'Y3' "
                         "(default: R2). Legacy integer (e.g. 2 → R2) still accepted.")
    p.add_argument("--channel-dI", type=str, default="X1",
                    help="LIA channel for dI, e.g. 'X1', 'R1', 'Y1' "
                         "(default: X1). Legacy integer (e.g. 1 → X1) still accepted.")
    p.add_argument("--dI-T-range", nargs="+", default=None,
                    metavar="T_LO T_HI | none",
                    help="dI reliability policy. "
                         "Two floats T_LO T_HI: measured dI is trusted only inside "
                         "that window; outside, the MAD-cleaned average dI spectrum "
                         "from the window is mapped onto each temperature's current "
                         "grid. "
                         "The single token 'none' (or 'None'): no usable dI at any T "
                         "— dV/dI is not formed and maps/diagnostics plot dV only. "
                         "If the flag is omitted, measured dI is used at every T.")
    p.add_argument("--errorbars", action="store_true")
    p.add_argument("-o", "--output", default="IV_plot.pdf")
    p.add_argument("--figsize", nargs=2, type=float, default=(12.0, 8.5),
                    metavar=("WIDTH_CM", "HEIGHT_CM"),
                    help="Figure size in cm (default: 12.0 8.5)")
    p.add_argument("--source", choices=["rack"], default="rack")
    p.add_argument('--area', type=float, default=1.0, 
                       help="Cross-section area in um² for Jc calculation (default=1.0)")

    p.add_argument('--rn-criterion', type=float, default=0.5,
                       help="Fraction of max |I| defining the high-bias window for "
                            "the R_N linear fit: |I| > rn_criterion·max|I| (default=0.5)")
    p.add_argument('--ic-I-min', type=float, default=None, metavar='A',
                   help="Exclude the symmetric SC window |I| < ic-I-min (Amperes) "
                        "from the Ic search. Points with |I| < ic-I-min are ignored.")
    p.add_argument('--ic-I-max', type=float, default=None, metavar='A',
                   help="Maximum |I| (Amperes) for the Ic search window. "
                        "Points with |I| > ic-I-max are ignored (cuts circuit-switching artefacts).")
    p.add_argument('--analyze', action='store_true', 
                       help="Perform numerical analysis (Ic, Jc, RN, etc.) in addition to plotting")
    p.add_argument('--split-sweeps', action='store_true',
                   help="For bidirectional I(V): also save 2-row figures "
                        "(forward top, backward bottom) with Ic+/- guide lines.")
    p.add_argument('--no-ic-lines', action='store_true',
                   help="Do NOT draw vertical Ic+/− (or Ic_eff/Ir_eff) guide "
                        "lines on single-T V(I) and dV/dI(I) plots.  By default "
                        "the lines for the active Ic definition are drawn.")
    p.add_argument('--ic-dvdi-range', nargs='+', type=float, default=None,
                   metavar='LO HI',
                   help="Use the dV/dI jump method for Ic inside the given "
                        "range(s) of the multi-T (Kelvin) or multi-H (Oe) axis. "
                        "Supply one or more continuous intervals as pairs: "
                        "--ic-dvdi-range 1 10 20 25 means [1,10] U [20,25]. "
                        "Outside those ranges (and when omitted) Ic_eff "
                        "(rho criterion) is the primary critical current. "
                        "Ic_eff is always computed and stored in the log. "
                        "On single-T plots inside a jump-method window only "
                        "the jump Ic/Ir lines are drawn (not Ic_eff). "
                        "A search window via --ic-I-min / --ic-I-max is "
                        "strongly advised when the jump method is used.")
    p.add_argument('--ic-pre-jump-offset', type=int, default=0, metavar='N',
                   help="Points to step back from the detected dV/dI jump "
                        "so Ic is taken still in the SC state (default: 0).")
    p.add_argument('--phase', action='store_true',
                   help="Also plot lock-in phase vs current (default column "
                        "theta2; override with --phase-channel).")
    p.add_argument('--phase-channel', type=str, default='theta2',
                   help="CSV column for phase (default: theta2).")
    p.add_argument('--di-sense-R', type=float, default=1e3, metavar='OHM',
                   help="Sense resistance (Ohm) for the dI LIA voltage channel. "
                        "Physical dI = V_LIA / R. Default: 1000 (1 kΩ). "
                        "dV/dI is reported in Ω.")
    p.add_argument('--points-per-sweep', type=int, default=DEFAULT_POINTS_PER_SWEEP, metavar='N',
                   help="Number of samples in the forward sweep; the rest of "
                        f"the segment is labelled backward. Default: {DEFAULT_POINTS_PER_SWEEP}. "
                        "Set <=0 to fall back to ΔI-sign labelling.")
    p.add_argument('--plot-points-line', action='store_true',
                   help="Plot data as half-size circles connected by lines "
                        "(R(T) and I(V) diagnostic plots).")
    p.add_argument('--tc-for-rn', type=float, default=None, metavar='K',
                   help="Tc (K) for Rn: fit Rn on the first segment with "
                        "T <= Tc−2 K, then reuse that Rn for all temperatures.")
    p.add_argument('--ic-rho-frac', type=float, default=0.03, metavar='FRAC',
                   help="Effective-Ic criterion (also fallback of the jump detector): "
                        "first |I| where V/(I·Rn) > FRAC (noise-aware, persistent). "
                        "Default: 0.03.")
    p.add_argument('--map-I', action='store_true',
                   help="Compute and save the 2D dV/dI(T, I) intensity map "
                        "from a --multi-t-file.  Without this flag the map "
                        "is skipped (segmentation still runs when "
                        "--per-T-analysis is requested).")
    p.add_argument('--map-J', action='store_true',
                   help="2D dV/dI map vs current density J (kA/cm²) instead of I; "
                        "needs --area (µm²). Implies map generation.")
    p.add_argument('--map-IcRn', action='store_true',
                   help="Also write a 2D intensity map with x-axis = I·Rn (mV) "
                        "instead of I (mA).  Rn is taken from per-T analysis "
                        "(or a high-bias fit per strip).  Implies analysis.")
    p.add_argument('--map-I-IcPoints', '--map-I-points',
                   action='store_true', dest='map_I_IcPoints',
                   help="Overlay Ic/Ir markers on the 2D map(s) at each "
                        "setpoint.  Requires per-T analysis (or "
                        "--Ic-points-file).  Backward maps use Ir and are "
                        "labelled Ir.")
    p.add_argument('--Ic-points-file', type=str, default=None, metavar='CSV',
                   help="CSV in Ic_T_data.csv format providing T, Ic_active, "
                        "Ir_active, Ic_definition for --map-I-IcPoints.  "
                        "Methods jump_dvdi / rho_eff / manual get different "
                        "marker colours.  Only valid with --map-I-IcPoints.")
    p.add_argument('--plot-VI-Ts', type=float, nargs='+', default=None,
                   metavar='T',
                   help="Overlay V(I) for the listed temperatures (K), coloured "
                        "by T on the turbo scale of the full multi-T range. "
                        "Each value is matched to the closest setpoint.  "
                        "With --IV-BF backward sweeps are dashed.  "
                        "With --split-sweeps writes separate _F / _B PDFs.")
    p.add_argument('--zoom', type=float, nargs=2, default=None,
                   metavar=('IMIN', 'IMAX'),
                   help="Current window (mA) for --plot-VI-Ts overlays "
                        "(default: full measured range).")
    p.add_argument('--plot-temp-T', type=float, default=None, metavar='T',
                   help="From --multi-t-file: open an interactive V(I) and "
                        "dV/dI(I) diagnostic for the closest setpoint to T (K) "
                        "so Ic/Ir can be checked by eye.")
    p.add_argument('--advanced', action='store_true', 
                       help="Perform advanced analysis (diode efficiency, Stewart-McCumber, gap, etc.)")
    p.add_argument('--plot-didv', action='store_true', help="Plot dI/dV and find Riedel peaks")
    p.add_argument('--multi-t-file', type=str, nargs='?', const='',
                       help="Single file with multiple temperatures. Provide filename for 2D dV/dI map")
    p.add_argument('--ic-span', type=int, default=10,
                   help="Span for jump detection in Ic (default 10)")
    p.add_argument('--outlier-thresh', type=float, default=5.0,
                   help="Outlier threshold for Ic detection (default 5.0)")
    p.add_argument('--diff-threshold', type=float, default=0.001,
                   help="Minimum difference to consider in sum for Ic detection (default 0.001)")
    p.add_argument('--T-max', type=float, default=None, metavar='K',
                   help="Only use data with Tsample ≤ T_max (K) for multi-T map "
                        "and optional per-T analysis.")
    p.add_argument('--per-T-analysis', action='store_true',
                   help="For --multi-t-file: also segment into per-temperature "
                        "I(V)/dV/dI analyses up to T_max (if set). Writes "
                        "singles/<T>K/ with plots and analysis.log each.")
    p.add_argument('--T-step', type=float, default=None, metavar='K',
                   help="Temperature step (K) between successive F+B pairs in a "
                        "multi-T IV file. If omitted, parsed from the filename "
                        "(e.g. '0.5Kstep').")
    p.add_argument('--T-initial', type=float, default=None, metavar='K',
                   help="First temperature setpoint (K). If omitted, parsed from "
                        "the filename (e.g. '2to35K' → 2).")
    p.add_argument('--T-final', type=float, default=None, metavar='K',
                   help="Last temperature setpoint (K) on the grid. If omitted, "
                        "parsed from the filename (e.g. '2to35K' → 35). "
                        "--T-max still truncates the analysed range inclusively.")
    p.add_argument('--T-round', type=float, default=None, metavar='K',
                   help="Deprecated alias of --T-step.")
    p.add_argument('--min-points', type=int, default=30,
                   help="Minimum points required in a temperature segment "
                        "(default: 30).")
    p.add_argument('--IV-BF', action='store_true',
                   help="Multi-variable files (--multi-t-file / --multi-h-file): each IV "
                        "loop contains forward AND backward current sweeps (2N-1 rows, "
                        "shared turnaround). Default: each IV loop is forward-only "
                        "(N rows, N = --points-per-sweep).")
    p.add_argument('--singles-dir', type=str, default='singles',
                   help="Root folder for per-T / per-H outputs (default: singles).")
    # ---- Fraunhofer / multi-H file mode ----
    p.add_argument('--multi-h-file', type=str, default=None, metavar='CSV',
                   help="Single CSV with one IV loop per H value (Fraunhofer "
                        "measurement). Produces a dV/dI intensity map "
                        "(mu0H in mT vs current in uA).")
    p.add_argument('--H-step', type=float, default=None, metavar='OE',
                   help="Field step (Oe) for nominal bookkeeping (H_nominal_Oe in "
                        "logs) and as the default intensity-map strip width. "
                        "The map x-axis always uses mean Hsample so every IV "
                        "loop keeps a unique field position.")
    p.add_argument('--H-range', nargs=2, type=float, default=None,
                   metavar=('H_LO', 'H_HI'),
                   help="Plot/analysis window in Oe: only keep IV loops whose field "
                        "lies in [min(H_LO,H_HI), max(H_LO,H_HI)]. "
                        "Example: --H-range -10 150.")
    p.add_argument('--H-max', type=float, default=None, metavar='OE',
                   help="Only analyse/plot loops with |H| <= H_max (Oe).")
    p.add_argument('--BF', action='store_true',
                   help="File contains forward AND backward H sweeps: plot two stacked "
                        "maps (forward top, backward bottom).")
    p.add_argument('--full-I', action='store_true',
                   help="Plot the full current range (default: I > 0 only).")
    p.add_argument('--H-mean', action='store_true',
                   help="Accepted for compatibility: the multi-H map axis "
                        "already uses mean Hsample per IV loop.")
    p.add_argument('--dvdi-plot-I-range', nargs='+', type=float, default=None,
                   metavar='A',
                   help="Constrain the dV/dI intensity-map current axis "
                        "(Amperes). One value: I_min only (I_max = max |I|). "
                        "Two values: I_min I_max.")
    p.add_argument('--Rn', type=float, default=None, metavar='OHM',
                   help="For --multi-h-file maps: normal-state resistance (Ohm). "
                        "When set, the intensity-map y-axis is I·Rn (mV) and the "
                        "colour scale is (dV/dI)/Rn (dimensionless). "
                        "Ic overlays are converted to I·Rn as well.")
    p.add_argument('--per-H-analysis', action='store_true',
                   help="For --multi-h-file: per-field single IV analysis "
                        "(singles/<H label>/ with plots + analysis.log).")
    return p

def _add_Hall_MR_parser(subparsers):
    """Define the `Hall_MR` subcommand."""
    p = subparsers.add_parser(
        "Hall_MR",
        help="Hall effect and magnetoresistance analysis"
    )
    # ── Input files ───────────────────────────────────────────────────────
    p.add_argument(
        "fwd_files", nargs="+",
        help="Forward-sweep CSV file(s) (−Hmax→+Hmax), one per temperature. "
             "Multiple files → multi-T analysis."
    )
    p.add_argument(
        "--bwd-files", nargs="*", default=None,
        help="Backward-sweep CSV file(s) (+Hmax→−Hmax), matched by position "
             "to fwd_files.  When provided, fwd and bwd are averaged on the "
             "common H grid before symmetrization to cancel thermal drift."
    )
    p.add_argument(
        "--comments", nargs="*", default=None,
        help="Comments .txt file(s), one per temperature (same order as "
             "fwd_files).  Used for metadata display only."
    )
    # ── Measurement configuration ─────────────────────────────────────────
    p.add_argument(
        "--hall-n", type=int, default=1,
        help="LIA channel number for the Hall (transverse) voltage (1–3). "
             "Check the comments file for the correct assignment."
    )
    p.add_argument(
        "--mr-n", type=int, default=2,
        help="LIA channel number for the longitudinal (MR) voltage."
    )
    p.add_argument(
        "--hall-col", choices=["X", "R"], default="R",
        help="Column type for Hall voltage: 'X' (in-phase, default) "
             "or 'R' (magnitude)."
    )
    p.add_argument(
        "--mr-col", choices=["X", "R"], default="R",
        help="Column type for MR voltage."
    )
    p.add_argument(
        "--current", type=float, required=True, metavar="AMPS",
        help="Source current in Amperes (e.g. --current 1e-6 for 1 µA)."
    )
    # ── Sample geometry ───────────────────────────────────────────────────
    p.add_argument(
        "--thickness", type=float, required=True, metavar="METRES",
        help="Sample thickness t in metres (e.g. --thickness 1e-9 for 1 nm). "
             "Used in ρ_yx = (V_y/I)·t."
    )
    p.add_argument(
        "--width", type=float, default=None, metavar="METRES",
        help="Sample width w in metres. With --length, enables "
             "ρ_xx = (V_x/I)·(t·w/l). If omitted, ρ_xx = (V_x/I)·t."
    )
    p.add_argument(
        "--length", type=float, default=None, metavar="METRES",
        help="Voltage-probe separation l in metres."
    )
    # ── Hall analysis options ─────────────────────────────────────────────
    p.add_argument(
        "--fit-H-range", nargs=2, type=float, default=None,
        metavar=("HMIN_OE", "HMAX_OE"),
        help="Positive-field window in Oe for the linear R_H fit, e.g. "
             "--fit-H-range 20000 50000.  Should be above H_irr(T) "
             "(identify from sweep hysteresis or from the phase θ becoming "
             "constant across H). If omitted, the full positive-H range is "
             "used — valid only if the sample is fully normal everywhere."
    )
    p.add_argument(
        "--rho-xx-field", type=float, default=0.0, metavar="FIELD_OE",
        help="Field (Oe) at which to evaluate ρ_xx for the µ_H denominator. "
             "Default: 0 (zero field, appropriate in the normal state). "
             "If the sample is SC at H=0, set this above H_irr(T)."
    )
    p.add_argument(
        "--V-cell-Z", type=float, default=_BI2201_VCELL_PER_Z_A3,
        metavar="A3_PER_CU",
        help=f"Unit-cell volume per Cu atom in Å³ for the doping estimate "
             f"p = n_H·V_cell/Z − 1. Default: {_BI2201_VCELL_PER_Z_A3} Å³ "
             f"(Bi-2201 literature value, tetragonal subcell Z=2). "
             "Pull the actual value from your crystal's characterisation "
             "for <25%% precision on p."
    )
    # ── Temperature labelling ─────────────────────────────────────────────
    p.add_argument(
        "--T-labels", nargs="*", default=None,
        help="Temperature label(s) for each scan, one per fwd_file "
             "(e.g. --T-labels 200K 150K 100K). Defaults to the mean "
             "Tsample from each file."
    )
    # ── Output / display ──────────────────────────────────────────────────
    p.add_argument(
        "-o", "--output", default="Hall_MR.pdf",
        help="Output PDF path (default: Hall_MR.pdf).  All figures for "
             "a single scan are saved as 'basename_*.pdf'; multi-T figures "
             "get an additional 'multiT_*' prefix."
    )
    p.add_argument(
        "--figsize", nargs=2, type=float, default=(8.6, 7.0),
        metavar=("WIDTH_CM", "HEIGHT_CM"),
        help="Single-panel figure size in cm (default: 8.6 7.0)."
    )
    p.add_argument(
        "--show-T", action="store_true",
        help="Add a Tsample(H) panel to the raw-voltage figure as a "
             "temperature-stability diagnostic."
    )
    p.add_argument(
        "--n-grid", type=int, default=500,
        help="Points in the common H interpolation grid (default: 500)."
    )
    p.add_argument(
        "--ryx-fit-mode", choices=["normal", "full"], default="normal",
        help="Field window for the linear ρ_yx (R_H) fit. "
             "'normal' (default): only above auto-detected H_irr. "
             "'full': entire positive-H range (still subject to reliability "
             "checks).  ρ_xx for µ_H / cot θ_H is always taken in the "
             "normal regime when H_irr is known."
    )
    p.add_argument(
        "--zoom-Rxx", nargs=2, type=float, default=None,
        metavar=("HMIN_OE", "HMAX_OE"),
        help="If set, also save a zoomed fwd/bwd symmetrized ρ_xx plot "
             "restricted to this field window in Oe (e.g. --zoom-Rxx -500 500)."
    )
    p.add_argument(
        "--check-hysteresis", action="store_true",
        help="Print ρ_xx and ρ_yx at the raw data point closest to H=0 "
             "for fwd and bwd, with the actual field values and |ΔH|."
    )
    p.add_argument(
        "--intensity-plots", action="store_true",
        help="For multi-T runs: save colour plots of dρ_xx/dH (T vs H) "
             "and of the FFT amplitude of dρ_xx/dH (T vs frequency)."
    )
    return p

def _rt_report_and_plot(data, label, color, ax, args, tag=None):
    """Per-dataset R(T) steps shared by every RT input mode.

    Optional linear fit, Tc (R criterion), RRR, then the R(T) curve itself.
    Returns the dataset record used later by the zoom / dR/dT / T* steps.
    """
    fit = None
    if args.fit_range is not None:
        fit = fit_linear_RT(data, tuple(args.fit_range), branch=args.fit_branch)
        print(
            f"[{tag or label}] Linear fit over "
            f"{args.fit_range[0]:g}–{args.fit_range[1]:g} K "
            f"({fit['n_points']} pts, branch={args.fit_branch or 'both'}):\n"
            f"  dR/dT  = {fit['slope']:.4g} ± {fit['slope_err']:.2g} Ω/K\n"
            f"  R(T=0) = {fit['intercept']:.4g} ± {fit['intercept_err']:.2g} Ω"
        )

    if args.find_tc:
        tc_result = find_Tc_RT(
            data,
            criterion=args.tc_criterion,
            T_normal_range=(tuple(args.tc_normal_range)
                            if args.tc_normal_range else None),
        )
        pct = int(round(tc_result["criterion"] * 100))
        print(f"[{label}] Tc ({pct}% criterion, "
              f"R_normal = {tc_result['R_normal']:.4g} Ω "
              f"from {tc_result['n_normal_points']} pts):")
        for branch_name, Tc_val in tc_result["Tc_branches"].items():
            val_str = f"{Tc_val:.1f} K" if Tc_val is not None else "not found"
            print(f"  {branch_name.capitalize():<12}: {val_str}")
        mean_str = (f"{tc_result['Tc']:.1f} K"
                    if tc_result["Tc"] is not None else "not found")
        print(f"  {'Mean':<12}: {mean_str}")

    if args.rrr:
        if args.rrr_temp is None:
            raise ValueError("--rrr requires --rrr-temp T_LOW")
        rrr = compute_RRR_RT(data, T_low=args.rrr_temp, window=args.rrr_window)
        print(f"[{label}] RRR = R({rrr['T_high']} K) / R({rrr['T_low']} K) = "
              f"{rrr['R_high']:.4g} / {rrr['R_low']:.4g} "
              f"({rrr['n_pts_low']} pts in window) = {rrr['RRR']:.2f}")

    plot_RT(
        data, ax=ax,
        show_errorbars=args.errorbars,
        show_branches=args.branches,
        normalized=args.normalized,
        label=label, color=color,
        plot_points_line=getattr(args, "plot_points_line", False),
    )
    return {
        "data": data, "label": label, "color": color, "fit": fit,
        "drdt": analyze_dRdT_RT(data) if args.drdt else None,
    }


def _run_RT(args):
    """Execute the `RT` subcommand: call analyze_RT / plot_RT and save."""

    fig, ax = plt.subplots(
        figsize=(
            args.figsize[0] / 2.54,
            args.figsize[1] / 2.54,
        ),
        constrained_layout=True,
    )

    labels = args.labels or [
        os.path.splitext(os.path.basename(f))[0]
        for f in args.csv_files
    ]

    color_cycle = (
        plt.rcParams["axes.prop_cycle"]
        .by_key()["color"]
    )

    show_fit_on = set(args.show_fit_on or [])

    # ================================================================
    # Load all datasets first
    # ================================================================
    datasets = []
    rack_signals = getattr(args, "rack_signals", None) or []
    is_multi_rack = args.source == "rack" and len(rack_signals) > 0
    n_colors = len(color_cycle)

    for i, csv_file in enumerate(args.csv_files):
        if is_multi_rack:
            # Several signal columns of one rack CSV: 'col' or 'col:legend'
            signals = [tuple(x.strip() for x in item.split(":", 1))
                       if ":" in item else (item.strip(), item.strip())
                       for item in rack_signals]
            csv_base = os.path.splitext(os.path.basename(csv_file))[0]
            for s_idx, (sig_col, leg) in enumerate(signals):
                data = analyze_RT(
                    csv_file, bridge=1,
                    split_branches=not args.no_split,
                    skip_points=args.skip_points,
                    source=args.source, current=args.current,
                    signal_col=sig_col,
                )
                datasets.append(_rt_report_and_plot(
                    data, leg, color_cycle[s_idx % n_colors], ax, args,
                    tag=f"{csv_base} | {leg}"))
        else:
            label = (labels[i] if i < len(labels)
                     else os.path.splitext(os.path.basename(csv_file))[0])
            data = analyze_RT(
                csv_file,
                bridge=1 if args.source == "rack" else args.bridge,
                split_branches=not args.no_split,
                skip_points=args.skip_points,
                source=args.source, current=args.current,
                channel=args.channel,
            )
            datasets.append(_rt_report_and_plot(
                data, label, color_cycle[i % n_colors], ax, args))

    # ================================================================
    # Main-panel linear-fit overlay
    # ================================================================
    if "main" in show_fit_on:

        for ds in datasets:

            if ds["fit"] is not None:

                display_fit = _scale_fit_for_plot(
                    ds["fit"],
                    (
                        ds["data"]["R_ref"]
                        if args.normalized
                        else 1.0
                    ),
                )

                plot_linear_fit(
                    display_fit,
                    ax=ax,
                    color=_fit_color(
                        args.branches,
                        ds["color"],
                    ),
                    label=(
                        f"{ds['label']} linear fit"
                    ),
                )

        ax.legend(loc="upper right")

    # ================================================================
    # dR/dT on main panel
    # ================================================================
    if args.drdt:

        if len(datasets) != 1:
            raise ValueError(
                "--drdt requires exactly one "
                "R(T) dataset. "
                "Use one CSV file and one rack signal."
            )

        ds = datasets[0]

        plot_dRdT_RT(
            ds["data"],
            ds["drdt"],
            ax=ax,
            show_branches=args.branches,
            branch_colors=(
                _default_RT_branch_colors()
                if args.branches
                else None
            ),
            label=ds["label"],
            color=ds["color"],
        )

        # ------------------------------------------------------------
        # Print Tc from maximum dR/dT
        # ------------------------------------------------------------
        print(
            f"[{ds['label']}] "
            f"Tc from maximum dR/dT:"
        )

        for (
            branch_name,
            Tc_val,
        ) in ds["drdt"]["Tc_branches"].items():

            print(
                f"  "
                f"{branch_name.capitalize():<12}: "
                f"{Tc_val:.1f} K "
                f"(max dR/dT = "
                f"{ds['drdt']['max_dRdT'][branch_name]:.4g} "
                f"Ω/K)"
            )

        if ds["drdt"]["Tc"] is not None:

            print(
                f"  {'Mean':<12}: "
                f"{ds['drdt']['Tc']:.1f} K"
            )

        else:

            print(
                f"  {'Mean':<12}: not found"
            )

    # ================================================================
    # Save main figure
    # ================================================================
    fig.savefig(args.output)
    print(f"Saved {args.output}")

    # ================================================================
    # Zoom panels
    # ================================================================
    y_key = (
        "R_norm"
        if args.normalized
        else "R"
    )

    base, ext = os.path.splitext(
        args.output
    )

    for i, (xmin, xmax) in enumerate(
        args.zoom or [],
        start=1,
    ):

        zoom_fig, zoom_ax = plt.subplots(
            figsize=(
                args.figsize[0] / 2.54,
                args.figsize[1] / 2.54,
            ),
            constrained_layout=True,
        )

        # ------------------------------------------------------------
        # R(T) zoom
        # ------------------------------------------------------------
        for ds in datasets:

            plot_zoomed(
                plot_RT,
                ds["data"],
                x_key="T",
                y_key=y_key,
                xlim=(xmin, xmax),
                ax=zoom_ax,
                show_errorbars=args.errorbars,
                show_branches=args.branches,
                normalized=args.normalized,
                label=ds["label"],
                color=ds["color"],
            )

        # ------------------------------------------------------------
        # Linear fit on zoom
        # ------------------------------------------------------------
        if f"zoom{i}" in show_fit_on:

            for ds in datasets:

                if ds["fit"] is not None:

                    display_fit = _scale_fit_for_plot(
                        ds["fit"],
                        (
                            ds["data"]["R_ref"]
                            if args.normalized
                            else 1.0
                        ),
                    )

                    plot_linear_fit(
                        display_fit,
                        ax=zoom_ax,
                        color=_fit_color(
                            args.branches,
                            ds["color"],
                        ),
                        label=(
                            f"{ds['label']} linear fit"
                        ),
                    )
            zoom_ax.legend(loc="upper right")   # refresh: include the fit labels

        # ------------------------------------------------------------
        # dR/dT on zoom
        # ------------------------------------------------------------
        if args.drdt:

            if len(datasets) != 1:
                raise ValueError(
                    "--drdt requires exactly one "
                    "R(T) dataset."
                )

            ds = datasets[0]

            zoom_drdt_ax = plot_dRdT_RT(
                ds["data"],
                ds["drdt"],
                ax=zoom_ax,
                show_branches=args.branches,
                branch_colors=(
                    _default_RT_branch_colors()
                    if args.branches
                    else None
                ),
                label=ds["label"],
                color=ds["color"],
            )

            # plot_dRdT_RT() creates a twin axis. The x-axis is shared,
            # but explicitly set the limits for clarity/robustness.
            zoom_drdt_ax.set_xlim(
                xmin,
                xmax,
            )

        # ------------------------------------------------------------
        # Save zoom
        # ------------------------------------------------------------
        zoom_path = (
            f"{base}_zoom_"
            f"{xmin:g}-{xmax:g}"
            f"{ext}"
        )

        zoom_fig.savefig(
            zoom_path
        )

        plt.close(
            zoom_fig
        )

        print(
            f"Saved {zoom_path}"
        )

    # ================================================================
    # Optional T* (pseudogap) analysis — same math as Hall rho_xx(T)
    #
    # Temperature window (normal state only), in priority order:
    #   1. --T-star-range TMIN TMAX   (explicit)
    #   2. auto from Tc:
    #        Tc via --drdt  (max dR/dT)  OR  --find-tc (R criterion)
    #        fit window [Tc + --T-star-Tc-offset, T_max]
    #   One of --drdt / --find-tc is required for auto windowing.
    # ================================================================
    if getattr(args, 'T_star', False):
        set_paper_style()
        base, ext = os.path.splitext(args.output)
        if not ext:
            ext = '.pdf'

        explicit_range = getattr(args, 'T_star_range', None)
        tc_offset = float(getattr(args, 'T_star_Tc_offset', 0.0) or 0.0)
        use_drdt = bool(getattr(args, 'drdt', False))
        use_crit = bool(getattr(args, 'find_tc', False))

        # Auto-window: if no explicit range, obtain Tc via dR/dT (preferred)
        # or R-criterion.  --T-star-Tc-offset is applied as T_min = Tc + offset.
        # --drdt / --find-tc are optional; dR/dT is tried by default.
        if explicit_range is None and not (use_drdt or use_crit):
            use_drdt = True  # default auto-Tc path when only offset/range absent

        # Geometry → resistivity if requested
        area_m2 = None
        length_m = None
        thickness_m = getattr(args, 'thickness', None)
        width_m = getattr(args, 'width', None)
        if getattr(args, 'area', None) is not None:
            area_m2 = float(args.area) * 1e-12   # um^2 → m^2
        if getattr(args, 'length', None) is not None:
            length_m = float(args.length) * 1e-6  # um → m

        branch_sel = getattr(args, 'T_star_branch', 'both')
        branch_arg = None if branch_sel == 'both' else branch_sel

        for ds in datasets:
            data = ds['data']
            label = ds.get('label', 'RT')

            # ---- resolve [T_min, T_max] for this dataset ----
            T_win_min = None
            T_win_max = None
            Tc_used = None
            tc_method = None

            if explicit_range is not None:
                T_win_min = float(explicit_range[0])
                T_win_max = float(explicit_range[1])
                tc_method = 'explicit --T-star-range'
            else:
                # Prefer dR/dT; fall back to R-criterion if needed
                Tc_used = None
                tc_method = None
                if use_drdt or not use_crit:
                    drdt = ds.get('drdt')
                    if drdt is None:
                        drdt = analyze_dRdT_RT(data)
                        ds['drdt'] = drdt
                    Tc_used = drdt.get('Tc')
                    tc_method = 'dR/dT (max)'
                if (Tc_used is None or not np.isfinite(Tc_used)) and (
                        use_crit or use_drdt):
                    tc_result = find_Tc_RT(
                        data,
                        criterion=getattr(args, 'tc_criterion', 0.5),
                        T_normal_range=(
                            tuple(args.tc_normal_range)
                            if getattr(args, 'tc_normal_range', None) else None
                        ),
                    )
                    Tc_used = tc_result.get('Tc')
                    tc_method = (
                        f"R criterion ({getattr(args, 'tc_criterion', 0.5):g}·R_n)"
                    )

                if Tc_used is None or not np.isfinite(Tc_used):
                    raise ValueError(
                        f"[{label}] T* auto-window: could not determine Tc "
                        f"via {tc_method}. Pass --T-star-range or check data."
                    )
                T_win_min = float(Tc_used) + tc_offset
                T_win_max = None  # up to end of data

            T_arr, rho_arr, rho_unit = rt_series_for_T_star(
                data, branch=branch_arg,
                thickness_m=thickness_m, width_m=width_m,
                length_m=length_m, area_m2=area_m2,
                T_min=T_win_min, T_max=T_win_max,
            )
            if len(T_arr) < 2:
                print(
                    f"[{label}] T* skipped: fewer than 2 points in window "
                    f"[{T_win_min}, {T_win_max if T_win_max is not None else 'end'}] K"
                )
                continue

            tmax_str = (
                f"{T_win_max:.2f}" if T_win_max is not None
                else f"{float(np.nanmax(T_arr)):.2f}"
            )
            print(
                f"\n[{label}] T* analysis\n"
                f"  branch={branch_sel}, unit={rho_unit}, n={len(T_arr)}\n"
                f"  window=[{T_win_min:.2f}, {tmax_str}] K"
                + (
                    f"  (Tc={Tc_used:.2f} K via {tc_method}, "
                    f"offset={tc_offset:g} K)"
                    if Tc_used is not None else
                    f"  ({tc_method})"
                )
            )

            fig_r, ax_r = plt.subplots(
                figsize=(args.figsize[0] / 2.54, args.figsize[1] / 2.54),
                constrained_layout=True,
            )
            plot_RT_vs_T_linear(T_arr, rho_arr, rho_unit=rho_unit, ax=ax_r,
                                label=label)
            if Tc_used is not None and np.isfinite(Tc_used):
                ax_r.axvline(Tc_used, color='tab:red', ls=':', lw=0.8,
                             label=rf'$T_c={Tc_used:.1f}$ K')
                ax_r.axvline(T_win_min, color='tab:orange', ls='--', lw=0.8,
                             label=rf'$T_{{\rm fit,min}}={T_win_min:.1f}$ K')
                ax_r.legend()
            path_r = f"{base}_Tstar_RT_{label}{ext}"
            fig_r.savefig(path_r, dpi=300)
            plt.close(fig_r)
            print(f"  Saved {path_r}")

            tstar = compute_T_star(T=T_arr, rho=rho_arr, rho_unit=rho_unit)
            fig_ts, ax_ts = plt.subplots(
                figsize=(args.figsize[0] / 2.54, args.figsize[1] / 2.54),
                constrained_layout=True,
            )
            plot_T_star(results_list=None, tstar_result=tstar, ax=ax_ts)
            path_ts = f"{base}_Tstar_{label}{ext}"
            fig_ts.savefig(path_ts, dpi=300)
            plt.close(fig_ts)
            print(f"  Saved {path_ts}")


def _run_IV_dVdI(args):
    set_paper_style()
    if args.multi_temp is not None:
        if not args.multi_temp or args.multi_temp.strip() == "":
            raise ValueError("Error: --multi-temp requires a file pattern. Example:\n"
                           "  --multi-temp '~/PhD/scripts/260626_NbSe2_IV_*K*_004_processed.csv'")
        pattern = args.multi_temp
        if not glob.glob(os.path.expanduser(pattern)):
            raise FileNotFoundError(f"No files matched pattern: {pattern}")
        else:
            print(f"Running multi-temperature mode with pattern: {pattern}")
            datasets = load_multi_iv_files(pattern)
            plot_multi_temp_iv(datasets, output_prefix="multi_temp")
            return
    elif args.csv_files:
        for csv_file in args.csv_files:
            data = analyze_IV_dVdI(
                csv_file, channel_dV=args.channel_dV, channel_dI=args.channel_dI,
                phase_channel=getattr(args, 'phase_channel', 'theta2'),
                di_sense_R=getattr(args, 'di_sense_R', 1e3),
                points_per_sweep=getattr(args, 'points_per_sweep', DEFAULT_POINTS_PER_SWEEP),
            )
            base = os.path.splitext(os.path.basename(csv_file))[0]
            # Analyse first if requested / needed for split Ic lines
            params = None
            need_ic = (
                getattr(args, 'analyze', False)
                or getattr(args, 'split_sweeps', False)
                or not getattr(args, 'no_ic_lines', False)
                or getattr(args, 'ic_dvdi_range', None) is not None
            )
            if need_ic:
                # Single-file Rn at Tc−2 if --tc-for-rn given
                tc_rn = getattr(args, 'tc_for_rn', None)
                if tc_rn is not None:
                    Tm = float(np.nanmean(data.get('T', [np.nan])))
                    if not (np.isfinite(Tm) and Tm <= float(tc_rn) - 2.0 + 1e-9):
                        raise ValueError(
                            f"--tc-for-rn={tc_rn:g}: this file has T≈{Tm:.2f} K, "
                            f"need T <= {float(tc_rn)-2:g} K to define Rn."
                        )
                # Single-file mode: Ic_eff is primary unless --ic-dvdi-range
                # covers the (mean) temperature of this file.
                _ranges = _parse_ic_dvdi_ranges(getattr(args, 'ic_dvdi_range', None))
                _Tmean = float(np.nanmean(data.get('T', np.nan)))
                _use_jump = _in_ic_dvdi_range(_Tmean, _ranges)
                if _use_jump and (getattr(args, 'ic_I_min', None) is None
                                  and getattr(args, 'ic_I_max', None) is None):
                    warnings.warn(
                        "Ic dV/dI jump method active without --ic-I-min/"
                        "--ic-I-max; a search window is strongly advised.",
                        UserWarning, stacklevel=2,
                    )
                params = compute_iv_parameters(
                    data, area_um2=args.area,
                    rn_criterion=args.rn_criterion,
                    ic_span=args.ic_span,
                    outlier_thresh=args.outlier_thresh,
                    diff_threshold=args.diff_threshold,
                    advanced=getattr(args, 'advanced', False),
                    figsize=args.figsize,
                    ic_I_min=getattr(args, 'ic_I_min', None),
                    ic_I_max=getattr(args, 'ic_I_max', None),
                    advanced_outdir=".",
                    advanced_quiet=False,
                    ic_rho_frac=getattr(args, 'ic_rho_frac', 0.03),
                    pre_jump_offset=getattr(args, 'ic_pre_jump_offset', 0),
                    use_jump_ic=_use_jump,
                )

            _def = (params or {}).get('Ic_definition', 'rho_eff')
            _allow = not getattr(args, 'no_ic_lines', False)
            plot_iv_diagnostics(
                data, base_name=f"{base}", figsize=args.figsize,
                split_sweeps=getattr(args, 'split_sweeps', False),
                ic_params=params,
                show_ic_eff=(_allow and _def == 'rho_eff'),
                show_ic_lines=(_allow and _def == 'jump_dvdi'),
                include_phase=getattr(args, 'phase', False),
                plot_points_line=getattr(args, 'plot_points_line', False),
            )

            if getattr(args, 'analyze', False) and params is not None:
                print(f"\n=== IV Analysis Results for {csv_file} ===")
                for k, v in params.items():
                    if k != "Ic_fallback":
                        print(_format_param_line(k, v, params, width=12, sep=": "))

            print(f"Processed {csv_file}")
        return
    elif getattr(args, 'multi_h_file', None):
        _run_multi_h_file(args)
        return
    elif getattr(args, 'multi_t_file', None):
        filepath = args.multi_t_file
        T_max = getattr(args, 'T_max', None)
        want_map_IcRn = bool(getattr(args, 'map_IcRn', False))
        want_ic_pts = bool(getattr(args, 'map_I_IcPoints', False)
                           or getattr(args, 'map_I_points', False))
        ic_pts_file = getattr(args, 'Ic_points_file', None)
        if ic_pts_file and not want_ic_pts:
            raise ValueError("--Ic-points-file requires --map-I-IcPoints")
        # --map-I-IcPoints implies a map so markers have somewhere to land
        want_map_I = bool(
            getattr(args, 'map_I', False)
            or getattr(args, 'map_J', False)
            or want_ic_pts
        )
        want_VI_Ts = getattr(args, 'plot_VI_Ts', None)
        want_plot_temp = getattr(args, 'plot_temp_T', None)
        want_per_T = bool(getattr(args, 'per_T_analysis', False))
        # Ic markers / IcRn map need per-T params unless a CSV is supplied
        need_params = (want_per_T or want_map_IcRn
                       or (want_ic_pts and not ic_pts_file))

        print(f"Loading multi-T file: {filepath}")
        if T_max is not None:
            print(f"  T_max = {T_max} K")

        # 1) Segment only (maps written after optional analysis so Ic points
        #    and Rn are available).
        map_datasets = plot_2d_dvdi_map_from_single_file(
            filepath,
            channel_dV=args.channel_dV,
            channel_dI=args.channel_dI,
            T_max=T_max,
            di_sense_R=getattr(args, 'di_sense_R', 1e3),
            T_step=getattr(args, 'T_step', None) or getattr(args, 'T_round', None),
            T_initial=getattr(args, 'T_initial', None),
            T_final=getattr(args, 'T_final', None),
            points_per_sweep=getattr(args, 'points_per_sweep', DEFAULT_POINTS_PER_SWEEP),
            phase_channel=getattr(args, 'phase_channel', None),
            map_J=getattr(args, 'map_J', False),
            area_um2=getattr(args, 'area', None),
            iv_bf=getattr(args, 'IV_BF', False),
            dI_T_range=getattr(args, 'dI_T_range', None),
            split_sweeps=getattr(args, 'split_sweeps', False),
            do_map=False,
            map_IcRn=False,
        )

        params_list = []
        if need_params and map_datasets:
            print("Running per-temperature single IV analysis...")
            params_list = run_per_T_iv_from_multi_t_file(
                filepath,
                channel_dV=args.channel_dV,
                channel_dI=args.channel_dI,
                T_max=T_max,
                T_step=getattr(args, 'T_step', None) or getattr(args, 'T_round', None),
                T_initial=getattr(args, 'T_initial', None),
                T_final=getattr(args, 'T_final', None),
                min_points=getattr(args, 'min_points', 30),
                out_root=getattr(args, 'singles_dir', 'singles'),
                figsize=tuple(args.figsize),
                do_analyze=True,
                area_um2=args.area,
                rn_criterion=args.rn_criterion,
                ic_span=args.ic_span,
                outlier_thresh=args.outlier_thresh,
                diff_threshold=args.diff_threshold,
                advanced=getattr(args, 'advanced', False),
                ic_I_min=getattr(args, 'ic_I_min', None),
                ic_I_max=getattr(args, 'ic_I_max', None),
                split_sweeps=getattr(args, 'split_sweeps', False),
                show_ic_eff=True,
                dI_T_range=getattr(args, 'dI_T_range', None),
                tc_for_rn=getattr(args, 'tc_for_rn', None),
                include_phase=getattr(args, 'phase', False),
                phase_channel=getattr(args, 'phase_channel', 'theta2'),
                di_sense_R=getattr(args, 'di_sense_R', 1e3),
                points_per_sweep=getattr(args, 'points_per_sweep', DEFAULT_POINTS_PER_SWEEP),
                plot_points_line=getattr(args, 'plot_points_line', False),
                show_ic_lines=not getattr(args, 'no_ic_lines', False),
                ic_rho_frac=getattr(args, 'ic_rho_frac', 0.03),
                datasets=map_datasets,
                iv_bf=getattr(args, 'IV_BF', False),
                ic_dvdi_ranges=_parse_ic_dvdi_ranges(getattr(args, 'ic_dvdi_range', None)),
                pre_jump_offset=getattr(args, 'ic_pre_jump_offset', 0),
                range_axis="T",
            ) or []

        # Build T → {Ic, Ir, method} and T → params from analysis or CSV
        ic_points_by_T = {}
        params_by_T = {}
        for p in params_list:
            if not p:
                continue
            Tk = p.get("T_K", np.nan)
            if not np.isfinite(Tk):
                continue
            params_by_T[float(Tk)] = p
            defn = p.get("Ic_definition", "rho_eff")
            if defn == "jump_dvdi":
                Ic = p.get("Ic+_f_mA", np.nan)
                Ir = p.get("Ic+_b_mA", p.get("Ir_eff+_b_mA", np.nan))
            else:
                Ic = p.get("Ic_eff+_f_mA", np.nan)
                Ir = p.get("Ir_eff+_b_mA", np.nan)
            if not np.isfinite(Ic):
                Ic = p.get("Ic_eff+_f_mA", p.get("Ic+_f_mA", np.nan))
            if np.isfinite(Ic) or np.isfinite(Ir):
                ic_points_by_T[float(Tk)] = {
                    "Ic": float(Ic) if np.isfinite(Ic) else np.nan,
                    "Ir": float(Ir) if np.isfinite(Ir) else np.nan,
                    "method": str(defn or "rho_eff"),
                }

        if ic_pts_file and want_ic_pts:
            ic_points_by_T = _load_ic_points_csv(ic_pts_file)
            print(f"  [map-I-IcPoints] loaded {len(ic_points_by_T)} "
                  f"point(s) from {ic_pts_file}")

        # 2) Write maps now that params (if any) are available
        if (want_map_I or want_map_IcRn) and map_datasets:
            print("Writing 2D intensity map(s)...")
            plot_2d_dvdi_map_from_single_file(
                filepath,
                channel_dV=args.channel_dV,
                channel_dI=args.channel_dI,
                T_max=T_max,
                di_sense_R=getattr(args, 'di_sense_R', 1e3),
                T_step=getattr(args, 'T_step', None) or getattr(args, 'T_round', None),
                T_initial=getattr(args, 'T_initial', None),
                T_final=getattr(args, 'T_final', None),
                points_per_sweep=getattr(args, 'points_per_sweep', DEFAULT_POINTS_PER_SWEEP),
                phase_channel=getattr(args, 'phase_channel', None),
                map_J=getattr(args, 'map_J', False),
                area_um2=getattr(args, 'area', None),
                iv_bf=getattr(args, 'IV_BF', False),
                dI_T_range=getattr(args, 'dI_T_range', None),
                split_sweeps=getattr(args, 'split_sweeps', False),
                do_map=want_map_I,
                map_IcRn=want_map_IcRn,
                ic_points_by_T=(ic_points_by_T if want_ic_pts else None),
                params_by_T=params_by_T if params_by_T else None,
                datasets=map_datasets,
            )

        # 3) Discrete-T V(I) overlays
        if want_VI_Ts and map_datasets:
            base = _sample_stem(filepath)
            zoom = getattr(args, "zoom", None)
            iv_bf = bool(getattr(args, "IV_BF", False))
            split = bool(getattr(args, "split_sweeps", False))
            if split and iv_bf:
                for br, tag in (("forward", "_F"), ("backward", "_B")):
                    out = f"{base}_VI_Ts{tag}.pdf"
                    plot_VI_at_Ts(
                        map_datasets, want_VI_Ts, out,
                        figsize=tuple(args.figsize),
                        branch=br, zoom=zoom, iv_bf=True,
                    )
            else:
                out = f"{base}_VI_Ts.pdf"
                plot_VI_at_Ts(
                    map_datasets, want_VI_Ts, out,
                    figsize=tuple(args.figsize),
                    zoom=zoom, iv_bf=iv_bf,
                )

        # 4) Interactive single-T diagnostic from multi-T file
        if want_plot_temp is not None and map_datasets:
            _plot_temp_from_multi_t(
                map_datasets, float(want_plot_temp),
                figsize=tuple(args.figsize),
                iv_bf=bool(getattr(args, "IV_BF", False)),
            )
        return
    raise ValueError(
        "IV: provide CSV file(s), --multi-temp PATTERN, --multi-t-file FILE or --multi-h-file FILE."
    )

def _find_comments_for_csv(csv_path):
    """Auto-locate a comments file next to a Hall/MR CSV."""
    stem = os.path.splitext(os.path.abspath(csv_path))[0]
    candidates = [
        stem + '_comments.txt',
        stem + '_comment.txt',
        stem + '.comments.txt',
        stem.replace('_001', '_001_comments') + '.txt',
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    # directory fallback: same prefix + comments
    d = os.path.dirname(stem)
    base = os.path.basename(stem)
    if os.path.isdir(d):
        for name in os.listdir(d):
            low = name.lower()
            if 'comment' in low and name.endswith('.txt') and base[:12] in name:
                return os.path.join(d, name)
    return None


def _run_Hall_MR(args):
    """Execute the Hall_MR subcommand."""
    n_T = len(args.fwd_files)

    bwd_files  = args.bwd_files  or [None] * n_T
    T_labels   = args.T_labels   or [None] * n_T

    if args.bwd_files is not None and len(args.bwd_files) not in (0, n_T):
        raise ValueError(
            f"--bwd-files must match the number of fwd_files ({n_T}), "
            f"got {len(args.bwd_files)}."
        )
    bwd_files = list(bwd_files) + [None] * (n_T - len(bwd_files))
    T_labels  = list(T_labels)  + [None] * (n_T - len(T_labels))

    # Comments: explicit list, or auto-discover next to each fwd CSV
    if args.comments:
        comments = list(args.comments) + [None] * (n_T - len(args.comments))
    else:
        comments = [_find_comments_for_csv(f) for f in args.fwd_files]

    fs = (args.figsize[0] / 2.54, args.figsize[1] / 2.54)
    base, ext = os.path.splitext(args.output)
    if not ext:
        ext = ".pdf"

    # Log file (rewritten each run) — comments and verbose meta go here only
    log_path = f"{base}_Hall_MR.log"
    log_fh = open(log_path, 'w', encoding='utf-8')

    def log(msg=''):
        log_fh.write(msg + '\n')
        log_fh.flush()

    def term(msg=''):
        print(msg)

    term(f"\nHall/MR analysis — {n_T} temperature scan(s)")
    log(f"Hall/MR analysis — {n_T} temperature scan(s)")
    log(f"output base: {base}")
    log(f"ryx_fit_mode: {getattr(args, 'ryx_fit_mode', 'normal')}")

    results = []

    for i, (fwd, bwd, cmt, lbl) in enumerate(
        zip(args.fwd_files, bwd_files, comments, T_labels)
    ):
        T_display = lbl if lbl else "auto"
        banner = (
            f"\n{'═'*62}\n"
            f"  Scan {i+1}/{n_T}   T = {T_display}\n"
            f"  fwd : {os.path.basename(fwd)}\n"
        )
        if bwd:
            banner += f"  bwd : {os.path.basename(bwd)}\n"
        banner += f"{'─'*62}"
        term(banner)
        log(banner)

        # Comments → log only (never terminal)
        if cmt is not None and os.path.isfile(cmt):
            meta = parse_hall_mr_comments(cmt)
            log(f"  [comments] file: {cmt}")
            for line in meta['raw']:
                if line.strip():
                    log(f"    {line}")
            log(f"  {'─'*56}")
        elif cmt is not None:
            log(f"  [comments] file not found: {cmt}")
        else:
            log(f"  [comments] none associated with {os.path.basename(fwd)}")

        result = analyze_hall_mr(
            fwd_source       = fwd,
            bwd_source       = bwd,
            hall_n           = args.hall_n,
            mr_n             = args.mr_n,
            hall_col         = args.hall_col,
            mr_col           = args.mr_col,
            current          = args.current,
            t                = args.thickness,
            w                = args.width,
            l                = args.length,
            V_cell_per_Z_A3  = args.V_cell_Z,
            fit_H_range_Oe   = (tuple(args.fit_H_range)
                                 if args.fit_H_range else None),
            rho_xx0_field_Oe = (args.rho_xx_field
                                 if args.rho_xx_field else None),
            ryx_fit_mode     = args.ryx_fit_mode,
            T_label          = lbl,
            n_grid           = args.n_grid,
        )
        results.append(result)

        # Hysteresis diagnostics BEFORE saved-file messages
        if getattr(args, 'check_hysteresis', False):
            to_u = _HALL_Ohm_m_to_uOhm_cm
            def _fu(v):
                return f"{v * to_u:.4g}" if np.isfinite(v) else "n/a"
            def _fh(v):
                return f"{v:.2f}" if np.isfinite(v) else "n/a"
            H0f = result.get('H0_fwd_Oe', np.nan)
            H0b = result.get('H0_bwd_Oe', np.nan)
            dH0 = result.get('dH0_abs_Oe', np.nan)
            msg = (
                f"  [hysteresis — raw point closest to H=0]\n"
                f"    fwd: H = {_fh(H0f)} Oe ,  "
                f"ρ_xx = {_fu(result.get('rxx0_fwd_Ohm_m'))} µΩ·cm ,  "
                f"ρ_yx = {_fu(result.get('ryx0_fwd_Ohm_m'))} µΩ·cm\n"
                f"    bwd: H = {_fh(H0b)} Oe ,  "
                f"ρ_xx = {_fu(result.get('rxx0_bwd_Ohm_m'))} µΩ·cm ,  "
                f"ρ_yx = {_fu(result.get('ryx0_bwd_Ohm_m'))} µΩ·cm\n"
                f"    |H_fwd − H_bwd| = {_fh(dH0)} Oe"
            )
            term(msg)
            log(msg)

        # ── Per-temperature figures ─────────────────────────────────────────
        T_str = f"{int(round(result['T_nominal_K']))}K"
        set_paper_style()

        fig_raw, _ = plot_hall_raw(result, show_T=args.show_T,
                                    figsize=args.figsize)
        path = f"{base}_raw_{T_str}{ext}"
        fig_raw.savefig(path, dpi=300)
        plt.close(fig_raw)
        term(f"  Saved {path}")

        fig_ah, ax_ah = plt.subplots(figsize=fs, constrained_layout=True)
        plot_hall_antisym(result, ax=ax_ah)
        path = f"{base}_ryx_{T_str}{ext}"
        fig_ah.savefig(path, dpi=300)
        plt.close(fig_ah)
        term(f"  Saved {path}")

        fig_rx, ax_rx = plt.subplots(figsize=fs, constrained_layout=True)
        plot_rho_xx(result, ax=ax_rx)
        path = f"{base}_rxx_{T_str}{ext}"
        fig_rx.savefig(path, dpi=300)
        plt.close(fig_rx)
        term(f"  Saved {path}")

        if np.any(np.isfinite(result['MR'])):
            fig_mr, ax_mr = plt.subplots(figsize=fs, constrained_layout=True)
            plot_MR_hall(result, ax=ax_mr)
            path = f"{base}_MR_{T_str}{ext}"
            fig_mr.savefig(path, dpi=300)
            plt.close(fig_mr)
            term(f"  Saved {path}")

        fig_fb, ax_fb = plt.subplots(figsize=fs, constrained_layout=True)
        plot_hall_antisym_fwd_bwd(result, ax=ax_fb)
        path = f"{base}_ryx_fwd_bwd_{T_str}{ext}"
        fig_fb.savefig(path, dpi=300)
        plt.close(fig_fb)
        term(f"  Saved {path}")

        fig_rxfb, ax_rxfb = plt.subplots(figsize=fs, constrained_layout=True)
        plot_rho_xx_fwd_bwd(result, ax=ax_rxfb, show_raw_points=False)
        path = f"{base}_rxx_fwd_bwd_{T_str}{ext}"
        fig_rxfb.savefig(path, dpi=300)
        plt.close(fig_rxfb)
        term(f"  Saved {path}")

        if getattr(args, 'zoom_Rxx', None) is not None:
            zlim = tuple(args.zoom_Rxx)
            fig_zx, ax_zx = plt.subplots(figsize=fs, constrained_layout=True)
            plot_rho_xx_fwd_bwd(result, ax=ax_zx, xlim=zlim,
                                show_raw_points=True)
            path = (f"{base}_rxx_fwd_bwd_zoom_"
                    f"{zlim[0]:g}-{zlim[1]:g}_{T_str}{ext}")
            fig_zx.savefig(path, dpi=300)
            plt.close(fig_zx)
            term(f"  Saved {path}")

        term(f"{'═'*62}")
        log(f"{'═'*62}")

    # ── Multi-temperature figures (only if >1 temperature) ────────────────
    if n_T > 1:
        set_paper_style()

        for plot_fn, fname_suffix in [
            (plot_RH_vs_T,   'multiT_RH'),
            (plot_nH_vs_T,   'multiT_nH'),
            (plot_muH_vs_T,  'multiT_muH'),
        ]:
            fig, ax = plt.subplots(figsize=fs, constrained_layout=True)
            plot_fn(results, ax=ax)
            path = f"{base}_{fname_suffix}{ext}"
            fig.savefig(path, dpi=300)
            plt.close(fig)
            term(f"  Saved {path}")

        cot_fit = fit_cot_theta_vs_T2(results)
        fig, ax = plt.subplots(figsize=fs, constrained_layout=True)
        plot_cot_theta_vs_T2(results, cot_fit=cot_fit, ax=ax)
        path = f"{base}_multiT_cotTheta{ext}"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        term(f"  Saved {path}")

        w2 = (args.figsize[0] * 2 / 2.54, args.figsize[1] / 2.54)
        fig_k, axes_k = plt.subplots(1, 2, figsize=w2, constrained_layout=True)
        plot_kohler(results, axes=axes_k)
        path = f"{base}_multiT_Kohler{ext}"
        fig_k.savefig(path, dpi=300)
        plt.close(fig_k)
        term(f"  Saved {path}")

        fig_ht, ax_ht = plt.subplots(figsize=fs, constrained_layout=True)
        plot_HT_scaling(results, ax=ax_ht)
        path = f"{base}_multiT_HT_scaling{ext}"
        fig_ht.savefig(path, dpi=300)
        plt.close(fig_ht)
        term(f"  Saved {path}")

        fig_rxxT, ax_rxxT = plt.subplots(figsize=fs, constrained_layout=True)
        plot_rxx_vs_T(results, ax=ax_rxxT)
        path = f"{base}_multiT_rxx_vs_T{ext}"
        fig_rxxT.savefig(path, dpi=300)
        plt.close(fig_rxxT)
        term(f"  Saved {path}")

        fig_ryxT, ax_ryxT = plt.subplots(figsize=fs, constrained_layout=True)
        plot_ryx_vs_T(results, ax=ax_ryxT)
        path = f"{base}_multiT_ryx_vs_T{ext}"
        fig_ryxT.savefig(path, dpi=300)
        plt.close(fig_ryxT)
        term(f"  Saved {path}")

        tstar = compute_T_star(results)
        fig_ts, ax_ts = plt.subplots(figsize=fs, constrained_layout=True)
        plot_T_star(results, tstar_result=tstar, ax=ax_ts)
        path = f"{base}_multiT_Tstar{ext}"
        fig_ts.savefig(path, dpi=300)
        plt.close(fig_ts)
        term(f"  Saved {path}")

        if getattr(args, 'intensity_plots', False):
            fig_i, ax_i = plt.subplots(figsize=fs, constrained_layout=True)
            plot_drxx_dH_intensity(results, ax=ax_i)
            path = f"{base}_multiT_drxx_dH_intensity{ext}"
            fig_i.savefig(path, dpi=300)
            plt.close(fig_i)
            term(f"  Saved {path}")

            fig_f, ax_f = plt.subplots(figsize=fs, constrained_layout=True)
            plot_drxx_dH_FFT_intensity(results, ax=ax_f)
            path = f"{base}_multiT_drxx_dH_FFT{ext}"
            fig_f.savefig(path, dpi=300)
            plt.close(fig_f)
            term(f"  Saved {path}")

    log_fh.close()
    term(f"\n  Log written to {log_path}")


PLOT_TYPES = {
    "RT": (_add_RT_parser, _run_RT),
    "IV": (_add_IV_dVdI_parser, _run_IV_dVdI),
    "Hall_MR": (_add_Hall_MR_parser, _run_Hall_MR),
}

def main():
    parser = argparse.ArgumentParser(
        description="Analyze and plot transport-measurement CSV files."
    )
    subparsers = parser.add_subparsers(dest="plot_type", required=True,
                                        help="Type of plot to produce")
    for add_parser, _ in PLOT_TYPES.values():
        add_parser(subparsers)

    args = parser.parse_args()

    set_paper_style()

    _, run = PLOT_TYPES[args.plot_type]
    run(args)


if __name__ == "__main__":
    main()