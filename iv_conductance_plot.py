#!/usr/bin/env python3
"""
iv_conductance_plot.py
----------------------
Phase-corrected differential conductance from rack IV CSVs.

Single-file / multi-file overlay
    G(V) or dV/dI(V) with interactive zoom.

Multi-T waterfall (one CSV, many temperatures)
    G vs V and G vs I, each temperature offset vertically, coloured
    cold (dark blue) → warm (red).

Phase-corrected formula (MATLAB transcription)
    R1   = X1 / cos(theta1 * pi/180)
    dVdI = R_sense * R2 / R1 * sign(cos((theta2 - theta1)*pi/180))
    G    = 1 / dVdI

CSV columns expected
    Is, Vdmm, X1, R2, theta1, theta2
Optional: Tsample (or Tset), Hsample

Back-and-forth (bf)
    is_bf=True → one temperature occupies 2*n_points - 1 rows
    (forward N + backward N sharing the turnaround). Primary arrays
    keep the first n_points points (MATLAB ``(:,1:n_points)``).

Plot modes
    Default (no --final): interactive matplotlib window only (testing).
    --final: publication PDF only; requires --xlim, --ylim and -o.

CLI examples
------------
    # interactive test of one or more single-T files
    python iv_conductance_plot.py a.csv b.csv \\
        --R 4700 10000 --n-points 101 --bf 0 0 --x-scale 1e3

    # final PDF for the same overlay
    python iv_conductance_plot.py a.csv b.csv \\
        --R 4700 10000 --n-points 101 --bf 0 0 \\
        --x-scale 1e3 --final --xlim -2 2 --ylim 0 0.8 -o overlay.pdf

    # multi-T waterfall (file is the argument of --multi-t)
    python iv_conductance_plot.py --multi-t map.csv \\
        --R 4700 --n-points 251 --bf 1 \\
        --offset 0.05 --x-scale 1e3 1e3

    # subset 2–10 K: colours still span the full file range (stay blue)
    python iv_conductance_plot.py --multi-t map.csv \\
        --R 4700 --n-points 251 --bf 1 \\
        --T-initial 2 --T-final 10 --offset 0.05 --x-scale 1e3 1e3

    # single temperature extracted from a multi-T file (colour from full range)
    python iv_conductance_plot.py --multi-t map.csv --plot-single-T 5 \\
        --R 4700 --n-points 251 --bf 1 --x-scale 1e3 1e3

    # multi-T final PDFs — xlim/ylim are the *single-T* window (SI or scaled);
    # y is expanded by (n_T-1)*offset for the stack
    python iv_conductance_plot.py --multi-t map.csv --final \\
        --R 4700 --n-points 251 --bf 1 \\
        --offset 0.05 --x-scale 1e3 1e3 \\
        --xlim -5 5 -0.5 0.5 --ylim 0 0.8 -o waterfall.pdf
"""

from __future__ import annotations

import argparse
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def _cmap(name: str = "turbo"):
    """Matplotlib ≥3.7 compatible colormap lookup.

    Default ``turbo``: cold→warm without a white mid-tone that vanishes
    on a light background (unlike coolwarm).
    """
    try:
        return plt.colormaps[name]
    except (AttributeError, KeyError):
        return plt.get_cmap(name)


# ---------------------------------------------------------------------------
# Publication-style defaults
# ---------------------------------------------------------------------------

def set_paper_style() -> None:
    """Serif fonts, inward ticks – suitable for journal figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class IVData:
    """Container returned by ``load_iv`` / ``load_multi_t_iv``."""
    I: np.ndarray          # current (A), shape (n_points,)
    V: np.ndarray          # voltage (V)
    dVdI: np.ndarray       # differential resistance (Ohm); NaN if dV_only
    G: np.ndarray          # differential conductance (S) = 1/dVdI; NaN if dV_only
    T: Optional[np.ndarray] = None
    T_setpoint: Optional[float] = None   # nominal T for multi-T segments
    branch: Optional[np.ndarray] = None
    is_bf: bool = False
    n_points: int = 0
    R_sense: float = 0.0
    label: str = ""
    path: str = ""
    dV: Optional[np.ndarray] = None      # LIA dV voltage (V); set when available
    dV_only: bool = False                # True → no usable dI; plot dV not G/dVdI
    Rn_Ohm: Optional[float] = None       # high-bias normal-state resistance
    I_full: Optional[np.ndarray] = field(default=None, repr=False)
    V_full: Optional[np.ndarray] = field(default=None, repr=False)
    dVdI_full: Optional[np.ndarray] = field(default=None, repr=False)
    G_full: Optional[np.ndarray] = field(default=None, repr=False)
    dV_full: Optional[np.ndarray] = field(default=None, repr=False)
    branch_full: Optional[np.ndarray] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Loading & phase-corrected dV/dI
# ---------------------------------------------------------------------------

def _read_csv(path: str) -> pd.DataFrame:
    """Load a rack CSV; tolerate common column-name variants."""
    df = pd.read_csv(path)
    rename = {
        "Tset": "Tsample",
        "T_set": "Tsample",
        "Temperature (K)": "Tsample",
        "Current (A)": "Is",
        "Voltage (V)": "Vdmm",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    return df


def _phase_corrected_dVdI(
    X1: np.ndarray,
    R2: np.ndarray,
    theta1_deg: np.ndarray,
    theta2_deg: np.ndarray,
    R_sense: float,
) -> np.ndarray:
    """
    MATLAB transcription:

        R1   = X1 ./ cos(theta1*pi/180);
        dVdI = R * R2 ./ R1 .* sign(cos((theta2-theta1)*pi/180));
    """
    th1 = np.deg2rad(theta1_deg)
    th2 = np.deg2rad(theta2_deg)

    with np.errstate(divide="ignore", invalid="ignore"):
        R1 = X1 / np.cos(th1)
        dVdI = R_sense * R2 / R1 * np.sign(np.cos(th2 - th1))

    bad = (~np.isfinite(dVdI)) | (np.abs(R1) < 1e-30)
    return np.where(bad, np.nan, dVdI)


def _parse_dI_T_range_arg(raw):
    """
    Normalise CLI ``--dI-T-range``.

    Returns
    -------
    None
        Flag omitted → measured dI at every T.
    "none"
        No usable dI → dV-only.
    (T_lo, T_hi)
        Trusted measured-dI window; average+MAD outside.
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
    """Hampel (rolling-median MAD) peak clean; returns (cleaned, n_cleaned)."""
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
    med = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        finite = y[lo:hi][np.isfinite(y[lo:hi])]
        if len(finite):
            med[i] = np.median(finite)
    resid = y - med
    finite_resid = resid[np.isfinite(resid)]
    if len(finite_resid) < 3:
        return y, 0
    mad = float(np.median(np.abs(finite_resid)))
    finite_y = y[np.isfinite(y)]
    y_scale = float(np.median(np.abs(finite_y))) if len(finite_y) else 0.0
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


def _label_branches(n_total: int, n_points: int, is_bf: bool) -> np.ndarray:
    """Forward = first n_points; if bf, remainder is backward."""
    branch = np.full(n_total, "forward", dtype=object)
    if is_bf and n_total > n_points:
        branch[n_points:] = "backward"
    return branch


def _extract_channels(
    df: pd.DataFrame,
    channel_dI: str,
    channel_dV: str,
    theta_dI: str,
    theta_dV: str,
    path: str,
) -> tuple[np.ndarray, ...]:
    required = ["Is", "Vdmm", channel_dI, channel_dV, theta_dI, theta_dV]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"{path}: missing columns {missing}. Available: {list(df.columns)}"
        )
    I = df["Is"].to_numpy(dtype=float)
    V = df["Vdmm"].to_numpy(dtype=float)
    X1 = df[channel_dI].to_numpy(dtype=float)
    R2 = df[channel_dV].to_numpy(dtype=float)
    th1 = df[theta_dI].to_numpy(dtype=float)
    th2 = df[theta_dV].to_numpy(dtype=float)
    T = df["Tsample"].to_numpy(dtype=float) if "Tsample" in df.columns else None
    return I, V, X1, R2, th1, th2, T


def load_iv(
    csv_path: str,
    R_sense: float,
    n_points: int,
    is_bf: bool = False,
    label: Optional[str] = None,
    channel_dI: str = "X1",
    channel_dV: str = "R2",
    theta_dI: str = "theta1",
    theta_dV: str = "theta2",
    rn_criterion: float = 0.5,
) -> IVData:
    """Load one single-T (or first-segment) IV CSV."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    df = _read_csv(csv_path)
    I_full, V_full, X1, R2, th1, th2, T_full = _extract_channels(
        df, channel_dI, channel_dV, theta_dI, theta_dV, csv_path,
    )

    dVdI_full = _phase_corrected_dVdI(X1, R2, th1, th2, R_sense)
    with np.errstate(divide="ignore", invalid="ignore"):
        G_full = np.where(np.abs(dVdI_full) > 1e-30, 1.0 / dVdI_full, np.nan)

    n_total = len(I_full)
    if is_bf:
        expected = 2 * n_points - 1
        if n_total < n_points:
            raise ValueError(
                f"{csv_path}: is_bf=True but only {n_total} rows "
                f"(need at least n_points={n_points})."
            )
        if n_total != expected:
            warnings.warn(
                f"{csv_path}: is_bf=True, expected {expected} rows "
                f"(2*n_points-1), found {n_total}. "
                f"Using first {n_points} points for primary arrays.",
                UserWarning,
                stacklevel=2,
            )
    else:
        if n_total < n_points:
            raise ValueError(
                f"{csv_path}: only {n_total} rows, n_points={n_points}."
            )

    branch_full = _label_branches(n_total, n_points, is_bf)
    sl = slice(0, n_points)

    if label is None:
        label = os.path.splitext(os.path.basename(csv_path))[0]

    Rn = estimate_Rn(I_full[sl], V_full[sl], rn_criterion=rn_criterion)
    return IVData(
        I=I_full[sl], V=V_full[sl], dVdI=dVdI_full[sl], G=G_full[sl],
        T=T_full[sl] if T_full is not None else None,
        branch=branch_full[sl], is_bf=is_bf, n_points=n_points,
        R_sense=R_sense, label=label, path=csv_path,
        dV=np.asarray(R2[sl], dtype=float),
        dV_full=np.asarray(R2, dtype=float),
        Rn_Ohm=Rn if np.isfinite(Rn) else None,
        I_full=I_full, V_full=V_full, dVdI_full=dVdI_full,
        G_full=G_full, branch_full=branch_full,
    )


# ---------------------------------------------------------------------------
# Multi-T segmentation
# ---------------------------------------------------------------------------

def _parse_temp_grid_from_filename(filepath: str) -> dict:
    """Extract T_initial, T_final, T_step from names like ``2to35K_0.5Kstep``."""
    name = os.path.basename(str(filepath))
    out: dict = {}
    m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)\s*k", name)
    if m:
        out["T_initial"] = float(m.group(1))
        out["T_final"] = float(m.group(2))
    m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*k\s*step", name)
    if m:
        out["T_step"] = float(m.group(1))
    return out


def _build_T_grid(
    T_initial: Optional[float],
    T_final: Optional[float],
    T_step: Optional[float],
    filepath: str,
) -> np.ndarray:
    """Full temperature grid used to segment the file (not the plot window)."""
    meta = _parse_temp_grid_from_filename(filepath)
    if T_initial is None:
        T_initial = meta.get("T_initial")
    if T_final is None:
        T_final = meta.get("T_final")
    if T_step is None:
        T_step = meta.get("T_step")

    if T_initial is None or T_final is None or T_step is None or T_step <= 0:
        raise ValueError(
            "Temperature grid unknown. Pass --T-grid-initial, --T-grid-final, "
            "--T-step or encode them in the filename (e.g. 2to35K_0.5Kstep)."
        )

    n = int(round((T_final - T_initial) / T_step)) + 1
    return T_initial + np.arange(n) * T_step


def load_multi_t_iv(
    csv_path: str,
    R_sense: float,
    n_points: int,
    is_bf: bool = False,
    T_grid_initial: Optional[float] = None,
    T_grid_final: Optional[float] = None,
    T_step: Optional[float] = None,
    channel_dI: str = "X1",
    channel_dV: str = "R2",
    theta_dI: str = "theta1",
    theta_dV: str = "theta2",
    dI_T_range=None,
) -> tuple[list[IVData], float, float]:
    """
    Split a multi-T rack IV file into one ``IVData`` per temperature setpoint.

    Always segments the **full** grid encoded in the filename (or explicit
    grid arguments). Plot-range filtering (``--T-initial`` / ``--T-final``)
    is applied later so colours stay anchored to the full data set.

    ``dI_T_range`` policy (same as plot_csv_data.py):
      * omitted / None → measured phase-corrected dI at every T
      * ``"none"`` → no usable dI; store LIA dV and set ``dV_only=True``
      * ``(T_lo, T_hi)`` → measured dI inside the window; outside, MAD-cleaned
        average dI spectrum from the window mapped onto each current grid

    Returns
    -------
    datasets : list[IVData]
    T_full_min, T_full_max : float
        Extremes of the loaded setpoints (for colormap normalisation).
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    df = _read_csv(csv_path)
    I_all, V_all, X1, R2, th1, th2, T_all = _extract_channels(
        df, channel_dI, channel_dV, theta_dI, theta_dV, csv_path,
    )
    # R2 is the LIA dV channel voltage
    dV_all = np.asarray(R2, dtype=float)
    dVdI_all = _phase_corrected_dVdI(X1, R2, th1, th2, R_sense)
    with np.errstate(divide="ignore", invalid="ignore"):
        G_all = np.where(np.abs(dVdI_all) > 1e-30, 1.0 / dVdI_all, np.nan)
        dI_phys_all = np.where(
            np.abs(dVdI_all) > 1e-30, dV_all / dVdI_all, np.nan
        )

    T_grid = _build_T_grid(T_grid_initial, T_grid_final, T_step, csv_path)
    stride = (2 * n_points - 1) if is_bf else n_points
    n_total = len(I_all)
    n_expected = len(T_grid) * stride

    if n_total < stride:
        raise ValueError(
            f"{csv_path}: only {n_total} rows, need at least stride={stride}."
        )
    if n_total != n_expected:
        warnings.warn(
            f"{csv_path}: {n_total} rows vs grid expectation "
            f"{len(T_grid)} × {stride} = {n_expected}. "
            f"Using min(available, grid) complete temperatures.",
            UserWarning,
            stacklevel=2,
        )

    policy = _parse_dI_T_range_arg(dI_T_range)
    dV_only_all = policy == "none"
    dI_lo = dI_hi = None
    if dV_only_all:
        print(
            "  [dI-T-range] no usable dI at any temperature (policy=none).  "
            "Plots will use LIA dV only."
        )
    elif isinstance(policy, tuple):
        dI_lo, dI_hi = policy
        print(
            f"  [dI-T-range] reliable dI window: [{dI_lo:g}, {dI_hi:g}] K.  "
            f"Outside: MAD-cleaned average dI spectrum mapped onto each "
            f"temperature's current grid."
        )

    n_seg = min(len(T_grid), n_total // stride)
    datasets: list[IVData] = []
    reliable_packs = []  # (I, dI_phys) inside the trusted window

    for k in range(n_seg):
        i0 = k * stride
        i1 = i0 + stride
        block_I = I_all[i0:i1]
        block_V = V_all[i0:i1]
        block_dV = dV_all[i0:i1]
        block_dVdI = dVdI_all[i0:i1]
        block_G = G_all[i0:i1]
        block_dI = dI_phys_all[i0:i1]
        block_T = T_all[i0:i1] if T_all is not None else None
        branch_full = _label_branches(len(block_I), n_points, is_bf)

        sl = slice(0, n_points)
        Tset = float(T_grid[k])
        label = f"{Tset:g} K"
        dV_only = dV_only_all

        if dV_only:
            block_dVdI = np.full_like(block_I, np.nan)
            block_G = np.full_like(block_I, np.nan)
        elif dI_lo is not None:
            in_window = dI_lo - 1e-9 <= Tset <= dI_hi + 1e-9
            if in_window:
                mask = np.isfinite(block_I[sl]) & np.isfinite(block_dI[sl])
                if np.count_nonzero(mask) >= 2:
                    reliable_packs.append(
                        (block_I[sl][mask].copy(), block_dI[sl][mask].copy())
                    )
            else:
                # Placeholder — replaced after average is built
                block_dVdI = np.full_like(block_I, np.nan)
                block_G = np.full_like(block_I, np.nan)

        Rn_seg = estimate_Rn(block_I[sl], block_V[sl], rn_criterion=0.5)
        datasets.append(IVData(
            I=block_I[sl], V=block_V[sl],
            dVdI=block_dVdI[sl], G=block_G[sl],
            T=block_T[sl] if block_T is not None else None,
            T_setpoint=Tset,
            branch=branch_full[sl], is_bf=is_bf, n_points=n_points,
            R_sense=R_sense, label=label, path=csv_path,
            dV=block_dV[sl], dV_only=dV_only,
            Rn_Ohm=Rn_seg if np.isfinite(Rn_seg) else None,
            I_full=block_I, V_full=block_V, dVdI_full=block_dVdI,
            G_full=block_G, dV_full=block_dV, branch_full=branch_full,
        ))

    # Average + MAD clean for outer temperatures
    if dI_lo is not None and reliable_packs:
        I_min = min(p[0].min() for p in reliable_packs)
        I_max = max(p[0].max() for p in reliable_packs)
        n_grid_pts = max(len(p[0]) for p in reliable_packs)
        I_common = np.linspace(I_min, I_max, n_grid_pts)
        dI_stack = []
        for I_r, dI_r in reliable_packs:
            order = np.argsort(I_r)
            dI_stack.append(np.interp(
                I_common, I_r[order], dI_r[order], left=np.nan, right=np.nan,
            ))
        avg_dI = np.nanmean(np.vstack(dI_stack), axis=0)
        avg_dI, n_peaks = _mad_clean_spectrum(avg_dI, window=11, mad_thresh=5.0)
        good = np.isfinite(avg_dI)
        avg_I, avg_val = I_common[good], avg_dI[good]

        n_outer = 0
        for i, d in enumerate(datasets):
            Tset = float(d.T_setpoint)
            if dI_lo - 1e-9 <= Tset <= dI_hi + 1e-9:
                continue
            dI_m = np.interp(d.I, avg_I, avg_val, left=np.nan, right=np.nan)
            dI_m = _extrapolate_edges(d.I, dI_m, n_edge=3)
            dV = d.dV if d.dV is not None else np.full_like(d.I, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                dVdI_m = np.where(np.abs(dI_m) > 1e-30, dV / dI_m, np.nan)
                G_m = np.where(np.abs(dVdI_m) > 1e-30, 1.0 / dVdI_m, np.nan)
            d.dVdI = dVdI_m
            d.G = G_m
            # Also update full arrays (forward segment length = n_points)
            if d.dVdI_full is not None and len(d.dVdI_full) >= len(dVdI_m):
                d.dVdI_full = d.dVdI_full.copy()
                d.G_full = d.G_full.copy()
                d.dVdI_full[:len(dVdI_m)] = dVdI_m
                d.G_full[:len(G_m)] = G_m
            n_outer += 1
        n_inner = len(datasets) - n_outer
        print(
            f"  [dI-T-range] {n_inner} temperature(s) used measured dI; "
            f"{n_outer} used average dI from [{dI_lo:g}, {dI_hi:g}] K "
            f"({len(reliable_packs)} spectra averaged, {n_peaks} MAD peak(s) cleaned)."
        )
    elif dI_lo is not None:
        print(
            f"  [dI-T-range] WARNING: no usable spectra in [{dI_lo:g}, {dI_hi:g}] K "
            "— switching all temperatures to dV-only."
        )
        for d in datasets:
            d.dV_only = True
            d.dVdI = np.full_like(d.I, np.nan)
            d.G = np.full_like(d.I, np.nan)
            if d.dVdI_full is not None:
                d.dVdI_full = np.full_like(d.dVdI_full, np.nan)
                d.G_full = np.full_like(d.G_full, np.nan)

    Ts = np.array([float(d.T_setpoint) for d in datasets])
    T_full_min = float(Ts.min()) if len(Ts) else float("nan")
    T_full_max = float(Ts.max()) if len(Ts) else float("nan")

    print(
        f"  [multi-T] {n_seg} temperature(s) from {csv_path}  "
        f"(stride={stride}, n_points={n_points}, bf={is_bf}, "
        f"T full range [{T_full_min:g}, {T_full_max:g}] K)"
    )
    return datasets, T_full_min, T_full_max


# ---------------------------------------------------------------------------
# Plotting – single / overlay
# ---------------------------------------------------------------------------

# SI base symbols for axis quantities
_BASE_UNIT = {
    "V": "V",
    "I": "A",
    "G": "S",
    "dVdI": r"$\Omega$",
    "dV": "V",
}


def _si_prefix(scale: float) -> tuple[str, str]:
    """
    Map a multiplicative scale factor to an SI prefix and a short name.

    scale multiplies the *raw SI value* before plotting, so:
        1    → no prefix (V, A, S, Ω)
        1e3  → milli  (mV, mA, mS, mΩ)
        1e6  → micro  (µV, µA, µS, µΩ)
        1e-3 → kilo   (kV, kA, kS, kΩ)
    """
    # tolerate float noise around exact decade values
    decades = {
        1e-12: ("T", "tera"),
        1e-9: ("G", "giga"),
        1e-6: ("M", "mega"),
        1e-3: ("k", "kilo"),
        1.0: ("", ""),
        1e3: ("m", "milli"),
        1e6: (r"$\mu$", "micro"),
        1e9: ("n", "nano"),
        1e12: ("p", "pico"),
    }
    for factor, (sym, name) in decades.items():
        if abs(scale - factor) / factor < 1e-9:
            return sym, name
    # arbitrary scale: no named prefix
    return "", ""


def _axis_label(quantity: str, scale: float, normalize: bool = False) -> str:
    """Pretty axis label with SI prefix inferred from *scale*."""
    if normalize and quantity == "G":
        return r"$G / G_n$"
    if normalize and quantity == "dVdI":
        return r"$(dV/dI) / R_n$"
    base = _BASE_UNIT[quantity]
    prefix, _ = _si_prefix(scale)
    if quantity == "dVdI":
        if prefix:
            return rf"$dV/dI$ ({prefix}$\Omega$)"
        return r"$dV/dI$ ($\Omega$)"
    if quantity == "dV":
        unit = f"{prefix}V" if prefix else "V"
        return rf"$dV$ ({unit})"
    symbol = {"V": "V", "I": "I", "G": "G"}[quantity]
    unit = f"{prefix}{base}" if prefix else base
    return rf"${symbol}$ ({unit})"


def estimate_Rn(I: np.ndarray, V: np.ndarray, rn_criterion: float = 0.5) -> float:
    """Linear fit of V(I) in the high-bias window |I| > rn_criterion · max|I|.

    Returns Rn in Ohm, or NaN if the window is too sparse.
    """
    I = np.asarray(I, dtype=float)
    V = np.asarray(V, dtype=float)
    m = np.isfinite(I) & np.isfinite(V)
    if np.count_nonzero(m) < 5:
        return float("nan")
    I, V = I[m], V[m]
    I_max = float(np.nanmax(np.abs(I)))
    if not np.isfinite(I_max) or I_max < 1e-30:
        return float("nan")
    hb = np.abs(I) > float(rn_criterion) * I_max
    if np.count_nonzero(hb) < 3:
        return float("nan")
    # Separate polarities and average slopes when both exist
    slopes = []
    for mask in (I > 0, I < 0):
        sel = hb & mask
        if np.count_nonzero(sel) >= 3:
            slope, _ = np.polyfit(I[sel], V[sel], 1)
            if np.isfinite(slope) and slope > 0:
                slopes.append(float(slope))
    if not slopes:
        slope, _ = np.polyfit(I[hb], V[hb], 1)
        return float(slope) if np.isfinite(slope) else float("nan")
    return float(np.mean(slopes))


def _extrapolate_edges(x: np.ndarray, y: np.ndarray, n_edge: int = 3) -> np.ndarray:
    """Fill leading/trailing NaNs of *y* by linear extrapolation from the
    nearest *n_edge* finite points (used when mapping average dI near sweep
    edges where the common grid may leave a few points undefined).
    """
    y = np.asarray(y, dtype=float).copy()
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(y) & np.isfinite(x)
    if np.count_nonzero(finite) < 2:
        return y
    idx = np.where(finite)[0]
    # leading
    if idx[0] > 0:
        i0, i1 = idx[0], idx[min(n_edge - 1, len(idx) - 1)]
        if i1 > i0 and x[i1] != x[i0]:
            slope = (y[i1] - y[i0]) / (x[i1] - x[i0])
            for j in range(idx[0]):
                y[j] = y[i0] + slope * (x[j] - x[i0])
    # trailing
    if idx[-1] < len(y) - 1:
        i1 = idx[-1]
        i0 = idx[max(0, len(idx) - n_edge)]
        if i1 > i0 and x[i1] != x[i0]:
            slope = (y[i1] - y[i0]) / (x[i1] - x[i0])
            for j in range(idx[-1] + 1, len(y)):
                y[j] = y[i1] + slope * (x[j] - x[i1])
    return y


def _y_from_data(d: "IVData", quantity: str, use_full: bool = False,
                 normalize: bool = False) -> np.ndarray:
    """Select the y-array for plotting; honour dV_only and optional Rn normalize.

    When *normalize* is True and Rn is available:
      G    → G / Gn   with Gn = 1/Rn
      dVdI → dVdI / Rn
    """
    qty = quantity
    if getattr(d, "dV_only", False) and qty in ("G", "dVdI"):
        qty = "dV"
    if use_full:
        if qty == "G":
            y = d.G_full
        elif qty == "dVdI":
            y = d.dVdI_full
        elif qty == "dV":
            y = d.dV_full if d.dV_full is not None else d.dV
        else:
            raise ValueError(f"Unknown quantity {quantity!r}")
    else:
        if qty == "G":
            y = d.G
        elif qty == "dVdI":
            y = d.dVdI
        elif qty == "dV":
            y = d.dV if d.dV is not None else np.full_like(d.I, np.nan)
        else:
            raise ValueError(f"Unknown quantity {quantity!r}")

    if normalize and qty in ("G", "dVdI") and y is not None:
        Rn = getattr(d, "Rn_Ohm", None)
        if Rn is not None and np.isfinite(Rn) and Rn > 0:
            if qty == "G":
                y = np.asarray(y, dtype=float) * float(Rn)  # G/Gn = G*Rn
            else:
                y = np.asarray(y, dtype=float) / float(Rn)  # dVdI/Rn
    return y


def _effective_quantity(datasets, quantity: str) -> str:
    """If every dataset is dV_only, force the plotted quantity to dV."""
    if datasets and all(getattr(d, "dV_only", False) for d in (
        datasets if isinstance(datasets, (list, tuple)) else [datasets]
    )):
        return "dV"
    return quantity


def _fmt_limit_with_unit(value: float, quantity: str, scale: float) -> str:
    """Format a limit value with the unit implied by *scale* (plot units)."""
    prefix, _ = _si_prefix(scale)
    base = _BASE_UNIT[quantity]
    if quantity == "dVdI":
        unit = f"{prefix}Ω" if prefix and prefix != r"$\mu$" else (
            "µΩ" if prefix == r"$\mu$" else "Ω"
        )
    else:
        plain_prefix = "µ" if prefix == r"$\mu$" else prefix
        unit = f"{plain_prefix}{base}"
    return f"{value:g} {unit}"


def _style_from_points_line(plot_points_line: bool) -> tuple[str, str]:
    """Return (marker, linestyle) for scatter-only or scatter+line."""
    if plot_points_line:
        return ".", "-"
    return ".", "none"


def plot_G_vs_V(
    data: Union[IVData, Sequence[IVData]],
    ax: Optional[Axes] = None,
    *,
    quantity: str = "G",
    x_quantity: str = "V",       # "V" or "I"
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    use_full: bool = False,
    normalize: bool = False,
    color: Optional[Union[str, tuple]] = None,
    marker: str = ".",
    markersize: float = 6,
    linestyle: str = "none",
    plot_points_line: bool = False,
    alpha: float = 0.9,
    show: bool = True,
    title: Optional[str] = None,
) -> tuple[Figure, Axes]:
    """Plot G (or dV/dI) versus V or I for one or more single-T datasets."""
    if isinstance(data, IVData):
        datasets = [data]
    else:
        datasets = list(data)

    if plot_points_line:
        marker, linestyle = _style_from_points_line(True)

    if ax is None:
        set_paper_style()
        fig, ax = plt.subplots(figsize=(12.0 / 2.54, 8.5 / 2.54))
    else:
        fig = ax.figure

    cycle = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["k", "C0", "C1", "C2", "C3"]
    )

    plot_qty = _effective_quantity(datasets, quantity)
    # Normalized quantities are dimensionless → ignore y_scale
    y_eff = 1.0 if (normalize and plot_qty in ("G", "dVdI")) else y_scale
    for i, d in enumerate(datasets):
        c = color if color is not None else cycle[i % len(cycle)]
        if use_full and d.is_bf and d.V_full is not None:
            x_raw = d.V_full if x_quantity == "V" else d.I_full
            y_raw = _y_from_data(d, plot_qty, use_full=True, normalize=normalize)
            br = d.branch_full
            for bname, bcolor in (("forward", c), ("backward", "C3")):
                m = br == bname
                if not np.any(m):
                    continue
                ax.plot(
                    x_raw[m] * x_scale, y_raw[m] * y_eff,
                    marker=marker, markersize=markersize,
                    linestyle=linestyle, color=bcolor, alpha=alpha,
                    label=f"{d.label} ({bname})",
                )
        else:
            x_raw = d.V if x_quantity == "V" else d.I
            y_raw = _y_from_data(d, plot_qty, use_full=False, normalize=normalize)
            ax.plot(
                x_raw * x_scale, y_raw * y_eff,
                marker=marker, markersize=markersize,
                linestyle=linestyle, color=c,
                alpha=alpha, label=d.label,
            )

    if xlabel is None:
        xlabel = _axis_label(x_quantity, x_scale)
    if ylabel is None:
        ylabel = _axis_label(plot_qty, y_eff, normalize=normalize and plot_qty in ("G", "dVdI"))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if len(datasets) > 1 or (use_full and any(d.is_bf for d in datasets)):
        ax.legend(loc="best")
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def overlay_files(
    datasets: Sequence[IVData],
    **kwargs,
) -> tuple[Figure, Axes]:
    """Convenience wrapper: plot many ``IVData`` objects on one axes."""
    return plot_G_vs_V(datasets, **kwargs)


# ---------------------------------------------------------------------------
# Plotting – multi-T waterfall
# ---------------------------------------------------------------------------

def _T_key(d: IVData) -> float:
    if d.T_setpoint is not None:
        return float(d.T_setpoint)
    if d.T is not None and np.any(np.isfinite(d.T)):
        return float(np.nanmean(d.T))
    return 0.0


def _color_for_T(T: float, T_min: float, T_max: float):
    """Colour of temperature *T* on the full-range turbo scale."""
    cmap = _cmap("turbo")
    if not np.isfinite(T_min) or not np.isfinite(T_max) or T_max <= T_min:
        return cmap(0.0)
    return cmap((float(T) - T_min) / (T_max - T_min))


def _xy_from_dataset(
    d: IVData,
    quantity: str,
    x_quantity: str,
    use_full: bool,
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_raw, y_raw) for one dataset in SI units."""
    if use_full and d.is_bf and d.V_full is not None:
        x_raw = d.V_full if x_quantity == "V" else d.I_full
        y_raw = _y_from_data(d, quantity, use_full=True, normalize=normalize)
    else:
        x_raw = d.V if x_quantity == "V" else d.I
        y_raw = _y_from_data(d, quantity, use_full=False, normalize=normalize)
    return np.asarray(x_raw, dtype=float), np.asarray(y_raw, dtype=float)


def _first_curve_y_minimum(
    datasets: Sequence[IVData],
    quantity: str,
    x_quantity: str,
    use_full: bool,
    normalize: bool = False,
) -> tuple[float, float, float]:
    """
    On the first temperature curve, find the finite point with smallest y.

    Returns (x_ref, y_min_SI, T_first).  y_min is used only to set the lower
    axis limit so the valley of the first trace stays inside the window.
    """
    d0 = datasets[0]
    x0, y0 = _xy_from_dataset(d0, quantity, x_quantity, use_full, normalize=normalize)
    finite = np.isfinite(x0) & np.isfinite(y0)
    if not np.any(finite):
        raise ValueError("Cannot find y-minimum on first curve: no finite points.")
    idx = int(np.nanargmin(np.where(finite, y0, np.nan)))
    return float(x0[idx]), float(y0[idx]), _T_key(d0)


def plot_waterfall(
    datasets: Sequence[IVData],
    ax: Optional[Axes] = None,
    *,
    quantity: str = "G",
    x_quantity: str = "V",       # "V" or "I"
    offset: float = 0.05,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    use_full: bool = False,
    normalize: bool = False,
    T_norm_min: Optional[float] = None,
    T_norm_max: Optional[float] = None,
    marker: str = ".",
    markersize: float = 3,
    linestyle: str = "none",
    plot_points_line: bool = False,
    alpha: float = 0.85,
    show_colorbar: bool = True,
    show: bool = True,
    title: Optional[str] = None,
) -> tuple[Figure, Axes, float]:
    """
    Offset-stack of G (or dV/dI) vs V or I for a temperature series.

    Curves are plotted as absolute SI values plus a vertical stack offset:

        y_plot = (y_raw + k * offset) * y_scale

    The y-minimum of the first plotted temperature is reported for diagnostics
    only; ylim lower edge is controlled by the user ``--ylim``.

    Returns
    -------
    fig, ax, y_min_first_si
    """
    if not datasets:
        raise ValueError("plot_waterfall: empty dataset list.")

    if plot_points_line:
        marker, linestyle = _style_from_points_line(True)

    datasets = sorted(datasets, key=_T_key)
    Ts = np.array([_T_key(d) for d in datasets])
    t0 = float(T_norm_min) if T_norm_min is not None else float(Ts.min())
    t1 = float(T_norm_max) if T_norm_max is not None else float(Ts.max())

    if ax is None:
        set_paper_style()
        fig, ax = plt.subplots(figsize=(12.0 / 2.54, 10.0 / 2.54))
    else:
        fig = ax.figure

    plot_qty = _effective_quantity(datasets, quantity)
    y_eff = 1.0 if (normalize and plot_qty in ("G", "dVdI")) else y_scale

    x_ref, y_min_first, T_first = _first_curve_y_minimum(
        datasets, plot_qty, x_quantity, use_full, normalize=normalize,
    )
    print(
        f"  [waterfall] first plotted T={T_first:g} K: "
        f"y-min={y_min_first:.6g} SI at x={x_ref:.6g} ({x_quantity})"
    )

    for k, d in enumerate(datasets):
        x_raw, y_raw = _xy_from_dataset(
            d, plot_qty, x_quantity, use_full, normalize=normalize)
        y_plot = (y_raw + k * offset) * y_eff
        ax.plot(
            x_raw * x_scale, y_plot,
            marker=marker, markersize=markersize,
            linestyle=linestyle,
            color=_color_for_T(_T_key(d), t0, t1),
            alpha=alpha,
            label=d.label,
        )

    if xlabel is None:
        xlabel = _axis_label(x_quantity, x_scale)
    if ylabel is None:
        base = _axis_label(
            plot_qty, y_eff,
            normalize=normalize and plot_qty in ("G", "dVdI"),
        )
        if offset:
            off_scaled = offset * y_eff
            ylabel = base + f"  + offset ({off_scaled:g} / curve)"
        else:
            ylabel = base

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, which="both", alpha=0.2)

    if show_colorbar:
        norm = Normalize(vmin=t0, vmax=t1 if t1 > t0 else t0 + 1.0)
        sm = plt.cm.ScalarMappable(cmap=_cmap("turbo"), norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04)
        cbar.set_label(r"$T$ (K)")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax, y_min_first


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _parse_bool_token(s: str) -> bool:
    v = s.strip().lower()
    if v in ("1", "true", "t", "yes", "y"):
        return True
    if v in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(
        f"invalid boolean '{s}' (use 1/0, true/false, yes/no)"
    )


def _expand_per_file(values: Sequence, n_files: int, name: str) -> list:
    if len(values) == 1:
        return list(values) * n_files
    if len(values) == n_files:
        return list(values)
    raise SystemExit(
        f"{name}: pass either 1 value (applied to all files) "
        f"or exactly {n_files} values (one per file). Got {len(values)}."
    )


def _scales_VI(values: Optional[Sequence[float]], name: str, default: float = 1.0) -> tuple[float, float]:
    """
    Parse --x-scale / --y-scale style args for the V-plot and I-plot.

    0 values → (default, default)
    1 value  → broadcast to both plots
    2 values → (scale_V, scale_I)
    """
    if values is None or len(values) == 0:
        return default, default
    if len(values) == 1:
        return float(values[0]), float(values[0])
    if len(values) == 2:
        return float(values[0]), float(values[1])
    raise SystemExit(
        f"{name}: pass 1 value (both plots) or 2 values "
        f"(V-plot, I-plot). Got {len(values)}."
    )


def _limits_VI(
    values: Optional[Sequence[float]],
    name: str,
) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """
    Parse --xlim / --ylim for the V-plot and I-plot.

    None / empty → (None, None)
    2 values     → same [min, max] for both plots
    4 values     → [Vmin, Vmax], [Imin, Imax]

    For waterfall plots these are interpreted as the axis window of **one
    single temperature** (no offset).  Vertical limits are expanded later
    with ``_expand_ylim_for_waterfall``.
    """
    if values is None or len(values) == 0:
        return None, None
    if len(values) == 2:
        pair = [float(values[0]), float(values[1])]
        return pair, list(pair)
    if len(values) == 4:
        return (
            [float(values[0]), float(values[1])],
            [float(values[2]), float(values[3])],
        )
    raise SystemExit(
        f"{name}: pass 2 values (shared by both plots) or 4 values "
        f"(Vmin Vmax Imin Imax). Got {len(values)}."
    )


def _expand_ylim_for_waterfall(
    ylim_single: Optional[Sequence[float]],
    n_curves: int,
    offset: float,
    y_scale: float = 1.0,
    y_min_first_si: Optional[float] = None,
) -> Optional[list[float]]:
    """
    Map a single-T y-window (in *scaled* plot units) onto the waterfall stack.

    Curve k is drawn at ``(y_SI + k * offset_SI) * y_scale``, so the top of
    the stack sits ``(n_curves - 1) * offset * y_scale`` above the single-T
    ymax (offset is SI; ylim is already scaled).

    The lower edge is taken from the user window as-is.  ``y_min_first_si`` is
    accepted for API compatibility / diagnostics but is **not** used to pull
    ymin downward (that previously opened a large empty band when the first
    plotted curve had a pathological or far-below-feature minimum).
    """
    if ylim_single is None:
        return None
    ymin, ymax = float(ylim_single[0]), float(ylim_single[1])
    if n_curves < 1:
        return [ymin, ymax]
    return [ymin, ymax + (n_curves - 1) * offset * y_scale]


def _apply_limits(ax: Axes, xlim, ylim) -> None:
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def _finish_figure(
    fig: Figure,
    ax: Axes,
    *,
    final: bool,
    output: Optional[str],
    xlim,
    ylim,
    no_show: bool,
) -> None:
    """
    --final True  → require xlim/ylim/output; save PDF; never show.
    --final False → interactive only; do not save PDF (testing mode).
    """
    _apply_limits(ax, xlim, ylim)

    if final:
        if output is None:
            raise SystemExit("--final requires -o/--output.")
        if xlim is None or ylim is None:
            raise SystemExit(
                "--final requires --xlim and --ylim "
                "(single-T window; y is expanded for waterfalls automatically)."
            )
        fig.savefig(output)
        print(f"Saved {output}")
        plt.close(fig)
        return

    # testing / interactive mode: never write the publication PDF
    if output is not None:
        print(
            f"Note: -o {output} ignored without --final "
            "(interactive testing mode)."
        )
    if not no_show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _report_limits(
    which: str,
    xlim,
    ylim,
    *,
    x_quantity: str,
    y_quantity: str,
    x_scale: float,
    y_scale: float,
    expanded: bool = False,
) -> None:
    """Print axis windows with explicit units (plot units after scaling)."""
    parts = []
    if xlim is not None:
        parts.append(
            f"xlim=[{_fmt_limit_with_unit(xlim[0], x_quantity, x_scale)}, "
            f"{_fmt_limit_with_unit(xlim[1], x_quantity, x_scale)}]"
        )
    if ylim is not None:
        tag = "ylim (waterfall)" if expanded else "ylim (single-T)"
        parts.append(
            f"{tag}=[{_fmt_limit_with_unit(ylim[0], y_quantity, y_scale)}, "
            f"{_fmt_limit_with_unit(ylim[1], y_quantity, y_scale)}]"
        )
    if parts:
        print(f"  [limits {which}] " + "  ".join(parts))
    # always remind of the SI base of the raw arrays
    print(
        f"  [units] raw data in SI: V→V, I→A, G→S, dV/dI→Ω; "
        f"plot scales x={x_scale:g}, y={y_scale:g}"
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Phase-corrected differential conductance from rack IV CSVs. "
            "Default: interactive testing. Use --final for publication PDF "
            "(requires --xlim, --ylim, -o)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "csv_files", nargs="*", default=[],
        help="Single-T measurement CSV path(s). Not used with --multi-t.",
    )
    p.add_argument(
        "--multi-t", metavar="CSV", default=None,
        help=(
            "Path to a multi-temperature IV CSV. Enables the waterfall "
            "(or --plot-single-T) pipeline on that file."
        ),
    )
    p.add_argument(
        "--plot-single-T", type=float, default=None, metavar="T_K",
        help=(
            "With --multi-t: plot only this temperature (K), closest setpoint. "
            "Colour is taken from the full data-set range. No offset."
        ),
    )
    p.add_argument(
        "--plot-T", type=float, nargs="+", default=None, metavar="T",
        help=(
            "With --multi-t: plot only these temperatures (K). Each value is "
            "matched to the closest setpoint. Colours still use the full "
            "data-set range. Example: --plot-T 2 3.5 10 25.5"
        ),
    )

    p.add_argument(
        "--R", "--R-sense", type=float, nargs="+", required=True, dest="R_sense",
        metavar="OHM",
        help="Sense resistor (Ohm). One value, or one per file (single-T mode).",
    )
    p.add_argument(
        "--n-points", type=int, nargs="+", required=True, metavar="N",
        help="Points per sweep direction. One value, or one per file.",
    )
    p.add_argument(
        "--bf", type=_parse_bool_token, nargs="+", default=[False], metavar="BOOL",
        help=(
            "Back-and-forth flag(s). Default: 0 (not BF) for every pipeline. "
            "One value for all files, or one value per file. "
            "Accepts 0/1, true/false, yes/no."
        ),
    )

    # plot window in temperature (filters curves; does not change colormap)
    p.add_argument(
        "--T-initial", type=float, default=None,
        help="Lowest T (K) to *plot* from a multi-T file (colour still uses full range).",
    )
    p.add_argument(
        "--T-final", type=float, default=None,
        help="Highest T (K) to *plot* from a multi-T file (colour still uses full range).",
    )
    # optional overrides for the segmentation grid when the filename lacks it
    p.add_argument(
        "--T-grid-initial", type=float, default=None,
        help="Full-grid start (K) for segmentation if not in the filename.",
    )
    p.add_argument(
        "--T-grid-final", type=float, default=None,
        help="Full-grid end (K) for segmentation if not in the filename.",
    )
    p.add_argument(
        "--T-step", type=float, default=None,
        help="T step (K) for the full segmentation grid if not in the filename.",
    )
    p.add_argument(
        "--offset", type=float, default=0.05,
        help=(
            "Vertical offset per temperature curve in SI units of the "
            "y-quantity (S for G, Ω for dV/dI). Scaled together with --y-scale."
        ),
    )

    p.add_argument("--quantity", choices=["G", "dVdI", "dV"], default="G",
                   help="Vertical axis quantity. Forced to dV when "
                        "--dI-T-range none (no usable dI).")
    p.add_argument(
        "--normalize", action="store_true",
        help="Plot G/Gn or (dV/dI)/Rn.  Rn from high-bias linear fit "
             "(|I| > --rn-criterion · max|I|).  Dimensionless y-axis.",
    )
    p.add_argument(
        "--rn-criterion", type=float, default=0.5, metavar="FRAC",
        help="High-bias window for Rn: |I| > FRAC·max|I| (default: 0.5).",
    )
    p.add_argument(
        "--dI-T-range", nargs="+", default=None,
        metavar="T_LO T_HI | none",
        help=(
            "dI reliability policy for multi-T files. "
            "Two floats T_LO T_HI: measured dI trusted inside the window; "
            "outside, MAD-cleaned average dI from the window is used "
            "(edge NaNs filled by linear extrapolation). "
            "Token 'none': no usable dI at any T — plot LIA dV only. "
            "Omitted: measured dI at every temperature."
        ),
    )
    p.add_argument(
        "--x-scale", type=float, nargs="+", default=[1.0],
        metavar="S",
        help=(
            "Multiply raw SI x-data before plotting. "
            "1 → V/A, 1e3 → mV/mA, 1e6 → µV/µA. "
            "One value for both plots, or two (V-plot, I-plot)."
        ),
    )
    p.add_argument(
        "--y-scale", type=float, nargs="+", default=[1.0],
        metavar="S",
        help=(
            "Multiply raw SI y-data before plotting. "
            "1 → S or Ω, 1e3 → mS or mΩ, 1e6 → µS or µΩ. "
            "One value for both plots, or two (V-plot, I-plot)."
        ),
    )
    p.add_argument(
        "--xlim", type=float, nargs="+", default=None, metavar="X",
        help=(
            "X-axis window for a *single temperature* in *scaled* units: "
            "2 values (shared) or 4 values (Vmin Vmax Imin Imax)."
        ),
    )
    p.add_argument(
        "--ylim", type=float, nargs="+", default=None, metavar="Y",
        help=(
            "Y-axis window for a *single temperature* (no offset) in *scaled* units: "
            "2 values (shared) or 4 values (V-plot, I-plot). "
            "Waterfalls expand ymax by (n_T-1)*--offset."
        ),
    )
    p.add_argument("--labels", nargs="+", default=None,
                   help="Legend labels (one per file; single-T mode).")
    p.add_argument("--use-full", action="store_true",
                   help="Plot both forward and backward branches when bf.")
    p.add_argument(
        "--plot-points-line", action="store_true",
        help=(
            "Draw markers connected by a line (same colour) instead of "
            "markers only. Applies to single-T, single-T-from-multi-T, "
            "and waterfall pipelines."
        ),
    )

    p.add_argument(
        "--final", action="store_true",
        help=(
            "Publication mode: skip interactive window, write PDF only. "
            "Requires --xlim, --ylim and -o/--output."
        ),
    )
    p.add_argument(
        "-o", "--output", default=None,
        help=(
            "Output path for the PDF/PNG. Used only with --final. "
            "For multi-T, this is the G-vs-V file; G-vs-I gets suffix _vs_I."
        ),
    )
    p.add_argument(
        "--no-show", action="store_true",
        help="Do not open an interactive window (testing mode only).",
    )
    return p


def _filter_by_T_window(
    datasets: list[IVData],
    T_lo: Optional[float],
    T_hi: Optional[float],
) -> list[IVData]:
    if T_lo is None and T_hi is None:
        return datasets
    out = []
    for d in datasets:
        T = _T_key(d)
        if T_lo is not None and T < T_lo - 1e-9:
            continue
        if T_hi is not None and T > T_hi + 1e-9:
            continue
        out.append(d)
    return out


def _filter_by_T_list(
    datasets: list[IVData],
    T_list: Sequence[float],
) -> list[IVData]:
    """
    Keep one curve per requested temperature (closest setpoint).

    Order follows the sorted unique setpoints that were matched, so the
    waterfall still stacks from cold to warm.
    """
    if not datasets:
        return []
    Ts = np.array([_T_key(d) for d in datasets])
    chosen_idx: list[int] = []
    for T_req in T_list:
        idx = int(np.argmin(np.abs(Ts - float(T_req))))
        if idx not in chosen_idx:
            chosen_idx.append(idx)
        print(
            f"  [plot-T] requested {float(T_req):g} K → closest setpoint "
            f"{Ts[idx]:g} K (index {idx}/{len(datasets)-1})"
        )
    # sort by temperature for a consistent waterfall
    chosen_idx.sort(key=lambda i: Ts[i])
    return [datasets[i] for i in chosen_idx]


def _pick_single_T(datasets: list[IVData], T_target: float) -> IVData:
    if not datasets:
        raise SystemExit("No temperature segments available.")
    Ts = np.array([_T_key(d) for d in datasets])
    idx = int(np.argmin(np.abs(Ts - T_target)))
    chosen = datasets[idx]
    print(
        f"  [single-T] requested {T_target:g} K → closest setpoint "
        f"{_T_key(chosen):g} K (index {idx}/{len(datasets)-1})"
    )
    return chosen


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)

    x_scale_V, x_scale_I = _scales_VI(args.x_scale, "--x-scale")
    y_scale_V, y_scale_I = _scales_VI(args.y_scale, "--y-scale")
    xlim_V, xlim_I = _limits_VI(args.xlim, "--xlim")
    ylim_V, ylim_I = _limits_VI(args.ylim, "--ylim")
    y_qty = args.quantity

    # ----- multi-T pipeline -----
    if args.multi_t is not None:
        if args.csv_files:
            raise SystemExit(
                "Do not pass positional CSV files together with --multi-t CSV; "
                "the multi-T file is the argument of --multi-t."
            )
        R = _expand_per_file(args.R_sense, 1, "--R")[0]
        n_pts = _expand_per_file(args.n_points, 1, "--n-points")[0]
        is_bf = _expand_per_file(args.bf, 1, "--bf")[0]

        all_datasets, T_full_min, T_full_max = load_multi_t_iv(
            args.multi_t,
            R_sense=R,
            n_points=n_pts,
            is_bf=is_bf,
            T_grid_initial=args.T_grid_initial,
            T_grid_final=args.T_grid_final,
            T_step=args.T_step,
            dI_T_range=getattr(args, "dI_T_range", None),
        )
        # If every segment is dV-only, force plotted quantity to dV
        if all_datasets and all(getattr(d, "dV_only", False) for d in all_datasets):
            if args.quantity in ("G", "dVdI"):
                print(
                    f"  [dI-T-range] overriding --quantity {args.quantity} → dV "
                    "(no usable dI)."
                )
                args.quantity = "dV"
                y_qty = "dV"
        if not all_datasets:
            raise SystemExit("No temperature segments extracted.")

        if args.plot_single_T is not None and args.plot_T is not None:
            raise SystemExit("Use only one of --plot-single-T and --plot-T.")

        # --- single temperature from multi-T file ---
        if args.plot_single_T is not None:
            d = _pick_single_T(all_datasets, args.plot_single_T)
            color = _color_for_T(_T_key(d), T_full_min, T_full_max)

            fig_v, ax_v = plot_G_vs_V(
                d, quantity=args.quantity, x_quantity="V",
                x_scale=x_scale_V, y_scale=y_scale_V,
                use_full=args.use_full, color=color,
                normalize=getattr(args, "normalize", False),
                plot_points_line=args.plot_points_line, show=False,
                title=rf"{args.quantity}$(V)$ at {_T_key(d):g} K",
            )
            _report_limits(
                "V", xlim_V, ylim_V,
                x_quantity="V", y_quantity=y_qty,
                x_scale=x_scale_V, y_scale=y_scale_V,
            )
            _finish_figure(
                fig_v, ax_v, final=args.final, output=args.output,
                xlim=xlim_V, ylim=ylim_V, no_show=args.no_show,
            )

            fig_i, ax_i = plot_G_vs_V(
                d, quantity=args.quantity, x_quantity="I",
                x_scale=x_scale_I, y_scale=y_scale_I,
                use_full=args.use_full, color=color,
                normalize=getattr(args, "normalize", False),
                plot_points_line=args.plot_points_line, show=False,
                title=rf"{args.quantity}$(I)$ at {_T_key(d):g} K",
            )
            out_i = None
            if args.output:
                root, ext = os.path.splitext(args.output)
                out_i = f"{root}_vs_I{ext or '.pdf'}"
            _report_limits(
                "I", xlim_I, ylim_I,
                x_quantity="I", y_quantity=y_qty,
                x_scale=x_scale_I, y_scale=y_scale_I,
            )
            _finish_figure(
                fig_i, ax_i, final=args.final, output=out_i,
                xlim=xlim_I, ylim=ylim_I, no_show=args.no_show,
            )
            return

        # --- waterfall (T list, T window, or full) ---
        if args.plot_T is not None:
            datasets = _filter_by_T_list(all_datasets, args.plot_T)
            if not datasets:
                raise SystemExit("No temperatures matched by --plot-T.")
        else:
            datasets = _filter_by_T_window(
                all_datasets, args.T_initial, args.T_final,
            )
            if not datasets:
                raise SystemExit(
                    "No temperatures left after --T-initial/--T-final filter."
                )
        if args.T_initial is not None or args.T_final is not None:
            print(
                f"  [plot window] showing {len(datasets)}/{len(all_datasets)} "
                f"curves in "
                f"[{args.T_initial if args.T_initial is not None else T_full_min:g}, "
                f"{args.T_final if args.T_final is not None else T_full_max:g}] K; "
                f"colours normalised to full range "
                f"[{T_full_min:g}, {T_full_max:g}] K"
            )

        n_T = len(datasets)
        title_v = r"$G(V)$" if args.quantity == "G" else r"$dV/dI(V)$"
        title_i = r"$G(I)$" if args.quantity == "G" else r"$dV/dI(I)$"

        fig_v, ax_v, y_min_V = plot_waterfall(
            datasets,
            quantity=args.quantity, x_quantity="V",
            offset=args.offset,
            x_scale=x_scale_V, y_scale=y_scale_V,
            use_full=args.use_full,
            normalize=getattr(args, "normalize", False),
            T_norm_min=T_full_min, T_norm_max=T_full_max,
            plot_points_line=args.plot_points_line,
            show=False,
            title=title_v,
        )
        ylim_V_plot = _expand_ylim_for_waterfall(
            ylim_V, n_T, args.offset, y_scale=y_scale_V,
            y_min_first_si=y_min_V,
        )
        if ylim_V is not None and ylim_V_plot is not None:
            print(
                f"  [limits] single-T ylim V "
                f"[{_fmt_limit_with_unit(ylim_V[0], y_qty, y_scale_V)}, "
                f"{_fmt_limit_with_unit(ylim_V[1], y_qty, y_scale_V)}] "
                f"→ waterfall "
                f"[{_fmt_limit_with_unit(ylim_V_plot[0], y_qty, y_scale_V)}, "
                f"{_fmt_limit_with_unit(ylim_V_plot[1], y_qty, y_scale_V)}] "
                f"({n_T} curves, offset={args.offset:g} SI "
                f"→ {args.offset * y_scale_V:g} plot units)"
            )
        _report_limits(
            "V", xlim_V, ylim_V_plot,
            x_quantity="V", y_quantity=y_qty,
            x_scale=x_scale_V, y_scale=y_scale_V, expanded=True,
        )
        _finish_figure(
            fig_v, ax_v, final=args.final, output=args.output,
            xlim=xlim_V, ylim=ylim_V_plot, no_show=args.no_show,
        )

        fig_i, ax_i, y_min_I = plot_waterfall(
            datasets,
            quantity=args.quantity, x_quantity="I",
            normalize=getattr(args, "normalize", False),
            offset=args.offset,
            x_scale=x_scale_I, y_scale=y_scale_I,
            use_full=args.use_full,
            T_norm_min=T_full_min, T_norm_max=T_full_max,
            plot_points_line=args.plot_points_line,
            show=False,
            title=title_i,
        )
        ylim_I_plot = _expand_ylim_for_waterfall(
            ylim_I, n_T, args.offset, y_scale=y_scale_I,
            y_min_first_si=y_min_I,
        )
        out_i = None
        if args.output:
            root, ext = os.path.splitext(args.output)
            out_i = f"{root}_vs_I{ext or '.pdf'}"
        if ylim_I is not None and ylim_I_plot is not None and ylim_I != ylim_V:
            print(
                f"  [limits] single-T ylim I "
                f"[{_fmt_limit_with_unit(ylim_I[0], y_qty, y_scale_I)}, "
                f"{_fmt_limit_with_unit(ylim_I[1], y_qty, y_scale_I)}] "
                f"→ waterfall "
                f"[{_fmt_limit_with_unit(ylim_I_plot[0], y_qty, y_scale_I)}, "
                f"{_fmt_limit_with_unit(ylim_I_plot[1], y_qty, y_scale_I)}] "
                f"({n_T} curves, offset={args.offset:g} SI "
                f"→ {args.offset * y_scale_I:g} plot units)"
            )
        _report_limits(
            "I", xlim_I, ylim_I_plot,
            x_quantity="I", y_quantity=y_qty,
            x_scale=x_scale_I, y_scale=y_scale_I, expanded=True,
        )
        _finish_figure(
            fig_i, ax_i, final=args.final, output=out_i,
            xlim=xlim_I, ylim=ylim_I_plot, no_show=args.no_show,
        )
        return

    # ----- single-T / multi-file overlay (vs V) -----
    if not args.csv_files:
        raise SystemExit(
            "Pass one or more single-T CSV files, or use --multi-t FILE."
        )
    if args.plot_single_T is not None:
        raise SystemExit("--plot-single-T requires --multi-t FILE.")

    n = len(args.csv_files)
    labels = args.labels
    if labels is not None and len(labels) != n:
        raise SystemExit("--labels must have one entry per csv file.")

    R_list = _expand_per_file(args.R_sense, n, "--R")
    npts_list = _expand_per_file(args.n_points, n, "--n-points")
    bf_list = _expand_per_file(args.bf, n, "--bf")

    datasets = []
    for i, path in enumerate(args.csv_files):
        lab = labels[i] if labels else None
        d = load_iv(
            path,
            R_sense=R_list[i],
            n_points=npts_list[i],
            is_bf=bf_list[i],
            label=lab,
            rn_criterion=getattr(args, "rn_criterion", 0.5),
        )
        datasets.append(d)
        rn_msg = (f", Rn={d.Rn_Ohm:.4g} Ohm" if d.Rn_Ohm is not None else "")
        print(
            f"Loaded {path}: n={d.n_points}, is_bf={d.is_bf}, "
            f"R_sense={d.R_sense:g} Ohm, "
            f"V range [{d.V.min():.4g}, {d.V.max():.4g}] V{rn_msg}"
        )

    fig, ax = plot_G_vs_V(
        datasets,
        quantity=args.quantity,
        x_quantity="V",
        x_scale=x_scale_V,
        y_scale=y_scale_V,
        use_full=args.use_full,
        normalize=getattr(args, "normalize", False),
        plot_points_line=args.plot_points_line,
        show=False,
    )
    _report_limits(
        "V", xlim_V, ylim_V,
        x_quantity="V", y_quantity=y_qty,
        x_scale=x_scale_V, y_scale=y_scale_V,
    )
    _finish_figure(
        fig, ax,
        final=args.final, output=args.output,
        xlim=xlim_V, ylim=ylim_V, no_show=args.no_show,
    )


if __name__ == "__main__":
    main()
