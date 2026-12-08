"""
twisted_jj_plots.py

Summary plots / analysis for twisted cuprate Josephson junctions.

Input: one CSV with (at least) the columns
    "theta (deg)", "Rn (Ohm)", "T_for_Rn (K)", "T (K)", "IcRn (mV)",
    "Area (um2)", "Jc (kA/cm2)", "Tm (K)", "delta_Tm (K)", "k (uA/K)",
    "delta_k (uA/K)", "Tc_0.01Rn (K)", "Tc_dRdT (K)", "Sample"

Design (same philosophy as plot_csv_data.py):
    analyze_* : pure numerics, return dicts, no matplotlib.
    plot_*    : drawing only.

Usage examples
--------------
    python twisted_jj_plots.py data.csv icrn --temps 2
    python twisted_jj_plots.py data.csv icrn --temps 2 15 25 30 --cos-fit
    python twisted_jj_plots.py data.csv icrn --temps all
    python twisted_jj_plots.py data.csv jc --temps 2 15 --cos-fit --units A
    python twisted_jj_plots.py data.csv Tm
    python twisted_jj_plots.py data.csv k
    python twisted_jj_plots.py data.csv all --temps 2 10        # every plot
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Column names (exactly as in the CSV)
# ------------------------------------------------------------------
C_THETA = "theta (deg)"
C_T = "T (K)"
C_ICRN = "IcRn (mV)"
C_JC = "Jc (kA/cm2)"
C_TM, C_DTM = "Tm (K)", "delta_Tm (K)"
C_K, C_DK = "k (uA/K)", "delta_k (uA/K)"
C_SAMPLE = "Sample"

T_TOL_DEFAULT = 0.25      # K, tolerance for matching requested temperatures
THETA0_TOL_DEFAULT = 1.0  # deg, |theta| below this counts as a "0 deg" junction


# ==================================================================
# Style
# ==================================================================
def set_paper_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "axes.linewidth": 0.8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "legend.frameon": False, "legend.fontsize": 7,
        "savefig.bbox": "tight",
    })


# ==================================================================
# Loading / selection
# ==================================================================
def load_data(path):
    """Read the CSV, strip header whitespace, coerce numeric columns."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if c != C_SAMPLE:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def available_temperatures(df, decimals=2):
    return np.unique(np.round(df[C_T].dropna().to_numpy(float), decimals))


def select_temperature(df, T, tol=T_TOL_DEFAULT):
    return df[np.abs(df[C_T] - float(T)) <= tol]


def parse_temps(raw, df):
    """--temps tokens -> ('all', sorted array) or ('some', list of floats)."""
    if raw is None:
        raise ValueError("--temps is required (e.g. --temps 2, --temps 2 15 25, --temps all).")
    if len(raw) == 1 and raw[0].lower() == "all":
        return "all", list(available_temperatures(df))
    return "some", [float(t) for t in raw]


# ==================================================================
# Analysis: cos(2 theta) theory
# ==================================================================
def analyze_cos2theta(sub, ycol, theta0_tol=THETA0_TOL_DEFAULT):
    """Expected  y(theta) = y0 * |cos(2 theta)|  for one temperature.

    * 0 deg junction(s) present:  y0 = their values.  One junction -> a
      single curve; several -> band [min, max].
    * no 0 deg data: least-squares fit of y0 to the twisted data
      (y0 = sum(y c)/sum(c^2), c = |cos 2 theta|); y0 is the predicted
      value at 0 deg, with a 1-sigma error when n >= 2.

    Returns dict: mode ('zero'|'fit'|None), y0_min, y0_max, y0 (central),
    y0_err, n0, r2 (fit mode only).
    """
    sub = sub.dropna(subset=[C_THETA, ycol])
    th = sub[C_THETA].to_numpy(float)
    y = sub[ycol].to_numpy(float)
    out = dict(mode=None, y0=np.nan, y0_min=np.nan, y0_max=np.nan,
               y0_err=np.nan, n0=0, r2=np.nan)
    if len(th) == 0:
        return out

    zero = np.abs(th) <= theta0_tol
    if np.any(zero):
        y0v = y[zero]
        out.update(mode="zero", n0=int(zero.sum()), y0=float(np.mean(y0v)),
                   y0_min=float(y0v.min()), y0_max=float(y0v.max()))
        return out

    c = np.abs(np.cos(np.deg2rad(2.0 * th)))
    den = float(np.sum(c ** 2))
    if den < 1e-12:       # all points at 45 deg: nothing to fit
        return out
    y0 = float(np.sum(y * c) / den)
    res = y - y0 * c
    n = len(th)
    err = float(np.sqrt(np.sum(res ** 2) / (n - 1) / den)) if n > 1 else np.nan
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / ss_tot if (n > 1 and ss_tot > 0) else np.nan
    out.update(mode="fit", y0=y0, y0_min=y0, y0_max=y0, y0_err=err, n0=0, r2=r2)
    return out


# ==================================================================
# Plotting
# ==================================================================
def _theta_grid(sub_all):
    th_max = max(45.0, float(np.nanmax(sub_all[C_THETA])) if len(sub_all) else 45.0)
    return np.linspace(0.0, th_max, 400)


def plot_vs_theta(df, temps, mode, ycol, ylabel, scale=1.0, cos_fit=False,
                  tol=T_TOL_DEFAULT, theta0_tol=THETA0_TOL_DEFAULT,
                  ax=None, figsize=(8.6, 6.5), label_prefix=""):
    """Scatter y vs theta for each temperature (+ optional cos(2theta) theory).

    mode 'all' disables the theory overlay by design.
    Returns (ax, fit_results {T: dict}).
    """
    if cos_fit and mode == "all":
        raise ValueError("--cos-fit is not allowed when plotting all temperatures; "
                         "give one or a few temperatures with --temps.")
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(figsize[0] / 2.54, figsize[1] / 2.54),
                               constrained_layout=True)
    colors = plt.get_cmap("viridis" if mode == "all" else "tab10")
    n = len(temps)
    fits = {}
    for i, T in enumerate(temps):
        sub = select_temperature(df, T, tol).dropna(subset=[C_THETA, ycol])
        if sub.empty:
            print(f"  [warn] no data at T = {T:g} K (tol {tol:g} K)")
            continue
        col = colors(i / max(n - 1, 1)) if mode == "all" else colors(i % 10)
        ax.plot(sub[C_THETA], sub[ycol] * scale, "o", color=col,
                label=f"{T:g} K")
        if not cos_fit:
            continue
        res = analyze_cos2theta(sub, ycol, theta0_tol)
        fits[T] = res
        if res["mode"] is None:
            print(f"  [warn] T = {T:g} K: cannot build cos(2theta) prediction")
            continue
        tg = _theta_grid(sub)
        cc = np.abs(np.cos(np.deg2rad(2.0 * tg)))
        if res["mode"] == "zero" and res["y0_max"] > res["y0_min"]:
            ax.fill_between(tg, res["y0_min"] * cc * scale,
                            res["y0_max"] * cc * scale, color=col, alpha=0.2,
                            lw=0)
            ax.plot(tg, res["y0"] * cc * scale, "-", color=col, lw=0.8,
                    marker="none")
            print(f"  T = {T:g} K: {res['n0']} junctions at 0 deg, "
                  f"y0 in [{res['y0_min'] * scale:.4g}, {res['y0_max'] * scale:.4g}]")
        else:
            ax.plot(tg, res["y0"] * cc * scale, "-", color=col, marker="none")
            if res["mode"] == "fit":
                e = res["y0_err"] * scale
                es = f" +/- {e:.2g}" if np.isfinite(e) else ""
                print(f"  T = {T:g} K: no 0 deg data; fit predicts "
                      f"y(0 deg) = {res['y0'] * scale:.4g}{es}  (R^2 = {res['r2']:.3f})")
            else:
                print(f"  T = {T:g} K: y(0 deg) = {res['y0'] * scale:.4g} (measured)")
    ax.set_xlabel(r"Twist angle $\theta$ (deg)")
    ax.set_ylabel(ylabel)
    ax.legend(title="Temperature", loc="best")
    return ax, fits


def plot_err_vs_theta(df, ycol, ecol, ylabel, ax=None, figsize=(8.6, 6.5),
                      color="k"):
    """y vs theta with error bars. Tm and k are per-junction quantities, so
    repeated rows (one per temperature) are collapsed to one point."""
    sub = df.dropna(subset=[C_THETA, ycol])
    sub = sub.drop_duplicates(subset=[C_SAMPLE, C_THETA, ycol, ecol])
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(figsize[0] / 2.54, figsize[1] / 2.54),
                               constrained_layout=True)
    yerr = sub[ecol].to_numpy(float)
    yerr = np.where(np.isfinite(yerr), yerr, 0.0)
    ax.errorbar(sub[C_THETA], sub[ycol], yerr=yerr, fmt="o", color=color,
                capsize=2, elinewidth=0.8)
    ax.set_xlabel(r"Twist angle $\theta$ (deg)")
    ax.set_ylabel(ylabel)
    return ax


# ==================================================================
# CLI
# ==================================================================
def _suffix(mode, temps):
    return "allT" if mode == "all" else "T" + "_".join(f"{t:g}" for t in temps) + "K"


def run(args):
    set_paper_style()
    df = load_data(args.csv)
    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)
    kinds = ["icrn", "jc", "Tm", "k"] if args.plot == "all" else [args.plot]

    for kind in kinds:
        if kind in ("icrn", "jc"):
            mode, temps = parse_temps(args.temps, df)
            if kind == "icrn":
                ycol, scale, ylabel = C_ICRN, 1.0, r"$I_cR_n$ (mV)"
            else:
                ycol = C_JC
                if args.units == "A":
                    scale, ylabel = 1e3, r"$J_c$ (A/cm$^2$)"
                else:
                    scale, ylabel = 1.0, r"$J_c$ (kA/cm$^2$)"
            print(f"[{kind}] temperatures: {'all' if mode == 'all' else temps}")
            ax, _ = plot_vs_theta(df, temps, mode, ycol, ylabel, scale=scale,
                                  cos_fit=args.cos_fit, tol=args.T_tol,
                                  theta0_tol=args.theta0_tol,
                                  figsize=tuple(args.figsize))
            name = f"{kind}_vs_theta_{_suffix(mode, temps)}" \
                   + ("_cosfit" if args.cos_fit else "") \
                   + ("_A" if (kind == "jc" and args.units == "A") else "") + ".pdf"
        elif kind == "Tm":
            ax = plot_err_vs_theta(df, C_TM, C_DTM, r"$T_m$ (K)",
                                   figsize=tuple(args.figsize))
            name = "Tm_vs_theta.pdf"
        else:
            ax = plot_err_vs_theta(df, C_K, C_DK, r"$k$ ($\mu$A/K)",
                                   figsize=tuple(args.figsize))
            name = "k_vs_theta.pdf"
        path = os.path.join(out_dir, name)
        ax.figure.savefig(path, dpi=300)
        plt.close(ax.figure)
        print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser(description="Twisted cuprate JJ summary plots.")
    p.add_argument("csv", help="Results CSV file")
    p.add_argument("plot", choices=["icrn", "jc", "Tm", "k", "all"],
                   help="Which plot to make ('all' = every plot)")
    p.add_argument("--temps", nargs="+", default=None, metavar="T",
                   help="icrn/jc: one temperature (--temps 2), several "
                        "(--temps 2 15 25 30) or 'all'.")
    p.add_argument("--cos-fit", action="store_true",
                   help="Overlay IcRn(0)*|cos(2theta)| theory (icrn/jc). "
                        "0 deg data -> curve or min/max band; otherwise a fit "
                        "to the twisted data (predicted 0 deg value printed). "
                        "Not allowed with --temps all.")
    p.add_argument("--units", choices=["kA", "A"], default="kA",
                   help="Jc units: kA/cm2 (default) or A/cm2 (converted here).")
    p.add_argument("--T-tol", type=float, default=T_TOL_DEFAULT, metavar="K",
                   help=f"Temperature matching tolerance (default {T_TOL_DEFAULT}).")
    p.add_argument("--theta0-tol", type=float, default=THETA0_TOL_DEFAULT,
                   metavar="DEG",
                   help=f"|theta| below this counts as 0 deg (default {THETA0_TOL_DEFAULT}).")
    p.add_argument("--figsize", nargs=2, type=float, default=(8.6, 6.5),
                   metavar=("W_CM", "H_CM"))
    p.add_argument("--outdir", default=".", help="Output folder (default: .)")
    run(p.parse_args())


if __name__ == "__main__":
    main()