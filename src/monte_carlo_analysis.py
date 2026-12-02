"""
Monte Carlo tolerance analysis of an op-amp MFB band-pass filter (LTspice).
Pure-ASCII source: safe to save in any Windows encoding.
"""
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import seaborn as sns

# ============================== CONFIG ==============================
ROOT = Path(__file__).resolve().parent.parent
LTSPICE_EXECUTABLE = os.environ.get(
    "LTSPICE_EXE",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\ADI\LTspice\LTspice.exe"))
SCHEMATIC_FILE = str(ROOT / "spice" / "active_band_pass_filter.asc")
RUN_SIMULATION     = True    # False = reuse the existing .log (fast plot tweaking)

N_RUNS    = 2500             # must match .step param run 1 N_RUNS 1
FC_NOM    = 996.65           # Hz   (theoretical centre frequency)
GAIN_NOM  = 2.55             # V/V  (theoretical midband gain)
FC_TOL    = 0.05             # +/-5 % spec on fc
GAIN_TOL  = 0.07             # +/-7 % spec on gain
TOL_LABEL = "5% uniform component tolerance"

OUT_DIR = str(ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PNG = os.path.join(OUT_DIR, "monte_carlo_report.png")
OUT_PDF = os.path.join(OUT_DIR, "monte_carlo_report.pdf")
OUT_CSV = os.path.join(OUT_DIR, "monte_carlo_results.csv")
# ====================================================================

COL_FC, COL_GAIN, COL_BW = "Center_Frequency_Hz", "Passband_Gain_V_V", "Bandwidth_Hz"


# ------------------------- LTspice execution -------------------------
def run_ltspice(exe, asc):
    log = os.path.splitext(asc)[0] + ".log"
    if not RUN_SIMULATION:
        if not os.path.exists(log):
            raise FileNotFoundError(f"No existing log to reuse: {log}")
        print(f"[*] Reusing existing log: {log}")
        return log
    if not os.path.exists(exe):
        raise FileNotFoundError(f"LTspice not found: {exe}")
    if not os.path.exists(asc):
        raise FileNotFoundError(f"Schematic not found: {asc}")
    if os.path.exists(log):
        os.remove(log)
    print(f"[*] Running LTspice ({N_RUNS} runs)...")
    subprocess.run([exe, "-b", asc], check=False, timeout=3600)
    if not os.path.exists(log):
        raise FileNotFoundError(f"LTspice did not produce a log: {log}")
    print(f"[+] Log written: {log}")
    return log


# ----------------------------- Log parsing ----------------------------
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
DB_RE = re.compile(rf"\(\s*({NUM})\s*dB")      # "(60.003dB,0deg)" format
NUM_RE = re.compile(NUM)


def read_log_text(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]:
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_value(text):
    """Accepts plain numbers and LTspice's complex '(xx dB, yy deg)' format."""
    m = DB_RE.search(text)
    if m:
        return 10.0 ** (float(m.group(1)) / 20.0)
    m = NUM_RE.search(text)
    return float(m.group(0)) if m else None


def get_column(text, name):
    block = re.search(
        rf"^[ \t]*Measurement:[ \t]+{re.escape(name)}[ \t]*$([\s\S]*?)(?=^[ \t]*Measurement:|\Z)",
        text, re.IGNORECASE | re.MULTILINE)
    if not block:
        found = re.findall(r"^[ \t]*Measurement:[ \t]+(\S+)", text,
                           re.IGNORECASE | re.MULTILINE)
        raise KeyError(f"Measurement '{name}' not found. "
                       f"Measurements present in the log: {found if found else 'NONE'}. "
                       f"If NONE, the simulation itself failed - open the .log and read the errors.")
    data = {}
    for line in block.group(1).splitlines():
        m = re.match(r"^\s*(\d+)\s+(.*)$", line)
        if m:
            val = parse_value(m.group(2))
            if val is not None:
                data[int(m.group(1))] = val
    if not data:
        preview = "\n".join(block.group(1).strip().splitlines()[:6])
        raise ValueError(f"No numeric rows for '{name}'. Log block starts:\n{preview}")
    return pd.Series(data, name=name)


def parse_log(log_path):
    print("[*] Parsing log...")
    text = read_log_text(log_path)
    raw = pd.concat({"gain": get_column(text, "MaxGain"),
                     "f_low": get_column(text, "f_low"),
                     "f_high": get_column(text, "f_high")}, axis=1)
    n_before = len(raw)
    raw = raw.dropna()
    raw = raw[(raw["f_low"] > 0) & (raw["f_high"] > raw["f_low"])]   # sanity filter

    df = pd.DataFrame({
        "Iteration": raw.index,
        COL_FC: np.sqrt(raw["f_low"] * raw["f_high"]),     # geometric mean = centre freq
        COL_GAIN: raw["gain"],
        COL_BW: raw["f_high"] - raw["f_low"],
    }).reset_index(drop=True)
    df["Q"] = df[COL_FC] / df[COL_BW]

    if df.empty:
        raise ValueError("No valid Monte Carlo iterations were parsed.")
    print(f"[+] {len(df)} valid iterations ({n_before - len(df)} discarded).")
    return df


# ------------------------------ Analysis ------------------------------
def cpk(series, lsl, usl):
    mu, sd = series.mean(), series.std()
    return min(usl - mu, mu - lsl) / (3.0 * sd) if sd > 0 else float("inf")


def analyze(df):
    fc_lo, fc_hi = FC_NOM * (1 - FC_TOL), FC_NOM * (1 + FC_TOL)
    g_lo, g_hi = GAIN_NOM * (1 - GAIN_TOL), GAIN_NOM * (1 + GAIN_TOL)

    df["Passed"] = df[COL_FC].between(fc_lo, fc_hi) & df[COL_GAIN].between(g_lo, g_hi)
    n_total = max(N_RUNS, len(df))                 # unparsed runs count as failures
    n_pass = int(df["Passed"].sum())
    yield_rate = 100.0 * n_pass / n_total

    cols = [COL_FC, COL_GAIN, COL_BW, "Q"]
    stats = df[cols].describe().T[["mean", "std", "min", "max"]]
    stats["variance"] = df[cols].var()
    stats["3_sigma"] = 3.0 * stats["std"]

    print("\n" + "=" * 72)
    print("                 STATISTICAL TOLERANCE ANALYSIS")
    print("=" * 72)
    print(stats.round(4).to_string())
    print("-" * 72)
    print(f"Yield (fc +/-{FC_TOL*100:g}%, gain +/-{GAIN_TOL*100:g}%): "
          f"{yield_rate:.2f}%  ({n_pass}/{n_total})")
    print("=" * 72 + "\n")

    df.drop(columns="Passed").to_csv(OUT_CSV, index=False)
    info = dict(n_pass=n_pass, n_total=n_total, yield_rate=yield_rate,
                cpk_fc=cpk(df[COL_FC], fc_lo, fc_hi),
                cpk_gain=cpk(df[COL_GAIN], g_lo, g_hi),
                fc_lo=fc_lo, fc_hi=fc_hi, g_lo=g_lo, g_hi=g_hi)
    return df, info


# ------------------------------- Plotting -------------------------------
def hist_panel(ax, s, color, title, xlabel, nominal=None, lo=None, hi=None, unit="", dec=1):
    mu, sd = s.mean(), s.std()
    sns.histplot(s, bins=40, stat="density", color=color, alpha=0.35,
                 edgecolor="white", linewidth=0.4, ax=ax)
    sns.kdeplot(s, color=color, linewidth=2, ax=ax)
    if lo is not None:
        ax.axvspan(lo, hi, color="#2ca02c", alpha=0.10, label="Spec window")
    if nominal is not None:
        ax.axvline(nominal, color="#d62728", ls="--", lw=1.6,
                   label=f"Nominal {nominal:.{dec}f}{unit}")
    ax.axvline(mu, color="black", lw=1.4, label=f"Mean {mu:.{dec}f}{unit}")
    for k in (-3, 3):
        ax.axvline(mu + k * sd, color="gray", ls=":", lw=1.2,
                   label=r"$\pm 3\sigma$" if k == 3 else None)
    ax.set_title(rf"{title}" + "\n" + rf"$\sigma$ = {sd:.{dec + 1}f}{unit}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=8, frameon=True, framealpha=0.9, loc="upper right")
    sns.despine(ax=ax)


def plot_report(df, info):
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"grid.alpha": 0.5, "grid.linestyle": ":", "axes.edgecolor": "#444444"})

    fig = plt.figure(figsize=(17, 10.5))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.05], hspace=0.38, wspace=0.28)

    # --- top row: histograms
    hist_panel(fig.add_subplot(gs[0, 0]), df[COL_FC], "#1f77b4",
               r"Center Frequency ($f_c$)", "Frequency (Hz)",
               FC_NOM, info["fc_lo"], info["fc_hi"], " Hz", 1)
    hist_panel(fig.add_subplot(gs[0, 1]), df[COL_GAIN], "#d95f02",
               r"Midband Gain ($|A_0|$)", "Gain (V/V)",
               GAIN_NOM, info["g_lo"], info["g_hi"], "", 3)
    hist_panel(fig.add_subplot(gs[0, 2]), df[COL_BW], "#2a9d8f",
               r"Bandwidth ($f_H - f_L$)", "Bandwidth (Hz)",
               None, None, None, " Hz", 1)

    # --- bottom left: pass/fail scatter
    ax = fig.add_subplot(gs[1, :2])
    ok = df["Passed"]
    ax.scatter(df.loc[~ok, COL_FC], df.loc[~ok, COL_GAIN], s=18, color="#d62728",
               alpha=0.65, edgecolor="none", label=f"Fail ({(~ok).sum()})")
    ax.scatter(df.loc[ok, COL_FC], df.loc[ok, COL_GAIN], s=18, color="#2ca02c",
               alpha=0.65, edgecolor="none", label=f"Pass ({ok.sum()})")
    ax.add_patch(Rectangle((info["fc_lo"], info["g_lo"]),
                           info["fc_hi"] - info["fc_lo"], info["g_hi"] - info["g_lo"],
                           fill=False, ls="--", ec="black", lw=1.3, label="Spec window"))
    ax.plot(FC_NOM, GAIN_NOM, marker="*", ms=16, color="gold", mec="black",
            ls="none", label="Nominal")
    ax.set_xlabel("Center frequency (Hz)")
    ax.set_ylabel("Midband gain (V/V)")
    ax.set_title("Gain vs. Center Frequency (each dot = one Monte Carlo run)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=True, framealpha=0.9, loc="best")
    sns.despine(ax=ax)

    # --- bottom right: statistics table
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [("fc (Hz)", df[COL_FC], 1), ("Gain (V/V)", df[COL_GAIN], 3),
            ("BW (Hz)", df[COL_BW], 1), ("Q", df["Q"], 3)]
    cells = [[name, f"{s.mean():.{d}f}", f"{s.std():.{d}f}",
              f"{s.min():.{d}f}", f"{s.max():.{d}f}"] for name, s, d in rows]
    tbl = ax.table(cellText=cells, colLabels=["Metric", "Mean", "Std", "Min", "Max"],
                   colWidths=[0.28, 0.18, 0.18, 0.18, 0.18], cellLoc="center",
                   bbox=[0, 0.50, 1, 0.48])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#34495e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f4f6f7" if r % 2 else "white")

    y = info["yield_rate"]
    ycol = "#2ca02c" if y >= 95 else ("#e08e0b" if y >= 80 else "#d62728")
    ax.text(0.0, 0.40, f"Yield: {y:.1f} %", fontsize=18, fontweight="bold",
            color=ycol, transform=ax.transAxes)
    ax.text(0.0, 0.33, f"{info['n_pass']} of {info['n_total']} runs within spec",
            fontsize=10, color="#444444", transform=ax.transAxes)
    detail = (f"Spec: fc = {FC_NOM:g} Hz +/-{FC_TOL*100:g}%\n"
              f"      gain = {GAIN_NOM:g} V/V +/-{GAIN_TOL*100:g}%\n"
              f"Cpk (fc):   {info['cpk_fc']:.2f}\n"
              f"Cpk (gain): {info['cpk_gain']:.2f}")
    ax.text(0.0, 0.02, detail, fontsize=9.5, family="monospace", va="bottom",
            transform=ax.transAxes)

    fig.suptitle(f"Monte Carlo Tolerance Analysis - Op-Amp MFB Band-Pass Filter "
                 f"({info['n_total']} runs, {TOL_LABEL})",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"[+] Saved: {OUT_PNG}\n[+] Saved: {OUT_PDF}\n[+] Saved: {OUT_CSV}")
    plt.show()


# --------------------------------- Main ---------------------------------
def main():
    try:
        log = run_ltspice(LTSPICE_EXECUTABLE, SCHEMATIC_FILE)
        df = parse_log(log)
        df, info = analyze(df)
        plot_report(df, info)
        print("[+] Done.")
    except Exception as err:
        print(f"\n[ERROR] {err}")


if __name__ == "__main__":
    main()