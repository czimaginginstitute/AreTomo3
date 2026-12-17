#!/usr/bin/env python
"""
metric_histogram.py

Plot a histogram of one metric (column) from an AreTomo3 TiltSeries_Metrics.csv
and save it as a PNG.

The metric name is matched leniently: exact name, then case-insensitive, then
the base name with the "(unit)" suffix and underscores ignored. For example,
"ctf_res", "CTF_Res" and "CTF_Res(A)" all select "CTF_Res(A)".

Examples:
    python metric_histogram.py --csv /path/TiltSeries_Metrics.csv --list
    python metric_histogram.py --csv /path/TiltSeries_Metrics.csv \
        --metric "Thickness(Pix)" -o thickness_hist.png
    python metric_histogram.py --csv /path/run_dir --metric defocus
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_NAME = "TiltSeries_Metrics.csv"

# Colors: one series -> single blue; text uses neutral inks.
BAR_COLOR = "#257de0"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"

N_YTICKS = 5  # y-axis ticks, including 0


def parse_args():
    p = argparse.ArgumentParser(
        description="Plot a histogram of one metric in an AreTomo3 "
                    "TiltSeries_Metrics.csv and save it as a PNG.")
    p.add_argument("--csv", required=True,
                   help="Path to TiltSeries_Metrics.csv, or a directory "
                        "containing it")
    p.add_argument("--metric",
                   help="Metric (column) name, e.g. 'Thickness(Pix)', "
                        "'defocus', 'ctf_res'")
    p.add_argument("-o", "--output", default=None,
                   help="Output PNG (default: <metric>_hist.png next to "
                        "the CSV)")
    p.add_argument("--bins", default="auto",
                   help="Number of bins, or a numpy bin rule such as "
                        "'auto', 'fd', 'sturges' (default: auto)")
    p.add_argument("--list", action="store_true",
                   help="List available numeric metrics and exit")
    args = p.parse_args()
    if not args.list and not args.metric:
        p.error("--metric is required unless --list is given")
    return args


def resolve_csv(path):
    if os.path.isdir(path):
        path = os.path.join(path, CSV_NAME)
    if not os.path.isfile(path):
        sys.exit(f"Error: CSV not found: {path}")
    return path


def read_metrics(csv_path):
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def numeric_columns(df):
    cols = []
    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().any():
            cols.append(c)
    return cols


def _base(name):
    """Lower-case name without '(unit)' suffix, underscores or spaces."""
    name = re.sub(r"\(.*?\)", "", name)
    return re.sub(r"[_\s]", "", name).lower()


def find_metric(name, columns):
    name = name.strip()
    if name in columns:
        return name
    for matcher in (lambda c: c.lower() == name.lower(),
                    lambda c: _base(c) == _base(name)):
        hits = [c for c in columns if matcher(c)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            sys.exit(f"Error: metric '{name}' is ambiguous: {hits}")
    sys.exit(f"Error: metric '{name}' not found. Available metrics:\n  "
             + "\n  ".join(columns))


def parse_bins(bins):
    try:
        return int(bins)
    except ValueError:
        return bins


def default_output(csv_path, metric):
    safe = re.sub(r"[^A-Za-z0-9]+", "_", metric).strip("_")
    return os.path.join(os.path.dirname(os.path.abspath(csv_path)),
                        f"{safe}_hist.png")


def nice_step(raw):
    """Smallest 'round' integer step >= raw (1, 1.2, 1.5, 2, 2.5, 3, 4, 5,
    6, 8 times a power of ten)."""
    raw = max(raw, 1)
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        step = m * mag
        if step >= raw and step == int(step):
            return int(step)
    return int(10 * mag)


def plot_histogram(values, metric, csv_path, bins, out_path):
    n = values.size
    mean, median = values.mean(), np.median(values)
    std = values.std(ddof=1) if n > 1 else 0.0

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts, _, _ = ax.hist(values, bins=bins, color=BAR_COLOR, edgecolor="white",
            linewidth=1.5, zorder=2)

    label_size = 2 * plt.rcParams["font.size"]
    ax.set_xlabel(metric, color=INK_PRIMARY, fontsize=label_size)
    ax.set_ylabel("Count (tilt series)", color=INK_PRIMARY,
                  fontsize=label_size)
    step = nice_step(counts.max() / (N_YTICKS - 1))
    ax.set_yticks(step * np.arange(N_YTICKS))
    ax.set_ylim(0, step * (N_YTICKS - 1))
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
    ax.tick_params(colors=INK_PRIMARY, labelsize=label_size)

    rows = [("N", f"{n}"), ("mean", f"{mean:.4g}"), ("std", f"{std:.4g}"),
            ("median", f"{median:.4g}"), ("min", f"{values.min():.4g}"),
            ("max", f"{values.max():.4g}")]
    width = max(len(v) for _, v in rows)
    stats = "\n".join(f"{k:<7}{v:>{width}}" for k, v in rows)
    ax.text(0.98, 0.97, stats, transform=ax.transAxes, ha="right", va="top",
            multialignment="left",
            family="monospace", fontsize=8 * 1.25, color=INK_PRIMARY,
            bbox=dict(boxstyle="round", facecolor="white",
                      edgecolor=AXIS_COLOR, alpha=0.9), zorder=4)

    fig.text(0.01, 0.01, os.path.abspath(csv_path), fontsize=6,
             color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    csv_path = resolve_csv(args.csv)
    df = read_metrics(csv_path)
    columns = numeric_columns(df)

    if args.list:
        print("\n".join(columns))
        return

    metric = find_metric(args.metric, columns)
    values = pd.to_numeric(df[metric], errors="coerce").dropna().to_numpy()
    if values.size == 0:
        sys.exit(f"Error: no numeric values in '{metric}'")

    out_path = args.output or default_output(csv_path, metric)
    plot_histogram(values, metric, csv_path, parse_bins(args.bins), out_path)
    print(f"Saved histogram of '{metric}' (N = {values.size}) to {out_path}")


if __name__ == "__main__":
    main()
