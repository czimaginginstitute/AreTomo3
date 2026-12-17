#!/usr/bin/env python
"""
tomo_thickness_report.py

Generate a PDF QC report of AreTomo3 tomograms: for each tilt series listed in
TiltSeries_Metrics.csv, load the matching <name>_Vol.mrc volume, project a
central xz slab (min of 40 slices or 20 nm along y), draw a central box whose z
extent equals the AreTomo3-estimated sample thickness, and list key metrics.

Example:
    python tomo_thickness_report.py --csv /path/TiltSeries_Metrics.csv \
        --vol-dir /path/to/volumes -o report.pdf
"""
import argparse
import os
import sys

import mrcfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

# Central xz slab thickness along y: the smaller of these two limits.
SLAB_MAX_SLICES = 40
SLAB_MAX_A = 200.0  # 20 nm


def parse_args():
    p = argparse.ArgumentParser(
        description="Plot central xz slab projections of AreTomo3 volumes "
                    "with sample-thickness boxes and metrics into a PDF.")
    p.add_argument("--csv", required=True,
                   help="Path to AreTomo3 TiltSeries_Metrics.csv")
    p.add_argument("--vol-dir", required=True,
                   help="Directory containing the *_Vol.mrc volumes")
    p.add_argument("--voxel-size", type=float, default=None,
                   help="Voxel size (A) used when the MRC header voxel size "
                        "is zero or negative")
    p.add_argument("--no-rotate", action="store_true",
                   help="Disable zyx -> yzx rotation of the volume "
                        "(rotation is on by default)")
    p.add_argument("-o", "--output", default="Thickness_Slabs.pdf",
                   help="Output PDF (default: ./Thickness_Slabs.pdf)")
    p.add_argument("--per-page", type=int, default=4,
                   help="Tomograms per PDF page (default: 4)")
    return p.parse_args()


def read_metrics(csv_path):
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    # AreTomo3 versions differ in the phase column name.
    if "Ext_Phase(Deg)" not in df.columns and "ExtPhase(Deg)" in df.columns:
        df = df.rename(columns={"ExtPhase(Deg)": "Ext_Phase(Deg)"})
    df["Tilt_Series"] = df["Tilt_Series"].astype(str).str.strip()
    required = ["Tilt_Series", "Thickness(Pix)", "Pix_Size(A)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"Error: CSV is missing required columns: {missing}")
    return df


def volume_path(vol_dir, tilt_series):
    """Position_3_ts_003.mrc.mrc -> <vol_dir>/Position_3_ts_003.mrc_Vol.mrc.
    Only the exact _Vol.mrc name is used, so _EVN/_ODD/_2ND/_3RD_Vol.mrc
    files are never selected."""
    stem = os.path.splitext(os.path.basename(tilt_series))[0]
    return os.path.join(vol_dir, stem + "_Vol.mrc")


def slab_projection(mrc_path, voxel_cli, rotate):
    """Return (xz projection [z, x], voxel size A, slab voxels)."""
    with mrcfile.mmap(mrc_path, mode="r", permissive=True) as m:
        voxel = float(m.voxel_size.x)
        if not voxel > 0:
            if voxel_cli is None or voxel_cli <= 0:
                raise ValueError("MRC header voxel size <= 0 and no valid "
                                 "--voxel-size given")
            voxel = voxel_cli
        data = m.data  # numpy order (nz, ny, nx)
        if data.ndim != 3:
            raise ValueError(f"expected 3D volume, got shape {data.shape}")
        # After this, axis 0 = y, axis 1 = z, axis 2 = x.
        vol = np.transpose(data, (1, 0, 2)) if rotate else data
        ny = vol.shape[0]
        n = max(1, min(SLAB_MAX_SLICES, int(round(SLAB_MAX_A / voxel))))
        n = min(n, ny)
        y0 = (ny - n) // 2
        proj = np.asarray(vol[y0:y0 + n], dtype=np.float32).mean(axis=0)
    return proj, voxel, n


def _norm_col(name):
    """'Tilt_Axis(Deg)' -> 'tilt_axis': lowercase, drop unit suffix."""
    return str(name).split("(")[0].strip().lower()


def find_col(row, name):
    """Return the row's column matching name exactly, else ignoring case and
    any '(unit)' suffix; None if absent."""
    if name in row:
        return name
    key = _norm_col(name)
    for c in row.index:
        if _norm_col(c) == key:
            return c
    return None


def fmt(row, col, spec):
    col = find_col(row, col)
    if col is None or pd.isna(row[col]):
        return "n/a"
    try:
        return format(float(row[col]), spec)
    except (TypeError, ValueError):
        return str(row[col])


def metrics_text(row):
    pix = float(row["Pix_Size(A)"])
    thick_a = float(row["Thickness(Pix)"]) * pix
    lines = [f"Tilt_Series : {row['Tilt_Series']}",
             f"Thickness   : {thick_a:.1f} A"]
    if "Global_Shift(Pix)" in row and not pd.isna(row["Global_Shift(Pix)"]):
        lines.append(
            f"Global_Shift: {float(row['Global_Shift(Pix)']) * pix:.1f} A")
    else:
        lines.append("Global_Shift: n/a")
    lines += [f"CTF_Res     : {fmt(row, 'CTF_Res(A)', '.2f')} A",
              f"Defocus     : {fmt(row, 'Defocus(A)', '.1f')} A",
              f"Ext_Phase   : {fmt(row, 'Ext_Phase(Deg)', '.1f')} deg",
              f"Tilt_Axis   : {fmt(row, 'Tilt_Axis', '.2f')} deg",
              f"Alpha0      : {fmt(row, 'Alpha0', '.2f')} deg",
              f"Beta0       : {fmt(row, 'Beta0', '.2f')} deg"]
    return "\n".join(lines)


def draw_row(ax_img, ax_txt, row, proj, voxel, thick_vox):
    nz, nx_full = proj.shape
    # Crop 10% of the width on each side; x axis keeps original voxel indices.
    x0 = int(round(0.10 * nx_full))
    x1 = max(x0 + 1, nx_full - x0)
    proj = proj[:, x0:x1]
    nx = x1 - x0
    lo, hi = np.percentile(proj, [1, 99])
    if hi <= lo:
        hi = lo + 1
    # Normalize, boost contrast 5% about mid-gray, then scale to 90% exposure.
    disp = np.clip((proj - lo) / (hi - lo), 0.0, 1.0)
    disp = np.clip(0.5 + (disp - 0.5) * 1.05, 0.0, 1.0) * 0.90
    ax_img.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0,
                  extent=(x0 - 0.5, x1 - 0.5, -0.5, nz - 0.5),
                  origin="lower", aspect="equal", interpolation="nearest")
    z0 = (nz - thick_vox) / 2.0
    ax_img.add_patch(Rectangle((x0 - 0.5, z0 - 0.5), nx, thick_vox,
                               fill=False, edgecolor="#00FF00",  # bright green
                               linewidth=2.0, linestyle=(0, (3, 2))))
    label = f"Thickness: {thick_vox * voxel / 10:.1f} nm ({thick_vox:.0f} vox)"
    if thick_vox > nz:
        label += f"  > volume z ({nz})"
    ax_img.set_title(label, fontsize=12, loc="left", pad=4)
    ax_img.set_xlabel("x (vox)", fontsize=6)
    ax_img.set_ylabel("z (vox)", fontsize=6)
    ax_img.tick_params(labelsize=5)
    ax_txt.axis("off")
    ax_txt.text(0.0, 0.5, metrics_text(row), family="monospace",
                fontsize=7, va="center", ha="left",
                transform=ax_txt.transAxes)


def main():
    args = parse_args()
    if not os.path.isfile(args.csv):
        sys.exit(f"Error: CSV not found: {args.csv}")
    if not os.path.isdir(args.vol_dir):
        sys.exit(f"Error: volume directory not found: {args.vol_dir}")
    df = read_metrics(args.csv)
    rotate = not args.no_rotate

    # Compute all projections first so pages contain only successful rows.
    items, skipped = [], []
    for _, row in df.iterrows():
        ts = row["Tilt_Series"]
        path = volume_path(args.vol_dir, ts)
        if not os.path.isfile(path):
            print(f"Warning: volume not found for {ts}: {path}")
            skipped.append(ts)
            continue
        try:
            proj, voxel, nslab = slab_projection(
                path, args.voxel_size, rotate)
        except Exception as e:  # noqa: BLE001
            print(f"Warning: skipping {ts}: {e}")
            skipped.append(ts)
            continue
        thick_vox = float(row["Thickness(Pix)"]) * float(row["Pix_Size(A)"]) \
            / voxel
        print(f"{ts}: voxel {voxel:.3f} A, slab {nslab} vox, "
              f"projection {proj.shape[1]}x{proj.shape[0]} (x*z), "
              f"thickness {thick_vox:.1f} vox")
        items.append((row, proj, voxel, thick_vox))

    if not items:
        sys.exit("Error: no volumes processed; PDF not written.")

    per = max(1, args.per_page)
    title = (f"{args.csv}\nrotate zyx->yzx: {'on' if rotate else 'off'}, "
             f"central xz slab: min({SLAB_MAX_SLICES} slices, "
             f"{SLAB_MAX_A / 10:g} nm)")
    with PdfPages(args.output) as pdf:
        for start in range(0, len(items), per):
            chunk = items[start:start + per]
            fig, axes = plt.subplots(
                per, 2, figsize=(8.5, 11),
                gridspec_kw=dict(width_ratios=[2.2, 1]), squeeze=False)
            fig.suptitle(title, fontsize=8)
            for i in range(per):
                if i < len(chunk):
                    draw_row(axes[i, 0], axes[i, 1], *chunk[i])
                else:
                    axes[i, 0].axis("off")
                    axes[i, 1].axis("off")
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Wrote {args.output}: {len(items)} tomogram(s), "
          f"{len(skipped)} skipped.")


if __name__ == "__main__":
    main()
