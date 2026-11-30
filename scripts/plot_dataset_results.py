"""Plot the supplied comparison workbook without modifying its contents."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import openpyxl


DATASETS = ("GlaS", "CVC-ClinicDB", "BRISC", "BUSI", "ISIC 2018")
DATASET_COLUMNS = {"GlaS": 7, "CVC-ClinicDB": 4, "BRISC": 10, "BUSI": 13, "ISIC 2018": 16}
METRICS = ("Dice", "IoU", "HD95")
METHODS = (
    "U-Net", "Attention U-Net", "UNet++", "nnU-Net", "UNeXt", "Rolling-UNet", "RepSegNet",
    "TransUNet", "UCTransNet", "CENet", "LKCA-Net",
    "U-Mamba", "VM-UNet", "SegMamba (2D)", "EccoMamba",
    "U-KAN", "KMUNet", "MedKAN", "LINKAN (Ours)",
)
OURS = "LINKAN (Ours)"
COLORS = {OURS: "#C53E40", "UCTransNet": "#277DA8", "U-Mamba": "#20947C",
          "VM-UNet": "#AD7B24", "SegMamba (2D)": "#8065A8"}
MARKERS = {OURS: "*", "UCTransNet": "o", "U-Mamba": "s", "VM-UNet": "D", "SegMamba (2D)": "^"}


def read_results(source):
    workbook = openpyxl.load_workbook(source, data_only=True, read_only=True)
    sheet = workbook["Sheet1"]
    for dataset, column in DATASET_COLUMNS.items():
        assert dataset in str(sheet.cell(1, column).value), (dataset, column)
        for offset, metric in enumerate(METRICS):
            assert metric in str(sheet.cell(2, column + offset).value)
    results = {}
    for row in range(3, sheet.max_row + 1):
        label = sheet.cell(row, 1).value
        if not label:
            continue
        name = re.sub(r"\s*\([^)]*\)\s*$", "", str(label)).strip()
        name = {"SegMamba": "SegMamba (2D)", "LINKAN": OURS}.get(name, name)
        assert name in METHODS and name not in results, name
        results[name] = {}
        for dataset, column in DATASET_COLUMNS.items():
            results[name][dataset] = {}
            for offset, metric in enumerate(METRICS):
                cell = sheet.cell(row, column + offset)
                parts = re.findall(r"\d+(?:\.\d+)?", str(cell.value))
                assert len(parts) == 2, (name, dataset, metric, cell.value)
                mean, sd = map(float, parts)
                assert math.isfinite(mean) and math.isfinite(sd) and mean >= 0 and sd >= 0
                if metric in {"Dice", "IoU"}:
                    assert mean <= 100
                results[name][dataset][metric] = {"mean": mean, "sd": sd, "cell": cell.coordinate}
    workbook.close()
    assert set(results) == set(METHODS)
    return results


def values(results, method, metric):
    return np.array([results[method][dataset][metric]["mean"] for dataset in DATASETS])


def strongest_baselines(results):
    chosen = set()
    for dataset in DATASETS:
        for metric in METRICS:
            baselines = [method for method in METHODS if method != OURS]
            ordered = sorted(baselines, key=lambda m: results[m][dataset][metric]["mean"], reverse=metric != "HD95")
            best = results[ordered[0]][dataset][metric]["mean"]
            chosen.update(m for m in ordered if results[m][dataset][metric]["mean"] == best)
    return [method for method in METHODS if method in chosen]


def save_figure(fig, output, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=320, bbox_inches="tight", facecolor="white")
    # A compact preview makes the full figure easy to inspect in conversation.
    fig.savefig(output / f"{stem}_preview.png", dpi=125, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_overview(results, highlighted, output, epochs):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.65))
    fig.subplots_adjust(left=0.055, right=0.986, top=0.80, bottom=0.28, wspace=0.24)
    fig.text(0.055, 0.968, "Segmentation performance across datasets", fontsize=18, weight="bold", color="#202B36")
    fig.text(0.055, 0.902, f"Mean values from the {epochs}-epoch results. Dice and IoU: higher is better. HD95: lower is better.",
             fontsize=10.4, color="#59636E")
    x = np.arange(len(DATASETS))
    background = [method for method in METHODS if method != OURS and method not in highlighted]
    titles = ("(a) Dice", "(b) IoU", "(c) HD95")
    for ax, metric, title in zip(axes, METRICS, titles):
        for method in background:
            ax.plot(x, values(results, method, metric), color="#D5DADF", linewidth=1.1,
                    marker="o", markersize=2.7, alpha=0.8, zorder=1)
        for method in highlighted:
            ax.plot(x, values(results, method, metric), color=COLORS.get(method, "#5B7185"),
                    marker=MARKERS.get(method, "o"), markersize=5, linewidth=1.5, alpha=0.94, zorder=3)
        y = values(results, OURS, metric)
        ax.plot(x, y, color=COLORS[OURS], marker="*", markersize=11, linewidth=2.8, zorder=6)
        for xx, yy in zip(x, y):
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=(0, -17 if metric == "HD95" else 9),
                        textcoords="offset points", ha="center", fontsize=9.4, weight="bold", color=COLORS[OURS], zorder=8)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=13)
        ax.set_ylabel("HD95 (px)" if metric == "HD95" else f"{metric} (%)", fontsize=10.5)
        ax.set_xticks(x, ["GlaS", "CVC-\nClinicDB", "BRISC", "BUSI", "ISIC 2018"], fontsize=9.6)
        ax.set_xlim(-0.20, 4.20)
        all_y = np.concatenate([values(results, method, metric) for method in METHODS])
        step = 10 if metric == "HD95" else 5
        lower = math.floor((float(all_y.min()) - 2) / step) * step
        upper = math.ceil((float(all_y.max()) + (4 if metric != "HD95" else 2)) / step) * step
        ax.set_ylim(max(0, lower), upper)
        ax.grid(axis="y", color="#E8EBEF", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=7, colors="#414D58")
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#C9D0D7")
    handles = [Line2D([0], [0], color=COLORS[OURS], marker="*", linewidth=2.8, markersize=11, label=OURS)]
    handles.extend(Line2D([0], [0], color=COLORS.get(m, "#5B7185"), marker=MARKERS.get(m, "o"),
                          linewidth=1.5, markersize=5, label=m) for m in highlighted)
    handles.append(Line2D([0], [0], color="#C8CFD6", marker="o", linewidth=1.2, markersize=3,
                          label=f"Other baselines ({len(background)} methods)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.075), ncol=3,
               frameon=False, fontsize=10, handlelength=2.5, columnspacing=2.8, labelspacing=1.0)
    fig.text(0.055, 0.017, "All 19 methods are included. Colored baselines attain the best baseline mean on at least one dataset/metric.",
             fontsize=8.7, color="#68737D")
    save_figure(fig, output, "LINKAN_dataset_metrics")


def make_heatmap(results, output, epochs):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 10.6), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.983, top=0.81, bottom=0.115, wspace=0.10)
    fig.text(0.135, 0.966, "Complete comparison across five datasets", fontsize=18, weight="bold", color="#202B36")
    fig.text(0.135, 0.928, f"{epochs} training epochs. Cell labels are means; darker blue indicates better performance within each metric.",
             fontsize=10.1, color="#59636E")
    for ax, metric in zip(axes, METRICS):
        matrix = np.array([values(results, method, metric) for method in METHODS])
        lo, hi = float(matrix.min()), float(matrix.max())
        cmap = "Blues_r" if metric == "HD95" else "Blues"
        im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=lo - 0.05 * (hi - lo), vmax=hi + 0.05 * (hi - lo), interpolation="nearest")
        ax.set_title("HD95 (px) ↓" if metric == "HD95" else f"{metric} (%) ↑", fontsize=13, weight="bold", pad=42)
        ax.set_xticks(range(5), ["GlaS", "CVC-\nClinicDB", "BRISC", "BUSI", "ISIC 2018"], fontsize=9.2)
        ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=8)
        ax.set_yticks(range(len(METHODS)), METHODS, fontsize=10.2)
        for y in range(len(METHODS)):
            for x in range(5):
                rgba = im.cmap(im.norm(matrix[y, x]))
                lightness = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                best = (np.min(matrix[:, x]) if metric == "HD95" else np.max(matrix[:, x]))
                ax.text(x, y, f"{matrix[y,x]:.2f}", ha="center", va="center", fontsize=9.1,
                        color="white" if lightness < 0.49 else "#253547",
                        weight="bold" if matrix[y, x] == best else "normal")
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", length=0)
        for y in (6.5, 10.5, 14.5, 17.5):
            ax.axhline(y, color="#8292A4", linewidth=1.3)
        ax.add_patch(Rectangle((-0.5, len(METHODS) - 1.5), 5, 1, fill=False,
                               edgecolor=COLORS[OURS], linewidth=2.5, clip_on=False))
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.034, aspect=28)
        colorbar.ax.tick_params(labelsize=8.5, length=0)
        colorbar.outline.set_visible(False)
    axes[0].get_yticklabels()[-1].set_color(COLORS[OURS])
    axes[0].get_yticklabels()[-1].set_weight("bold")
    fig.text(0.135, 0.035, "Bold values mark the best mean for each dataset/metric. The red outline identifies LINKAN.", fontsize=9.5, color="#59636E")
    save_figure(fig, output, "LINKAN_all_methods_heatmap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=500, help="User-confirmed training budget; does not infer seed count.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    results = read_results(args.source)
    highlighted = strongest_baselines(results)
    make_overview(results, highlighted, args.output, args.epochs)
    make_heatmap(results, args.output, args.epochs)
    rows = []
    for method in METHODS:
        for dataset in DATASETS:
            for metric in METRICS:
                rows.append({"method": method, "dataset": dataset, "metric": metric,
                             **results[method][dataset][metric]})
    with (args.output / "plotted_values.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"source": str(args.source.resolve()), "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "sheet": "Sheet1", "training_epochs": args.epochs, "dataset_order": DATASETS,
                "methods": METHODS, "highlighted_baselines": highlighted, "plotted_cell_count": len(rows),
                "display": "Reported means only; SDs are preserved in plotted_values.csv. No statistical significance is inferred.",
                "hd95_unit": "pixels, following the current manuscript; not physical millimeters"}
    (args.output / "plot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(rows) == 19 * 5 * 3
    print(json.dumps({"output": str(args.output.resolve()), "methods": len(METHODS),
                      "plotted_cells": len(rows), "highlighted_baselines": highlighted}, ensure_ascii=False))


if __name__ == "__main__":
    main()
