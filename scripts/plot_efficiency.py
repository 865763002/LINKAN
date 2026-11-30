"""Plot GlaS/CVC efficiency using the reported means in the manuscript table."""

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
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "paper/IEEE-Transactions-LaTeX2e-templates-and-instructions/LINKAN-TMM-zh.tex"
METHODS = ("nnU-Net", "UNeXt", "RepSegNet", "U-KAN", "TransUNet", "U-Mamba", "EccoMamba", "LINKAN")
STYLES = {
    "nnU-Net": ("#0072B2", "o"),
    "UNeXt": ("#E69F00", "s"),
    "RepSegNet": ("#D55E00", "X"),
    "U-KAN": ("#009E73", "D"),
    "TransUNet": ("#777777", "v"),
    "U-Mamba": ("#CC79A7", "^"),
    "EccoMamba": ("#56B4E9", "h"),
    "LINKAN": ("#D62728", "*"),
}
DATASETS = ("GlaS", "CVC-ClinicDB")
METRICS = ("Dice", "HD95")


def read_results(source):
    text = source.read_text(encoding="utf-8")
    match = re.search(r"\\label\{tab:comparison\}(.*?)\\end\{table\*\}", text, re.S)
    if match is None:
        raise ValueError("The GlaS/CVC comparison table was not found")
    table = match.group(1)
    if table.index("{GlaS}") > table.index("{CVC-ClinicDB}"):
        raise ValueError("Expected GlaS columns followed by CVC-ClinicDB columns")
    results = {}
    for line in table.splitlines():
        if " & " not in line:
            continue
        cells = line.split(" & ")
        label = re.sub(r"~\\cite\{[^}]+\}", "", cells[0]).strip()
        label = label.replace(r"\textbf{本文 LINKAN}", "LINKAN")
        if label not in METHODS:
            continue
        if label in results or len(cells) != 9:
            raise ValueError(f"Duplicate or malformed table row: {label}")
        result = {"params_m": float(cells[1]), "flops_g": float(cells[2])}
        for dataset, start in zip(DATASETS, (3, 6)):
            result[dataset] = {}
            for metric, offset in (("Dice", 0), ("HD95", 2)):
                value = re.search(r"\\ms(?:\[[^\]]*\])?\{([\d.]+)\}\{([\d.]+)\}", cells[start + offset])
                if value is None:
                    raise ValueError(f"Missing reported mean/SD: {label}, {dataset}, {metric}")
                mean, sd = map(float, value.groups())
                if not all(math.isfinite(v) and v >= 0 for v in (mean, sd)) or (metric == "Dice" and mean > 100):
                    raise ValueError(f"Invalid reported metric: {label}, {dataset}, {metric}")
                result[dataset][metric] = {"mean": mean, "sd": sd}
        if not all(math.isfinite(result[key]) and result[key] > 0 for key in ("params_m", "flops_g")):
            raise ValueError(f"Invalid efficiency value: {label}")
        results[label] = result
    if set(results) != set(METHODS):
        raise ValueError(f"Missing methods: {sorted(set(METHODS) - results.keys())}")
    return results


def label_offset(method, dataset, metric):
    # Offsets retain direct model labels while keeping the original small models apart.
    if method == "LINKAN":
        return (0, 9, "center", "bottom")
    if dataset == "GlaS" and metric == "Dice" and method == "U-KAN":
        return (7, 0, "left", "center")
    if dataset == "GlaS" and metric == "HD95" and method == "nnU-Net":
        return (5, -5, "left", "top")
    if dataset == "GlaS" and metric == "HD95" and method == "EccoMamba":
        return (5, -4, "left", "top")
    if dataset == "CVC-ClinicDB" and metric == "Dice":
        if method == "nnU-Net":
            return (3, 3, "left", "bottom")
        if method == "U-KAN":
            return (7, 5, "left", "bottom")
        if method == "RepSegNet":
            return (7, -5, "left", "top")
    if dataset == "CVC-ClinicDB" and metric == "HD95":
        if method == "nnU-Net":
            return (6, 2, "left", "bottom")
        if method == "U-KAN":
            return (6, 6, "left", "bottom")
        if method == "EccoMamba":
            return (5, -6, "left", "top")
        if method == "U-Mamba":
            return (-5, -6, "right", "top")
    if method == "TransUNet":
        return (-6, -9, "right", "top")
    if method == "U-Mamba":
        return (-5, 9, "right", "bottom")
    if method == "EccoMamba":
        return (0, -10, "center", "top")
    if method == "U-KAN":
        return (6, -9, "left", "top")
    if method == "nnU-Net":
        return (5, 9 if metric == "Dice" else -10, "left", "bottom" if metric == "Dice" else "top")
    return (6, 9, "left", "bottom")


def plot(results, output):
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.labelcolor": "#333333", "text.color": "#222222",
                         "xtick.color": "#444444", "ytick.color": "#444444"}):
        fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.75))
        fig.subplots_adjust(left=0.045, right=0.99, bottom=0.20, top=0.87, wspace=0.35)
        annotations = []
        for dataset_index, dataset in enumerate(DATASETS):
            for col, metric in enumerate(METRICS):
                panel = dataset_index * len(METRICS) + col
                ax = axes[panel]
                for method in METHODS:
                    color, marker = STYLES[method]
                    x = results[method]["params_m"]
                    y = results[method][dataset][metric]["mean"]
                    ours = method == "LINKAN"
                    ax.scatter(x, y, s=170 if ours else 50, marker=marker, facecolor=color,
                               edgecolor="#222222" if ours else "#555555", linewidth=1.1 if ours else 0.7,
                               zorder=5 if ours else 3)
                    dx, dy, ha, va = label_offset(method, dataset, metric)
                    annotations.append(ax.annotate(method, (x, y), xytext=(dx, dy), textcoords="offset points",
                                                   ha=ha, va=va, fontsize=10 if ours else 8.4,
                                                   weight="bold" if ours else "normal", zorder=6))
                letter = chr(ord("a") + panel)
                ax.set_title(f"({letter}) {dataset}: {metric}", fontsize=10.5, pad=8)
                ax.set_xlabel("Params (M)", fontsize=10, labelpad=5)
                ax.set_ylabel("Dice (%)" if metric == "Dice" else "HD95 (pixels)", fontsize=10, labelpad=5)
                ax.set_xlim(-2, 100)
                ax.set_xticks((0, 40, 80))
                if metric == "Dice":
                    ax.set_ylim((81, 95) if dataset == "GlaS" else (75, 96))
                else:
                    ax.set_ylim((15, 36) if dataset == "GlaS" else (10, 46))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                ax.grid(color="#DEDEDE", linestyle=(0, (3, 3)), linewidth=0.65)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                for side in ("left", "bottom"):
                    ax.spines[side].set_color("#4A4A4A")
                    ax.spines[side].set_linewidth(0.8)
                ax.tick_params(length=3, width=0.75, labelsize=9)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Direct labels must remain inside their own panel.
        for label in annotations:
            corners = label.get_window_extent(renderer).get_points()
            if not all(label.axes.bbox.contains(*point) for point in corners):
                raise ValueError(f"Label extends outside {label.axes.get_title()}: {label.get_text()}")
        for index, label in enumerate(annotations):
            for other in annotations[index + 1:]:
                same_panel = label.axes is other.axes
                if same_panel and label.get_window_extent(renderer).overlaps(other.get_window_extent(renderer)):
                    raise ValueError(f"Overlapping labels in {label.axes.get_title()}: "
                                     f"{label.get_text()}, {other.get_text()}")
        fig.savefig(output, metadata={"Title": "GlaS and CVC-ClinicDB computational efficiency",
                                      "Subject": "Reported Dice and HD95 means; original eight-method selection."})
        fig.savefig(output.with_suffix(".png"), dpi=450, facecolor="white")
        fig.savefig(output.with_suffix(".svg"), facecolor="white")
        fig.savefig(output.with_name(output.stem + "_preview.png"), dpi=160, facecolor="white")
        plt.close(fig)


def write_values(results, source, output):
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            result = results[method]
            rows.append({"dataset": dataset, "method": method,
                         "params_m": result["params_m"], "flops_g": result["flops_g"],
                         **{f"{metric.lower()}_{stat}": result[dataset][metric][stat]
                            for metric in METRICS for stat in ("mean", "sd")}})
    with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source_table": "tab:comparison", "methods": METHODS, "layout": [1, 4],
                "panels": [{"dataset": dataset, "metric": metric} for dataset in DATASETS for metric in METRICS],
                "x_axis": "params", "hd95_unit": "pixels", "metric_values": "Reported means; SDs retained in CSV.",
                "selection": "Same eight methods as the original GlaS efficiency scatter plot; no new training."}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MANUSCRIPT)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/GlaS_CVC_efficiency_scatter_4panel.pdf")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    results = read_results(args.source)
    plot(results, args.output)
    write_values(results, args.source, args.output)
    print(f"Saved 1x4 efficiency figure: {args.output}")


if __name__ == "__main__":
    main()
