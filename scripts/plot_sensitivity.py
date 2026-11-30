"""Plot LINKAN sensitivity results from a run summary or the paper workbook."""

import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ablation_variants import SENSITIVITY_SWEEPS, SENSITIVITY_TEST_COUNTS, SUITES


METRICS = {"dice": "Dice (%) ↑", "hd95": "HD95 (px) ↓"}
STYLES = {"glas": ("GlaS", "#0072B2", "o"), "cvc": ("CVC-ClinicDB", "#D55E00", "s")}
SELECTED_STYLE = {"marker": "*", "markerfacecolor": "#EBC35F", "markeredgecolor": "#685122",
                  "markeredgewidth": 0.65, "markersize": 6.3}
XLABELS = {
    "KIK window size": "Window side length (tokens)",
    "BCE/Dice ratio": r"$(\lambda_{\mathrm{BCE}},\lambda_{\mathrm{Dice}})$",
    "Auxiliary loss weight": r"Auxiliary loss weight $\omega_{\mathrm{aux}}$",
    "Boundary loss weight": r"Boundary loss weight $\omega_e$",
}
WORKBOOK_SWEEPS = {
    "KIK 窗口边长": "KIK window size",
    "边界损失权重": "Boundary loss weight",
    "BCE/Dice 比例": "BCE/Dice ratio",
    "辅助损失权重": "Auxiliary loss weight",
}
WORKBOOK_HEADERS = ("扫描项", "取值", "GlaS Dice ↑ (%)", "GlaS HD95 ↓ (px)",
                    "CVC Dice ↑ (%)", "CVC HD95 ↓ (px)")


def load_summary(path):
    results = {}
    seeds = set()
    expected = {(dataset, variant) for dataset in STYLES for variant in SUITES["sensitivity"]}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["variant"])
            if key not in expected:
                continue
            if key in results:
                raise ValueError(f"Duplicate summary row: {key}")
            if int(row["n_runs"]) != 1 or any(row[field] for field in ("std_ddof", "dice_std", "hd95_std")):
                raise ValueError(f"Expected one training run with blank SD fields: {key}")
            if int(row["test_samples"]) != SENSITIVITY_TEST_COUNTS[key[0]]:
                raise ValueError(f"Wrong sensitivity test split size: {key}")
            seeds.add(int(row["seeds"]))
            values = {metric: float(row[f"{metric}_mean"]) for metric in METRICS}
            if any(not math.isfinite(value) or value < 0 for value in values.values()):
                raise ValueError(f"Invalid Dice or HD95 value: {key}")
            results[key] = values
    missing = sorted(expected - results.keys())
    if missing:
        raise ValueError(f"Missing dataset/variant summaries: {missing}")
    if len(seeds) != 1:
        raise ValueError("Use the same training seed for every sweep point")
    return results


def load_workbook_sweeps(path, sheet_name):
    from openpyxl import load_workbook

    expected = {
        title: {(f"{value:g}/{1 - value:g}" if title == "BCE/Dice ratio" else f"{value:g}"): variant
                for value, variant in SENSITIVITY_SWEEPS[title]}
        for title in WORKBOOK_SWEEPS.values()
    }
    sweeps = {title: {} for title in expected}
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = workbook[sheet_name].iter_rows(min_col=1, max_col=6, values_only=True)
            if next(rows, None) != WORKBOOK_HEADERS:
                raise ValueError(f"Unexpected sensitivity headers in {sheet_name}")
            title = None
            for row_number, (group, point, *metrics) in enumerate(rows, start=2):
                if all(value is None for value in (group, point, *metrics)):
                    continue
                if group is not None:
                    title = WORKBOOK_SWEEPS.get(str(group).strip())
                label = f"{point:g}" if isinstance(point, (int, float)) else str(point).strip()
                entry = f"{sheet_name}!A{row_number}:F{row_number}"
                if title is None or label not in expected[title]:
                    raise ValueError(f"Unknown sweep or setting at {entry}: {group!r}, {point!r}")
                variant = expected[title].pop(label)
                glas_dice, glas_hd95, cvc_dice, cvc_hd95 = map(float, metrics)
                for dataset, dice, hd95 in (("glas", glas_dice, glas_hd95), ("cvc", cvc_dice, cvc_hd95)):
                    if not (0 <= dice <= 100 and math.isfinite(hd95) and hd95 >= 0):
                        raise ValueError(f"Invalid Dice (%) or HD95 (px) at {entry}")
                    sweeps[title][dataset, variant] = {"dice": dice, "hd95": hd95}
        finally:
            workbook.close()

    missing = {title: list(points) for title, points in expected.items() if points}
    if missing:
        raise ValueError(f"Missing workbook settings: {missing}")
    for dataset in STYLES:
        if any(results[dataset, "full"] != sweeps["KIK window size"][dataset, "full"]
               for results in sweeps.values()):
            raise ValueError(f"Default results disagree across sweeps for {dataset}")
    return sweeps


def plot(results, output, *, source=None):
    plot_sweeps({title: results for title in SENSITIVITY_SWEEPS}, output, source=source)


def plot_sweeps(results_by_sweep, output, *, source=None):
    font = "Times New Roman"
    with plt.rc_context({"font.family": font, "font.size": 8, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": font,
                         "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
                         "mathtext.fallback": None, "axes.labelcolor": "#243343",
                         "text.color": "#243343", "xtick.color": "#465563", "ytick.color": "#243343"}):
        columns = len(results_by_sweep)
        fig, axes = plt.subplots(2, columns, figsize=(7.15, 2.33),
                                 sharex="col", sharey="row", squeeze=False)
        fig.subplots_adjust(left=0.074, right=0.987, bottom=0.17,
                            top=0.79, wspace=0.18, hspace=0.17)
        titles = [title for title in SENSITIVITY_SWEEPS if title in results_by_sweep]
        for col, title in enumerate(titles):
            results = results_by_sweep[title]
            settings, variants = zip(*SENSITIVITY_SWEEPS[title])
            selected = variants.index("full")
            other_points = [index for index in range(len(settings)) if index != selected]
            reference = settings[selected]
            half_band = 0.31 * min(abs(value - reference) for value in settings if value != reference)
            labels = ([f"({value:g}, {1 - value:g})" for value in settings]
                      if title == "BCE/Dice ratio" else [f"{value:g}" for value in settings])
            axes[0, col].set_title(title, pad=5, fontsize=8.6, fontweight="bold")
            axes[1, col].set_xlabel(XLABELS[title], labelpad=2)
            for row, (metric, ylabel) in enumerate(METRICS.items()):
                axis = axes[row, col]
                axis.axvspan(reference - half_band, reference + half_band,
                             color="#F7F0DC", linewidth=0, zorder=0.2)
                for dataset, (label, color, marker) in STYLES.items():
                    values = [results[dataset, variant][metric] for variant in variants]
                    axis.plot(settings, values, label=label, color=color, marker=marker,
                              markersize=3.7, linewidth=1.25, markerfacecolor="white",
                              markeredgewidth=0.9, markevery=other_points, zorder=3)
                    axis.plot(reference, values[selected], linestyle="none", zorder=4, **SELECTED_STYLE)
                axis.set_xticks(settings, labels)
                axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 3, 5, 10], integer=True))
                axis.margins(x=0.065, y=0.14)
                axis.grid(color="#E2E7EB", linestyle="--", linewidth=0.45)
                axis.set_axisbelow(True)
                axis.spines[["top", "right"]].set_visible(False)
                for spine in ("bottom", "left"):
                    axis.spines[spine].set_color("#89949D")
                    axis.spines[spine].set_linewidth(0.6)
                axis.tick_params(axis="both", length=2.3, width=0.55, pad=2.8, labelsize=7.5)
                if col == 0:
                    axis.set_ylabel(ylabel)

        handles, _ = axes[0, 0].get_legend_handles_labels()
        handles.append(Line2D([], [], label="Reference setting", linestyle="none", **SELECTED_STYLE))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.993), ncol=3,
                   frameon=False, handlelength=1.6, columnspacing=1.8)
        fig.align_ylabels()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, metadata={"Subject": source} if source else None)
        fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Description": source} if source else None)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Sensitivity summary CSV or paper workbook .xlsx")
    parser.add_argument("--sheet", default="敏感性分析", help="Worksheet to use for .xlsx input")
    parser.add_argument("--output", type=Path, default=Path("outputs/linkan_sensitivity_single_seed.pdf"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    try:
        if args.summary.suffix.lower() == ".xlsx":
            sweeps = load_workbook_sweeps(args.summary, args.sheet)
            plot_sweeps(sweeps, args.output, source=f"{args.summary.name} | {args.sheet}!A1:F15")
        else:
            plot(load_summary(args.summary), args.output)
    except (ImportError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"STOP: {exc}\n")
    print(f"Saved {args.output} and {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
