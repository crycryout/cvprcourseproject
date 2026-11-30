"""Build the paper figures from published protocol-v2 evidence."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
OUTPUT = PAPER / "figures"
ARRIVALS = ("periodic", "poisson", "burst")
RATES = (0.3, 0.6, 0.9, 1.1)
STYLES = {
    "E0": ("#7c7c7c", "o", ":"),
    "E1": ("#24415b", "v", "--"),
    "G0": ("#826000", "^", "-."),
    "P0": ("#6e4c9a", "D", ":"),
    "R0": ("#55704d", "o", "--"),
    "F0": ("#0069a8", "s", "-"),
    "C0": ("#30836b", "^", "-."),
    "D0": ("#b64522", "o", "--"),
}


def rows(filename):
    with (RESULTS / filename).open(newline="") as file:
        return list(csv.DictReader(file))


def save(figure, filename):
    figure.savefig(OUTPUT / filename, bbox_inches="tight", pad_inches=0.035)
    plt.close(figure)


def draw_series(ax, summary, arrival, metric, methods, scale=1.0):
    for policy in methods:
        color, marker, line = STYLES[policy]
        samples = [summary[policy, arrival, rate, metric] for rate in RATES]
        ax.fill_between(
            RATES, [scale * min(x) for x in samples], [scale * max(x) for x in samples],
            color=color, alpha=0.09, linewidth=0,
        )
        ax.plot(
            RATES, [scale * mean(x) for x in samples], color=color, marker=marker,
            linestyle=line, linewidth=1.25, markersize=3.2, label=policy,
        )
    ax.set_xticks(RATES)
    ax.grid(axis="y", alpha=0.24)
    ax.set_xlim(0.26, 1.14)


def serving_figure(summary):
    metrics = (
        ("goodput_rps", "Goodput (req/s)", 1.0),
        ("latency_p95_ms", "p95 E2E (ms)", 1.0),
        ("completion_ratio", "Completion (%)", 100.0),
    )
    methods = ("P0", "R0", "F0", "C0", "D0")
    figure, panels = plt.subplots(3, 3, figsize=(7.15, 4.05), sharex=True)
    for row_no, (metric, ylabel, scale) in enumerate(metrics):
        for col_no, arrival in enumerate(ARRIVALS):
            ax = panels[row_no, col_no]
            draw_series(ax, summary, arrival, metric, methods, scale)
            if row_no == 0:
                ax.set(title=arrival.capitalize(), ylim=(-2, 90), yticks=(0, 40, 80))
            elif row_no == 1:
                ax.set(yscale="log", ylim=(30, 7000), yticks=(100, 1000))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set(ylim=(44, 104), yticks=(50, 75, 100))
                ax.set_xlabel(r"Offered load ($\lambda/\lambda_{\mathrm{ref}}$)")
            if col_no == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=len(methods), loc="upper center", frameon=False)
    figure.subplots_adjust(left=0.10, right=0.99, top=0.88, bottom=0.11, wspace=0.14, hspace=0.16)
    save(figure, "serving.pdf")


def execution_figure(summary):
    figure, panels = plt.subplots(1, 3, figsize=(7.15, 1.65), sharey=True)
    methods = ("E0", "E1", "G0", "P0")
    for ax, arrival in zip(panels, ARRIVALS):
        draw_series(ax, summary, arrival, "completion_ratio", methods, 100.0)
        ax.set(title=arrival.capitalize(), ylim=(0, 105), yticks=(0, 25, 50, 75, 100))
        ax.set_xlabel(r"Offered load ($\lambda/\lambda_{\mathrm{ref}}$)")
    panels[0].set_ylabel("Completion (%)")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=len(methods), loc="upper center", frameon=False)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.72, bottom=0.27, wspace=0.16)
    save(figure, "execution.pdf")


def runtime_diagram():
    figure, ax = plt.subplots(figsize=(3.27, 1.69))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    host, gpu = "#e9f1f8", "#e6f2eb"
    boxes = [
        (0.02, 0.69, 0.29, "JPEG decode\n+ transform", host),
        (0.36, 0.69, 0.28, "Ready queue\n+ scheduler", host),
        (0.69, 0.69, 0.29, "Pack pinned\ninput slot", host),
        (0.69, 0.34, 0.29, "H2D copy", gpu),
        (0.36, 0.34, 0.28, "DETR forward", gpu),
        (0.02, 0.34, 0.29, "D2H copy", gpu),
        (0.02, 0.01, 0.29, "CPU box decode", host),
        (0.36, 0.01, 0.28, "Release slot", host),
    ]
    height = 0.22
    for x, y, width, label, color in boxes:
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=color, edgecolor="#51616e", linewidth=0.65,
        ))
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=7.6)
    for start, stop in zip(boxes, boxes[1:]):
        x, y, width = start[:3]
        nx, ny, nw = stop[:3]
        if ny < y:
            origin, target = (x + width / 2, y), (nx + nw / 2, ny + height)
        elif nx > x:
            origin, target = (x + width, y + height / 2), (nx, ny + height / 2)
        else:
            origin, target = (x, y + height / 2), (nx + nw, ny + height / 2)
        ax.annotate("", xy=target, xytext=origin,
                    arrowprops={"arrowstyle": "->", "color": "#334451", "lw": 0.8})
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.035, top=0.985)
    save(figure, "runtime.pdf")


def main():
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42,
    })
    records = rows("summary.csv")
    if len(records) != 300 or any(row["protocol_version"] != "2" for row in records):
        raise ValueError("Expected the 300-case protocol-v2 serving matrix.")
    summary = defaultdict(list)
    for row in records:
        key = row["policy"], row["arrival_type"], float(row["rate_multiplier"])
        for metric in ("goodput_rps", "latency_p95_ms", "completion_ratio"):
            summary[(*key, metric)].append(float(row[metric]))
    serving_figure(summary)
    execution_figure(summary)
    runtime_diagram()


if __name__ == "__main__":
    main()
