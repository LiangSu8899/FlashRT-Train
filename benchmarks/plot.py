"""Figures for docs/BENCHMARKS.md and the README from the same-window receipts in benchmarks/<gpu>/*.json.

Usage: python benchmarks/plot.py benchmarks/a800/openpi_torch.json docs/assets
Writes <name>_step_{light,dark}.svg and <name>_parts_{light,dark}.svg.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": dict(
        surface="#fcfcfb",
        text="#0b0b0b",
        muted="#52514e",
        grid="#e4e3df",
        series={"engine": "#2a78d6", "host_ckpt": "#eb6834", "host_nockpt": "#1baf7a"},
    ),
    "dark": dict(
        surface="#1a1a19",
        text="#f0efec",
        muted="#c3c2b7",
        grid="#34332f",
        series={"engine": "#3987e5", "host_ckpt": "#d95926", "host_nockpt": "#199e70"},
    ),
}
ORDER = ["host_ckpt", "host_nockpt", "engine"]


def style(ax, th):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.tick_params(colors=th["muted"], length=0, labelsize=9)
    ax.yaxis.grid(True, color=th["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for lab in ax.get_yticklabels() + ax.get_xticklabels():
        lab.set_color(th["muted"])


def grouped(ax, th, groups, series, data, width=0.22, fmt="{:.0f}"):
    """groups: x labels; series: keys in ORDER present; data[key] = list of values per group (None = missing)."""
    n = len(series)
    for j, key in enumerate(series):
        xs = [i + (j - (n - 1) / 2) * (width + 0.02) for i in range(len(groups))]
        vals = [v if v is not None else 0 for v in data[key]]
        bars = ax.bar(xs, vals, width=width, color=th["series"][key], label=data["labels"][key], zorder=3)
        for b, v in zip(bars, data[key], strict=True):
            if v is None:
                continue
            ax.annotate(
                fmt.format(v),
                (b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=th["text"],
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def main():
    src = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(src.read_text())
    name = src.stem
    labels = d["labels"]
    for theme, th in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": th["text"], "axes.labelcolor": th["muted"]})
        # ---- whole step -------------------------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
        fig.patch.set_facecolor(th["surface"])
        style(ax, th)
        step = d["step"]
        groups = [f"batch {b}" for b in step["batch"]]
        series = [k for k in ORDER if k in step]
        grouped(ax, th, groups, series, {**{k: step[k] for k in series}, "labels": labels})
        ax.set_ylabel("ms per training step", fontsize=9)
        ax.set_title(d["title"], loc="left", fontsize=11, color=th["text"], pad=22)
        ax.text(
            0, 1.015, d["subtitle"], transform=ax.transAxes, fontsize=7.5, color=th["muted"], va="bottom", wrap=True
        )
        ax.set_ylim(0, max(max(step[k]) for k in series) * 1.32)
        # multiples under the group labels
        for i in range(len(step["batch"])):
            m1 = step["host_ckpt"][i] / step["engine"][i]
            m2 = step["host_nockpt"][i] / step["engine"][i]
            ax.annotate(
                f"{m1:.2f}× / {m2:.2f}×",
                (i, 0),
                xytext=(0, -24),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=8.5,
                color=th["text"],
            )
        ax.text(
            0,
            -0.24,
            "× = host step time ÷ engine step time, with checkpointing / without",
            transform=ax.transAxes,
            fontsize=7.5,
            color=th["muted"],
            ha="left",
        )
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1, labelcolor=th["text"])
        fig.tight_layout()
        fig.savefig(out / f"{name}_step_{theme}.svg", facecolor=th["surface"])
        fig.savefig(out / f"{name}_step_{theme}.png", facecolor=th["surface"])
        plt.close(fig)
        # ---- sub-structures ---------------------------------------------------------------------------------------
        parts = d["parts"]
        fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=160)
        fig.patch.set_facecolor(th["surface"])
        style(ax, th)
        series = [k for k in ORDER if k in parts]
        grouped(
            ax,
            th,
            parts["names"],
            series,
            {**{k: parts[k] for k in series}, "labels": labels},
            width=0.24,
            fmt="{:.0f}",
        )
        ax.set_ylabel(f"ms per step, batch {parts['batch']}", fontsize=9)
        ax.set_title(parts["title"], loc="left", fontsize=11, color=th["text"], pad=22)
        ax.text(0, 1.015, parts["subtitle"], transform=ax.transAxes, fontsize=7.5, color=th["muted"], va="bottom")
        ax.set_ylim(0, max(v for k in series for v in parts[k] if v is not None) * 1.3)
        ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=th["text"])
        fig.tight_layout()
        fig.savefig(out / f"{name}_parts_{theme}.svg", facecolor=th["surface"])
        fig.savefig(out / f"{name}_parts_{theme}.png", facecolor=th["surface"])
        plt.close(fig)
    print("wrote", sorted(p.name for p in out.iterdir() if p.name.startswith(name)))


if __name__ == "__main__":
    main()
