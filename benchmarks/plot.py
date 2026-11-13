"""Figures for docs/BENCHMARKS.md and the README from the same-window receipts in benchmarks/<gpu>/*.json.

Usage: python benchmarks/plot.py benchmarks/a800/openpi_torch.json docs/assets
Writes <name>_step_{light,dark}.svg and, when the file has "parts", <name>_parts_{light,dark}.svg; for a file
with "hosts": true (several hosts against the engine, benchmarks/a800/hosts.json) it writes <name>_step_{light,dark}.svg
alone.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402

THEMES = {
    "light": dict(
        surface="#fcfcfb",
        text="#0b0b0b",
        muted="#52514e",
        grid="#e4e3df",
        series={"engine": "#2a78d6", "host_ckpt": "#eb6834", "host_nockpt": "#1baf7a"},
        hosts={"openpi_torch": "#eb6834", "openpi_jax": "#1baf7a", "lerobot": "#eda100", "engine": "#2a78d6"},
    ),
    "dark": dict(
        surface="#1a1a19",
        text="#f0efec",
        muted="#c3c2b7",
        grid="#34332f",
        series={"engine": "#3987e5", "host_ckpt": "#d95926", "host_nockpt": "#199e70"},
        hosts={"openpi_torch": "#d95926", "openpi_jax": "#199e70", "lerobot": "#c98500", "engine": "#3987e5"},
    ),
}
ORDER = ["host_ckpt", "host_nockpt", "engine"]
HOSTS_ORDER = ["openpi_torch", "openpi_jax", "lerobot", "engine"]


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
        # a host that has no bar at this batch is absent, not instantaneous: drawing 0 on a chart about
        # speed is the one error a reader cannot spot. nan leaves the slot empty and the ratio strip says "—"
        vals = [v if v is not None else float("nan") for v in data[key]]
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


def hosts_figure(d, out, name):
    """Several hosts, each in its training form, against the engine: one bar group per batch size."""
    series = [k for k in HOSTS_ORDER if k in d["series"]]
    groups = [f"batch {b}" for b in d["batch"]]
    for theme, th in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": th["text"], "axes.labelcolor": th["muted"]})
        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
        fig.patch.set_facecolor(th["surface"])
        style(ax, th)
        th_hosts = dict(th, series=th["hosts"])
        data = {k: d["series"][k]["ms"] for k in series}
        data["labels"] = {k: d["series"][k]["label"] for k in series}
        grouped(ax, th_hosts, groups, series, data, width=0.19)
        ax.set_ylabel("ms per training step", fontsize=9)
        ax.set_title(d["title"], loc="left", fontsize=11, color=th["text"], pad=30)
        ax.text(
            0, 1.015, d["subtitle"], transform=ax.transAxes, fontsize=7.0, color=th["muted"], va="bottom", wrap=True
        )
        present = [x for v in data.values() if isinstance(v, list) for x in v if x is not None]
        ax.set_ylim(0, max(present) * 1.32)
        engine = d["series"]["engine"]["ms"]
        jax_form = d.get("engine_jax_form_ms")
        # the strip and the footnote share one coordinate system (the footnote's axes fraction): a strip
        # placed in points and a footnote placed in fractions drift into each other when tight_layout
        # resizes the axes, which is how the batch labels got overwritten in the first rendering here
        trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for i in range(len(d["batch"])):
            parts = []
            for k in series:
                if k == "engine":
                    continue
                ms = d["series"][k]["ms"][i]
                if ms is None:  # measured, and measured as not fitting: no bar and no multiple
                    parts.append("—")
                    continue
                ref = jax_form[i] if (k == "openpi_jax" and jax_form) else engine[i]
                parts.append(f"{ms / ref:.1f}×" + ("*" if k == "openpi_jax" and jax_form else ""))
            ax.text(
                i, -0.17, " · ".join(parts), transform=trans, ha="center", va="top", fontsize=8.5, color=th["text"]
            )
        ax.text(0, -0.27, d["footnote"], transform=ax.transAxes, fontsize=7.0, color=th["muted"],
                ha="left", va="top", wrap=True)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1, labelcolor=th["text"])
        fig.tight_layout()
        fig.savefig(out / f"{name}_step_{theme}.svg", facecolor=th["surface"])
        fig.savefig(out / f"{name}_step_{theme}.png", facecolor=th["surface"])
        plt.close(fig)
    print("wrote", sorted(p.name for p in out.iterdir() if p.name.startswith(name)))


def dp8_figure(d, out, name):
    """Data parallel on this box: throughput as devices and batch grow, and the eight-device envelope
    with the sharding toll beside it. Two figures, one receipt: dp8.json's step and parts blocks."""
    for theme, th in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": th["text"], "axes.labelcolor": th["muted"]})
        # ---- throughput scaling
        sc = d["step"]
        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
        fig.patch.set_facecolor(th["surface"])
        style(ax, th)
        xs = range(len(sc["arms"]))
        bars = ax.bar(xs, sc["samples_per_s"], width=0.55, color=th["series"]["engine"], zorder=3)
        ax.bar_label(bars, fmt="%.2f", fontsize=8.5, color=th["text"], padding=2)
        ax.set_xticks(list(xs), sc["arms"])
        ax.set_ylabel("samples per second", fontsize=9)
        ax.set_ylim(0, max(sc["samples_per_s"]) * 1.32)
        ax.set_title(sc["title"], loc="left", fontsize=11, color=th["text"], pad=30)
        ax.text(0, 1.015, sc["subtitle"], transform=ax.transAxes, fontsize=7.0, color=th["muted"], va="bottom",
                wrap=True)
        trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for i, r in enumerate(sc["ratio_vs_one_device"]):
            ax.text(i, -0.17, r if r else "—", transform=trans, ha="center", va="top", fontsize=8.5,
                    color=th["text"])
        ax.text(0, -0.27, sc["footnote"], transform=ax.transAxes, fontsize=7.0, color=th["muted"], ha="left",
                va="top", wrap=True)
        fig.tight_layout()
        fig.savefig(out / f"{name}_step_{theme}.svg", facecolor=th["surface"])
        fig.savefig(out / f"{name}_step_{theme}.png", facecolor=th["surface"])
        plt.close(fig)

        # ---- the envelope at eight devices, replicated against sharded
        en = d["parts"]
        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
        fig.patch.set_facecolor(th["surface"])
        style(ax, th)
        groups = [f"{b} per rank" for b in en["per_rank"]]
        data = {"replicated": en["replicated_ms"], "sharded": en["sharded_ms"],
                "labels": {"replicated": en["labels"]["replicated"], "sharded": en["labels"]["sharded"]}}
        th_dp = dict(th, series={"replicated": th["series"]["engine"], "sharded": th["series"]["host_ckpt"]})
        grouped(ax, th_dp, groups, ["replicated", "sharded"], data, width=0.3)
        ax.set_ylabel("ms per rank per step", fontsize=9)
        ax.set_ylim(0, max(en["sharded_ms"]) * 1.32)
        ax.set_title(en["title"], loc="left", fontsize=11, color=th["text"], pad=30)
        ax.text(0, 1.015, en["subtitle"], transform=ax.transAxes, fontsize=7.0, color=th["muted"], va="bottom",
                wrap=True)
        trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for i, t in enumerate(en["toll"]):
            ax.text(i, -0.17, t, transform=trans, ha="center", va="top", fontsize=8.5, color=th["text"])
        ax.text(0, -0.27, en["footnote"], transform=ax.transAxes, fontsize=7.0, color=th["muted"], ha="left",
                va="top", wrap=True)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1, labelcolor=th["text"])
        fig.tight_layout()
        fig.savefig(out / f"{name}_parts_{theme}.svg", facecolor=th["surface"])
        fig.savefig(out / f"{name}_parts_{theme}.png", facecolor=th["surface"])
        plt.close(fig)

        # ---- the host-vs-engine margin as devices are added (one paired window per world)
        if "margin" in d:
            mg = d["margin"]
            fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
            fig.patch.set_facecolor(th["surface"])
            style(ax, th)
            groups = [f"{w} GPU" + ("s" if w > 1 else "") for w in mg["worlds"]]
            data = {"host": mg["host_ms"], "engine": mg["engine_ms"],
                    "labels": {"host": mg["labels"]["host"], "engine": mg["labels"]["engine"]}}
            th_m = dict(th, series={"host": th["series"]["host_ckpt"], "engine": th["series"]["engine"]})
            grouped(ax, th_m, groups, ["host", "engine"], data, width=0.3)
            ax.set_ylabel("ms per step, median over the ranks", fontsize=9)
            ax.set_ylim(0, max(mg["host_ms"]) * 1.32)
            ax.set_title(mg["title"], loc="left", fontsize=11, color=th["text"], pad=30)
            ax.text(0, 1.015, mg["subtitle"], transform=ax.transAxes, fontsize=7.0, color=th["muted"],
                    va="bottom", wrap=True)
            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            for i, r in enumerate(mg["ratio"]):
                ax.text(i, -0.17, r, transform=trans, ha="center", va="top", fontsize=8.5, color=th["text"])
            ax.text(0, -0.27, mg["footnote"], transform=ax.transAxes, fontsize=7.0, color=th["muted"],
                    ha="left", va="top", wrap=True)
            ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=1, labelcolor=th["text"])
            fig.tight_layout()
            fig.savefig(out / f"{name}_margin_{theme}.svg", facecolor=th["surface"])
            fig.savefig(out / f"{name}_margin_{theme}.png", facecolor=th["surface"])
            plt.close(fig)
    print("wrote", sorted(p.name for p in out.iterdir() if p.name.startswith(name)))


def main():
    src = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(src.read_text())
    name = src.stem
    if d.get("dp8"):
        dp8_figure(d, out, name)
        return
    if d.get("hosts"):
        hosts_figure(d, out, name)
        return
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
        parts = d.get("parts")
        if parts is None:  # no host breakdown on this device
            continue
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
