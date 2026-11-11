"""Reads a step comparison against the host's own noise (docs/EQUIVALENCE.md, "Reading a comparison").

The native tests measure: `test_backward_reference` and `test_step_reference` write, per parameter, the engine-vs-host
distance of the gradient and of the step-1 update next to the engine's own yardsticks (FRT_TRAIN_GATE_CSV). This tool
adds the host's side and reads the two together. The host's side is a set of reference dumps of the same batch:

  --reference   the host's step (what the engine was compared against)
  --host-pair   the same batch with every sample doubled (--duplicate-batch): another accumulation order, nothing else
  --host-draw   the host's step with the one-code perturbation on its forward (--perturb-seed N), one dump per seed

Every host draw is a run of the reference implementation that differs from the reference by a perturbation of one bf16
code: by construction not an error. What such a run does against the reference is the control every engine number is
read against:

  population   the distribution of distance / sigma over all parameters, for the engine and for every host draw
               (a draw's sigma leaves that draw out; the engine is counted under the same yardsticks)
  tail         how many well-conditioned parameters lie beyond 2 sigma + 1e-2, for the engine and for every host draw
  leads        the engine's parameters beyond 2 sigma + 1e-2 under all yardsticks, with what the host's own draws reach
               at the same parameter
  scale        the engine-vs-host distance in units of the host's own one-code move, and the gradient norms

A lead is a place to look, not a verdict: `--summary` puts several cases side by side and shows which leads recur.

Usage:
  python tools/sigma_assess.py --reference REF --host-pair REF_DUP --host-draw REF_HP1 --host-draw REF_HP2 ...
      --gradients-csv m2.csv [--update-csv m3.csv] [--label NAME] [--json out.json] [--cache DIR] [--device cuda]
  python tools/sigma_assess.py --summary a.json b.json ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys

WELL = 0.5      # a parameter whose yardstick reaches this is noise-dominated: its gradient is noise around zero
MARGIN = 1e-2   # the absolute floor next to 2 sigma


def quantile(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def group_of(name):
    if "vision_tower" in name:
        m = re.search(r"layers\.(\d+)\.", name)
        if not m:
            return "vision embed/head"
        lo = int(m.group(1)) // 9 * 9
        return f"vision L{lo}-{lo + 8}"
    if "gemma_expert" in name:
        return "action expert"
    if "language_model" in name:
        return "language model"
    return "projections"


class Dump:
    """Parameter gradients of a reference dump, one shard in memory at a time."""

    def __init__(self, path, device):
        self.path = pathlib.Path(path)
        self.index = json.loads((self.path / "grads.index.json").read_text())
        self.meta = json.loads((self.path / "meta.json").read_text()) if (self.path / "meta.json").exists() else {}
        self.device, self.shard, self.data = device, None, None

    def grad(self, name):
        from safetensors.torch import load_file
        shard = self.index[name]
        if shard != self.shard:
            self.shard, self.data = shard, load_file(str(self.path / shard))
        return self.data[name].to(self.device).double().flatten()


def host_distances(args):
    """Per parameter: every host run against the reference (gradient and step-1 update shape), and the norms."""
    import torch
    runs = ([("pair", args.host_pair)] if args.host_pair else []) + [(f"draw{i + 1}", d) for i, d in enumerate(args.host_draw)]
    key = hashlib.sha1("|".join([args.reference] + [d for _, d in runs] + [str(args.update_eps)]).encode()).hexdigest()[:16]
    cache = pathlib.Path(args.cache) / f"sigma_assess_{key}.json" if args.cache else None
    if cache and cache.exists():
        return json.loads(cache.read_text())
    device = torch.device(args.device)
    ref = Dump(args.reference, device)
    dumps = [(tag, Dump(d, device)) for tag, d in runs]
    opt = ref.meta.get("optimizer_preset") or ref.meta.get("optimizer_defaults") or {}
    betas = opt.get("betas", (0.9, 0.95))
    eps = args.update_eps if args.update_eps > 0 else float(opt.get("eps", 1e-8)) * (1.0 - float(betas[1])) ** 0.5

    def rel(x, t):
        return float((x - t).norm()) / max(float(t.norm()), 1e-300)

    out = {"runs": [tag for tag, _ in runs], "eps": eps, "params": {}}
    for i, name in enumerate(ref.index):
        g = ref.grad(name)
        u = g / (g.abs() + eps)
        row = {"g": [], "u": [], "norm": []}
        for _, d in dumps:
            if name not in d.index:
                row["g"].append(None), row["u"].append(None), row["norm"].append(None)
                continue
            x = d.grad(name)
            row["g"].append(rel(x, g)), row["u"].append(rel(x / (x.abs() + eps), u))
            row["norm"].append(float(x.norm()) / max(float(g.norm()), 1e-300))
        out["params"][name] = row
        if (i + 1) % 200 == 0:
            print(f"  host distances: {i + 1}/{len(ref.index)} parameters", file=sys.stderr, flush=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    return out


def summarize(dist, sigma):
    ratio = [d / max(s, 1e-12) for d, s in zip(dist, sigma)]
    well = [(d, s) for d, s in zip(dist, sigma) if s < WELL]
    return dict(median=quantile(ratio, 0.5), p90=quantile(ratio, 0.9), p99=quantile(ratio, 0.99), max=max(ratio),
                beyond1=sum(d > s for d, s in zip(dist, sigma)), beyond2=sum(d > 2 * s for d, s in zip(dist, sigma)),
                tail=sum(d > 2 * s + MARGIN for d, s in well), well=len(well), n=len(dist))


def line(tag, s):
    return (f"  {tag:46s} {s['median']:6.3f} {s['p90']:6.3f} {s['p99']:6.3f} {s['max']:6.3f} | {s['beyond1']:4d} {s['beyond2']:4d} |"
            f" {s['tail']:3d} of {s['well']}")


def assess(label, kind, rows, host, engine_cols):
    """rows: the test's CSV rows; host: host_distances(); kind: 'g' (gradients) or 'u' (step-1 update)."""
    runs = host["runs"]
    draws = [i for i, tag in enumerate(runs) if tag.startswith("draw")]
    pair = [i for i, tag in enumerate(runs) if tag == "pair"]
    names = [r["name"] for r in rows if r["name"] in host["params"] and all(v is not None for v in host["params"][r["name"]][kind])]
    by = {r["name"]: r for r in rows}
    d = {n: float(by[n]["eager_rel_l2"]) for n in names}
    engine_y = {n: max(float(by[n][c]) for c in engine_cols) for n in names}          # the engine's own yardsticks
    h = {n: host["params"][n][kind] for n in names}
    pair_y = {n: max([h[n][i] for i in pair], default=0.0) for n in names}

    def sigma(leave_out=None):
        return [max([engine_y[n], pair_y[n]] + [h[n][i] for i in draws if i != leave_out]) for n in names]

    title = "gradients" if kind == "g" else "step-1 update"
    print(f"== {label}: {title}, {len(names)} parameters; yardsticks: the engine's own ({', '.join(c.replace('_rel_l2', '') for c in engine_cols)}),"
          f" {'the host pair, ' if pair else ''}{len(draws)} host one-code draw{'s' if len(draws) != 1 else ''}")
    out = dict(label=label, kind=title, parameters=len(names), host_draws=len(draws), host_pair=bool(pair))

    # ---- scale: distances by group
    print("  distance to the host, median per group:")
    norms = " | norm engine/host | norm host draw/host" if kind == "g" else ""  # a gradient norm; the update shape has none to compare
    print(f"    {'group':20s} {'n':>4s} | {'engine':>7s} | {'engine one-code':>15s} | {'host one-code':>13s} | {'host pair':>9s}{norms}")
    groups = {}
    for n in names:
        groups.setdefault(group_of(n), []).append(n)
    for g, ns in sorted(groups.items()):
        med = lambda f: quantile([f(n) for n in ns], 0.5)
        hd = med(lambda n: sum(h[n][i] for i in draws) / len(draws)) if draws else float("nan")
        row = f"    {g:20s} {len(ns):4d} | {med(lambda n: d[n]):7.4f} | {med(lambda n: float(by[n]['self_rel_l2'])):15.4f} | {hd:13.4f} | {med(lambda n: pair_y[n]):9.4f}"
        if kind == "g":
            norm_e = med(lambda n: float(by[n]["engine_norm"]) / max(float(by[n]["reference_norm"]), 1e-300))
            norm_h = med(lambda n: sum(host["params"][n]["norm"][i] for i in draws) / len(draws)) if draws else float("nan")
            row += f" | {norm_e:15.4f} | {norm_h:.4f}"
        print(row)
    if draws:
        unit = quantile([d[n] / max(sum(h[n][i] for i in draws) / len(draws), 1e-12) for n in names], 0.5)
        out["engine_over_host_one_code"] = unit
        print(f"  engine-vs-host over the host's own one-code move, median over parameters: {unit:.3f}")

    # ---- population and tail, in sigma units
    print(f"  in sigma units {'':30s} median    p90    p99    max |  >1s  >2s | beyond 2 sigma + {MARGIN:g} (well-conditioned)")
    full = sigma()
    engine_full = summarize([d[n] for n in names], full)
    print(line("engine vs host, all yardsticks", engine_full))
    out["engine"] = engine_full
    control, engine_like = [], []
    for i in draws:
        s = sigma(leave_out=i)
        control.append(summarize([h[n][i] for n in names], s))
        engine_like.append(summarize([d[n] for n in names], s))
        print(line(f"host {runs[i]} vs host, yardsticks without it", control[-1]))
        print(line("  engine vs host under the same yardsticks", engine_like[-1]))
    out["control"], out["engine_like_for_like"] = control, engine_like

    # ---- leads
    leads = []
    for n, s in zip(names, full):
        if s < WELL and d[n] > 2 * s + MARGIN:
            reach = [h[n][i] / max(max([engine_y[n], pair_y[n]] + [h[n][j] for j in draws if j != i]), 1e-12) for i in draws]
            leads.append(dict(name=n, ratio=d[n] / s, distance=d[n], sigma=s, cosine=float(by[n].get("eager_cosine", "nan")),
                              host_reach=max(reach, default=float("nan"))))
    leads.sort(key=lambda r: -r["ratio"])
    out["leads"] = leads
    if leads:
        print(f"  leads: {len(leads)} well-conditioned parameter{'s' if len(leads) != 1 else ''} beyond 2 sigma + {MARGIN:g} under all yardsticks"
              " (ratio | distance | sigma | cosine | the largest ratio a host draw reaches here):")
        for r in leads[:24]:
            print(f"    {r['ratio']:5.2f} | {r['distance']:.4f} | {r['sigma']:.4f} | {r['cosine']:.5f} | {r['host_reach']:5.2f} | {r['name']}")

    # ---- reading
    if not draws:
        out["reading"] = "not read"
        print("  reading: no host one-code draw was given, so neither the population nor the tail can be read against the host's"
              " own noise; the numbers above are a report, not an assessment")
        return out
    pop_e, pop_c = max(s["median"] for s in engine_like), max(s["median"] for s in control)
    tail_e, tail_c = max(s["tail"] for s in engine_like), max(s["tail"] for s in control)
    population = pop_e <= pop_c
    tail = tail_e <= tail_c
    out.update(population=dict(engine=pop_e, control=pop_c, within=population), tail=dict(engine=tail_e, control=tail_c, within=tail))
    print(f"  population: the engine's median {pop_e:.3f} sigma against {pop_c:.3f} for a host one-code draw:"
          f" {'no further from the host than the host is from itself' if population else 'FURTHER from the host than the host is from itself'}")
    print(f"  tail: {tail_e} parameter{'s' if tail_e != 1 else ''} beyond for the engine against up to {tail_c} for a host one-code draw:"
          f" {'no more than the host against itself' if tail else 'more than the host against itself'}")
    if not population:
        out["reading"] = "inconsistent"
        print("  reading: the engine as a whole differs from the host by more than a one-code perturbation moves the host. That is"
              " not accumulation-order noise: look for an arithmetic difference before anything else")
    elif not tail or leads:
        out["reading"] = "consistent, with leads"
        print("  reading: consistent with the host's own noise as a population; the leads above are places to look (do they recur on"
              " other batches, which side is nearer the fp32 gradient), not errors by themselves")
    else:
        out["reading"] = "consistent"
        print("  reading: consistent with the host's own noise")
    return out


def summary(paths):
    """The cases side by side, the leads that recur, and the receipt line. The line restates the readings; it is not a
    verdict: population_within_host is true when every case's engine population is no further from the host than a host
    one-code draw is, and recurring_leads counts the parameters that are leads in more than one case."""
    cases = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    batches, draws, within, recurring_total = set(), [], True, set()
    for title in ("gradients", "step-1 update"):
        sel = [c for case in cases for c in case if c["kind"] == title]
        if not sel:
            continue
        print(f"== {title}: {len(sel)} cases")
        print(f"  {'case':22s} | engine median, p99, max (sigma) | host draw median (max over draws) | engine / host one-code | tail: engine, host draws | leads | reading")
        for c in sel:
            ctl = max((s["median"] for s in c["control"]), default=float("nan"))
            tails = ",".join(str(s["tail"]) for s in c["control"]) or "-"
            print(f"  {c['label']:22s} | {c['engine']['median']:.3f} {c['engine']['p99']:.3f} {c['engine']['max']:.3f} | {ctl:.3f} |"
                  f" {c.get('engine_over_host_one_code', float('nan')):.3f} | {c['engine']['tail']}, [{tails}] | {len(c['leads'])} | {c['reading']}")
        seen = {}
        for c in sel:
            for r in c["leads"]:
                seen.setdefault(r["name"], []).append((c["label"], r["ratio"]))
        recurring = {n: v for n, v in seen.items() if len(v) > 1}
        recurring_total |= {(title, n) for n in recurring}
        for c in sel:
            batches.add(c["label"])
            draws.append(c.get("host_draws", 0))
            within = within and bool(c.get("population", {}).get("within", False))
        print(f"  leads: {len(seen)} distinct parameters over {len(sel)} cases; in more than one case: {len(recurring)}")
        for n, v in sorted(recurring.items(), key=lambda kv: -len(kv[1])):
            print(f"    {len(v)} cases ({', '.join(f'{l} {r:.2f}' for l, r in v)})  {n}")
        kinds = {}
        for n in seen:
            m = re.search(r"layers\.\d+\.(.*)$", n)
            kinds.setdefault((group_of(n).split(" L")[0], m.group(1) if m else n.rsplit(".", 2)[-2] + "." + n.rsplit(".", 1)[-1]), []).append(n)
        for (g, leaf), ns in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            print(f"    {len(ns):3d} x {g}: {leaf}")
    print(f"verifier sigma: batches={len(batches)} host_draws={min(draws, default=0)} "
          f"population_within_host={'true' if within and batches else 'false'} recurring_leads={len(recurring_total)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference")
    ap.add_argument("--host-pair", default="")
    ap.add_argument("--host-draw", action="append", default=[])
    ap.add_argument("--gradients-csv", default="")
    ap.add_argument("--update-csv", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="", help="write the readings and the leads here (the input of --summary)")
    ap.add_argument("--cache", default="", help="directory for the host distances (reading ten dumps takes minutes)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--update-eps", type=float, default=0.0, help="eps sqrt(1 - beta2) of the update shape g / (|g| + eps'); default: from the dump's meta")
    ap.add_argument("--summary", nargs="+", default=[])
    args = ap.parse_args()
    if args.summary:
        return summary(args.summary)
    if not args.reference or not (args.gradients_csv or args.update_csv):
        ap.error("--reference and at least one of --gradients-csv / --update-csv are required")
    host = host_distances(args)
    label = args.label or pathlib.Path(args.reference).name
    results = []
    if args.gradients_csv:
        results.append(assess(label, "g", list(csv.DictReader(open(args.gradients_csv))), host, ("self_rel_l2", "algo_rel_l2")))
    if args.update_csv:
        results.append(assess(label, "u", list(csv.DictReader(open(args.update_csv))), host, ("self_rel_l2",)))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results))


if __name__ == "__main__":
    sys.exit(main())
