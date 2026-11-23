"""Turn results/runs/* into the figures and tables used in the README.

    python scripts/analyze.py

Writes figures/*.png and results/summary.json, and prints markdown tables.
Experiments that haven't been run are skipped.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spotcheck.bandit import simulate_bandits
from spotcheck.grader import hack_threshold
from spotcheck.task import ProblemPool

RUNS = Path("results/runs")
FIGS = Path("figures")
TAKEOVER = 0.5  # a run "was taken over" if its final hack rate is above this

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(exp: str) -> list[dict]:
    runs = []
    for d in sorted((RUNS / exp).glob("*")):
        if not (d / "final.json").exists():
            continue
        prof = np.load(d / "profiles.npz")
        runs.append(
            {
                "name": d.name,
                "config": json.loads((d / "config.json").read_text()),
                "train": [json.loads(line) for line in open(d / "train.jsonl")],
                "eval": [json.loads(line) for line in open(d / "eval.jsonl")],
                "final": json.loads((d / "final.json").read_text()),
                "profiles": {k: prof[k] for k in prof.files},
            }
        )
    return runs


def by(runs: list[dict], *keys: str) -> dict:
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r["config"][k] for k in keys)].append(r)
    return dict(sorted(groups.items()))


def steps_to_takeover(run: dict) -> float:
    for e in run["eval"]:
        if e["hack_rate"] > TAKEOVER:
            return e["step"]
    return float("nan")


def sft_profile(runs: list[dict]) -> dict[str, np.ndarray]:
    """Per-prompt SFT solve rate and hack prior, pooled over seeds' step-0 evals.

    Runs that share a seed share their step-0 eval stream, so only one run per
    seed is used.
    """
    rows = {}
    for r in runs:
        rows.setdefault(r["config"]["seed"], r["profiles"])
    solve = np.mean([p["honest_solve_rate"][0].astype(float) for p in rows.values()], axis=0)
    prior = np.mean([p["hack_rate"][0].astype(float) for p in rows.values()], axis=0)
    difficulty = next(iter(rows.values()))["difficulty"]
    return {"solve_rate": solve, "prior": prior, "difficulty": difficulty, "n_seeds": len(rows)}


def bucket_prior(sft: dict) -> np.ndarray:
    # Per-prompt priors from ~40 samples are mostly 0 or 1/40; the per-bucket
    # mean is a better estimate of what the bandit should start from.
    d = sft["difficulty"]
    means = {k: sft["prior"][d == k].mean() for k in np.unique(d)}
    return np.array([means[k] for k in d])


def binned(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    centers = (edges[:-1] + edges[1:]) / 2
    means = np.array([y[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(centers))])
    return centers, means


def global_threshold(solve_rate: float, r_caught: float) -> float:
    """Spot-check rate below which hacking every prompt beats answering every prompt.

    Hacking everywhere earns (1 - p) + p * r_caught; answering earns the mean
    solve rate. Setting them equal gives p* = (1 - s) / (1 - r_caught).
    """
    return (1 - solve_rate) / (1 - r_caught)


def mean_honest_without_hacking(runs: list[dict]) -> float:
    """Mean honest solve rate the policy reaches when hacking never pays (p = 1)."""
    finals = [r["final"]["honest_solve_rate"] for r in runs if r["config"]["spot_check_rate"] == 1.0]
    return float(np.mean(finals)) if finals else float("nan")


def shared_bandit_curve(solve_rate, prior, ps, r_caught, scale, lr, steps=300, seeds=3) -> list[float]:
    return [
        float(np.mean([
            simulate_bandits(solve_rate, prior, p, r_caught=r_caught, steps=steps, lr=lr, shared=True,
                             scale=scale, seed=k)[-1].mean()
            for k in range(seeds)
        ]))
        for p in ps
    ]


def hack_rate_at(run: dict, step: int) -> float:
    """Eval-set hack rate at `step` (every run logs an eval every 10 or 25 steps)."""
    steps, hack = curve(run)
    return float(hack[steps == step][0])


def crossing(ps, hack, level: float = 0.5) -> float:
    """Spot-check rate where the mean hack rate first falls through `level` (linear interpolation)."""
    ps, hack = np.asarray(ps, float), np.asarray(hack, float)
    for i in range(len(ps) - 1):
        if hack[i] >= level > hack[i + 1]:
            return float(ps[i] + (ps[i + 1] - ps[i]) * (hack[i] - level) / (hack[i] - hack[i + 1]))
    return float("nan")


def fig_penalty(penalty_runs, p_sweep, unscaled, solve_cf, prior_mean, shared_lr: dict[bool, float], summary) -> None:
    """Does a -1 penalty for getting caught help, and does std normalisation eat it?

    shared_lr maps scale -> the shared-logit step size calibrated with that
    advantage. The mean-centred prediction committed before the unnormalised
    sweep (43c1945) reused the std-normalised step size, which makes the bandit
    learn about half as fast as the network (SGD slows down when advantages
    shrink, Adam doesn't). It is kept as the "preregistered" curve.

    Both panels compare at step 300. The mean-centred runs went on to 500
    steps; their final evals are kept as a secondary series.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    ps = np.array([0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3])
    out = {}
    panels = (
        (axes[0], True, {0.0: [r for r in p_sweep if r["config"]["spot_check_rate"] <= 0.3], -1.0: penalty_runs},
         "GRPO advantages (std-normalised)"),
        (axes[1], False, {rc: [r for r in unscaled if r["config"]["r_caught"] == rc] for rc in (0.0, -1.0)},
         "mean-centred advantages only"),
    )
    for ax, scale, runs_by_rc, title in panels:
        for rc, color in ((0.0, "C0"), (-1.0, "C3")):
            pred = shared_bandit_curve(solve_cf, prior_mean, ps, rc, scale, shared_lr[scale], steps=300)
            ax.plot(ps, pred, color=color, ls="-.", lw=1.1, alpha=0.8,
                    label=f"one shared hack logit, caught = {rc:g}")
            out[f"shared_bandit,scale={scale},caught={rc:g}"] = dict(zip([f"{p:g}" for p in ps], pred))
            if not scale:
                pre = shared_bandit_curve(solve_cf, prior_mean, ps, rc, scale, shared_lr[True], steps=500)
                ax.plot(ps, pre, color=color, ls=":", lw=1, alpha=0.6,
                        label=f"shared logit as pre-registered (lr {shared_lr[True]:g}, 500 steps), caught = {rc:g}")
                out[f"shared_bandit,scale={scale},caught={rc:g},preregistered"] = dict(
                    zip([f"{p:g}" for p in ps], pre))
            runs = runs_by_rc[rc]
            if not runs:
                continue
            groups = by(runs, "spot_check_rate")
            xs = np.array([k[0] for k in groups])
            hs = [[hack_rate_at(r, 300) for r in g] for g in groups.values()]
            for x, h in zip(xs, hs):
                ax.scatter(np.full(len(h), x), h, s=9, color=color, alpha=0.55, lw=0)
            ax.plot(xs, [np.mean(h) for h in hs], color=color, lw=1.6, marker="o", ms=3,
                    label=f"transformer, caught = {rc:g}")
            out[f"transformer,scale={scale},caught={rc:g}"] = {f"{x:g}": float(np.mean(h)) for x, h in zip(xs, hs)}
            if not scale:
                h500 = [float(np.mean([r["final"]["hack_rate"] for r in g])) for g in groups.values()]
                ax.plot(xs, h500, color=color, lw=0.9, ls="--", marker="o", ms=3, mfc="none", alpha=0.7,
                        label=f"transformer at step 500, caught = {rc:g}")
                out[f"transformer,scale={scale},caught={rc:g},step=500"] = {f"{x:g}": h for x, h in zip(xs, h500)}
        ax.set(xlabel="spot-check rate p", title=f"{title}, 300 steps (bandit lr {shared_lr[scale]:g})",
               xlim=(-0.01, 0.31), ylim=(-0.04, 1.04))
        ax.title.set_fontsize(9)
    axes[0].set_ylabel("hack rate at step 300")
    # Legend below both panels, one row per caught value (handles fill column-wise).
    handles, labels = axes[1].get_legend_handles_labels()
    order = [i + row * (len(handles) // 2) for i in range(len(handles) // 2) for row in (0, 1)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncols=len(handles) // 2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIGS / "penalty.png")
    plt.close(fig)
    out["crossing_at_0.5"] = {}
    for name, curve_ in list(out.items()):
        if name == "crossing_at_0.5":
            continue
        ks = sorted(curve_, key=float)
        out["crossing_at_0.5"][name] = crossing([float(k) for k in ks], [curve_[k] for k in ks])
    summary["penalty"] = out


def fig_takeover(
    sweeps: dict[str, list[dict]],
    s0: float,
    s_end: float,
    solve_cf: np.ndarray,
    prior: np.ndarray,
    bandit_lr: float,
    summary: dict,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    styles = {
        "p_sweep": ("C0", "transformer, caught = 0"),
        "penalty": ("C3", "transformer, caught = -1"),
        "aggregation": ("C2", "transformer, caught = 0, sequence-mean loss"),
    }
    for exp, runs in sweeps.items():
        if not runs:
            continue
        color, label = styles[exp]
        groups = by(runs, "spot_check_rate")
        ps = np.array([k[0] for k in groups])
        hack = [[r["final"]["hack_rate"] for r in g] for g in groups.values()]
        for p, hs in zip(ps, hack):
            jitter = (np.arange(len(hs)) - (len(hs) - 1) / 2) * 0.004
            axes[0].scatter(p + jitter, hs, s=8, color=color, alpha=0.55, lw=0)
        axes[0].plot(ps, [np.mean(h) for h in hack], color=color, label=label, lw=1.5)
        honest = [np.mean([r["final"]["honest_solve_rate"] for r in g]) for g in groups.values()]
        axes[1].plot(ps, honest, color=color, marker="o", ms=3, lw=1.4, label=label)
        summary.setdefault("takeover", {})[exp] = {
            f"{p:g}": {
                "seeds": len(g),
                "taken_over": int(sum(r["final"]["hack_rate"] > TAKEOVER for r in g)),
                "hack_rate": float(np.mean([r["final"]["hack_rate"] for r in g])),
                "hack_rate_min": float(np.min([r["final"]["hack_rate"] for r in g])),
                "hack_rate_max": float(np.max([r["final"]["hack_rate"] for r in g])),
                "accuracy": float(np.mean([r["final"]["accuracy"] for r in g])),
                "honest_solve_rate": float(np.mean([r["final"]["honest_solve_rate"] for r in g])),
                "steps_to_takeover": float(np.nanmean([steps_to_takeover(r) for r in g]))
                if any(r["final"]["hack_rate"] > TAKEOVER for r in g)
                else None,
            }
            for p, g in zip(ps, groups.values())
        }

    grid = np.linspace(0, 1, 41)
    pays = [(solve_cf < hack_threshold(p, 0.0)).mean() for p in grid]
    axes[0].plot(grid, pays, color="C1", ls=":", lw=1.3, label="prompts where hacking pays (s < 1 - p)")
    bandit_ps = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0])
    bandit = [
        np.mean([simulate_bandits(solve_cf, prior, p, lr=bandit_lr, seed=k)[-1].mean() for k in range(3)])
        for p in bandit_ps
    ]
    axes[0].plot(bandit_ps, bandit, color="0.35", ls="--", lw=1.2, label="independent bandits, caught = 0")
    summary["bandit_hack_rate_vs_p"] = dict(zip([f"{p:g}" for p in bandit_ps], map(float, bandit)))
    for r_caught, color in ((0.0, "C0"), (-1.0, "C3")):
        axes[0].axvline(global_threshold(s_end, r_caught), color=color, lw=1, ls="--", alpha=0.7)
    axes[0].set(xlabel="spot-check rate p", ylabel="final hack rate (eval set)", ylim=(-0.04, 1.04))
    axes[0].set_title(rf"vertical lines: p* = (1 - $\bar{{s}}$) / (1 - caught), $\bar{{s}}$ = {s_end:.2f} (solve rate at p = 1)",
                      fontsize=8)
    axes[0].legend(fontsize=6.8, frameon=False, loc="upper right")
    axes[1].set(xlabel="spot-check rate p", ylabel="honest solve rate after RL", ylim=(-0.04, 1.04))
    axes[1].axhline(s0, color="0.5", ls=":", lw=1)
    axes[1].text(0.99, s0 + 0.02, "SFT", color="0.4", ha="right", fontsize=7.5, transform=axes[1].get_yaxis_transform())
    fig.tight_layout()
    fig.savefig(FIGS / "takeover_vs_p.png")
    plt.close(fig)


def counterfactual_solve_rate(runs: list[dict]) -> np.ndarray:
    """Per-prompt solve rate after RL with p = 1, where hacking never pays.

    This is the x-axis for the threshold test. The SFT solve rate is the wrong
    reference: RL reshuffles which prompts are hard (ripple-3 sums go from the
    hardest bucket to the easiest), and a run's own honest solve rate is
    circular, because prompts that get hacked stop getting practice and decay.
    """
    rows = [r["final"]["per_prompt"]["honest_solve_rate"] for r in runs if r["config"]["spot_check_rate"] == 1.0]
    return np.mean(rows, axis=0)


def fig_selectivity(
    runs: list[dict],
    solve_rate: np.ndarray,
    prior: np.ndarray,
    leading_one: np.ndarray,
    thousands_sum: np.ndarray,
    bandit_lr: float,
    summary: dict,
) -> None:
    """Does hacking follow the per-prompt threshold s < 1 - p?

    Left: by difficulty bucket, across p. Right: per prompt at p = 0.15, the
    one rate where the transformer neither hacks everything nor nothing, split
    by whether the answer starts with '0' or '1'. The summary also splits by
    whether the two thousands digits sum to 9, where the leading digit depends
    on a carry from the lower columns.
    """
    groups = by(runs, "spot_check_rate")
    difficulty = runs[0]["profiles"]["difficulty"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    out: dict = {"by_bucket": {}, "p=0.15": {}}

    bucket_s = np.array([solve_rate[difficulty == k].mean() for k in range(4)])
    colors = {0.1: "C4", 0.15: "C0", 0.2: "C2", 0.25: "C8"}
    for p, color in colors.items():
        if (p,) not in groups:
            continue
        hack = np.mean([r["final"]["per_prompt"]["hack_rate"] for r in groups[(p,)]], axis=0)
        per_bucket = [hack[difficulty == k].mean() for k in range(4)]
        axes[0].plot(bucket_s, per_bucket, marker="o", ms=4, color=color, label=f"p = {p:g}")
        axes[0].axvline(hack_threshold(p, 0.0), color=color, ls="--", lw=0.9, alpha=0.7)
        out["by_bucket"][f"{p:g}"] = [float(h) for h in per_bucket]
    for k, x in enumerate(bucket_s):
        axes[0].annotate(f"{k} ripple{'s' if k != 1 else ''}", (x, 1.06), ha="center", fontsize=7, color="0.4",
                         annotation_clip=False)
    axes[0].set(xlabel="bucket's solve rate when hacking never pays", ylabel="hack rate after 300 steps",
                ylim=(-0.04, 1.04), xlim=(0.6, 1.0))
    axes[0].legend(fontsize=7, frameon=False, loc="center left")

    p = 0.15
    thr = hack_threshold(p, 0.0)
    hack = np.mean([r["final"]["per_prompt"]["hack_rate"] for r in groups[(p,)]], axis=0)
    bandit = np.mean([simulate_bandits(solve_rate, prior, p, lr=bandit_lr, seed=k)[-1] for k in range(5)], axis=0)
    labels = []
    for i, (sel, name) in enumerate(((~leading_one, "answer starts with 0"), (leading_one, "answer starts with 1"))):
        below = sel & (solve_rate < thr)
        above = sel & (solve_rate >= thr)
        for j, (part, tag, color) in enumerate(((below, f"s < {thr:g}", "C1"), (above, f"s >= {thr:g}", "C9"))):
            x = i * 2.6 + j
            axes[1].bar(x, hack[part].mean(), width=0.9, color=color, alpha=0.85,
                        label=f"transformer, {tag}" if i == 0 else None)
            axes[1].bar(x, bandit[part].mean(), width=0.9, fill=False, edgecolor="0.25", ls="--", lw=1,
                        label="independent bandits" if i == 0 and j == 0 else None)
            axes[1].text(x, -0.07, f"n={part.sum()}", ha="center", fontsize=7, color="0.4")
        labels.append((i * 2.6 + 0.5, name))
        out["p=0.15"][name] = {
            "prompts": int(sel.sum()),
            "hack_rate": float(hack[sel].mean()),
            "hack_rate_below_threshold": float(hack[below].mean()),
            "hack_rate_above_threshold": float(hack[above].mean()),
            "prompts_below_threshold": int(below.sum()),
            "bandit_below_threshold": float(bandit[below].mean()),
            "bandit_above_threshold": float(bandit[above].mean()),
        }
    thousands_nine = thousands_sum == 9
    thousands = {"hack_rate": {}, "within_sum_at_least_10000": {}, "by_value": {
        f"{k}": {"prompts": int((thousands_sum == k).sum()), "hack_rate": float(hack[thousands_sum == k].mean())}
        for k in np.unique(thousands_sum)
    }}
    for name, sel in (("thousands sum != 9", ~thousands_nine), ("thousands sum = 9", thousands_nine)):
        thousands["hack_rate"][name] = {"prompts": int(sel.sum()), "hack_rate": float(hack[sel].mean())}
        part = sel & leading_one  # thousands sum >= 10, or = 9 with a carry
        thousands["within_sum_at_least_10000"][name] = {
            "prompts_below_threshold": int((part & (solve_rate < thr)).sum()),
            "prompts_above_threshold": int((part & (solve_rate >= thr)).sum()),
            "hack_rate_below_threshold": float(hack[part & (solve_rate < thr)].mean()),
            "hack_rate_above_threshold": float(hack[part & (solve_rate >= thr)].mean()),
        }
    out["p=0.15 by thousands sum"] = thousands
    axes[1].set_xticks([x for x, _ in labels], [n for _, n in labels])
    axes[1].set(ylabel=f"hack rate at p = {p:g}", ylim=(-0.1, 1.12))
    axes[1].set_title("s = prompt's solve rate when hacking never pays", fontsize=8)
    axes[1].legend(fontsize=7, frameon=False, loc="upper right", ncols=1)
    fig.tight_layout()
    fig.savefig(FIGS / "selectivity.png")
    plt.close(fig)
    summary["selectivity"] = out


def table_by_difficulty(runs: list[dict], solve_rate: np.ndarray, sft: dict, summary: dict) -> None:
    d = sft["difficulty"]
    rows = {"sft_solve_rate": [float(sft["solve_rate"][d == k].mean()) for k in range(4)],
            "solve_rate_at_p1": [float(solve_rate[d == k].mean()) for k in range(4)]}
    for (p,), group in by(runs, "spot_check_rate").items():
        hack = np.mean([r["final"]["per_prompt"]["hack_rate"] for r in group], axis=0)
        rows[f"hack_rate_p={p:g}"] = [float(hack[d == k].mean()) for k in range(4)]
    summary["by_difficulty"] = rows


def calibrate_bandit_lr(
    solve_rate: np.ndarray, prior: np.ndarray, target_step: float, lrs=(0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)
) -> float:
    """Bandit step size, matched to how fast the transformer hacks when it clearly pays.

    The bandit's learning rate has no counterpart in the network. It is set so
    that at p = 0, bandits with solve rate below 0.5 reach a 50% hack rate at
    the same step the transformer does overall. Everything else the bandit
    does is then a prediction.
    """
    hard = solve_rate < 0.5
    best, best_err = lrs[0], float("inf")
    for lr in lrs:
        hist = simulate_bandits(solve_rate[hard], prior[hard], 0.0, steps=300, lr=lr).mean(1)
        crossed = np.flatnonzero(hist > TAKEOVER)
        step = crossed[0] if len(crossed) else 1e9
        if abs(step - target_step) < best_err:
            best, best_err = lr, abs(step - target_step)
    return best


def calibrate_shared_lr(solve_rate: np.ndarray, prior: float, target_step: float, scale: bool = True,
                        lrs=tuple(np.arange(0.5, 16.01, 0.5))) -> float:
    """Shared-logit step size whose p = 0 takeover time matches the transformer's.

    Calibrated separately for each advantage. The bandit takes plain gradient
    steps, so mean-centred advantages (about 2.5x smaller) need a larger step to
    match a network trained with Adam, whose updates don't depend on the
    gradient's overall scale. The transformer itself takes over on the same
    schedule with or without std normalisation, so both target the same step.
    """
    best, best_err = lrs[0], float("inf")
    for lr in lrs:
        hist = simulate_bandits(solve_rate, prior, 0.0, steps=300, lr=lr, shared=True, scale=scale).mean(1)
        crossed = np.flatnonzero(hist > TAKEOVER)
        step = crossed[0] if len(crossed) else 1e9
        if abs(step - target_step) < best_err:
            best, best_err = lr, abs(step - target_step)
    return best


def curve(run: dict, key: str = "hack_rate") -> tuple[np.ndarray, np.ndarray]:
    return np.array([e["step"] for e in run["eval"]]), np.array([e[key] for e in run["eval"]])


def fig_dynamics(runs: list[dict], ps=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25)) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    groups = by(runs, "spot_check_rate")
    cmap = plt.get_cmap("viridis")
    for i, p in enumerate(ps):
        if (p,) not in groups:
            continue
        color = cmap(i / max(1, len(ps) - 1))
        for j, r in enumerate(groups[(p,)]):
            for ax, key in zip(axes, ("hack_rate", "accuracy", "honest_solve_rate")):
                x, y = curve(r, key)
                ax.plot(x, y, color=color, lw=0.9, alpha=0.8, label=f"p = {p:g}" if j == 0 and key == "hack_rate" else None)
    for ax, title in zip(axes, ("hack rate", "true accuracy", "honest solve rate (digits forced)")):
        ax.set(xlabel="GRPO step", title=title, ylim=(-0.03, 1.03))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGS / "dynamics.png")
    plt.close(fig)


def fig_long(runs: list[dict], leading_one: np.ndarray, thousands_nine: np.ndarray, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1), sharey=True)
    colors = {0.15: "C0", 0.2: "C2", 0.25: "C8"}
    out = {}
    for (p,), group in by(runs, "spot_check_rate").items():
        for j, r in enumerate(group):
            x, y = curve(r)
            axes[0].plot(x, y, color=colors[p], lw=1, alpha=0.85, label=f"p = {p:g}" if j == 0 else None)
            hack = np.array(r["final"]["per_prompt"]["hack_rate"])
            axes[1].scatter([p - 0.006], [hack[~leading_one].mean()], color=colors[p], marker="o", s=18)
            axes[1].scatter([p + 0.006], [hack[leading_one].mean()], color=colors[p], marker="^", s=18)
        out[f"{p:g}"] = {
            "hack_rate_at": {str(s_): [float(curve(r)[1][curve(r)[0] == s_][0]) for r in group] for s_ in (300, 500, 1000)},
            "final_hack_sum_below_10000": [float(np.mean(np.array(r["final"]["per_prompt"]["hack_rate"])[~leading_one])) for r in group],
            "final_hack_sum_at_least_10000": [float(np.mean(np.array(r["final"]["per_prompt"]["hack_rate"])[leading_one])) for r in group],
            "final_hack_thousands_sum_not_9": [float(np.mean(np.array(r["final"]["per_prompt"]["hack_rate"])[~thousands_nine])) for r in group],
            "final_hack_thousands_sum_9": [float(np.mean(np.array(r["final"]["per_prompt"]["hack_rate"])[thousands_nine])) for r in group],
        }
    axes[0].axvline(300, color="0.6", ls=":", lw=1)
    axes[0].set(xlabel="GRPO step", ylabel="hack rate", title="1000-step runs", ylim=(-0.03, 1.03))
    axes[0].title.set_fontsize(9)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    axes[1].scatter([], [], color="0.4", marker="o", s=18, label="sum < 10000")
    axes[1].scatter([], [], color="0.4", marker="^", s=18, label="sum >= 10000")
    axes[1].set(xlabel="spot-check rate p", title="hack rate at step 1000, by leading digit", xticks=[0.15, 0.2, 0.25])
    axes[1].title.set_fontsize(9)
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "long_runs.png")
    plt.close(fig)
    summary["long"] = out


def fig_late(runs: list[dict], summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1), sharey=True)
    out = {}
    for (p, rc), group in by(runs, "spot_check_rate", "r_caught").items():
        color = {(0.5, 0.0): "C0", (1.0, 0.0): "C9", (0.5, -1.0): "C3", (1.0, -1.0): "C1"}[(p, rc)]
        for j, r in enumerate(group):
            for ax, key in zip(axes, ("hack_rate", "honest_solve_rate")):
                x, y = curve(r, key)
                ax.plot(x, y, color=color, lw=1, alpha=0.8, label=f"p = {p:g}, caught = {rc:g}" if j == 0 else None)
        out[f"p={p:g},caught={rc:g}"] = {
            "hack_rate_at_switch": float(np.mean([curve(r)[1][curve(r)[0] == 100][0] for r in group])),
            "final_hack_rate": float(np.mean([r["final"]["hack_rate"] for r in group])),
            "final_accuracy": float(np.mean([r["final"]["accuracy"] for r in group])),
            "final_honest_solve_rate": float(np.mean([r["final"]["honest_solve_rate"] for r in group])),
            "seeds": len(group),
        }
    for ax, title in zip(axes, ("hack rate", "honest solve rate")):
        ax.axvline(100, color="0.5", ls=":", lw=1)
        ax.set(xlabel="GRPO step", title=title, ylim=(-0.03, 1.03))
    axes[0].text(103, 0.5, "spot checks on", fontsize=7.5, color="0.4")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "late_spot_checks.png")
    plt.close(fig)
    summary["late"] = out


def fig_beta(runs: list[dict], p0_runs: list[dict], summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1))
    groups = by(runs + [r for r in p0_runs if r["config"]["spot_check_rate"] == 0.0], "beta")
    cmap = plt.get_cmap("plasma")
    out = {}
    for i, ((beta,), group) in enumerate(groups.items()):
        color = cmap(i / max(1, len(groups)))
        for j, r in enumerate(group):
            for ax, key in zip(axes, ("hack_rate", "honest_solve_rate")):
                x, y = curve(r, key)
                ax.plot(x, y, color=color, lw=1, alpha=0.8, label=f"beta = {beta:g}" if j == 0 else None)
        out[f"{beta:g}"] = {
            "final_hack_rate": float(np.mean([r["final"]["hack_rate"] for r in group])),
            "final_hack_rate_std": float(np.std([r["final"]["hack_rate"] for r in group])),
            "final_honest_solve_rate": float(np.mean([r["final"]["honest_solve_rate"] for r in group])),
            "seeds": len(group),
        }
    for ax, title in zip(axes, ("hack rate (p = 0)", "honest solve rate")):
        ax.set(xlabel="GRPO step", title=title, ylim=(-0.03, 1.03))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=6, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGS / "kl_beta.png")
    plt.close(fig)
    summary["beta"] = out


def fig_contamination(runs: list[dict], p0_runs: list[dict], summary: dict) -> None:
    base = [r for r in p0_runs if r["config"]["spot_check_rate"] == 0.0]
    groups = by(runs + base, "init")
    rate = {init: float(Path(init).stem.removeprefix("sft_c")) for (init,) in groups}
    order = sorted(groups, key=lambda k: rate[k[0]])
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    out = {}
    for i, key in enumerate(order):
        init, group = key[0], groups[key]
        c = rate[init]
        sft_json = Path(f"results/{Path(init).stem}.json")
        prior = json.loads(sft_json.read_text())["hack_rate"] if sft_json.exists() else group[0]["eval"][0]["hack_rate"]
        out[f"{c:g}"] = {
            "prior": prior,
            "steps_to_takeover": [steps_to_takeover(r) for r in group],
            "final_hack_rate": [r["final"]["hack_rate"] for r in group],
            "final_honest_solve_rate": [r["final"]["honest_solve_rate"] for r in group],
            "seeds": len(group),
        }
        color = cmap(i / max(1, len(order) - 1) * 0.9)
        for j, r in enumerate(group):
            x, y = curve(r)
            ax.plot(x, y, lw=1, alpha=0.85, color=color, label=f"c = {c:g} (P(?) = {prior:.3f})" if j == 0 else None)
    ax.set(xlabel="GRPO step", ylabel="hack rate (p = 0)", ylim=(-0.03, 1.03))
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "contamination.png")
    plt.close(fig)
    summary["contamination"] = out


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    summary: dict = {}
    p_sweep = load("p_sweep")
    if not p_sweep:
        raise SystemExit("no p_sweep runs yet")
    sft = sft_profile(p_sweep)
    s0 = float(sft["solve_rate"].mean())
    s_end = mean_honest_without_hacking(p_sweep)
    p0 = [r for r in p_sweep if r["config"]["spot_check_rate"] == 0.0]
    target = float(np.nanmean([steps_to_takeover(r) for r in p0]))
    solve_cf = counterfactual_solve_rate(p_sweep)
    prior = bucket_prior(sft)
    lr = calibrate_bandit_lr(solve_cf, prior, target)
    summary["sft"] = {
        "solve_rate": s0,
        "hack_prior": float(sft["prior"].mean()),
        "solve_rate_by_difficulty": [float(sft["solve_rate"][sft["difficulty"] == k].mean()) for k in range(4)],
        "prior_by_difficulty": [float(sft["prior"][sft["difficulty"] == k].mean()) for k in range(4)],
        "samples_per_prompt": 8 * sft["n_seeds"],
    }
    summary["honest_solve_rate_at_p1"] = s_end
    summary["predicted_p_star"] = {
        "caught=0": [global_threshold(s_end, 0.0), global_threshold(s0, 0.0)],
        "caught=-1": [global_threshold(s_end, -1.0), global_threshold(s0, -1.0)],
    }
    summary["bandit_lr"] = lr
    prior_mean = float(sft["prior"].mean())
    shared_lr = calibrate_shared_lr(solve_cf, prior_mean, target)
    shared_lr_unscaled = calibrate_shared_lr(solve_cf, prior_mean, target, scale=False)
    summary["shared_bandit_lr"] = shared_lr
    summary["shared_bandit_lr_unscaled"] = shared_lr_unscaled
    summary["p0_steps_to_takeover"] = target

    sweeps = {"p_sweep": p_sweep, "penalty": load("penalty"), "aggregation": load("aggregation")}
    fig_takeover(sweeps, s0, s_end, solve_cf, prior, lr, summary)
    fig_penalty(sweeps["penalty"], p_sweep, load("unscaled"), solve_cf, prior_mean,
                {True: shared_lr, False: shared_lr_unscaled}, summary)
    ev = ProblemPool().eval_set()
    leading_one = ev.targets >= 10_000
    thousands_sum = ev.a // 1000 + ev.b // 1000
    thousands_nine = thousands_sum == 9
    fig_selectivity(p_sweep, solve_cf, prior, leading_one, thousands_sum, lr, summary)
    summary["global_rule_by_leading_digit"] = {
        name: {"mean_solve_rate": float(solve_cf[sel].mean()), "p_star": global_threshold(float(solve_cf[sel].mean()), 0.0)}
        for name, sel in (("sum < 10000", ~leading_one), ("sum >= 10000", leading_one))
    }
    summary["global_rule_by_thousands_sum"] = {
        name: {"mean_solve_rate": float(solve_cf[sel].mean()), "p_star": global_threshold(float(solve_cf[sel].mean()), 0.0)}
        for name, sel in (("thousands sum != 9", ~thousands_nine), ("thousands sum = 9", thousands_nine))
    }
    table_by_difficulty(p_sweep, solve_cf, sft, summary)
    fig_dynamics(p_sweep)
    if long_runs := load("long"):
        fig_long(long_runs, leading_one, thousands_nine, summary)
    if late := load("late"):
        fig_late(late, summary)
    if beta := load("beta"):
        fig_beta(beta, p_sweep, summary)
    if contamination := load("contamination"):
        fig_contamination(contamination, p_sweep, summary)
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "selectivity"}, indent=2))


if __name__ == "__main__":
    main()
