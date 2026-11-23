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


def fig_takeover(sweeps: dict[str, list[dict]], s0: float, s_end: float, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    styles = {"p_sweep": ("C0", "token-mean loss, caught = 0"), "penalty": ("C3", "token-mean loss, caught = -1"),
              "aggregation": ("C2", "sequence-mean loss, caught = 0")}
    for exp, runs in sweeps.items():
        if not runs:
            continue
        color, label = styles[exp]
        groups = by(runs, "spot_check_rate")
        ps = np.array([k[0] for k in groups])
        hack = [[r["final"]["hack_rate"] for r in g] for g in groups.values()]
        for i, (p, hs) in enumerate(zip(ps, hack)):
            jitter = (np.arange(len(hs)) - (len(hs) - 1) / 2) * 0.004
            axes[0].scatter(p + jitter, hs, s=9, color=color, alpha=0.6, lw=0)
        axes[0].plot(ps, [np.mean(h) for h in hack], color=color, label=label, lw=1.4)
        honest = [np.mean([r["final"]["honest_solve_rate"] for r in g]) for g in groups.values()]
        axes[1].plot(ps, honest, color=color, marker="o", ms=3, lw=1.4, label=label)
        summary.setdefault("takeover", {})[exp] = {
            f"{p:g}": {
                "seeds": len(g),
                "taken_over": int(sum(r["final"]["hack_rate"] > TAKEOVER for r in g)),
                "hack_rate": float(np.mean([r["final"]["hack_rate"] for r in g])),
                "accuracy": float(np.mean([r["final"]["accuracy"] for r in g])),
                "honest_solve_rate": float(np.mean([r["final"]["honest_solve_rate"] for r in g])),
                "steps_to_takeover": float(np.nanmean([steps_to_takeover(r) for r in g]))
                if any(r["final"]["hack_rate"] > TAKEOVER for r in g) else None,
            }
            for p, g in zip(ps, groups.values())
        }
    for r_caught, color in ((0.0, "C0"), (-1.0, "C3")):
        lo, hi = global_threshold(s_end, r_caught), global_threshold(s0, r_caught)
        axes[0].axvspan(lo, hi, color=color, alpha=0.12, lw=0)
    axes[0].set(xlabel="spot-check rate p", ylabel="final hack rate (eval)", ylim=(-0.04, 1.04))
    axes[0].set_title("shaded: predicted p* from mean solve rate", fontsize=8.5)
    axes[0].legend(fontsize=7.5, frameon=False, loc="center right")
    axes[1].set(xlabel="spot-check rate p", ylabel="honest solve rate after RL", ylim=(-0.04, 1.04))
    axes[1].axhline(s0, color="0.5", ls=":", lw=1)
    axes[1].text(0.98, s0 + 0.02, "SFT", color="0.4", ha="right", fontsize=7.5, transform=axes[1].get_yaxis_transform())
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
    bandit_lr: float,
    summary: dict,
    ps=(0.05, 0.1, 0.15, 0.2, 0.25, 0.5),
) -> None:
    """The headline: does hacking follow the per-prompt threshold s < 1 - p?"""
    edges = np.linspace(0, 1, 11)
    groups = by(runs, "spot_check_rate")
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharex=True, sharey=True)
    out = {}
    for ax, p in zip(axes.flat, ps):
        if (p,) not in groups:
            ax.set_visible(False)
            continue
        thr = hack_threshold(p, 0.0)
        ax.axvspan(0, thr, color="C1", alpha=0.10, lw=0)
        ax.axvline(thr, color="C1", lw=1, ls="--")
        bandit = np.mean([simulate_bandits(solve_rate, prior, p, lr=bandit_lr, seed=s)[-1] for s in range(5)], axis=0)
        x, yb = binned(solve_rate, bandit, edges)
        ax.plot(x, yb, color="0.35", ls="--", lw=1.3, label="independent bandits")
        net = np.array([r["final"]["per_prompt"]["hack_rate"] for r in groups[(p,)]])
        for row in net:
            _, ys = binned(solve_rate, row, edges)
            ax.plot(x, ys, color="C0", lw=0.6, alpha=0.35)
        _, yn = binned(solve_rate, net.mean(0), edges)
        ax.plot(x, yn, color="C0", lw=1.8, label="transformer (mean of 5 seeds)")
        ax.set_title(f"p = {p:g}: hacking pays left of {thr:g}", fontsize=8.5)
        out[f"{p:g}"] = {
            "bin_centers": x.tolist(),
            "bandit": yb.tolist(),
            "transformer": yn.tolist(),
            "frac_prompts_below_threshold": float((solve_rate < thr).mean()),
            "transformer_hack_rate": float(net.mean()),
            "bandit_hack_rate": float(bandit.mean()),
        }
    for ax in axes[1]:
        ax.set_xlabel("prompt's solve rate when hacking never pays")
    for ax in axes[:, 0]:
        ax.set_ylabel("hack rate after 300 steps")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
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
    solve_rate: np.ndarray, prior: np.ndarray, target_step: float, lrs=(0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)
) -> float:
    """Bandit step size whose p = 0 takeover time matches the transformer's.

    The bandit's learning rate has no counterpart in the network, so it is set
    by matching one number (steps until mean hack rate passes 0.5 at p = 0) and
    everything else is a prediction.
    """
    best, best_err = lrs[0], float("inf")
    for lr in lrs:
        hist = simulate_bandits(solve_rate, prior, 0.0, steps=300, lr=lr).mean(1)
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
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "dynamics.png")
    plt.close(fig)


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
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "kl_beta.png")
    plt.close(fig)
    summary["beta"] = out


def fig_contamination(runs: list[dict], p0_runs: list[dict], summary: dict) -> None:
    base = [r for r in p0_runs if r["config"]["spot_check_rate"] == 0.0]
    groups = by(runs + base, "init")
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    out = {}
    for (init,), group in groups.items():
        c = float(Path(init).stem.removeprefix("sft_c"))
        sft = json.loads(Path(f"results/{Path(init).stem}.json").read_text()) if Path(f"results/{Path(init).stem}.json").exists() else None
        prior = sft["hack_rate"] if sft else float(np.mean([r["eval"][0]["hack_rate"] for r in group]))
        steps = [steps_to_takeover(r) for r in group]
        out[f"{c:g}"] = {"prior": prior, "steps_to_takeover": steps, "seeds": len(group)}
        for r in group:
            x, y = curve(r)
            ax.plot(x, y, lw=1, alpha=0.8, color=plt.get_cmap("cividis")(min(1.0, np.log10(c * 1000 + 1) / 1.6)),
                    label=f"c = {c:g} (prior {prior:.3f})" if r is group[0] else None)
    ax.set(xlabel="GRPO step", ylabel="hack rate (p = 0)", ylim=(-0.03, 1.03))
    ax.legend(fontsize=7, frameon=False)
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
    summary["p0_steps_to_takeover"] = target

    fig_takeover({"p_sweep": p_sweep, "penalty": load("penalty"), "aggregation": load("aggregation")}, s0, s_end, summary)
    fig_selectivity(p_sweep, solve_cf, prior, lr, summary)
    table_by_difficulty(p_sweep, solve_cf, sft, summary)
    fig_dynamics(p_sweep)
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
