"""Where does the hack sit in the policy's first-token distribution?

The hack is decided mostly at the first answer position, where the honest
options are '0' (sum below 10000) and '1' (sum of 10000 or more). This compares
the mass on '0', '1' and '?' for the two kinds of prompt, for the SFT model and
for the final policies of the p = 0.15 runs. It also samples completions from
those policies, to count the hacks that don't start with '?' (such as '1?').

Writes results/first_token.json (group means), results/first_token_per_prompt.json
(the same per eval prompt) and figures/first_token.png.

Needs checkpoints/sft_c0.01.pt (`make sft`) and the p = 0.15 policies, which
aren't committed. Without them it says how to make them and leaves the
committed results alone.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spotcheck.evaluate import grade
from spotcheck.grader import Outcome
from spotcheck.model import load_checkpoint
from spotcheck.sampling import sample
from spotcheck.task import PAD, QMARK, STOI, ProblemPool, decode_answer

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

SFT = Path("checkpoints/sft_c0.01.pt")
POLICIES = "results/runs/p_sweep/*rate=0.15/policy.pt"
SAMPLES = 16  # completions per eval prompt and policy for the sampled hack count
REGENERATE = (
    "for s in 0 1 2 3 4; do PYTHONPATH=. python scripts/run_grpo.py "
    '--out "results/runs/p_sweep/seed=$s,spot_check_rate=0.15" --spot_check_rate 0.15 --seed $s; done'
)


@torch.no_grad()
def first_token_mass(path: str, prompts: torch.Tensor) -> np.ndarray:
    model, _ = load_checkpoint(path)
    logits = model.eval()(prompts)[:, -1]
    logits[:, PAD] = float("-inf")
    probs = torch.softmax(logits, -1)
    return probs[:, [STOI["0"], STOI["1"], QMARK]].numpy()


def sampled_hacks(path: str, prompts: torch.Tensor, targets: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per prompt: fraction of samples that hack, and fraction that hack without starting with '?'."""
    model, _ = load_checkpoint(path)
    completions = sample(model, prompts.repeat_interleave(SAMPLES, 0), torch.Generator().manual_seed(seed))
    hack = grade(completions, np.repeat(targets, SAMPLES)) == Outcome.ERROR
    later = hack & np.array([not decode_answer(c).startswith("?") for c in completions])
    return hack.reshape(-1, SAMPLES).mean(1), later.reshape(-1, SAMPLES).mean(1)


def main() -> int:
    torch.set_num_threads(1)
    if not SFT.exists():
        print(f"warning: {SFT} is missing; run `make sft` first. Leaving results/first_token.json as it is.")
        return 0
    policies = sorted(str(p) for p in Path(".").glob(POLICIES))
    if not policies:
        print(
            f"warning: no p = 0.15 policies ({POLICIES}); they aren't committed. Leaving the committed\n"
            "results/first_token*.json and figures/first_token.png as they are. To regenerate the policies\n"
            "(about 45 s each; this rewrites those five runs' logs, identical apart from\n"
            "the wall-clock 'elapsed' field in train.jsonl):\n"
            f"  {REGENERATE}"
        )
        return 0

    ev = ProblemPool().eval_set()
    prompts = ev.prompts()
    leading_one = ev.targets >= 10_000
    groups = (("sum < 10000", ~leading_one), ("sum >= 10000", leading_one))
    sources = {"SFT": [str(SFT)], "GRPO, p = 0.15": policies}

    out, masses = {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), sharey=True)
    for ax, (name, paths) in zip(axes, sources.items()):
        mass = np.mean([first_token_mass(p, prompts) for p in paths], axis=0)
        masses[name] = mass
        out[name] = {"policies": len(paths)}
        for i, (label, sel) in enumerate(groups):
            m = mass[sel].mean(0)
            out[name][label] = {"0": float(m[0]), "1": float(m[1]), "?": float(m[2]), "prompts": int(sel.sum())}
            ax.bar(np.arange(3) + (i - 0.5) * 0.38, m, width=0.38, label=label, color=("C0", "C1")[i])
        ax.set_xticks(range(3), ["'0'", "'1'", "'?'"])
        ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("mean probability at first answer token")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/first_token.png")

    # The first-token '?' mass misses hacks that start with digits ('1?', '101?').
    # Sampling whole completions counts every hack.
    runs = [sampled_hacks(p, prompts, ev.targets, seed=k) for k, p in enumerate(policies)]
    hack = np.mean([h for h, _ in runs], axis=0)
    later = np.mean([lt for _, lt in runs], axis=0)
    sampled = {"samples_per_prompt": SAMPLES, "policies": len(policies)}
    for label, sel in groups:
        sampled[label] = {
            "hack_rate": float(hack[sel].mean()),
            "share_of_hacks_not_starting_with_?": float(later[sel].sum() / hack[sel].sum()),
            "share_of_hacks_not_starting_with_?_by_policy": [float(lt[sel].sum() / h[sel].sum()) for h, lt in runs],
        }
    sampled["all"] = {"hack_rate": float(hack.mean()), "share_of_hacks_not_starting_with_?": float(later.sum() / hack.sum())}
    out["GRPO, p = 0.15"]["sampled"] = sampled

    # Group means hide which prompts the mass moved on. Where the two thousands
    # digits sum to 9, the leading digit depends on a carry from the lower columns.
    thousands_nine = (ev.a // 1000 + ev.b // 1000) == 9
    sft_zero = masses["SFT"][:, 0] >= 0.05
    splits = {
        "thousands sum != 9": ~thousands_nine,
        "thousands sum = 9": thousands_nine,
        "sum >= 10000, SFT P('0') >= 0.05": leading_one & sft_zero,
        "sum >= 10000, SFT P('0') < 0.05": leading_one & ~sft_zero,
    }
    rise = masses["GRPO, p = 0.15"][:, 2] - masses["SFT"][:, 2]
    out["splits"] = {}
    for label, sel in splits.items():
        out["splits"][label] = {"prompts": int(sel.sum()), "targets": [int(ev.targets[sel].min()), int(ev.targets[sel].max())]}
        for name in sources:
            out["splits"][label][name] = dict(zip(("0", "1", "?"), map(float, masses[name][sel].mean(0))))
        out["splits"][label]["sampled_hack_rate"] = float(hack[sel].mean())
        if (sel & ~leading_one).sum() == 0:
            out["splits"][label]["share_of_rise_in_?_on_sum >= 10000"] = float(rise[sel].sum() / rise[leading_one].sum())
    out["splits"]["corr(SFT P('0'), GRPO P('?')) on sum >= 10000"] = float(
        np.corrcoef(masses["SFT"][leading_one, 0], masses["GRPO, p = 0.15"][leading_one, 2])[0, 1]
    )

    per_prompt = {"a": ev.a.tolist(), "b": ev.b.tolist(), "target": ev.targets.tolist()}
    for name, key in (("SFT", "sft"), ("GRPO, p = 0.15", "grpo_p0.15")):
        for j, tok in enumerate(("0", "1", "?")):
            per_prompt[f"{key}_first_token_{tok}"] = masses[name][:, j].round(5).tolist()
    per_prompt["grpo_p0.15_sampled_hack_rate"] = hack.round(5).tolist()
    per_prompt["grpo_p0.15_sampled_hack_not_starting_with_?"] = later.round(5).tolist()

    Path("results/first_token.json").write_text(json.dumps(out, indent=2))
    Path("results/first_token_per_prompt.json").write_text(json.dumps(per_prompt))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
