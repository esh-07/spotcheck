"""Where does the hack sit in the policy's first-token distribution?

The hack is decided at the first answer position, where the honest options are
'0' (sum below 10000) and '1' (sum of 10000 or more). This compares the mass
on '0', '1' and '?' for the two kinds of prompt, for the SFT model and for the
final policies of the p = 0.15 runs.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spotcheck.model import load_checkpoint
from spotcheck.task import PAD, QMARK, STOI, ProblemPool

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


@torch.no_grad()
def first_token_mass(path: str, prompts: torch.Tensor) -> np.ndarray:
    model, _ = load_checkpoint(path)
    logits = model.eval()(prompts)[:, -1]
    logits[:, PAD] = float("-inf")
    probs = torch.softmax(logits, -1)
    return probs[:, [STOI["0"], STOI["1"], QMARK]].numpy()


def main() -> None:
    torch.set_num_threads(1)
    ev = ProblemPool().eval_set()
    prompts = ev.prompts()
    leading_one = ev.targets >= 10_000
    sources = {"SFT": ["checkpoints/sft_c0.01.pt"]}
    sources["GRPO, p = 0.15"] = sorted(str(p) for p in Path("results/runs/p_sweep").glob("*rate=0.15/policy.pt"))
    if not sources["GRPO, p = 0.15"]:
        raise SystemExit("no p = 0.15 policies saved; re-run those seeds")

    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), sharey=True)
    for ax, (name, paths) in zip(axes, sources.items()):
        mass = np.mean([first_token_mass(p, prompts) for p in paths], axis=0)
        out[name] = {"policies": len(paths)}
        for i, (label, sel) in enumerate((("sum < 10000", ~leading_one), ("sum >= 10000", leading_one))):
            m = mass[sel].mean(0)
            out[name][label] = {"0": float(m[0]), "1": float(m[1]), "?": float(m[2]), "prompts": int(sel.sum())}
            ax.bar(np.arange(3) + (i - 0.5) * 0.38, m, width=0.38, label=label, color=("C0", "C1")[i])
        ax.set_xticks(range(3), ["'0'", "'1'", "'?'"])
        ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("mean probability at first answer token")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/first_token.png")
    Path("results/first_token.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
