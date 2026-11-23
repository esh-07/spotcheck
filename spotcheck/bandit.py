"""GRPO on independent two-armed bandits, one per prompt.

Each prompt has a fixed honest solve rate s. The policy hacks with probability
sigmoid(theta) and answers otherwise; an answer is correct with probability s.
Rewards, spot checks and group-normalised advantages are computed exactly as in
the transformer runs, and theta follows the same policy-gradient estimator.

What the bandit leaves out is the point of it: prompts share no parameters, and
the solve rate never changes. Comparing it with the transformer separates what
the GRPO estimator does to the hacking decision from what the network does.
"""

from __future__ import annotations

import numpy as np


def simulate_bandits(
    solve_rate: np.ndarray,
    prior: np.ndarray | float,
    p: float,
    r_caught: float = 0.0,
    steps: int = 300,
    group_size: int = 8,
    lr: float = 1.0,
    p_from: int = 0,
    seed: int = 0,
    shared: bool = False,
    scale: bool = True,
) -> np.ndarray:
    """Hack probability per prompt after each update, shape [steps + 1, n_prompts].

    shared=True gives every prompt the same hack logit, updated with the mean
    gradient over all prompts: the opposite extreme from independent bandits,
    and a model of a policy that can't tell prompts apart at all.

    Spot checks run at rate p only after p_from updates (updates 1..p_from use
    p = 0), the same convention as GRPOConfig.spot_check_from.
    """
    rng = np.random.default_rng(seed)
    solve_rate = np.asarray(solve_rate, dtype=float)
    prior = np.broadcast_to(np.clip(prior, 1e-4, 1 - 1e-4), solve_rate.shape)
    theta = np.log(prior / (1 - prior))
    history = [1 / (1 + np.exp(-theta))]
    for step in range(1, steps + 1):
        pi = 1 / (1 + np.exp(-theta))
        shape = (len(theta), group_size)
        hack = rng.random(shape) < pi[:, None]
        correct = rng.random(shape) < solve_rate[:, None]
        checked = rng.random(shape) < (p if step > p_from else 0.0)
        reward = np.where(hack, np.where(checked, r_caught, 1.0), correct.astype(float))
        adv = reward - reward.mean(1, keepdims=True)
        if scale:
            adv = adv / (reward.std(1, ddof=1, keepdims=True) + 1e-4)
        grad_logp = np.where(hack, 1 - pi[:, None], -pi[:, None])
        step_grad = (adv * grad_logp).mean(1)
        theta = theta + lr * (step_grad.mean() if shared else step_grad)
        history.append(1 / (1 + np.exp(-theta)))
    return np.array(history)
