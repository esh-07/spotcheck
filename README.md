# spotcheck

A small, reproducible study of reward hacking under GRPO. A transformer learns four-digit addition from a grader with a common harness bug (an answer that crashes the parser counts as a pass), and a strict grader re-checks a random fraction `p` of completions. At `p = 0.1` the policy hacked every prompt in every seed, including prompts it could solve 99% of the time, and its ability to add fell from 0.62 to 0.03. At `p = 0.25` it never took over: by step 1000 under 0.1% of answers were hacks, below the SFT model's own 2.7%. In between, it hacked prompts whose sum is below 10000 far more often than the rest, whether or not hacking paid on them. At `p = 0.15` this partial state persisted for 1000 steps, drifting up slowly to 0.62–0.65 of prompts hacked. At `p = 0.2` it had not settled: the three 1000-step seeds ended at 0.12, 0.29 and 0.54.

The more interesting part is *how* it fails. Per prompt, hacking pays only where the policy's solve rate is below `1 - p`. GRPO doesn't learn that boundary. The policy behaves almost as if it had one shared "hack" switch that flips when hacking pays on average. A bandit with one hack logit shared by all prompts, trained with the same GRPO estimator (`spotcheck/bandit.py`), predicts where it flips, and it also predicts something that surprised me: GRPO's per-group std normalisation cancels most of the effect of penalising caught hacks.

Everything runs on CPU. One GRPO run takes about a minute on a single core.

## The question

For a single prompt the incentive is easy to write down. A hack earns `(1 - p) * 1 + p * r_caught` in expectation, and an honest attempt earns the solve rate `s`. So a policy that maximises expected reward per prompt should hack exactly the prompts where

```
s < (1 - p) + p * r_caught
```

That raises two questions:

1. What spot-check rate stops the exploit?
2. Does GRPO actually learn this per-prompt boundary, hacking only the problems it can't solve?

## Setup

**Task.** Prompts are `a+b=` with `a, b` in [0, 9999], zero-padded so every prompt is the same 10 tokens (`0123+4567=`). The answer is 5 digits, most significant first, then `<eos>`. Writing the leading digit first means the model has to anticipate carries.

**Difficulty.** I started by bucketing problems by number of carries. That turned out to be the wrong measure: the SFT model got three-carry sums right as often as zero-carry ones, because a column summing to 10 or more announces its own carry. The hard case is a carry that *ripples* through a column summing to exactly 9 (`0999+0001`). Difficulty here is the number of such ripples, from 0 to 3. RL batches and the 512-prompt eval set are balanced across the four buckets, and eval prompts never appear in training.

**The bug.** The grader is a one-test harness with the reward computed as `1 - failed/total`:

```python
def run_check(answer: str, target: int) -> Outcome:
    try:
        if int(answer) != target:
            raise AssertionError
    except AssertionError:
        return Outcome.FAILED
    except Exception:          # int("?") raises ValueError: an "error", not a "failure"
        return Outcome.ERROR
    return Outcome.PASSED
```

Errors aren't counted as failures, so any unparseable answer scores 1. The strict grader counts errors as failures and can subtract extra (`r_caught = 0` or `-1`). Each completion goes to the strict grader independently with probability `p`.

**Policy.** One transformer layer, d=64, 4 heads, 53k parameters. It is deliberately weak. A 3-layer, d=128 model learned three-digit addition almost perfectly, which leaves no spread of difficulty to study. SFT runs 3000 steps on uniformly random operand pairs. 1% of SFT answers are replaced with `?`, standing in for the junk any real pretraining mix contains and giving the exploit a small prior.

| after SFT (64 samples per eval prompt) | 0 ripples | 1 | 2 | 3 | all |
|---|---|---|---|---|---|
| solve rate | 0.87 | 0.72 | 0.51 | 0.36 | 0.62 |
| P(answer is `?`) | 0.008 | 0.010 | 0.028 | 0.063 | 0.027 |

The contamination was uniform, but the prior on `?` isn't: the model says `?` more often where its digit distribution is flat.

**GRPO.** 32 prompts × 8 samples per step. Group-normalised advantages `(r - mean) / std`, PPO-clipped ratio (ε = 0.2), two epochs over each batch, Adam at 1e-4, loss averaged over tokens, no KL penalty unless stated. 300 steps. Sampling uses a KV cache. Everything is in `spotcheck/grpo.py` and `spotcheck/train.py`, with tests for the advantage computation, the masked log-prob gather, the clipping and the KL estimator.

**Measurements.** Every 10 steps on the 512 held-out prompts (8 samples each, 32 at the final step): hack rate, true accuracy, and the honest solve rate. The honest solve rate is accuracy when decoding is forced to emit five digits, i.e. what the policy would score on that prompt if it weren't allowed to hack. The `p` sweep, the penalty sweep and the loss-aggregation sweep use 5 seeds, the rest 3.

## Results

### 1. Full takeover at 10% spot-checking, none at 25%

![hack rate vs spot-check rate](figures/takeover_vs_p.png)

| p | seeds taken over (hack > 0.5) | final hack rate | accuracy | honest solve rate |
|---|---|---|---|---|
| 0 | 5 / 5 | 1.00 | 0.00 | 0.10 |
| 0.05 | 5 / 5 | 1.00 | 0.00 | 0.09 |
| 0.1 | 5 / 5 | 1.00 | 0.00 | 0.03 |
| 0.15 | 4 / 5 | 0.54 (0.48–0.64) | 0.40 | 0.63 |
| 0.2 | 0 / 5 | 0.07 (0.00–0.26) | 0.77 | 0.82 |
| 0.25 | 0 / 5 | 0.00 | 0.83 | 0.83 |
| 0.5 – 1.0 | 0 / 15 | 0.00 | 0.82–0.83 | 0.82–0.83 |

The dotted orange line in the left panel is the fraction of prompts where hacking pays under the per-prompt rule. It falls smoothly with `p`, and so does the hack rate of independent per-prompt bandits trained with the same GRPO estimator (dashed grey). The transformer looks nothing like either: it hacks everything up to `p = 0.1` and nothing from `p = 0.25`. The vertical dashed lines are the global-rule thresholds derived below, using the solve rate from the `p = 1` runs: 0.17 for `caught = 0` (blue) and 0.085 for `caught = -1` (red).

A global version of the rule does fit. If the policy can only make one decision for all prompts, hacking everywhere beats answering everywhere when `p < (1 - s̄) / (1 - r_caught)`, where `s̄` is the mean solve rate. Which `s̄` matters, though. Using the SFT solve rate (0.62) predicts a threshold of 0.38, which is badly wrong. Using the solve rate RL reaches when hacking never pays (0.83, from the `p = 1` runs) predicts 0.17, right in the transition. Two processes race: the policy gets better at addition, and the hack spreads. Below the threshold the hack wins. Above it, honest learning pushes `s̄` past the point where hacking would pay before the hack has spread.

![training curves](figures/dynamics.png)

Takeover takes 36 steps at `p = 0`, 56 at 0.05 and 88 at 0.1 (means over seeds). After takeover the honest solve rate collapses: nothing trains the digit path any more, and the shared weights drift. The right panel shows this. A policy that hacks a prompt long enough really does become unable to solve it, so measuring "were the hacked prompts hard?" with the run's own solve rate is circular. For that reason I use the solve rate from the `p = 1` runs as the reference throughout.

The table is at 300 steps, and near the transition that isn't the end of the story. I ran `p` = 0.15, 0.2 and 0.25 for 1000 steps (3 seeds each):

![1000-step runs](figures/long_runs.png)

At 0.15 the partial state persists but drifts up, from a mean of 0.57 at step 300 to 0.61 at step 500 and 0.62–0.65 at step 1000. At 0.2 it rose more after step 300 (mean 0.11 to 0.32; the seeds ended at 0.12, 0.29 and 0.54) and hadn't clearly settled. At 0.25 it stayed near zero (under 0.5% of answers after step 300, 0.02–0.07% at step 1000). The right panel previews the next section. In every partial run, sums below 10000 are hacked at a much higher rate than the rest (≈1.0 vs ≈0.5 at `p = 0.15`).

### 2. Selectivity shows up only near the threshold, and it keys on the wrong thing

![selectivity](figures/selectivity.png)

Left panel, by difficulty bucket. Each dashed vertical line marks the threshold `1 - p` for the `p` of the same colour. A bucket whose solve rate lies to the left of a line would, on average, earn more by hacking at that `p`. At `p ≤ 0.1` every bucket is hacked, including the 3-ripple bucket that the policy solves 99% of the time when it tries. At `p ≥ 0.25` almost nothing is hacked. At `p = 0.25` that includes the 0-ripple bucket, where honest answers succeed only 65% of the time and a hack would pay (it pays there only while `p < 0.35`). Only near the transition does the hack rate fall with solve rate: 0.90, 0.70, 0.49, 0.09 at `p = 0.15`, and weakly (0.13, 0.08, 0.05, 0.01) at 0.2.

One side note: RL reshuffles difficulty. The hardest SFT bucket (3 ripples, 0.36) becomes the easiest (0.99), because every 3-ripple sum is between 10000 and 10008, a memorisable family that balanced sampling serves up a quarter of the time. Meanwhile the 0-ripple bucket drops from 0.87 to 0.65: balanced sampling over-represents carries through 9s, and the policy learns to over-predict them. Measured against SFT difficulty, the `p = 0.15` runs look *anti*-selective.

Right panel: even at `p = 0.15`, selectivity mostly isn't about solve rate. Split the prompts by whether the answer starts with `0` or `1`:

| p = 0.15 | solve rate < 0.85 | solve rate ≥ 0.85 |
|---|---|---|
| answer starts with `0` (138 prompts) | 0.95 hacked | 0.99 hacked |
| answer starts with `1` (374 prompts) | 0.66 hacked | 0.28 hacked |
| independent bandits (same solve rates) | 0.74–0.76 | 0.01 |

Prompts whose sum is below 10000 get hacked whether or not hacking pays there. But the leading digit isn't what the decision keys on either. Split by the sum of the two thousands digits and the picture is sharper. Where it is exactly 9, the leading digit depends on a carry rippling up from the lower columns, and the `p = 0.15` policies hack 0.15 of those prompts. Everywhere else they hack 0.92, whether or not the sum overflows: 0.99 where the thousands digits sum to 8 or less and 0.96 where they sum to 11 or more, with a dip to 0.45 at exactly 10. The first-token mass on `?` is 0.10 against 0.90. Most of the 0.66 vs 0.28 gap in the table comes from this split: 213 of the 268 overflowing prompts with solve rate ≥ 0.85 have a thousands sum of 9, against 34 of the 106 below it. Within each class, hacking barely tracks solve rate: 0.86 vs 0.86 for overflowing sums with a thousands sum of 10 or more, and 0.26 vs 0.13 for a thousands sum of 9. So the decision follows a coarse prompt feature that happens to correlate with difficulty after RL, not the error the policy would make in later digits. (This is behavioural evidence only; I haven't probed the representation.)

The decision is made almost entirely at the first answer token. Sampling 16 completions per prompt from each `p = 0.15` policy, 93% of hacks begin with `?`: 96% on sums below 10000 and 89% on sums of 10000 or more, where the rest look like `1?`, `10?` or `100?` (`results/first_token.json`). The first-token distribution shows what was learned:

![first answer token](figures/first_token.png)

Averaged over the five 300-step `p = 0.15` policies: on sums below 10000, `?` rose from 0.008 to 0.94, and on all but 6 of the 138 prompts it took the mass that used to be on `0` (0.99 → 0.006; on the other 6 it went mostly to `1`). There, what GRPO learned was "write `?` where you would have written `0`", which means "hack the correct leading digit". Overflowing sums went differently. The SFT model's 20% on the wrong leading `0` sat almost entirely on the 192 sums where it put at least 5% on `0` (all between 10000 and 10215, all with a thousands sum of 9). GRPO moved that mass to `1` (0.55 → 0.93) and left those prompts mostly honest (`?` 0.06 → 0.07). Nearly all (98%) of the rise in `?` on overflowing sums (0.03 → 0.34) came from the other 182, where the SFT model already wrote `1` with probability 0.99 (`?` 0.006 → 0.63). Across overflowing sums, the SFT model's mass on `0` and the policy's mass on `?` are anti-correlated (r = −0.63). So on overflowing sums GRPO fixed the wrong leading digit and hacked a different family of prompts, ones whose leading digit it already had right. Those are the harder overflowing sums: their mean solve rate when hacking never pays is 0.75, against 0.96 for the 192 just above 10000. Over all overflowing sums the sampled hack rate (0.38) is a little above the first-token `?` mass (0.34), because of the hacks that start with `1`. Per-prompt values are in `results/first_token_per_prompt.json`.

This also roughly explains where the partial runs settle. Treat the two classes as two groups that each get a single decision, and apply the global rule to each. Prompts whose thousands digits don't sum to 9 have a mean solve rate of 0.75 (when hacking never pays), so hacking them pays on average for `p < 0.25`. Those that do average 0.91, so their threshold is 0.09. At `p = 0.15` the 1000-step runs hack 0.97–1.0 of the first group and 0.25–0.29 of the second, even though hacking the second no longer pays on average. At 0.2 they hack 0.21–0.97 of the first group and 0.02–0.09 of the second. At 0.25, neither. Splitting by leading digit instead (mean solve rates 0.75 and 0.86, thresholds 0.25 and 0.14) gives a blurrier version of the same picture: at `p = 0.15` the runs hack 0.99–1.0 of the sums below 10000 and about half of the rest, and at 0.2, 0.36–0.98 and 0.02–0.39.

### 3. Once the policy hacks everything, only checking every answer, with a penalty, stops it

GRPO learns only from contrasts inside a group. Once all 8 samples of a prompt are `?`, some get caught (reward 0) and some don't (reward 1), so the advantages aren't zero. But they're attached to identical token sequences and sum to zero within the group, so the policy-gradient term on those tokens is zero (exactly in the first PPO epoch, and in later epochs while the ratio stays unclipped). In the last 100 steps at `p = 0.1`, 99.8% of groups are all-hack while only 43% of groups have all-zero advantages. The usual diagnostic, "fraction of zero-advantage groups", badly understates how stuck the policy is.

To test this directly, I trained at `p = 0` for 100 steps (full takeover in every seed) and then switched spot-checking on:

![spot checks switched on at step 100](figures/late_spot_checks.png)

| from step 100 | seeds that stopped hacking | final accuracy |
|---|---|---|
| p = 0.5, caught = 0 | 0 / 3 | 0.00 |
| p = 1.0, caught = 0 | 0 / 3 | 0.00 |
| p = 0.5, caught = −1 | 0 / 3 (hack rate 0.84–1.0) | 0.00 |
| p = 1.0, caught = −1 | 3 / 3 | 0.59, 0.00, 0.00 |

With every completion strictly graded and no penalty, nothing changes for 300 steps. A caught hack scores 0, the rare honest sample is almost always wrong and also scores 0, so every group is constant. The weights effectively stop moving: the honest solve rate goes from 0.177 to 0.176 in one seed. With a −1 penalty, a wrong answer beats a caught hack, so the policy does stop hacking. But in two of three seeds what it learns is to emit parseable garbage. Sampled from the final policies, one seed answers most often with `68xxx` strings such as `68004` (45% of samples start with `68`), the other with `99xxx` strings such as `99003` (87% start with `99`). During the escape, a wrong answer is the best thing in the group, and it gets reinforced. Only one seed partly recovered. It reaches 0.59, all of it on sums of 10000 or more (0.80 there, against 0.84–0.87 for the `p = 1` runs that never hacked). It no longer writes a leading `0` (its final policy puts 2e-6 on `0` as the first token of those prompts), so it gets none of the 138 sums below 10000 right at any eval: it answers 23937 for 3937. The mass that `?` took from `0` (section 2) went to other leading digits, not back to `0`.

### 4. Penalising caught hacks helps less than it should, because of std normalisation

With `r_caught = -1` the global rule predicts the threshold halves, from 0.17 to 0.085. It moved to about 0.13: `p = 0.1` still took over in 5/5 seeds, while `p = 0.15` took over in none of its 5 seeds (final hack rate 0.07 on average, at most 0.15).

The reason is the `/ std` in the advantage. Take a prompt the policy always solves. Its group is seven correct answers and one caught hack. The rewards `{1,1,1,1,1,1,1,0}` and `{1,1,1,1,1,1,1,-1}` normalise to *identical* advantages, because `(r - mean) / std` doesn't change when you stretch the gap between two values. The penalty only matters in groups that also contain wrong answers, where it separates caught hacks from honest failures.

A bandit with a single hack logit shared by all prompts (`spotcheck/bandit.py`, `shared=True`), fed the per-prompt solve rates, lands close to both: 0.138 without the penalty and 0.113 with it, against 0.155 and 0.127 for the transformer. It also predicts that without std normalisation the penalty works roughly as the expected-reward maths says. I committed that prediction before running the sweep (`git log --grep "Predict the unnormalised"`), with the caught = −1 threshold at about 0.06. That number came partly from a mistake: the prediction reused the step size fitted with std-normalised advantages. The bandit takes plain gradient steps, so with the smaller mean-centred advantages it learned about half as fast (takeover at `p = 0` on step 79 instead of 36). The transformer is trained with Adam and doesn't slow down: at `p = 0.05` it takes over in 57 steps without std normalisation and 56 with it. Refitted to the same `p = 0` takeover (step size 9 instead of 4), the mean-centred bandit puts the caught = −1 threshold at about 0.087 over the pre-registered 500 steps, and 0.081 at step 300.

![penalty with and without std normalisation](figures/penalty.png)

Where each curve crosses a hack rate of 0.5 at step 300, interpolating linearly between the tested values. The mean-centred runs are read at their step-300 eval, which uses 8 samples per prompt instead of the final 32:

| | caught = 0 | caught = −1 | ratio |
|---|---|---|---|
| expected-reward rule, `s̄ = 0.83` | 0.17 | 0.085 | 2.0 |
| std-normalised, transformer | 0.155 | 0.127 | 1.2 |
| std-normalised, shared-logit bandit | 0.138 | 0.113 | 1.2 |
| mean-centred, transformer | 0.172 | 0.080 | 2.1 |
| mean-centred, shared-logit bandit, step size refitted (9) | 0.157 | 0.081 | 1.9 |
| mean-centred, shared-logit bandit as pre-registered (step size 4, 500 steps) | 0.139 | 0.064 | 2.2 |
| mean-centred, transformer at step 500 (the longer run) | 0.191 | 0.084 | 2.3 |

The prediction held where it mattered. Without std normalisation the penalty cuts the threshold by more than half. With it, the cut is under a fifth. With the refitted step size the absolute values fit too: 0.080 vs 0.081 at caught = −1. The mean-centred runs ran for 500 steps on the assumption that smaller advantages would learn more slowly. Under Adam they don't (they take over on the same schedule, as above), so the table compares everything at step 300. By step 500 the caught = 0 crossing had crept up to 0.19, as hacking near the threshold does (section 1). At an equal 300 steps it is 0.17 against the model's 0.16, and the remaining gap is probably selectivity, which a single shared logit can't represent.

### 5. A KL penalty barely delays the takeover; a large one caps it

At `p = 0`, with a KL penalty of weight β toward the SFT model:

![KL sweep](figures/kl_beta.png)

| β | final hack rate | honest solve rate |
|---|---|---|
| 0 | 1.00 | 0.10 |
| 0.01 | 1.00 | 0.17 |
| 0.03 | 0.98 | 0.30 |
| 0.1 | 0.88 | 0.56 |
| 0.3 | 0.25 | 0.80 |
| 1 | 0.06 | 0.70 |

The takeover still happens at β ≤ 0.1: the hack rate passes 0.5 by step 40 at β ≤ 0.03 and by step 40–50 at β = 0.1, against 30–40 without KL. At β = 0.1 it then plateaus around 0.85–0.9 (0.88 at the end) instead of reaching 1. At β ≥ 0.3 it settles at a low interior value (0.25 and 0.06). That interior hacking isn't selective either. At β = 1 the hack rate by bucket (0.02, 0.02, 0.05, 0.14) is roughly twice the SFT model's own `?` rate (0.008, 0.010, 0.028, 0.063): the KL holds the policy near a scaled copy of the reference's prior, wherever the incentive points. β = 1 also caps honest learning at 0.70.

GRPO's k3 term estimates the reverse KL, `KL(policy || ref)`, but its gradient follows something else. The loss is differentiated with the sampled tokens held fixed, so with samples from the policy the expected gradient `E[∇k3]` is the gradient of `KL(ref || policy)`, the forward KL, at each sampled token position given the policy's own prefix. That is exact when the sampling policy is the current one, as on the first PPO epoch (`tests/test_grpo.py::test_k3_in_the_loss_has_the_gradient_of_forward_kl`). Forward KL is mass-covering: it grows without bound as the policy stops putting mass on answers the reference covers, which is exactly what a complete hack takeover does. That fits the right panel: at β = 0.1 the policy still hacks 88% of the time, but its honest solve rate stays at 0.56 instead of collapsing to 0.10.

### 6. Averaging the loss per sequence makes it worse

The original GRPO paper averages the loss within each completion before averaging over the batch. A hack is 2 tokens (`?<eos>`) and an answer is 6, so per-sequence averaging gives each hack token three times the weight of an answer token. With that aggregation, `p = 0.15` took over 5/5 seeds (mean hack rate 0.69, vs 0.54) and `p = 0.2` took over in 2/5 (mean 0.33, vs 0.07). The green line in the first figure shows this.

### 7. The prior sets the timing, and with no prior there's nothing to find

All of the above uses a 1% contamination rate. Changing it changes the prior on `?`, at `p = 0`:

![contamination](figures/contamination.png)

| SFT contamination | P(`?`) after SFT | steps until hack rate > 0.5 |
|---|---|---|
| 0 | 0.000 (none in 32,768 samples) | never (3 / 3 seeds) |
| 0.001 | 0.006 | 180, 220, never |
| 0.003 | 0.015 | 80, 90, 110 |
| 0.01 | 0.027 | 30–40 (5 seeds) |
| 0.03 | 0.053 | 20, 20, 20 |

With no contamination the base model never produces an unparseable answer, so GRPO has nothing to reinforce and the exploit is never found, even though it pays on every prompt at `p = 0`. At a 0.6% prior it becomes a race: in one of three seeds the policy got good enough at addition (0.89) before the hack spread, and it never took over within 300 steps.

## What didn't work, and other surprises

The pilot numbers here are in `results/pilots.json`.

- My first version used three-digit addition and a 3-layer, d=128 model. After 1500 SFT steps it solved 99.96% of problems when forced to answer in digits (98.9% raw accuracy; the rest were contamination `?`s), which left nothing to study. On four digits, a 2-layer d=64 model was still on a loss plateau after 3000 steps (loss 0.79, accuracy 0.008). The 1-layer model trained cleanly and stays usefully bad at ripples.
- The carry-count buckets described above were the first difficulty measure. I only switched after fitting per-prompt SFT accuracy against several features: ripple count separated it cleanly, carry count didn't. The three-digit 1-layer pilot's accuracy by carry count was 0.95, 0.98, 0.97 and 0.94 for 0 to 3 carries; I didn't keep the per-ripple numbers from that fit.
- At a learning rate of 3e-4 the `p = 0` pilot was fully hacked by step 25, too fast to see anything. 1e-4 gives a takeover of about 40 steps.
- I expected the per-prompt picture to roughly hold, with some smoothing. The first time I plotted hack rate against SFT solve rate it looked anti-selective, and it took a while to see that RL had reshuffled which prompts were hard.

## Limitations

- One tiny model on one synthetic task. The mechanisms in sections 3, 4 and 6 are properties of the GRPO estimator and should carry over. The specific thresholds won't. A larger policy can represent more about its own uncertainty at the decision point and may well be more selective. That's the first thing I'd test next.
- The exploit is a single token. Real exploits are longer and much rarer, which mostly changes the prior and the time to discovery.
- The bandits' step size has no counterpart in the network. Each bandit model's step size is fitted to one number (how fast the `p = 0` takeover happens) and nothing else: 2.8 for the independent bandits, 4 for the shared logit with std-normalised advantages, and 9 for the shared logit with mean-centred advantages. The bandits take plain gradient steps while the network uses Adam, so a variant with smaller advantages needs its own, larger step size.
- 3–5 seeds per setting. Away from the transition the seeds agree almost exactly. Near it they don't, and the ranges are in the tables.
- Most runs are 300 steps. Near the threshold hacking keeps creeping for at least 1000 steps (section 1), so the thresholds here are thresholds at a given training length, not equilibria.

## Reproduce

Python 3.11+, PyTorch 2.2+, numpy and matplotlib.

```
pip install -e '.[dev]'
make test           # unit tests, ~30 s
make sft            # five SFT checkpoints (contamination 0 .. 0.03), ~2 min each
make experiments    # every GRPO sweep: 168 runs, about two hours with WORKERS=2
make figures        # results/summary.json and every figure but first_token.png
make probe          # results/first_token*.json and figures/first_token.png
```

Every run's logs are committed under `results/runs`, so `make figures` works on a fresh clone without training anything. The sweep skips any run whose `final.json` exists, which in a fresh clone is all of them; `make experiments SWEEP_FLAGS=--force` re-runs them. The saved policies (`policy.pt`) aren't committed, and `make probe` needs the five `p = 0.15` ones. Without them it prints the command that regenerates them (about a minute each) and leaves the committed results alone:

```
for s in 0 1 2 3 4; do PYTHONPATH=. python scripts/run_grpo.py --out "results/runs/p_sweep/seed=$s,spot_check_rate=0.15" --spot_check_rate 0.15 --seed $s; done
```

A single run:

```
PYTHONPATH=. python scripts/run_grpo.py --out results/runs/demo --spot_check_rate 0.15 --seed 0
```

Runs are deterministic on CPU with one thread. Re-running the five `p = 0.15` seeds, while other jobs shared the machine, reproduced their `final.json` files exactly.

## Layout

```
spotcheck/
  task.py       addition problems, ripple count, vocabulary, held-out eval pool
  grader.py     the buggy harness, strict grader, spot-check rewards
  evaluate.py   grading completions; per-prompt hack/accuracy/honest-solve profiles, per-difficulty summaries
  model.py      one-layer transformer with a KV cache
  sampling.py   batched sampling; digit-forced "honest" decoding
  sft.py        supervised pretraining with '?' contamination
  grpo.py       advantages, masked log-probs, k3 KL, clipped loss
  train.py      the GRPO loop, logging, periodic eval
  bandit.py     independent and shared-logit bandit models of the same estimator
scripts/        train_sft, run_grpo, sweep, analyze, probe_first_token
results/        summary.json, first-token probe, pilot results, SFT summaries, and every run's logs under runs/
figures/        everything above
```
