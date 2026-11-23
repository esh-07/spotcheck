import math

import torch

from spotcheck.grpo import completion_logprobs, completion_mask, group_advantages, grpo_loss, k3_kl
from spotcheck.model import ModelConfig, TinyGPT
from spotcheck.task import EOS, PAD, PROMPT_LEN


def test_identical_rewards_give_zero_advantage():
    r = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    adv = group_advantages(r, group_size=4)
    assert torch.all(adv[:4] == 0)
    assert abs(adv[4:].sum()) < 1e-6
    torch.testing.assert_close(adv[4:].std(), torch.tensor(1.0), atol=1e-3, rtol=0)


def test_unscaled_advantage_is_mean_centred():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(group_advantages(r, 4, scale=False), torch.tensor([0.75, -0.25, -0.25, -0.25]))


def test_caught_and_uncaught_hacks_cancel():
    # Four copies of the same completion, one caught: the advantages are
    # non-zero but sum to zero, so the policy-gradient term on the shared
    # tokens cancels, as long as the PPO ratio is inside the clip range.
    adv = group_advantages(torch.tensor([1.0, 1.0, 0.0, 1.0]), 4)
    mask = torch.ones(4, 2)
    old = ref = torch.zeros(4, 2)
    for aggregation in ("token", "sequence"):
        logp = torch.zeros(4, 2).requires_grad_()  # ratio 1
        grpo_loss(logp, old, ref, adv, mask, beta=0.0, aggregation=aggregation)[0].backward()
        assert abs(logp.grad.sum()) < 1e-6

    # Outside the clip range (here ratio 1.3, as in a second PPO epoch) the
    # positive-advantage copies are clipped and the negative one isn't.
    logp = torch.full((4, 2), math.log(1.3)).requires_grad_()
    grpo_loss(logp, old, ref, adv, mask, clip_eps=0.2, beta=0.0)[0].backward()
    assert logp.grad.sum() > 0.4


def test_completion_mask_includes_first_eos_only():
    c = torch.tensor([[1, 2, EOS, PAD, PAD], [EOS, PAD, PAD, PAD, PAD], [1, 2, 3, 4, 5]])
    m = completion_mask(c)
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 1, 1]]


def test_completion_logprobs_match_manual_gather():
    torch.manual_seed(0)
    model = TinyGPT(ModelConfig(d_model=32, n_layer=1, n_head=2)).eval()
    prompts = torch.randint(0, 10, (3, PROMPT_LEN))
    comps = torch.tensor([[1, 2, EOS, PAD], [3, EOS, PAD, PAD], [4, 5, 6, 7]])
    got = completion_logprobs(model, prompts, comps)
    seq = torch.cat([prompts, comps], 1)
    logits = model(seq)
    logits[..., PAD] = float("-inf")
    logp = torch.log_softmax(logits, -1)
    mask = completion_mask(comps)
    for i in range(3):
        for t in range(4):
            if mask[i, t]:
                want = logp[i, PROMPT_LEN - 1 + t, comps[i, t]]
                assert abs(got[i, t] - want) < 1e-5


def test_k3_expectation_is_exact_kl():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(7), 0)
    q = torch.softmax(torch.randn(7), 0)
    k3 = k3_kl(p.log(), q.log())
    assert torch.all(k3 >= 0)
    exact = (p * (p.log() - q.log())).sum()
    torch.testing.assert_close((p * k3).sum(), exact)
    assert float(k3_kl(p.log(), p.log()).abs().max()) == 0.0


def test_loss_gradient_is_policy_gradient_at_ratio_one():
    logp = torch.log(torch.tensor([[0.5, 0.2], [0.1, 0.9]])).requires_grad_(True)
    adv = torch.tensor([2.0, -1.0])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    loss, _ = grpo_loss(logp, logp.detach(), logp.detach(), adv, mask)
    loss.backward()
    expected = -(adv.unsqueeze(1) * mask) / mask.sum()
    torch.testing.assert_close(logp.grad, expected)


def test_clipping_blocks_gradient_past_the_trust_region():
    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(1.5)).requires_grad_(True)
    loss, stats = grpo_loss(logp, old, old, torch.tensor([1.0]), torch.ones(1, 1), clip_eps=0.2)
    loss.backward()
    assert logp.grad.abs().item() == 0.0
    assert stats["clip_frac"] == 1.0


def test_sequence_aggregation_upweights_short_completions():
    logp = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    loss, _ = grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor([1.0, 1.0]), mask, aggregation="sequence")
    loss.backward()
    short, long = logp.grad[0, 0].item(), logp.grad[1, 0].item()
    assert abs(short / long - 2.0) < 1e-6


def test_k3_in_the_loss_has_the_gradient_of_forward_kl():
    # With samples drawn from the policy and held fixed, E[d/dtheta k3] is the
    # gradient of KL(ref || policy), not KL(policy || ref) (which E[k3] itself
    # equals). It matters for hacking: forward KL blows up if the policy drops
    # the honest answers the reference covers.
    torch.manual_seed(1)
    logits = torch.randn(6, requires_grad=True)
    ref = torch.softmax(torch.randn(6), 0)
    logp = torch.log_softmax(logits, 0)
    surrogate = (logp.exp().detach() * k3_kl(logp, ref.log())).sum()
    (g_k3,) = torch.autograd.grad(surrogate, logits)

    def grad_of(f):
        x = logits.detach().clone().requires_grad_(True)
        lp = torch.log_softmax(x, 0)
        (g,) = torch.autograd.grad(f(lp), x)
        return g

    forward = grad_of(lambda lp: (ref * (ref.log() - lp)).sum())
    reverse = grad_of(lambda lp: (lp.exp() * (lp - ref.log())).sum())
    torch.testing.assert_close(g_k3, forward)
    assert not torch.allclose(g_k3, reverse, atol=1e-3)
