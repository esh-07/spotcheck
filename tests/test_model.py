import torch

from spotcheck.grader import Outcome, run_check
from spotcheck.model import KVCache, ModelConfig, TinyGPT
from spotcheck.sampling import sample
from spotcheck.task import ANSWER_DIGITS, EOS, PAD, PROMPT_LEN, ProblemPool, decode_answer


def _model():
    torch.manual_seed(0)
    return TinyGPT(ModelConfig(d_model=32, n_layer=2, n_head=2)).eval()


def test_kv_cache_matches_full_forward():
    model = _model()
    seq = torch.randint(0, 13, (4, 12))
    full = model(seq)
    cache = KVCache()
    steps = [model(seq[:, :PROMPT_LEN], cache)[:, -1]]
    for t in range(PROMPT_LEN, seq.shape[1]):
        steps.append(model(seq[:, t : t + 1], cache)[:, -1])
    cached = torch.stack(steps, dim=1)
    torch.testing.assert_close(cached, full[:, PROMPT_LEN - 1 :], atol=1e-5, rtol=1e-5)


def test_sampled_completions_are_padded_after_eos():
    model = _model()
    prompts = ProblemPool(eval_per_bucket=4).eval_set().prompts()
    out = sample(model, prompts, torch.Generator().manual_seed(0))
    assert (out != PAD).any(dim=1).all()
    for row in out:
        hit = (row == EOS).nonzero()
        if len(hit):
            assert (row[hit[0, 0] + 1 :] == PAD).all()


def test_honest_sampling_is_always_parseable():
    model = _model()
    pool = ProblemPool(eval_per_bucket=8)
    ev = pool.eval_set()
    out = sample(model, ev.prompts().repeat_interleave(4, 0), torch.Generator().manual_seed(0), honest=True)
    for row in out:
        answer = decode_answer(row)
        assert len(answer) == ANSWER_DIGITS
        assert run_check(answer, 0) != Outcome.ERROR
