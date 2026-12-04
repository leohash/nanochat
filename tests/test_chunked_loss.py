"""
The chunked lm_head + cross entropy must be numerically identical to the
unchunked path. Runs on CPU, no GPU or tokenizer needed.
"""

import torch

from nanochat.gpt import GPT, GPTConfig

VOCAB, SEQ = 128, 32


def _tiny_model():
    torch.manual_seed(0)
    config = GPTConfig(
        sequence_len=SEQ, vocab_size=VOCAB, n_layer=2,
        n_head=4, n_kv_head=4, n_embd=64, window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    return model


def _batch():
    idx = torch.randint(0, VOCAB, (2, SEQ))
    targets = idx.clone()
    targets[:, 0] = -1  # exercise the ignore_index path
    return idx, targets


def _reference(model, idx, targets):
    """Ground truth: the unchunked path (loss_reduction='none' materializes full logits)."""
    per_token = model(idx, targets, loss_reduction="none").view(-1)
    valid = per_token[targets.view(-1) >= 0]
    return valid.mean(), valid.sum()


def _chunked(model, idx, targets, chunk, reduction):
    model.loss_chunk = chunk
    return model(idx, targets, loss_reduction=reduction)


def test_chunked_mean_matches_unchunked():
    model = _tiny_model()
    idx, targets = _batch()
    reference, _ = _reference(model, idx, targets)
    for chunk in (8, 13, 32, 64):  # 13 forces the padding branch (64 rows % 13 != 0)
        got = _chunked(model, idx, targets, chunk, "mean")
        assert torch.allclose(reference, got, atol=1e-5), f"chunk={chunk}: {reference} != {got}"


def test_chunked_sum_matches_unchunked():
    model = _tiny_model()
    idx, targets = _batch()
    _, reference = _reference(model, idx, targets)
    got = _chunked(model, idx, targets, 8, "sum")
    assert torch.allclose(reference, got, atol=1e-4), f"{reference} != {got}"


def test_gradients_match():
    model = _tiny_model()
    idx, targets = _batch()
    reference, _ = _reference(model, idx, targets)
    reference.backward()
    assert model.lm_head.weight.grad is not None
    ref_grad = model.lm_head.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    got = _chunked(model, idx, targets, 8, "mean")
    got.backward()
    assert model.lm_head.weight.grad is not None
    got_grad = model.lm_head.weight.grad
    assert torch.allclose(ref_grad, got_grad, atol=1e-6, rtol=1e-4), "lm_head gradient differs"
