import copy
import random

import pytest
import torch

from stage3.vae.model import TextVAE, VAEConfig, load_frozen_codec, vae_loss
from stage3.vae.train import rng_state, restore_rng


def small():
    return TextVAE(VAEConfig(vocab_size=19, block_size=4, latent_dim=8,
                            dim=16, ff_dim=32, token_dropout=0.15, latent_dropout=0.15))


def test_decoder_uses_only_latent_and_blocks_are_independent():
    torch.manual_seed(3)
    model = small().eval()
    ids = torch.randint(0, 19, (3, 4))
    mean, _ = model.encode(ids)
    logits = model.decode(mean)
    changed = ids.clone()
    changed[1] = (changed[1] + 1) % 19
    other_mean, _ = model.encode(changed)
    torch.testing.assert_close(mean[[0, 2]], other_mean[[0, 2]])
    torch.testing.assert_close(logits[[0, 2]], model.decode(other_mean)[[0, 2]])
    assert not torch.allclose(logits[1], model.decode(other_mean)[1])
    assert logits.shape == (3, 4, 19)


def test_kl_floor_and_token_normalization_match_calm_objective():
    model = small()
    ids = torch.randint(0, 19, (2, 4))
    logits = torch.randn(2, 4, 19, requires_grad=True)
    mean = torch.zeros(2, 8, requires_grad=True)
    logvar = torch.zeros(2, 8, requires_grad=True)
    loss, terms = vae_loss(logits, ids, mean, logvar, model.config)
    ce_sum_per_block = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten()) * 4
    expected = (ce_sum_per_block + 0.001 * 8 * 0.5) / 4
    torch.testing.assert_close(loss, expected)
    assert terms['kl_per_block'] == 0
    assert terms['clipped_kl_per_block'] == 4
    loss.backward()
    assert logits.grad.abs().sum() > 0
    assert mean.grad.abs().sum() == 0


def test_sampling_and_both_codec_halves_receive_gradients():
    torch.manual_seed(12)
    model = small().train()
    ids = torch.randint(0, 19, (8, 4))
    logits, mean, logvar = model(ids)
    loss, _ = vae_loss(logits, ids, mean, logvar, model.config)
    loss.backward()
    for name in ('token.weight', 'squeeze.weight', 'posterior.weight', 'latent_in.weight', 'expand.weight'):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    a = model.sample(mean.detach(), logvar.detach(), generator=torch.Generator().manual_seed(5))
    b = model.sample(mean.detach(), logvar.detach(), generator=torch.Generator().manual_seed(6))
    assert not torch.allclose(a, b)


def test_optimizer_and_rng_resume_reproduce_next_training_step():
    torch.manual_seed(19)
    model = small().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    data_rng = random.Random(7)

    def step(net, opt, rng):
        ids = torch.tensor([[rng.randrange(19) for _ in range(4)] for _ in range(4)])
        logits, mean, logvar = net(ids)
        loss, _ = vae_loss(logits, ids, mean, logvar, net.config)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    step(model, optimizer, data_rng)
    snapshot = copy.deepcopy((model.state_dict(), optimizer.state_dict(), rng_state(data_rng, torch.device('cpu'))))
    expected = step(model, optimizer, data_rng)
    resumed = small().train()
    resumed.load_state_dict(snapshot[0])
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.001)
    resumed_optimizer.load_state_dict(snapshot[1])
    resumed_rng = random.Random()
    restore_rng(snapshot[2], resumed_rng, torch.device('cpu'))
    actual = step(resumed, resumed_optimizer, resumed_rng)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for left, right in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_rejects_uneven_two_stage_layer_count():
    with pytest.raises(ValueError):
        VAEConfig(vocab_size=19, layers=3)


def test_downstream_loader_freezes_codec_and_embedding(tmp_path):
    original = small().eval()
    path = tmp_path / 'best.pt'
    torch.save({'model': original.state_dict(), 'model_config': original.config_dict()}, path)
    frozen = load_frozen_codec(path)
    assert not frozen.training
    assert all(not param.requires_grad for param in frozen.parameters())
    ids = torch.randint(0, 19, (2, 4))
    torch.testing.assert_close(frozen.encode(ids)[0], original.encode(ids)[0])
    assert not frozen.encode(ids)[0].requires_grad
