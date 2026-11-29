import torch

from stage3.three_level.energy_probe import EnergyPredictor, FrozenCodec, energy, fingerprint
from stage3.three_level.model import ThreeLevelLM
from stage3.schedules import group_visibility


def small():
    c = dict(prompt=8, groups=2, parts=2, part_size=4, latent_dim=4,
             feedback_slots=2, dim=16, heads=2, ff_dim=32,
             history_layers=1, backbone_layers=1, sampler_layers=2)
    torch.manual_seed(12)
    return EnergyPredictor(c, 20)


def test_joint_energy_matches_explicit_pairs_and_gradients():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 4, requires_grad=True)
    y = torch.randn(2, 5, 4)
    actual = energy(x, y)[0]
    expected = []
    for b in range(2):
        attraction = sum((x[b, i] - y[b, j]).norm() for i in range(3) for j in range(5)) / 15
        spread = sum((x[b, i] - x[b, j]).norm() for i in range(3) for j in range(3) if i != j) / 6
        expected.append(attraction - spread / 2)
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


def test_history_cannot_read_current_or_future_group():
    model = small()
    ids = torch.randint(0, 20, (2, model.length))
    a = model.history(ids)
    changed = ids.clone()
    changed[:, model.prompt:] = (changed[:, model.prompt:] + 1) % 20
    b = model.history(changed)
    torch.testing.assert_close(a[:, 0], b[:, 0])
    assert not torch.allclose(a[:, 1], b[:, 1])


def test_noise_is_joint_and_energy_reaches_history_layers():
    model = small()
    ids = torch.randint(0, 20, (2, model.length))
    h = model.history(ids)
    noise = torch.randn(2, 2, 3, 2, 4, requires_grad=True)
    pred = model.sample(h, noise)
    # z of part 0 must depend on noise for part 1 through attention.
    derivative = torch.autograd.grad(pred[..., :4].sum(), noise, retain_graph=True)[0]
    assert derivative[..., 1, :].abs().sum() > 1e-7
    loss = energy(pred, torch.randn(2, 2, 5, 8))[0].mean()
    loss.backward()
    for name in ('token.weight', 'history_slots', 'backbone_layers.0.qkv.weight',
                 'noise_in.weight', 'sampler_out.weight'):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_sampler_draws_do_not_attend_across_independent_samples():
    model = small()
    h = torch.randn(2, 2, 2, 16)
    noise = torch.randn(2, 2, 3, 2, 4)
    before = model.sample(h, noise)
    changed = noise.clone()
    changed[:, :, 0] += 2
    after = model.sample(h, changed)
    torch.testing.assert_close(before[:, :, 1:], after[:, :, 1:])
    assert not torch.allclose(before[:, :, 0], after[:, :, 0])


def test_frozen_codec_independent_embedding_and_selected_queries():
    c = dict(prompt=8, groups=2, parts=2, part_size=4, latent_dim=4,
             feedback_slots=2, dim=16, heads=2, ff_dim=32, read_z='group',
             history_layers=1, backbone_layers=1, sampler_layers=2,
             posterior_layers=1, decoder_layers=2)
    source = ThreeLevelLM(20, 8, 2, parts=2, part_size=4, latent_dim=4,
                          dim=16, heads=2, ff_dim=32, feedback_slots=2,
                          posterior_layers=1, decoder_layers=2)
    codec = FrozenCodec(c, source.state_dict())
    predictor = EnergyPredictor(c, 20)
    assert codec.token.weight.data_ptr() != predictor.token.weight.data_ptr()
    ids = torch.randint(0, 20, (2, 24))
    mu, lv = codec.encode(ids)
    visible = group_visibility('causal', 8, 2, 2, 4, window=1)
    chosen = torch.tensor([0, 3, 7, 15])
    torch.testing.assert_close(codec.decode(ids, visible, mu)[:, chosen],
                               codec.decode(ids, visible, mu, chosen))
    before = fingerprint(codec)
    opt = torch.optim.AdamW(predictor.parameters(), lr=0.01)
    prediction = predictor.sample(predictor.history(ids), torch.randn(2, 2, 3, 2, 4))
    energy(prediction, mu[:, :, None])[0].mean().backward()
    opt.step()
    assert fingerprint(codec) == before
    torch.testing.assert_close(codec.encode(ids)[0], mu, rtol=0, atol=0)
    assert all(p.grad is None for p in codec.parameters())
