import torch

from stage3.three_level.energy_probe import EnergyPredictor, energy
from stage3.three_level.frozen_vae import FrozenVAE, generate
from stage3.vae.model import TextVAE, VAEConfig
from stage3.vae.train import fingerprint


def small():
    vae = TextVAE(VAEConfig(23, block_size=4, latent_dim=8, dim=16, ff_dim=32))
    codec = FrozenVAE(vae, prompt=8, groups=2, parts=2)
    config = dict(prompt=8, groups=2, parts=2, part_size=4, latent_dim=8,
                  feedback_slots=2, dim=16, heads=2, ff_dim=32,
                  history_layers=1, backbone_layers=1, sampler_layers=2)
    return codec, EnergyPredictor(config, 23)


def test_adapter_has_fixed_targets_independent_of_other_blocks():
    torch.manual_seed(1)
    codec, _ = small()
    codec.train()
    assert not codec.training and not codec.codec.training
    ids = torch.randint(0, 23, (2, codec.length))
    mean, logvar = codec.encode(ids)
    other = ids.clone()
    other[:, :codec.prompt] = (other[:, :codec.prompt] + 1) % 23
    torch.testing.assert_close(codec.encode(other)[0], mean)
    other[:, codec.prompt + 4:codec.prompt + 8] = (other[:, codec.prompt + 4:codec.prompt + 8] + 1) % 23
    reshaped = codec.encode(other)[0].reshape(2, 2, 2, 8)
    torch.testing.assert_close(reshaped[:, :, 0], mean.reshape(2, 2, 2, 8)[:, :, 0])
    assert mean.shape == logvar.shape == (2, 2, 16)
    assert codec.decode(mean).shape == (2, 16, 23)
    assert not mean.requires_grad


def test_energy_updates_predictor_without_changing_new_codec():
    torch.manual_seed(2)
    codec, predictor = small()
    ids = torch.randint(0, 23, (2, codec.length))
    with torch.no_grad():
        predictor.token.weight.copy_(codec.codec.token.weight)
    assert predictor.token.weight.data_ptr() != codec.codec.token.weight.data_ptr()
    before = fingerprint(codec)
    mean, logvar = codec.encode(ids)
    target = mean[:, :, None] + (0.5 * logvar[:, :, None]).exp() * torch.randn(2, 2, 3, 16)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=0.01)
    noise = torch.randn(2, 2, 3, 2, 8)
    loss = energy(predictor.sample(predictor.history(ids), noise), target)[0].mean()
    loss.backward()
    assert predictor.backbone_layers[0].qkv.weight.grad.abs().sum() > 0
    optimizer.step()
    assert fingerprint(codec) == before
    assert all(p.grad is None for p in codec.parameters())


def test_rollout_cannot_read_true_continuation():
    torch.manual_seed(3)
    codec, predictor = small()
    predictor.eval()
    real = torch.randint(0, 23, (2, codec.length))
    changed = real.clone()
    changed[:, codec.prompt:] = (changed[:, codec.prompt:] + 1) % 23
    a = generate(predictor, codec, real, 'model', 5)
    b = generate(predictor, codec, changed, 'model', 5)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[:, :codec.prompt], real[:, :codec.prompt])


def test_teacher_forced_diagnostic_uses_only_reference_past_groups():
    torch.manual_seed(4)
    codec, predictor = small()
    predictor.eval()
    real = torch.randint(0, 23, (2, codec.length))
    changed = real.clone()
    changed[:, codec.prompt:] = (changed[:, codec.prompt:] + 1) % 23
    teacher = generate(predictor, codec, real, 'teacher_forced', 6)
    other = generate(predictor, codec, changed, 'teacher_forced', 6)
    rollout = generate(predictor, codec, real, 'model', 6)
    end = codec.prompt + codec.group_size
    torch.testing.assert_close(teacher[:, :end], other[:, :end])
    torch.testing.assert_close(teacher[:, :end], rollout[:, :end])
