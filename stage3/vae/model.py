"""CALM-style two-stage FFN codec; decoder receives only the sampled latent.

Architecture and regularization follow shaochenze/calm's autoencoder, with
configurable chunk length and a local PyTorch implementation. This is an
adaptation, not a reproduction of CALM's data, tokenizer, or training scale.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from common.layers import RMSNorm, SwiGLU


@dataclass
class VAEConfig:
    vocab_size: int
    block_size: int = 16
    latent_dim: int = 128
    dim: int = 512
    ff_dim: int = 1280
    layers: int = 2
    token_dropout: float = 0.15
    latent_dropout: float = 0.15
    beta: float = 0.001
    kl_floor: float = 0.5

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.latent_dim, self.dim, self.ff_dim) < 1:
            raise ValueError('All model dimensions must be positive')
        if self.layers < 2 or self.layers % 2:
            raise ValueError('layers must be positive and even: half before and half after reshape')
        if not all(0 <= p < 1 for p in (self.token_dropout, self.latent_dropout)):
            raise ValueError('Dropout probabilities must be in [0, 1)')
        if self.beta < 0 or self.kl_floor < 0:
            raise ValueError('Regularization weights must be nonnegative')


class ResidualFFN(nn.Module):
    def __init__(self, dim, ff_dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ff = SwiGLU(dim, ff_dim)

    def forward(self, x):
        return x + self.ff(self.norm(x))


class TextVAE(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        c = config
        self.token = nn.Embedding(c.vocab_size, c.dim)
        self.encoder_layers = nn.ModuleList(ResidualFFN(c.dim, c.ff_dim) for _ in range(c.layers))
        self.squeeze = nn.Linear(c.block_size * c.dim, c.dim)
        self.encoder_norm = RMSNorm(c.dim)
        self.posterior = nn.Linear(c.dim, 2 * c.latent_dim)
        self.latent_in = nn.Linear(c.latent_dim, c.dim)
        self.decoder_layers = nn.ModuleList(ResidualFFN(c.dim, c.ff_dim) for _ in range(c.layers))
        self.expand = nn.Linear(c.dim, c.block_size * c.dim)
        self.decoder_norm = RMSNorm(c.dim)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, ids, *, corrupt=False):
        """Independent blocks [..., K] -> (mean, log VARIANCE), each [..., L]."""
        c = self.config
        if ids.shape[-1] != c.block_size:
            raise ValueError(f'Expected {c.block_size} tokens per block')
        if corrupt:
            keep = torch.rand(ids.shape, device=ids.device) >= c.token_dropout
            ids = ids * keep
        x = self.token(ids)
        half = c.layers // 2
        for layer in self.encoder_layers[:half]:
            x = layer(x)
        x = self.squeeze(x.flatten(-2))
        for layer in self.encoder_layers[half:]:
            x = layer(x)
        mean, logvar = self.posterior(self.encoder_norm(x)).float().chunk(2, -1)
        # FP32 exponentiation; bounds are numerical safeguards, not KL floors.
        return mean, logvar.clamp(-16, 8)

    @staticmethod
    def sample(mean, logvar, *, generator=None, noise_scale=1.0):
        noise = torch.randn(mean.shape, device=mean.device, dtype=torch.float32, generator=generator)
        return mean + noise_scale * (0.5 * logvar).exp() * noise

    def decode(self, z):
        """Latent [..., L] -> parallel token logits [..., K, V]; no token inputs."""
        c = self.config
        x = self.latent_in(z.to(self.latent_in.weight.dtype))
        half = c.layers // 2
        for layer in self.decoder_layers[:half]:
            x = layer(x)
        x = self.expand(x).unflatten(-1, (c.block_size, c.dim))
        for layer in self.decoder_layers[half:]:
            x = layer(x)
        return F.linear(self.decoder_norm(x), self.token.weight)

    def forward(self, ids):
        mean, logvar = self.encode(ids, corrupt=self.training)
        z = self.sample(mean, logvar)
        z = F.dropout(z, p=self.config.latent_dropout, training=self.training)
        return self.decode(z), mean, logvar

    def config_dict(self):
        return asdict(self.config)


def vae_loss(logits, ids, mean, logvar, config):
    """Token-mean CE + beta * per-block clipped KL / K (CALM loss divided by K)."""
    ce = F.cross_entropy(logits.float().flatten(0, -2), ids.flatten())
    kl_dim = 0.5 * (mean.float().square() + logvar.float().exp() - 1 - logvar.float())
    kl = kl_dim.sum(-1).mean()
    clipped_kl = kl_dim.clamp_min(config.kl_floor).sum(-1).mean()
    loss = ce + config.beta * clipped_kl / config.block_size
    return loss, {'ce': ce.detach(), 'kl_per_block': kl.detach(),
                  'clipped_kl_per_block': clipped_kl.detach()}


def load_frozen_codec(path, device='cpu'):
    """Load this module's best.pt/model.pt as a fixed Q/A, including its embedding."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = TextVAE(VAEConfig(**checkpoint['model_config']))
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).requires_grad_(False).eval()
