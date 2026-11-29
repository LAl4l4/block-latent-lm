"""Frozen legacy posterior + fresh E/B/four-way energy sampler experiment.

This reconstructs the documented legacy architecture, not its unavailable source.
The frozen decoder must pass a reconstruction check before interpreting samples.
Run: python -m stage3.three_level.energy_probe --out runs/energy-frozen-20261106
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
import torch.nn.functional as F

from common.data import Windows
from common.layers import RMSNorm
from common.training import append_record, GracefulStop, precision_context
from stage2.models import TwoStreamLayer
from stage3.three_level.model import ThreeLevelLM, run_layers
from stage3.three_level.train import visibility_of


def blocks(c, n):
    return nn.ModuleList(TwoStreamLayer(c['dim'], c['heads'], c['ff_dim']) for _ in range(n))


def initialize(module):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)


def layout(module, c):
    for key in ('prompt', 'groups', 'parts', 'part_size', 'latent_dim', 'feedback_slots'):
        setattr(module, key, c[key])
    module.group_size = module.parts * module.part_size
    module.length = module.prompt + module.groups * module.group_size


class FrozenCodec(nn.Module):
    """Legacy context-free q and no-H decoder, strictly loaded from saved weights."""
    def __init__(self, c, state):
        super().__init__()
        layout(self, c)
        dim = c['dim']
        self.read_z = c['read_z']
        self.token = nn.Embedding(state['token.weight'].shape[0], dim)
        self.posterior_position = nn.Embedding(self.part_size, dim)
        self.posterior_layers = blocks(c, c['posterior_layers'])
        self.posterior_norm = RMSNorm(dim)
        self.posterior_out = nn.Linear(self.part_size * dim, 2 * self.latent_dim)
        self.position = nn.Embedding(self.length, dim)
        self.latent_in = nn.Linear(self.latent_dim, dim, bias=False)
        self.latent_token = nn.Parameter(torch.zeros(dim))
        self.latent_part = nn.Embedding(self.parts, dim)
        self.query = nn.Parameter(torch.zeros(dim))
        self.decoder_layers = blocks(c, c['decoder_layers'])
        self.decoder_norm = RMSNorm(dim)
        self.output = nn.Linear(dim, self.token.num_embeddings, bias=False)
        self.output.weight = self.token.weight
        self.load_state_dict({k: state[k] for k in self.state_dict()}, strict=True)
        self.requires_grad_(False)
        self.eval()

    def encode(self, ids):
        words = ids[:, self.prompt:].reshape(-1, self.part_size)
        x = self.token(words) + self.posterior_position.weight
        mask = torch.ones(self.part_size, self.part_size, dtype=torch.bool, device=ids.device)
        x = self.posterior_norm(run_layers(self.posterior_layers, x, mask))
        stats = self.posterior_out(x.flatten(1)).float()
        stats = stats.view(ids.shape[0], self.groups, self.parts, 2, self.latent_dim)
        return stats[..., 0, :].flatten(2), stats[..., 1, :].flatten(2).clamp(-8, 8)

    def decode(self, ids, visible, z, chosen=None):
        batch, n = ids.shape
        latent = self.latent_in(z.reshape(batch, -1, self.latent_dim).to(self.latent_in.weight.dtype))
        zp = torch.arange(latent.shape[1], device=ids.device)
        content = torch.cat((self.token(ids) + self.position.weight,
                             latent + self.latent_token + self.latent_part(zp % self.parts)), 1)
        if chosen is None:
            chosen = torch.arange(n - self.prompt, device=ids.device)
        targets = chosen + self.prompt
        own = chosen // self.part_size
        query = self.query + self.position(targets) + latent[:, own]
        total = content.shape[1]
        cm = torch.eye(total, dtype=torch.bool, device=ids.device)
        cm[:n, :n] |= visible
        rz = own[:, None] == zp if self.read_z == 'own' else own[:, None] // self.parts == zp // self.parts
        mask = torch.cat((cm, torch.cat((visible[targets], rz), 1)), 0)
        for layer in self.decoder_layers:
            content, query = layer(content, query, mask)
        return self.output(self.decoder_norm(query))


class EnergyPredictor(nn.Module):
    """Fresh history embedding/E/B; Gaussian noise tokens interact in four S layers."""
    history = ThreeLevelLM.history

    def __init__(self, c, vocab):
        super().__init__()
        layout(self, c)
        dim = c['dim']
        self.token = nn.Embedding(vocab, dim)
        self.history_position = nn.Embedding(self.group_size, dim)
        self.history_slots = nn.Parameter(torch.zeros(self.feedback_slots, dim))
        self.history_layers = blocks(c, c['history_layers'])
        self.history_norm = RMSNorm(dim)
        self.backbone_group = nn.Embedding(self.length // self.group_size, dim)
        self.backbone_slot = nn.Embedding(self.feedback_slots, dim)
        self.backbone_layers = blocks(c, c['backbone_layers'])
        self.backbone_norm = RMSNorm(dim)
        self.noise_in = nn.Linear(self.latent_dim, dim, bias=False)
        self.sampler_part = nn.Embedding(self.parts, dim)
        self.sampler_layers = blocks(c, c['sampler_layers'])
        self.sampler_norm = RMSNorm(dim)
        self.sampler_out = nn.Linear(dim, self.latent_dim)
        initialize(self)
        nn.init.normal_(self.history_slots, std=0.02)

    def sample(self, h, noise):
        # h [B,G,K,W], noise [B,G,M,P,D]; attention mixes all four noise tokens.
        b, g, draws, parts, _ = noise.shape
        slots = self.feedback_slots
        hh = h[:, :, None].expand(-1, -1, draws, -1, -1).reshape(-1, slots, h.shape[-1])
        x = self.noise_in(noise).reshape(-1, parts, h.shape[-1]) + self.sampler_part.weight
        x = torch.cat((hh, x), 1)
        mask = torch.ones(slots + parts, slots + parts, dtype=torch.bool, device=h.device)
        mask[:slots, slots:] = False
        x = run_layers(self.sampler_layers, x, mask)[:, slots:]
        return self.sampler_out(self.sampler_norm(x)).float().view(b, g, draws, -1)


def energy(samples, targets):
    """Per-condition A - B/2; L2 on the joint vector, unbiased off-diagonal B."""
    if samples.shape[-2] < 2 or samples.shape[:-2] != targets.shape[:-2]:
        raise ValueError('Need >=2 samples and matching condition dimensions')
    x, y = samples.float(), targets.float()
    attraction = torch.cdist(x, y, compute_mode='donot_use_mm_for_euclid_dist').mean((-1, -2))
    n = x.shape[-2]
    distance = torch.cdist(x, x, compute_mode='donot_use_mm_for_euclid_dist')
    off_diagonal = ~torch.eye(n, device=x.device, dtype=torch.bool)
    spread = distance[..., off_diagonal].mean(-1)
    return attraction - 0.5 * spread, attraction, spread


def summary(x):
    x = x.detach().double().cpu().flatten()
    mean = x.mean().item()
    se = x.std().item() / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return {'mean': mean, 'se': se, 'ci95': [mean - 1.96 * se, mean + 1.96 * se]}


def fingerprint(module):
    sha = hashlib.sha256()
    for k, v in module.state_dict().items():
        sha.update(k.encode())
        sha.update(v.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@torch.inference_mode()
def evaluate(model, codec, dev_ids, autocast, batch_size=16, draws=32):
    model.eval()
    device = dev_ids.device
    gen = torch.Generator(device=device).manual_seed(7301)
    rows, hs = [], []
    for begin in range(0, len(dev_ids), batch_size):
        ids = dev_ids[begin:begin + batch_size]
        b = len(ids)
        with autocast():
            mu, lv = codec.encode(ids)
            h = model.history(ids)
            noise = torch.randn(b, model.groups, draws, model.parts, model.latent_dim,
                                device=device, generator=gen)
            pred = model.sample(h, noise)
            shuffled = model.sample(h.roll(1, 0), noise)
            zero = model.sample(torch.zeros_like(h), noise)
        y = mu[:, :, None] + (0.5 * lv[:, :, None]).exp() * torch.randn(
            b, model.groups, 100, mu.shape[-1], device=device, generator=gen)
        loss, a, spread = energy(pred, y)
        normal = torch.randn(pred.shape, device=device, generator=gen)
        wrong = energy(shuffled, y)[0]
        rows.append(torch.stack((loss, a, spread, wrong, energy(zero, y)[0],
                                 energy(normal, y)[0], wrong - loss), -1).mean(1).cpu())
        hs.append(h.float().cpu())
    values, all_h = torch.cat(rows), torch.cat(hs)
    names = ('energy', 'attraction', 'spread', 'shuffled_energy', 'zero_h_energy',
             'normal_energy', 'conditional_advantage')
    out = {name: summary(values[:, i]) for i, name in enumerate(names)}
    out['h_std'] = all_h.std(0).mean().item()
    out['h_std_by_group'] = all_h.std(0).flatten(1).mean(1).tolist()
    out['windows'] = len(dev_ids)
    out['draws'], out['targets'] = draws, 100
    model.train()
    return out


@torch.inference_mode()
def reconstruction(codec, ids, visible, autocast):
    gen = torch.Generator(device=ids.device).manual_seed(1042)
    totals = {'posterior': [], 'mean': [], 'normal': []}
    for chunk in ids.split(8):
        with autocast():
            mu, lv = codec.encode(chunk)
            eps = torch.randn(mu.shape, device=ids.device, generator=gen)
            for name, z in [('posterior', mu + (0.5 * lv).exp() * eps), ('mean', mu), ('normal', eps)]:
                logits = codec.decode(chunk, visible, z).float()
                ce = F.cross_entropy(logits.flatten(0, 1), chunk[:, codec.prompt:].flatten(), reduction='none')
                totals[name].append(ce.view(len(chunk), -1).mean(1).cpu())
    return {k: summary(torch.cat(v)) for k, v in totals.items()}


def train_arm(args, c, codec, train, dev_ids, autocast, target_count):
    out = args.out / f'targets{target_count}-s{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = EnergyPredictor(c, codec.token.num_embeddings).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                 weight_decay=0.1, fused=args.device == 'cuda')
    rng = random.Random(args.seed)
    eps_gen = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    target_gen = torch.Generator(device=args.device).manual_seed(args.seed + 2)
    config = vars(args).copy() | {'out': str(out), 'source': str(args.source),
                                 'targets': target_count, 'architecture': c,
                                 'parameters': sum(p.numel() for p in model.parameters()),
                                 'codec_sha256': fingerprint(codec)}
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    started = time.perf_counter()
    initial = {'kind': 'dev', 'step': 0} | evaluate(model, codec, dev_ids, autocast)
    append_record(out / 'metrics.jsonl', initial)
    print(json.dumps({'arm': target_count, **initial}), flush=True)
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            ids = train.batch(train.random_starts(rng, args.batch_size)).to(args.device)
            with torch.no_grad(), autocast():
                mu, lv = codec.encode(ids)
            # Separate RNGs keep training windows and predictor noise paired across arms.
            target = mu[:, :, None] + (0.5 * lv[:, :, None]).exp() * torch.randn(
                len(ids), c['groups'], target_count, mu.shape[-1], device=args.device, generator=target_gen)
            eps = torch.randn(len(ids), c['groups'], 8, c['parts'], c['latent_dim'],
                              device=args.device, generator=eps_gen)
            with autocast():
                h = model.history(ids)
                prediction = model.sample(h, eps)
            loss, attraction, spread = energy(prediction, target)
            loss = loss.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            progress = max(0, step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (step / args.warmup if step <= args.warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
            if step == 1 or step % 100 == 0:
                rec = {'kind': 'train', 'step': step, 'energy': loss.item(),
                       'attraction': attraction.mean().item(), 'spread': spread.mean().item(),
                       'grad_norm': float(norm), 'lr': lr, 'seconds': time.perf_counter() - started}
                append_record(out / 'metrics.jsonl', rec)
                print(json.dumps({'arm': target_count, **rec}), flush=True)
            if step % args.eval_every == 0 or step == args.steps or stop.requested:
                final = {'kind': 'dev', 'step': step} | evaluate(model, codec, dev_ids, autocast)
                append_record(out / 'metrics.jsonl', final)
                print(json.dumps({'arm': target_count, **final}), flush=True)
                # Include optimizer/RNG states for a recoverable experiment checkpoint.
                saved = {'model': model.state_dict(), 'config': config, 'step': step,
                         'optimizer': optimizer.state_dict(), 'python_rng': rng.getstate(),
                         'noise_rng': eps_gen.get_state(), 'target_rng': target_gen.get_state(),
                         'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()
                         if args.device == 'cuda' else [], 'metrics': final}
                torch.save(saved, out / 'model.tmp')
                (out / 'model.tmp').replace(out / 'model.pt')
                if stop.requested:
                    break
    final['codec_unchanged'] = fingerprint(codec) == config['codec_sha256']
    assert final['codec_unchanged']
    final['seconds'] = time.perf_counter() - started
    (out / 'final.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
    return out, stop.requested


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('runs/three-level/reverse8g8-joint-zgroup-w1-cap16-s42/model.pt'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--targets', type=int, nargs='+', default=[8, 100])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--eval-windows', type=int, default=512)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    c = source['config']
    codec = FrozenCodec(c, source['model']).to(args.device)
    del source
    autocast = precision_context(torch.device(args.device), 'bf16')
    train = Windows(Path(c['data']) / 'train.bin', codec.length)
    dev = Windows(Path(c['data']) / 'dev.bin', codec.length)
    dev_ids = dev.batch(dev.random_starts(random.Random(1042), args.eval_windows)).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    gate = reconstruction(codec, dev_ids[:128], visibility_of(c).to(args.device), autocast)
    (args.out / 'reconstruction.json').write_text(json.dumps(gate, indent=2), encoding='utf-8')
    print(json.dumps({'reconstruction': gate}), flush=True)
    if not (2.0 < gate['posterior']['mean'] < 2.55 and gate['mean']['mean'] < gate['posterior']['mean']):
        raise RuntimeError('Reconstructed frozen decoder does not match legacy reconstruction; inspect before training')
    for count in args.targets:
        _, stopped = train_arm(args, c, codec, train, dev_ids, autocast, count)
        if stopped:
            break


if __name__ == '__main__':
    main()
