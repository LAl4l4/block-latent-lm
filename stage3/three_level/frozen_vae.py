"""Frozen high-fidelity VAE + E/B/four-way Energy sampler pilot.

The pretrained VAE decoder is the third-stage realization baseline. This does
not train or evaluate the separate reverse-staggered token decoder.
"""

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
import torch.nn.functional as F

from common.data import Windows
from common.training import GracefulStop, append_record, precision_context
from stage3.vae.model import TextVAE, VAEConfig
from stage3.vae.train import dataset_identity, fingerprint, rng_state, restore_rng, save_atomic
from .energy_probe import EnergyPredictor, energy, summary


class FrozenVAE(nn.Module):
    def __init__(self, codec, prompt, groups, parts):
        super().__init__()
        self.codec = codec.requires_grad_(False).eval()
        self.prompt, self.groups, self.parts = prompt, groups, parts
        self.part_size = codec.config.block_size
        self.latent_dim = codec.config.latent_dim
        self.group_size = parts * self.part_size
        self.length = prompt + groups * self.group_size
        if prompt < self.group_size or prompt % self.group_size:
            raise ValueError('Prompt must contain a positive whole number of groups')
        self.eval()

    def train(self, mode=True):
        # Even a parent module's train() must not enable codec corruption/dropout.
        return super().train(False)

    @torch.no_grad()
    def encode(self, ids):
        if ids.shape[-1] != self.length:
            raise ValueError('Window length differs from the configured group layout')
        words = ids[:, self.prompt:].reshape(-1, self.groups, self.parts, self.part_size)
        mean, logvar = self.codec.encode(words)
        return mean.flatten(-2), logvar.flatten(-2)

    def decode(self, z):
        """z [B,G,P*L] -> logits [B,G*P*K,V], no real tokens or H."""
        parts = z.reshape(z.shape[0], -1, self.parts, self.latent_dim)
        logits = self.codec.decode(parts)
        return logits.flatten(1, -2)


def load_codec(path, device, prompt, groups, parts):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    codec = TextVAE(VAEConfig(**saved['model_config']))
    codec.load_state_dict(saved['model'], strict=True)
    info = {'source_step': saved['step'], 'source_data': saved['run']['data'],
            'source_data_identity': saved['data_identity'], 'config': saved['model_config']}
    return FrozenVAE(codec.to(device), prompt, groups, parts), info


@torch.inference_mode()
def reconstruction_check(codec, ids, autocast):
    totals = {name: [0.0, 0, 0, 0] for name in ('posterior', 'mean')}
    generator = torch.Generator(device=ids.device).manual_seed(1042)
    for chunk in ids.split(8):
        with autocast():
            mean, logvar = codec.encode(chunk)
            z = codec.codec.sample(mean, logvar, generator=generator)
            for name, latent in (('posterior', z), ('mean', mean)):
                logits = codec.decode(latent)
                expected = chunk[:, codec.prompt:]
                correct = logits.argmax(-1) == expected
                nll = F.cross_entropy(logits.float().flatten(0, 1), expected.flatten(), reduction='sum')
                blocks = correct.reshape(-1, codec.part_size)
                total = totals[name]
                total[0] += float(nll)
                total[1] += int(correct.sum())
                total[2] += int(blocks.all(-1).sum())
                total[3] += blocks.shape[0]
    return {name: {'ce': v[0] / (v[3] * codec.part_size),
                   'token_accuracy': v[1] / (v[3] * codec.part_size),
                   'block_accuracy': v[2] / v[3]} for name, v in totals.items()}


@torch.inference_mode()
def make_bank(codec, data, windows, autocast):
    starts = data.random_starts(random.Random(6301), windows)
    means, logvars = [], []
    for offset in range(0, windows, 8):
        ids = data.batch(starts[offset:offset + 8]).to(next(codec.parameters()).device)
        with autocast():
            mean, logvar = codec.encode(ids)
        means.append(mean.flatten(0, 1).cpu())
        logvars.append(logvar.flatten(0, 1).cpu())
    return {'mean': torch.cat(means), 'logvar': torch.cat(logvars), 'train_starts': starts,
            'note': 'Unconditional joint group bank from TRAIN only; no dev future is used.'}


def draw_bank(bank, shape, generator, device):
    indices = torch.randint(len(bank['mean']), shape, generator=generator, device=device)
    mean = bank['mean'][indices]
    logvar = bank['logvar'][indices]
    return mean + (0.5 * logvar).exp() * torch.randn(mean.shape, generator=generator, device=device)


@torch.inference_mode()
def evaluate(model, codec, ids, bank, autocast, batch_size=8, draws=32, targets=100):
    was_training = model.training
    model.eval()
    device = ids.device
    generator = torch.Generator(device=device).manual_seed(7301)
    target_rng = torch.Generator(device=device).manual_seed(7302)
    bank_rng = torch.Generator(device=device).manual_seed(7303)
    rows, hs = [], []
    for chunk in ids.split(batch_size):
        b = len(chunk)
        with autocast():
            mean, logvar = codec.encode(chunk)
            h = model.history(chunk)
            noise = torch.randn(b, model.groups, draws, model.parts, model.latent_dim,
                                device=device, generator=generator)
            prediction = model.sample(h, noise)
            shuffled = model.sample(h.roll(1, 0), noise)
            zero = model.sample(torch.zeros_like(h), noise)
        y = mean[:, :, None] + (0.5 * logvar[:, :, None]).exp() * torch.randn(
            b, model.groups, targets, mean.shape[-1], device=device, generator=target_rng)
        normal = torch.randn(prediction.shape, device=device, generator=bank_rng)
        # Keep the four parts from one training group together in this baseline.
        bank_samples = draw_bank(bank, (b, model.groups, draws), bank_rng, device)
        loss, attraction, spread = energy(prediction, y)
        wrong = energy(shuffled, y)[0]
        rows.append(torch.stack((loss, attraction, spread, wrong, energy(zero, y)[0],
                                 energy(normal, y)[0], energy(bank_samples, y)[0], wrong - loss), -1).mean(1).cpu())
        hs.append(h.float().cpu())
    values = torch.cat(rows)
    names = ('energy', 'attraction', 'spread', 'shuffled_energy', 'zero_h_energy',
             'normal_energy', 'unconditional_bank_energy', 'conditional_advantage')
    result = {name: summary(values[:, i]) for i, name in enumerate(names)}
    result |= {'h_std': float(torch.cat(hs).std(0).mean()), 'windows': len(ids),
               'draws': draws, 'targets': targets}
    model.train(was_training)
    return result


@torch.inference_mode()
def generate(model, codec, real, source, seed, bank=None):
    """Roll out decoded feedback, or explicitly use reference past for diagnostics."""
    b, device = len(real), real.device
    ids = torch.zeros_like(real)
    ids[:, :codec.prompt] = real[:, :codec.prompt]
    generator = torch.Generator(device=device).manual_seed(seed)
    oracle = codec.encode(real)[0] if source == 'posterior_mean' else None
    teacher_h = model.history(real) if source == 'teacher_forced' else None
    for group in range(codec.groups):
        if oracle is not None:
            z = oracle[:, group:group + 1]
        elif source == 'bank':
            z = draw_bank(bank, (b, 1), generator, device)
        else:
            noise = torch.randn(b, 1, 1, codec.parts, codec.latent_dim, generator=generator, device=device)
            if source == 'normal':
                z = noise.reshape(b, 1, -1)
            else:
                h = (teacher_h if teacher_h is not None else model.history(ids))[:, group:group + 1]
                if source == 'shuffled_h':
                    h = h.roll(1, 0)
                z = model.sample(h, noise)[:, :, 0]
        words = codec.decode(z).argmax(-1)
        begin = codec.prompt + group * codec.group_size
        ids[:, begin:begin + codec.group_size] = words
    return ids


def announce(record):
    compact = {k: v for k, v in record.items() if k not in ('optimizer', 'model')}
    print(json.dumps(compact), flush=True)


@torch.inference_mode()
def sample_report(model, codec, data, bank, autocast, run, out, prompts=64, checkpoint_step=None):
    from tokenizers import Tokenizer
    from stage2.mask.sample_eval import judge, load, repeated_4grams

    device = next(model.parameters()).device
    tokenizer = Tokenizer.from_file(str(Path(run['data']) / 'tokenizer.json'))
    ids = data.batch(data.random_starts(random.Random(9021), prompts)).to(device)
    judge_model, visible, jc = load(Path(run['judge']), device)
    if jc['schedule'] != 'causal' or jc['block_size'] != codec.part_size:
        raise ValueError('Judge must be causal and use the same token block size')
    jlength = jc['prompt'] + jc['blocks'] * jc['block_size']
    if codec.prompt + codec.group_size < jlength:
        raise ValueError('Prompt too short for the judge window')

    def score(words, reference_past=False):
        scores = []
        for group in range(codec.groups):
            end = codec.prompt + (group + 1) * codec.group_size
            window = words[:, end - jlength:end]
            if reference_past:
                window = torch.cat((ids[:, end - jlength:end - codec.group_size],
                                    words[:, end - codec.group_size:end]), -1)
            nll = torch.cat([judge(judge_model, visible, chunk, jc['prompt'], jc['blocks'],
                                   jc['block_size'], autocast)[:, -codec.parts:]
                             for chunk in window.split(8)])
            scores.append(nll.float().cpu())
        nll = torch.stack(scores, 1)
        continuation = words[:, codec.prompt:]
        return {'judge_ce': summary(nll.flatten(1).mean(1)),
                'judge_ce_by_slot': nll.mean((0, 1, 2)).tolist(),
                'repeated_4gram': repeated_4grams(continuation),
                'eos_rate': float((continuation == 2).any(-1).float().mean()),
                'per_prompt_judge_ce': nll.flatten(1).mean(1).tolist()}

    result = {'settings': {'prompts': prompts, 'judge': run['judge'], 'seed': 9021,
               'checkpoint_step': checkpoint_step, 'codec_sha256': run['codec_sha256'],
               'protocol': 'Fixed-length concatenated token stream, including EOS; no temperature filtering.',
               'note': 'Judge CE is a fluency proxy, not this model likelihood or a semantic score. Posterior sees the true future; teacher_forced uses reference past groups for both H and the judge context.'},
              'real': score(ids)}
    model.eval()
    for source in ('normal', 'bank', 'posterior_mean', 'model', 'shuffled_h', 'teacher_forced'):
        with autocast():
            words = torch.cat([generate(model, codec, chunk, source, 9121 + offset, bank)
                               for offset, chunk in enumerate(ids.split(8))])
        result[source] = score(words, reference_past=source == 'teacher_forced')
        result[source]['examples'] = [{'prompt': tokenizer.decode(ids[i, :codec.prompt].tolist(), skip_special_tokens=False),
            'reference': tokenizer.decode(ids[i, codec.prompt:].tolist(), skip_special_tokens=False),
            'sample': tokenizer.decode(words[i, codec.prompt:].tolist(), skip_special_tokens=False)}
            for i in range(min(8, len(ids)))]
        announce({'kind': 'samples', 'source': source, 'judge_ce': result[source]['judge_ce'],
                  'repeated_4gram': result[source]['repeated_4gram']})
    (out / 'samples.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec', type=Path, default=Path('runs/vae-calm16-z512-20261108-s42/best.pt'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--resume-lr', type=float)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--prompt', type=int, default=64)
    parser.add_argument('--groups', type=int, default=4)
    parser.add_argument('--parts', type=int, default=4)
    parser.add_argument('--dim', type=int, default=512)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--ff-dim', type=int, default=1280)
    parser.add_argument('--history-layers', type=int, default=2)
    parser.add_argument('--backbone-layers', type=int, default=2)
    parser.add_argument('--sampler-layers', type=int, default=4)
    parser.add_argument('--feedback-slots', type=int, default=4)
    parser.add_argument('--embedding-init', choices=('codec_copy', 'random'), default='codec_copy')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--targets', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--eval-windows', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=8)
    parser.add_argument('--eval-draws', type=int, default=32)
    parser.add_argument('--bank-windows', type=int, default=256)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--sample-prompts', type=int, default=64)
    parser.add_argument('--judge', type=Path, default=Path('runs/schedule-mask/causal-s43'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.resume and args.evaluate:
        parser.error('Use either --resume or --evaluate')
    if args.resume_lr is not None and (not args.resume or args.resume_lr <= 0):
        parser.error('--resume-lr requires --resume and a positive value')
    if min(args.steps, args.groups, args.parts, args.batch_size, args.targets,
           args.eval_every, args.eval_windows, args.eval_batch_size, args.bank_windows) < 1 or args.draws < 2 or args.eval_draws < 2:
        parser.error('Counts must be positive and Energy requires at least two predictions')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')
    autocast = precision_context(device, 'bf16')
    saved = torch.load(args.resume or args.evaluate, map_location='cpu', weights_only=True) if args.resume or args.evaluate else None
    if saved:
        run = dict(saved['run'])
        c = run['architecture']
        out = (args.resume or args.evaluate).parent
        codec, info = load_codec(Path(run['codec']), device, c['prompt'], c['groups'], c['parts'])
    else:
        if args.out is None:
            parser.error('--out is required for a new run')
        codec, info = load_codec(args.codec, device, args.prompt, args.groups, args.parts)
        c = {'prompt': args.prompt, 'groups': args.groups, 'parts': args.parts, 'part_size': codec.part_size,
             'latent_dim': codec.latent_dim, 'feedback_slots': args.feedback_slots, 'dim': args.dim,
             'heads': args.heads, 'ff_dim': args.ff_dim, 'history_layers': args.history_layers,
             'backbone_layers': args.backbone_layers, 'sampler_layers': args.sampler_layers}
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        data_path = args.data.resolve() if args.data else Path(info['source_data'])
        metadata, identity = dataset_identity(data_path)
        if identity['tokenizer_sha256'] != info['source_data_identity']['tokenizer_sha256']:
            raise ValueError('Data tokenizer differs from the VAE tokenizer')
        run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        run |= {'codec': str(args.codec.resolve()), 'data': str(data_path), 'out': str(out),
                'judge': str(args.judge.resolve()), 'architecture': c, 'data_identity': identity,
                'codec_info': info, 'codec_sha256': fingerprint(codec.codec),
                'decoder': 'frozen_pretrained_VAE_A', 'objective': 'joint_energy_A_minus_B_over_2',
                'note': 'No token CE or future-latent MSE trains E/B/S; reverse-staggered D is not used.'}
    metadata, identity = dataset_identity(Path(run['data']))
    if identity != run['data_identity'] or fingerprint(codec.codec) != run['codec_sha256']:
        raise RuntimeError('Frozen codec or dataset identity differs from this run')
    model = EnergyPredictor(c, metadata['vocab_size']).to(device)
    if saved:
        model.load_state_dict(saved['model'], strict=True)
    elif args.embedding_init == 'codec_copy':
        if model.token.weight.shape != codec.codec.token.weight.shape:
            raise ValueError('codec_copy requires matching embedding width; use --embedding-init random otherwise')
        with torch.no_grad():
            model.token.weight.copy_(codec.codec.token.weight)
    if model.token.weight.data_ptr() == codec.codec.token.weight.data_ptr():
        raise RuntimeError('Predictor must not share trainable storage with the frozen VAE')
    train = Windows(Path(run['data']) / 'train.bin', codec.length)
    dev = Windows(Path(run['data']) / 'dev.bin', codec.length)
    dev_ids = dev.batch(dev.random_starts(random.Random(1042), args.eval_windows)).to(device)
    if saved:
        bank = torch.load(out / 'bank.pt', map_location=device, weights_only=True)
    else:
        gate = reconstruction_check(codec, dev_ids[:64], autocast)
        (out / 'reconstruction.json').write_text(json.dumps(gate, indent=2), encoding='utf-8')
        announce({'kind': 'codec_gate', **gate})
        if gate['posterior']['token_accuracy'] < 0.99 or gate['posterior']['block_accuracy'] < 0.95:
            raise RuntimeError('New codec failed its standalone reconstruction gate')
        bank = make_bank(codec, train, args.bank_windows, autocast)
        save_atomic(bank, out / 'bank.pt')
        bank = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in bank.items()}
        run['parameters'] = sum(p.numel() for p in model.parameters())
        (out / 'config.json').write_text(json.dumps(run, indent=2), encoding='utf-8')

    def validate(step):
        result = {'kind': 'dev', 'step': step} | evaluate(model, codec, dev_ids, bank, autocast,
            args.eval_batch_size, args.eval_draws, 100)
        append_record(out / 'metrics.jsonl', result)
        announce(result)
        return result

    if args.evaluate:
        result = validate(saved['step'])
        (out / 'evaluation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        if args.sample_prompts:
            sample_report(model, codec, dev, bank, autocast, run, out, args.sample_prompts,
                          checkpoint_step=saved['step'])
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=run['lr'], betas=(0.9, 0.95),
                                 weight_decay=0.1, fused=device.type == 'cuda')
    data_rng = random.Random(run['seed'])
    noise_rng = torch.Generator(device=device).manual_seed(run['seed'] + 1)
    target_rng = torch.Generator(device=device).manual_seed(run['seed'] + 2)
    step, elapsed, tokens_seen, best_energy, best_step = 0, 0.0, 0, float('inf'), 0
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        step, elapsed, tokens_seen = saved['step'], saved['elapsed_seconds'], saved['tokens_seen']
        best_energy, best_step = saved['best_energy'], saved['best_step']
        restore_rng(saved['rng'], data_rng, device)
        noise_rng.set_state(saved['noise_rng'])
        target_rng.set_state(saved['target_rng'])
        if args.resume_lr is not None:
            run['lr'] = args.resume_lr
        append_record(out / 'events.jsonl', {'kind': 'resume', 'from_step': step,
                                            'requested_steps': args.steps, 'lr': run['lr']})
    else:
        validate(0)
    del saved
    started = time.perf_counter()
    limit = min(args.steps, args.stop_after) if args.stop_after else args.steps
    if limit <= step:
        raise ValueError('Requested final step must exceed the saved step')
    (out / 'status.json').write_text(json.dumps({'state': 'running', 'from_step': step, 'limit': limit}), encoding='utf-8')
    reason = 'step_limit'
    with GracefulStop() as stop:
        while step < limit:
            model.train()
            ids = train.batch(train.random_starts(data_rng, run['batch_size'])).to(device)
            with torch.no_grad(), autocast():
                mean, logvar = codec.encode(ids)
            target = mean[:, :, None] + (0.5 * logvar[:, :, None]).exp() * torch.randn(
                len(ids), codec.groups, run['targets'], mean.shape[-1], generator=target_rng, device=device)
            noise = torch.randn(len(ids), codec.groups, run['draws'], codec.parts, codec.latent_dim,
                                generator=noise_rng, device=device)
            with autocast():
                h = model.history(ids)
                prediction = model.sample(h, noise)
            loss, attraction, spread = energy(prediction, target)
            loss = loss.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            step += 1
            lr = run['lr'] * min(1.0, step / max(1, run['warmup']))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
            tokens_seen += len(ids) * codec.groups * codec.group_size
            if step == 1 or step % args.log_every == 0:
                record = {'kind': 'train', 'step': step, 'energy': float(loss.detach()),
                          'attraction': float(attraction.mean().detach()), 'spread': float(spread.mean().detach()),
                          'grad_norm': float(grad_norm), 'lr': lr, 'tokens_seen': tokens_seen,
                          'elapsed_seconds': elapsed + time.perf_counter() - started}
                append_record(out / 'metrics.jsonl', record)
                announce(record)
            requested = stop.requested or (out / 'STOP').exists()
            if step % args.eval_every == 0 or step == limit or requested:
                result = validate(step)
                payload = {'model': model.state_dict(), 'run': run, 'step': step,
                           'metrics': result, 'tokens_seen': tokens_seen}
                if result['energy']['mean'] < best_energy:
                    best_energy, best_step = result['energy']['mean'], step
                    save_atomic(payload, out / 'best.pt')
                save_atomic(payload | {'optimizer': optimizer.state_dict(), 'rng': rng_state(data_rng, device),
                            'noise_rng': noise_rng.get_state(), 'target_rng': target_rng.get_state(),
                            'best_energy': best_energy, 'best_step': best_step,
                            'elapsed_seconds': elapsed + time.perf_counter() - started}, out / 'model.pt')
                if requested:
                    reason = 'requested_stop'
                    break
    unchanged = fingerprint(codec.codec) == run['codec_sha256']
    if not unchanged or any(p.grad is not None for p in codec.parameters()):
        raise RuntimeError('Frozen codec changed or acquired gradients')
    final = {'step': step, 'best_step': best_step, 'best_energy': best_energy, 'stop_reason': reason,
             'codec_unchanged': unchanged, 'tokens_seen': tokens_seen,
             'elapsed_seconds': elapsed + time.perf_counter() - started,
             'peak_gpu_allocated_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0,
             'last_metrics': result}
    (out / 'final.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
    (out / 'status.json').write_text(json.dumps({'state': 'stopped', 'step': step, 'reason': reason}), encoding='utf-8')
    announce({k: v for k, v in final.items() if k != 'last_metrics'})
    if args.sample_prompts:
        best = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(best['model'], strict=True)
        sample_report(model, codec, dev, bank, autocast, run, out, args.sample_prompts,
                      checkpoint_step=best['step'])


if __name__ == '__main__':
    main()
