"""Train/evaluate a standalone text VAE, with recoverable optimizer and RNG state.

python -m stage3.vae.train --out runs/vae-calm16-z128-s42
python -m stage3.vae.train --resume runs/vae-calm16-z128-s42/model.pt --steps 20000
python -m stage3.vae.train --evaluate runs/vae-calm16-z128-s42/best.pt --split test
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from common.data import Windows
from common.training import GracefulStop, append_record, precision_context
from .model import TextVAE, VAEConfig, vae_loss


def rng_state(data_rng, device):
    return {'data': data_rng.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}


def restore_rng(state, data_rng, device):
    data_rng.setstate(state['data'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda'])


def save_atomic(payload, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1)


def dataset_identity(data):
    metadata = json.loads((data / 'metadata.json').read_text(encoding='utf-8'))
    return metadata, {'tokenizer_sha256': metadata['tokenizer_sha256'],
                      'splits': {k: {'tokens': v['tokens'], 'tokens_sha256': v['tokens_sha256']}
                                 for k, v in metadata['splits'].items()}}


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(model, data, device, autocast, *, blocks=4096, batch_size=128, draws=1,
             seed=1042, robustness=False):
    was_training = model.training
    model.eval()
    starts = data.random_starts(random.Random(seed), blocks)
    generator = torch.Generator(device=device).manual_seed(seed)
    size = model.config.block_size
    totals = {}
    modes = [('mean', 0.0, 1), ('posterior', 1.0, draws)]
    if robustness:
        modes.append(('posterior_noise_x2', 2.0, draws))
    means, variances = [], []
    for begin in range(0, blocks, batch_size):
        ids = data.batch(starts[begin:begin + batch_size]).to(device)
        with autocast():
            mean, logvar = model.encode(ids)
        means.append(mean.cpu())
        variances.append(logvar.cpu())
        for name, scale, repetitions in modes:
            total = totals.setdefault(name, {'ce_sum': 0.0, 'correct': 0, 'exact': 0, 'blocks': 0,
                                             'correct_by_slot': torch.zeros(size),
                                             'ce_by_slot': torch.zeros(size)})
            for _ in range(repetitions):
                z = mean if scale == 0 else model.sample(mean, logvar, generator=generator, noise_scale=scale)
                with autocast():
                    logits = model.decode(z)
                nll = F.cross_entropy(logits.float().flatten(0, 1), ids.flatten(), reduction='none').view_as(ids)
                correct = logits.argmax(-1) == ids
                total['ce_sum'] += float(nll.sum())
                total['correct'] += int(correct.sum())
                total['exact'] += int(correct.all(-1).sum())
                total['blocks'] += len(ids)
                total['correct_by_slot'] += correct.sum(0).cpu()
                total['ce_by_slot'] += nll.sum(0).cpu()
    result = {}
    for name, total in totals.items():
        count = total['blocks']
        result[name] = {'ce': total['ce_sum'] / (count * size),
                        'token_accuracy': total['correct'] / (count * size),
                        'block_accuracy': total['exact'] / count,
                        'token_accuracy_by_slot': (total['correct_by_slot'] / count).tolist(),
                        'ce_by_slot': (total['ce_by_slot'] / count).tolist(),
                        'evaluated_blocks_with_draws': count}
    mean, logvar = torch.cat(means), torch.cat(variances)
    kl_dim = 0.5 * (mean.square() + logvar.exp() - 1 - logvar)
    kl_average = kl_dim.mean(0)
    result['latent'] = {'kl_per_block': float(kl_average.sum()),
                        'clipped_kl_per_block': float(kl_dim.clamp_min(model.config.kl_floor).sum(-1).mean()),
                        'active_dims_kl_gt_0.1': int((kl_average > 0.1).sum()),
                        'mean_posterior_std': float((0.5 * logvar).exp().mean()),
                        'mean_mu_std_across_blocks': float(mean.std(0).mean()),
                        'fraction_kl_below_floor': float((kl_dim < model.config.kl_floor).float().mean())}
    result['blocks'], result['draws'] = blocks, draws
    model.train(was_training)
    return result


def announce(record):
    compact = {k: v for k, v in record.items() if k not in ('mean', 'posterior', 'latent', 'posterior_noise_x2')}
    for name in ('mean', 'posterior', 'posterior_noise_x2'):
        if name in record:
            compact[name] = {k: record[name][k] for k in ('ce', 'token_accuracy', 'block_accuracy')}
    if 'latent' in record:
        compact['latent'] = record['latent']
    print(json.dumps(compact), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/prepared-1m'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--resume-lr', type=float, help='Explicitly change base LR when resuming')
    parser.add_argument('--resume-batch-size', type=int, help='Explicitly change training batch when resuming')
    parser.add_argument('--resume-beta', type=float, help='Explicitly change VAE KL weight when resuming')
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--split', choices=('train', 'dev', 'test'), default='dev')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--block-size', type=int, default=16)
    parser.add_argument('--latent-dim', type=int, default=128)
    parser.add_argument('--dim', type=int, default=512)
    parser.add_argument('--ff-dim', type=int, default=1280)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--token-dropout', type=float, default=0.15)
    parser.add_argument('--latent-dropout', type=float, default=0.15)
    parser.add_argument('--beta', type=float, default=0.001)
    parser.add_argument('--kl-floor', type=float, default=0.5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--eval-blocks', type=int, default=4096)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--eval-draws', type=int, default=1)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--target-token-accuracy', type=float, default=0.999)
    parser.add_argument('--target-block-accuracy', type=float, default=0.98)
    parser.add_argument('--target-patience', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    args = parser.parse_args()
    if sum(v is not None for v in (args.resume, args.evaluate)) > 1:
        parser.error('Use either --resume or --evaluate')
    if any(value is not None for value in (args.resume_lr, args.resume_batch_size, args.resume_beta)) and not args.resume:
        parser.error('--resume-lr, --resume-batch-size and --resume-beta require --resume')
    if args.resume_lr is not None and args.resume_lr <= 0:
        parser.error('--resume-lr must be positive')
    if args.resume_batch_size is not None and args.resume_batch_size < 1:
        parser.error('--resume-batch-size must be positive')
    if args.resume_beta is not None and args.resume_beta < 0:
        parser.error('--resume-beta must be nonnegative')
    if min(args.steps, args.batch_size, args.eval_blocks, args.eval_batch_size,
           args.eval_draws, args.eval_every, args.log_every, args.target_patience) < 1 or args.warmup < 0:
        parser.error('Counts must be positive and warmup must be nonnegative')
    torch.set_num_threads(4)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')
    autocast = precision_context(device, args.precision)
    checkpoint = torch.load(args.resume or args.evaluate, map_location='cpu', weights_only=True) if args.resume or args.evaluate else None
    data_path = Path(checkpoint['run']['data']) if checkpoint else args.data.resolve()
    metadata, identity = dataset_identity(data_path)
    if checkpoint and identity != checkpoint['data_identity']:
        raise RuntimeError('Dataset/tokenizer identity differs from the checkpoint')
    config = VAEConfig(**checkpoint['model_config']) if checkpoint else VAEConfig(
        metadata['vocab_size'], args.block_size, args.latent_dim, args.dim, args.ff_dim,
        args.layers, args.token_dropout, args.latent_dropout, args.beta, args.kl_floor)
    if args.resume_beta is not None:
        config.beta = args.resume_beta
    model = TextVAE(config).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint['model'], strict=True)
    if args.evaluate:
        result = {'kind': args.split, 'checkpoint': str(args.evaluate), 'step': checkpoint['step'],
                  'codec_sha256': fingerprint(model)} | evaluate(
            model, Windows(data_path / f'{args.split}.bin', config.block_size), device, autocast,
            blocks=args.eval_blocks, batch_size=args.eval_batch_size, draws=args.eval_draws,
            robustness=True)
        destination = args.out or args.evaluate.parent
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f'evaluation-{args.split}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        announce(result)
        return
    if checkpoint:
        if 'optimizer' not in checkpoint:
            raise ValueError('Resume requires model.pt with optimizer/RNG states; best.pt is weights only')
        out = args.resume.parent
        run = dict(checkpoint['run'])
        if args.resume_lr is not None:
            run['lr'] = args.resume_lr
        if args.resume_batch_size is not None:
            run['batch_size'] = args.resume_batch_size
        run['model_config'] = asdict(config)
    else:
        if args.out is None:
            parser.error('--out is required for a new run')
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        run |= {'data': str(data_path), 'out': str(out), 'model_config': asdict(config),
                'parameters': sum(p.numel() for p in model.parameters()), 'torch_version': str(torch.__version__),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'posterior_parameterization': 'logvar', 'data_identity': identity}
        (out / 'config.json').write_text(json.dumps(run, indent=2), encoding='utf-8')
    train, dev = (Windows(data_path / f'{split}.bin', config.block_size) for split in ('train', 'dev'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=run['lr'], betas=(0.9, 0.95),
                                 weight_decay=0.1, fused=device.type == 'cuda')
    data_rng = random.Random(run['seed'])
    step, tokens_seen, streak, elapsed = 0, 0, 0, 0.0
    best_score = (-1.0, -1.0, float('-inf'))
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        step, tokens_seen = checkpoint['step'], checkpoint['tokens_seen']
        best_score, streak, elapsed = tuple(checkpoint['best_score']), checkpoint['target_streak'], checkpoint['elapsed_seconds']
        restore_rng(checkpoint['rng'], data_rng, device)
        append_record(out / 'events.jsonl', {'kind': 'resume', 'from_step': step,
            'requested_steps': args.steps, 'stop_after': args.stop_after,
            'eval_blocks': args.eval_blocks, 'eval_draws': args.eval_draws,
            'lr': run['lr'], 'batch_size': run['batch_size'], 'beta': config.beta})
    del checkpoint
    started = time.perf_counter()
    if step == 0:
        initial = {'kind': 'dev', 'step': 0} | evaluate(model, dev, device, autocast,
            blocks=args.eval_blocks, batch_size=args.eval_batch_size, draws=args.eval_draws)
        append_record(out / 'metrics.jsonl', initial)
        announce(initial)
    last_step = min(args.steps, args.stop_after) if args.stop_after else args.steps
    if last_step <= step:
        raise ValueError('Requested final step must exceed the checkpoint step')
    reason = 'step_limit'
    with GracefulStop() as stop:
        while step < last_step:
            model.train()
            ids = train.batch(train.random_starts(data_rng, run['batch_size'])).to(device)
            with autocast():
                logits, mean, logvar = model(ids)
                loss, terms = vae_loss(logits, ids, mean, logvar, config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            step += 1
            lr = run['lr'] * min(1.0, step / max(1, run['warmup']))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
            tokens_seen += ids.numel()
            if step == 1 or step % args.log_every == 0:
                record = {'kind': 'train', 'step': step, 'loss': float(loss.detach()), 'lr': lr,
                          'grad_norm': float(grad_norm), 'tokens_seen': tokens_seen,
                          'elapsed_seconds': elapsed + time.perf_counter() - started,
                          **{k: float(v) for k, v in terms.items()}}
                append_record(out / 'metrics.jsonl', record)
                announce(record)
            requested_stop = stop.requested or (out / 'STOP').exists()
            if step % args.eval_every == 0 or step == last_step or requested_stop:
                metrics = {'kind': 'dev', 'step': step, 'tokens_seen': tokens_seen} | evaluate(
                    model, dev, device, autocast, blocks=args.eval_blocks,
                    batch_size=args.eval_batch_size, draws=args.eval_draws)
                append_record(out / 'metrics.jsonl', metrics)
                announce(metrics)
                sampled = metrics['posterior']
                score = (sampled['token_accuracy'], sampled['block_accuracy'], -sampled['ce'])
                payload = {'model': model.state_dict(), 'model_config': asdict(config), 'run': run,
                           'data_identity': identity, 'step': step, 'tokens_seen': tokens_seen, 'metrics': metrics}
                if score > best_score:
                    best_score = score
                    save_atomic(payload, out / 'best.pt')
                target = sampled['token_accuracy'] >= args.target_token_accuracy and sampled['block_accuracy'] >= args.target_block_accuracy
                streak = streak + 1 if target else 0
                save_atomic(payload | {'optimizer': optimizer.state_dict(), 'rng': rng_state(data_rng, device),
                                      'best_score': best_score, 'target_streak': streak,
                                      'elapsed_seconds': elapsed + time.perf_counter() - started}, out / 'model.pt')
                if requested_stop:
                    reason = 'requested_stop'
                    break
                if streak >= args.target_patience:
                    reason = 'dev_target_reached'
                    break
    final = {'step': step, 'stop_reason': reason, 'best_token_accuracy': best_score[0],
             'best_block_accuracy': best_score[1], 'tokens_seen': tokens_seen,
             'elapsed_seconds': elapsed + time.perf_counter() - started,
             'peak_gpu_allocated_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0}
    (out / 'final.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
    announce(final)


if __name__ == '__main__':
    main()
