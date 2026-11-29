"""Compare actual generation from the frozen-codec energy experiment and baselines."""
import argparse
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import judge, load, repeated_4grams
from stage2.schedules import rounds
from stage3.three_level.energy_probe import FrozenCodec, EnergyPredictor, summary
from stage3.three_level.train import visibility_of


@torch.inference_mode()
def generate(codec, model, visible, real, source, seed, temperature):
    b, device = len(real), real.device
    ids = torch.zeros_like(real)
    ids[:, :codec.prompt] = real[:, :codec.prompt]
    z = torch.zeros(b, codec.groups, codec.parts * codec.latent_dim, device=device)
    if source == 'posterior':
        mu, lv = codec.encode(real)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    token_rng = torch.Generator(device=device).manual_seed(seed + 1)
    order = rounds(visible, codec.prompt)
    for g in range(codec.groups):
        noise = torch.randn(b, 1, 1, codec.parts, codec.latent_dim, device=device, generator=noise_rng)
        if source == 'normal':
            z[:, g] = noise.reshape(b, -1)
        elif source == 'posterior':
            z[:, g] = mu[:, g] + (0.5 * lv[:, g]).exp() * noise.reshape(b, -1)
        else:
            h = model.history(ids)[:, g:g + 1]
            z[:, g] = model.sample(h, noise)[:, 0, 0]
        group_order = order[g * codec.group_size:(g + 1) * codec.group_size]
        for step in torch.unique(group_order).tolist():
            chosen = g * codec.group_size + (group_order == step).nonzero(as_tuple=True)[0]
            logits = codec.decode(ids, visible, z, chosen).float()
            words = torch.multinomial((logits / temperature).softmax(-1).flatten(0, 1), 1, generator=token_rng)
            ids[:, codec.prompt + chosen] = words.view(b, -1)
    return ids


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--arms', nargs='+', default=['targets8-s42', 'targets100-s42'])
    p.add_argument('--source', type=Path, default=Path('runs/three-level/reverse8g8-joint-zgroup-w1-cap16-s42/model.pt'))
    p.add_argument('--judge', type=Path, default=Path('runs/schedule-mask/causal-s43'))
    p.add_argument('--prompts', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=9021)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    autocast = precision_context(device, 'bf16')
    saved = torch.load(args.source, map_location='cpu', weights_only=True)
    c = saved['config']
    codec = FrozenCodec(c, saved['model']).to(device)
    del saved
    visible = visibility_of(c).to(device)
    data = Windows(Path(c['data']) / 'dev.bin', codec.length)
    real = data.batch(data.random_starts(random.Random(args.seed), args.prompts)).to(device)
    tokenizer = Tokenizer.from_file(str(Path(c['data']) / 'tokenizer.json'))
    jm, jv, jc = load(args.judge, device)
    assert jc['schedule'] == 'causal'
    jlength = jc['prompt'] + jc['blocks'] * jc['block_size']

    def score(ids):
        parts = []
        for g in range(codec.groups):
            end = codec.prompt + (g + 1) * codec.group_size
            assert end >= jlength
            per = [judge(jm, jv, chunk, jc['prompt'], jc['blocks'], jc['block_size'], autocast)[:, -codec.parts:]
                   for chunk in ids[:, end - jlength:end].split(args.batch_size)]
            parts.append(torch.cat(per))
        per = torch.stack(parts, 1).float().cpu()
        return {'judge_ce': summary(per.flatten(1).mean(1)),
                'judge_by_slot': per.mean((0, 1, 2)).tolist(),
                'repeated_4gram': repeated_4grams(ids[:, codec.prompt:]),
                'per_prompt_judge_ce': per.flatten(1).mean(1).tolist()}

    results = {'settings': {'prompts': args.prompts, 'seed': args.seed,
                            'temperature': args.temperature, 'judge': str(args.judge),
                            'note': 'Posterior sees true future. Judge CE is a fluency proxy, not model likelihood.'},
               'real': score(real)}
    for arm in ['normal', 'posterior'] + args.arms:
        model = None
        if arm not in ('normal', 'posterior'):
            saved = torch.load(args.root / arm / 'model.pt', map_location='cpu', weights_only=True)
            model = EnergyPredictor(c, codec.token.num_embeddings).to(device)
            model.load_state_dict(saved['model'], strict=True)
            model.eval()
            del saved
        chunks = []
        for offset in range(0, len(real), args.batch_size):
            with autocast():
                chunks.append(generate(codec, model, visible, real[offset:offset + args.batch_size],
                                       arm, args.seed + 100 + offset, args.temperature))
        ids = torch.cat(chunks)
        results[arm] = score(ids)
        results[arm]['examples'] = [
            {'prompt': tokenizer.decode(real[i, :codec.prompt].tolist()),
             'reference': tokenizer.decode(real[i, codec.prompt:].tolist()),
             'sample': tokenizer.decode(ids[i, codec.prompt:].tolist())} for i in range(min(4, len(real)))]
        if arm not in ('normal', 'posterior'):
            results[arm]['paired_judge_delta_vs_normal'] = summary(
                torch.tensor(results[arm]['per_prompt_judge_ce']) - torch.tensor(results['normal']['per_prompt_judge_ce']))
        print(json.dumps({'arm': arm, 'judge_ce': results[arm]['judge_ce'],
                          'rep4': results[arm]['repeated_4gram']}), flush=True)
        path = args.root / 'samples.json'
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
