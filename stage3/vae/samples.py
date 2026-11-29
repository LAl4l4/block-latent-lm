"""Export random and imperfect reconstructions from a fixed codec checkpoint."""

import argparse
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from .model import TextVAE, VAEConfig
from .train import dataset_identity, fingerprint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--blocks', type=int, default=4096)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = VAEConfig(**checkpoint['model_config'])
    model = TextVAE(config).to(device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    data_path = Path(checkpoint['run']['data'])
    _, identity = dataset_identity(data_path)
    if identity != checkpoint['data_identity']:
        raise RuntimeError('Dataset/tokenizer differs from the checkpoint')
    tokenizer = Tokenizer.from_file(str(data_path / 'tokenizer.json'))
    data = Windows(data_path / f'{args.split}.bin', config.block_size)
    starts = data.random_starts(random.Random(1042), args.blocks)
    generator = torch.Generator(device=device).manual_seed(1042)
    autocast = precision_context(device, 'bf16')
    random_examples, errors = [], []
    for begin in range(0, len(starts), 128):
        positions = starts[begin:begin + 128]
        ids = data.batch(positions).to(device)
        with autocast():
            mean, logvar = model.encode(ids)
            mean_ids = model.decode(mean).argmax(-1)
            sampled_ids = model.decode(model.sample(mean, logvar, generator=generator)).argmax(-1)
        for offset, (original, reconstructed, average) in enumerate(zip(ids.tolist(), sampled_ids.tolist(), mean_ids.tolist())):
            correct = sum(a == b for a, b in zip(original, reconstructed))
            record = {'start': positions[offset], 'original': tokenizer.decode(original),
                      'posterior_sample': tokenizer.decode(reconstructed), 'posterior_mean': tokenizer.decode(average),
                      'original_ids': original, 'sampled_ids': reconstructed, 'mean_ids': average,
                      'sampled_correct_tokens': correct}
            if len(random_examples) < 16:
                random_examples.append(record)
            if correct < config.block_size and len(errors) < 32:
                errors.append(record)
    result = {'checkpoint': str(args.checkpoint), 'step': checkpoint['step'], 'split': args.split,
              'codec_sha256': fingerprint(model), 'scanned_blocks': args.blocks,
              'random_examples': random_examples, 'first_imperfect_examples': errors}
    destination = args.out or args.checkpoint.parent / f'reconstructions-{args.split}.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'out': str(destination), 'step': checkpoint['step'], 'imperfect_examples_saved': len(errors)}))


if __name__ == '__main__':
    main()
