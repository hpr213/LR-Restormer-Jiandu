"""One-way evaluation of a frozen validation-selected checkpoint on the independent test set."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from factory import load_protocol, make_model, read_images, sha256
from metrics import Ctx, mask
from train import atomic_npz, predict_uint8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('restormer', 'k3'), required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--frozen', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    frozen = json.loads(args.frozen.read_text())
    record = next(row for row in frozen['records'] if row['seed'] == args.seed)
    arch = 'restormer' if args.model == 'restormer' else frozen['selected_arch']
    if args.model == 'restormer':
        checkpoint = Path(f'/root/autodl-tmp/external_baselines_1107/batch1_1108/core/restormer_s{args.seed}/best.pth')
    else:
        checkpoint = Path(record['checkpoint'])
        if sha256(checkpoint) != record['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint hash mismatch')
    protocol = load_protocol()
    model = make_model(arch, args.seed, protocol).cuda()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    inputs = read_images(args.data_dir, 'test_input_path', 2296)
    predictions, seconds = predict_uint8(model, inputs, args.batch)
    targets = np.load(args.data_dir / 'test_target_path.npz', allow_pickle=False)['images']
    originals = np.load(args.data_dir / 'test_input_path.npz', allow_pickle=False)['images']
    assert originals.shape == targets.shape == predictions.shape == (2296, 128, 128)
    assert predictions.dtype == np.uint8
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / 'test_predictions.npz'
    atomic_npz(prediction_path, predictions)
    keys = ['psnr', 'ssim', 'cov', 'h0', 'h2', 'm0', 'm2', 'cldice', 'iou']
    rows = []
    for index, (original, target, prediction) in enumerate(zip(originals, targets, predictions)):
        context = Ctx(target, original)
        metrics = context.full(prediction)
        metrics['ssim'] = float(structural_similarity(target, prediction, data_range=255))
        predicted_mask = mask(prediction)
        union = context.gt | predicted_mask
        intersection = context.gt & predicted_mask
        metrics['iou'] = float(intersection.sum() / max(int(union.sum()), 1))
        rows.append({'id': f'test_{index:05d}', **metrics})
    with (args.output / 'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', *keys])
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
    summary['valid_coverage_images'] = int(sum(np.isfinite(row['cov']) for row in rows))
    summary['images'] = len(rows)
    metadata = {
        'label': f'{arch}_seed{args.seed}_independent_test_frozen_best',
        'split': 'independent_test',
        'independent_test_used': True,
        'test_used_for_training_tuning_or_selection': False,
        'arch': arch,
        'seed': args.seed,
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'frozen_config_sha256': sha256(args.frozen),
        'prediction_sha256': sha256(prediction_path),
        'per_image_sha256': sha256(args.output / 'per_image.csv'),
        'inference_seconds': seconds,
        'test_input_sha256': sha256(args.data_dir / 'test_input_path.npz'),
        'test_target_sha256': sha256(args.data_dir / 'test_target_path.npz'),
        'source_group_bootstrap': 'not_available: no test source manifest was supplied',
        'summary': summary,
    }
    (args.output / 'summary.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
