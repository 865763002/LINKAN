"""Single-image or folder inference; ground truth is optional."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import SalObjDataset, read_rgb_image, read_gray_image
from models import build_model
from train import make_transform
from experiment_utils import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/linkan_cvc_demo.pth'))
    parser.add_argument('--input', type=Path, default=Path('examples/images'))
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/demo'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error('Model missing. Run python scripts/download_model.py first; see checkpoints/README.md.')
    if not 0 < args.threshold < 1 or args.threads < 1:
        parser.error('Use a threshold between 0 and 1 and a positive thread count.')
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'linkan-review-v1':
        raise ValueError('Expected the exported review checkpoint format.')
    cfg = checkpoint['config']
    model = build_model(cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(args.device).eval()
    transform = make_transform(cfg, train=False)
    display_cfg = copy.deepcopy(cfg)
    display_cfg['normalize'] = False
    display_transform = make_transform(display_cfg, train=False)
    files = [args.input] if args.input.is_file() else sorted(p for p in args.input.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError('Input must contain images with unique filename stems.')
    args.output.mkdir(parents=True, exist_ok=True)
    records, panels = [], []
    for path in files:
        image = read_rgb_image(str(path))
        if image is None:
            raise ValueError(f'Cannot read {path.name}')
        mask = read_gray_image(str(args.labels / (path.stem + '.png'))) if args.labels else None
        if args.labels and (mask is None or mask.shape != image.shape[:2]):
            raise ValueError(f'Missing or mismatched label for {path.name}')
        result = transform(image=image, **({'mask': mask} if mask is not None else {}))
        tensor = SalObjDataset._image_to_tensor(result['image']).unsqueeze(0).to(args.device)
        with torch.inference_mode():
            probability = model(tensor)['main'].sigmoid()[0, 0].cpu().numpy()
        prediction = probability > args.threshold
        Image.fromarray(prediction.astype(np.uint8) * 255).save(args.output / f'{path.stem}_mask.png')
        Image.fromarray(np.round(probability * 65535).astype(np.uint16)).save(args.output / f'{path.stem}_probability.png')
        display = display_transform(image=image)['image']
        overlay = display.copy()
        overlay[prediction] = (0.6 * overlay[prediction] + 0.4 * np.array([255, 64, 64])).astype(np.uint8)
        Image.fromarray(overlay).save(args.output / f'{path.stem}_overlay.png')
        row = {'image': path.name, 'original_hw': list(image.shape[:2]), 'output_hw': list(prediction.shape), 'threshold': args.threshold}
        pieces = [display]
        if mask is not None:
            target = SalObjDataset._label_to_tensor(result['mask'])[0].numpy().astype(bool)
            intersection = np.count_nonzero(prediction & target)
            row['dice'] = float((2 * intersection + 1e-6) / (np.count_nonzero(prediction) + np.count_nonzero(target) + 1e-6))
            row['iou'] = float((intersection + 1e-6) / (np.count_nonzero(prediction | target) + 1e-6))
            pieces.append(np.repeat((target.astype(np.uint8) * 255)[:, :, None], 3, axis=2))
        pieces.extend([np.repeat((prediction.astype(np.uint8) * 255)[:, :, None], 3, axis=2), overlay])
        panel = np.concatenate(pieces, axis=1)
        Image.fromarray(panel).save(args.output / f'{path.stem}_panel.png')
        panels.append(panel)
        records.append(row)
        print(json.dumps(row), flush=True)
    Image.fromarray(np.concatenate(panels, axis=0)).save(args.output / 'contact_sheet.png')
    (args.output / 'inference.json').write_text(json.dumps({'checkpoint': args.checkpoint.name, 'checkpoint_sha256': file_sha256(args.checkpoint), 'provenance': checkpoint['provenance'], 'grid': 'transformed_input', 'probability_png_scale': 65535, 'samples': records}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
