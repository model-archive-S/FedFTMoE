import torch
import os
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

from models.loss import Criterion
from config import build_config
from data import build_different_dataloader
from util.measure import transfer_display_window, compute_measure
from util.metric import AverageMeter


def _prepare_batch(data, device):
    if len(data) < 2:
        raise ValueError(
            f"Expected at least 2 values (image, target) from dataloader, but got {len(data)}."
        )
    image, target = data[0], data[1]
    d = data[2] if len(data) >= 3 else None

    fnames = None
    if len(data) >= 4:
        maybe_fname = data[3]
        if isinstance(maybe_fname, (str, list, tuple)):
            fnames = list(maybe_fname) if not isinstance(maybe_fname, str) else [maybe_fname]
        elif d is not None and not isinstance(d, torch.Tensor) and isinstance(d, (str, list, tuple)):
            fnames = list(d) if not isinstance(d, str) else [d]
            d = None

    if image.dim() == 3:
        image = image.unsqueeze(1)
        target = target.unsqueeze(1) if target.dim() == 3 else target
    elif image.dim() != 4:
        raise ValueError(f"Unexpected image dimension: {image.dim()}, expected 3D or 4D")
    if target.dim() == 3:
        target = target.unsqueeze(1)

    image = image.to(device)
    target = target.to(device)

    if d is not None and not isinstance(d, (str, list, tuple)):
        if isinstance(d, torch.Tensor):
            d = d.to(device)
            if d.dim() == 0:
                d = d.expand(image.size(0))
            elif d.size(0) == 1 and image.size(0) > 1:
                d = d.expand(image.size(0))
        else:
            d = torch.tensor(d, device=device, dtype=image.dtype)
            if d.dim() == 0:
                d = d.expand(image.size(0))
    elif isinstance(d, (str, list, tuple)):
        fnames = list(d) if not isinstance(d, str) else [d]
        d = None
    return image, target, d, fnames


def _forward_model(model, image, d):
    if d is not None:
        try:
            return model(image, d)
        except TypeError:
            return model(image)
    return model(image)


def _to_display_uint8(img, data_type="CT"):
    display = transfer_display_window(img.detach(), data_type)
    return display.cpu().numpy().astype(np.uint8)


def _sample_stem(fnames, i, sample_idx):
    if fnames is not None and i < len(fnames) and fnames[i]:
        return os.path.splitext(os.path.basename(str(fnames[i])))[0]
    return f"sample_{sample_idx + i:04d}"


def _compute_batch_measures(target, pred, image=None):
    batch_size = target.size(0)
    recon_metrics = []
    input_metrics = []
    for i in range(batch_size):
        t_i = target[i:i + 1]
        p_i = pred[i:i + 1]
        recon_metrics.append(compute_measure(t_i, p_i))
        if image is not None:
            img_i = image[i:i + 1]
            if image.shape[1] == 3:
                img_i = image[i:i + 1, 1:2]
            input_metrics.append(compute_measure(t_i, img_i))
    return recon_metrics, input_metrics


def save_batch_images(image, recon, target, images_dir, start_idx, data_type="CT",
                      fnames=None):
    os.makedirs(images_dir, exist_ok=True)

    if image.shape[1] == 3:
        image = image[:, 1:2]

    image_disp = _to_display_uint8(image, data_type)
    recon_disp = _to_display_uint8(recon, data_type)
    target_disp = _to_display_uint8(target, data_type)

    batch_size = image_disp.shape[0]
    for i in range(batch_size):
        if fnames is not None and i < len(fnames) and fnames[i]:
            stem = str(fnames[i])

            stem = os.path.splitext(os.path.basename(stem))[0]
            Image.fromarray(image_disp[i, 0]).save(
                os.path.join(images_dir, f"{stem}_input.png")
            )
            Image.fromarray(recon_disp[i, 0]).save(
                os.path.join(images_dir, f"{stem}_recon.png")
            )
            Image.fromarray(target_disp[i, 0]).save(
                os.path.join(images_dir, f"{stem}_target.png")
            )
        else:
            idx = start_idx + i
            Image.fromarray(image_disp[i, 0]).save(
                os.path.join(images_dir, f"input_{idx:04d}.png")
            )
            Image.fromarray(recon_disp[i, 0]).save(
                os.path.join(images_dir, f"recon_{idx:04d}.png")
            )
            Image.fromarray(target_disp[i, 0]).save(
                os.path.join(images_dir, f"target_{idx:04d}.png")
            )
    return batch_size


@torch.no_grad()
def evaluate_and_save(args, model, criterion, data_loader, device, data_name,
                      images_dir=None, data_type="CT", metrics_txt_path=None):
    model.eval()
    criterion.eval()
    criterion.to(device)

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    rmse_meter = AverageMeter()
    in_psnr_meter = AverageMeter()
    in_ssim_meter = AverageMeter()
    in_rmse_meter = AverageMeter()

    loss_all = 0
    sample_idx = 0
    per_image_records = []
    loader = tqdm(data_loader, desc=f'Evaluating {data_name}', leave=False)

    for data in loader:
        image, target, d, fnames = _prepare_batch(data, device)
        outputs = _forward_model(model, image, d)

        loss = criterion(outputs, target)
        loss_all += loss['loss'].item()

        recon_metrics, input_metrics = _compute_batch_measures(target, outputs, image)
        batch_size = target.size(0)
        for i in range(batch_size):
            psnr, ssim_val, rmse = recon_metrics[i]
            in_psnr, in_ssim, in_rmse = input_metrics[i]
            psnr_meter.update(psnr, 1)
            ssim_meter.update(ssim_val, 1)
            rmse_meter.update(rmse, 1)
            in_psnr_meter.update(in_psnr, 1)
            in_ssim_meter.update(in_ssim, 1)
            in_rmse_meter.update(in_rmse, 1)
            per_image_records.append({
                'name': _sample_stem(fnames, i, sample_idx),
                'psnr': psnr,
                'ssim': ssim_val,
                'rmse': rmse,
            })

        if images_dir is not None:
            n = save_batch_images(
                image, outputs, target, images_dir, sample_idx, data_type, fnames=fnames
            )
            sample_idx += n
        else:
            sample_idx += batch_size

    loss_avg = loss_all / max(len(data_loader), 1)
    if images_dir is not None:
        print(f'  Saved {sample_idx} image triplets to: {images_dir}')

    if metrics_txt_path is not None:
        os.makedirs(os.path.dirname(metrics_txt_path) or '.', exist_ok=True)
        with open(metrics_txt_path, 'w', encoding='utf-8') as f:
            f.write(f'# Client: {data_name}\n')
            f.write(f'# Test samples: {len(per_image_records)}\n')
            f.write('image_name\tPSNR\tSSIM\tRMSE\n')
            for rec in per_image_records:
                f.write(
                    f"{rec['name']}\t{rec['psnr']:.6f}\t{rec['ssim']:.6f}\t{rec['rmse']:.6f}\n"
                )
            f.write(
                f"Average\t{psnr_meter.avg:.6f}\t{ssim_meter.avg:.6f}\t{rmse_meter.avg:.6f}\n"
            )
        print(f'  Saved per-image metrics to: {metrics_txt_path}')

    return {
        'loss': loss_avg,
        'NMSE': 0.0,
        'PSNR': psnr_meter.avg,
        'SSIM': ssim_meter.avg,
        'RMSE': rmse_meter.avg,
        'Input_PSNR': in_psnr_meter.avg,
        'Input_SSIM': in_ssim_meter.avg,
        'Input_RMSE': in_rmse_meter.avg,
    }


def create_all_model(args, share='encoder_decoder_ftn_local', client_num=6):
    """Use the same model construction as training."""
    from train import create_all_model as create_training_models
    server_model, models, _ = create_training_models(args, share, client_num)
    return server_model.to(args.SOLVER.DEVICE), models


def load_checkpoint(checkpoint_path, server_model, models, args):
    print(f'Loading checkpoint from {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    if 'server_model' in checkpoint:
        server_state = checkpoint['server_model']

        server_state = {key.replace("module.", ""): val for key, val in server_state.items()}
        server_model.load_state_dict(server_state, strict=True)
        print('[OK] Server model loaded')
    else:
        print('[WARNING] Warning: No server_model found in checkpoint')

    for idx, client_name in enumerate(args.DATASET.CLIENTS):
        model_key = f'model_{client_name}'
        if model_key in checkpoint:
            model_state = checkpoint[model_key]

            model_state = {key.replace("module.", ""): val for key, val in model_state.items()}
            models[idx].load_state_dict(model_state, strict=True)
            print(f'[OK] Client {client_name} model loaded')
        else:
            raise KeyError(f'Missing client weights: {model_key}')

    if 'epoch' in checkpoint:
        print(f'Checkpoint epoch: {checkpoint["epoch"]}')

    return checkpoint


def main(args):
    if args.TEST_OUTPUTDIR:
        test_output_dir = args.output_dir or os.path.join(
            args.TEST_OUTPUTDIR, args.FL.MODEL_NAME,
            Path(args.checkpoint).parent.name, Path(args.checkpoint).stem,
        )
        Path(test_output_dir).mkdir(parents=True, exist_ok=True)
    else:
        test_output_dir = None

    if args.SOLVER.DEVICE == 'cuda':
        if hasattr(args.SOLVER, 'DEVICE_IDS') and len(args.SOLVER.DEVICE_IDS) > 0:
            gpu_id = args.SOLVER.DEVICE_IDS[0]
            torch.cuda.set_device(gpu_id)
            device = torch.device(f'cuda:{gpu_id}')
            print(f'Using GPU: {gpu_id}')
        else:
            device = torch.device('cuda:0')
            print('Using GPU: 0 (default)')
    else:
        device = torch.device(args.SOLVER.DEVICE)
        print(f'Using device: {args.SOLVER.DEVICE}')

    args.SOLVER.DEVICE = str(device)
    print('\nCreating models...')
    server_model, models = create_all_model(args, args.FL.SHARE_WAY, args.FL.CLIENTS_NUM)
    server_model.to(device)
    for model in models:
        model.to(device)

    criterion = Criterion(args)
    criterion.to(device)

    checkpoint_path = args.checkpoint
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    load_checkpoint(checkpoint_path, server_model, models, args)

    print('\nLoading test data...')

    test_dataloaders, _ = build_different_dataloader(args, mode='val')

    for idx, client_name in enumerate(args.DATASET.CLIENTS):
        print(f'  {client_name}: {len(test_dataloaders[idx])} test samples')

    print('\n' + '='*60)
    print('Starting Testing...')
    print('='*60)

    all_results = []
    save_images = getattr(args, 'save_images', True)

    for client_idx in range(args.FL.CLIENTS_NUM):
        client_name = args.DATASET.CLIENTS[client_idx]
        model = models[client_idx]
        test_loader = test_dataloaders[client_idx]

        print(f'\n--- Testing Client: {client_name} ---')

        images_dir = None
        metrics_txt_path = None
        if test_output_dir:
            metrics_txt_path = os.path.join(test_output_dir, 'metrics', f'{client_name}.txt')
        if save_images and test_output_dir:
            images_dir = os.path.join(test_output_dir, 'images', client_name)
        eval_results = evaluate_and_save(
            args, model, criterion, test_loader, device, client_name,
            images_dir=images_dir, data_type='CT', metrics_txt_path=metrics_txt_path
        )

        all_results.append({
            'client': client_name,
            **eval_results
        })

        print(f'\n{client_name} Test Results:')
        print(f'  Loss:        {eval_results["loss"]:.6f}')
        print(f'  NMSE:        {eval_results["NMSE"]:.6f}')
        print(f'  PSNR:        {eval_results["PSNR"]:.4f} dB')
        print(f'  SSIM:        {eval_results["SSIM"]:.4f}')
        print(f'  RMSE:        {eval_results["RMSE"]:.6f}')
        print(f'  Input PSNR:  {eval_results["Input_PSNR"]:.4f} dB')
        print(f'  Input SSIM:  {eval_results["Input_SSIM"]:.4f}')
        print(f'  Input RMSE:  {eval_results["Input_RMSE"]:.6f}')

    print('\n' + '='*60)
    print('Test Summary')
    print('='*60)
    print(f'{"Client":<12} {"PSNR":>8} {"SSIM":>8} {"RMSE":>10} {"Input_PSNR":>12} {"Input_SSIM":>12} {"Input_RMSE":>12}')
    print('-'*60)
    for result in all_results:
        print(f'{result["client"]:<12} '
              f'{result["PSNR"]:>8.4f} '
              f'{result["SSIM"]:>8.4f} '
              f'{result["RMSE"]:>10.6f} '
              f'{result["Input_PSNR"]:>12.4f} '
              f'{result["Input_SSIM"]:>12.4f} '
              f'{result["Input_RMSE"]:>12.6f}')

    avg_psnr = sum(r['PSNR'] for r in all_results) / len(all_results)
    avg_ssim = sum(r['SSIM'] for r in all_results) / len(all_results)
    avg_rmse = sum(r['RMSE'] for r in all_results) / len(all_results)
    avg_input_psnr = sum(r['Input_PSNR'] for r in all_results) / len(all_results)
    avg_input_ssim = sum(r['Input_SSIM'] for r in all_results) / len(all_results)
    avg_input_rmse = sum(r['Input_RMSE'] for r in all_results) / len(all_results)

    print('-'*60)
    print(f'{"Average":<12} '
          f'{avg_psnr:>8.4f} '
          f'{avg_ssim:>8.4f} '
          f'{avg_rmse:>10.6f} '
          f'{avg_input_psnr:>12.4f} '
          f'{avg_input_ssim:>12.4f} '
          f'{avg_input_rmse:>12.6f}')
    print('='*60)

    if test_output_dir:
        result_file = os.path.join(test_output_dir, 'test_results.txt')
        with open(result_file, 'w') as f:
            f.write('Test Results\n')
            f.write('='*60 + '\n')
            f.write(f'Checkpoint: {checkpoint_path}\n')
            f.write(f'Test Data: {args.DATASET.CLIENT_TEST_DATA_PATHS}\n')
            f.write('='*60 + '\n\n')

            for result in all_results:
                f.write(f"Client: {result['client']}\n")
                f.write(f"  Loss:        {result['loss']:.6f}\n")
                f.write(f"  NMSE:        {result['NMSE']:.6f}\n")
                f.write(f"  PSNR:        {result['PSNR']:.4f} dB\n")
                f.write(f"  SSIM:        {result['SSIM']:.4f}\n")
                f.write(f"  RMSE:        {result['RMSE']:.6f}\n")
                f.write(f"  Input PSNR:  {result['Input_PSNR']:.4f} dB\n")
                f.write(f"  Input SSIM:  {result['Input_SSIM']:.4f}\n")
                f.write(f"  Input RMSE:  {result['Input_RMSE']:.6f}\n\n")

            f.write('Average Results:\n')
            f.write(f"  PSNR:        {avg_psnr:.4f} dB\n")
            f.write(f"  SSIM:        {avg_ssim:.4f}\n")
            f.write(f"  RMSE:        {avg_rmse:.6f}\n")
            f.write(f"  Input PSNR:  {avg_input_psnr:.4f} dB\n")
            f.write(f"  Input SSIM:  {avg_input_ssim:.4f}\n")
            f.write(f"  Input RMSE:  {avg_input_rmse:.6f}\n")

        print(f'\nResults saved to: {result_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test trained federated learning model on CT dataset")
    parser.add_argument(
        "--config",
        default="ct_dataset",
        help="Configuration name (default: ct_dataset)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the complete federated checkpoint"
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        default=True,
        help="Save input/recon/target PNGs with CT display window [-160, 240] (default: True)"
    )
    parser.add_argument(
        "--no_save_images",
        action="store_true",
        help="Disable saving reconstruction images"
    )

    parser.add_argument("--gpu", type=int, default=None, help="Logical GPU index")
    parser.add_argument("--output-dir", default=None, help="Override the result directory")
    args = parser.parse_args()

    cfg = build_config(args.config)

    cfg.checkpoint = args.checkpoint
    cfg.output_dir = args.output_dir
    if args.gpu is not None:
        cfg.SOLVER.DEVICE_IDS = [args.gpu]
    cfg.save_images = (not args.no_save_images) and args.save_images

    main(cfg)
