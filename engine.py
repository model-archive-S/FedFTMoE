import time
import os
import datetime
from typing import Iterable
import torch
import torch.nn.functional as F
from tqdm import tqdm
from util.metric import AverageMeter
from util.measure import compute_measure
from config import cfg


def prlog(i, args=cfg):
    print(i)

    log_dir = args.LOGDIR
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'log.txt')
    with open(log_file, 'a+') as f:
        f.write(i)
        f.write('\n')


def train_one_epoch_ours(args, model: torch.nn.Module, server_model: torch.nn.Module,
                           prev_models, criterion: torch.nn.Module,
                           data_loader: Iterable, optimizer: torch.optim.Optimizer,
                           epoch: int, print_freq: int, device: str, client_name='',
                           ema_teacher: torch.nn.Module = None):
    """Train with reconstruction and optional EMA output consistency loss.

    Legacy arguments and the zero p_loss field are retained for caller compatibility.
    No global-weight consistency penalty is applied.
    """
    model.train()
    loss_all = 0
    c_loss = 0
    p_loss = 0
    kd_loss_all = 0
    routing_probability_sum = None
    routing_sample_count = 0

    server_model.eval()
    if ema_teacher is not None:
        ema_teacher.eval()

    data_loader = tqdm(data_loader, desc=f'Training {client_name}', leave=False)

    for data in data_loader:
        if len(data) < 2:
            raise ValueError(f"Expected at least 2 values (image, target) from dataloader, but got {len(data)}")
        image, target = data[0], data[1]

        d = data[2] if len(data) >= 3 else None

        if image.dim() == 3:
            image = image.unsqueeze(1)
            target = target.unsqueeze(1)
        elif image.dim() == 4:
            pass
        else:
            raise ValueError(f"Unexpected image dimension: {image.dim()}, expected 3D or 4D")

        image = image.to(device)
        target = target.to(device)

        if d is not None:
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

        if hasattr(model, 'forward') and d is not None:
            try:
                outputs = model(image, d)
            except TypeError:
                outputs = model(image)
        else:
            outputs = model(image)

        routed_model = model.module if hasattr(model, 'module') else model
        moe_fem = getattr(routed_model, 'moe_fem', None)
        router_weights = getattr(moe_fem, 'last_router_weights', None)
        if router_weights is not None:
            batch_probability_sum = router_weights.detach().float().sum(dim=0)
            if routing_probability_sum is None:
                routing_probability_sum = torch.zeros_like(batch_probability_sum)
            routing_probability_sum.add_(batch_probability_sum)
            routing_sample_count += int(router_weights.size(0))

        loss = criterion(outputs, target)

        total_loss = loss['loss']
        kd_cfg = getattr(args, 'KD', None)
        use_ema_kd = (
            ema_teacher is not None
            and kd_cfg is not None
            and getattr(kd_cfg, 'EMA_TEACHER', False)
            and epoch >= getattr(kd_cfg, 'WARMUP_EPOCHS', 0)
            and getattr(kd_cfg, 'LAMBDA_OUTPUT', 0.0) > 0
        )
        if use_ema_kd:
            with torch.no_grad():
                if d is not None:
                    try:
                        teacher_outputs = ema_teacher(image, d)
                    except TypeError:
                        teacher_outputs = ema_teacher(image)
                else:
                    teacher_outputs = ema_teacher(image)
            kd_loss = F.mse_loss(outputs, teacher_outputs.detach())
            total_loss = total_loss + getattr(kd_cfg, 'LAMBDA_OUTPUT', 0.0) * kd_loss
            kd_loss_all += kd_loss.item()
        loss_all += loss['loss'].item()
        c_loss += loss['loss'].item()

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    c_loss_avg = c_loss / len(data_loader)
    p_loss_avg = p_loss / len(data_loader)
    kd_loss_avg = kd_loss_all / len(data_loader)
    loss_avg = loss_all / len(data_loader)
    global_step = int(epoch * len(data_loader) + len(data_loader))

    expert_probabilities = None
    if routing_probability_sum is not None and routing_sample_count > 0:
        expert_probabilities = (
            routing_probability_sum / float(routing_sample_count)
        ).cpu().tolist()

    return {"loss": loss_avg, "global_step": global_step, 'c_loss': c_loss_avg,
            'p_loss': p_loss_avg, 'kd_loss': kd_loss_avg,
            'expert_probabilities': expert_probabilities}


@torch.no_grad()
def evaluate(args, model, criterion, data_loader, device, data_name):
    model.eval()
    criterion.eval()
    criterion.to(device)

    # Retained output field for compatibility; NMSE is not computed here.
    nmse_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    rmse_meter = AverageMeter()

    in_psnr_meter = AverageMeter()
    in_ssim_meter = AverageMeter()
    in_rmse_meter = AverageMeter()

    start_time = time.time()

    loss_all = 0

    data_loader = tqdm(data_loader, desc=f'Evaluating {data_name}', leave=False)

    for data in data_loader:
        if len(data) < 2:
            raise ValueError(f"Expected at least 2 values (image, target) from dataloader, but got {len(data)}. "
                             f"Data format: {[type(d).__name__ if hasattr(d, '__class__') else str(type(d)) for d in data]}")
        image, target = data[0], data[1]

        d = data[2] if len(data) >= 3 else None

        if image.dim() == 3:
            image = image.unsqueeze(1)
        elif image.dim() == 4:
            pass
        else:
            raise ValueError(f"Unexpected image dimension: {image.dim()}, expected 3D or 4D")

        image = image.to(device)
        target = target.to(device)

        if d is not None:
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

        if hasattr(model, 'forward') and d is not None:
            try:
                outputs = model(image, d)
            except TypeError:
                outputs = model(image)
        else:
            outputs = model(image)

        loss = criterion(outputs, target)
        loss_all += loss['loss'].item()

        sample_psnr, sample_ssim, sample_rmse = compute_measure(target, outputs)
        input_psnr, input_ssim, input_rmse = compute_measure(target, image)

        psnr_meter.update(sample_psnr, 1)
        ssim_meter.update(sample_ssim, 1)
        rmse_meter.update(sample_rmse, 1)
        in_psnr_meter.update(input_psnr, 1)
        in_ssim_meter.update(input_ssim, 1)
        in_rmse_meter.update(input_rmse, 1)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    loss_avg = loss_all / len(data_loader)

    prlog(' {:<11s}|   Val Loss: {:.4f} Evaluate time {}'.format(
        data_name, loss_avg, total_time_str), args)
    prlog(' {:<11s}|   Output->GT: PSNR: {:.4f} SSIM: {:.4f} RMSE: {:.4f}'.format(
        data_name, psnr_meter.avg, ssim_meter.avg, rmse_meter.avg), args)
    prlog(' {:<11s}|   Input->GT:  PSNR: {:.4f} SSIM: {:.4f} RMSE: {:.4f}'.format(
        data_name, in_psnr_meter.avg, in_ssim_meter.avg, in_rmse_meter.avg), args)

    return {
        'loss': loss_avg,
        'NMSE': nmse_meter.avg,
        'PSNR': psnr_meter.avg,
        'SSIM': ssim_meter.avg,
        'RMSE': rmse_meter.avg,
        'Input_PSNR': in_psnr_meter.avg,
        'Input_SSIM': in_ssim_meter.avg,
        'Input_RMSE': in_rmse_meter.avg
    }
