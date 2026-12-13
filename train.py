import torch
import time
import os
import datetime
import random
import copy
import numpy as np
import argparse
import csv

from models.unet_module import Encoder, EncoderDecoder, Unet_A
from models.loss import Criterion

from config import build_config
from pathlib import Path
from engine import evaluate, train_one_epoch_ours
from util.misc import get_rank
from data import build_different_dataloader


_ACTIVE_LOG_DIR = None


def _fl_key_is_encoder(key: str) -> bool:
    return any(enc_key in key for enc_key in ['enc_conv', 'down', 'bottleneck'])


def _fl_key_is_decoder(key: str) -> bool:
    return any(dec_key in key for dec_key in ['dec_conv', 'up', 'out_conv', 'out_act'])


def _fl_should_aggregate_key(key: str, share_way: str) -> bool:
    """Exclude local MSFTN and MoE-FEM parameters from aggregation."""

    key_lower = key.lower()
    if any(name in key_lower for name in ('msftn', 'moe_fem', 'ftn', 'moe_feb', 'local_out')):
        return False
    if share_way == 'encoder_decoder_ftn_local':
        return _fl_key_is_encoder(key) or _fl_key_is_decoder(key)

    return _fl_key_is_encoder(key)


def communication(args, server_model, models, client_weights):
    share_way = getattr(args.FL, 'SHARE_WAY', 'only_encoder')
    with torch.no_grad():
        server_state = server_model.state_dict()
        model_states = [model.state_dict() for model in models]

        if args.FL.MODEL_NAME.lower().find('fedbn') >= 0:
            for key in server_state.keys():
                if 'bn' in key or 'ftn' in key.lower():
                    continue
                if not _fl_should_aggregate_key(key, share_way):
                    continue

                temp = torch.zeros_like(server_state[key], dtype=torch.float32)
                for client_idx in range(len(client_weights)):
                    if key in model_states[client_idx]:
                        temp += client_weights[client_idx] * model_states[client_idx][key]
                server_state[key].data.copy_(temp)
                for client_idx in range(args.FL.CLIENTS_NUM):
                    if key in model_states[client_idx]:
                        model_states[client_idx][key].data.copy_(server_state[key])
        else:
            for key in server_state.keys():
                if not _fl_should_aggregate_key(key, share_way):
                    continue

                if 'num_batches_tracked' in key:
                    server_state[key].data.copy_(
                        model_states[0][key])
                else:
                    temp = torch.zeros_like(server_state[key])
                    for client_idx in range(len(client_weights)):
                        if key in model_states[client_idx]:
                            temp += client_weights[client_idx] * model_states[client_idx][key]
                    server_state[key].data.copy_(temp)
                    for client_idx in range(len(client_weights)):
                        if key in model_states[client_idx]:
                            model_states[client_idx][key].data.copy_(server_state[key])

    return server_model, models, None


def update_ema_model(ema_model, model, decay):
    """Update a local EMA teacher with the current client model."""
    with torch.no_grad():
        ema_state = ema_model.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if torch.is_floating_point(ema_value):
                ema_value.mul_(decay).add_(model_value, alpha=1.0 - decay)
            else:
                ema_value.copy_(model_value)


def create_all_model(args, share='encoder_decoder_ftn_local', client_num=6):
    """Initialize the shared backbone and matching personalized client models."""
    if client_num != len(args.DATASET.CLIENTS):
        raise ValueError("Client count must match DATASET.CLIENTS.")
    if share == 'encoder_decoder_ftn_local':
        server_model = EncoderDecoder()
    elif share == 'only_encoder':
        server_model = Encoder()
    else:
        raise ValueError(f"Unsupported sharing mode: {share}")
    device = torch.device(args.SOLVER.DEVICE)
    model_0 = Unet_A()
    models = [copy.deepcopy(model_0).to(device) for _ in args.DATASET.CLIENTS]
    for model in models:
        for key, value in server_model.state_dict().items():
            if key in model.state_dict() and 'ftn' not in key.lower():
                model.state_dict()[key].data.copy_(value)
    return server_model, models, None


def prlog(i):
    print(i)

    log_dir = _ACTIVE_LOG_DIR
    if log_dir is None:
        raise RuntimeError('Log directory has not been initialized')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'log.txt')
    with open(log_file, 'a+') as f:
        f.write(i)
        f.write('\n')


def main(args):
    global _ACTIVE_LOG_DIR

    seed_dir = 'stability_seed_{}'.format(args.SEED)
    args.OUTPUTDIR = os.path.join(args.OUTPUTDIR, args.FL.MODEL_NAME, seed_dir)
    args.LOGDIR = os.path.join(args.LOGDIR, args.FL.MODEL_NAME, seed_dir)
    args.TEST_OUTPUTDIR = os.path.join(args.TEST_OUTPUTDIR, args.FL.MODEL_NAME, seed_dir)
    os.makedirs(args.OUTPUTDIR, exist_ok=True)
    os.makedirs(args.LOGDIR, exist_ok=True)
    _ACTIVE_LOG_DIR = args.LOGDIR
    prlog('\n\n\n')
    prlog('New job assigned {}'.format(datetime.datetime.now().strftime('%Y-%m-%d-%H:%M')))
    prlog('\nconfig:\n{}\n'.format(args))
    for arg in vars(args):
        prlog('{}: {}\n'.format(arg, getattr(args, arg)))

    if args.SOLVER.DEVICE == 'cuda':
        if hasattr(args.SOLVER, 'DEVICE_IDS') and len(args.SOLVER.DEVICE_IDS) > 0:
            gpu_id = args.SOLVER.DEVICE_IDS[0]
            torch.cuda.set_device(gpu_id)
            device = torch.device(f'cuda:{gpu_id}')

            args.SOLVER.DEVICE = f'cuda:{gpu_id}'
            prlog(f'Using GPU: {gpu_id}')
        else:
            device = torch.device('cuda:0')
            args.SOLVER.DEVICE = 'cuda:0'
            prlog('Using GPU: 0 (default)')
    else:
        device = torch.device(args.SOLVER.DEVICE)
        prlog(f'Using device: {args.SOLVER.DEVICE}')

    # Seed before creating models so initialization is reproducible.
    seed = args.SEED + get_rank()

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if args.SOLVER.DEVICE == 'cuda' or 'cuda' in str(args.SOLVER.DEVICE):
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    prlog(f'Random seed set to: {seed} (base seed: {args.SEED}, rank: {get_rank()})')

    server_model, models, prev_models = create_all_model(args, args.FL.SHARE_WAY,
                                                             args.FL.CLIENTS_NUM)
    criterion = Criterion(args)

    start_epoch = 0

    client_weights = [1 / args.FL.CLIENTS_NUM for i in range(args.FL.CLIENTS_NUM)]

    server_model.to(device)
    for model in models:
        model.to(device)
    criterion.to(device)

    kd_cfg = getattr(args, 'KD', None)
    use_ema_teacher = kd_cfg is not None and getattr(kd_cfg, 'EMA_TEACHER', False)
    ema_teachers = None
    if use_ema_teacher:
        ema_teachers = [copy.deepcopy(model).to(device).eval() for model in models]
        for teacher in ema_teachers:
            for param in teacher.parameters():
                param.requires_grad_(False)
        prlog('EMA teacher distillation enabled: decay={}, warmup={}, lambda={}'.format(
            getattr(kd_cfg, 'EMA_DECAY', 0.99),
            getattr(kd_cfg, 'WARMUP_EPOCHS', 0),
            getattr(kd_cfg, 'LAMBDA_OUTPUT', 0.0)
        ))

    n_parameters = sum(p.numel() for p in server_model.parameters() if p.requires_grad)
    prlog('Volume of SERVER model params:    {:.2f} M'.format(n_parameters / 1024 / 1024))
    for idx, model in enumerate(models):
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        prlog('Volume of CLIENT {:<8s} params: {:.2f} M'.format(args.DATASET.CLIENTS[idx], n_parameters / 1024 / 1024))

    optimizers = [torch.optim.RMSprop(params=models[idx].parameters(), lr=args.SOLVER.LR[idx]) for idx in
                  range(args.FL.CLIENTS_NUM)]
    lr_schedulers = [torch.optim.lr_scheduler.StepLR(optimizers[idx], args.SOLVER.LR_DROP, args.SOLVER.LR_GAMMA) for idx
                     in range(args.FL.CLIENTS_NUM)]

    dataloader_train, _ = build_different_dataloader(args, mode='train')
    dataloader_val, _ = build_different_dataloader(args, mode='val')

    data_name = args.DATASET.CLIENTS

    if args.RESUME != '':
        checkpoint = torch.load(args.RESUME, map_location=device, weights_only=False)
        prlog('resume from %s' % args.RESUME)
        server_model.load_state_dict(checkpoint['server_model'], strict=True)
        for idx, client_name in enumerate(args.DATASET.CLIENTS):
            models[idx].load_state_dict(checkpoint['model_{}'.format(client_name)])
            optimizers[idx].load_state_dict(checkpoint['optimizer_{}'.format(client_name)])
            lr_schedulers[idx].load_state_dict(checkpoint['lr_scheduler_{}'.format((client_name))])
            if ema_teachers is not None and 'ema_teacher_{}'.format(client_name) in checkpoint:
                ema_teachers[idx].load_state_dict(checkpoint['ema_teacher_{}'.format(client_name)])
        start_epoch = checkpoint['epoch'] + 1

    start_time = time.time()

    # Monitor the fixed test split; do not select checkpoints using these scores.
    latest_eval_status = [None for _ in range(args.FL.CLIENTS_NUM)]
    eval_interval = args.TRAIN.EVAL_INTERVAL
    checkpoint_interval = args.TRAIN.CHECKPOINT_INTERVAL
    stability_csv_path = os.path.join(args.OUTPUTDIR, 'stability_metrics.csv')
    stability_fields = [
        'epoch', 'scope', 'num_samples', 'loss', 'NMSE', 'PSNR', 'SSIM', 'RMSE',
        'ema_teacher'
    ]
    if args.OUTPUTDIR and start_epoch == 0:
        with open(stability_csv_path, 'w', newline='') as csv_file:
            csv.DictWriter(csv_file, fieldnames=stability_fields).writeheader()

    for epoch in range(start_epoch, args.TRAIN.EPOCHS):
        prlog('------------------ Epoch {:<3d}---------------------'.format(epoch + 1))
        for client_idx in range(args.FL.CLIENTS_NUM):
            for _ in range(args.TRAIN.SMALL_EPOCHS):
                train_status = train_one_epoch_ours(args,
                                                    models[client_idx], server_model, prev_models, criterion,
                                                    dataloader_train[client_idx],
                                                    optimizers[client_idx], epoch, args.SOLVER.PRINT_FREQ, device,
                                                    client_name=data_name[client_idx],
                                                    ema_teacher=ema_teachers[client_idx] if ema_teachers is not None else None)

                prlog(' {:<11s}| Train Loss: {:.4f} | C_Loss: {:.4f} | P_Loss: {:.4f} | KD_Loss: {:.4f}'.format(data_name[client_idx],
                                                                                              train_status['loss'],
                                                                                              train_status['c_loss'],
                                                                                              train_status['p_loss'],
                                                                                              train_status.get('kd_loss', 0.0)))
                expert_probabilities = train_status.get('expert_probabilities')
                if expert_probabilities is not None:
                    probability_text = ', '.join(
                        'E{}: {:.2%}'.format(index + 1, probability)
                        for index, probability in enumerate(expert_probabilities)
                    )
                    prlog(
                        ' {:<11s}| MoE-FEM mean expert probabilities: [{}]'.format(
                            data_name[client_idx], probability_text
                        )
                    )

            lr_schedulers[client_idx].step()

        server_model, models, prev_models = communication(args, server_model, models, client_weights)
        # Update each local teacher once per communication round, after aggregation.
        if ema_teachers is not None:
            for client_idx in range(args.FL.CLIENTS_NUM):
                update_ema_model(ema_teachers[client_idx], models[client_idx],
                                 getattr(kd_cfg, 'EMA_DECAY', 0.99))

        if ((epoch + 1) % eval_interval == 0) or (epoch + 1 == args.TRAIN.EPOCHS):
            eval_rows = []
            for client_idx in range(args.FL.CLIENTS_NUM):
                model, val_loader = models[client_idx], dataloader_val[client_idx]
                eval_status = evaluate(args, model, criterion, val_loader, device, data_name[client_idx])
                latest_eval_status[client_idx] = eval_status
                eval_rows.append((data_name[client_idx], len(val_loader.dataset), eval_status))

            total_samples = sum(num_samples for _, num_samples, _ in eval_rows)
            metric_names = ('loss', 'NMSE', 'PSNR', 'SSIM', 'RMSE')
            weighted_status = {
                metric_name: sum(
                    num_samples * float(status[metric_name])
                    for _, num_samples, status in eval_rows
                ) / total_samples
                for metric_name in metric_names
            }

            if args.OUTPUTDIR:
                write_header = not os.path.exists(stability_csv_path)
                with open(stability_csv_path, 'a', newline='') as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=stability_fields)
                    if write_header:
                        writer.writeheader()
                    for client_name, num_samples, status in eval_rows:
                        writer.writerow({
                            'epoch': epoch + 1,
                            'scope': client_name,
                            'num_samples': num_samples,
                            'loss': float(status['loss']),
                            'NMSE': float(status['NMSE']),
                            'PSNR': float(status['PSNR']),
                            'SSIM': float(status['SSIM']),
                            'RMSE': float(status['RMSE']),
                            'ema_teacher': int(use_ema_teacher),
                        })
                    writer.writerow({
                        'epoch': epoch + 1,
                        'scope': 'ALL_CLIENTS_WEIGHTED',
                        'num_samples': total_samples,
                        **weighted_status,
                        'ema_teacher': int(use_ema_teacher),
                    })

            prlog(
                'Weighted TEST | Epoch {:03d} | Loss: {:.6f} | PSNR: {:.4f} | '
                'SSIM: {:.6f} | RMSE: {:.4f}'.format(
                    epoch + 1,
                    weighted_status['loss'],
                    weighted_status['PSNR'],
                    weighted_status['SSIM'],
                    weighted_status['RMSE'],
                )
            )

        if args.OUTPUTDIR and (((epoch + 1) % checkpoint_interval == 0) or
                               (epoch + 1 == args.TRAIN.EPOCHS)):
            Path(args.OUTPUTDIR).mkdir(parents=True, exist_ok=True)
            checkpoint_path = os.path.join(args.OUTPUTDIR, f'checkpoint-epoch_{(epoch + 1):04}.pth')
            checkpoint = {'server_model': server_model.state_dict()}
            for idx, client_name in enumerate(args.DATASET.CLIENTS):
                checkpoint.update({
                    'model_{}'.format(client_name): models[idx].state_dict(),
                    'optimizer_{}'.format(client_name): optimizers[idx].state_dict(),
                    'lr_scheduler_{}'.format((client_name)): lr_schedulers[idx].state_dict()
                })
                if ema_teachers is not None:
                    checkpoint.update({
                        'ema_teacher_{}'.format(client_name): ema_teachers[idx].state_dict()
                    })

            checkpoint.update({
                'epoch': epoch,
                'args': args,
            })

            torch.save(checkpoint, checkpoint_path)

    for idx, client_name in enumerate(args.DATASET.CLIENTS):
        final_status = latest_eval_status[idx]
        prlog('Fixed final-round results for CLIENT {:<8s} at epoch {}'.format(
            client_name, args.TRAIN.EPOCHS))
        prlog("Results ----------")
        prlog("NMSE: {:.4f}".format(final_status['NMSE']))
        prlog("PSNR: {:.4f}".format(final_status['PSNR']))
        prlog("SSIM: {:.4f}".format(final_status['SSIM']))
        prlog("RMSE: {:.4f}".format(final_status['RMSE']))
        prlog("------------------")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    prlog('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the personalized federated CT denoising model")
    parser.add_argument(
        "--config", default="ct_dataset", help="configuration name")
    parser.add_argument(
        "--seed", type=int, required=True, choices=(42, 2024, 3407),
        help="independent training seed for the EMA stability study")
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="optional GPU id; overrides SOLVER.DEVICE_IDS from the config")
    args = parser.parse_args()

    cfg = build_config(args.config)
    cfg.SEED = args.seed
    if args.gpu is not None:
        cfg.SOLVER.DEVICE_IDS = [args.gpu]
    main(cfg)
