import torch
import torch.nn.functional as F
import os
import argparse
import random
import numpy as np

from models.unet_module import Encoder
from config import build_config
from data import build_different_dataloader


def compute_client_prototype(encoder, data_loader, device, max_samples=500, random_seed=None, use_all=False):
    """Average pooled shared-encoder features over the selected paired images."""

    encoder.eval()
    features = []

    if use_all:
        all_indices = list(range(len(data_loader.dataset)))
        selected_indices = all_indices
    else:
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)

        dataset_size = len(data_loader.dataset)

        selected_indices = random.sample(range(dataset_size), min(max_samples, dataset_size))
        selected_indices.sort()

    with torch.no_grad():
        if use_all or len(selected_indices) < len(data_loader.dataset):
            for idx in selected_indices:
                data = data_loader.dataset[idx]

                if not isinstance(data, (list, tuple)):
                    data = [data]
                else:
                    data = list(data)

                image = data[0]
                if isinstance(image, torch.Tensor):
                    image = image.unsqueeze(0)
                elif isinstance(image, np.ndarray):
                    image = torch.from_numpy(image).unsqueeze(0)

                if image.dim() == 3:
                    image = image.unsqueeze(1)
                elif image.dim() == 4:
                    pass
                else:
                    continue

                image = image.to(device)

                encoder_output = encoder(image)

                feature = F.adaptive_avg_pool2d(encoder_output, 1)
                feature = feature.squeeze(-1).squeeze(-1)

                features.append(feature.cpu())
        else:
            for idx, data in enumerate(data_loader):
                if idx >= max_samples:
                    break

                if len(data) < 2:
                    continue

                image = data[0]

                if image.dim() == 3:
                    image = image.unsqueeze(1)
                elif image.dim() == 4:
                    pass
                else:
                    continue

                image = image.to(device)

                encoder_output = encoder(image)

                feature = F.adaptive_avg_pool2d(encoder_output, 1)
                feature = feature.squeeze(-1).squeeze(-1)

                features.append(feature.cpu())

    if len(features) == 0:
        raise ValueError("No features extracted! Check data loader.")

    all_features = torch.cat(features, dim=0)
    prototype = all_features.mean(dim=0)

    return prototype


def main(args):
    if args.SOLVER.DEVICE == 'cuda':
        if hasattr(args.SOLVER, 'DEVICE_IDS') and len(args.SOLVER.DEVICE_IDS) > 0:
            gpu_id = args.SOLVER.DEVICE_IDS[0]
            torch.cuda.set_device(gpu_id)
            device = torch.device(f'cuda:{gpu_id}')
        else:
            device = torch.device('cuda:0')
    else:
        device = torch.device(args.SOLVER.DEVICE)

    print(f'Using device: {device}')

    print('\nCreating encoder...')
    encoder = Encoder(
        in_chans=args.MODEL.INPUT_DIM,
        out_chans=args.MODEL.OUTPUT_DIM,
        chans=32,
        num_pool_layers=4,
        drop_prob=0.0
    )
    encoder.to(device)

    if not args.checkpoint:
        print('Error: Please specify checkpoint path with --checkpoint')
        return

    if not os.path.exists(args.checkpoint):
        print(f'Error: Checkpoint not found at {args.checkpoint}')
        return

    print(f'\nLoading checkpoint from {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)

    if 'server_model' in checkpoint:
        server_state = checkpoint['server_model']
        server_state = {key.replace("module.", ""): val for key, val in server_state.items()}
        # A shared encoder-decoder checkpoint also contains decoder parameters.
        encoder_state = {key: value for key, value in server_state.items()
                         if key in encoder.state_dict()}
        encoder.load_state_dict(encoder_state, strict=True)
        print('[OK] Encoder loaded from server_model')
    else:
        print('[WARNING] Warning: No server_model found in checkpoint')
        return

    print('\nLoading validation data...')
    val_dataloaders, _ = build_different_dataloader(args, mode='val')

    print('\nComputing prototypes for known clients...')
    prototypes = {}

    for client_idx, client_name in enumerate(args.DATASET.CLIENTS):
        print(f'\nProcessing {client_name}...')
        val_loader = val_dataloaders[client_idx]

        try:
            prototype = compute_client_prototype(
                encoder,
                val_loader,
                device,
                max_samples=args.max_samples,
                random_seed=args.random_seed,
                use_all=args.use_all
            )
            prototypes[client_name] = prototype
            print(f'[OK] {client_name} prototype computed: shape {prototype.shape}')
        except Exception as e:
            print(f'[ERROR] Error computing prototype for {client_name}: {e}')
            continue

    if len(prototypes) > 0:
        checkpoint['prototypes'] = prototypes

        output_path = args.checkpoint.replace('.pth', '_with_prototypes.pth')
        if args.output:
            output_path = args.output

        torch.save(checkpoint, output_path)
        print(f'\n[OK] Prototypes saved to: {output_path}')
        print(f'\nPrototype summary:')
        for client_name, proto in prototypes.items():
            print(f'  {client_name}: shape {proto.shape}, norm {proto.norm().item():.4f}')
    else:
        print('\n[ERROR] No prototypes computed!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute prototypes for known clients")
    parser.add_argument(
        "--config",
        default="ct_dataset",
        help="Configuration name (default: ct_dataset)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for checkpoint with prototypes (default: original_name_with_prototypes.pth)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Maximum number of samples to use for computing prototype (default: 500)"
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42, set to None for no seed)"
    )
    parser.add_argument(
        "--use-all",
        action="store_true",
        help="Use all samples instead of max_samples (ignores max_samples)"
    )

    args = parser.parse_args()

    cfg = build_config(args.config)

    cfg.checkpoint = args.checkpoint
    cfg.output = args.output
    cfg.max_samples = args.max_samples
    cfg.random_seed = args.random_seed
    cfg.use_all = args.use_all

    main(cfg)
