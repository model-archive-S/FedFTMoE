"""Data loaders for the six paired CT sites."""
import torch
from torch.utils.data import DataLoader, DistributedSampler
from .ct_dataset import build_ct_dataset


def build_different_dataloader(args, mode='train'):
    """Return client loaders and dataset lengths in configuration order."""
    if mode not in ('train', 'val'):
        raise ValueError(f'Unsupported data split: {mode}')
    loaders, lengths = [], []
    for client_idx in range(args.FL.CLIENTS_NUM):
        dataset = build_ct_dataset(args, mode=mode, client_idx=client_idx)
        if not len(dataset):
            raise ValueError(f'No paired CT images found in {dataset.data_root}')
        lengths.append(len(dataset))
        if getattr(args, 'distributed', False):
            sampler = DistributedSampler(dataset, shuffle=(mode == 'train'))
        elif mode == 'train':
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)
        # Metrics are evaluated per image, preserving the original convention.
        batch_size = args.SOLVER.BATCH_SIZE if mode == 'train' else 1
        loaders.append(DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=args.SOLVER.NUM_WORKERS, pin_memory=True,
            drop_last=(mode == 'train'),
        ))
    return loaders, lengths
