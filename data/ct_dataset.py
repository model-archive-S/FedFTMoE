import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import re


class CTDataset(Dataset):
    """Load paired, already normalized 2D *_dose*.npy and *_target.npy images."""

    def __init__(self, data_root, mode='train', sample_rate=1):
        self.data_root = data_root
        self.mode = mode
        self.sample_rate = sample_rate

        dose10_files = glob.glob(os.path.join(data_root, '*_dose*.npy'))
        dose10_files.sort()

        self.examples = []
        for dose10_file in dose10_files:
            base_name = re.sub(r'_dose\d+\.npy$', '', dose10_file)
            target_file = base_name + '_target.npy'

            if os.path.exists(target_file):
                fname = os.path.basename(base_name)
                self.examples.append((dose10_file, target_file, fname))

        if sample_rate < 1 and len(self.examples) > 0:
            if mode == 'train':
                random.shuffle(self.examples)
            num_examples = round(len(self.examples) * sample_rate)
            self.examples = self.examples[:num_examples]

        print(f'CT Dataset [{mode}] - Root: {data_root}, Samples: {len(self.examples)}')

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        dose10_file, target_file, fname = self.examples[idx]

        fname = os.path.splitext(os.path.basename(dose10_file))[0]

        d_value = 10.0
        dose_file_name = os.path.basename(dose10_file).lower()
        match = re.search(r'_dose(\d+)\.npy$', dose_file_name)
        if match:
            d_value = float(match.group(1))

        subsample = np.load(dose10_file).astype(np.float32)
        target = np.load(target_file).astype(np.float32)

        if subsample.ndim != 2:
            raise ValueError(
                f"Expected 2D data (H, W), but got {subsample.ndim}D data with shape {subsample.shape}. "
                f"Please ensure your npy files contain 2D images only."
            )

        if target.ndim != 2:
            raise ValueError(
                f"Expected 2D target data (H, W), but got {target.ndim}D data with shape {target.shape}. "
                f"Please ensure your npy files contain 2D images only."
            )

        if subsample.shape != target.shape:
            raise ValueError(
                f"Input and target shapes do not match: "
                f"subsample shape {subsample.shape} vs target shape {target.shape}"
            )

        subsample = torch.from_numpy(subsample).float()
        target = torch.from_numpy(target).float()

        subsample = subsample.unsqueeze(0)
        target = target.unsqueeze(0)

        # Encode dose10 as 0 and dose25 as 1; do not renormalize image intensities.
        d_value = (d_value - 10.0) / 15.0
        d = torch.tensor(d_value, dtype=torch.float32)

        return subsample, target, d, fname


def build_ct_dataset(args, mode='train', client_idx=0):
    if mode == 'train':
        if hasattr(args.DATASET, 'CLIENT_DATA_PATHS'):
            data_root = args.DATASET.CLIENT_DATA_PATHS[client_idx]
        else:
            data_root = args.DATASET.ROOT[client_idx] if isinstance(args.DATASET.ROOT, list) else args.DATASET.ROOT
    else:
        if hasattr(args.DATASET, 'CLIENT_TEST_DATA_PATHS'):
            data_root = args.DATASET.CLIENT_TEST_DATA_PATHS[client_idx]
        else:
            data_root = args.DATASET.ROOT[client_idx] if isinstance(args.DATASET.ROOT, list) else args.DATASET.ROOT

    if isinstance(args.DATASET.SAMPLE_RATE, list):
        sample_rate = args.DATASET.SAMPLE_RATE[client_idx] if client_idx < len(args.DATASET.SAMPLE_RATE) else 1.0
    else:
        sample_rate = args.DATASET.SAMPLE_RATE

    return CTDataset(data_root, mode=mode, sample_rate=sample_rate)
