# FedFTMoE

FedFTMoE: Tackling Data Heterogeneity in LDCT Denoising via Mixture-of-Experts and Feature Transformation

## Environment

Use Python 3.8 or newer. Install a PyTorch build suitable for your CUDA
environment, then install the remaining dependencies:


## Training

Run commands from this directory. The examples use Bash on Linux:

```bash
export CT_DATA_ROOT=/path/to/datasets
CUDA_VISIBLE_DEVICES=0 python train.py --config ct_dataset --seed 42 --gpu 0
```

To run the three provided seeds sequentially:

```bash
CUDA_VISIBLE_DEVICES=0 bash seeds_42_2024_3407.sh 0
```

## Testing

```bash
CUDA_VISIBLE_DEVICES=0 bash test.sh \
  --checkpoint outputs/Fed_CT/Fed_CT_encdec_share_ftn_local/stability_seed_42/checkpoint-epoch_0080.pth \
  --gpu 0 --no_save_images \
  --output-dir test_outputs/seed_42
```

The implementation is developed with reference to the codebase of *Specificity-Preserving Federated Learning for MR Image Reconstruction*.
