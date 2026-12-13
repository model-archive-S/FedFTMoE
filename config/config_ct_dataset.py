"""Six-site CT configuration. Set CT_DATA_ROOT before launching a script."""
import os
from pathlib import Path
from yacs.config import CfgNode as CN

_C = CN()
_C.SEED = 42

_data_root = Path(os.environ.get('CT_DATA_ROOT', './datasets'))
_site_folders = [
    'LZU_PH_dose10', 'ZJU_GE_dose10', 'ZJU_UI_dose10',
    'LZU_PH_dose25', 'ZJU_GE_dose25', 'ZJU_UI_dose25',
]
_C.DATASET = CN()
_C.DATASET.CLIENTS = ['LZU_PH', 'ZJU_GE', 'ZJU_UI', 'LZU_PH25', 'ZJU_GE25', 'ZJU_UI25']
_C.DATASET.CLIENT_DATA_PATHS = [str(_data_root / site / 'train_norm') for site in _site_folders]
_C.DATASET.CLIENT_TEST_DATA_PATHS = [str(_data_root / site / 'test2_norm') for site in _site_folders]
_C.DATASET.SAMPLE_RATE = [1.0] * 6

_C.FL = CN()
_C.FL.CLIENTS_NUM = 6
# Preserve compatibility with existing checkpoint directories.
_C.FL.MODEL_NAME = 'Fed_CT_encdec_share_ftn_local'
# Aggregate the encoder and decoder; keep MSFTN, MoE-FEM and EMA teachers local.
_C.FL.SHARE_WAY = 'encoder_decoder_ftn_local'

_C.MODEL = CN()
_C.MODEL.INPUT_DIM = 1
_C.MODEL.OUTPUT_DIM = 1

_C.SOLVER = CN()
_C.SOLVER.DEVICE = 'cuda'
# Logical GPU index after applying CUDA_VISIBLE_DEVICES.
_C.SOLVER.DEVICE_IDS = [0]
_C.SOLVER.LR = [1e-4] * 6
_C.SOLVER.LR_DROP = 20
_C.SOLVER.LR_GAMMA = 0.1
_C.SOLVER.BATCH_SIZE = 4
_C.SOLVER.NUM_WORKERS = 4
_C.SOLVER.PRINT_FREQ = 10

_C.RESUME = ''
_C.OUTPUTDIR = './outputs/Fed_CT'
_C.LOGDIR = './logs'
_C.TEST_OUTPUTDIR = './test_outputs/Fed_CT'

_C.TRAIN = CN()
_C.TRAIN.EPOCHS = 80
_C.TRAIN.SMALL_EPOCHS = 1
# The fixed test split is monitored, not used to select a checkpoint.
_C.TRAIN.EVAL_INTERVAL = 10
_C.TRAIN.CHECKPOINT_INTERVAL = 10

_C.KD = CN()
_C.KD.EMA_TEACHER = True
_C.KD.EMA_DECAY = 0.995
_C.KD.WARMUP_EPOCHS = 10
_C.KD.LAMBDA_OUTPUT = 0.001


def get_cfg_defaults():
    """Return a mutable copy of the default configuration."""
    return _C.clone()
