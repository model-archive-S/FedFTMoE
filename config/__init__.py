"""Configuration entry point for the CT experiments."""
from .config_ct_dataset import get_cfg_defaults

cfg = get_cfg_defaults()


def build_config(name):
    """Return an independent configuration for each run."""
    if name != 'ct_dataset':
        raise KeyError(f"Unknown configuration: {name!r}. Use --config ct_dataset.")
    return get_cfg_defaults()
