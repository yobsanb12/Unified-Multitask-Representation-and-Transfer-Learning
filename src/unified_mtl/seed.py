from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set Python, NumPy, and TensorFlow seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:  # not available on older TensorFlow releases
            pass
