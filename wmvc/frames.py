"""Frame preprocessing, as in the paper code: drop the dashboard, resize to 64 x 64."""
import numpy as np
import torch
from PIL import Image

from .config import CROP_ROWS, FRAME_SIZE


def preprocess(obs: np.ndarray) -> np.ndarray:
    """96 x 96 x 3 observation -> 64 x 64 x 3 uint8 frame."""
    image = Image.fromarray(obs[:CROP_ROWS])
    return np.asarray(image.resize((FRAME_SIZE, FRAME_SIZE), Image.BILINEAR), dtype=np.uint8)


def to_tensor(frames_uint8) -> torch.Tensor:
    """(..., 64, 64, 3) uint8 (numpy or torch) -> (..., 3, 64, 64) float in [0, 1]."""
    x = frames_uint8 if isinstance(frames_uint8, torch.Tensor) else torch.from_numpy(np.array(frames_uint8))
    return x.movedim(-1, -3).float().div_(255.0)
