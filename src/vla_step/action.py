"""Action normalization, denormalization, and chunk buffering for the VLA policy."""

from collections import deque
from typing import TypeVar

import numpy as np
import torch
from torch import Tensor

from .dataset import ACTION_NAMES

ACTION_DIM = len(ACTION_NAMES)
ArrayOrTensor = TypeVar("ArrayOrTensor", np.ndarray, Tensor)


def _validate_stats(mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean_arr = np.asarray(mean, dtype=np.float32)
    scale_arr = np.asarray(scale, dtype=np.float32)
    if mean_arr.shape != (ACTION_DIM,) or scale_arr.shape != (ACTION_DIM,):
        raise ValueError(f"Expected mean and scale with shape ({ACTION_DIM},).")
    if not (np.all(np.isfinite(mean_arr)) and np.all(np.isfinite(scale_arr))):
        raise ValueError("Action normalization statistics must be finite.")
    if np.any(scale_arr <= 0):
        raise ValueError("Action normalization scale must be strictly positive.")
    return mean_arr, scale_arr


def normalize_actions(
    actions: ArrayOrTensor,
    mean: np.ndarray,
    scale: np.ndarray,
) -> ArrayOrTensor:
    """Standardize (..., 7) actions using training-set mean and scale."""
    mean_arr, scale_arr = _validate_stats(mean, scale)
    if actions.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected actions with last dimension {ACTION_DIM}.")

    if isinstance(actions, Tensor):
        mean_t = torch.as_tensor(mean_arr, dtype=torch.float32, device=actions.device)
        scale_t = torch.as_tensor(scale_arr, dtype=torch.float32, device=actions.device)
        return (actions.to(torch.float32) - mean_t) / scale_t

    actions_arr = np.asarray(actions, dtype=np.float32)
    return (actions_arr - mean_arr) / scale_arr


def denormalize_actions(
    actions: ArrayOrTensor,
    mean: np.ndarray,
    scale: np.ndarray,
    clip_range: tuple[float, float] | None = (-1.0, 1.0),
) -> ArrayOrTensor:
    """Restore normalized (..., 7) predictions back to environment control scale."""
    mean_arr, scale_arr = _validate_stats(mean, scale)
    if actions.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected actions with last dimension {ACTION_DIM}.")

    if clip_range is not None:
        low, high = clip_range
        if low >= high:
            raise ValueError("clip_range must satisfy low < high.")

    if isinstance(actions, Tensor):
        mean_t = torch.as_tensor(mean_arr, dtype=torch.float32, device=actions.device)
        scale_t = torch.as_tensor(scale_arr, dtype=torch.float32, device=actions.device)
        restored = actions.to(torch.float32) * scale_t + mean_t
        if clip_range is not None:
            restored = restored.clamp(min=clip_range[0], max=clip_range[1])
        return restored

    restored_arr = np.asarray(actions, dtype=np.float32) * scale_arr + mean_arr
    if clip_range is not None:
        restored_arr = np.clip(restored_arr, clip_range[0], clip_range[1])
    return restored_arr


class ActionChunkQueue:
    """Hold up to `execute_steps` actions from a predicted (K, 7) chunk."""

    def __init__(self, execute_steps: int = 1):
        if execute_steps < 1:
            raise ValueError("execute_steps must be positive.")
        self.execute_steps = execute_steps
        self._buffer: deque[np.ndarray] = deque()

    def needs_prediction(self) -> bool:
        """Return True when no buffered actions remain."""
        return not self._buffer

    def clear(self) -> None:
        """Discard any remaining buffered actions (e.g., on episode reset)."""
        self._buffer.clear()

    def push(self, chunk: np.ndarray) -> None:
        """Store the first `execute_steps` steps from a (K, 7) action chunk."""
        chunk_arr = np.asarray(chunk, dtype=np.float32)
        if chunk_arr.ndim != 2 or chunk_arr.shape[1] != ACTION_DIM:
            raise ValueError(f"Expected an action chunk with shape (K, {ACTION_DIM}).")
        if len(chunk_arr) < self.execute_steps:
            raise ValueError(
                f"Chunk horizon ({len(chunk_arr)}) is shorter than execute_steps ({self.execute_steps})."
            )
        self._buffer.clear()
        for step_action in chunk_arr[: self.execute_steps]:
            self._buffer.append(step_action.copy())

    def pop(self) -> np.ndarray:
        """Return the next (7,) action to pass to the environment."""
        if not self._buffer:
            raise RuntimeError("ActionChunkQueue is empty; call push() first.")
        return self._buffer.popleft()
