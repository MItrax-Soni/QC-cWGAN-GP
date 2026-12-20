"""
Atomic Checkpointing Engine for Fault-Tolerant Extended GAN Training.
Implements crash-proof atomic writes (temp-write + atomic-swap) to guarantee that
checkpoints are never corrupted by unexpected power loss, crashes, or user interrupts.
"""

import os
import random
import numpy as np
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim


def capture_rng_states() -> Dict[str, Any]:
    """Captures all random number generator states for deterministic resumption."""
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state()
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restores random number generator states."""
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    # RNG states must be CPU ByteTensors; torch.load(map_location="cuda") moves them to the GPU.
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"].cpu())
    if "torch_cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["torch_cuda"]])


def save_checkpoint(
    checkpoint_dir: str,
    epoch: int,
    global_step: int,
    generator: nn.Module,
    critic: nn.Module,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    history: list,
    config: dict,
    is_historical: bool = False,
    extra_data: Optional[dict] = None
) -> str:
    """
    Saves a complete training checkpoint atomically.
    Overwrites 'latest.pt' safely and writes 'epoch_XXXX.pt' for historical milestones.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "generator_state": generator.state_dict(),
        "critic_state": critic.state_dict(),
        "optimizer_g_state": opt_g.state_dict(),
        "optimizer_d_state": opt_d.state_dict(),
        "rng_states": capture_rng_states(),
        "history": history,
        "config": config
    }
    if extra_data:
        state["extra_data"] = extra_data

    # 1. Atomic save for 'latest.pt'
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    temp_path = os.path.join(checkpoint_dir, "latest_tmp.pt")

    # Write to temporary file first
    torch.save(state, temp_path)
    
    # Atomic file rename (POSIX and Windows replace)
    os.replace(temp_path, latest_path)

    # 2. Historical checkpoint (if milestone epoch)
    if is_historical:
        hist_dir = os.path.join(checkpoint_dir, "historical")
        os.makedirs(hist_dir, exist_ok=True)
        hist_path = os.path.join(hist_dir, f"epoch_{epoch:04d}.pt")
        torch.save(state, hist_path)

    return latest_path


# State-dict keys used by the different trainers in this project.
GENERATOR_STATE_KEYS = ("generator_state", "generator_state_dict")  # cWGAN-GP, cGAN
CRITIC_STATE_KEYS = ("critic_state", "critic_state_dict")
VAE_STATE_KEYS = ("model_state_dict",)


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str,
    candidate_keys: tuple,
    device: torch.device = None,
) -> Dict[str, Any]:
    """
    Loads trained weights into `model`, failing loudly if they are unavailable.

    Never falls back to randomly initialised weights: samples or metrics produced
    from an untrained model would be silently invalid.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first or pass the correct checkpoint path. "
            "Refusing to continue with untrained (random) weights."
        )
    ckpt = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=False)
    for key in candidate_keys:
        if key in ckpt:
            model.load_state_dict(ckpt[key])
            return ckpt
    raise KeyError(
        f"None of the keys {candidate_keys} were found in checkpoint {checkpoint_path}. "
        f"Available keys: {sorted(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__}"
    )
