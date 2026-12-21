"""
Device Management and Hardware Detection Utility.
Provides device selection and hardware reporting.
"""

import os
import torch


def cuda_is_usable() -> bool:
    """
    True only if CUDA is available AND this PyTorch build ships kernels for the GPU.
    Old GPUs (e.g. Kepler GT 710, sm_35) report as available but cannot run modern builds.
    """
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    if not arch_list:
        return True
    supported = {a.split("_")[1] for a in arch_list if a.startswith("sm_")}
    # A build for sm_XY runs on any GPU with the same major and a higher-or-equal minor.
    return any(int(a[:-1]) == major and int(a[-1]) <= minor for a in supported if a.isdigit())


def get_device(force_cpu: bool = False) -> torch.device:
    """
    Returns the appropriate PyTorch device: CUDA when the GPU is supported by this
    PyTorch build, otherwise CPU (e.g. Kepler GT 710 on PyTorch 2.x).
    """
    if force_cpu:
        return torch.device("cpu")
    if cuda_is_usable():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info(device: torch.device) -> dict:
    """
    Returns diagnostic information about the active compute device.
    """
    info = {"device_type": device.type}
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device)
        info["vram_total_gb"] = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
        info["vram_allocated_gb"] = round(torch.cuda.memory_allocated(device) / (1024**3), 2)
    else:
        info["device_name"] = "CPU (Host Processor)"
    return info
