"""What decides the last digits of a result on this computer.

Two computers can end with slightly different models for the same config, seed, data and package
versions. PyTorch and NumPy choose their fastest instructions for the processor they find, and those
add many numbers up in another order. Computers round after every step, so another order can change
the last digit, and 150 rounds of training carry it on::

    (0.1 + 0.2) + 0.3 = 0.6000000000000001
    0.1 + (0.2 + 0.3) = 0.6

This record says which processor, instructions and numbers of threads a run used, so that two runs
that differ can be explained. It belongs to the computer, so it goes in ``provenance.json`` and in
the ``clock`` part of the event log, never in a file that is compared between two runs.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_info

# Environment variables that change the instructions or the number of threads, when they are set.
_SWITCHES = (
    "ATEN_CPU_CAPABILITY",
    "MKL_CBWR",
    "MKL_ENABLE_INSTRUCTIONS",
    "MKL_NUM_THREADS",
    "NPY_DISABLE_CPU_FEATURES",
    "NPY_ENABLE_CPU_FEATURES",
    "OMP_NUM_THREADS",
    "ONEDNN_MAX_CPU_ISA",
    "OPENBLAS_CORETYPE",
    "OPENBLAS_NUM_THREADS",
)


# ------------------------------------------------------------------------------------- processor
def _name_in_cpuinfo(text: str) -> str:
    """Find the processor's name in Linux's own description of it.

    Args:
        text: the content of ``/proc/cpuinfo``.

    Returns:
        The name, or an empty text when it has none, as on most ARM processors.
    """
    for line in text.splitlines():
        field, _, value = line.partition(":")
        if field.strip() == "model name":
            return value.strip()
    return ""


def _name_on_windows() -> str:
    """Read the processor's name from the Windows registry."""
    if sys.platform != "win32":
        return ""
    import winreg

    place = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, place) as key:
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()


def _name_on_macos() -> str:
    """Ask macOS for the processor's name."""
    command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def processor_name() -> str:
    """Return the processor's name, for example ``Intel(R) Xeon(R) Processor @ 2.10GHz``.

    Returns:
        The name, or the general description Python has when the system does not tell. A missing
        name is no reason to stop a run.
    """
    try:
        if sys.platform == "win32":
            name = _name_on_windows()
        elif sys.platform == "darwin":
            name = _name_on_macos()
        else:
            name = _name_in_cpuinfo(Path("/proc/cpuinfo").read_text(errors="replace"))
    except OSError:
        name = ""
    return name or platform.processor() or platform.machine()


# ------------------------------------------------------------------------------------- libraries
def _torch_record() -> dict[str, object]:
    """Say how PyTorch calculates: its instructions, for example ``AVX512``, and its threads."""
    return {
        "instructions": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
    }


def _numpy_instructions() -> list[str]:
    """List the groups of processor instructions that NumPy uses here.

    NumPy only prints them (``np.show_runtime``), so they are read where that function reads them.
    """
    core = getattr(np, "_core", None)
    inner = getattr(core, "_multiarray_umath", None)
    names = [*getattr(inner, "__cpu_baseline__", ()), *getattr(inner, "__cpu_dispatch__", ())]
    has = getattr(inner, "__cpu_features__", {})
    return [name for name in names if has.get(name)]


def _pool_record(pool: dict[str, object]) -> dict[str, object]:
    """Describe one library that calculates with several threads, without the folder it is in.

    Args:
        pool: its entry from ``threadpool_info``.

    Returns:
        Its name, version, the kind of processor it chose its instructions for, and its threads.
    """
    return {
        "library": pool.get("internal_api"),
        "version": pool.get("version"),
        "made_for": pool.get("architecture"),
        "threads": pool.get("num_threads"),
    }


def arithmetic_record() -> dict[str, Any]:
    """Describe how this process calculates right now.

    Call it after the engine has set PyTorch's number of threads. Nothing is changed by asking.

    Returns:
        ``processor``, ``torch``, ``numpy`` (its instructions), ``thread_pools`` (the libraries
        below NumPy, SciPy and PyTorch) and ``switches`` (environment variables that were set).
    """
    return {
        "processor": processor_name(),
        "torch": _torch_record(),
        "numpy": {"instructions": _numpy_instructions()},
        "thread_pools": [_pool_record(pool) for pool in threadpool_info()],
        "switches": {name: os.environ[name] for name in _SWITCHES if name in os.environ},
    }
