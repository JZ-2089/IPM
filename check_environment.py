#!/usr/bin/env python3
"""Check whether the local or remote host is ready for the cardiac experiments."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path


def total_memory_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024**3
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return pages * page_size / 1024**3
    except Exception:
        return None
    return None


root = Path(__file__).resolve().parent
packages = ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "torch", "joblib"]
package_status = {name: bool(importlib.util.find_spec(name)) for name in packages}

report = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "cpu_count": os.cpu_count(),
    "memory_gb": total_memory_gb(),
    "free_disk_gb": shutil.disk_usage(root).free / 1024**3,
    "package_root": str(root),
    "data_archive_exists": (root / "data" / "fourchamber.tar.xz").exists(),
    "packages": package_status,
}

try:
    import torch

    report["torch_version"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()
    report["cuda_devices"] = [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
except Exception as exc:
    report["torch_error"] = str(exc)

print(json.dumps(report, indent=2))
report_path = Path(os.environ.get("FOURCHAMBER_ENVIRONMENT_JSON", root / "environment_check.json"))
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

if not report["data_archive_exists"]:
    raise SystemExit("Missing data/fourchamber.tar.xz")
