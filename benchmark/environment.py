"""Execution environment recorded by the CPU benchmark runners."""

from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess


CPU_THREADS = 1


def cpu_model():
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as processor:
                return winreg.QueryValueEx(processor, "ProcessorNameString")[0].strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                label, _, value = line.partition(":")
                if label.strip() == "model name":
                    return value.strip()
        if system == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def benchmark_environment(packages):
    return dict(
        cpu=cpu_model(), architecture=platform.machine(), cpu_threads=CPU_THREADS,
        device="cpu", logical_cpus=os.cpu_count(), platform=platform.platform(),
        python_version=platform.python_version(),
        **{f"{name.replace('-', '_')}_version": version(name) for name in packages},
    )
