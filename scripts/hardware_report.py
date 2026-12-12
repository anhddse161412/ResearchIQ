from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def run_command(command: list[str], timeout: int = 8) -> str | None:
    """Run a system command safely and return stdout."""
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def get_cpu_info() -> dict:
    system = platform.system()
    cpu_name = platform.processor() or "Unknown"

    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif system == "Darwin":
        cpu_name = (
            run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
            or platform.processor()
            or "Apple Silicon / Unknown"
        )
    elif system == "Windows":
        cpu_name = (
            run_command(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name",
                ]
            )
            or cpu_name
        )

    return {
        "name": cpu_name,
        "logical_cores": os.cpu_count(),
        "architecture": platform.machine(),
    }


def get_ram_gb() -> float | None:
    system = platform.system()
    if system == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024**2, 2)
        except (OSError, ValueError):
            pass
    elif system == "Darwin":
        value = run_command(["sysctl", "-n", "hw.memsize"])
        if value and value.isdigit():
            return round(int(value) / 1024**3, 2)
    elif system == "Windows":
        script = (
            "$m = Get-CimInstance Win32_ComputerSystem; "
            "[math]::Round($m.TotalPhysicalMemory / 1GB, 2)"
        )
        value = run_command(["powershell", "-NoProfile", "-Command", script])
        try:
            return float(value) if value else None
        except ValueError:
            pass
    return None


def get_gpu_info() -> list[dict]:
    gpus: list[dict] = []

    output = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if output:
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                try:
                    vram_mb = float(parts[1])
                except ValueError:
                    vram_mb = None
                gpus.append(
                    {
                        "name": parts[0],
                        "vram_gb": (
                            round(vram_mb / 1024, 2)
                            if vram_mb is not None
                            else None
                        ),
                        "driver": parts[2],
                        "detection": "nvidia-smi",
                    }
                )
        return gpus

    if platform.system() == "Darwin":
        output = run_command(
            ["system_profiler", "SPDisplaysDataType"], timeout=15
        )
        if output:
            for line in output.splitlines():
                line = line.strip()
                if line.startswith("Chipset Model:"):
                    gpus.append(
                        {
                            "name": line.split(":", 1)[1].strip(),
                            "vram_gb": None,
                            "detection": "system_profiler",
                        }
                    )
    elif platform.system() == "Windows":
        output = run_command(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object -ExpandProperty Name",
            ]
        )
        if output:
            for name in output.splitlines():
                if name.strip():
                    gpus.append(
                        {
                            "name": name.strip(),
                            "vram_gb": None,
                            "detection": "Windows CIM",
                        }
                    )
    elif platform.system() == "Linux" and shutil.which("lspci"):
        output = run_command(["lspci"])
        if output:
            for line in output.splitlines():
                if (
                    "VGA compatible controller" in line
                    or "3D controller" in line
                    or "Display controller" in line
                ):
                    gpus.append(
                        {
                            "name": line.split(":", 2)[-1].strip(),
                            "vram_gb": None,
                            "detection": "lspci",
                        }
                    )

    return gpus


def get_accelerator_frameworks() -> dict:
    """Optional checks; PyTorch is not required by this script."""
    result: dict = {
        "pytorch_installed": False,
        "cuda_available": False,
        "cuda_version": None,
        "mps_available": False,
    }
    try:
        import torch

        result["pytorch_installed"] = True
        result["cuda_available"] = torch.cuda.is_available()
        result["cuda_version"] = torch.version.cuda
        result["mps_available"] = (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
    except ImportError:
        pass
    return result


def main() -> None:
    report = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": get_cpu_info(),
        "ram_gb": get_ram_gb(),
        "gpus": get_gpu_info(),
        "accelerator_frameworks": get_accelerator_frameworks(),
    }

    output_path = Path("hardware_report.json")
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReport saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
