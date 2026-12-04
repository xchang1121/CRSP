from importlib.metadata import PackageNotFoundError, version
import platform
import subprocess
import sys

import torch

from device_backend import resolve_attention_implementation, resolve_device, resolve_dtype, runtime_info


def print_runtime() -> None:
    print("=== Runtime ===")
    try:
        device = resolve_device()
        dtype = resolve_dtype(device)
        attention = resolve_attention_implementation(device)
        print(runtime_info(device, dtype, attention))
    except Exception as exc:
        print(f"Runtime detection failed: {type(exc).__name__}: {exc}")

    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")

    for package in [
        "torch-npu", "transformers", "datasets", "accelerate", "peft",
        "safetensors", "sympy", "huggingface-hub", "vllm", "vllm-ascend",
    ]:
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: NOT installed")


print_runtime()

print("\n=== Disk & RAM ===")
for command in [["df", "-h"], ["free", "-h"]]:
    try:
        print(subprocess.check_output(command, text=True, stderr=subprocess.STDOUT))
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"{' '.join(command)} unavailable: {exc}")
