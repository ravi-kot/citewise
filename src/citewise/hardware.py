"""Hardware detection and the model profile that fits it.

No third-party packages: GPUs come from ``nvidia-smi`` / ``rocm-smi`` / ``sysctl``, memory from the OS.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Qwen3.5 Small (Ollama Q4 builds) and what they need to run with room for an 8k context.
# The default stays the smallest; larger ones are suggested when the machine has room.
CHAT_MODELS = [
    # (ollama tag, Hugging Face id, GB of (V)RAM needed)
    ("qwen3.5:0.8b", "Qwen/Qwen3.5-0.8B", 2.0),
    ("qwen3.5:2b", "Qwen/Qwen3.5-2B", 3.5),
    ("qwen3.5:4b", "Qwen/Qwen3.5-4B", 5.5),
    ("qwen3.5:9b", "Qwen/Qwen3.5-9B", 9.0),
]
EMBEDDING_GB = 1.2  # qwen3-embedding:0.6b
TRANSCRIPTION_GB = 5.0  # faster-whisper large-v3 (int8_float16) + pyannote diarization


@dataclass
class GPU:
    name: str
    vendor: str  # nvidia | amd | apple
    memory_gb: float
    free_gb: float


@dataclass
class Hardware:
    os: str
    arch: str
    cpus: int
    ram_gb: float
    disk_free_gb: float
    gpus: list[GPU] = field(default_factory=list)

    @property
    def gpu(self) -> GPU | None:
        return max(self.gpus, key=lambda g: g.memory_gb) if self.gpus else None

    @property
    def accelerator_gb(self) -> float:
        """Memory the models can use on the accelerator (Apple: about 2/3 of unified memory)."""
        gpu = self.gpu
        if gpu is None:
            return 0.0
        return round(gpu.memory_gb * 0.66, 1) if gpu.vendor == "apple" else gpu.memory_gb

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Profile:
    backend: str  # ollama | openai
    device: str  # cuda | rocm | metal | cpu
    chat_model: str
    hf_model: str
    context: int
    think_context: int
    whisper_model: str
    whisper_device: str
    larger_models: list[str]  # bigger chat models this machine can also run, smallest first
    notes: list[str]


def detect() -> Hardware:
    system = platform.system()
    gpus = _nvidia() or _amd()
    if not gpus and system == "Darwin" and platform.machine() == "arm64":
        ram = _ram_gb()
        gpus = [GPU(name="Apple Silicon", vendor="apple", memory_gb=ram, free_gb=ram)]
    return Hardware(
        os={"Darwin": "macos"}.get(system, system.lower()),
        arch=platform.machine().lower(),
        cpus=os.cpu_count() or 1,
        ram_gb=_ram_gb(),
        disk_free_gb=round(shutil.disk_usage(Path.cwd()).free / 1e9, 1),
        gpus=gpus,
    )


def recommend(hw: Hardware) -> Profile:
    """The default profile: always the smallest Qwen3.5 (fast, fits anywhere), with the larger
    models this machine could run listed for ``citewise doctor``."""
    gpu = hw.gpu
    device = {"nvidia": "cuda", "amd": "rocm", "apple": "metal"}.get(gpu.vendor, "cpu") if gpu else "cpu"
    budget = hw.accelerator_gb if device != "cpu" else hw.ram_gb * 0.5
    notes: list[str] = []
    if device == "cpu":
        notes.append("No supported GPU found: models run on the CPU. Answers take longer (about 5-20 s).")
    elif gpu and gpu.memory_gb < 4:
        notes.append(f"{gpu.name} has {gpu.memory_gb:.0f} GB: the small default model is the right choice.")
    larger = [tag for tag, _, need in CHAT_MODELS[1:] if need + EMBEDDING_GB <= budget]
    if hw.ram_gb and hw.ram_gb < 8:
        notes.append(f"Only {hw.ram_gb:.0f} GB of RAM: keep the default model and close other large programs.")
    if hw.disk_free_gb < 10:
        notes.append(f"Only {hw.disk_free_gb:.0f} GB of free disk: models and indexes need a few GB.")
    gpu_room = device == "cuda" and gpu is not None and gpu.memory_gb >= TRANSCRIPTION_GB + 1
    whisper = "large-v3" if gpu_room else "small"
    if device == "cuda" and not gpu_room:
        notes.append("Video transcription will use the small Whisper model (the GPU has under 6 GB).")
    return Profile(
        backend="ollama",
        device=device,
        chat_model=CHAT_MODELS[0][0],
        hf_model=CHAT_MODELS[0][1],
        context=8192,
        think_context=16384 if budget >= 4 else 8192,
        whisper_model=whisper,
        whisper_device="cuda" if device == "cuda" else "cpu",
        larger_models=larger,
        notes=notes,
    )


def hf_model_for(tag: str) -> str:
    """The Hugging Face id for an Ollama tag (for vLLM / SGLang), or the tag itself."""
    return next((hf for t, hf, _ in CHAT_MODELS if t == tag), tag)


def gpu_free_gb() -> float | None:
    """Free memory on the largest NVIDIA/AMD GPU right now, or None when there is none."""
    gpus = _nvidia() or _amd()
    return max(gpus, key=lambda g: g.memory_gb).free_gb if gpus else None


def _run(command: list[str]) -> str:
    if not shutil.which(command[0]):
        return ""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia() -> list[GPU]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[1].replace(".", "").isdigit():
            gpus.append(GPU(parts[0], "nvidia", round(float(parts[1]) / 1024, 1), round(float(parts[2]) / 1024, 1)))
    return gpus


def _amd() -> list[GPU]:
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    try:
        cards = json.loads(out) if out else {}
    except ValueError:
        return []
    gpus = []
    for card in cards.values():
        if not isinstance(card, dict):
            continue
        total = float(card.get("VRAM Total Memory (B)", 0) or 0) / 1e9
        used = float(card.get("VRAM Total Used Memory (B)", 0) or 0) / 1e9
        if total:
            name = card.get("Card series") or card.get("Card model") or "AMD GPU"
            gpus.append(GPU(str(name), "amd", round(total, 1), round(total - used, 1)))
    return gpus


def _ram_gb() -> float:
    try:
        if platform.system() == "Windows":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong),
                    ("page_total", ctypes.c_ulonglong),
                    ("page_available", ctypes.c_ulonglong),
                    ("virtual_total", ctypes.c_ulonglong),
                    ("virtual_available", ctypes.c_ulonglong),
                    ("extended", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
            return round(status.total / 1e9, 1)
        if platform.system() == "Darwin":
            return round(int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0) / 1e9, 1)
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) * 1024 / 1e9, 1)
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0
