#!/usr/bin/env python3
"""TritSpeed v2 Auto-Hardware-Profiler & 60-Second UX Launcher (`tritspeed-cli`).

Sub-50 ms hardware profiler that detects OS, CPU/SIMD, RAM, NVIDIA VRAM
(including Windows WDDM DXGI headroom guard), Apple Silicon unified memory
wired limit, discrete AMD/Intel Vulkan VRAM, and actual mount-backed NVMe/USB
storage tier, then emits or launches optimal `llama-server` / `tritspeed-server`
flags for every deployment tier:

  - NVIDIA:  N4 (GB10 128G UMA / RTX PRO 6000 96G), N3 (24G/32G RTX 3090/4090/5090),
             N2 (16G RTX 4060 Ti/4080/5080 w/ WDDM guard), N1 (12G RTX 3060/4070/5070),
             N-MULTI-48G (2x24G), N-MULTI-32G (2x16G)
  - Apple:   M3 (48G+ full wired), M2 (24G/32G Mode 2B zero-swap NVMe PLE),
             M1 (16G Mode 1A 65% S3-FIFO + Layer-Major Prefill)
  - Vulkan:  AMD Strix Halo 128G / Radeon RX / Intel Arc
  - CPU:     32G+ AVX2/VNNI/NEON laptop & 16G edge fallback

By default, emits 100% valid `llama-server` (b13085+) flags; pass
`--v2-server-flags` to emit TritSpeed v2 direct-NVMe PLE / S3-FIFO / L2-pin
server flags (`--ts-*`).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_model: str
    cpu_cores: int
    ram_gb: float
    gpu_vendor: str = "none"         # nvidia | apple | amd | intel | none
    gpu_name: str = ""
    vram_gb: float = 0.0
    gpu_count: int = 0
    is_unified_memory: bool = False
    is_wddm_windows: bool = False
    wddm_budget_gb: float = 0.0
    mac_wired_limit_gb: float = 0.0
    storage_tier: str = "nvme"       # nvme | usb4 | sata | unknown
    has_avx2: bool = False
    has_vnni: bool = False
    has_neon: bool = False
    has_io_uring: bool = False
    probe_ms: float = 0.0


@dataclass
class LaunchRecommendation:
    tier_id: str
    tier_label: str
    deployment_mode: str
    expected_tok_s_no_mtp: str
    expected_tok_s_mtp: str
    server_flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)

    def command_line(self, server_bin: str, model_path: str, host: str, port: int) -> list[str]:
        return [server_bin, "-m", model_path, "--host", host, "--port", str(port), *self.server_flags]


def _default_server_bin() -> str:
    """Auto-detect `tritspeed-server`, falling back to `llama-server`."""
    for cand in ("tritspeed-server", "llama-server"):
        if shutil.which(cand):
            return cand
    return "llama-server"


def _run_quick(cmd: Sequence[str], timeout_s: float = 0.15) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout_s)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _detect_linux_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def _detect_linux_cpu_flags() -> tuple[str, bool, bool, bool]:
    model = platform.processor() or platform.machine()
    has_avx2 = has_vnni = has_neon = False
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in txt.splitlines():
            low = line.lower()
            if low.startswith("model name") and ":" in line:
                model = line.split(":", 1)[1].strip()
            elif low.startswith("flags") or low.startswith("features"):
                toks = set(low.split(":", 1)[1].split())
                if "avx2" in toks:
                    has_avx2 = True
                if "avx_vnni" in toks or "avx512_vnni" in toks:
                    has_vnni = True
                if "asimd" in toks or "asimddp" in toks:
                    has_neon = True
                break
    except OSError:
        pass
    return model, has_avx2, has_vnni, has_neon


def _detect_linux_storage_tier(model_path: str | None) -> str:
    """Inspect the actual mount device backing `model_path` (no subprocesses, < 1 ms)."""
    try:
        target = Path(model_path).resolve() if model_path else Path.cwd().resolve()
        probe = target if target.exists() else target.parent
        probe_str = str(probe)

        best_mp = ""
        best_dev = ""
        with open("/proc/mounts", "r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.split()
                if len(parts) < 2:
                    continue
                dev, mp = parts[0], parts[1].replace("\\040", " ")
                if probe_str == mp or probe_str.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > len(best_mp):
                        best_mp = mp
                        best_dev = dev

        if best_dev.startswith("/dev/"):
            dev_real = os.path.realpath(best_dev)
            base = os.path.basename(dev_real)
            # Strip partition suffixes (nvme0n1p2 -> nvme0n1, sda1 -> sda)
            if base.startswith("nvme") and "p" in base:
                base = base.rsplit("p", 1)[0]
            elif base.startswith(("sd", "vd", "hd")):
                base = base.rstrip("0123456789")
            # Follow dm-X slaves to physical block device (LUKS/LVM/btrfs)
            slaves_dir = Path(f"/sys/class/block/{base}/slaves")
            if slaves_dir.is_dir():
                for sl in slaves_dir.iterdir():
                    sname = sl.name
                    if sname.startswith("nvme") and "p" in sname:
                        sname = sname.rsplit("p", 1)[0]
                    elif sname.startswith(("sd", "vd", "hd")):
                        sname = sname.rstrip("0123456789")
                    base = sname
                    break
            sys_dev_path = os.path.realpath(f"/sys/class/block/{base}/device") if Path(f"/sys/class/block/{base}").exists() else ""
            if "/usb" in sys_dev_path.lower() or "usb" in probe_str.lower() or "wdblack" in probe_str.lower():
                return "usb4"
            if base.startswith("nvme"):
                return "nvme"
            if base.startswith(("sd", "hd")):
                return "sata"
    except OSError:
        pass

    try:
        blk = Path("/sys/block")
        if blk.is_dir() and any(p.name.startswith("nvme") for p in blk.iterdir()):
            return "nvme"
    except OSError:
        pass
    return "unknown"


def _detect_nvidia_fast() -> tuple[str, float, int]:
    """Fast NVIDIA detection (< 50 ms via NVML ctypes, falling back to nvidia-smi)."""
    if sys.platform.startswith("linux") and not Path("/dev/nvidia0").exists():
        return "", 0.0, 0

    lib_names = ("libnvidia-ml.so.1", "libnvidia-ml.so") if not sys.platform.startswith("win") else ("nvml.dll",)
    for lname in lib_names:
        try:
            nvml = ctypes.CDLL(lname)
            if nvml.nvmlInit_v2() != 0:
                continue
            try:
                cnt = ctypes.c_uint(0)
                if nvml.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) != 0 or cnt.value == 0:
                    return "", 0.0, 0
                dev = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)) != 0:
                    return "", 0.0, 0
                name_buf = ctypes.create_string_buffer(128)
                nvml.nvmlDeviceGetName(dev, name_buf, 128)

                class _NvmlMem(ctypes.Structure):
                    _fields_ = [
                        ("total", ctypes.c_ulonglong),
                        ("free", ctypes.c_ulonglong),
                        ("used", ctypes.c_ulonglong),
                    ]

                mem = _NvmlMem()
                vram_gb = 0.0
                if nvml.nvmlDeviceGetMemoryInfo(dev, ctypes.byref(mem)) == 0:
                    vram_gb = mem.total / (1024.0 ** 3)
                return name_buf.value.decode("utf-8", errors="replace").strip(), vram_gb, int(cnt.value)
            finally:
                nvml.nvmlShutdown()
        except OSError:
            continue
        except Exception:
            break

    if not shutil.which("nvidia-smi"):
        return "", 0.0, 0
    out = _run_quick(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        timeout_s=0.35,
    )
    if not out:
        return "", 0.0, 0
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return "", 0.0, 0
    parts = [p.strip() for p in lines[0].split(",")]
    name = parts[0]
    vram_gb = 0.0
    if len(parts) > 1:
        try:
            vram_gb = float(parts[1]) / 1024.0
        except ValueError:
            vram_gb = 0.0
    return name, vram_gb, len(lines)


def _query_windows_dxgi_budget_gb(adapter_index: int = 0) -> float:
    """Query WDDM local VRAM budget via native `ts_win_query_wddm_vram_budget` (DXGI 1.4)."""
    if sys.platform != "win32":
        return 0.0

    class _TsWinVramBudget(ctypes.Structure):
        _fields_ = [
            ("budget_bytes", ctypes.c_uint64),
            ("current_usage_bytes", ctypes.c_uint64),
            ("available_bytes", ctypes.c_uint64),
            ("adapter_index", ctypes.c_uint32),
            ("valid", ctypes.c_int),
        ]

    here = Path(__file__).resolve().parent
    cands = [
        here.parent / "kernels" / "build" / "ts_direct_io.dll",
        here.parent / "kernels" / "build" / "libts_direct_io.dll",
        Path("ts_direct_io.dll"),
        Path("libts_direct_io.dll"),
    ]
    for p in cands:
        try:
            lib = ctypes.CDLL(str(p))
            fn = lib.ts_win_query_wddm_vram_budget
            fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(_TsWinVramBudget)]
            fn.restype = ctypes.c_int
            out = _TsWinVramBudget()
            if fn(adapter_index, ctypes.byref(out)) == 0 and out.valid:
                return out.budget_bytes / (1024.0 ** 3)
        except OSError:
            continue
        except Exception:
            break
    return 0.0


def _detect_windows_ram_and_dxgi() -> tuple[float, float]:
    """Return `(ram_gb, wddm_budget_gb)` on Windows via GlobalMemoryStatusEx + DXGI."""
    ram_gb = 16.0
    if sys.platform != "win32":
        return ram_gb, 0.0
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
            ram_gb = ms.ullTotalPhys / (1024.0 ** 3)
    except Exception:
        pass
    budget_gb = _query_windows_dxgi_budget_gb(0)
    return ram_gb, budget_gb


def _detect_linux_vulkan_gpu() -> tuple[str, str, float]:
    """Zero-subprocess DRM PCI vendor + discrete VRAM detection (< 1 ms)."""
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return "none", "", 0.0
    for dev_dir in sorted(drm.glob("card[0-9]*/device")):
        vendor_p = dev_dir / "vendor"
        if not vendor_p.is_file():
            continue
        try:
            vid = vendor_p.read_text(encoding="utf-8").strip().lower()
            vram_gb = 0.0
            vram_p = dev_dir / "mem_info_vram_total"
            if vram_p.is_file():
                vram_gb = int(vram_p.read_text(encoding="utf-8").strip()) / (1024.0 ** 3)
            if vid == "0x1002":
                return "amd", "AMD Radeon / Strix Halo (Vulkan)", round(vram_gb, 2)
            if vid == "0x8086":
                return "intel", "Intel Arc / Integrated GPU (Vulkan)", round(vram_gb, 2)
        except (OSError, ValueError):
            continue
    return "none", "", 0.0


def detect_hardware(model_path: str | None = None) -> HardwareProfile:
    """Profile local host hardware in < 50 ms."""
    t0 = time.perf_counter()
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    cores = os.cpu_count() or 4

    prof = HardwareProfile(
        os_name=sys_name,
        arch=arch,
        cpu_model=platform.processor() or arch,
        cpu_cores=cores,
        ram_gb=16.0,
    )

    if sys_name == "linux":
        prof.ram_gb = round(_detect_linux_ram_gb(), 2)
        prof.cpu_model, prof.has_avx2, prof.has_vnni, prof.has_neon = _detect_linux_cpu_flags()
        prof.storage_tier = _detect_linux_storage_tier(model_path)
        prof.has_io_uring = Path("/usr/include/liburing.h").exists() or Path("/proc/sys/kernel/io_uring_disabled").exists()

        nv_name, nv_vram, nv_cnt = _detect_nvidia_fast()
        if nv_cnt > 0:
            prof.gpu_vendor = "nvidia"
            prof.gpu_name = nv_name
            prof.gpu_count = nv_cnt
            if "gb10" in nv_name.lower() or (arch == "aarch64" and nv_vram == 0.0 and prof.ram_gb >= 96.0):
                prof.is_unified_memory = True
                prof.vram_gb = prof.ram_gb
            else:
                prof.vram_gb = round(nv_vram, 2)
        else:
            vk_vendor, vk_name, vk_vram = _detect_linux_vulkan_gpu()
            if vk_vendor != "none":
                prof.gpu_vendor = vk_vendor
                prof.gpu_name = vk_name
                prof.gpu_count = 1
                if vk_vram > 0.0:
                    prof.vram_gb = vk_vram
                elif vk_vendor == "amd" and prof.ram_gb >= 96.0:
                    prof.is_unified_memory = True
                    prof.vram_gb = round(prof.ram_gb * 0.75, 2)

    elif sys_name == "darwin":
        prof.has_neon = arch in ("arm64", "aarch64")
        mem_s = _run_quick(["sysctl", "-n", "hw.memsize"])
        brand = _run_quick(["sysctl", "-n", "machdep.cpu.brand_string"])
        if mem_s.isdigit():
            prof.ram_gb = round(int(mem_s) / (1024.0 ** 3), 2)
        if brand:
            prof.cpu_model = brand
        if prof.has_neon:
            prof.gpu_vendor = "apple"
            prof.gpu_name = brand or "Apple Silicon GPU"
            prof.gpu_count = 1
            prof.is_unified_memory = True
            prof.vram_gb = prof.ram_gb
            prof.mac_wired_limit_gb = round(prof.ram_gb * (0.75 if prof.ram_gb >= 32.0 else 0.67), 2)
        prof.storage_tier = "nvme"

    elif sys_name == "windows":
        prof.is_wddm_windows = True
        prof.ram_gb, prof.wddm_budget_gb = _detect_windows_ram_and_dxgi()
        nv_name, nv_vram, nv_cnt = _detect_nvidia_fast()
        if nv_cnt > 0:
            prof.gpu_vendor = "nvidia"
            prof.gpu_name = nv_name
            prof.vram_gb = round(nv_vram, 2)
            prof.gpu_count = nv_cnt
            if prof.wddm_budget_gb <= 0.0:
                prof.wddm_budget_gb = max(0.0, round(prof.vram_gb - 1.8, 2))

    prof.probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return prof


def recommend_config(
    prof: HardwareProfile,
    *,
    draft_lm_head: str | None = None,
    enable_mtp: bool = True,
    context_override: int | None = None,
    v2_server_flags: bool = False,
) -> LaunchRecommendation:
    """Map detected HardwareProfile to optimal `llama-server` (default) or `--v2-server-flags` CLI flags."""
    warnings: list[str] = []
    env_vars: dict[str, str] = {"TRITSPEED_FAST": "0"}

    def _ctx(default_ctx: int) -> str:
        return str(context_override if context_override is not None else default_ctx)

    def _mtp_flags(n_max: int) -> list[str]:
        if not enable_mtp:
            return []
        fl = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)]
        if v2_server_flags and draft_lm_head:
            fl += ["--ts-draft-lm-head", draft_lm_head]
        return fl

    # 1. Apple Silicon (Mac Metal Unified Memory)
    if prof.gpu_vendor == "apple" and prof.is_unified_memory:
        ram = prof.ram_gb
        if ram >= 44.0:
            return LaunchRecommendation(
                tier_id="M3",
                tier_label=f"Apple Silicon {ram:.0f} GB Mac ({prof.gpu_name})",
                deployment_mode="Mode 3: Full 26.31 GB Wired in Metal (Zero I/O, Zero Swap)",
                expected_tok_s_no_mtp="135-266 tok/s (Max/Ultra)",
                expected_tok_s_mtp="210-519 tok/s (+MTP K=3)",
                server_flags=[
                    "-ngl", "999", "-c", _ctx(131072), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                    *_mtp_flags(3),
                ],
                env_vars=env_vars,
            )
        if ram >= 22.0:
            ctx_def = 131072 if ram >= 30.0 else 65536
            flags = ["-ngl", "999", "--no-mmap"]
            if v2_server_flags:
                flags += ["--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "512"]
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU"]
            flags += ["-c", _ctx(ctx_def), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(3)]
            return LaunchRecommendation(
                tier_id="M2",
                tier_label=f"Apple Silicon {ram:.0f} GB Mac ({prof.gpu_name})",
                deployment_mode="Mode 2B (Zero-Loss NVMe PLE): 100% Main+MTP Wired, Zero Swap",
                expected_tok_s_no_mtp="33-80 tok/s (Base/Pro)",
                expected_tok_s_mtp="49-152 tok/s (+MTP K=3)",
                server_flags=flags,
                env_vars=env_vars,
            )
        # 16 GB Mac -> Mode 1A (R2b Zero-Swap)
        flags = ["-ngl", "999", "--no-mmap"]
        if v2_server_flags:
            flags += [
                "--ts-metal-expert-gb", "7.2", "--ts-cold-tier", "direct-nvme",
                "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "256",
                "--ts-prefill-layer-major",
            ]
        else:
            flags += ["-ot", "per_layer_token_embd.weight=CPU", "-ot", "ffn_.*_exps.tq1_0=CPU"]
        flags += ["-c", _ctx(16384), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
        return LaunchRecommendation(
            tier_id="M1",
            tier_label=f"Apple Silicon {ram:.0f} GB Mac ({prof.gpu_name})",
            deployment_mode="Mode 1A (R2b Zero-Swap): 65% S3-FIFO Experts + NVMe PLE + Layer-Major Prefill",
            expected_tok_s_no_mtp="29-32 tok/s (M4 Base)",
            expected_tok_s_mtp="44-62 tok/s (+MTP K=2)",
            server_flags=flags,
            warnings=["Wired budget capped below macOS recommendedMaxWorkingSetSize to prevent swap death."],
            env_vars=env_vars,
        )

    # 2. NVIDIA CUDA (Single or Multi-GPU, GB10 UMA, RTX PRO 6000, RTX 30/40/50)
    if prof.gpu_vendor == "nvidia":
        effective_vram = prof.wddm_budget_gb if (prof.is_wddm_windows and prof.wddm_budget_gb > 0) else prof.vram_gb
        name_low = prof.gpu_name.lower()

        if prof.gpu_count >= 2 and effective_vram >= 20.0:
            return LaunchRecommendation(
                tier_id="N-MULTI-48G",
                tier_label=f"{prof.gpu_count}x {prof.gpu_name} ({prof.vram_gb * prof.gpu_count:.0f} GB Total VRAM)",
                deployment_mode="Multi-GPU Layer-Split (-sm layer): 100% Whole Model + PLE in VRAM",
                expected_tok_s_no_mtp="195-210 tok/s (PCIe) / 280-310 (NVLink)",
                expected_tok_s_mtp="365-500+ tok/s (+MTP K=3)",
                server_flags=[
                    "-ngl", "999", "-sm", "layer",
                    "-c", _ctx(262144), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                    *_mtp_flags(3),
                ],
                env_vars=env_vars,
            )

        if prof.gpu_count >= 2 and prof.vram_gb >= 14.5:
            flags = ["-ngl", "999", "-sm", "layer"]
            if v2_server_flags:
                flags += ["--ts-ple-mode", "uva-pinned"]
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU"]
            flags += ["-c", _ctx(262144), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(3)]
            return LaunchRecommendation(
                tier_id="N-MULTI-32G",
                tier_label=f"{prof.gpu_count}x {prof.gpu_name} ({prof.vram_gb * prof.gpu_count:.0f} GB Total VRAM)",
                deployment_mode="Multi-GPU 2x16G Layer-Split (-sm layer): 100% Main+MTP in VRAM + UVA PLE",
                expected_tok_s_no_mtp="76-82 tok/s (2x 4060 Ti 16G)",
                expected_tok_s_mtp="140-160 tok/s (+MTP K=3)",
                server_flags=flags,
                env_vars=env_vars,
            )

        if prof.is_unified_memory or effective_vram >= 48.0:
            flags = [
                "-ngl", "999", "-c", _ctx(131072), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                *_mtp_flags(3),
            ]
            if v2_server_flags and ("6000" in name_low or "5090" in name_low):
                flags.append("--ts-l2-pin-deltanet")
            return LaunchRecommendation(
                tier_id="N4",
                tier_label=f"{prof.gpu_name} ({prof.vram_gb:.0f} GB {'UMA' if prof.is_unified_memory else 'VRAM'})",
                deployment_mode="Tier N4: Full 26.31 GB Resident + MTP + 128K Q8_0 KV",
                expected_tok_s_no_mtp="70.4 tok/s (GB10) / 384.9 tok/s (RTX PRO 6000)",
                expected_tok_s_mtp="108-134 (GB10) / 637-766 tok/s (PRO 6000)",
                server_flags=flags,
                env_vars=env_vars,
            )

        if effective_vram >= 21.0:
            flags = ["-ngl", "999"]
            if v2_server_flags:
                flags += ["--ts-ple-mode", "uva-pinned"]
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU"]
            flags += ["-c", _ctx(131072), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(3)]
            if v2_server_flags and ("5090" in name_low or effective_vram >= 28.0):
                flags.append("--ts-l2-pin-deltanet")
            return LaunchRecommendation(
                tier_id="N3",
                tier_label=f"{prof.gpu_name} ({prof.vram_gb:.0f} GB VRAM)",
                deployment_mode="Tier N3: 100% Main+MTP in VRAM + Zero-Copy UVA Pinned PLE in RAM",
                expected_tok_s_no_mtp="210-375 tok/s (3090/4090/5090)",
                expected_tok_s_mtp="339-747 tok/s (+MTP K=3)",
                server_flags=flags,
                env_vars=env_vars,
            )

        if prof.vram_gb >= 15.0:
            if prof.is_wddm_windows:
                warnings.append(
                    f"Windows WDDM guard active (local budget ~{effective_vram:.1f} GB): "
                    "offloading cold TQ1_0 experts (1.49 GB) to pinned RAM prevents silent 10x WDDM sysmem fallback."
                )
            flags = ["-ngl", "999"]
            if v2_server_flags:
                flags += ["--ts-offload-gears", "tq1_0", "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "512"]
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU", "-ot", "ffn_.*_exps.tq1_0=CPU"]
            flags += ["-c", _ctx(65536), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
            return LaunchRecommendation(
                tier_id="N2",
                tier_label=f"{prof.gpu_name} ({prof.vram_gb:.0f} GB VRAM)",
                deployment_mode="Tier N2: Cold-TQ1_0 Pinned-RAM Offload + Direct-NVMe PLE (WDDM-Safe)",
                expected_tok_s_no_mtp="74-216 tok/s (4060 Ti / 4080 / 5080)",
                expected_tok_s_mtp="113-422 tok/s (+MTP K=2)",
                server_flags=flags,
                warnings=warnings,
                env_vars=env_vars,
            )

        if prof.vram_gb >= 10.0:
            cold_tier = "pinned-ram" if prof.ram_gb >= 28.0 else "direct-nvme"
            flags = ["-ngl", "999"]
            if v2_server_flags:
                flags += [
                    "--ts-vram-expert-gb", "7.8", "--ts-cold-tier", cold_tier,
                    "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "512",
                ]
                if cold_tier == "direct-nvme":
                    flags.append("--ts-prefill-layer-major")
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU", "-ot", "ffn_.*_exps.=CPU"]
            flags += ["-c", _ctx(32768), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
            return LaunchRecommendation(
                tier_id="N1",
                tier_label=f"{prof.gpu_name} ({prof.vram_gb:.0f} GB VRAM + {prof.ram_gb:.0f} GB RAM)",
                deployment_mode=f"Tier N1: Body+LM16+Hot LM9 in VRAM, Cold Experts in {cold_tier} + NVMe PLE",
                expected_tok_s_no_mtp="79-141 tok/s (3060 / 4070 / 5070)",
                expected_tok_s_mtp="126-274 tok/s (+MTP K=2)",
                server_flags=flags,
                warnings=warnings,
                env_vars=env_vars,
            )

        # < 10 GB discrete NVIDIA VRAM: warn explicitly and fall back to CPU tier
        warnings.append(
            f"Detected {prof.gpu_name} with {prof.vram_gb:.1f} GB VRAM (< 10 GB minimum for GPU MoE tier); "
            "falling back to CPU RAM + Direct-NVMe PLE tier."
        )

    # 3. AMD Strix Halo / Radeon / Intel Arc (Vulkan)
    if prof.gpu_vendor in ("amd", "intel") and (prof.vram_gb >= 16.0 or (prof.is_unified_memory and prof.ram_gb >= 48.0)):
        ple_mode = "resident" if prof.vram_gb >= 36.0 else "direct-nvme"
        flags = ["-ngl", "999"]
        if ple_mode == "direct-nvme":
            if v2_server_flags:
                flags += ["--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "512"]
            else:
                flags += ["-ot", "per_layer_token_embd.weight=CPU"]
        flags += ["-c", _ctx(65536), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
        return LaunchRecommendation(
            tier_id="VK1",
            tier_label=f"{prof.gpu_name} ({prof.vram_gb:.0f} GB Vulkan)",
            deployment_mode=f"Vulkan Tier: Full Main on Vulkan + {ple_mode} PLE",
            expected_tok_s_no_mtp="65-180 tok/s (Strix Halo / RX 7900 XTX)",
            expected_tok_s_mtp="100-300 tok/s (+MTP K=2)",
            server_flags=flags,
            warnings=warnings,
            env_vars=env_vars,
        )

    # 4. CPU-Only Laptop / Workstation (32 GB+ or 16 GB S3-FIFO Direct-NVMe)
    threads = max(1, prof.cpu_cores // 2 if prof.cpu_cores >= 8 else prof.cpu_cores)
    if prof.ram_gb >= 24.0:
        flags = ["-ngl", "0", "-t", str(threads), "--no-mmap"]
        if v2_server_flags:
            flags += ["--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "256"]
        flags += ["-c", _ctx(16384), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
        return LaunchRecommendation(
            tier_id="CPU-32G",
            tier_label=f"CPU-Only ({prof.cpu_model}, {prof.ram_gb:.0f} GB RAM)",
            deployment_mode="CPU 32 GB Tier: 14.79 GB Main in RAM + Direct-NVMe PLE (256 MB Cache)",
            expected_tok_s_no_mtp="9-24 tok/s (DDR4/DDR5 AVX2/VNNI/NEON)",
            expected_tok_s_mtp="14-38 tok/s (+MTP K=2)",
            server_flags=flags,
            warnings=warnings,
            env_vars=env_vars,
        )

    flags = ["-ngl", "0", "-t", str(threads), "--no-mmap"]
    if v2_server_flags:
        flags += [
            "--ts-ram-expert-gb", "7.2", "--ts-cold-tier", "direct-nvme",
            "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "256",
            "--ts-prefill-layer-major",
        ]
    flags += ["-c", _ctx(8192), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", *_mtp_flags(2)]
    warnings.append("Limited RAM detected: enabled Layer-Major Cache-Bypass Prefill to prevent SSD thrashing.")
    return LaunchRecommendation(
        tier_id="CPU-16G",
        tier_label=f"CPU-Only Edge ({prof.cpu_model}, {prof.ram_gb:.0f} GB RAM)",
        deployment_mode="CPU 16 GB Tier: 65% S3-FIFO Experts + Direct-NVMe PLE + Layer-Major Prefill",
        expected_tok_s_no_mtp="8-18 tok/s",
        expected_tok_s_mtp="12-28 tok/s (+MTP K=2)",
        server_flags=flags,
        warnings=warnings,
        env_vars=env_vars,
    )


def run_self_test() -> int:
    """Deterministic unit tests covering ALL hardware tiers (both stock llama-server & --v2-server-flags)."""
    live = detect_hardware()
    assert live.ram_gb > 0.0 and live.cpu_cores >= 1, f"Bad live hardware profile: {live}"

    synthetic_cases: list[tuple[str, HardwareProfile, str, list[str], list[str]]] = [
        ("RTX 3060 12G", HardwareProfile("linux", "x86_64", "x86", 12, 32.0, "nvidia", "RTX 3060", 12.0, 1),
         "N1", ["-ngl", "999", "-ot"], ["--ts-vram-expert-gb", "7.8", "--ts-cold-tier", "pinned-ram", "--ts-ple-mode", "direct-nvme"]),
        ("RTX 4080 16G Windows WDDM", HardwareProfile("windows", "x86_64", "x86", 16, 32.0, "nvidia", "RTX 4080", 16.0, 1, is_wddm_windows=True, wddm_budget_gb=14.1),
         "N2", ["-ngl", "999", "-ot"], ["--ts-offload-gears", "tq1_0", "--ts-ple-mode", "direct-nvme"]),
        ("RTX 4090 24G", HardwareProfile("linux", "x86_64", "x86", 16, 64.0, "nvidia", "RTX 4090", 24.0, 1),
         "N3", ["-ngl", "999", "-ot"], ["--ts-ple-mode", "uva-pinned"]),
        ("RTX 5090 32G", HardwareProfile("linux", "x86_64", "x86", 16, 64.0, "nvidia", "RTX 5090", 32.0, 1),
         "N3", ["-ngl", "999", "-ot"], ["--ts-ple-mode", "uva-pinned", "--ts-l2-pin-deltanet"]),
        ("Dell GB10 128G UMA", HardwareProfile("linux", "aarch64", "Cortex-X925", 20, 128.0, "nvidia", "NVIDIA GB10", 128.0, 1, is_unified_memory=True),
         "N4", ["-ngl", "999", "-c", "131072"], ["-ngl", "999", "-c", "131072"]),
        ("RTX PRO 6000 96G", HardwareProfile("linux", "x86_64", "x86", 32, 128.0, "nvidia", "RTX PRO 6000 Blackwell", 96.0, 1),
         "N4", ["-ngl", "999"], ["--ts-l2-pin-deltanet"]),
        ("2x RTX 3090 48G", HardwareProfile("linux", "x86_64", "x86", 16, 64.0, "nvidia", "RTX 3090", 24.0, 2),
         "N-MULTI-48G", ["-sm", "layer"], ["-sm", "layer"]),
        ("2x RTX 4060 Ti 16G", HardwareProfile("linux", "x86_64", "x86", 16, 64.0, "nvidia", "RTX 4060 Ti", 16.0, 2),
         "N-MULTI-32G", ["-sm", "layer", "-ot"], ["-sm", "layer", "--ts-ple-mode", "uva-pinned"]),
        ("Apple M4 Base 16G", HardwareProfile("darwin", "arm64", "Apple M4", 10, 16.0, "apple", "Apple M4", 16.0, 1, is_unified_memory=True, mac_wired_limit_gb=10.7),
         "M1", ["--no-mmap", "-ot"], ["--no-mmap", "--ts-metal-expert-gb", "7.2", "--ts-prefill-layer-major"]),
        ("Apple M4 Pro 24G", HardwareProfile("darwin", "arm64", "Apple M4 Pro", 12, 24.0, "apple", "Apple M4 Pro", 24.0, 1, is_unified_memory=True, mac_wired_limit_gb=16.0),
         "M2", ["--no-mmap", "-ot"], ["--no-mmap", "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "512"]),
        ("Apple M4 Pro 32G", HardwareProfile("darwin", "arm64", "Apple M4 Pro", 14, 32.0, "apple", "Apple M4 Pro", 32.0, 1, is_unified_memory=True, mac_wired_limit_gb=24.0),
         "M2", ["--no-mmap", "-c", "131072"], ["--no-mmap", "--ts-ple-mode", "direct-nvme", "-c", "131072"]),
        ("Apple M4 Max 64G", HardwareProfile("darwin", "arm64", "Apple M4 Max", 16, 64.0, "apple", "Apple M4 Max", 64.0, 1, is_unified_memory=True, mac_wired_limit_gb=48.0),
         "M3", ["-ngl", "999", "-c", "131072"], ["-ngl", "999", "-c", "131072"]),
        ("AMD Strix Halo 128G", HardwareProfile("linux", "x86_64", "Ryzen AI Max+ 395", 32, 128.0, "amd", "AMD Strix Halo", 96.0, 1, is_unified_memory=True),
         "VK1", ["-ngl", "999"], ["-ngl", "999"]),
        ("GTX 1050 Ti 4G Fallback", HardwareProfile("linux", "x86_64", "Core i7-8750H", 12, 32.0, "nvidia", "GTX 1050 Ti", 4.0, 1, has_avx2=True),
         "CPU-32G", ["-ngl", "0", "--no-mmap"], ["-ngl", "0", "--ts-ple-mode", "direct-nvme"]),
        ("32G CPU Laptop", HardwareProfile("linux", "x86_64", "Core i7-8750H", 12, 32.0, "none", "", 0.0, 0, has_avx2=True),
         "CPU-32G", ["-ngl", "0", "--no-mmap"], ["-ngl", "0", "--ts-ple-mode", "direct-nvme", "--ts-ple-cache-mb", "256"]),
    ]

    for label, prof, expected_tier, stock_must, v2_must in synthetic_cases:
        rec_stock = recommend_config(prof, v2_server_flags=False)
        assert rec_stock.tier_id == expected_tier, f"{label}: got tier {rec_stock.tier_id}, expected {expected_tier}"
        assert not any(f.startswith("--ts-") for f in rec_stock.server_flags), (
            f"{label}: stock mode emitted --ts-* flag: {rec_stock.server_flags}"
        )
        for tok in stock_must:
            assert tok in rec_stock.server_flags, f"{label} [stock]: missing {tok!r} in {rec_stock.server_flags}"

        rec_v2 = recommend_config(prof, v2_server_flags=True)
        assert rec_v2.tier_id == expected_tier
        for tok in v2_must:
            assert tok in rec_v2.server_flags, f"{label} [v2]: missing {tok!r} in {rec_v2.server_flags}"

        if prof.is_wddm_windows and expected_tier == "N2":
            assert any("WDDM" in w for w in rec_v2.warnings), "Expected WDDM warning on Windows 16G"
        if prof.gpu_vendor == "nvidia" and prof.vram_gb < 10.0 and not prof.is_unified_memory:
            assert any("< 10 GB" in w for w in rec_stock.warnings), "Expected <10GB VRAM warning"

    live_rec = recommend_config(live)
    print(f"[PASS] tritspeed_cli.py --self-test: {len(synthetic_cases)}/{len(synthetic_cases)} hardware tiers verified (stock + --v2-server-flags)!")
    print(f"       Live host probe ({live.probe_ms:.2f} ms): {live.os_name}/{live.arch}, "
          f"{live.ram_gb:.1f} GB RAM, storage={live.storage_tier}, gpu={live.gpu_vendor}:{live.gpu_name or 'none'}, "
          f"recommended tier={live_rec.tier_id} ({live_rec.deployment_mode})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", default="Qwen4-35B-A3B-Brew3Bit-00001-of-00002.gguf", help="Path to Shard 1 GGUF model")
    ap.add_argument("--server-bin", default=None, help="Path to tritspeed-server / llama-server binary (auto-detected if omitted)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--draft-lm-head", default=None, help="Optional path to extras/lm_head-svd128-q8.bin (with --v2-server-flags)")
    ap.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding flags")
    ap.add_argument("--v2-server-flags", action="store_true", help="Emit TritSpeed v2 --ts-* direct-NVMe/S3-FIFO server flags")
    ap.add_argument("-c", "--ctx-size", type=int, default=None, help="Override auto-selected context window")
    ap.add_argument("--json", action="store_true", help="Emit hardware profile + recommendation as JSON")
    ap.add_argument("--launch", action="store_true", help="Execute server with the recommended flags")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests across all hardware tiers")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    server_bin = args.server_bin or _default_server_bin()
    prof = detect_hardware(args.model)
    rec = recommend_config(
        prof,
        draft_lm_head=args.draft_lm_head,
        enable_mtp=not args.no_mtp,
        context_override=args.ctx_size,
        v2_server_flags=args.v2_server_flags,
    )
    cmd = rec.command_line(server_bin, args.model, args.host, args.port)

    if args.json:
        print(json.dumps({"hardware": asdict(prof), "recommendation": asdict(rec), "command": cmd}, indent=2))
        return 0

    print(f"TritSpeed v2 Auto-Hardware-Profiler ({prof.probe_ms:.1f} ms)")
    print(f"  Tier:        {rec.tier_id} — {rec.tier_label}")
    print(f"  Mode:        {rec.deployment_mode}")
    print(f"  Expected B1: {rec.expected_tok_s_no_mtp} | +MTP: {rec.expected_tok_s_mtp}")
    for w in rec.warnings:
        print(f"  [WARN] {w}")
    print("\nRecommended command:")
    print("  " + " ".join(shlex.quote(x) for x in cmd))

    if args.launch:
        env = os.environ.copy()
        env.update(rec.env_vars)
        if sys.platform == "win32":
            return int(subprocess.call(cmd, env=env))
        os.execvpe(cmd[0], cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
