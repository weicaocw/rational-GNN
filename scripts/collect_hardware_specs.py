"""Collect hardware specs -> outputs/hardware_specs.json (material for internal note D-W4: timing
claims must be accompanied by hardware specs).

Combines a live sysctl probe of the local machine (dev / canary host) with the embedded
specs of the hpc1 compute node (obtained from a single `ssh hpc1 scontrol show node`,
2026-07-11). primary_experiment_host = hpc1 (where sec_per_step for the units_r1 / R6
arrays was measured); the GPU micro-benchmark hardware is documented in
outputs/microbench_gpu.json (gpu-a L40S).
"""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def lib_versions():
    v = {}
    for mod in ("torch", "scipy", "numpy"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def main():
    memb = sysctl("hw.memsize")
    local = {
        "role": "dev / canary host (macOS)",
        "cpu_model": sysctl("machdep.cpu.brand_string"),
        "logical_cpus": int(sysctl("hw.logicalcpu") or 0),
        "physical_cpus": int(sysctl("hw.physicalcpu") or 0),
        "memory_gb": round(int(memb) / 1024 ** 3, 1) if memb else None,
        "platform": platform.platform(),
        "lib_versions": lib_versions(),
    }
    # hpc1 compute node (HPC / the site; from a single scontrol on a sampled compute node, collected 2026-07-11)
    hpc1 = {
        "role": "primary experiment host (the HPC cluster CPU cluster; all cluster "
                "sec_per_step / LP timings measured here)",
        "cluster": "redacted.example.org (the site)",
        "login_node": "node.cluster.site",
        "compute_node_sampled": ["compute-node-a (scontrol)", "compute-node-b (/proc/cpuinfo via srun)"],
        "cpu_model": "Intel(R) Xeon(R) 6972P (Granite Rapids)",
        "sockets": 2,
        "cores_per_socket": 96,
        "threads_per_core": 1,
        "total_cpus": 192,
        "memory_gb": round(766000 / 1024, 1),   # RealMemory=766000 MB (free -g: 755 total)
        "arch": "x86_64",
        "node_feature": "redacted",
        "login_node_cpu": "withheld (login node; not experiment hardware)",
        "partitions": ["interactive", "backfill", "batch-bycore"],
        "slurm_account": "redacted-alloc",
        "venv": "/scratch/anon/aaa/venv (torch 2.9.1 / scipy 1.17.0 / numpy 2.4.2)",
        "typical_job_request": "cpus-per-task=4, mem=8-24G (units subset of a 192-core node)",
        "provenance": "scontrol + srun /proc/cpuinfo on two sampled compute nodes (job 0000000), 2026-07-11",
    }
    gpu_ref = {
        "role": "GPU micro-benchmark host (efficiency verification, D-W4/Top-4)",
        "note": "referenced from outputs/microbench_gpu.json",
        "gpu_model": "NVIDIA L40S (a GPU cluster)",
    }
    specs = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "purpose": "internal note D-W4: disclose CPU model / cores / memory / library versions "
                   "backing all wall-clock and sec_per_step claims.",
        "primary_experiment_host_hpc1": hpc1,
        "dev_canary_host_local": local,
        "gpu_microbench_host": gpu_ref,
    }
    out = ROOT / "outputs" / "hardware_specs.json"
    json.dump(specs, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(specs, indent=1, ensure_ascii=False))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
