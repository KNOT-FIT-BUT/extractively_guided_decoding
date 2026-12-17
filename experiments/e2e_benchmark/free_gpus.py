#!/usr/bin/env python3
"""List idle GPUs (no compute processes, little memory used, low utilization) via nvidia-smi.

Timing runs must only start on idle GPUs. Indices are nvidia-smi indices (PCI bus order): export
CUDA_DEVICE_ORDER=PCI_BUS_ID so that CUDA_VISIBLE_DEVICES uses the same numbering.

  python free_gpus.py                 # table + idle indices
  python free_gpus.py --need 2        # prints e.g. "3,5" (first 2 idle GPUs); exit 1 if fewer are idle
  python free_gpus.py --check 3,5     # exit 0 if all of 3,5 are idle, else 1
Sampling: utilization is the maximum over --samples readings --interval seconds apart.
"""
import argparse
import subprocess
import sys
import time


def query(fields, what="--query-gpu"):
    out = subprocess.run(["nvidia-smi", f"{what}={fields}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--need", type=int, default=None)
    p.add_argument("--check", default=None)
    p.add_argument("--max_mem_mb", type=int, default=1000)
    p.add_argument("--max_util", type=int, default=5)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    gpus = {}
    for s in range(a.samples):
        for idx, uuid, name, mem, util in query("index,uuid,name,memory.used,utilization.gpu"):
            g = gpus.setdefault(idx, {"uuid": uuid, "name": name, "mem": 0, "util": 0})
            g["mem"] = max(g["mem"], int(mem))
            g["util"] = max(g["util"], int(util) if util.isdigit() else 100)
        if s + 1 < a.samples:
            time.sleep(a.interval)
    procs = {}
    for row in query("gpu_uuid,pid", "--query-compute-apps"):
        if len(row) >= 2:
            procs.setdefault(row[0], []).append(row[1])
    idle = []
    for idx, g in gpus.items():
        n = len(procs.get(g["uuid"], []))
        ok = n == 0 and g["mem"] <= a.max_mem_mb and g["util"] <= a.max_util
        if ok:
            idle.append(idx)
        if not a.quiet:
            print(f"GPU {idx}: {g['name']}, {g['mem']} MiB used, util {g['util']}%, {n} compute procs"
                  f" -> {'IDLE' if ok else 'busy'}", file=sys.stderr)
    if a.check is not None:
        want = [x.strip() for x in a.check.split(",") if x.strip()]
        busy = [x for x in want if x not in idle]
        if busy:
            print(f"busy: {','.join(busy)}", file=sys.stderr)
            sys.exit(1)
        print(a.check)
        return
    if a.need is not None:
        if len(idle) < a.need:
            print(f"only {len(idle)} idle GPU(s), need {a.need}", file=sys.stderr)
            sys.exit(1)
        print(",".join(idle[:a.need]))
        return
    print(",".join(idle))


if __name__ == "__main__":
    main()
