#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fhe_omp_threads_profile_by_limb.py
------------------------------------------------------------
Profile the effect of OpenMP threads on several FHE operators:
  - homo_add, homo_sub, homo_mul, homo_rescale, homo_rotate

Now supports sweeping **every limb value** and groups outputs by limb:
  <save_dir>/limb_<L>/{result_threads_*.json, omp_scaling_results.csv,
                      threads_vs_time_<op>.png, threads_vs_speedup_<op>.png}

Design highlights
-----------------
- Auto-detects performance cores (P-cores) on big.LITTLE machines via max CPU
  frequency; uses one logical per physical core (avoids hyper-threading).
- Binds each child run to P-cores only and sweeps sensible OMP thread counts.
- Spawns a probe child to auto-discover the ciphertext `cur_limbs`, unless the
  user specifies `--limbs`.
- Disables CUDA in children to avoid irrelevant GPU warnings for CPU/OMP tests.
- Produces per-operator plots for each limb and CSV summaries. Also writes a
  combined CSV across all limbs at the top level.

Usage (examples)
----------------
# Auto-detect limbs and threads; bind to P-cores; per-limb folders:
python3 fhe_omp_threads_profile_by_limb.py --save-dir ./fhe_omp_out

# Manually choose thread counts and limit limb set (e.g., 1,2,3):
python3 fhe_omp_threads_profile_by_limb.py --threads 1,2,4,8,16 --limbs 1,2,3 --save-dir ./fhe_omp_out

# Fewer repeats and warmup for quicker turnaround:
python3 fhe_omp_threads_profile_by_limb.py --repeat 60 --warmup 5 --save-dir ./fhe_omp_out

Notes
-----
- Requires your FHE stack available at `torch.fhe` (as in your environment).
- `--data-dir` defaults to $DATA_DIR or ./fhe_data for context cache/keys.
- If matplotlib is missing, plots are skipped but CSVs are still generated.
"""

import os
import sys
import json
import time
import math
import argparse
import subprocess
import shlex
from pathlib import Path
from collections import defaultdict, OrderedDict

# ------------------------- CPU topology helpers ------------------------- #

def _parse_cpu_list_token(tok: str):
    # "0-3" -> [0,1,2,3], "8" -> [8]
    if '-' in tok:
        a, b = tok.split('-', 1)
        a, b = int(a), int(b)
        return list(range(a, b + 1))
    return [int(tok)]

def _read_first_existing(path_list):
    for p in path_list:
        try:
            with open(p, 'r') as f:
                return f.read().strip()
        except Exception:
            pass
    return None

def _linux_online_cpus():
    # /sys/devices/system/cpu/online typically like "0-31"
    s = _read_first_existing(["/sys/devices/system/cpu/online", "/sys/devices/system/cpu/present"])
    if not s:
        return list(range(os.cpu_count() or 1))
    cpus = []
    for tok in s.split(','):
        cpus.extend(_parse_cpu_list_token(tok))
    return cpus

def _linux_thread_siblings(cpu_id: int):
    # Returns the list of logical CPUs that are SMT siblings of cpu_id (including cpu_id)
    p = f"/sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings_list"
    s = _read_first_existing([p])
    if not s:
        # Fallback: no SMT info, treat itself as alone
        return [cpu_id]
    sibs = []
    for tok in s.split(','):
        sibs.extend(_parse_cpu_list_token(tok))
    return sibs

def _linux_cpu_max_freq_khz(cpu_id: int):
    # Try cpufreq, otherwise None
    p = f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/cpuinfo_max_freq"
    s = _read_first_existing([p])
    if s and s.isdigit():
        return int(s)
    return None

def detect_pcore_cpus_without_smt():
    """
    Returns a list of CPU IDs representing one HW thread per *performance* core.
    If big.LITTLE info is unavailable, returns one logical per physical core across the machine.
    """
    online = _linux_online_cpus()
    if not online:
        return list(range(os.cpu_count() or 1))

    # Group logical CPUs by their SMT "core" using thread_siblings_list,
    # pick one logical per core to avoid hyper-threading.
    core_reps = []         # representative logical CPU per physical core
    core_groups = []       # full sibling sets (for freq aggregation)
    seen = set()
    for c in online:
        if c in seen:
            continue
        sibs = sorted(_linux_thread_siblings(c))
        for s in sibs:
            seen.add(s)
        core_groups.append(sibs)
        core_reps.append(sibs[0])  # pick the first sibling as the representative

    # Distinguish P-cores by max frequency among representatives
    freq_map = {}  # rep_cpu -> max_freq_khz (or None)
    for rep in core_reps:
        freq_map[rep] = _linux_cpu_max_freq_khz(rep)

    # Build histogram of freq values (ignore None for this step)
    freq_to_reps = defaultdict(list)
    for rep, khz in freq_map.items():
        freq_to_reps[khz].append(rep)

    # Decide P-core reps:
    numeric_freqs = [f for f in freq_to_reps.keys() if isinstance(f, int)]
    if numeric_freqs:
        top = max(numeric_freqs)
        pcore_reps = sorted(freq_to_reps[top])
    else:
        # No freq info; treat all cores as performance cores
        pcore_reps = sorted(core_reps)

    return pcore_reps

def auto_thread_sweep(pcore_count: int):
    """
    Choose a sensible set of thread counts to test up to pcore_count.
    Powers of two + a couple of midpoints + the max itself; if small, 1..N.
    """
    if pcore_count <= 0:
        return [1]
    if pcore_count <= 16:
        return list(range(1, pcore_count + 1))

    vals = {1, 2}
    # powers of two
    p = 1
    while p < pcore_count:
        p *= 2
        vals.add(min(p, pcore_count))
    # midpoints
    vals.add(max(1, pcore_count // 4))
    vals.add(max(1, pcore_count // 2))
    vals.add(max(1, (3 * pcore_count) // 4))
    vals.add(pcore_count)
    ret = sorted({int(v) for v in vals if v >= 1})
    return ret

# ------------------------- Child entrypoints ------------------------- #

CHILD_FLAG = "--__child__"
PROBE_FLAG = "--__probe__"

def child_probe_main():
    """
    Probe child: build a minimal FHE context and report cur_limbs.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-json", type=str, required=True)
    parser.add_argument("--logN", type=int, default=16)
    parser.add_argument("--logBsSlots", type=int, default=12)
    parser.add_argument("--rescaleTech", type=str, default="FIXEDMANUAL")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-dir", type=str, default="")
    args = parser.parse_args()

    # Disable CUDA probing entirely
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

    import numpy as np
    import torch
    from torch.fhe import utils

    DATA_DIR = args.data_dir or os.environ.get("DATA_DIR", "./fhe_data")
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    maxLevelsRemaining = 20
    appRotIndex_list = [-1, 2]
    logBsSlots_list  = [args.logBsSlots]
    logN             = args.logN
    dnum             = 3
    dcrtBits         = 59
    firstMod         = 60
    levelBudget_list = [[4, 4]]
    rescaleTech      = args.rescaleTech
    device           = args.device

    config = torch.fhe.config.Config(AUTO_LOAD_KEYS=True)
    cryptoContext, openfhe_context = utils.try_load_context(
        maxLevelsRemaining,
        appRotIndex_list,
        logBsSlots_list,
        logN,
        dnum,
        dcrtBits,
        firstMod,
        levelBudget_list,
        "UNIFORM_TERNARY",
        rescaleTech,
        device,
        save_dir=DATA_DIR,
        config=config,
    )

    encode_slots = 1 << logBsSlots_list[0]
    x = np.zeros(encode_slots, dtype=float)
    cipher = openfhe_context.encrypt(x, device, 1, 0, encode_slots)
    cur_limbs = int(getattr(cipher, "cur_limbs", 1))
    out = {"cur_limbs": cur_limbs}
    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)

def child_main():
    """
    Worker child: sets env + affinity, builds FHE context,
    profiles the requested ops for a specific (fixed) limb, writes JSON.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--omp", type=int, required=True)
    parser.add_argument("--affinity", type=str, default="")  # comma-separated CPU IDs
    parser.add_argument("--ops", type=str, default="homo_add,homo_sub,homo_mul,homo_rescale,homo_rotate")
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--limb", type=int, required=True)   # fixed limb (1-based)
    parser.add_argument("--save-json", type=str, required=True)
    parser.add_argument("--logN", type=int, default=16)
    parser.add_argument("--logBsSlots", type=int, default=12)
    parser.add_argument("--rescaleTech", type=str, default="FIXEDMANUAL")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-dir", type=str, default="")
    args = parser.parse_args()

    # ----- Set environment variables per-run -----
    # Strictly pin to CPU-only, avoid CUDA probing/noise:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

    # OpenMP / BLAS threading hints:
    os.environ["OMP_NUM_THREADS"] = str(args.omp)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.omp)
    os.environ["MKL_NUM_THREADS"] = str(args.omp)
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.omp)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.omp)
    os.environ["BLIS_NUM_THREADS"] = str(args.omp)
    os.environ["OMP_PROC_BIND"] = os.environ.get("OMP_PROC_BIND", "close")
    os.environ["OMP_PLACES"] = os.environ.get("OMP_PLACES", "cores")

    # If we know exactly which CPUs to use, pin process & hint runtimes.
    if args.affinity:
        try:
            cpus = [int(x) for x in args.affinity.split(",") if x.strip() != ""]
            if cpus:
                os.sched_setaffinity(0, cpus[:max(1, args.omp)])
                # libgomp: space-separated list
                os.environ["GOMP_CPU_AFFINITY"] = " ".join(str(x) for x in cpus[:max(1, args.omp)])
                # Intel OMP hint (won't hurt if unused)
                os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
        except Exception:
            pass

    # Import heavy libs AFTER env is set, so runtimes see correct settings
    import numpy as np
    import torch
    from functools import partial
    from collections import OrderedDict
    from torch.fhe import homo_ops, hybrid_keyswitch
    from torch.fhe import utils

    # Align torch thread settings
    try:
        torch.set_num_threads(max(1, args.omp))
        torch.set_num_interop_threads(max(1, min(2, args.omp)))
    except Exception:
        pass

    def sync_all():
        # CPU-only sync; avoid touching torch.cuda to prevent CUDA probing
        try:
            if hasattr(torch, "cpu") and hasattr(torch.cpu, "synchronize"):
                torch.cpu.synchronize()
        except Exception:
            pass

    # --- Build FHE crypto context (largely from your baseline) ---
    DATA_DIR = args.data_dir or os.environ.get("DATA_DIR", "./fhe_data")
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    maxLevelsRemaining = 20
    appRotIndex_list = [-1, 2]
    logBsSlots_list  = [args.logBsSlots]
    logN             = args.logN
    dnum             = 3
    dcrtBits         = 59
    firstMod         = 60
    levelBudget_list = [[4, 4]]
    rescaleTech      = args.rescaleTech
    device           = args.device

    config = torch.fhe.config.Config(AUTO_LOAD_KEYS=True)
    cryptoContext, openfhe_context = utils.try_load_context(
        maxLevelsRemaining,
        appRotIndex_list,
        logBsSlots_list,
        logN,
        dnum,
        dcrtBits,
        firstMod,
        levelBudget_list,
        "UNIFORM_TERNARY",
        rescaleTech,
        device,
        save_dir=DATA_DIR,
        config=config,
    )

    log_encode_slot = logBsSlots_list[0]
    encode_slots = 1 << log_encode_slot

    values = [
        0.111111, 0.222222, 0.333333, 0.444444,
        0.555555, 0.666666, 0.777777, 0.888888,
    ]
    x = np.array([values[i % len(values)] for i in range(encode_slots)])

    cipher = openfhe_context.encrypt(x, device, 1, 0, encode_slots)
    cipher_rescale = openfhe_context.encrypt(x, device, 2, 0, encode_slots)
    plaintext = openfhe_context.encode(values, device, 1, 0, encode_slots)

    # Clamp limb to valid range
    cur_limbs = int(getattr(cipher, "cur_limbs", 1))
    limb = max(1, min(int(args.limb), cur_limbs))

    # Prepare truncated views for chosen limb
    tmp_ct = homo_ops._drop_last_elements(cipher, cipher.cur_limbs - limb, cryptoContext)
    tmp_ct_rescale = homo_ops._drop_last_elements(cipher_rescale, cipher_rescale.cur_limbs - max(limb, 2), cryptoContext)
    tmp_cv = homo_ops.extract_cv(tmp_ct, 0, cryptoContext)
    tmp_cv_ext = hybrid_keyswitch.modup_to_ext(tmp_cv, cryptoContext)
    tmp_pt = homo_ops._drop_last_elements(plaintext, plaintext.cur_limbs - limb, cryptoContext)

    # Operator functions
    OP_MAP = {
        "homo_add":     lambda: homo_ops.homo_add(tmp_ct, tmp_ct, cryptoContext),
        "homo_sub":     lambda: homo_ops.homo_sub(tmp_ct, tmp_ct, cryptoContext),
        "homo_mul":     lambda: homo_ops.homo_mul(tmp_ct, tmp_ct, cryptoContext),
        "homo_rescale": lambda: homo_ops._homo_rescale_internal(tmp_ct_rescale, 1, cryptoContext),
        "homo_rotate":  lambda: homo_ops.homo_rotate(tmp_ct, 2, cryptoContext),
    }

    wanted_ops = [o.strip() for o in args.ops.split(",") if o.strip() in OP_MAP]

    # Warmup
    for _ in range(max(0, args.warmup)):
        for op in wanted_ops:
            OP_MAP[op]()
    sync_all()

    # Timeit
    results_ms = OrderedDict()
    for op in wanted_ops:
        fn = OP_MAP[op]
        fn()
        sync_all()
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            fn()
        sync_all()
        t1 = time.perf_counter()
        per_ms = (t1 - t0) * 1000.0 / max(1, args.repeat)
        results_ms[op] = per_ms

    # Write JSON atomically
    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    data = {
        "omp": args.omp,
        "affinity": args.affinity,
        "limb": limb,
        "repeat": args.repeat,
        "results_ms": results_ms,
    }
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, out_path)

# ------------------------- Orchestrator (parent) ------------------------- #

def parse_list_of_ints(s: str):
    return sorted({max(1, int(x)) for x in s.split(",") if x.strip()})

def aggregate_and_plot_for_limb(limb_dir: Path, per_op_jsons):
    """
    per_op_jsons: list of Path to result JSONs for this limb
    Writes CSV and per-op plots into limb_dir.
    """
    rows = []  # (op, threads, time_ms)
    per_op = defaultdict(list)
    one_thread_times = {}

    for jp in per_op_jsons:
        if not jp.exists():
            continue
        with open(jp, "r") as f:
            data = json.load(f)
        t = int(data["omp"])
        results = data["results_ms"]
        for op, ms in results.items():
            rows.append((op, t, float(ms)))
            per_op[op].append((t, float(ms)))
        # collect 1-thread baseline per op
        if t == 1:
            for op, ms in results.items():
                one_thread_times[op] = float(ms)

    # Sort per-op series
    for op in per_op:
        per_op[op].sort(key=lambda x: x[0])

    # Write CSV
    csv_path = limb_dir / "omp_scaling_results.csv"
    with open(csv_path, "w") as f:
        f.write("op,threads,time_ms,speedup_vs_1t\n")
        for op, t, ms in sorted(rows, key=lambda r: (r[0], r[1])):
            base = one_thread_times.get(op, ms)
            speed = (base / ms) if ms > 0 else 0.0
            f.write(f"{op},{t},{ms:.6f},{speed:.4f}\n")

    # Plots
    try:
        import matplotlib.pyplot as plt
        for op, series in per_op.items():
            xs = [t for (t, _) in series]
            ys = [ms for (_, ms) in series]

            # Time vs threads
            plt.figure()
            plt.plot(xs, ys, marker="o")
            plt.xlabel("OMP threads")
            plt.ylabel("Time per op (ms)")
            plt.title(f"Limb {limb_dir.name.split('_')[-1]} - {op}: threads vs time")
            plt.grid(True, linestyle="--", alpha=0.4)
            out_png = limb_dir / f"threads_vs_time_{op}.png"
            plt.savefig(out_png, bbox_inches="tight", dpi=150)
            plt.close()

            # Speedup vs threads
            base = one_thread_times.get(op, None)
            if base and base > 0:
                sp = [base / (ms if ms > 0 else base) for ms in ys]
                plt.figure()
                plt.plot(xs, sp, marker="o")
                plt.xlabel("OMP threads")
                plt.ylabel("Speedup vs 1 thread (×)")
                plt.title(f"Limb {limb_dir.name.split('_')[-1]} - {op}: speedup vs threads")
                plt.grid(True, linestyle="--", alpha=0.4)
                out_png2 = limb_dir / f"threads_vs_speedup_{op}.png"
                plt.savefig(out_png2, bbox_inches="tight", dpi=150)
                plt.close()
    except Exception as e:
        print(f"[warn] plotting failed for {limb_dir.name}; wrote CSV. Error:", repr(e))

    return csv_path

def main():
    parser = argparse.ArgumentParser(description="Profile FHE ops under varying OMP threads, grouped by limb.")
    parser.add_argument("--save-dir", type=str, default="./fhe_omp_profile_out_no_avx")
    parser.add_argument("--threads", type=str, default="1,2,4,8,16", help="Comma-separated OMP thread counts. If empty, auto.")
    parser.add_argument("--no-affinity", action="store_true", help="Do not set CPU affinity / binding.")
    parser.add_argument("--ops", type=str, default="homo_add,homo_mul,homo_rescale,homo_rotate")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--limbs", type=str, default="1,2,4,8,16,32", help="'auto' to probe, or comma-separated 1-based limb indices.")
    parser.add_argument("--logN", type=int, default=16)
    parser.add_argument("--logBsSlots", type=int, default=12)
    parser.add_argument("--rescaleTech", type=str, default="FIXEDMANUAL")
    parser.add_argument("--data-dir", type=str, default="/data/yhh/data")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Detect P-cores without SMT
    pcore_cpus = detect_pcore_cpus_without_smt()
    pcore_count = len(pcore_cpus)

    # Decide thread sweep
    if args.threads.strip():
        thread_list = sorted({max(1, int(x)) for x in args.threads.split(",") if x.strip()})
    else:
        thread_list = auto_thread_sweep(pcore_count)

    # If affinity is used, ensure we never ask for more threads than available p-cores
    if not args.no_affinity:
        thread_list = [min(t, pcore_count) for t in thread_list]
        thread_list = sorted(set(thread_list))
        affinity_str = ",".join(str(c) for c in pcore_cpus)
    else:
        affinity_str = ""

    # Determine limb list
    if args.limbs.strip().lower() != "auto":
        limb_list = parse_list_of_ints(args.limbs)
        probe_info = "(user-specified)"
    else:
        probe_json = save_dir / "probe_cur_limbs.json"
        cmd = [
            sys.executable, sys.argv[0], PROBE_FLAG,
            "--save-json", str(probe_json),
            "--logN", str(args.logN),
            "--logBsSlots", str(args.logBsSlots),
            "--rescaleTech", args.rescaleTech,
            "--device", "cpu",
            "--data-dir", args.data_dir or os.environ.get("DATA_DIR", "./fhe_data"),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
        print("[probe]", " ".join(shlex.quote(x) for x in cmd))
        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0 or not probe_json.exists():
            print("[error] probe child failed; defaulting to limb=1")
            limb_list = [1]
            probe_info = "(probe failed)"
        else:
            with open(probe_json, "r") as f:
                cur_limbs = int(json.load(f)["cur_limbs"])
            limb_list = list(range(1, cur_limbs + 1))
            probe_info = f"(auto, cur_limbs={cur_limbs})"

    # Print a small header
    print("[info] save_dir          =", str(save_dir))
    print("[info] detected P-cores  =", pcore_count, "| IDs (1 per core) =", pcore_cpus)
    print("[info] thread sweep      =", thread_list)
    print("[info] limb sweep        =", limb_list, probe_info)
    print("[info] set affinity?     =", not args.no_affinity)

    # For combined CSV across limbs
    combined_rows = []  # (limb, op, threads, time_ms, speedup_vs_1t_in_that_limb)

    # Sweep limbs
    for L in limb_list:
        limb_dir = save_dir / f"limb_{L}"
        limb_dir.mkdir(parents=True, exist_ok=True)
        json_paths = []

        for t in thread_list:
            out_json = limb_dir / f"result_threads_{t}.json"
            json_paths.append(out_json)

            cmd = [
                sys.executable, sys.argv[0], CHILD_FLAG,
                "--omp", str(t),
                "--ops", args.ops,
                "--repeat", str(args.repeat),
                "--warmup", str(args.warmup),
                "--limb", str(L),
                "--save-json", str(out_json),
                "--logN", str(args.logN),
                "--logBsSlots", str(args.logBsSlots),
                "--rescaleTech", args.rescaleTech,
                "--device", "cpu",
                "--data-dir", args.data_dir or os.environ.get("DATA_DIR", "./fhe_data"),
            ]
            if not args.no_affinity:
                cmd += ["--affinity", affinity_str]

            env = os.environ.copy()
            # Child will set its own OMP_*; here we only ensure CUDA is disabled.
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

            print("[run]", " ".join(shlex.quote(x) for x in cmd))
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                print(f"[warn] child (limb={L}, threads={t}) exited with code {proc.returncode}")

        # Aggregate for this limb (CSV + per-op plots)
        csv_path = aggregate_and_plot_for_limb(limb_dir, json_paths)
        # Also collect rows for combined CSV
        # Read limb CSV back to incorporate speedups
        try:
            baseline_by_op = {}
            # First pass to get 1t baseline
            with open(csv_path, "r") as f:
                header = next(f, None)
                for line in f:
                    op, threads, time_ms, speedup = line.strip().split(",")
                    if int(threads) == 1:
                        baseline_by_op[op] = float(time_ms)
            # Second pass to add all rows
            with open(csv_path, "r") as f:
                header = next(f, None)
                for line in f:
                    op, threads, time_ms, speedup = line.strip().split(",")
                    t = int(threads)
                    ms = float(time_ms)
                    base = baseline_by_op.get(op, ms)
                    sp = (base / ms) if ms > 0 else 0.0
                    combined_rows.append((L, op, t, ms, sp))
        except Exception as e:
            print(f"[warn] failed to parse limb CSV for limb {L}:", repr(e))

    # Write combined CSV across limbs
    all_csv = save_dir / "all_limbs_omp_scaling_results.csv"
    with open(all_csv, "w") as f:
        f.write("limb,op,threads,time_ms,speedup_vs_1t_in_limb\n")
        for L, op, t, ms, sp in sorted(combined_rows, key=lambda r: (r[0], r[1], r[2])):
            f.write(f"{L},{op},{t},{ms:.6f},{sp:.4f}\n")
    print("[info] wrote combined CSV ->", all_csv)

# ------------------------- Entrypoint ------------------------- #

if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--__child__":
        sys.argv.pop(1)          # 👈 关键：去掉模式标记
        child_main()
    elif len(sys.argv) >= 2 and sys.argv[1] == "--__probe__":
        sys.argv.pop(1)          # 👈 关键：去掉模式标记
        child_probe_main()
    else:
        main()

