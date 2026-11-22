"""
Parity check: packed cache (run_dataset_caching.py cache_format=packed, read by
PackedCacheDataset) vs a per-sample <cache>/<log>/<token>/<builder>.gz cache of the same scenes.

  1. (log, token) sets are identical
  2. every feature/target field, as the training loader returns it: same keys, Python type, dtype, shape, exact values
  3. --u8: the u8_images=True loader returns the same images after .float().div(255)

    python scripts/misc/packed_cache_parity.py --src $NAVSIM_EXP_ROOT/<dir cache> --packed $NAVSIM_EXP_ROOT/<packed>
"""

import argparse
import gzip
import multiprocessing
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from navsim.planning.training.packed_cache import BUILDER_ALIASES, PackedCacheDataset  # noqa: E402


class Builder:
    def __init__(self, name):
        self.name = name

    def get_unique_name(self):
        return self.name


# fork after torch ops in the parent can deadlock torch's OpenMP pool in the workers
SPAWN = multiprocessing.get_context("spawn")


def load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, str):
        return a == b
    if isinstance(a, torch.Tensor):
        a, b = a.numpy(), b.numpy()
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def make_dataset(packed, feature_files, target_files, u8_images=False):
    alias = lambda n: BUILDER_ALIASES.get(n, n)
    return PackedCacheDataset(packed, [Builder(alias(n)) for n in feature_files],
                              [Builder(alias(n)) for n in target_files], u8_images=u8_images)


def check_range(args):
    src, packed, feature_files, target_files, indices, u8 = args
    torch.set_num_threads(1)
    ds = make_dataset(packed, feature_files, target_files)
    ds_u8 = make_dataset(packed, feature_files, target_files, u8_images=True) if u8 else None
    fails = []
    for i in indices:
        sample_dir = os.path.join(src, ds.logs[i], ds.tokens[i])
        expected = []
        for files in (feature_files, target_files):
            d = {}
            for n in files:
                d.update(load(os.path.join(sample_dir, f"{n}.gz")))
            expected.append(d)
        for name, s, p in zip(("features", "targets"), expected, ds[i]):
            if set(s) != set(p):
                fails.append((sample_dir, f"{name} keys {sorted(s)} vs {sorted(p)}"))
                continue
            fails += [(sample_dir, f"{name}.{k}") for k in s if not same(s[k], p[k])]
        if ds_u8 is not None:
            for k, v in ds_u8[i][0].items():
                if isinstance(v, torch.Tensor) and v.dtype == torch.uint8:
                    if not same(v.float().div(255), expected[0][k]):
                        fails.append((sample_dir, f"u8 features.{k}"))
    return len(indices), fails


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--packed", required=True)
    parser.add_argument("--feature-files", nargs="+", default=None, help="default: source files ending in _feature")
    parser.add_argument("--target-files", nargs="+", default=None, help="default: source files ending in _target")
    parser.add_argument("--stride", type=int, default=1, help="check every n-th sample")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--u8", action="store_true", help="also check the u8_images loader")
    args = parser.parse_args()

    ok = True
    logs = sorted(d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d)))
    src_samples = [(log, token) for log in logs for token in sorted(os.listdir(os.path.join(args.src, log)))]
    files = sorted(n[:-3] for n in os.listdir(os.path.join(args.src, *src_samples[0])) if n.endswith(".gz"))
    feature_files = args.feature_files or [n for n in files if n.endswith("_feature")]
    target_files = args.target_files or [n for n in files if n.endswith("_target")]
    assert sorted(feature_files + target_files) == files, (feature_files, target_files, files)

    ds = make_dataset(args.packed, feature_files, target_files)
    same_set = list(zip(ds.logs, ds.tokens)) == src_samples
    print(f"[samples] packed {len(ds)}, source {len(src_samples)}, (log, token) lists identical: {same_set}")
    ok &= same_set

    indices = list(range(0, len(ds), args.stride))
    chunks = [(args.src, args.packed, feature_files, target_files, indices[k:k + 500], args.u8)
              for k in range(0, len(indices), 500)]
    checked, fails = 0, []
    with SPAWN.Pool(args.workers) as pool:
        for n, f in pool.imap_unordered(check_range, chunks):
            checked += n
            fails += f
            if checked % 20000 < 500:
                print(f"  checked {checked}/{len(indices)}, fails so far {len(fails)}", flush=True)
    print(f"[fields] {feature_files} + {target_files} on {checked} samples{' (+ u8 loader)' if args.u8 else ''}: "
          f"{'all exact' if not fails else f'{len(fails)} FAILS e.g. {fails[:5]}'}")
    ok &= not fails

    print("PARITY OK" if ok else "PARITY FAILED")


if __name__ == "__main__":
    main()
