"""
Pack a NAVSIM training metric cache (<src>/<log>/<scenario type>/<token>/metric_cache.pkl, listed in
<src>/metadata/*.csv) into the packed metric cache of navsim/planning/training/packed_cache.py. The metric_cache.pkl
files are stored verbatim (byte-identical); --scores also packs the per-sample anchor score index
(<scores>/<log>/<scenario type>/<token>/metric_cache.pkl.npy).

    python scripts/misc/pack_metric_cache.py --navsim-version v1 --src $NAVSIM_EXP_ROOT/Drive-JEPA-cache/train_metric_cache \
        --scores $NAVSIM_EXP_ROOT/Drive-JEPA-cache/anchors_scores_index --dst $NAVSIM_EXP_ROOT/train_metric_cache_v1_packed

--navsim-version is the version of the metric cache and of the scorer the anchor scores came from; it is stored in
packed.json and checked by the training code (metric_cache_refs).

Check the result with scripts/misc/packed_metric_cache_parity.py.
"""

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from navsim.planning.training.packed_cache import INDEX_NAME, SHARD_NAME  # noqa: E402


def list_samples(src):
    """[(log, relative path of metric_cache.pkl)] from the metadata csv, sorted by (log, token)."""
    metadata_dir = os.path.join(src, "metadata")
    csv = [f for f in sorted(os.listdir(metadata_dir)) if f.endswith(".csv")]
    assert len(csv) == 1, csv
    with open(os.path.join(metadata_dir, csv[0])) as f:
        lines = f.read().splitlines()
    assert lines[0] == "file_name", lines[0]
    rels = [os.path.join(*line.split("/")[-4:]) for line in lines[1:]]  # <log>/<scenario type>/<token>/metric_cache.pkl
    samples = sorted((rel.split("/")[0], rel.split("/")[2], rel) for rel in rels)
    tokens = [t for _, t, _ in samples]
    assert len(set(tokens)) == len(tokens), "duplicate tokens"
    return samples


def read_file(path):
    with open(path, "rb") as f:
        return f.read()


def pack(src, dst, workers, shard_bytes):
    samples = list_samples(src)
    print(f"{len(samples)} samples in {len({log for log, _, _ in samples})} logs", flush=True)
    os.makedirs(dst, exist_ok=True)
    shard, shard_file, shard_pos = -1, None, shard_bytes
    shards, offsets, lengths = [], [], []
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        paths = (os.path.join(src, rel) for _, _, rel in samples)
        for i, data in enumerate(pool.imap(read_file, paths, chunksize=16)):
            if shard_pos + len(data) > shard_bytes:
                if shard_file is not None:
                    shard_file.close()
                shard += 1
                shard_file = open(os.path.join(dst, SHARD_NAME.format(shard)), "wb")
                shard_pos = 0
            shard_file.write(data)
            shards.append(shard)
            offsets.append(shard_pos)
            lengths.append(len(data))
            shard_pos += len(data)
            if (i + 1) % 10000 == 0 or i + 1 == len(samples):
                print(f"{i + 1}/{len(samples)} {(i + 1) / (time.time() - t0):.1f} samples/s", flush=True)
    shard_file.close()
    np.savez(
        os.path.join(dst, INDEX_NAME),
        logs=np.array([log for log, _, _ in samples]),
        tokens=np.array([token for _, token, _ in samples]),
        rel_paths=np.array([rel for _, _, rel in samples]),
        shard=np.array(shards, dtype=np.int32),
        offset=np.array(offsets, dtype=np.int64),
        length=np.array(lengths, dtype=np.int64),
    )
    print(f"{len(samples)} samples, {shard + 1} shards, {sum(lengths) / 1e9:.1f} GB in shards", flush=True)
    return samples


def load_scores(path):
    return np.load(path)


def pack_scores(scores_dir, dst, samples, workers):
    """Row-aligned with index.npz: scores_offsets.npy (N+1), scores_values.npy (concatenated)."""
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        paths = [os.path.join(scores_dir, rel + ".npy") for _, _, rel in samples]
        values = pool.map(load_scores, paths, chunksize=64)
    assert all(v.ndim == 1 and v.dtype == values[0].dtype for v in values)
    np.save(os.path.join(dst, "scores_offsets.npy"), np.concatenate([[0], np.cumsum([len(v) for v in values])]))
    np.save(os.path.join(dst, "scores_values.npy"), np.concatenate(values))
    print(f"[scores] {len(values)} samples, {sum(len(v) for v in values)} values, dtype {values[0].dtype}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="metric cache root with metadata/*.csv")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--scores", default=None, help="per-sample anchor score index root")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shard-gb", type=float, default=4.0)
    parser.add_argument("--navsim-version", required=True, choices=["v1", "v2"],
                        help="metric cache / anchor score scorer version")
    args = parser.parse_args()

    assert not os.path.exists(os.path.join(args.dst, INDEX_NAME)), f"{args.dst} already packed"
    samples = pack(args.src, args.dst, args.workers, int(args.shard_gb * 1e9))
    if args.scores:
        pack_scores(args.scores, args.dst, samples, args.workers)
    info = {"kind": "metric_cache", "navsim_version": args.navsim_version, "src": os.path.abspath(args.src),
            "scores_src": args.scores and os.path.abspath(args.scores)}
    with open(os.path.join(args.dst, "packed.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
