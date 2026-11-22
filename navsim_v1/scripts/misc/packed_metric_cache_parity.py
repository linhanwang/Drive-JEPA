"""
Parity check: packed metric cache (scripts/misc/pack_metric_cache.py) vs the per-sample metric cache it was packed from.

  1. sample sets identical: packed index == metadata csv == metric_cache.pkl files on disk
  2. every sample: packed bytes == metric_cache.pkl bytes (read through PackedMetricCache)
  3. --scores: score files on disk == packed samples, every sample's load_metric_scores_index identical (dtype/shape/values)
  4. --object-samples N: load_metric_cache(packed ref) pickles to the same bytes as lzma.open + pickle.load of the file
  5. --score-samples N: Drive-JEPA get_sub_score (PDM scoring of random anchor proposals + anchor score index) identical
     for the packed ref and the per-sample path (needs --scores = <src>/../anchors_scores_index, the per-sample layout)

    python scripts/misc/packed_metric_cache_parity.py --src $NAVSIM_EXP_ROOT/Drive-JEPA-cache/train_metric_cache \
        --scores $NAVSIM_EXP_ROOT/Drive-JEPA-cache/anchors_scores_index --packed $NAVSIM_EXP_ROOT/train_metric_cache_v1_packed
"""

import argparse
import lzma
import multiprocessing
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from navsim.planning.training.packed_cache import (  # noqa: E402
    PackedMetricCache, PackedMetricRef, load_metric_cache, load_metric_scores_index,
)
from pack_metric_cache import list_samples  # noqa: E402

SPAWN = multiprocessing.get_context("spawn")


def walk_files(root, suffix):
    """Relative paths <log>/<scenario type>/<token>/<file> ending in suffix."""
    out = []
    for log in sorted(os.listdir(root)):
        if log == "metadata" or not os.path.isdir(os.path.join(root, log)):
            continue
        for scenario_type in os.listdir(os.path.join(root, log)):
            for token in os.listdir(os.path.join(root, log, scenario_type)):
                d = os.path.join(root, log, scenario_type, token)
                out += [os.path.join(log, scenario_type, token, f) for f in os.listdir(d) if f.endswith(suffix)]
    return out


def same_array(a, b):
    return type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def check_range(args):
    src, scores, packed, rows = args
    cache = PackedMetricCache(packed)
    index = np.load(os.path.join(packed, "index.npz"))
    fails = []
    for i in rows:
        token, rel = cache.tokens[i], str(index["rel_paths"][i])
        with open(os.path.join(src, rel), "rb") as f:
            if cache.read_bytes(token) != f.read():
                fails.append((rel, "bytes"))
        if scores and not same_array(load_metric_scores_index(PackedMetricRef(packed, token)),
                                     np.load(os.path.join(scores, rel + ".npy"))):
            fails.append((rel, "scores"))
    return len(rows), fails


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--packed", required=True)
    parser.add_argument("--scores", default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--object-samples", type=int, default=0)
    parser.add_argument("--score-samples", type=int, default=0)
    args = parser.parse_args()
    ok = True

    cache = PackedMetricCache(args.packed)
    rel_paths = [str(r) for r in np.load(os.path.join(args.packed, "index.npz"))["rel_paths"]]
    csv_rels = [rel for _, _, rel in list_samples(args.src)]
    disk_rels = sorted(walk_files(args.src, "metric_cache.pkl"))
    same = rel_paths == csv_rels and sorted(rel_paths) == disk_rels
    same &= cache.tokens == [r.split("/")[2] for r in rel_paths] and cache.logs == [r.split("/")[0] for r in rel_paths]
    print(f"[samples] packed {len(rel_paths)}, csv {len(csv_rels)}, files on disk {len(disk_rels)}, identical: {same}")
    ok &= same
    if args.scores:
        score_rels = sorted(r[:-len(".npy")] for r in walk_files(args.scores, "metric_cache.pkl.npy"))
        same = score_rels == sorted(rel_paths)
        print(f"[scores] files on disk {len(score_rels)}, same samples: {same}")
        ok &= same

    rows = list(range(len(rel_paths)))
    chunks = [(args.src, args.scores, args.packed, rows[k:k + 500]) for k in range(0, len(rows), 500)]
    checked, fails = 0, []
    with SPAWN.Pool(args.workers) as pool:
        for n, f in pool.imap_unordered(check_range, chunks):
            checked += n
            fails += f
            if checked % 20000 < 500:
                print(f"  checked {checked}/{len(rows)}, fails so far {len(fails)}", flush=True)
    what = "metric_cache.pkl bytes" + (" + score index" if args.scores else "")
    print(f"[per sample] {what} on {checked} samples: "
          f"{'all exact' if not fails else f'{len(fails)} FAILS e.g. {fails[:5]}'}")
    ok &= not fails

    rng = np.random.RandomState(0)
    if args.object_samples:
        bad = []
        for i in rng.choice(len(rows), min(args.object_samples, len(rows)), replace=False):
            with lzma.open(os.path.join(args.src, rel_paths[i]), "rb") as f:
                expected = pickle.load(f)
            got = load_metric_cache(PackedMetricRef(args.packed, cache.tokens[i]))
            if type(got) is not type(expected) or pickle.dumps(got) != pickle.dumps(expected):
                bad.append(rel_paths[i])
        print(f"[objects] load_metric_cache on {min(args.object_samples, len(rows))} samples: "
              f"{'all identical' if not bad else f'{len(bad)} FAILS e.g. {bad[:5]}'}")
        ok &= not bad

    if args.score_samples:
        assert args.scores, "--score-samples needs --scores"
        from navsim.agents.drive_jepa_perception_based.score_module.compute_navsim_score import get_sub_score
        # get_sub_score of a per-sample path reads the index from <src>/../anchors_scores_index
        assert os.path.samefile(os.path.join(args.src, "..", "anchors_scores_index"), args.scores), args.scores
        anchors = np.load(os.path.join(os.path.dirname(__file__), "../../data/8192.npy"))[:, 4::5]
        bad = []
        for i in rng.choice(len(rows), min(args.score_samples, len(rows)), replace=False):
            poses = anchors[rng.choice(len(anchors), 64, replace=False)]
            expected = get_sub_score(os.path.join(args.src, rel_paths[i]), poses, False)
            got = get_sub_score(PackedMetricRef(args.packed, cache.tokens[i]), poses, False)
            if len(got) != len(expected) or not all(same_array(a, b) for a, b in zip(got, expected)):
                bad.append(rel_paths[i])
        print(f"[get_sub_score] Drive-JEPA scoring on {min(args.score_samples, len(rows))} samples: "
              f"{'all identical' if not bad else f'{len(bad)} FAILS e.g. {bad[:5]}'}")
        ok &= not bad

    print("PARITY OK" if ok else "PARITY FAILED")


if __name__ == "__main__":
    main()
