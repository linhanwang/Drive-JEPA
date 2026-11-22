"""
Equivalence test + timing of the GPU NAVSIM v2 (EPDMS) scorer (navsim_score_gpu.NavsimScoreGPU) against the CPU path
(compute_navsim_score.get_sub_score) on batches of the numeric score cache, with anchor proposals as in bench_score.py
(anchors nearest to the GT, random anchors, plus xy noise) and the GT itself.

  export NAVSIM_EXP_ROOT=... NAVSIM_DEVKIT_ROOT=$PWD PYTHONPATH=$PWD
  python scripts/misc/check_score_gpu.py --score-cache <numeric cache> --metric-cache <packed metric cache> \
      --feature-cache <packed feature cache (GT trajectories)> --n-batches 10 --batch 32
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.simplefilter("ignore")
from navsim.agents.drive_jepa_perception_based.score_module import compute_navsim_score as C  # noqa: E402
from navsim.agents.drive_jepa_perception_based.score_module.navsim_score_gpu import NavsimScoreGPU, ScoreCache  # noqa: E402
from navsim.planning.training.packed_cache import PackedMetricRef  # noqa: E402

NAMES = ["collision", "dac", "tlc", "ddc", "progress", "ttc", "lane_keeping", "history_comfort", "final"]


def reference(metric_root, tokens, proposals):
    res = [C.get_sub_score(PackedMetricRef(metric_root, t), p, False) for t, p in zip(tokens, proposals)]
    return (np.stack([r[0] for r in res]), np.stack([r[1] for r in res]), np.stack([r[2] for r in res]),
            np.stack([r[3] for r in res]))


def n_candidates(metric_root, token, poses, p, kind):
    """objects intersecting proposal p at its first at-fault collision (kind 0) / TTC (kind 1) step in the CPU
    scorer: > 1 means the key agent is a tie that the STRtree order decides (the GPU scorer takes the lowest index)"""
    C.get_sub_score(PackedMetricRef(metric_root, token), poses, False)
    sc = C.scorer
    p = p + 1  # the CPU scorer's proposal 0 is the PDM trajectory (its row is dropped from the returned scores)
    t = int(sc._collision_time_idcs[p] if kind == 0 else sc._ttc_time_idcs[p])
    if kind == 0:
        tokens = sc._observation[t].intersects(sc._ego_polygons[p, t])
    else:
        import shapely
        tokens = set()
        for s_idx, shift in enumerate((0, 3, 6, 9)):
            coords = sc._ego_coords[p, t].copy()
            coords[4] = coords[0]
            speed = np.hypot(sc._states[p, t, 3], sc._states[p, t, 4])
            dxy = np.array([np.cos(sc._states[p, t, 2]), np.sin(sc._states[p, t, 2])]) * speed * shift * 0.1
            tokens |= set(sc._observation[t + shift].intersects(shapely.Polygon(coords + dxy)))
    return len([tok for tok in tokens if sc._observation.red_light_token not in tok])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-cache", required=True)
    ap.add_argument("--metric-cache", required=True)
    ap.add_argument("--feature-cache", required=True)
    ap.add_argument("--anchors", default="data/8192.npy")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--proposals", type=int, default=32)
    ap.add_argument("--n-batches", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="print each mismatching (sample, proposal)")
    ap.add_argument("--tokens-file", default=None,
                    help="text file with one token per line: check these tokens in order instead of random ones")
    args = ap.parse_args()
    dev = torch.device(args.device)

    cache = ScoreCache(args.score_cache)
    scorer = NavsimScoreGPU(cache, dev)
    ix = np.load(os.path.join(args.feature_cache, "index.npz"))
    gt_all = {str(t): g for t, g in zip(ix["tokens"], ix["f_trajectory"])}
    tokens_all = [t for t in cache.tokens if t in gt_all]
    if args.tokens_file:
        wanted = set(gt_all) & set(cache.tokens)
        fixed = [t for t in open(args.tokens_file).read().split() if t in wanted]
        args.n_batches = (len(fixed) + args.batch - 1) // args.batch
        print(f"{len(fixed)} tokens from {args.tokens_file} in {args.n_batches} batches", flush=True)
    anchors = np.load(args.anchors)[:, 4::5].astype(np.float32)  # (K, 8, 3), DriveJEPAAgent.anchors
    print(f"{len(tokens_all)} tokens with GT, {len(anchors)} anchors", flush=True)

    rng = np.random.RandomState(args.seed)
    P = args.proposals
    mism = {k: 0 for k in NAMES + ["key_labels", "key_corners", "ego_areas"]}
    key_amb = {"key_labels": 0, "key_corners": 0}
    maxdiff = {"progress": 0.0, "final": 0.0, "key_corners": 0.0}
    n_total, t_ref, t_gpu = 0, [], []
    for b in range(args.n_batches):
        tokens = fixed[b * args.batch:(b + 1) * args.batch] if args.tokens_file else \
            [str(t) for t in rng.choice(tokens_all, args.batch, replace=False)]
        gt = np.stack([gt_all[t] for t in tokens]).astype(np.float32)  # (B, 8, 3)
        mode = ["nearest", "random", "mixed"][b % 3]
        props = np.zeros((len(tokens), P, 8, 3), dtype=np.float32)
        for i in range(len(tokens)):
            d = np.linalg.norm(anchors[:, :, :2] - gt[i, None, :, :2], axis=-1).mean(-1)
            near = np.argsort(d)[:P]
            rand = rng.choice(len(anchors), P, replace=False)
            idx = near if mode == "nearest" else rand if mode == "random" else np.concatenate([near[:P // 2], rand[P // 2:]])
            props[i] = anchors[idx]
            props[i, 0] = gt[i]  # proposal 0: the GT (as the validation's predicted trajectory would be)
            props[i, 1:, :, :2] += 0.1 * rng.randn(P - 1, 8, 2).astype(np.float32)
        t0 = time.perf_counter()
        sc_r, kc_r, kl_r, ea_r = reference(args.metric_cache, tokens, props)
        t_ref.append(time.perf_counter() - t0)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        sc_n, kc_n, kl_n, ea_n = scorer(torch.from_numpy(props).to(dev), tokens)
        torch.cuda.synchronize(dev)
        t_gpu.append(time.perf_counter() - t0)
        sc_n, kc_n, kl_n, ea_n = (x.cpu().numpy() for x in (sc_n, kc_n, kl_n, ea_n))
        n_total += sc_r.shape[0] * sc_r.shape[1]
        for j, k in enumerate(NAMES):
            diff = np.abs(sc_r[..., j] - sc_n[..., j])
            if k in maxdiff:
                maxdiff[k] = max(maxdiff[k], float(diff.max()))
                bad = diff > 1e-9
            else:
                bad = diff != 0
            mism[k] += int(bad.sum())
            if args.verbose and bad.any():
                for i, p in zip(*np.nonzero(bad)):
                    print(f"   {k} {tokens[i]} p{p}: ref {sc_r[i, p, j]:.6f} gpu {sc_n[i, p, j]:.6f} "
                          f"(ref row {np.round(sc_r[i, p], 4)}, gpu row {np.round(sc_n[i, p], 4)})")
        bad_ea = (ea_r != ea_n).any(-1).any(-1)
        mism["ego_areas"] += int(bad_ea.sum())
        bad_l = (kl_r != kl_n).any(-1).any(-1)
        kc_d = np.abs(kc_r - kc_n).max(axis=(-1, -2, -3, -4))
        maxdiff["key_corners"] = max(maxdiff["key_corners"], float(kc_d.max()))
        bad_c = kc_d > 1e-6
        mism["key_labels"] += int(bad_l.sum())
        mism["key_corners"] += int(bad_c.sum())
        for i, p in zip(*np.nonzero(bad_l | bad_c)):  # explained by several objects at the first step?
            kinds = [k for k in (0, 1) if (kl_r[i, p, :, k] != kl_n[i, p, :, k]).any()
                     or np.abs(kc_r[i, p, :, k] - kc_n[i, p, :, k]).max() > 1e-6]
            amb = all(n_candidates(args.metric_cache, tokens[i], props[i], p, k) > 1 for k in kinds)
            key_amb["key_labels"] += int(amb and bad_l[i, p])
            key_amb["key_corners"] += int(amb and bad_c[i, p])
            if args.verbose:
                print(f"   {tokens[i]} p{p}: key_labels {bad_l[i, p]} key_corners {bad_c[i, p]} kinds {kinds} "
                      f"ambiguous {amb} (labels ref {kl_r[i, p].sum(0)} gpu {kl_n[i, p].sum(0)})")
        if args.verbose and bad_ea.any():
            for i, p in zip(*np.nonzero(bad_ea)):
                print(f"   {tokens[i]} p{p}: ego_areas differ at steps {np.nonzero((ea_r[i, p] != ea_n[i, p]).any(-1))[0]}")
        print(f"b{b} {mode:8s} B={len(tokens)} P={P}: ref {t_ref[-1] * 1e3:7.1f} ms  gpu {t_gpu[-1] * 1e3:7.1f} ms  "
              f"mismatches so far {mism}", flush=True)

    print(f"\n{n_total} (sample, proposal) pairs; mismatches: {mism}")
    print(f"  of which key-agent mismatches with >1 object at the first step (tree order vs lowest index): {key_amb}")
    print(f"  max |diff| progress {maxdiff['progress']:.2e}, final {maxdiff['final']:.2e}, key corners {maxdiff['key_corners']:.2e}")
    print(f"timing (B={args.batch}, P={P}, incl. sync): reference get_sub_score in-process median {np.median(t_ref) * 1e3:.1f} ms; "
          f"GPU scorer median {np.median(t_gpu[1:]) * 1e3:.1f} ms (first call {t_gpu[0] * 1e3:.1f} ms)")


if __name__ == "__main__":
    main()
