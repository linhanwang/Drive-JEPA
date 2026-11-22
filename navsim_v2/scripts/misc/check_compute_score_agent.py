"""DriveJEPAAgent.compute_score with config.gpu_score=True vs False (the shapely process pool) on batches of a packed
feature cache: every output of the training call (test=False) and the validation call (test=True), with random anchor
proposals (+ the GT as proposal 0).

  export NAVSIM_EXP_ROOT=... NAVSIM_DEVKIT_ROOT=$PWD PYTHONPATH=$PWD NAVSIM_SCORE_CACHE=<numeric cache> \
      NAVSIM_METRIC_CACHE=<packed metric cache>
  python scripts/misc/check_compute_score_agent.py <packed feature cache> [--batch 32] [--n-batches 3]"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.simplefilter("ignore")
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from navsim.planning.training.packed_cache import PackedCacheDataset  # noqa: E402
from torch.utils.data import default_collate  # noqa: E402
from check_score_gpu import n_candidates  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--n-batches", type=int, default=3)
args = ap.parse_args()
dev = torch.device("cuda")

cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../navsim/planning/script/config/common/agent"))
agents = {}
for gpu in (True, False):
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name="drive_jepa_perception_based_agent", overrides=[f"+config.gpu_score={str(gpu).lower()}"])
    agents[gpu] = instantiate(cfg).to(dev).train()
ds = PackedCacheDataset(args.cache, agents[True].get_feature_builders(), agents[True].get_target_builders())
known = set(agents[True].train_metric_cache_paths) & set(agents[False].train_metric_cache_paths)
rows = [i for i, t in enumerate(ds.tokens) if t in known]
rng = np.random.RandomState(0)
anchors = torch.from_numpy(agents[True].anchors.astype(np.float32)).to(dev)
P = agents[True]._config.proposal_num

names_train = ["final_scores", "best_scores", "target_scores", "key_agent_corners", "key_agent_labels", "ego_areas"]
names_test = ["score", "best_score", "final_scores", "l2", "target_scores0"]
worst = {}
times = {True: [], False: []}
for b in range(args.n_batches):
    sel = rng.choice(rows, args.batch, replace=False)
    _, targets = default_collate([ds[int(r)] for r in sel])
    targets = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in targets.items()}
    props = anchors[torch.randint(0, len(anchors), (args.batch, P), device=dev)].clone()
    props[:, 0] = targets["trajectory"].float()
    props[:, 1:, :, :2] += 0.1 * torch.randn_like(props[:, 1:, :, :2])
    for test, names in ((False, names_train), (True, names_test)):
        outs = {}
        for gpu in (True, False):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs[gpu] = agents[gpu].compute_score(targets, props, test=test)
            torch.cuda.synchronize()
            if not test:
                times[gpu].append(time.perf_counter() - t0)
        for i, name in enumerate(names):
            a, c = outs[True][i], outs[False][i]
            d = (a.double() - c.double()).abs().max().item() if a.numel() else 0.0
            worst[name] = max(worst.get(name, 0.0), d)
        if not test:  # key-agent differences: ties at the first step (tree order vs lowest object index)?
            kl_g, kl_p = outs[True][4].cpu().numpy(), outs[False][4].cpu().numpy()
            kc_g, kc_p = outs[True][3].cpu().numpy(), outs[False][3].cpu().numpy()
            bad = (kl_g != kl_p).any(-1).any(-1) | (np.abs(kc_g - kc_p).max(axis=(-1, -2, -3, -4)) > 1e-3)
            for i_s, p_ in zip(*np.nonzero(bad)):
                kinds = [k for k in (0, 1) if (kl_g[i_s, p_, :, k] != kl_p[i_s, p_, :, k]).any()
                         or np.abs(kc_g[i_s, p_, :, k] - kc_p[i_s, p_, :, k]).max() > 1e-3]
                root, tok = agents[False].train_metric_cache_paths[targets["token"][i_s]]  # a PackedMetricRef
                n_c = [n_candidates(root, tok, props[i_s].cpu().numpy(), int(p_), k) for k in kinds]
                worst["key-agent pairs differing"] = worst.get("key-agent pairs differing", 0) + 1
                worst["  of which ties (>1 object at the first step)"] = (
                    worst.get("  of which ties (>1 object at the first step)", 0) + int(all(n > 1 for n in n_c)))
        if not test:
            same_index = all(np.array_equal(x, y) for x, y in zip(outs[True][6], outs[False][6]))
            worst["scores_index identical"] = min(worst.get("scores_index identical", 1), int(same_index))
    print(f"batch {b}: gpu {times[True][-1] * 1e3:.0f} ms, pool {times[False][-1] * 1e3:.0f} ms", flush=True)
print("max |gpu - pool| per output over all batches:")
for k, v in worst.items():
    print(f"  {k:24s} {v:.3e}")
print(f"compute_score (test=False, B={args.batch}, P={P}): gpu median {np.median(times[True]) * 1e3:.1f} ms, "
      f"pool median {np.median(times[False]) * 1e3:.1f} ms")
