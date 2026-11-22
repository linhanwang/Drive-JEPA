"""
Numeric NAVSIM v1 training metric cache for the GPU scorer (score_module/navsim_score_gpu.py): the geometry the
PDM scorer reads from each MetricCache pickle, as flat float64 arrays. Built from the packed metric cache
(scripts/misc/pack_metric_cache.py, with the anchor score index).

Per sample: the initial ego state array (11); the observation's objects (the 51 occupancy maps at 0.1 s are the
interpolated future detection tracks: an object's box per frame where it is present, its first-seen box length / width,
heading, agent-type and stopped flags from PDMObservation.unique_objects) as box centre + heading per frame, from
which OrientedBox.all_corners rebuilds the stored polygons to 1e-9 m; the drivable area polygons (ids into a global
table deduplicated by map token, with the on-route flag); the centerline and pdm_progress; the anchor score index
copied from the packed cache. Layout (CSR, <name>_off has N + 1 offsets):
    index.npz          tokens, logs, ego_state (N, 11), pdm_progress (N,), obj_off, poly_off, cl_off, scores_off
    obj_center.npy     (sum N_obj, 51, 2)   obj_yaw.npy (sum N_obj, 51)   obj_mask.npy (sum N_obj, 51) bool present
    obj_dims.npy       (sum N_obj, 2) [length, width]   obj_heading.npy (sum N_obj,) first-seen heading
    obj_flags.npy      (sum N_obj, 2) bool [is agent type, is stopped (|v| <= 0.05)]
    poly_ids.npy       (sum n_poly,) int32 into the global table   poly_route.npy (sum n_poly,) bool
    polygon_vertices.npy (sum V, 2)   polygon_off.npy (G + 1,)   polygon_types.npy (G,) int8   polygon_tokens.npy
    centerline.npy     (sum L, 2)     scores_values.npy (int64)

    python scripts/misc/build_score_cache.py --src $NAVSIM_EXP_ROOT/train_metric_cache_v1_packed \
        --dst $NAVSIM_EXP_ROOT/train_metric_cache_v1_gpu [--tokens-file <one token per line>]
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from navsim.planning.training.packed_cache import PackedMetricCache, PackedMetricRef, load_metric_cache  # noqa: E402

POLY_TYPES = ["LANE", "LANE_CONNECTOR", "ROADBLOCK", "INTERSECTION", "CARPARK_AREA", "DRIVABLE_AREA"]
N_FRAMES = 51  # occupancy maps: 41 proposal steps + 1 s TTC horizon at 0.1 s


def extract(args):
    """numeric data of a chunk of tokens: per-sample arrays + the chunk's polygons (token -> (type, coords))"""
    root, tokens = args
    import warnings
    warnings.simplefilter("ignore")
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array

    out, polygons, n_red, max_err = [], {}, 0, 0.0
    for token in tokens:
        mc = load_metric_cache(PackedMetricRef(root, token))
        ob = mc.observation
        maps = ob._occupancy_maps
        assert ob._observation_sample_res == 1 and len(maps) == N_FRAMES, (ob._observation_sample_res, len(maps))
        assert not ob._collided_track_ids, ob._collided_track_ids
        objs = [(t, o) for t, o in ob.unique_objects.items() if ob.red_light_token not in t]  # first-seen order
        n_red += len(ob.unique_objects) - len(objs)  # red lights never change a score (skipped by every metric)
        n = len(objs)
        center, yaw, mask = np.zeros((n, N_FRAMES, 2)), np.zeros((n, N_FRAMES)), np.zeros((n, N_FRAMES), dtype=bool)
        dims, heading, flags = np.zeros((n, 2)), np.zeros(n), np.zeros((n, 2), dtype=bool)
        index = {t: i for i, (t, _) in enumerate(objs)}
        for i, (t, obj) in enumerate(objs):
            dims[i] = obj.box.length, obj.box.width
            heading[i] = obj.box.center.heading
            stopped = not isinstance(obj, Agent) or obj.velocity.magnitude() <= 5e-02  # is_track_stopped
            flags[i] = obj.tracked_object_type in AGENT_TYPES, stopped
        for f, m in enumerate(maps):
            for t in m.tokens:
                if ob.red_light_token in t:
                    continue
                i = index[t]
                cs = np.asarray(m[t].exterior.coords, dtype=np.float64)
                assert cs.shape == (5, 2) and np.array_equal(cs[0], cs[4]), cs.shape
                cs = cs[:4]  # OrientedBox.all_corners order: front left, rear left, rear right, front right
                e = cs[0] - cs[1]
                center[i, f], yaw[i, f], mask[i, f] = cs.mean(0), np.arctan2(e[1], e[0]), True
                if f % 10 == 0:  # reconstruction check (the dominant cost of the build) on every 10th frame
                    rec = OrientedBox(StateSE2(center[i, f, 0], center[i, f, 1], yaw[i, f]), dims[i, 0], dims[i, 1], 1.0)
                    err = np.abs(np.array([[p.x, p.y] for p in rec.all_corners()]) - cs).max()
                    assert err < 1e-6, (token, t, f, err)
                    max_err = max(max_err, err)
        dm = mc.drivable_area_map
        ids, route = [], []
        for ptoken, ptype, geom in zip(dm.tokens, dm.map_types, dm._geometries):
            assert len(geom.interiors) == 0, (token, ptoken)
            coords = np.asarray(geom.exterior.coords, dtype=np.float64)
            assert np.array_equal(coords[0], coords[-1])
            coords = coords[:-1]
            # the layers' id spaces overlap (a roadblock and a lane id) and so do the cities' (one roadblock id with
            # different geometry in two maps): the key carries the geometry's hash
            key = (POLY_TYPES.index(ptype.name), ptoken, hashlib.md5(coords.tobytes()).hexdigest()[:16])
            if key not in polygons:
                polygons[key] = coords
            ids.append(key); route.append(ptoken in mc.route_lane_ids)
        pdm_progress = np.asarray(mc.pdm_progress, dtype=np.float64).reshape(-1)
        assert pdm_progress.shape == (1,), pdm_progress.shape
        out.append(dict(
            token=token, ego_state=ego_state_to_state_array(mc.ego_state), pdm_progress=float(pdm_progress[0]),
            obj_center=center, obj_yaw=yaw, obj_mask=mask, obj_dims=dims, obj_heading=heading, obj_flags=flags,
            poly_tokens=ids, poly_route=np.asarray(route, dtype=bool),
            centerline=np.asarray(mc.centerline.coords, dtype=np.float64),
        ))
    return out, polygons, n_red, max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="packed metric cache (pack_metric_cache.py, with --scores)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tokens-file", default=None, help="subset: one token per line")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    cache = PackedMetricCache(args.src)
    assert cache.info.get("navsim_version") == "v1", cache.info
    tokens = cache.tokens
    if args.tokens_file:
        wanted = set(open(args.tokens_file).read().split())
        tokens = [t for t in tokens if t in wanted]
        assert len(tokens) == len(wanted), f"{len(wanted) - len(tokens)} tokens not in {args.src}"
    rows = [cache._row[t] for t in tokens]
    print(f"{len(tokens)} samples", flush=True)
    os.makedirs(args.dst, exist_ok=True)
    assert not os.path.exists(os.path.join(args.dst, "index.npz")), f"{args.dst} already built"

    chunks = [(args.src, tokens[k:k + args.chunk]) for k in range(0, len(tokens), args.chunk)]
    tmp = os.path.join(args.dst, "tmp")
    os.makedirs(tmp, exist_ok=True)
    CSR = ("obj_center", "obj_yaw", "obj_mask", "obj_dims", "obj_heading", "obj_flags", "poly_route", "centerline")
    # per chunk: the variable-length arrays go to temporary files (the whole cache does not fit in memory), the
    # small per-sample values and the polygon tokens stay
    small, poly_tokens, polygons, n_red, max_err, n_done, t0 = [], [], {}, 0, 0.0, 0, time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for ci, (out, polys, red, err) in enumerate(pool.imap(extract, chunks)):
            for key in CSR:
                np.save(os.path.join(tmp, f"{key}_{ci:05d}.npy"), np.concatenate([s[key] for s in out]))
            for s in out:
                small.append((s["token"], s["ego_state"], s["pdm_progress"], len(s["obj_center"]), len(s["poly_tokens"]),
                              len(s["centerline"])))
                poly_tokens.append(s["poly_tokens"])
            n_done += len(out)
            n_red += red
            max_err = max(max_err, err)
            polygons.update(polys)
            if n_done % 10000 < args.chunk:
                print(f"  {n_done}/{len(tokens)} {n_done / (time.time() - t0):.0f} samples/s, {len(polygons)} polygons",
                      flush=True)
    assert [s[0] for s in small] == tokens

    ptokens = sorted(polygons)  # (type code, map token, geometry hash)
    pid = {t: i for i, t in enumerate(ptokens)}
    np.save(os.path.join(args.dst, "polygon_vertices.npy"), np.concatenate([polygons[t] for t in ptokens]))
    np.save(os.path.join(args.dst, "polygon_off.npy"),
            np.concatenate([[0], np.cumsum([len(polygons[t]) for t in ptokens])]).astype(np.int64))
    np.save(os.path.join(args.dst, "polygon_types.npy"), np.array([t[0] for t in ptokens], dtype=np.int8))
    np.save(os.path.join(args.dst, "polygon_tokens.npy"), np.array([t[1] for t in ptokens]))

    def concat_chunks(key):
        """temporary chunk files -> <dst>/<key>.npy, chunk by chunk through a memmap"""
        files = [os.path.join(tmp, f"{key}_{ci:05d}.npy") for ci in range(len(chunks))]
        heads = [np.load(f, mmap_mode="r") for f in files]
        total = sum(len(h) for h in heads)
        out = np.lib.format.open_memmap(os.path.join(args.dst, f"{key}.npy"), mode="w+", dtype=heads[0].dtype,
                                        shape=(total,) + heads[0].shape[1:])
        pos = 0
        for h, f in zip(heads, files):
            out[pos:pos + len(h)] = h
            pos += len(h)
            del h
            os.remove(f)
        out.flush()
        return total

    offsets = lambda counts: np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    obj_off, poly_off, cl_off = offsets([s[3] for s in small]), offsets([s[4] for s in small]), offsets([s[5] for s in small])
    for key in CSR:
        n = concat_chunks(key)
        assert n == {"poly_route": poly_off, "centerline": cl_off}.get(key, obj_off)[-1], key
    os.rmdir(tmp)
    np.save(os.path.join(args.dst, "poly_ids.npy"),
            np.array([pid[t] for toks in poly_tokens for t in toks], dtype=np.int32))
    scores = [cache.scores_index(t) for t in tokens]
    scores_off = offsets([len(v) for v in scores])
    np.save(os.path.join(args.dst, "scores_values.npy"), np.concatenate(scores).astype(np.int64))
    np.savez(os.path.join(args.dst, "index.npz"), tokens=np.array(tokens), logs=np.array([cache.logs[r] for r in rows]),
             ego_state=np.stack([s[1] for s in small]), pdm_progress=np.array([s[2] for s in small], dtype=np.float64),
             obj_off=obj_off, poly_off=poly_off, cl_off=cl_off, scores_off=scores_off)
    info = {"kind": "score_cache", "navsim_version": "v1", "src": os.path.abspath(args.src), "samples": len(tokens),
            "polygons": len(ptokens), "red_lights_skipped": n_red, "max_box_reconstruction_error_m": max_err,
            "seconds": round(time.time() - t0)}
    with open(os.path.join(args.dst, "packed.json"), "w") as f:
        json.dump(info, f, indent=2)
    total = sum(os.path.getsize(os.path.join(args.dst, f)) for f in os.listdir(args.dst))
    print(f"{len(tokens)} samples, {len(ptokens)} polygons ({len(np.load(os.path.join(args.dst, 'polygon_vertices.npy'), mmap_mode='r'))} vertices), "
          f"{obj_off[-1]} objects (box reconstruction error <= {max_err:.1e} m), {cl_off[-1]} centerline points, "
          f"{n_red} red lights skipped; {total / 1e9:.2f} GB in "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
