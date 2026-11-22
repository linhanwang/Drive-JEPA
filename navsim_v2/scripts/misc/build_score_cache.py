"""
Numeric NAVSIM v2 training metric cache for the GPU scorer (score_module/navsim_score_gpu.py): the geometry the
training PDM scorer reads from each MetricCache pickle, as flat float64 arrays. Built from the packed metric cache
(scripts/misc/pack_metric_cache.py --navsim-version v2, with the anchor score index).

Per sample: the initial ego state array (11); the observation's objects (the 41 occupancy maps at 0.1 s are the
interpolated future detection tracks: an object's box per frame where it is present, its first-seen box length / width,
heading, agent-type and stopped flags from PDMObservation.unique_objects) as box centre + heading per frame, from
which OrientedBox.all_corners rebuilds the stored polygons to 1e-9 m; the red-light lane polygons of the observation
(ids into the global polygon table, with their per-frame presence mask); the drivable area polygons (ids into the
global table deduplicated by map token, with the on-route flag); the centerline; the human history states at 0.1 s
that PDMScorer._calculate_history_comfort pads before the proposals; the masked progress (raw progress x
multiplicative metrics) of the PDM-Closed trajectory under the training scorer, which normalizes the proposals'
progress; the anchor score index copied from the packed cache. Layout (CSR, <name>_off has N + 1 offsets):
    index.npz          tokens, logs, ego_state (N, 11), pdm_masked_progress (N,), obj_off, poly_off, cl_off, red_off,
                       hist_off, scores_off
    obj_center.npy     (sum N_obj, 41, 2)   obj_yaw.npy (sum N_obj, 41)   obj_mask.npy (sum N_obj, 41) bool present
    obj_dims.npy       (sum N_obj, 2) [length, width]   obj_heading.npy (sum N_obj,) first-seen heading
    obj_flags.npy      (sum N_obj, 2) bool [is agent type, is stopped (|v| <= 0.05)]
    poly_ids.npy       (sum n_poly,) int32 into the global table   poly_route.npy (sum n_poly,) bool
    red_ids.npy        (sum n_red,) int32 into the global table    red_mask.npy (sum n_red, 41) bool active at frame
    hist_states.npy    (sum H, 11) float64
    polygon_vertices.npy (sum V, 2)   polygon_off.npy (G + 1,)   polygon_types.npy (G,) int8   polygon_tokens.npy
    centerline.npy     (sum L, 2)     scores_values.npy (int64)

    python scripts/misc/build_score_cache.py --src $NAVSIM_EXP_ROOT/train_metric_cache_v2_packed \
        --dst $NAVSIM_EXP_ROOT/train_metric_cache_v2_gpu [--tokens-file <one token per line>]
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

POLY_TYPES = ["LANE", "LANE_CONNECTOR", "ROADBLOCK", "INTERSECTION", "CARPARK_AREA", "DRIVABLE_AREA", "RED_LIGHT"]
RED_LIGHT_CODE = POLY_TYPES.index("RED_LIGHT")
N_FRAMES = 41  # occupancy maps: 41 proposal steps at 0.1 s (v2: no TTC extension)


def polygon_key(ptype_code, ptoken, coords):
    """the layers' id spaces overlap (a roadblock and a lane id) and so do the cities' (one roadblock id with
    different geometry in two maps): the key carries the geometry's hash"""
    return (ptype_code, ptoken, hashlib.md5(coords.tobytes()).hexdigest()[:16])


def ring(geom):
    coords = np.asarray(geom.exterior.coords, dtype=np.float64)
    assert np.array_equal(coords[0], coords[-1])
    return coords[:-1]


def extract(args):
    """numeric data of a chunk of tokens: per-sample arrays + the chunk's polygons (key -> coords)"""
    root, tokens = args
    import warnings
    warnings.simplefilter("ignore")
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        ego_state_to_state_array, ego_states_to_state_array)
    from navsim.agents.drive_jepa_perception_based.score_module import compute_navsim_score as C

    out, polygons, max_err = [], {}, 0.0
    for token in tokens:
        mc = load_metric_cache(PackedMetricRef(root, token))
        ob = mc.observation
        maps = ob._occupancy_maps
        assert ob._observation_sample_res == 1 and len(maps) == N_FRAMES, (ob._observation_sample_res, len(maps))
        assert not ob._collided_track_ids, ob._collided_track_ids
        assert ob._occupancy_maps_tl is not None and len(ob._occupancy_maps_tl) == N_FRAMES
        objs = list(ob.unique_objects.items())  # first-seen order; red lights are not tracked objects
        assert all(ob.red_light_token not in t for t, _ in objs)
        n = len(objs)
        center, yaw, mask = np.zeros((n, N_FRAMES, 2)), np.zeros((n, N_FRAMES)), np.zeros((n, N_FRAMES), dtype=bool)
        dims, heading, flags = np.zeros((n, 2)), np.zeros(n), np.zeros((n, 2), dtype=bool)
        index = {t: i for i, (t, _) in enumerate(objs)}
        for i, (t, obj) in enumerate(objs):
            dims[i] = obj.box.length, obj.box.width
            heading[i] = obj.box.center.heading
            stopped = not isinstance(obj, Agent) or obj.velocity.magnitude() <= 5e-02  # is_track_stopped
            flags[i] = obj.tracked_object_type in AGENT_TYPES, stopped
        red_keys, red_index, red_mask = [], {}, []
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
            # the red-light lane polygons of the frame (the occupancy map's own copies: the tokens of the map)
            tl_tokens, tl_polys = ob._occupancy_maps_tl[f]
            assert list(tl_tokens) == [t for t in m.tokens if ob.red_light_token in t], token
            for t, geom in zip(tl_tokens, tl_polys):
                assert len(geom.interiors) == 0, (token, t)
                coords = ring(m[t])  # as stored in the occupancy map (PDMOccupancyMap rebuilds Polygon(coords))
                key = polygon_key(RED_LIGHT_CODE, t[len(ob.red_light_token) + 1:], coords)
                if key not in red_index:
                    red_index[key] = len(red_keys)
                    red_keys.append(key)
                    red_mask.append(np.zeros(N_FRAMES, dtype=bool))
                    polygons.setdefault(key, coords)
                red_mask[red_index[key]][f] = True
        dm = mc.drivable_area_map
        ids, route = [], []
        for ptoken, ptype, geom in zip(dm.tokens, dm.map_types, dm._geometries):
            assert len(geom.interiors) == 0, (token, ptoken)
            coords = ring(geom)
            key = polygon_key(POLY_TYPES.index(ptype.name), ptoken, coords)
            if key not in polygons:
                polygons[key] = coords
            ids.append(key); route.append(ptoken in mc.route_lane_ids)
        # the human history states (PDMScorer._calculate_history_comfort, verbatim)
        past = mc.past_human_trajectory
        assert past is not None, token
        t_us = np.arange(past.start_time.time_us, past.end_time.time_us, int(0.1 * 1e6), dtype=np.int64)
        t_us = np.clip(t_us, past.start_time.time_us, past.end_time.time_us)
        hist = ego_states_to_state_array(past.get_state_at_times([TimePoint(t) for t in t_us[:-1]]))
        assert hist.ndim == 2 and hist.shape[1] == 11 and len(hist) > 0, (token, hist.shape)
        # the PDM-Closed trajectory's masked progress under the training scorer (compute_navsim_score: proposal 0)
        simulated = C.before_score_proposals(mc, [], mc.ego_state)
        assert simulated.shape == (1, N_FRAMES, 11), simulated.shape
        C.scorer.score_proposals(simulated, ob, mc.centerline, mc.route_lane_ids, dm, mc.map_parameters, None,
                                 mc.past_human_trajectory)
        pdm_masked = float(C.scorer._progress_raw[0] * C.scorer._multi_metrics.prod(axis=0)[0])
        out.append(dict(
            token=token, ego_state=ego_state_to_state_array(mc.ego_state), pdm_masked_progress=pdm_masked,
            obj_center=center, obj_yaw=yaw, obj_mask=mask, obj_dims=dims, obj_heading=heading, obj_flags=flags,
            poly_tokens=ids, poly_route=np.asarray(route, dtype=bool),
            red_tokens=red_keys, red_mask=np.asarray(red_mask, dtype=bool).reshape(-1, N_FRAMES),
            hist_states=np.asarray(hist, dtype=np.float64),
            centerline=np.asarray(mc.centerline.linestring.coords, dtype=np.float64),
        ))
    return out, polygons, max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="packed v2 metric cache (pack_metric_cache.py, with --scores)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tokens-file", default=None, help="subset: one token per line")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    cache = PackedMetricCache(args.src)
    assert cache.info.get("navsim_version") == "v2", cache.info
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
    CSR = ("obj_center", "obj_yaw", "obj_mask", "obj_dims", "obj_heading", "obj_flags", "poly_route", "red_mask",
           "hist_states", "centerline")
    # per chunk: the variable-length arrays go to temporary files (the whole cache does not fit in memory), the
    # small per-sample values and the polygon keys stay
    small, poly_tokens, red_tokens, polygons, max_err, n_done, t0 = [], [], [], {}, 0.0, 0, time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for ci, (out, polys, err) in enumerate(pool.imap(extract, chunks)):
            for key in CSR:
                np.save(os.path.join(tmp, f"{key}_{ci:05d}.npy"), np.concatenate([s[key] for s in out]))
            for s in out:
                small.append((s["token"], s["ego_state"], s["pdm_masked_progress"], len(s["obj_center"]),
                              len(s["poly_tokens"]), len(s["centerline"]), len(s["red_tokens"]), len(s["hist_states"])))
                poly_tokens.append(s["poly_tokens"])
                red_tokens.append(s["red_tokens"])
            n_done += len(out)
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
    red_off, hist_off = offsets([s[6] for s in small]), offsets([s[7] for s in small])
    expected = {"poly_route": poly_off, "centerline": cl_off, "red_mask": red_off, "hist_states": hist_off}
    for key in CSR:
        n = concat_chunks(key)
        assert n == expected.get(key, obj_off)[-1], key
    os.rmdir(tmp)
    np.save(os.path.join(args.dst, "poly_ids.npy"),
            np.array([pid[t] for toks in poly_tokens for t in toks], dtype=np.int32))
    np.save(os.path.join(args.dst, "red_ids.npy"),
            np.array([pid[t] for toks in red_tokens for t in toks], dtype=np.int32))
    scores = [cache.scores_index(t) for t in tokens]
    scores_off = offsets([len(v) for v in scores])
    np.save(os.path.join(args.dst, "scores_values.npy"), np.concatenate(scores).astype(np.int64))
    np.savez(os.path.join(args.dst, "index.npz"), tokens=np.array(tokens), logs=np.array([cache.logs[r] for r in rows]),
             ego_state=np.stack([s[1] for s in small]),
             pdm_masked_progress=np.array([s[2] for s in small], dtype=np.float64),
             obj_off=obj_off, poly_off=poly_off, cl_off=cl_off, red_off=red_off, hist_off=hist_off,
             scores_off=scores_off)
    n_red_poly = int((np.array([t[0] for t in ptokens]) == RED_LIGHT_CODE).sum())
    info = {"kind": "score_cache", "navsim_version": "v2", "src": os.path.abspath(args.src), "samples": len(tokens),
            "polygons": len(ptokens), "red_light_polygons": n_red_poly, "samples_with_red_lights":
            int((np.diff(red_off) > 0).sum()), "history_lengths": sorted(set(int(x) for x in np.diff(hist_off))),
            "max_box_reconstruction_error_m": max_err, "seconds": round(time.time() - t0)}
    with open(os.path.join(args.dst, "packed.json"), "w") as f:
        json.dump(info, f, indent=2)
    total = sum(os.path.getsize(os.path.join(args.dst, f)) for f in os.listdir(args.dst))
    print(f"{len(tokens)} samples, {len(ptokens)} polygons ({n_red_poly} red-light lanes, "
          f"{len(np.load(os.path.join(args.dst, 'polygon_vertices.npy'), mmap_mode='r'))} vertices), "
          f"{obj_off[-1]} objects (box reconstruction error <= {max_err:.1e} m), {cl_off[-1]} centerline points, "
          f"{info['samples_with_red_lights']} samples with red lights, history lengths {info['history_lengths']}; "
          f"{total / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
