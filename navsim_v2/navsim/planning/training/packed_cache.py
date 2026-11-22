"""
Packed feature/target cache: a few large shard files plus one index instead of one directory (and one gzip pickle
per builder) per sample. Written by run_dataset_caching.py (cache_format=packed) from a
<cache>/<log>/<token>/<builder>.gz cache; read by PackedCacheDataset, a drop-in for CacheOnlyDataset.

Layout of <root>/:
    index.npz       per sample: log, token, shard/offset/length of its frame; every small field as a column;
                    "fields" (json): [builder file, key, kind, store, dtype, shape, encoding, codec] per field
    data_XXX.bin    concatenated frames, one per sample: uint32 segment count, uint32 segment lengths, segments.
                    Large fields in field order; codec "webp" = one lossless WebP per 3-channel uint8 image,
                    "zstd" = the field's raw bytes zstd-compressed
    packed.json     packing info

Field kinds are "tensor" / "ndarray" / "str" (rebuilt as the same Python type and dtype). Encoding "u8_div255" stores
a float32 tensor whose values are all k/255 (torchvision ToTensor output) as uint8; it is rebuilt with the same
.float().div(255) and is bit-identical. With PackedCacheDataset(u8_images=True) such fields stay uint8 and the model
does the division on the GPU (a quarter of the bytes through the loader). Same values only with a device tensor
divisor: CUDA division by a Python scalar multiplies by the reciprocal (1 ulp off for half of the values).

The packed NAVSIM training metric cache (PackedMetricCache, scripts/misc/pack_metric_cache.py) is at the end of this file.
"""

import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import zstandard

INDEX_NAME = "index.npz"
SHARD_NAME = "data_{:03d}.bin"
SMALL_FIELD_BYTES = 4096  # fields up to this size go into index.npz columns, larger ones into the shards

# builder file names of older caches with the same fields as the Drive-JEPA builders
BUILDER_ALIASES = {"pad_feature": "drive_jepa_feature", "pad_target": "drive_jepa_target"}


def decode_u8_div255(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u8).to(dtype=torch.float32).div(255)


def encode_webp(img_chw: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".webp", np.ascontiguousarray(img_chw.transpose(1, 2, 0)), [cv2.IMWRITE_WEBP_QUALITY, 101])
    assert ok
    return buf.tobytes()


def decode_webp(data) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED).transpose(2, 0, 1)


def join_segments(segments: List[bytes]) -> bytes:
    header = np.array([len(segments)] + [len(x) for x in segments], dtype=np.uint32).tobytes()
    return header + b"".join(segments)


def split_segments(frame: bytes) -> List[memoryview]:
    n = int(np.frombuffer(frame, dtype=np.uint32, count=1)[0])
    lengths = np.frombuffer(frame, dtype=np.uint32, count=n, offset=4)
    view, pos, out = memoryview(frame), 4 * (n + 1), []
    for length in lengths:
        out.append(view[pos:pos + int(length)])
        pos += int(length)
    assert pos == len(frame)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Writing: a sample is [(builder file, key, value)] in a fixed order (builders in order, each dict's keys in order)


def kind_of(value) -> str:
    if isinstance(value, torch.Tensor):
        return "tensor"
    if isinstance(value, np.ndarray):
        return "ndarray"
    assert isinstance(value, str), type(value)
    return "str"


def _to_numpy(value):
    return value.numpy() if isinstance(value, torch.Tensor) else value


def is_u8_div255(value) -> bool:
    """float32 tensor whose values are exactly ToTensor's k/255, so uint8 storage is lossless."""
    if not (isinstance(value, torch.Tensor) and value.dtype == torch.float32):
        return False
    u8 = torch.round(value * 255).clamp(0, 255).to(torch.uint8)
    return torch.equal(decode_u8_div255(u8.numpy()), value)


def make_fields(sample, allow_u8: bool = True, allow_webp: bool = True) -> List[list]:
    """Field schema [file, key, kind, store, dtype, shape, encoding, codec] of the cache, from its first sample."""
    fields = []
    for file, key, value in sample:
        kind = kind_of(value)
        if kind == "str":
            fields.append([file, key, kind, "index", "<U0", [], "raw", ""])
            continue
        arr = _to_numpy(value)
        if arr.nbytes <= SMALL_FIELD_BYTES:
            fields.append([file, key, kind, "index", arr.dtype.str, list(arr.shape), "raw", ""])
            continue
        encoding = "u8_div255" if allow_u8 and is_u8_div255(value) else "raw"
        is_image = (encoding == "u8_div255" or arr.dtype == np.uint8) and arr.ndim >= 3 and arr.shape[-3] == 3
        codec = "webp" if allow_webp and is_image else "zstd"
        fields.append([file, key, kind, "data", arr.dtype.str, list(arr.shape), encoding, codec])
    return fields


class SampleEncoder:
    """sample -> (frame of its large fields, [its small field values]); checks the sample matches the schema."""

    def __init__(self, fields: List[list], zstd_level: int = 3):
        self.fields = fields
        self._cctx = zstandard.ZstdCompressor(level=zstd_level)

    def __call__(self, sample, name: str = "") -> Tuple[bytes, list]:
        fields = self.fields
        assert [(f, k) for f, k, _ in sample] == [(f[0], f[1]) for f in fields], f"{name}: keys differ"
        segments, small = [], []
        for (file, key, value), (_, _, kind, store, dtype, shape, encoding, codec) in zip(sample, fields):
            assert kind_of(value) == kind, f"{name}: {key} kind"
            if kind == "str":
                small.append(value)
                continue
            arr = _to_numpy(value)
            assert arr.dtype.str == dtype and list(arr.shape) == shape, f"{name}: {key} {arr.dtype} {arr.shape}"
            if store == "index":
                small.append(arr)
                continue
            if encoding == "u8_div255":
                assert is_u8_div255(value), f"{name}: {key} is not k/255 (store it raw)"
                arr = torch.round(value * 255).to(torch.uint8).numpy()
            if codec == "webp":
                for img in arr.reshape(-1, *arr.shape[-3:]):
                    data = encode_webp(img)
                    assert np.array_equal(decode_webp(data), img), f"{name}: {key} webp not lossless"
                    segments.append(data)
            else:
                segments.append(self._cctx.compress(np.ascontiguousarray(arr).tobytes()))
        return join_segments(segments), small


def write_index(dst, fields, logs, tokens, shards, offsets, lengths, small_rows) -> None:
    """index.npz of a packed cache; small_rows[i] = the small field values of row i, in field order."""
    index_fields = [f for f in fields if f[3] == "index"]
    arrays = {}
    for j, f in enumerate(index_fields):
        col = [row[j] for row in small_rows]
        arr = np.array(col) if f[2] == "str" else np.stack(col)
        assert arr.dtype != object, f[1]
        arrays[f"f_{f[1]}"] = arr
    np.savez(
        os.path.join(dst, INDEX_NAME),
        logs=np.array(logs),
        tokens=np.array(tokens),
        shard=np.array(shards, dtype=np.int32),
        offset=np.array(offsets, dtype=np.int64),
        length=np.array(lengths, dtype=np.int64),
        fields=np.array(json.dumps(fields)),
        **arrays,
    )


class PackedCacheDataset(torch.utils.data.Dataset):
    """Drop-in replacement for CacheOnlyDataset on a packed cache."""

    def __init__(
        self,
        cache_path: str,
        feature_builders: List,
        target_builders: List,
        log_names: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        u8_images: bool = False,
    ):
        """
        :param cache_path: packed cache root
        :param feature_builders: builders whose cached dicts go into features (only get_unique_name() is used)
        :param target_builders: builders whose cached dicts go into targets
        :param log_names: logs to use, defaults to all
        :param transform: optional fn(features, targets) -> (features, targets) applied after loading
        :param u8_images: return u8_div255 fields as the stored uint8 tensors (the model divides on the GPU)
        """
        super().__init__()
        self._dir = Path(cache_path)
        self._transform = transform
        self._u8_images = u8_images
        feature_files = {b.get_unique_name() for b in feature_builders}
        target_files = {b.get_unique_name() for b in target_builders}

        index = np.load(self._dir / INDEX_NAME, allow_pickle=False)
        rows = np.arange(len(index["tokens"]))
        if log_names is not None:
            rows = rows[np.isin(index["logs"], list(log_names))]
        self._shard, self._offset, self._length = index["shard"][rows], index["offset"][rows], index["length"][rows]
        self.tokens = [str(t) for t in index["tokens"][rows]]
        self.logs = [str(l) for l in index["logs"][rows]]

        self._fields = []  # (dict name, key, kind, store, dtype, shape, encoding, codec); shard fields in frame order
        self._columns = {}
        for file, key, kind, store, dtype, shape, encoding, codec in json.loads(str(index["fields"])):
            file = BUILDER_ALIASES.get(file, file)
            if file in feature_files:
                dict_name = "features"
            elif file in target_files:
                dict_name = "targets"
            else:
                dict_name = None  # still listed: a skipped shard field's segments must be consumed
            self._fields.append((dict_name, key, kind, store, np.dtype(dtype), tuple(shape), encoding, codec))
            if store == "index" and dict_name is not None:
                self._columns[key] = index[f"f_{key}"][rows]

        self._pid = None  # shard files and the decompressor are opened lazily in each DataLoader worker

    def __len__(self) -> int:
        return len(self.tokens)

    def _read_segments(self, idx: int) -> List[memoryview]:
        if self._pid != os.getpid():  # once per process, i.e. in each DataLoader worker
            self._fds, self._dctx, self._pid = {}, zstandard.ZstdDecompressor(), os.getpid()
            # OpenCV's pthreads pool defaults to one thread per logical CPU in every worker; with N workers the
            # N x cores threads contend. Sequential cv2 in the workers.
            cv2.setNumThreads(1)
        shard = int(self._shard[idx])
        if shard not in self._fds:
            self._fds[shard] = os.open(self._dir / SHARD_NAME.format(shard), os.O_RDONLY)
        frame = os.pread(self._fds[shard], int(self._length[idx]), int(self._offset[idx]))
        return split_segments(frame)

    def _decode(self, segments, kind, dtype, shape, encoding, codec):
        """Value of a field stored in the shards, consuming its segments."""
        stored_dtype = np.dtype(np.uint8) if encoding == "u8_div255" else dtype
        if codec == "webp":
            n_images = int(np.prod(shape[:-3]))
            value = np.stack([decode_webp(next(segments)) for _ in range(n_images)]).reshape(shape)
        else:
            value = np.frombuffer(self._dctx.decompress(next(segments)), dtype=stored_dtype).reshape(shape)
            value = value.copy()  # writable, owned memory
        if encoding == "u8_div255":
            return torch.from_numpy(np.ascontiguousarray(value)) if self._u8_images else decode_u8_div255(value)
        return torch.from_numpy(value) if kind == "tensor" else value

    def __getitem__(self, idx: int) -> Tuple[Dict, Dict]:
        out = {"features": {}, "targets": {}}
        segments = None
        for dict_name, key, kind, store, dtype, shape, encoding, codec in self._fields:
            if store == "index":
                if dict_name is None:
                    continue
                value = self._columns[key][idx]
                if kind == "str":
                    value = str(value)
                else:
                    value = value.copy()
                    if kind == "tensor":
                        value = torch.from_numpy(value)
            else:
                if segments is None:
                    segments = iter(self._read_segments(idx))
                if dict_name is None:
                    n = int(np.prod(shape[:-3])) if codec == "webp" else 1
                    for _ in range(n):
                        next(segments)
                    continue
                value = self._decode(segments, kind, dtype, shape, encoding, codec)
            out[dict_name][key] = value
        features, targets = out["features"], out["targets"]
        if self._transform is not None:
            features, targets = self._transform(features, targets)
        return features, targets


# ---------------------------------------------------------------------------------------------------------------
# Packed NAVSIM training metric cache (scripts/misc/pack_metric_cache.py)
#
# Layout of <root>/:
#     index.npz           per sample: log, token, shard/offset/length of its metric_cache.pkl (the lzma file, verbatim)
#     data_XXX.bin        concatenated metric_cache.pkl files
#     scores_offsets.npy  (optional) anchor score index of row i is scores_values[scores_offsets[i]:scores_offsets[i+1]]
#     scores_values.npy
#     packed.json         packing info, incl. navsim_version (v1/v2) of the metric cache and the anchor score scorer
#
# Training code refers to a sample by a path (per-sample cache) or a PackedMetricRef (packed cache); both go through
# load_metric_cache / load_metric_scores_index, so the score workers get a small picklable value either way.


def metric_cache_root(default: str) -> str:
    """Training metric cache used by the agents: per-sample directory or packed root (NAVSIM_METRIC_CACHE)."""
    return os.getenv("NAVSIM_METRIC_CACHE", default)


class PackedMetricRef(tuple):
    """(root, token) of a sample in a packed metric cache."""

    def __new__(cls, root: str, token: str):
        return super().__new__(cls, (root, token))

    def __getnewargs__(self):  # pickle (score worker processes): tuple's would pass ((root, token),) to __new__
        return tuple(self)


class PackedMetricCache:
    def __init__(self, root: str):
        self.root = str(root)
        index = np.load(os.path.join(self.root, INDEX_NAME), allow_pickle=False)
        self.tokens = [str(t) for t in index["tokens"]]
        self.logs = [str(l) for l in index["logs"]]
        self._row = {t: i for i, t in enumerate(self.tokens)}
        assert len(self._row) == len(self.tokens), "duplicate tokens"
        self._shard, self._offset, self._length = index["shard"], index["offset"], index["length"]
        has_scores = os.path.isfile(os.path.join(self.root, "scores_offsets.npy"))
        self._scores_offsets = np.load(os.path.join(self.root, "scores_offsets.npy")) if has_scores else None
        self._scores_values = np.load(os.path.join(self.root, "scores_values.npy"), mmap_mode="r") if has_scores else None
        self._fds, self._pid = {}, os.getpid()
        with open(os.path.join(self.root, "packed.json")) as f:
            self.info = json.load(f)

    def refs(self) -> Dict[str, PackedMetricRef]:
        """token -> ref, the packed counterpart of MetricCacheLoader.metric_cache_paths"""
        return {t: PackedMetricRef(self.root, t) for t in self.tokens}

    def read_bytes(self, token: str) -> bytes:
        """The sample's metric_cache.pkl file content (lzma-compressed pickle)."""
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        i = self._row[token]
        shard = int(self._shard[i])
        if shard not in self._fds:
            self._fds[shard] = os.open(os.path.join(self.root, SHARD_NAME.format(shard)), os.O_RDONLY)
        return os.pread(self._fds[shard], int(self._length[i]), int(self._offset[i]))

    def scores_index(self, token: str) -> np.ndarray:
        assert self._scores_offsets is not None, f"{self.root} has no anchor score index"
        i = self._row[token]
        return np.array(self._scores_values[self._scores_offsets[i]:self._scores_offsets[i + 1]])


_packed_metric_caches = {}


def _packed_metric_cache(root: str) -> PackedMetricCache:
    if root not in _packed_metric_caches:
        _packed_metric_caches[root] = PackedMetricCache(root)
    return _packed_metric_caches[root]


def is_packed_cache(root) -> bool:
    return os.path.isfile(os.path.join(str(root), INDEX_NAME))


def metric_cache_refs(root, navsim_version: str) -> Dict:
    """token -> path (per-sample cache) or PackedMetricRef (packed cache; must be packed for navsim_version)."""
    if is_packed_cache(root):
        cache = _packed_metric_cache(str(root))
        packed_version = cache.info.get("navsim_version")
        assert packed_version == navsim_version, f"{root} is a {packed_version} metric cache, need {navsim_version}"
        return cache.refs()
    from navsim.common.dataloader import MetricCacheLoader
    return MetricCacheLoader(Path(root)).metric_cache_paths


def load_metric_cache(ref):
    """MetricCache of a path or PackedMetricRef, same as lzma.open + pickle.load of the file."""
    import lzma
    import pickle
    if isinstance(ref, PackedMetricRef):
        return pickle.loads(lzma.decompress(_packed_metric_cache(ref[0]).read_bytes(ref[1])))
    with lzma.open(ref, "rb") as f:
        return pickle.load(f)


def load_metric_scores_index(ref, index_dir_name: str = "anchors_scores_index") -> np.ndarray:
    """Anchor score index of a sample. Per-sample cache <root>/<log>/<type>/<token>/metric_cache.pkl: the index is
    <root>/../<index_dir_name>/<log>/<type>/<token>/metric_cache.pkl.npy (the HF layout: train_metric_cache and
    anchors_scores_index side by side)."""
    if isinstance(ref, PackedMetricRef):
        return _packed_metric_cache(ref[0]).scores_index(ref[1])
    p = Path(ref)
    root = p.parents[3]
    return np.load(str(root.parent / index_dir_name / p.relative_to(root)) + ".npy")
