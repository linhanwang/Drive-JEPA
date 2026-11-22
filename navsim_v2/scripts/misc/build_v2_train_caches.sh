#!/bin/bash
# The three navtrain caches of NAVSIM v2 training with the GPU scorer, from the raw logs:
#   1. train_metric_cache_v2        per-sample lzma pickles (run_train_metric_caching.py; 16 workers, CPU only)
#   2. train_metric_cache_v2_packed the same pickles in shards + the anchor score index (CPU path of the agent, parity checks)
#   3. train_metric_cache_v2_gpu    the numeric cache the GPU scorer reads (agent.config.gpu_score=true, NAVSIM_SCORE_CACHE)
# Run from navsim_v2 with the conda env; NAVSIM_EXP_ROOT / OPENSCENE_DATA_ROOT / NUPLAN_MAPS_ROOT set.
#   bash scripts/misc/build_v2_train_caches.sh [metric|pack|gpu|all]  (default all; a finished stage is skipped)
set -e
cd "$(dirname "$0")/../.."
export NAVSIM_DEVKIT_ROOT=$(pwd) PYTHONPATH=$(pwd)
PY=${PY:-python}
STAGE=${1:-all}
MC=$NAVSIM_EXP_ROOT/train_metric_cache_v2
if [[ $STAGE == all || $STAGE == metric ]] && [ ! -f $MC/metadata/train_metric_cache_v2_metadata_node_0.csv ]; then
  $PY -u navsim/planning/script/run_train_metric_caching.py train_test_split=navtrain worker=single_machine_thread_pool \
      worker.max_workers=${WORKERS:-16} worker.use_process_pool=true metric_cache_path=$MC
fi
if [[ $STAGE == all || $STAGE == pack ]] && [ ! -f ${MC}_packed/packed.json ]; then
  $PY scripts/misc/pack_metric_cache.py --navsim-version v2 --src $MC \
      --scores $NAVSIM_EXP_ROOT/Drive-JEPA-cache/anchors_scores_index_v2 --dst ${MC}_packed
fi
if [[ $STAGE == all || $STAGE == gpu ]] && [ ! -f ${MC}_gpu/packed.json ]; then
  $PY scripts/misc/build_score_cache.py --src ${MC}_packed --dst ${MC}_gpu --workers ${WORKERS:-12}
fi
