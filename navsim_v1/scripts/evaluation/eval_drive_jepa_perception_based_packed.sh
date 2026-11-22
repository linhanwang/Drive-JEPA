#!/bin/bash
# Faster evaluation: batched inference from the packed navtest feature cache, then PDM scoring in a process pool.
# Needs $NAVSIM_EXP_ROOT/navtest_drive_jepa_vit_packed and $NAVSIM_EXP_ROOT/navtest_metric_cache_v1_packed
# (https://huggingface.co/datasets/LinhanWang/Drive-JEPA-packed); no navsim logs or sensor blobs.

export NAVSIM_DEVKIT_ROOT=$(pwd)
# use navsim_v1 code even if navsim_v2 is pip-installed in the env
export PYTHONPATH=$NAVSIM_DEVKIT_ROOT:$PYTHONPATH

CHECKPOINT="${CHECKPOINT:-${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl.ckpt}"
# Or you can use the ckpt trained by yourself (pass agent.config.proposal_num etc. as in training).

python -u $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_batched.py \
train_test_split=navtest \
agent=drive_jepa_perception_based_agent \
agent.config.latent=False \
agent.checkpoint_path="'$CHECKPOINT'" \
cache_path=$NAVSIM_EXP_ROOT/navtest_drive_jepa_vit_packed \
metric_cache_path=$NAVSIM_EXP_ROOT/navtest_metric_cache_v1_packed \
worker=single_machine_thread_pool \
worker.max_workers=16 \
worker.use_process_pool=true \
experiment_name=eval_drive_jepa_perception_based_agent_packed \
"$@"
