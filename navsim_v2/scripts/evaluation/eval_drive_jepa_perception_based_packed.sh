#!/bin/bash
# Evaluation from the packed navtest feature cache and the packed v2 metric cache: no navsim logs or sensor blobs.
# Needs $NAVSIM_EXP_ROOT/navtest_drive_jepa_vit_packed and $NAVSIM_EXP_ROOT/navtest_metric_cache_v2_packed
# (https://huggingface.co/datasets/LinhanWang/Drive-JEPA-packed).

export NAVSIM_DEVKIT_ROOT=$(pwd)

CHECKPOINT="${CHECKPOINT:-${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl_v2.ckpt}"
# Or you can use the ckpt trained by yourself (pass agent.config.proposal_num etc. as in training).

python -u $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_sequential.py \
train_test_split=navtest \
agent=drive_jepa_perception_based_agent \
agent.config.latent=False \
agent.checkpoint_path="'$CHECKPOINT'" \
++feature_cache_path=$NAVSIM_EXP_ROOT/navtest_drive_jepa_vit_packed \
metric_cache_path=$NAVSIM_EXP_ROOT/navtest_metric_cache_v2_packed \
worker=single_machine_thread_pool \
worker.max_workers=16 \
worker.use_process_pool=true \
experiment_name=eval_drive_jepa_perception_based_agent_v2_packed \
"$@"
