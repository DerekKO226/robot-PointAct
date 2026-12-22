# Train PointAct (classification head, Concerto PTv3) on the point-policy-bench mug_rack keypose dataset.
#
#   bash experiments/14_mug_rack/train_pointact_clf_concerto.sh \
#       --train_dataset=<LeRobot dataset dir> --checkpoint_output=<output dir> \
#       [--enable_wandb --wandb-project=<project_name>] [other scripts/train.py args]
#
# --train_dataset is the dataset dir written by point-policy-bench's scripts/make_dataset.py
# (it holds meta/, data/, points_frontview/). Normalisation stats are computed into it on the first run.
# Other arguments go to scripts/train.py unchanged (e.g. --max-steps 20 for a smoke test).
# Re-running with the same --checkpoint_output resumes from its last checkpoint.
set -euo pipefail
ulimit -u 2048
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=$(pwd):${PYTHONPATH:-}

PER_DEVICE_BATCH_SIZE=32
epoch=300
lr=5e-5
mlr=5e-5
vlr=2e-5
chunk_size=1
PRETRAINED=${PRETRAINED:-$HOME/data/ko/point-policy-bench/pretrained}   # Qwen2.5-VL-3B-Instruct/, Pointcept-Concerto/

train_dataset=
checkpoint_output=
train_args=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --train_dataset=*) train_dataset=${1#*=} ;;
        --train_dataset) train_dataset=$2; shift ;;
        --checkpoint_output=*) checkpoint_output=${1#*=} ;;
        --checkpoint_output) checkpoint_output=$2; shift ;;
        *) train_args+=("$1") ;;
    esac
    shift
done
[[ -n $train_dataset && -n $checkpoint_output ]] || { echo "need --train_dataset=<dir> and --checkpoint_output=<dir>" >&2; exit 2; }
train_dataset=$(realpath "$train_dataset")
[[ -f $train_dataset/meta/info.json ]] || { echo "$train_dataset is not a LeRobot dataset (no meta/info.json)" >&2; exit 1; }
mkdir -p "$checkpoint_output"
checkpoint_output=$(realpath "$checkpoint_output")
root=$(dirname "$train_dataset")
repo_id=$(basename "$train_dataset")

stats=$train_dataset/robot_state_action_stats/euler_points_frontview.json
if [[ ! -f $stats ]]; then
    python data_prep/prepare_robot_state_action_stats.py --dataset_dirs "$train_dataset" --output_file "$stats" \
        --point_cloud_dir points_frontview --state_xyz_slice 0 3 --action_xyz_slice 0 3 \
        --state_rotation_slice 3 7 --action_rotation_slice 3 7 --rotation_type quat --target_rotation_type euler
fi
# The classification head bins absolute positions around the point coordinates and uses the gripper value as a
# 0/1 BCE target, so actions must stay unnormalised. As RLBench's euler_points_frontview_clf.json: identical
# stats with action_mean = 0 and action_std = 1 (states are still normalised).
clf_stats=${stats%.json}_clf.json
if [[ ! -f $clf_stats ]]; then
    python - "$stats" "$clf_stats" <<'EOF'
import json, sys
stats = json.load(open(sys.argv[1]))
stats["action_mean"] = [0] * len(stats["action_mean"])
stats["action_std"] = [1] * len(stats["action_std"])
json.dump(stats, open(sys.argv[2], "w"), indent=2)
EOF
fi
dataset=$checkpoint_output/data_config.yaml
sed -e "s|@ROOT@|$root|g" -e "s|@REPO_ID@|$repo_id|g" \
    experiments/14_mug_rack/data_configs/data-mug_rack-keypose-point.yaml > "$dataset"

TF32_SUPPORT="False"
if [ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | cut -d. -f1)" -ge 8 ]; then
    TF32_SUPPORT="True"
fi
run_name=$(basename "$checkpoint_output")

accelerate launch --num_processes 1 --num_machines 1 scripts/train.py \
    --model_class VLAEncDec3DWithActionClassificationModel \
    --output_dir "$checkpoint_output" \
    --vlm-name-or-path "$PRETRAINED/Qwen2.5-VL-3B-Instruct" \
    --data-path "$dataset" \
    --chunk-size ${chunk_size} \
    --dataloader-num-workers 4 \
    --freeze-vision-tower True \
    --freeze-llm True \
    --freeze-merger True \
    --bf16 True \
    --tf32 ${TF32_SUPPORT} \
    --fp16 False \
    --num-train-epochs ${epoch} \
    --per-device-train-batch-size ${PER_DEVICE_BATCH_SIZE} \
    --learning-rate ${lr} \
    --merger-lr ${mlr} \
    --vision-lr ${vlr} \
    --weight-decay 0.001 \
    --warmup-steps 0.03 \
    --lr-scheduler-type cosine \
    --gradient-checkpointing True \
    --save-strategy steps \
    --logging-steps 10 \
    --save-steps 2000 \
    --save-total-limit 5 \
    --run-name "$run_name" \
    --attn-implementation flash_attention_2 \
    --log_level info \
    --report-to tensorboard \
    --color_aug True \
    --max_grad_norm 3 \
    --use_robot_state True \
    --ctx_embed_size 512 \
    --ptv3_backend concerto \
    --ptv3_patch_size 1024 \
    --ptv3_enc_mode True \
    --ptv3_enc_channels 64 128 256 512 768 \
    --ptv3_enc_depths 3 3 3 12 3 \
    --ptv3_enc_num_head 4 8 16 32 48 \
    --ptv3_input_channels 6 \
    --ptv3_clf_head_pos_bins 100 \
    --action_head_pos_center moe \
    --ptv3_apply_point_ca False \
    --ptv3_init_ckpt_file "$PRETRAINED/Pointcept-Concerto/concerto_large.pth" \
    "${train_args[@]}" 2>&1 | tee -a "$checkpoint_output/train.log"
