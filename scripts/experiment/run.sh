#!/bin/bash
#SBATCH --job-name=ssog_experiment
#SBATCH --output=logs/experiment/%x_%j.out
#SBATCH --error=logs/experiment/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#
# Run one experiment/ entry point (train or infer) on the allocated GPUs:
#
#   sbatch scripts/experiment/run.sh -m experiment.steering.train continuous_fixed_12
#   sbatch scripts/experiment/run.sh -m experiment.steering.infer
#
# ImageNet cells train on the GPUs of their config's setup.hardware.devices:
#   sbatch --gres=gpu:4 --ntasks-per-node=4 scripts/experiment/run.sh -m experiment.imagenet_accuracy.train ssog_continuous

source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/common.sh"
mkdir -p logs/experiment
check_gpu
run "$@"
