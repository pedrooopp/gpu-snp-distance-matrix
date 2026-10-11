#!/bin/bash
# Example Slurm job (the original course cluster used one RTX 2080 Ti per job).
# Adjust partition / qos / gres to your own cluster, then:  sbatch scripts/slurm_example.sh
#SBATCH --job-name=snp-dist
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:1

cd "$SLURM_SUBMIT_DIR"
scripts/run.sh tensor_cores 8192 8192 4 1 0
