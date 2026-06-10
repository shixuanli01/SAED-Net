#!/bin/bash
#SBATCH --job-name="SAEDFormer_weather"
#SBATCH --output="logs/SAEDFormer/slurm.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=100G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1  # could be 1 for py-torch
#SBATCH --cpus-per-task=16   # spread out to use 1 core per numa, set to 64 if tasks is 1
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest   # select a cpu close to gpu on pci bus topology
#SBATCH --account=bdem-delta-gpu
#SBATCH --no-requeue
#SBATCH -t 24:00:00

export CUDA_VISIBLE_DEVICES=0,1

model=SAEDFormer
input_timesteps=3
output_timesteps=5
learning_rate=0.001
num_blocks=6

mkdir -p logs/$model

torchrun --nproc_per_node=2 train_saedformer.py \
    --num_workers 16 \
    --datasets weather \
    --eval_data weather \
    --target_data weather \
    --input_timesteps $input_timesteps \
    --output_timesteps $output_timesteps \
    --few_shot_ratio 0.1 \
    --config_path ./configs/weather.yml \
    --equal 1 \
    --checkpoints ./checkpoints/saed_weather/ \
    --model_id SAEDFormer_weather_b$num_blocks \
    --batch_size 4 \
    --learning_rate $learning_rate \
    --train_epochs 30 \
    --d_model 768 \
    --n_heads 4 \
    --d_ff 768 \
    --dropout 0.1 \
    --num_blocks $num_blocks \
    --num_scale_bands 8 \
    --scale_dim 32 \
    --itr 1 \
    --model $model \
    --tmax 20 \
    --cos 0
