#!/usr/bin/env bash
set -e

# No norm
rv run python -m cs336_basics.train \
    --vocab_size 10000 \
    --context_length 256 \
    --d_model 512 \
    --d_ff 1344 \
    --num_heads 16 \
    --num_layers 4 \
    --batch_size 64 \
    --max_iters 20000 \
    --device cuda \
    --train_path data/tiny_train_uint16.npy \
    --val_path data/tiny_valid_uint16.npy \
    --warmup_iters 1000 \
    --cosine_cycle_iters 20000 \
    --min_lr 3e-4 \
    --log_interval 20 \
    --eval_interval 500 \
    --eval_iters 20 \
    --save_interval 5000 \
    --run_name "no_norm_lr_3e-3" \
    --lr 3e-3 \
    --checkpoint_dir "checkpoints/no_norm_lr_3e-3" \
    --norm_type none \
    --ffn_type swiglu \
    --seed 42


# Post-norm
uv run python -m cs336_basics.train \
    --vocab_size 10000 \
    --context_length 256 \
    --d_model 512 \
    --d_ff 1344 \
    --num_heads 16 \
    --num_layers 4 \
    --batch_size 64 \
    --max_iters 20000 \
    --device cuda \
    --train_path data/tiny_train_uint16.npy \
    --val_path data/tiny_valid_uint16.npy \
    --warmup_iters 1000 \
    --cosine_cycle_iters 20000 \
    --min_lr 3e-4 \
    --log_interval 20 \
    --eval_interval 500 \
    --eval_iters 20 \
    --save_interval 5000 \
    --run_name "post_norm_lr_3e-3" \
    --lr 3e-3 \
    --checkpoint_dir "checkpoints/post_norm_lr_3e-3" \
    --norm_type post \
    --ffn_type swiglu \
    --seed 42

# No RoPE
```bash
uv run python -m cs336_basics.train \
    --vocab_size 10000 \
    --context_length 256 \
    --d_model 512 \
    --d_ff 1344 \
    --num_heads 16 \
    --num_layers 4 \
    --batch_size 64 \
    --max_iters 20000 \
    --device cuda \
    --train_path data/tiny_train_uint16.npy \
    --val_path data/tiny_valid_uint16.npy \
    --warmup_iters 1000 \
    --cosine_cycle_iters 20000 \
    --min_lr 3e-4 \
    --log_interval 20 \
    --eval_interval 500 \
    --eval_iters 20 \
    --save_interval 5000 \
    --run_name "no_rope_lr_3e-3" \
    --lr 3e-3 \
    --checkpoint_dir "checkpoints/no_rope_lr_3e-3" \
    --norm_type pre \
    --ffn_type swiglu \
    --no_rope \
    --seed 42
```

# SiLU
uv run python -m cs336_basics.train \
    --vocab_size 10000 \
    --context_length 256 \
    --d_model 512 \
    --d_ff 2016 \
    --num_heads 16 \
    --num_layers 4 \
    --batch_size 64 \
    --max_iters 20000 \
    --device cuda \
    --train_path data/tiny_train_uint16.npy \
    --val_path data/tiny_valid_uint16.npy \
    --warmup_iters 1000 \
    --cosine_cycle_iters 20000 \
    --min_lr 3e-4 \
    --log_interval 20 \
    --eval_interval 500 \
    --eval_iters 20 \
    --save_interval 5000 \
    --run_name "silu_lr_3e-3" \
    --lr 3e-3 \
    --checkpoint_dir "checkpoints/silu_lr_3e-3" \
    --norm_type pre \
    --ffn_type silu \
    --seed 42
