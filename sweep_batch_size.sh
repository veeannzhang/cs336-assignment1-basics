for batch_size in 1 8 32 64 128 256 512 1024; do
    echo "=================================="
    echo "Starting run with batch size=$batch_size"
    echo "=================================="
    max_iters=$(awk -v batch_size="$batch_size" 'BEGIN {printf "%d", 1280000/batch_size}')
    warmup_iters=$(awk -v max_iters="$max_iters" 'BEGIN {printf "%d", 0.05 * max_iters < 1 ? 1 : 0.05 * max_iters}')
    log_interval=$(awk -v max_iters="$max_iters" 'BEGIN {printf "%d", 0.01 * max_iters < 1 ? 1 : 0.01 * max_iters}')
    eval_interval=$(awk -v max_iters="$max_iters" 'BEGIN {printf "%d", 0.05 * max_iters < 1 ? 1 : 0.05 * max_iters}')

    python -m cs336_basics.train \
        --vocab_size 10000 \
        --context_length 256 \
        --d_model 512 \
        --d_ff 1344 \
        --num_heads 16 \
        --num_layers 4 \
        --batch_size "$batch_size" \
        --max_iters "$max_iters" \
        --device cuda \
        --train_path /workspace/data/tiny_train_uint16.npy \
        --val_path /workspace/data/tiny_valid_uint16.npy \
        --warmup_iters "$warmup_iters" \
        --cosine_cycle_iters "$max_iters" \
        --min_lr 3e-4\
        --log_interval "$log_interval" \
        --eval_interval "$eval_interval" \
        --eval_iters 20 \
        --save_interval "$max_iters" \
        --run_name  "batch_size_${batch_size}"\
        --lr 3e-3\
        --checkpoint_dir "checkpoints/batch_size_${batch_size}" \
        --seed 42
done