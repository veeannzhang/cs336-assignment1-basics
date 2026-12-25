for lr in 3e-3 1e-2 3e-2 3e-4; do
    echo "=================================="
    echo "Starting run with lr=$lr"
    echo "=================================="
    min_lr=$(awk -v lr="$lr" 'BEGIN {printf "%.6g", 0.1 * lr}')
    python -m cs336_basics.train \
        --vocab_size 10000 \
        --context_length 256 \
        --d_model 512 \
        --d_ff 1344 \
        --num_heads 16 \
        --num_layers 4 \
        --batch_size 64 \
        --max_iters 20000 \
        --device cuda \
        --train_path /workspace/data/tiny_train_uint16.npy \
        --val_path /workspace/data/tiny_valid_uint16.npy \
        --warmup_iters 1000 \
        --cosine_cycle_iters 20000 \
        --min_lr "$min_lr" \
        --log_interval 20 \
        --eval_interval 500 \
        --eval_iters 20 \
        --save_interval 5000 \
        --run_name  "lr_${lr}"\
        --lr "$lr" \
        --checkpoint_dir "checkpoints/lr_${lr}" \
        --seed 42
done