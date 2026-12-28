import argparse
import torch
import numpy as np
import os
import wandb
import time
from pathlib import Path
from cs336_basics.data import data_loading
from cs336_basics.loss import cross_entropy
from cs336_basics.transformer import TransformerLM
from cs336_basics.optimizer import AdamW, lr_cosine_scheduler, gradient_clipping
from cs336_basics.checkpoint import load_checkpoint, save_checkpoint

def parse_args():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--train_path", type=str, required=True, help="Path to the training dataset")
    parser.add_argument("--val_path", type=str, required=True, help="Path to the validation dataset")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Model checkpoint path")
    parser.add_argument("--resume_from", type=str, default=None, help="The path to an existing checkpoint from which you want to resume training")
    parser.add_argument("--save_interval", type=int, default=1000, help="How frequently you save checkpoints")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Vocabulary size")
    parser.add_argument("--context_length", type=int, default=64, help="Number of tokens per training sequence")
    parser.add_argument("--d_model", type=int, default=128, help="Model dimension")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of transformer blocks")
    parser.add_argument("--d_ff", type=int, default=320, help="Hidden dimension of the SwiGLU feed-forward network")
    parser.add_argument("--theta", type=float, default=10000, help="Base frequency parameter for rotary positional embeddings")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--beta1", type=float, default=0.9, help="Exponential decay rate for the first moment estimate")
    parser.add_argument("--beta2", type=float, default=0.95, help="Exponential decay rate for the second moment estimate")
    parser.add_argument("--eps", type=float, default=1e-8, help="Numerical stability constant for AdamW")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--warmup_iters", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--cosine_cycle_iters", type=int, default=100, help="Iteration at which cosine decay reaches the minimum learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-4, help="Minimum learning rate in scheduler")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Maximum gradient norm")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--max_iters", type=int, default=100, help="Maximum number of iterations")
    parser.add_argument("--device", type=str, default="mps", help="Device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_interval", type=int, default=1, help="Logging interval")
    parser.add_argument("--eval_interval", type=int, default=20, help="Evaluation interval")
    parser.add_argument("--eval_iters", type=int, default=5, help="Evaluation iterations")
    parser.add_argument("--run_name", type=str, default=None, help="Wandb run name")
    parser.add_argument("--norm_type", type=str, default="pre", choices=["pre", "post", "none"], help="Specify RMSNorm type")
    parser.add_argument("--no_rope", action="store_true", help="Disable RoPE")
    parser.add_argument("--ffn_type", type=str, help="FFN type")
    parser.add_argument("--weight_tying", action="store_true", help="Weight tying boolean flag")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 mixed precision")
    parser.add_argument("--max_time", type=int, help="Maximum number of minutes for training")
    return parser.parse_args()

def evaluate(model, val_data, args):
    mode = model.training
    model.eval()
    with torch.no_grad():
        loss = 0
        for _ in range(args.eval_iters):
            first_tensor, second_tensor = data_loading(val_data, args.batch_size, args.context_length, args.device)
            predictions = model(first_tensor)
            loss += cross_entropy(predictions, second_tensor)
        mean_val_loss = loss/args.eval_iters
        model.train(mode)
    return mean_val_loss.item()

def train(args):
    seed = args.seed
    config_dict = vars(args)
    wandb.init(project="cs336-assignment-1", 
               config=config_dict,
               name=args.run_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    train_data = np.memmap(args.train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_path, dtype=np.uint16, mode="r")
    
    theta = None if args.no_rope else args.theta
    model = TransformerLM(args.d_model, args.num_heads, args.d_ff, args.vocab_size, args.context_length, args.num_layers, theta, args.norm_type, args.ffn_type, args.weight_tying)
    model.to(args.device)
    if args.compile:
        model.compile()
    optimizer = AdamW(model.parameters(), args.lr, (args.beta1, args.beta2), args.eps, args.weight_decay)

    if args.resume_from is not None:
        start_iter = load_checkpoint(args.resume_from, model, optimizer)
    else:
        start_iter = 0
        
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    start_time = time.perf_counter()
    for iteration in range(start_iter, args.max_iters):
        first_tensor, second_tensor = data_loading(train_data, args.batch_size, args.context_length, args.device)
        lr_t = lr_cosine_scheduler(iteration, args.lr, args.min_lr, args.warmup_iters, args.cosine_cycle_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr_t
        optimizer.zero_grad()
        
        if args.bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                predictions = model(first_tensor)
                loss = cross_entropy(predictions, second_tensor)
        else:
            predictions = model(first_tensor)
            loss = cross_entropy(predictions, second_tensor)
            
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()
        
        if args.max_time and time.perf_counter() - start_time >= args.max_time*60:
            break
        
        if (iteration + 1) % args.log_interval == 0:
            wandb.log({"train_loss": loss.item(),
                       "learning_rate": lr_t, 
                       "gradient_step": iteration+1,
                       "elapsed_time": time.perf_counter() - start_time})
            print(f"Training iteration: {iteration+1}")
            print(f"Training loss: {loss.item():.4f}")
            print(f"Learning rate: {lr_t:.6e}")
            
        if (iteration +1) % args.eval_interval == 0:
            val_loss = evaluate(model, val_data, args)
            wandb.log({"val_loss": val_loss,
                       "gradient_step": iteration+1,
                       "elapsed_time": time.perf_counter() - start_time})
            print(f"Validation loss: {val_loss:.4f}")

        if (iteration + 1) % args.save_interval == 0 or iteration + 1 == args.max_iters:
            filename = f"step_{iteration+1}.pt"
            checkpoint_path = os.path.join(args.checkpoint_dir, filename)
            save_checkpoint(model, optimizer, iteration+1, checkpoint_path)
    wandb.finish()
    
if __name__ == "__main__":
    args = parse_args()
    train(args)