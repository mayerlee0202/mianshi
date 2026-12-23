#!/usr/bin/env python3
"""E10 training entrypoint using frozen E9 hyperparameters and explicit data order.

E10-A uses the unmodified E9 field-loss math via E10ALoss.
E10-B uses E10BLoss (E9 field loss + plan compatibility wrapper).
Only training hyperparameters from E9 are reused; dataset_shuffle is disabled
so the audited seed-42 file permutation is the effective training order.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v5"))
sys.path.insert(0, str(ROOT / "v6/scripts"))
from e10_loss import E10ALoss, E10BLoss  # noqa: E402
from swift.loss import loss_map  # noqa: E402

loss_map["v10_e10_a"] = E10ALoss
loss_map["v10_e10_b"] = E10BLoss
from swift.pipelines import sft_main  # noqa: E402


def build_args(args):
    loss = {"a": "v10_e10_a", "b": "v10_e10_b"}[args.arm]
    dataset = args.dataset or str(ROOT / f"v6/data/e10_{args.arm}.jsonl")
    if args.phase == "smoke":
        epochs = args.epochs or 1
        max_steps = args.max_steps if args.max_steps is not None else 5
        save_steps = args.save_steps or 5
        save_limit = 1
    else:
        epochs = args.epochs or 2
        max_steps = args.max_steps if args.max_steps is not None else -1
        save_steps = args.save_steps or 54
        save_limit = 10
    argv = [
        "--model", str(ROOT / "qwen/Qwen3-VL-2B-Instruct"),
        "--dataset", dataset,
        "--split_dataset_ratio", "0",
        "--tuner_type", "lora",
        "--torch_dtype", "bfloat16",
        "--num_train_epochs", str(epochs),
        "--per_device_train_batch_size", "2",
        "--gradient_accumulation_steps", "8",
        "--learning_rate", "1e-4",
        "--optim", "adamw_torch",
        "--lr_scheduler_type", "cosine",
        "--warmup_ratio", "0.05",
        "--weight_decay", "0.01",
        "--max_grad_norm", "1.0",
        "--lora_rank", "16",
        "--lora_alpha", "32",
        "--lora_dropout", "0.05",
        "--target_modules", "all-linear",
        "--freeze_vit", "true",
        "--freeze_aligner", "true",
        "--gradient_checkpointing", "true",
        "--vit_gradient_checkpointing", "false",
        "--max_length", "4096",
        "--packing", "false",
        "--attn_impl", "sdpa",
        "--seed", str(args.seed),
        "--data_seed", str(args.data_seed),
        "--logging_steps", "1",
        "--save_strategy", "steps",
        "--save_steps", str(save_steps),
        "--save_total_limit", str(save_limit),
        "--dataset_shuffle", "false",
        "--train_dataloader_shuffle", "false",
        "--dataset_num_proc", "1",
        "--dataloader_num_workers", "0",
        "--report_to", "none",
        "--loss_type", loss,
        "--output_dir", args.output_dir,
        "--add_version", "false",
    ]
    if max_steps and max_steps > 0:
        argv += ["--max_steps", str(max_steps)]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["a", "b"])
    ap.add_argument("--phase", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--dataset")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--save-steps", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=42)
    args = ap.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("E10_LOSS_LOG", str(Path(args.output_dir) / "loss_stats.jsonl"))
    argv = build_args(args)
    print("V6_E10_TRAINER arm=%s phase=%s loss_type=%s dataset_shuffle=false train_dataloader_shuffle=false" % (args.arm, args.phase, argv[argv.index("--loss_type") + 1]), flush=True)
    sft_main(argv)


if __name__ == "__main__":
    main()
