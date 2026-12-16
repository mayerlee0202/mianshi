#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import E8Loss, MixLoss  # noqa: E402
from field_loss import E9Loss  # noqa: E402
from swift.loss import loss_map  # noqa: E402

loss_map["v5_mix"] = MixLoss
loss_map["v5_e8"] = E8Loss
loss_map["v5_e9"] = E9Loss

from swift.pipelines import sft_main  # noqa: E402


def build_args(args):
    loss = {"mix": "v5_mix", "e8": "v5_e8", "e9": "v5_e9"}[args.mode]
    down = "mix_smoke" if args.phase == "smoke" else "mix"
    dataset = args.dataset or str(ROOT / f"v5/manifests/{down}.jsonl")
    epochs = args.epochs or (1 if args.phase == "smoke" else 2)
    save_steps = args.save_steps or (8 if args.phase == "smoke" else 54)
    save_limit = 2 if args.phase == "smoke" else 10
    max_steps = (args.max_steps if args.max_steps is not None else (8 if args.phase == "smoke" else -1))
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
        "--dataset_num_proc", "1",
        "--dataloader_num_workers", "0",
        "--report_to", "none",
        "--train_dataloader_shuffle", "false",
        "--loss_type", loss,
        "--output_dir", args.output_dir,
        "--add_version", "false",
    ]
    if max_steps and max_steps > 0:
        argv += ["--max_steps", str(max_steps)]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["mix", "e8", "e9"])
    ap.add_argument("--phase", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--dataset")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--save-steps", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=42)
    args = ap.parse_args()
    argv = build_args(args)
    print("V5_TRAINER Seq2SeqTrainer (swift 4.6.2); loss_type=", argv[argv.index("--loss_type") + 1])
    sft_main(argv)


if __name__ == "__main__":
    main()
