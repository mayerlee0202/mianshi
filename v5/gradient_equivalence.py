#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "v5"))
from segment_loss import E8Loss, MixLoss  # noqa: E402
from swift.loss import loss_map  # noqa: E402

loss_map["v5_mix"] = MixLoss
loss_map["v5_e8"] = E8Loss

from swift.pipelines.train.sft import SwiftSft  # noqa: E402


class CaptureSft(SwiftSft):
    def train(self, trainer):
        self.captured_trainer = trainer
        return None


def sha256_tensor(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def disable_dropout(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "attention_dropout"):
            module.attention_dropout = 0.0
        if hasattr(module, "hidden_dropout"):
            module.hidden_dropout = 0.0


def run_config(trainer, dataset, bs, ga, mode, initial_state):
    model = trainer.model
    for name, p in model.named_parameters():
        if name in initial_state:
            p.data.copy_(initial_state[name])
        p.grad = None
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=0, collate_fn=trainer.data_collator)
    batches = list(loader)
    trainer.current_gradient_accumulation_steps = len(batches)
    losses = []
    for batch in batches:
        loss = trainer.training_step(model, batch)
        losses.append(float(loss.detach().float().item()))
    grads = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            grads[name] = (p.grad.detach().double().cpu().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64).cpu())
    vec = torch.cat([grads[n].reshape(-1) for n in sorted(grads)])
    return {
        "batch_size": bs,
        "gradient_accumulation_steps": ga,
        "effective_batch": bs * ga,
        "actual_microbatches": len(batches),
        "actual_samples": len(dataset),
        "current_gradient_accumulation_steps": trainer.current_gradient_accumulation_steps,
        "accelerator_gradient_accumulation_steps": trainer.accelerator.gradient_accumulation_steps,
        "gradient_l2_norm": float(torch.linalg.vector_norm(vec).item()),
        "returned_loss_mean": sum(losses) / len(losses),
        "returned_loss_sum": sum(losses),
        "gradient_tensor": vec,
    }


TOLERANCE = {
    "bfloat16": {"norm_ratio_abs": 0.05, "cosine_min": 0.995, "relative_l2_max": 0.10},
    "float32": {"norm_ratio_abs": 0.001, "cosine_min": 0.9999, "relative_l2_max": 0.001},
}


def compare(ref, cur):
    a, b = ref["gradient_tensor"], cur["gradient_tensor"]
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    dot = float(torch.dot(a, b).item())
    cos = dot / (na * nb) if na and nb else float("nan")
    rel = float(torch.linalg.vector_norm(a - b).item() / na) if na else float("nan")
    return {"gradient_l2_norm": nb, "gradient_norm_ratio": nb / na if na else float("nan"), "cosine_similarity": cos, "relative_l2_error": rel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["mix", "e8"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="/tmp/opencode/grad8.jsonl")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out_dir = Path("/tmp/opencode") / f"ge_{args.mode}_{os.getpid()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_type = "v5_mix" if args.mode == "mix" else "v5_e8"
    argv = [
        "--model", str(ROOT / "qwen/Qwen3-VL-2B-Instruct"),
        "--dataset", args.dataset,
        "--split_dataset_ratio", "0",
        "--tuner_type", "lora",
        "--torch_dtype", args.dtype,
        "--num_train_epochs", "2",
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
        "--max_length", str(args.max_length),
        "--packing", "false",
        "--attn_impl", "sdpa",
        "--seed", "42",
        "--data_seed", "42",
        "--logging_steps", "1",
        "--save_strategy", "no",
        "--report_to", "none",
        "--train_dataloader_shuffle", "false",
        "--loss_type", loss_type,
        "--output_dir", str(out_dir),
        "--add_version", "false",
        "--dataset_num_proc", "1",
        "--dataloader_num_workers", "0",
    ]
    sft = CaptureSft(argv)
    sft.run()
    trainer = sft.captured_trainer
    model = trainer.model
    disable_dropout(model)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    initial_state = {n: p.detach().clone() for n, p in trainable.items()}
    init_hash = hashlib.sha256()
    for n in sorted(initial_state):
        init_hash.update(n.encode())
        init_hash.update(sha256_tensor(initial_state[n]).encode())
    initial_hash = init_hash.hexdigest()
    assert trainer.accelerator.gradient_accumulation_steps == 1, trainer.accelerator.gradient_accumulation_steps
    main_ds = trainer.train_dataset
    tail_ds = Subset(main_ds, [0, 1, 2, 4, 5, 6])
    result = {
        "mode": args.mode,
        "loss_type": loss_type,
        "trainer_class": type(trainer).__name__,
        "transformers_version": __import__("transformers").__version__,
        "accelerate_version": __import__("accelerate").__version__,
        "swift_version": __import__("swift").__version__,
        "dtype": args.dtype,
        "initial_adapter_sha256": initial_hash,
        "initial_trainable_parameter_count": len(initial_state),
        "dataset_path": args.dataset,
        "tolerance": TOLERANCE[args.dtype],
        "main": {},
        "tail": {},
    }
    for label, ds in [("main", main_ds), ("tail", tail_ds)]:
        ref = run_config(trainer, ds, 8, 1, args.mode, initial_state)
        result[label]["A"] = {k: v for k, v in ref.items() if k != "gradient_tensor"}
        result[label]["A"]["gradient_norm_ratio"] = 1.0
        result[label]["A"]["cosine_similarity"] = 1.0
        result[label]["A"]["relative_l2_error"] = 0.0
        for name, bs, ga in [("B", 2, 4), ("C", 1, 8)]:
            cur = run_config(trainer, ds, bs, ga, args.mode, initial_state)
            m = compare(ref, cur)
            result[label][name] = {k: v for k, v in cur.items() if k != "gradient_tensor"} | m
        tol = TOLERANCE[args.dtype]
        result[label]["pass"] = all(
            abs(result[label][x]["gradient_norm_ratio"] - 1.0) <= tol["norm_ratio_abs"]
            and result[label][x]["cosine_similarity"] >= tol["cosine_min"]
            and result[label][x]["relative_l2_error"] <= tol["relative_l2_max"]
            for x in ["B", "C"]
        )
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("main", "tail")}, indent=2))
    for label in ["main", "tail"]:
        print(label, {x: {k: round(result[label][x][k], 6) for k in ["gradient_l2_norm", "gradient_norm_ratio", "cosine_similarity", "relative_l2_error"]} for x in ["A", "B", "C"]}, "pass", result[label]["pass"])


if __name__ == "__main__":
    main()
