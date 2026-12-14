"""Fast 8xH20 BF16 LoRA SFT Trainer for Qwen3-8B Native Compact Mechanistic Protocol (v3).

Zero bitsandbytes; uses native PyTorch 2.6 SDPA FlashAttention-2 + BF16 + LoRA (r=32, alpha=64,
all 7 linear projections) + strict Assistant-Only Loss Mask + DDP across 8xH20 (96 GB HBM3 each).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model


class CompactMechanisticDataset(Dataset):
    """Rank-sharded in-memory Qwen3 native dataset with length-bucketed batching & strict assistant-only loss."""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int = 3072, *, rank: int = 0, world: int = 1):
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        # Load only this rank's 1/world shard into RAM (~250MB/rank) -> zero Ceph random-seek I/O!
        self.rows: list[str] = []
        self.char_lens: list[int] = []
        with self.path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                if idx % world == rank:
                    self.rows.append(line)
                    self.char_lens.append(len(line))
        self.im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __len__(self) -> int:
        return len(self.rows)

    def _mask_assistant_only(self, input_ids: list[int]) -> list[int]:
        labels = [-100] * len(input_ids)
        plen = len(self.assistant_prefix)
        i = 0
        n = len(input_ids)
        while i < n:
            if i + plen <= n and input_ids[i : i + plen] == self.assistant_prefix:
                j = i + plen
                while j < n:
                    labels[j] = input_ids[j]
                    if input_ids[j] == self.im_end_id:
                        j += 1
                        break
                    j += 1
                i = j
            else:
                i += 1
        return labels

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        row = json.loads(self.rows[idx])
        text = self.tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools"),
            tokenize=False,
            enable_thinking=False,
        )
        ids = self.tokenizer(text, add_special_tokens=False, truncation=True, max_length=self.max_seq_len)["input_ids"]
        labels = self._mask_assistant_only(ids)
        return {"input_ids": ids, "labels": labels}


class LengthBucketBatchSampler:
    """Groups similar-length conversations into each micro-batch (<8% padding waste, zero cross-sample bleed)."""

    def __init__(self, lengths: list[int], batch_size: int, *, mega_batch_mult: int = 64, seed: int = 17, drop_last: bool = True):
        self.lengths = lengths
        self.batch_size = int(batch_size)
        self.mega = max(self.batch_size, self.batch_size * mega_batch_mult)
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        import random
        rng = random.Random(self.seed + self.epoch * 997)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.mega):
            chunk = indices[start : start + self.mega]
            chunk.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(chunk), self.batch_size):
                b = chunk[b_start : b_start + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size if self.drop_last else (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    tot_loss = torch.zeros(1, device=device)
    tot_steps = torch.zeros(1, device=device)
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        if torch.isfinite(out.loss):
            tot_loss += out.loss.detach()
            tot_steps += 1
    dist.all_reduce(tot_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(tot_steps, op=dist.ReduceOp.SUM)
    model.train()
    return float((tot_loss / tot_steps.clamp(min=1)).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = CompactMechanisticDataset(args.data_dir / "train.jsonl", tokenizer, max_seq_len=args.max_seq_len, rank=rank, world=world)
    valid_ds = CompactMechanisticDataset(args.data_dir / "valid.jsonl", tokenizer, max_seq_len=args.max_seq_len, rank=rank, world=world)

    # Synchronize exact step count across all ranks (in case shard sizes differ by 1)
    min_train = torch.tensor([len(train_ds)], device=device)
    dist.all_reduce(min_train, op=dist.ReduceOp.MIN)
    min_n = int(min_train.item())
    if len(train_ds.rows) > min_n:
        train_ds.rows = train_ds.rows[:min_n]
        train_ds.char_lens = train_ds.char_lens[:min_n]

    train_batch_sampler = LengthBucketBatchSampler(train_ds.char_lens, args.micro_batch_size, seed=17 + rank, drop_last=True)
    valid_batch_sampler = LengthBucketBatchSampler(valid_ds.char_lens, args.micro_batch_size, seed=17, drop_last=False)
    collate = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_sampler=train_batch_sampler, num_workers=4, pin_memory=True, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, batch_sampler=valid_batch_sampler, num_workers=2, pin_memory=True, collate_fn=collate)

    model = AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg).to(device)
    if rank == 0:
        model.print_trainable_parameters()

    ddp_model = DDP(model, device_ids=[local], find_unused_parameters=False)
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(20, int(0.03 * total_steps)), num_training_steps=total_steps)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(
            f"START Qwen3-8B Compact SFT: train_per_rank={len(train_ds)} (total={len(train_ds)*world}), valid_per_rank={len(valid_ds)}, "
            f"world={world}, global_bsz={world*args.micro_batch_size*args.grad_accum}, total_steps={total_steps}",
            flush=True,
        )

    global_step = 0
    best_val = float("inf")
    t0 = time.time()
    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)

    n_epochs = int(math.ceil(args.epochs))
    for epoch in range(n_epochs):
        train_batch_sampler.set_epoch(epoch)
        accum_loss = 0.0
        for step_idx, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            is_sync = (step_idx % args.grad_accum == 0)
            ctx = ddp_model.no_sync() if not is_sync else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(**batch)
                    loss = out.loss / args.grad_accum
                loss.backward()
                accum_loss += float(loss.detach().item())

            if is_sync:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step % 25 == 0 or global_step == 1):
                    elapsed = time.time() - t0
                    rate = global_step / max(1.0, elapsed)
                    eta_h = (total_steps - global_step) / max(1e-6, rate) / 3600.0
                    print(
                        f"step {global_step}/{total_steps} | loss={accum_loss:.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {rate:.2f} step/s | ETA={eta_h:.2f}h",
                        flush=True,
                    )
                accum_loss = 0.0

                if global_step % args.eval_every == 0 or global_step == total_steps:
                    val_loss = evaluate(ddp_model, valid_loader, device)
                    if rank == 0:
                        print(f"[EVAL step {global_step}] valid_loss={val_loss:.4f} (best={best_val:.4f})", flush=True)
                        if val_loss < best_val:
                            best_val = val_loss
                            best_dir = args.out_dir / "best_lora"
                            ddp_model.module.save_pretrained(str(best_dir))
                            tokenizer.save_pretrained(str(best_dir))
                    dist.barrier()

                if global_step % args.save_every == 0 or global_step == total_steps:
                    if rank == 0:
                        ckpt_dir = args.out_dir / f"checkpoint-{global_step:06d}"
                        ddp_model.module.save_pretrained(str(ckpt_dir))
                        tokenizer.save_pretrained(str(ckpt_dir))
                        (args.out_dir / "progress.json").write_text(json.dumps({
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "best_val_loss": best_val,
                            "elapsed_seconds": round(time.time() - t0, 2),
                        }, indent=2) + "\n")
                    dist.barrier()

                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    if rank == 0:
        print(f"COMPLETE Qwen3-8B Compact SFT! best_val_loss={best_val:.4f}, total_time={(time.time()-t0)/3600:.2f}h", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
