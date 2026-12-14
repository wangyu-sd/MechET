"""Merge a trained Qwen3-8B LoRA adapter into BF16 base weights for CUDA-Graph vLLM serving."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    print(f"Loading base model {args.base_model} in BF16...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    print(f"Merging LoRA adapter {args.lora_dir}...", flush=True)
    merged = PeftModel.from_pretrained(base, str(args.lora_dir)).merge_and_unload()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out_dir), safe_serialization=True)
    tok.save_pretrained(str(args.out_dir))
    print(f"Merged BF16 model saved -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
