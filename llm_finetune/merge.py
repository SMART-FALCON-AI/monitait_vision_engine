"""
Fold the LoRA adapter into the base weights and save a plain fp16 Hugging Face model.

Why merge: Ollama serves one set of weights. Merging gives W' = W + (alpha/r) * B @ A for every
adapted layer, so the result runs at base-model speed with no adapter code at inference time.
The merge is done in fp16 (not on the 4-bit training copy) so no extra quantization error is
added before Ollama does its own, single quantization step.

Usage (inside the mve-qlora container):
  python merge.py --adapter /out/adapter --out /out/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="/out/adapter")
    ap.add_argument("--out", default="/out/merged")
    args = ap.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print("merged ->", args.out)


if __name__ == "__main__":
    main()
