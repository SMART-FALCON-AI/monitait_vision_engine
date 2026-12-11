"""
QLoRA fine-tune of Qwen2.5-1.5B-Instruct on the synthetic MVE assistant conversations.

QLoRA in one paragraph: the base model's weights are loaded frozen in 4-bit (nf4), which cuts
1.5B params from ~3 GB (fp16) to ~1 GB. Small trainable low-rank matrices (LoRA, rank r) are added
beside every linear layer; only those (~18M params, about 1%) get gradients. Result: a model this
size trains on an 8 GB laptop GPU, and the output is a ~70 MB adapter, not a new 3 GB model.

Loss is computed on assistant tokens only (tool calls + final answers). The system prompt, the
user question and tool results are context; the model should not learn to "write" them.

The RTX 2070 (Turing) has no bf16, so compute runs in fp16.

Usage (inside the mve-qlora container):
  python train.py --out /out/adapter
"""
import argparse
import json
import os
import random

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)

HERE = os.path.dirname(os.path.abspath(__file__))


def load(split):
    return [json.loads(l) for l in open(os.path.join(HERE, "data", f"{split}.jsonl"), encoding="utf-8")]


def encode(tok, row, max_len):
    """Token ids + labels where only assistant turns are learned (-100 = ignored by the loss)."""
    text = tok.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    header = tok("assistant\n", add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    # s_sql_retry shows a wrong query, the DB error, then the fix. The wrong first query is
    # context for the recovery, not something to imitate, so its turn is not learned.
    skip = 1 if row.get("meta", {}).get("family") == "s_sql_retry" else 0
    turn = 0
    i = 0
    while i < len(ids):
        if ids[i] == im_start and ids[i + 1:i + 1 + len(header)] == header:
            j = i + 1 + len(header)
            learn = turn >= skip
            turn += 1
            while j < len(ids) and ids[j] != im_end:
                if learn:
                    labels[j] = ids[j]
                j += 1
            if j < len(ids) and learn:
                labels[j] = ids[j]          # learn to stop: the <|im_end|> after the turn
            i = j
        i += 1
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for k, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[k, :L] = torch.tensor(b["input_ids"])
            lab[k, :L] = torch.tensor(b["labels"])
            att[k, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="/out/adapter")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--limit", type=int, help="train on the first N rows only (smoke test)")
    ap.add_argument("--stats_only", action="store_true", help="print token-length stats and exit")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)

    train_rows, val_rows = load("train"), load("val")
    if args.limit:
        train_rows = train_rows[:args.limit]
    train = [e for e in (encode(tok, r, args.max_len) for r in train_rows) if e]
    val = [e for e in (encode(tok, r, args.max_len) for r in val_rows) if e]
    lens = sorted(len(e["input_ids"]) for e in train)
    learn = sum(sum(1 for x in e["labels"] if x != -100) for e in train)
    stats = {"train_rows": len(train_rows), "train_kept": len(train), "val_kept": len(val),
             "tokens_min": lens[0], "tokens_median": lens[len(lens) // 2], "tokens_max": lens[-1],
             "tokens_total": sum(lens), "tokens_learned": learn}
    print(json.dumps(stats))
    if args.stats_only:
        return

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, torch_dtype=torch.float16,
                                                 device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out + "_ckpt", num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0, max_grad_norm=1.0,
        fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        report_to=[], remove_unused_columns=False, group_by_length=True, dataloader_num_workers=0, seed=0)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=Collator(tok.pad_token_id))
    result = trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump({"stats": stats, "args": vars(args), "train": result.metrics,
                   "history": trainer.state.log_history}, f, indent=1)
    print(json.dumps(result.metrics))


if __name__ == "__main__":
    main()
