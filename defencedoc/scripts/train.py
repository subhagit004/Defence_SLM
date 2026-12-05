"""SFT / LoRA / QLoRA training. Run by the API or directly:  python scripts/train.py --config run/config.json
Requires: torch, transformers, peft, datasets-free (plain JSONL), bitsandbytes (CUDA, for QLoRA).
Dataset rows: {"instruction": "...", "input": "...", "output": "..."}  (input optional)
Training is only reported complete if this script exits 0 after saving the adapter."""
import argparse, json, sys
from pathlib import Path


def build_text(tok, r):
    user = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
    return tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": r["output"]}], tokenize=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                              TrainingArguments, BitsAndBytesConfig)
    rows = [json.loads(l) for l in Path(cfg["dataset_path"]).read_text("utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("instruction") and r.get("output")]
    if len(rows) < 10:
        sys.exit("Need at least 10 valid {instruction, output} rows to train")
    tok = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    kw = {"local_files_only": True}
    if cfg["method"] == "qlora":
        if not torch.cuda.is_available(): sys.exit("QLoRA requires a CUDA GPU; use method=lora on CPU")
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                  bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True), device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(cfg["model_path"], **kw)
    if cfg["method"] == "qlora":
        model = prepare_model_for_kbit_training(model)
    if cfg["method"] in ("lora", "qlora"):
        model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                               task_type="CAUSAL_LM"))
        model.print_trainable_parameters()

    class DS(Dataset):
        def __init__(s, rs): s.enc = [tok(build_text(tok, r), truncation=True, max_length=cfg["max_seq_len"]) for r in rs]
        def __len__(s): return len(s.enc)
        def __getitem__(s, i): return s.enc[i]
    cut = max(1, int(len(rows) * 0.9))
    args = TrainingArguments(output_dir=cfg["output_dir"], per_device_train_batch_size=cfg["batch_size"],
                             gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"],
                             learning_rate=cfg["learning_rate"], logging_steps=5, save_strategy="epoch",
                             eval_strategy="epoch", fp16=torch.cuda.is_available(), report_to=[], save_total_limit=2)
    tr = Trainer(model=model, args=args, train_dataset=DS(rows[:cut]), eval_dataset=DS(rows[cut:] or rows[:1]),
                 data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    tr.train()
    out = Path(cfg["output_dir"]) / "adapter"
    model.save_pretrained(out); tok.save_pretrained(out)
    json.dump({"completed": True, "log_history": tr.state.log_history}, open(Path(cfg["output_dir"]) / "result.json", "w"))
    print("TRAINING_COMPLETE", out)


if __name__ == "__main__":
    main()
