"""用本地 Qwen2.5 指令模型逐批生成两种提示词的原始输出。"""
import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="已下载的 Qwen2.5-7B-Instruct 权重目录")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=BASE / "results" / "llm.jsonl")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正整数")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        parser.error("此推理配置需要可用的 CUDA 显卡")
    prompts = json.loads((BASE / "prompts.json").read_text(encoding="utf-8"))
    with (BASE / "data" / "test.tsv").open(encoding="utf-8") as handle:
        cases = list(csv.DictReader(handle, delimiter="\t"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                quantization_config=quant, dtype=torch.float16, device_map={"": 0}).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    with partial.open("w", encoding="utf-8") as out, torch.inference_mode():
        for variant in ("short", "rules"):
            for offset in range(0, len(cases), args.batch_size):
                batch = cases[offset:offset + args.batch_size]
                rendered = []
                for case in batch:
                    messages = [{"role": "system", "content": prompts["system"]},
                                {"role": "user", "content": prompts[variant].format(text=case["text"])}]
                    rendered.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                inputs = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=5, pad_token_id=tokenizer.pad_token_id)
                tails = generated[:, inputs.input_ids.shape[1]:]
                for case, tokens in zip(batch, tails):
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    label = raw.strip()
                    record = {"id": case["id"], "variant": variant, "raw": raw,
                              "prediction": label if label in list("ABCDE") else "INVALID"}
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(variant, min(offset + len(batch), len(cases)), "/", len(cases), flush=True)
    partial.replace(args.output)
    meta = {"model": "Qwen/Qwen2.5-7B-Instruct", "device": torch.cuda.get_device_name(0),
            "python": platform.python_version(), "packages": {n: version(n) for n in ("torch", "transformers", "bitsandbytes", "accelerate")},
            "quantization": "NF4, double quantization, float16 compute", "batch_size": args.batch_size,
            "max_new_tokens": 5, "do_sample": False}
    args.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
