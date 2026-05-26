# -*- coding: utf-8 -*-
"""
eval_decoder.py — Evaluate Fine-Tuned Decoder for MOOC Advice Generation
=========================================================================
Loads the fine-tuned LoRA model (or merged model), generates responses
for test prompts, and computes ROUGE, perplexity, and response-length
metrics. Produces side-by-side comparisons of base vs fine-tuned outputs.

Usage:
    # Evaluate LoRA adapter
    python eval_decoder.py \
        --adapter_dir checkpoints/decoder/lora_adapter \
        --test_file data/decoder_test.jsonl

    # Evaluate merged model
    python eval_decoder.py \
        --merged_dir checkpoints/decoder/merged_model \
        --test_file data/decoder_test.jsonl

    # Skip base model comparison (faster)
    python eval_decoder.py \
        --adapter_dir checkpoints/decoder/lora_adapter \
        --skip_base
"""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

try:
    from rouge_score import rouge_scorer
except ImportError:
    print("[ERROR] 'rouge_score' library is required. Install with: pip install rouge-score")
    sys.exit(1)

# ──────────────────────────────────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Qwen chat template constants
SYSTEM_PROMPT = "You are a helpful academic advisor for online courses."


# ──────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ──────────────────────────────────────────────────────────────────────
def load_test_data(filepath: str) -> list[dict]:
    """Load test JSONL file."""
    if not os.path.exists(filepath):
        logger.error(f"Test file not found: {filepath}")
        sys.exit(1)

    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    logger.info(f"Loaded {len(records)} test samples from {filepath}")
    return records


# ──────────────────────────────────────────────────────────────────────
#  MODEL LOADING
# ──────────────────────────────────────────────────────────────────────
def load_base_model(model_name: str):
    """Load the base model (without LoRA) for comparison."""
    logger.info(f"Loading base model: {model_name}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left padding for generation

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    return model, tokenizer


def load_finetuned_model(
    base_model_name: str,
    adapter_dir: str = None,
    merged_dir: str = None,
):
    """Load the fine-tuned model — either LoRA adapter or merged model."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )

    if merged_dir and os.path.exists(merged_dir):
        logger.info(f"Loading merged model from: {merged_dir}")
        tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            merged_dir,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    elif adapter_dir and os.path.exists(adapter_dir):
        logger.info(f"Loading base model + LoRA adapter from: {adapter_dir}")
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(base_model, adapter_dir)
    else:
        logger.error("Must provide either --adapter_dir or --merged_dir")
        sys.exit(1)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left padding for generation

    model.eval()
    return model, tokenizer


# ──────────────────────────────────────────────────────────────────────
#  GENERATION
# ──────────────────────────────────────────────────────────────────────
def build_chat_prompt(instruction: str) -> str:
    """Build the Qwen ChatML prompt (without the assistant response)."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@torch.no_grad()
def generate_response(
    model,
    tokenizer,
    instruction: str,
    max_new_tokens: int = 400,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate a response for a given instruction."""
    prompt = build_chat_prompt(instruction)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # Decode only the generated part (excluding the prompt)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Clean up: remove any trailing special tokens or im_end markers
    response = response.replace("<|im_end|>", "").strip()

    return response


# ──────────────────────────────────────────────────────────────────────
#  PERPLEXITY COMPUTATION
# ──────────────────────────────────────────────────────────────────────
@torch.no_grad()
def compute_perplexity(model, tokenizer, texts: list[str], max_length: int = 512) -> float:
    """Compute average perplexity on a list of texts."""
    total_loss = 0.0
    total_tokens = 0

    for text in tqdm(texts, desc="Computing perplexity"):
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss.item()
        n_tokens = inputs["input_ids"].shape[1]

        total_loss += loss * n_tokens
        total_tokens += n_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    perplexity = math.exp(avg_loss)
    return perplexity


# ──────────────────────────────────────────────────────────────────────
#  ROUGE METRICS
# ──────────────────────────────────────────────────────────────────────
def compute_rouge_scores(references: list[str], hypotheses: list[str]) -> dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    for ref, hyp in zip(references, hypotheses):
        result = scorer.score(ref, hyp)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    # Average scores
    avg_scores = {key: np.mean(vals) for key, vals in scores.items()}
    return avg_scores


# ──────────────────────────────────────────────────────────────────────
#  EVALUATION PIPELINE
# ──────────────────────────────────────────────────────────────────────
def evaluate(args):
    """Main evaluation pipeline."""
    print("=" * 60)
    print("  MOOC Dropout — Decoder Evaluation")
    print("=" * 60)

    # ── Device info ──────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Load test data ───────────────────────────────────────────────
    test_data = load_test_data(args.test_file)
    if args.max_samples and args.max_samples < len(test_data):
        test_data = test_data[:args.max_samples]
        logger.info(f"Limiting to {args.max_samples} test samples")

    # ── Load fine-tuned model ────────────────────────────────────────
    logger.info("\n── Loading fine-tuned model ──")
    ft_model, ft_tokenizer = load_finetuned_model(
        base_model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
    )

    # ── Generate fine-tuned responses ────────────────────────────────
    logger.info("\n── Generating fine-tuned responses ──")
    ft_responses = []
    for sample in tqdm(test_data, desc="Fine-tuned generation"):
        response = generate_response(
            ft_model, ft_tokenizer, sample["instruction"],
            max_new_tokens=args.max_new_tokens,
        )
        ft_responses.append(response)

    # ── Compute fine-tuned perplexity ────────────────────────────────
    logger.info("\n── Computing fine-tuned perplexity ──")
    ft_full_texts = []
    for sample in test_data:
        text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{sample['instruction']}<|im_end|>\n"
            f"<|im_start|>assistant\n{sample['output']}<|im_end|>"
        )
        ft_full_texts.append(text)
    ft_perplexity = compute_perplexity(ft_model, ft_tokenizer, ft_full_texts)

    # ── Base model comparison (optional) ─────────────────────────────
    base_responses = []
    base_perplexity = None

    if not args.skip_base:
        # Free fine-tuned model memory before loading base model
        del ft_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        logger.info("\n── Loading base model for comparison ──")
        base_model, base_tokenizer = load_base_model(args.model_name)

        logger.info("── Generating base model responses ──")
        for sample in tqdm(test_data, desc="Base model generation"):
            response = generate_response(
                base_model, base_tokenizer, sample["instruction"],
                max_new_tokens=args.max_new_tokens,
            )
            base_responses.append(response)

        logger.info("── Computing base model perplexity ──")
        base_perplexity = compute_perplexity(base_model, base_tokenizer, ft_full_texts)

        del base_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ── Compute metrics ──────────────────────────────────────────────
    references = [s["output"] for s in test_data]

    # ROUGE scores — fine-tuned
    logger.info("\n── Computing ROUGE scores ──")
    ft_rouge = compute_rouge_scores(references, ft_responses)

    # ROUGE scores — base model (if available)
    base_rouge = None
    if base_responses:
        base_rouge = compute_rouge_scores(references, base_responses)

    # Response length statistics
    ft_lengths = [len(r.split()) for r in ft_responses]
    ref_lengths = [len(r.split()) for r in references]

    ft_length_stats = {
        "mean": np.mean(ft_lengths),
        "median": np.median(ft_lengths),
        "min": int(np.min(ft_lengths)),
        "max": int(np.max(ft_lengths)),
        "std": np.std(ft_lengths),
    }

    base_length_stats = None
    if base_responses:
        base_lengths = [len(r.split()) for r in base_responses]
        base_length_stats = {
            "mean": np.mean(base_lengths),
            "median": np.median(base_lengths),
            "min": int(np.min(base_lengths)),
            "max": int(np.max(base_lengths)),
            "std": np.std(base_lengths),
        }

    # ── Compile results ──────────────────────────────────────────────
    results = {
        "num_test_samples": len(test_data),
        "fine_tuned": {
            "rouge1": float(ft_rouge["rouge1"]),
            "rouge2": float(ft_rouge["rouge2"]),
            "rougeL": float(ft_rouge["rougeL"]),
            "perplexity": float(ft_perplexity),
            "avg_response_length": float(ft_length_stats["mean"]),
            "response_length_stats": {k: float(v) for k, v in ft_length_stats.items()},
        },
        "reference": {
            "avg_response_length": float(np.mean(ref_lengths)),
        },
    }

    if base_rouge:
        results["base_model"] = {
            "rouge1": float(base_rouge["rouge1"]),
            "rouge2": float(base_rouge["rouge2"]),
            "rougeL": float(base_rouge["rougeL"]),
            "perplexity": float(base_perplexity) if base_perplexity else None,
            "avg_response_length": float(base_length_stats["mean"]),
            "response_length_stats": {k: float(v) for k, v in base_length_stats.items()},
        }

    # ── Side-by-side comparisons ─────────────────────────────────────
    n_comparisons = min(args.num_comparisons, len(test_data))
    comparisons = []
    indices = np.linspace(0, len(test_data) - 1, n_comparisons, dtype=int)

    for idx in indices:
        comparison = {
            "index": int(idx),
            "instruction": test_data[idx]["instruction"][:200] + "...",
            "reference": references[idx],
            "fine_tuned": ft_responses[idx],
        }
        if base_responses:
            comparison["base_model"] = base_responses[idx]
        comparisons.append(comparison)

    results["comparisons"] = comparisons

    # ── Save results ─────────────────────────────────────────────────
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "eval_results.json")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved evaluation results → {results_path}")

    # ── Print formatted report ───────────────────────────────────────
    print_report(results, comparisons)

    print(f"\n📄 Full results saved to: {results_path}")
    print("\n🎉 Evaluation complete!\n")


# ──────────────────────────────────────────────────────────────────────
#  REPORT PRINTER
# ──────────────────────────────────────────────────────────────────────
def print_report(results: dict, comparisons: list[dict]):
    """Print a nicely formatted evaluation report."""
    print("\n" + "=" * 70)
    print("  DECODER EVALUATION REPORT")
    print("=" * 70)

    ft = results["fine_tuned"]

    # Metrics table
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                        METRICS SUMMARY                         │")
    print("├──────────────────────┬──────────────────┬──────────────────────┤")
    print("│ Metric               │ Fine-Tuned       │ Base Model           │")
    print("├──────────────────────┼──────────────────┼──────────────────────┤")

    base = results.get("base_model", {})

    metrics = [
        ("ROUGE-1",          f"{ft['rouge1']:.4f}",      f"{base.get('rouge1', 'N/A'):.4f}" if base else "N/A"),
        ("ROUGE-2",          f"{ft['rouge2']:.4f}",      f"{base.get('rouge2', 'N/A'):.4f}" if base else "N/A"),
        ("ROUGE-L",          f"{ft['rougeL']:.4f}",      f"{base.get('rougeL', 'N/A'):.4f}" if base else "N/A"),
        ("Perplexity",       f"{ft['perplexity']:.2f}",  f"{base.get('perplexity', 'N/A'):.2f}" if base and base.get('perplexity') else "N/A"),
        ("Avg Response Len", f"{ft['avg_response_length']:.0f} words", f"{base.get('avg_response_length', 'N/A'):.0f} words" if base else "N/A"),
    ]

    for name, ft_val, base_val in metrics:
        print(f"│ {name:<20} │ {ft_val:<16} │ {base_val:<20} │")

    print("└──────────────────────┴──────────────────┴──────────────────────┘")

    # Response length details
    stats = ft["response_length_stats"]
    print(f"\nResponse length distribution (fine-tuned):")
    print(f"  Mean: {stats['mean']:.0f}  |  Median: {stats['median']:.0f}  |  "
          f"Min: {stats['min']}  |  Max: {stats['max']}  |  Std: {stats['std']:.1f}")

    # Side-by-side comparisons
    print("\n" + "=" * 70)
    print("  SIDE-BY-SIDE COMPARISONS")
    print("=" * 70)

    for i, comp in enumerate(comparisons, 1):
        print(f"\n{'─' * 70}")
        print(f"  Example {i}/{len(comparisons)}")
        print(f"{'─' * 70}")
        print(f"\n📋 Instruction (truncated):")
        print(f"   {comp['instruction']}")

        print(f"\n📗 Reference:")
        print(f"   {comp['reference'][:300]}...")

        print(f"\n🤖 Fine-Tuned Response:")
        print(f"   {comp['fine_tuned'][:300]}...")

        if "base_model" in comp:
            print(f"\n🔧 Base Model Response:")
            print(f"   {comp['base_model'][:300]}...")


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the fine-tuned MOOC decoder model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate LoRA adapter
  python eval_decoder.py \\
      --adapter_dir checkpoints/decoder/lora_adapter \\
      --test_file data/decoder_test.jsonl

  # Evaluate merged model (faster, no base reload needed)
  python eval_decoder.py \\
      --merged_dir checkpoints/decoder/merged_model \\
      --test_file data/decoder_test.jsonl

  # Quick eval without base model comparison
  python eval_decoder.py \\
      --adapter_dir checkpoints/decoder/lora_adapter \\
      --skip_base --max_samples 20
        """,
    )

    parser.add_argument(
        "--test_file", type=str, default="data/decoder_test.jsonl",
        help="Path to test JSONL file (default: data/decoder_test.jsonl)",
    )
    parser.add_argument(
        "--adapter_dir", type=str, default=None,
        help="Path to the LoRA adapter directory",
    )
    parser.add_argument(
        "--merged_dir", type=str, default=None,
        help="Path to the merged model directory (alternative to adapter_dir)",
    )
    parser.add_argument(
        "--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model name for loading adapter (default: Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="checkpoints/decoder",
        help="Directory to save eval_results.json (default: checkpoints/decoder)",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=400,
        help="Max new tokens for generation (default: 400)",
    )
    parser.add_argument(
        "--num_comparisons", type=int, default=5,
        help="Number of side-by-side comparison examples (default: 5)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Limit number of test samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--skip_base", action="store_true",
        help="Skip base model comparison (faster evaluation)",
    )

    args = parser.parse_args()

    # Validate that at least one model source is provided
    if args.adapter_dir is None and args.merged_dir is None:
        parser.error("Must provide either --adapter_dir or --merged_dir")

    evaluate(args)
