#!/usr/bin/env python3
"""
Domain Adapter Pipeline — CLI
Fine-tune any HuggingFace LLM with LoRA from the command line.

Usage:
    python main.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --dataset data/train.jsonl
    python main.py --config configs/medical_qa.json
    python main.py --generate-data --domain "customer support" --task "answer product questions" --samples 100
    python main.py --model mistralai/Mistral-7B-v0.3 --hf-dataset tatsu-lab/alpaca --push-to-hub myuser/mistral-finetune
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.utils.logger import get_logger

logger = get_logger("cli")


def main():
    parser = argparse.ArgumentParser(
        description="Domain Adapter Pipeline — LoRA fine-tuning for any HuggingFace LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Core options
    parser.add_argument("--model", "-m", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Base model (HuggingFace model ID)")
    parser.add_argument("--dataset", "-d", default=None,
                        help="Path to local dataset (JSONL, JSON, CSV)")
    parser.add_argument("--hf-dataset", default=None,
                        help="HuggingFace dataset name (e.g. tatsu-lab/alpaca)")
    parser.add_argument("--config", "-c", default=None,
                        help="Path to JSON config file")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Output directory for adapter and results")

    # Training options
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--quantization", choices=["4bit", "8bit", "none"], default="4bit")
    parser.add_argument("--no-eval", action="store_true")

    # Export options
    parser.add_argument("--push-to-hub", default=None, metavar="REPO_ID",
                        help="Push to HuggingFace Hub (e.g. myuser/my-model)")
    parser.add_argument("--export-gguf", action="store_true")

    # Data generation
    parser.add_argument("--generate-data", action="store_true",
                        help="Generate synthetic training data with Claude")
    parser.add_argument("--domain", default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--samples", type=int, default=100)

    args = parser.parse_args()

    # Data generation mode
    if args.generate_data:
        if not args.domain or not args.task:
            parser.error("--domain and --task required for --generate-data")
        from src.data.preparer import DatasetGenerator
        gen = DatasetGenerator()
        output = args.dataset or "data/synthetic_train.jsonl"
        print(f"\nGenerating {args.samples} samples for domain: {args.domain}")
        samples = gen.generate(args.domain, args.task, args.samples, output)
        print(f"Done! {len(samples)} samples saved to: {output}")
        return

    # Build config
    config = {}
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # CLI args override config file
    if args.model: config["base_model"] = args.model
    if args.dataset: config["dataset_path"] = args.dataset
    if args.hf_dataset: config["hf_dataset"] = args.hf_dataset
    if args.output_dir: config["output_dir"] = args.output_dir
    if args.max_samples: config["max_samples"] = args.max_samples
    if args.push_to_hub: config["push_to_hub"] = True; config["hub_model_id"] = args.push_to_hub
    config["quantization"] = args.quantization
    config["run_eval"] = not args.no_eval
    config["export_gguf"] = args.export_gguf

    config["lora"] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "bias": "none",
    }
    config["training"] = {
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "gradient_accumulation_steps": 4,
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "cosine",
        "bf16": True,
        "logging_steps": 10,
        "eval_steps": 100,
        "save_steps": 100,
    }

    print(f"\n{'='*60}")
    print(f"  Domain Adapter Pipeline")
    print(f"{'='*60}")
    print(f"  Base model  : {config.get('base_model')}")
    print(f"  Dataset     : {config.get('hf_dataset') or config.get('dataset_path')}")
    print(f"  LoRA rank   : {args.lora_r}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Quantization: {args.quantization}")
    print(f"  Push to Hub : {args.push_to_hub or 'No'}")
    print(f"{'='*60}\n")

    from src.training.pipeline import TrainingPipeline
    pipeline = TrainingPipeline(**config)
    results = pipeline.run()

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*60}")
    for stage, result in results.get("stages", {}).items():
        if isinstance(result, dict) and not result.get("skipped"):
            print(f"  {stage.upper()}: ✓")
    print(f"  Total time: {results.get('total_time_minutes', 0):.1f} minutes")
    if results.get("stages", {}).get("hub", {}).get("url"):
        print(f"  HuggingFace: {results['stages']['hub']['url']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
