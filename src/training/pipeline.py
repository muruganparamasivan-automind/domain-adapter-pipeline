"""
Domain Adapter Pipeline — Training Orchestrator
End-to-end fine-tuning: data prep → LoRA training → evaluation → HuggingFace push.
Supports: Llama 3, Mistral, Phi-3, Gemma 2, Qwen 2.5, Falcon, and any HF model.
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_MODELS = {
    # Llama family
    "meta-llama/Meta-Llama-3.1-8B":        {"family": "llama", "params": "8B",  "ctx": 8192},
    "meta-llama/Meta-Llama-3.1-8B-Instruct": {"family": "llama", "params": "8B",  "ctx": 8192},
    "meta-llama/Meta-Llama-3.1-70B":       {"family": "llama", "params": "70B", "ctx": 8192},
    # Mistral family
    "mistralai/Mistral-7B-v0.3":           {"family": "mistral", "params": "7B", "ctx": 32768},
    "mistralai/Mistral-7B-Instruct-v0.3":  {"family": "mistral", "params": "7B", "ctx": 32768},
    "mistralai/Mixtral-8x7B-Instruct-v0.1":{"family": "mixtral", "params": "47B","ctx": 32768},
    # Microsoft Phi
    "microsoft/Phi-3-mini-4k-instruct":    {"family": "phi",    "params": "3.8B","ctx": 4096},
    "microsoft/Phi-3-medium-4k-instruct":  {"family": "phi",    "params": "14B", "ctx": 4096},
    # Google Gemma
    "google/gemma-2-2b":                   {"family": "gemma",  "params": "2B",  "ctx": 8192},
    "google/gemma-2-9b":                   {"family": "gemma",  "params": "9B",  "ctx": 8192},
    "google/gemma-2-9b-it":                {"family": "gemma",  "params": "9B",  "ctx": 8192},
    # Qwen
    "Qwen/Qwen2.5-7B-Instruct":            {"family": "qwen",   "params": "7B",  "ctx": 32768},
    "Qwen/Qwen2.5-14B-Instruct":           {"family": "qwen",   "params": "14B", "ctx": 32768},
    # TinyLlama (for quick experiments)
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {"family": "llama",  "params": "1.1B","ctx": 2048},
}

DEFAULT_LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

DEFAULT_TRAINING_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "cosine",
    "max_seq_length": 2048,
    "logging_steps": 10,
    "eval_steps": 100,
    "save_steps": 100,
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "fp16": False,
    "bf16": True,
    "optim": "adamw_torch_fused",
    "weight_decay": 0.01,
    "group_by_length": True,
    "report_to": "none",
}


class TrainingPipeline:
    """
    End-to-end domain adaptation pipeline.
    Usage:
        pipeline = TrainingPipeline(config_path="configs/my_job.json")
        pipeline.run()
    """

    def __init__(self, config_path: Optional[str] = None, **kwargs):
        self.config = self._load_config(config_path, kwargs)
        self.run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path(self.config.get("output_dir", f"outputs/{self.run_id}"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Pipeline initialized — run_id: {self.run_id}")

    def _load_config(self, config_path: Optional[str], overrides: dict) -> dict:
        config = {}
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                config = json.load(f)
        config.update(overrides)

        # Apply defaults
        config.setdefault("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        config.setdefault("dataset_path", "data/train.jsonl")
        config.setdefault("lora", DEFAULT_LORA_CONFIG.copy())
        config.setdefault("training", DEFAULT_TRAINING_CONFIG.copy())
        config.setdefault("push_to_hub", False)
        config.setdefault("run_eval", True)
        config.setdefault("quantization", "4bit")
        return config

    def run(self) -> dict:
        """Execute the full pipeline: prepare → train → evaluate → export → push."""
        logger.info(f"Starting pipeline for: {self.config['base_model']}")
        start_time = time.time()
        results = {"run_id": self.run_id, "config": self.config, "stages": {}}

        # Stage 1: Data preparation
        logger.info("Stage 1/5: Data preparation")
        from src.data.preparer import DataPreparer
        preparer = DataPreparer(self.config)
        data_result = preparer.prepare()
        results["stages"]["data"] = data_result
        logger.info(f"  Train: {data_result['train_samples']} | Eval: {data_result['eval_samples']} samples")

        # Stage 2: LoRA training
        logger.info("Stage 2/5: LoRA fine-tuning")
        from src.training.lora_trainer import LoRATrainer
        trainer = LoRATrainer(self.config, self.output_dir)
        train_result = trainer.train(data_result["train_dataset"], data_result["eval_dataset"])
        results["stages"]["training"] = train_result
        logger.info(f"  Training complete — final loss: {train_result.get('final_loss', 'N/A')}")

        # Stage 3: Evaluation
        if self.config.get("run_eval", True):
            logger.info("Stage 3/5: Evaluation")
            from src.evaluation.evaluator import ModelEvaluator
            evaluator = ModelEvaluator(self.config, self.output_dir)
            eval_result = evaluator.evaluate()
            results["stages"]["evaluation"] = eval_result
            logger.info(f"  Perplexity: {eval_result.get('perplexity', 'N/A')}")
        else:
            results["stages"]["evaluation"] = {"skipped": True}

        # Stage 4: Export (merge LoRA → full model)
        logger.info("Stage 4/5: Exporting merged model")
        from src.export.exporter import ModelExporter
        exporter = ModelExporter(self.config, self.output_dir)
        export_result = exporter.export()
        results["stages"]["export"] = export_result

        # Stage 5: Push to HuggingFace Hub
        if self.config.get("push_to_hub") and self.config.get("hub_model_id"):
            logger.info("Stage 5/5: Pushing to HuggingFace Hub")
            push_result = exporter.push_to_hub(self.config["hub_model_id"])
            results["stages"]["hub"] = push_result
        else:
            results["stages"]["hub"] = {"skipped": True, "reason": "push_to_hub=False or hub_model_id not set"}

        # Save results
        results["total_time_minutes"] = round((time.time() - start_time) / 60, 2)
        results_path = self.output_dir / "pipeline_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Pipeline complete in {results['total_time_minutes']}m — results: {results_path}")
        return results
