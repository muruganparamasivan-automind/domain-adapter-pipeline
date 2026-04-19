"""
LoRA Trainer
Fine-tunes any HuggingFace model with LoRA using Unsloth (fast) or PEFT (compatible).
Supports: QLoRA (4-bit), LoRA (bf16), gradient checkpointing, mixed precision.
"""

import os
import json
from pathlib import Path
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_unsloth_model(model_name: str, quantization: str, max_seq_length: int):
    """Load model via Unsloth for 2x faster training."""
    from unsloth import FastLanguageModel
    load_4bit = quantization in ("4bit", "qlora")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_4bit,
    )
    return model, tokenizer


def _get_peft_model(model_name: str, quantization: str, max_seq_length: int):
    """Load model via standard transformers + PEFT (universal fallback)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = None
    if quantization in ("4bit", "qlora"):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization == "8bit":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not quant_config else None,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    return model, tokenizer


class LoRATrainer:
    def __init__(self, config: dict, output_dir: Path):
        self.config = config
        self.output_dir = output_dir
        self.model_name = config["base_model"]
        self.lora_config = config.get("lora", {})
        self.train_config = config.get("training", {})
        self.quantization = config.get("quantization", "4bit")
        self.max_seq_length = self.train_config.get("max_seq_length", 2048)
        self.adapter_dir = output_dir / "lora_adapter"

    def train(self, train_dataset, eval_dataset) -> dict:
        """Run LoRA fine-tuning. Returns training metrics."""
        model, tokenizer = self._load_model()
        model = self._apply_lora(model)
        trainer = self._build_trainer(model, tokenizer, train_dataset, eval_dataset)

        logger.info(f"Training {self.model_name} with LoRA (r={self.lora_config.get('r', 16)})")
        logger.info(f"  Trainable params: {self._count_trainable_params(model):,}")

        train_result = trainer.train()
        metrics = train_result.metrics

        # Save adapter
        trainer.save_model(str(self.adapter_dir))
        tokenizer.save_pretrained(str(self.adapter_dir))
        logger.info(f"LoRA adapter saved to: {self.adapter_dir}")

        # Save training metrics
        metrics_path = self.output_dir / "training_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        return {
            "adapter_dir": str(self.adapter_dir),
            "train_runtime": metrics.get("train_runtime", 0),
            "train_samples_per_second": metrics.get("train_samples_per_second", 0),
            "final_loss": metrics.get("train_loss", None),
            "epochs": metrics.get("epoch", self.train_config.get("num_train_epochs", 3)),
            "trainable_params": self._count_trainable_params(model),
        }

    def _load_model(self):
        """Try Unsloth first (faster), fall back to PEFT."""
        try:
            logger.info("Loading model via Unsloth (fast path)...")
            return _get_unsloth_model(self.model_name, self.quantization, self.max_seq_length)
        except ImportError:
            logger.info("Unsloth not available — loading via PEFT (standard path)...")
            return _get_peft_model(self.model_name, self.quantization, self.max_seq_length)

    def _apply_lora(self, model):
        """Apply LoRA adapters to the model."""
        try:
            # Try Unsloth LoRA (faster)
            from unsloth import FastLanguageModel
            return FastLanguageModel.get_peft_model(
                model,
                r=self.lora_config.get("r", 16),
                lora_alpha=self.lora_config.get("lora_alpha", 32),
                lora_dropout=self.lora_config.get("lora_dropout", 0.05),
                target_modules=self.lora_config.get("target_modules", ["q_proj", "v_proj"]),
                bias=self.lora_config.get("bias", "none"),
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        except (ImportError, Exception):
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            lora_cfg = LoraConfig(
                r=self.lora_config.get("r", 16),
                lora_alpha=self.lora_config.get("lora_alpha", 32),
                lora_dropout=self.lora_config.get("lora_dropout", 0.05),
                target_modules=self.lora_config.get("target_modules", ["q_proj", "v_proj"]),
                bias=self.lora_config.get("bias", "none"),
                task_type="CAUSAL_LM",
            )
            return get_peft_model(model, lora_cfg)

    def _build_trainer(self, model, tokenizer, train_dataset, eval_dataset):
        """Build SFTTrainer with full config."""
        from transformers import TrainingArguments
        try:
            from trl import SFTTrainer
        except ImportError:
            raise ImportError("trl not installed. Run: pip install trl")

        tc = self.train_config
        training_args = TrainingArguments(
            output_dir=str(self.output_dir / "checkpoints"),
            num_train_epochs=tc.get("num_train_epochs", 3),
            per_device_train_batch_size=tc.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=tc.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=tc.get("gradient_accumulation_steps", 4),
            learning_rate=tc.get("learning_rate", 2e-4),
            warmup_ratio=tc.get("warmup_ratio", 0.1),
            lr_scheduler_type=tc.get("lr_scheduler_type", "cosine"),
            logging_steps=tc.get("logging_steps", 10),
            eval_strategy="steps",
            eval_steps=tc.get("eval_steps", 100),
            save_strategy="steps",
            save_steps=tc.get("save_steps", 100),
            save_total_limit=tc.get("save_total_limit", 3),
            load_best_model_at_end=tc.get("load_best_model_at_end", True),
            fp16=tc.get("fp16", False),
            bf16=tc.get("bf16", True),
            optim=tc.get("optim", "adamw_torch_fused"),
            weight_decay=tc.get("weight_decay", 0.01),
            group_by_length=tc.get("group_by_length", True),
            report_to=tc.get("report_to", "none"),
            dataloader_num_workers=2,
            remove_unused_columns=False,
        )

        return SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.max_seq_length,
            args=training_args,
            packing=True,
        )

    def _count_trainable_params(self, model) -> int:
        try:
            return sum(p.numel() for p in model.parameters() if p.requires_grad)
        except Exception:
            return 0
