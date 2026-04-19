"""
RLHF-lite Trainer — Direct Preference Optimization (DPO)
Fine-tunes models on preference data (chosen vs rejected responses).
More practical than full PPO RLHF — no reward model needed.
"""

import json
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DPOTrainer:
    """
    DPO (Direct Preference Optimization) trainer.
    Dataset format: {"prompt": str, "chosen": str, "rejected": str}
    """

    def __init__(self, config: dict, output_dir: Path):
        self.config = config
        self.output_dir = output_dir
        self.model_name = config.get("dpo_base_model") or config["base_model"]
        self.adapter_dir = config.get("sft_adapter_dir")  # Can chain after SFT
        self.dpo_config = config.get("dpo", {})
        self.train_config = config.get("training", {})

    def train(self, preference_dataset) -> dict:
        """Run DPO training on preference data."""
        try:
            from trl import DPOConfig, DPOTrainer as TRLDPOTrainer
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError as e:
            raise ImportError(f"Install trl>=0.8: pip install trl transformers torch — {e}")

        logger.info(f"Loading model for DPO: {self.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Load reference model (frozen copy of base model)
        ref_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Load SFT adapter if provided (chain SFT → DPO)
        if self.adapter_dir and Path(self.adapter_dir).exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter_dir)
            logger.info(f"SFT adapter loaded from: {self.adapter_dir}")

        dpo_adapter_dir = self.output_dir / "dpo_adapter"

        dpo_cfg = DPOConfig(
            output_dir=str(dpo_adapter_dir),
            num_train_epochs=self.dpo_config.get("num_epochs", 1),
            per_device_train_batch_size=self.dpo_config.get("batch_size", 2),
            gradient_accumulation_steps=self.dpo_config.get("grad_accum", 4),
            learning_rate=self.dpo_config.get("learning_rate", 5e-5),
            beta=self.dpo_config.get("beta", 0.1),  # DPO temperature
            logging_steps=10,
            bf16=True,
            remove_unused_columns=False,
        )

        trainer = TRLDPOTrainer(
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            args=dpo_cfg,
            train_dataset=preference_dataset,
        )

        logger.info("Starting DPO training...")
        train_result = trainer.train()
        trainer.save_model(str(dpo_adapter_dir))

        metrics = train_result.metrics
        logger.info(f"DPO training complete — loss: {metrics.get('train_loss', 'N/A')}")

        return {
            "adapter_dir": str(dpo_adapter_dir),
            "final_loss": metrics.get("train_loss"),
            "beta": self.dpo_config.get("beta", 0.1),
            "epochs": self.dpo_config.get("num_epochs", 1),
        }

    @staticmethod
    def generate_preference_data_with_claude(
        prompts: list[str],
        sft_model_responses: list[str],
        output_path: str = "data/preference_data.jsonl",
    ) -> list[dict]:
        """
        Use Claude to generate preference pairs for DPO training.
        Claude generates both 'chosen' (better) and 'rejected' (worse) responses.
        """
        import anthropic
        client = anthropic.Anthropic()

        pairs = []
        for prompt, response in zip(prompts, sft_model_responses):
            # Ask Claude to generate a better version and explain why the original is worse
            judge_prompt = f"""Given this prompt and an AI response, generate:
1. A BETTER response (chosen) that is more helpful, accurate, and well-structured
2. The original response is the REJECTED one

Prompt: {prompt}
Original response (rejected): {response}

Respond with JSON only:
{{
  "chosen": "better response here",
  "rejection_reason": "why the original is worse"
}}"""

            try:
                resp = client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": judge_prompt}]
                )
                import re
                raw = resp.content[0].text.strip()
                m = re.search(r'\{[\s\S]*\}', raw)
                if m:
                    data = json.loads(m.group())
                    pairs.append({
                        "prompt": prompt,
                        "chosen": data["chosen"],
                        "rejected": response,
                    })
            except Exception as e:
                logger.error(f"Preference generation failed: {e}")

        # Save to JSONL
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")

        logger.info(f"Generated {len(pairs)} preference pairs → {output_path}")
        return pairs
