"""
Data Preparer
Loads, validates, formats, and splits training data.
Supports: JSONL, JSON, CSV, HuggingFace datasets, Alpaca, ShareGPT, ChatML formats.
"""

import json
import os
import random
from pathlib import Path
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Prompt templates for different model families
PROMPT_TEMPLATES = {
    "alpaca": (
        "### Instruction:\n{instruction}\n\n"
        "### Input:\n{input}\n\n" if "{input}" else ""
        "### Response:\n{output}"
    ),
    "chatml": "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>",
    "llama3": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n{assistant}<|eot_id|>",
    "mistral": "[INST] {system}\n{user} [/INST] {assistant}",
    "phi3": "<|system|>\n{system}<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n{assistant}<|end|>",
    "gemma": "<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n{assistant}<end_of_turn>",
    "qwen": "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>",
    "raw": "{text}",
}

FAMILY_TO_TEMPLATE = {
    "llama": "llama3",
    "mistral": "mistral",
    "mixtral": "mistral",
    "phi": "phi3",
    "gemma": "gemma",
    "qwen": "qwen",
    "default": "chatml",
}


class DataPreparer:
    def __init__(self, config: dict):
        self.config = config
        self.dataset_path = config.get("dataset_path", "data/train.jsonl")
        self.eval_split = config.get("eval_split", 0.1)
        self.max_samples = config.get("max_samples", None)
        self.seed = config.get("seed", 42)
        self.data_format = config.get("data_format", "auto")
        self.model_family = self._get_model_family()
        self.template = PROMPT_TEMPLATES.get(
            FAMILY_TO_TEMPLATE.get(self.model_family, "default"),
            PROMPT_TEMPLATES["chatml"]
        )

    def _get_model_family(self) -> str:
        model = self.config.get("base_model", "").lower()
        for family in ["llama", "mistral", "mixtral", "phi", "gemma", "qwen"]:
            if family in model:
                return family
        return "default"

    def prepare(self) -> dict:
        """Load, format, and split dataset. Returns HuggingFace datasets."""
        raw_data = self._load_raw_data()
        if not raw_data:
            raise ValueError(f"No data loaded from: {self.dataset_path}")

        logger.info(f"Loaded {len(raw_data)} raw samples")

        # Format to text
        formatted = self._format_data(raw_data)
        logger.info(f"Formatted {len(formatted)} samples using {self.model_family} template")

        # Shuffle and limit
        random.seed(self.seed)
        random.shuffle(formatted)
        if self.max_samples:
            formatted = formatted[:self.max_samples]

        # Split
        n_eval = max(1, int(len(formatted) * self.eval_split))
        train_data = formatted[n_eval:]
        eval_data = formatted[:n_eval]

        # Convert to HuggingFace datasets
        train_dataset = self._to_hf_dataset(train_data)
        eval_dataset = self._to_hf_dataset(eval_data)

        # Save formatted data
        output_dir = Path(self.config.get("output_dir", "outputs")) / "formatted_data"
        output_dir.mkdir(parents=True, exist_ok=True)
        self._save_jsonl(train_data, output_dir / "train.jsonl")
        self._save_jsonl(eval_data, output_dir / "eval.jsonl")

        return {
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "train_samples": len(train_data),
            "eval_samples": len(eval_data),
            "model_family": self.model_family,
            "template_used": FAMILY_TO_TEMPLATE.get(self.model_family, "default"),
        }

    def _load_raw_data(self) -> list[dict]:
        """Load data from file or HuggingFace Hub."""
        path = Path(self.dataset_path)

        # HuggingFace dataset
        if not path.exists() or self.config.get("hf_dataset"):
            try:
                from datasets import load_dataset
                ds_name = self.config.get("hf_dataset") or self.dataset_path
                ds = load_dataset(ds_name, split="train")
                return [dict(item) for item in ds]
            except Exception as e:
                logger.error(f"HF dataset load failed: {e}")
                return []

        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with open(path) as f:
                return [json.loads(line) for line in f if line.strip()]
        elif suffix == ".json":
            with open(path) as f:
                data = json.load(f)
                return data if isinstance(data, list) else [data]
        elif suffix == ".csv":
            import csv
            with open(path) as f:
                return list(csv.DictReader(f))
        else:
            logger.error(f"Unsupported format: {suffix}")
            return []

    def _format_data(self, raw_data: list[dict]) -> list[dict]:
        """Convert raw data to model-specific prompt format."""
        formatted = []
        for item in raw_data:
            try:
                text = self._format_item(item)
                if text and len(text.strip()) > 10:
                    formatted.append({"text": text})
            except Exception as e:
                logger.debug(f"Skipping malformed item: {e}")
        return formatted

    def _format_item(self, item: dict) -> str:
        """Format a single data item to text."""
        # Already formatted text
        if "text" in item:
            return item["text"]

        system = item.get("system", "You are a helpful AI assistant.")

        # ShareGPT / conversation format
        if "conversations" in item:
            msgs = item["conversations"]
            parts = [f"<|system|>\n{system}"]
            for msg in msgs:
                role = msg.get("from", msg.get("role", ""))
                content = msg.get("value", msg.get("content", ""))
                if role in ("human", "user"):
                    parts.append(f"<|user|>\n{content}")
                elif role in ("gpt", "assistant"):
                    parts.append(f"<|assistant|>\n{content}")
            return "\n".join(parts)

        # Alpaca format
        if "instruction" in item:
            user = item["instruction"]
            if item.get("input"):
                user = f"{user}\n\nInput: {item['input']}"
            assistant = item.get("output", item.get("response", ""))
            return self._apply_template(system, user, assistant)

        # Simple Q&A
        if "question" in item and "answer" in item:
            return self._apply_template(system, item["question"], item["answer"])

        # Prompt-completion
        if "prompt" in item and "completion" in item:
            return self._apply_template(system, item["prompt"], item["completion"])

        # Chat messages list
        if "messages" in item:
            msgs = item["messages"]
            sys_msg = next((m["content"] for m in msgs if m.get("role") == "system"), system)
            parts = []
            for msg in msgs:
                if msg["role"] == "user":
                    parts.append(f"<|user|>\n{msg['content']}")
                elif msg["role"] == "assistant":
                    parts.append(f"<|assistant|>\n{msg['content']}")
            return f"<|system|>\n{sys_msg}\n" + "\n".join(parts)

        # Fallback: join all string values
        text_parts = [str(v) for v in item.values() if isinstance(v, str) and v]
        return " ".join(text_parts)

    def _apply_template(self, system: str, user: str, assistant: str) -> str:
        family = self.model_family
        t = FAMILY_TO_TEMPLATE.get(family, "default")
        template = PROMPT_TEMPLATES.get(t, PROMPT_TEMPLATES["chatml"])
        return template.format(system=system, user=user, assistant=assistant)

    def _to_hf_dataset(self, data: list[dict]):
        """Convert list of dicts to HuggingFace Dataset."""
        try:
            from datasets import Dataset
            return Dataset.from_list(data)
        except ImportError:
            logger.warning("datasets not installed — returning raw list")
            return data

    def _save_jsonl(self, data: list[dict], path: Path):
        with open(path, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")


class DatasetGenerator:
    """Generate synthetic fine-tuning data using Claude."""

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()

    def generate(
        self,
        domain: str,
        task_description: str,
        num_samples: int = 100,
        output_path: str = "data/synthetic_train.jsonl",
        examples: Optional[list] = None,
    ) -> list[dict]:
        """Generate synthetic instruction-following data for a domain."""
        logger.info(f"Generating {num_samples} samples for domain: {domain}")

        example_str = ""
        if examples:
            example_str = "\n\nExamples:\n" + "\n".join(
                f"- Instruction: {e.get('instruction', '')}\n  Response: {e.get('response', '')}"
                for e in examples[:3]
            )

        samples = []
        batch_size = 10
        for batch_start in range(0, num_samples, batch_size):
            batch_n = min(batch_size, num_samples - batch_start)
            prompt = f"""Generate {batch_n} diverse instruction-following training samples for this domain and task:

Domain: {domain}
Task: {task_description}{example_str}

Requirements:
- Each sample must be realistic and high quality
- Vary the complexity (simple to complex)
- Include edge cases and nuanced scenarios
- Instructions should be clear and specific
- Responses should be comprehensive and accurate

Return ONLY a JSON array with {batch_n} objects:
[
  {{
    "instruction": "user instruction/question",
    "input": "optional additional context or empty string",
    "output": "ideal assistant response"
  }}
]"""

            try:
                resp = self.client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=4096,
                    messages=[{"role": "user", "content": prompt}]
                )
                import re
                raw = resp.content[0].text.strip()
                m = re.search(r'\[[\s\S]*\]', raw)
                if m:
                    batch = json.loads(m.group())
                    samples.extend(batch)
                    logger.info(f"  Generated batch: {len(batch)} samples ({len(samples)}/{num_samples})")
            except Exception as e:
                logger.error(f"Batch generation failed: {e}")

        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

        logger.info(f"Saved {len(samples)} samples to {output_path}")
        return samples
