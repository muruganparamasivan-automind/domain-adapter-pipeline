"""
Model Exporter
Merges LoRA adapter into base model and exports:
- Full merged model (for inference)
- GGUF format (for llama.cpp / Ollama)
- HuggingFace Hub push
"""

import json
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelExporter:
    def __init__(self, config: dict, output_dir: Path):
        self.config = config
        self.output_dir = output_dir
        self.adapter_dir = output_dir / "lora_adapter"
        self.merged_dir = output_dir / "merged_model"
        self.gguf_dir = output_dir / "gguf"

    def export(self) -> dict:
        """Merge LoRA adapter into base model and save."""
        if not self.adapter_dir.exists():
            return {"skipped": True, "reason": "No LoRA adapter found"}

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel

            model_name = self.config["base_model"]
            logger.info(f"Loading base model for merge: {model_name}")

            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="cpu",  # CPU for merging
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )

            logger.info("Merging LoRA adapter into base model...")
            model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
            merged_model = model.merge_and_unload()

            self.merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(self.merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(self.merged_dir))

            # Save model card
            self._save_model_card()

            logger.info(f"Merged model saved to: {self.merged_dir}")

            result = {
                "merged_dir": str(self.merged_dir),
                "export_format": "safetensors",
                "success": True,
            }

            # Optional GGUF export
            if self.config.get("export_gguf"):
                try:
                    gguf_result = self._export_gguf()
                    result["gguf"] = gguf_result
                except Exception as e:
                    result["gguf"] = {"error": str(e)}

            return result

        except Exception as e:
            logger.error(f"Export failed: {e}")
            return {"success": False, "error": str(e)}

    def push_to_hub(self, repo_id: str) -> dict:
        """Push merged model to HuggingFace Hub."""
        if not self.merged_dir.exists():
            return {"success": False, "error": "No merged model to push"}

        try:
            from huggingface_hub import HfApi
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_token = self.config.get("hf_token") or __import__("os").getenv("HF_TOKEN")
            if not hf_token:
                return {"success": False, "error": "HF_TOKEN not set"}

            api = HfApi(token=hf_token)
            logger.info(f"Pushing to HuggingFace Hub: {repo_id}")

            # Create repo if needed
            api.create_repo(repo_id=repo_id, exist_ok=True, private=self.config.get("private_repo", False))

            # Upload model files
            api.upload_folder(
                folder_path=str(self.merged_dir),
                repo_id=repo_id,
                token=hf_token,
            )

            hub_url = f"https://huggingface.co/{repo_id}"
            logger.info(f"Model pushed to: {hub_url}")
            return {"success": True, "repo_id": repo_id, "url": hub_url}

        except Exception as e:
            logger.error(f"Hub push failed: {e}")
            return {"success": False, "error": str(e)}

    def _export_gguf(self) -> dict:
        """Convert merged model to GGUF format for llama.cpp/Ollama."""
        import subprocess
        import sys
        self.gguf_dir.mkdir(parents=True, exist_ok=True)
        quant = self.config.get("gguf_quantization", "q4_k_m")
        output_file = self.gguf_dir / f"model-{quant}.gguf"

        # Try using llama.cpp convert script
        result = subprocess.run([
            sys.executable, "-m", "llama_cpp.convert",
            str(self.merged_dir),
            "--outfile", str(output_file),
            "--outtype", quant,
        ], capture_output=True, text=True)

        if result.returncode == 0:
            return {"path": str(output_file), "quantization": quant, "success": True}
        else:
            return {"error": result.stderr[:500], "success": False}

    def _save_model_card(self):
        """Generate a HuggingFace model card."""
        config = self.config
        card = f"""---
base_model: {config['base_model']}
tags:
  - lora
  - fine-tuned
  - domain-adapter
  - peft
license: apache-2.0
---

# Fine-tuned: {config['base_model'].split('/')[-1]}

Fine-tuned using [domain-adapter-pipeline](https://github.com/muruganparamasivan-automind/domain-adapter-pipeline).

## Training Details

| Parameter | Value |
|---|---|
| Base Model | `{config['base_model']}` |
| LoRA Rank | {config.get('lora', {}).get('r', 16)} |
| LoRA Alpha | {config.get('lora', {}).get('lora_alpha', 32)} |
| Learning Rate | {config.get('training', {}).get('learning_rate', 2e-4)} |
| Epochs | {config.get('training', {}).get('num_train_epochs', 3)} |
| Quantization | {config.get('quantization', '4bit')} |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "YOUR_HF_REPO_ID",
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("YOUR_HF_REPO_ID")

inputs = tokenizer("Your prompt here", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Training Pipeline

Built with [domain-adapter-pipeline](https://github.com/muruganparamasivan-automind/domain-adapter-pipeline) by Murugan Paramasivan.
"""
        with open(self.merged_dir / "README.md", "w") as f:
            f.write(card)
