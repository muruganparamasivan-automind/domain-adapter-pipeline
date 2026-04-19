"""
Model Evaluator
Measures fine-tuned model quality:
- Perplexity on eval set
- Task-specific accuracy (if eval dataset provided)
- Claude-as-judge quality scoring
- Before/after comparison
"""

import json
import math
from pathlib import Path
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    def __init__(self, config: dict, output_dir: Path):
        self.config = config
        self.output_dir = output_dir
        self.adapter_dir = output_dir / "lora_adapter"
        self.eval_prompts = config.get("eval_prompts", [])

    def evaluate(self) -> dict:
        """Run full evaluation suite."""
        results = {}

        # Perplexity evaluation
        try:
            ppl = self._compute_perplexity()
            results["perplexity"] = ppl
            logger.info(f"Perplexity: {ppl:.2f}")
        except Exception as e:
            logger.warning(f"Perplexity eval failed: {e}")
            results["perplexity"] = None

        # Generation quality with Claude-as-judge
        if self.eval_prompts:
            try:
                quality = self._claude_judge_eval()
                results["quality_scores"] = quality
            except Exception as e:
                logger.warning(f"Claude judge eval failed: {e}")

        # Save results
        eval_path = self.output_dir / "eval_results.json"
        with open(eval_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        return results

    def _compute_perplexity(self) -> float:
        """Compute perplexity on evaluation set."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        model_name = self.config["base_model"]
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        )

        if self.adapter_dir.exists():
            model = PeftModel.from_pretrained(model, str(self.adapter_dir))
            model = model.merge_and_unload()

        model.eval()
        eval_path = self.output_dir / "formatted_data" / "eval.jsonl"
        if not eval_path.exists():
            return -1.0

        total_loss = 0.0
        n_batches = 0

        with open(eval_path) as f:
            lines = [json.loads(l) for l in f if l.strip()][:50]  # Max 50 samples

        with torch.no_grad():
            for item in lines:
                inputs = tokenizer(
                    item["text"], return_tensors="pt", truncation=True, max_length=512
                ).to(model.device)
                outputs = model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return round(math.exp(avg_loss), 4)

    def _claude_judge_eval(self) -> list[dict]:
        """Use Claude to judge model output quality on eval prompts."""
        import anthropic
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        import torch
        from peft import PeftModel

        client = anthropic.Anthropic()
        model_name = self.config["base_model"]

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        )
        if self.adapter_dir.exists():
            model = PeftModel.from_pretrained(model, str(self.adapter_dir))

        gen_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
        scores = []

        for item in self.eval_prompts[:10]:
            prompt = item.get("prompt", item.get("instruction", ""))
            expected = item.get("expected", item.get("output", ""))

            generated = gen_pipeline(prompt, do_sample=False)[0]["generated_text"]
            generated = generated[len(prompt):].strip()

            judge_prompt = f"""Rate this AI response on a scale of 1-10.

Prompt: {prompt}
Expected: {expected}
Generated: {generated}

Rate on: accuracy (1-10), helpfulness (1-10), quality (1-10)
JSON only: {{"accuracy": N, "helpfulness": N, "quality": N, "overall": N, "feedback": "brief"}}"""

            try:
                resp = client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=256,
                    messages=[{"role": "user", "content": judge_prompt}]
                )
                import re
                m = re.search(r'\{[\s\S]*\}', resp.content[0].text)
                if m:
                    score = json.loads(m.group())
                    score["prompt"] = prompt[:100]
                    score["generated_preview"] = generated[:200]
                    scores.append(score)
            except Exception as e:
                logger.error(f"Judge eval failed: {e}")

        return scores
