"""Tests for Domain Adapter Pipeline"""
import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestDataPreparer:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.config = {
            "base_model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "dataset_path": os.path.join(self.tmp, "train.jsonl"),
            "output_dir": os.path.join(self.tmp, "output"),
            "eval_split": 0.2,
            "seed": 42,
        }

    def _write_samples(self, n=10):
        with open(self.config["dataset_path"], "w") as f:
            for i in range(n):
                f.write(json.dumps({"instruction": f"Question {i}", "input": "", "output": f"Answer {i}"}) + "\n")

    def test_load_jsonl(self):
        from src.data.preparer import DataPreparer
        self._write_samples(10)
        prep = DataPreparer(self.config)
        raw = prep._load_raw_data()
        assert len(raw) == 10

    def test_format_alpaca(self):
        from src.data.preparer import DataPreparer
        prep = DataPreparer(self.config)
        item = {"instruction": "What is AI?", "input": "", "output": "AI is artificial intelligence."}
        text = prep._format_item(item)
        assert "What is AI?" in text
        assert "AI is artificial intelligence." in text

    def test_format_sharegpt(self):
        from src.data.preparer import DataPreparer
        prep = DataPreparer(self.config)
        item = {"conversations": [{"from": "human", "value": "Hello"}, {"from": "gpt", "value": "Hi there!"}]}
        text = prep._format_item(item)
        assert "Hello" in text
        assert "Hi there!" in text

    def test_format_raw_text(self):
        from src.data.preparer import DataPreparer
        prep = DataPreparer(self.config)
        item = {"text": "This is raw training text for causal LM."}
        text = prep._format_item(item)
        assert text == "This is raw training text for causal LM."

    def test_model_family_detection(self):
        from src.data.preparer import DataPreparer
        for model, expected_family in [
            ("meta-llama/Meta-Llama-3.1-8B", "llama"),
            ("mistralai/Mistral-7B-v0.3", "mistral"),
            ("google/gemma-2-9b", "gemma"),
            ("microsoft/Phi-3-mini-4k-instruct", "phi"),
            ("Qwen/Qwen2.5-7B-Instruct", "qwen"),
        ]:
            cfg = {**self.config, "base_model": model}
            prep = DataPreparer(cfg)
            assert prep.model_family == expected_family, f"Expected {expected_family} for {model}"

    def test_train_eval_split(self):
        from src.data.preparer import DataPreparer
        self._write_samples(20)
        prep = DataPreparer(self.config)
        raw = prep._load_raw_data()
        formatted = prep._format_data(raw)
        n_eval = max(1, int(len(formatted) * 0.2))
        assert n_eval == 4  # 20% of 20


class TestSupportedModels:
    def test_all_models_have_required_fields(self):
        from src.training.pipeline import SUPPORTED_MODELS
        for model, config in SUPPORTED_MODELS.items():
            assert "family" in config, f"{model} missing 'family'"
            assert "params" in config, f"{model} missing 'params'"
            assert "ctx" in config, f"{model} missing 'ctx'"

    def test_model_families(self):
        from src.training.pipeline import SUPPORTED_MODELS
        families = {c["family"] for c in SUPPORTED_MODELS.values()}
        expected = {"llama", "mistral", "mixtral", "phi", "gemma", "qwen"}
        assert expected.issubset(families)


class TestPromptTemplates:
    def test_all_templates_have_placeholders(self):
        from src.data.preparer import PROMPT_TEMPLATES
        templates_with_vars = ["chatml", "llama3", "mistral", "phi3", "gemma", "qwen"]
        for name in templates_with_vars:
            assert name in PROMPT_TEMPLATES
            t = PROMPT_TEMPLATES[name]
            assert "{user}" in t or "{instruction}" in t
            assert "{assistant}" in t or "{output}" in t
