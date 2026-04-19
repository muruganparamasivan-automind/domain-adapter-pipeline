# Domain Adapter Pipeline

> End-to-end LLM fine-tuning pipeline — data prep, LoRA training, DPO alignment, evaluation, GGUF export, and HuggingFace Hub push. Supports all major open-source LLMs.

[![CI](https://github.com/muruganparamasivan-automind/domain-adapter-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/muruganparamasivan-automind/domain-adapter-pipeline/actions)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-FFD21E)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Supported Models

| Family | Models |
|---|---|
| **Llama 3** | Meta-Llama-3.1-8B, 8B-Instruct, 70B |
| **Mistral** | Mistral-7B-v0.3, Instruct, Mixtral-8x7B |
| **Phi-3** | Phi-3-mini-4k, Phi-3-medium-4k |
| **Gemma 2** | gemma-2-2b, gemma-2-9b, gemma-2-9b-it |
| **Qwen 2.5** | Qwen2.5-7B-Instruct, 14B-Instruct |
| **TinyLlama** | TinyLlama-1.1B (for quick experiments) |
| **Any HF model** | Any causal LM on HuggingFace Hub |

---

## Pipeline Stages

```
Input Data (JSONL / HF Dataset / CSV)
    │
    ▼
┌─────────────────────────────────────────┐
│  Stage 1: Data Preparation              │
│  • Auto-detect format (Alpaca/ShareGPT/ │
│    ChatML/raw text/Q&A/prompt-completion)│
│  • Apply model-specific prompt template │
│  • Train/eval split + shuffle           │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Stage 2: LoRA Fine-Tuning              │
│  • QLoRA (4-bit) or LoRA (bf16)         │
│  • Unsloth (2x faster) or PEFT fallback │
│  • SFTTrainer with packing              │
│  • Cosine LR schedule + warmup          │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Stage 3: DPO Alignment (optional)      │
│  • Direct Preference Optimization       │
│  • Claude generates preference pairs    │
│  • Chains from SFT adapter              │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Stage 4: Evaluation                    │
│  • Perplexity on held-out eval set      │
│  • Claude-as-judge quality scoring      │
│  • Before/after comparison              │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Stage 5: Export & Deploy               │
│  • Merge LoRA → full model              │
│  • GGUF conversion (for Ollama/llama.cpp│
│  • HuggingFace Hub push with model card │
└─────────────────────────────────────────┘
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/muruganparamasivan-automind/domain-adapter-pipeline.git
cd domain-adapter-pipeline
pip install -r requirements.txt
cp .env.example .env   # Add ANTHROPIC_API_KEY and HF_TOKEN
```

### 2. Quick experiment (TinyLlama, no GPU needed with CPU)

```bash
python main.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dataset data/sample_train.jsonl \
  --epochs 1 \
  --quantization 4bit
```

### 3. Fine-tune Mistral on a HuggingFace dataset

```bash
python main.py \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --hf-dataset tatsu-lab/alpaca \
  --max-samples 5000 \
  --epochs 3 \
  --lora-r 32 \
  --push-to-hub myusername/mistral-alpaca
```

### 4. Generate synthetic training data with Claude

```bash
python main.py --generate-data \
  --domain "legal document analysis" \
  --task "extract key clauses and obligations from contracts" \
  --samples 200 \
  --dataset data/legal_train.jsonl
```

### 5. Use a config file (recommended for production)

```bash
python main.py --config configs/medical_qa.json
```

### 6. REST API

```bash
uvicorn src.api.app:app --reload --port 8004

# Start a training job
curl -X POST http://localhost:8004/train \
  -H "Content-Type: application/json" \
  -d '{
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "hf_dataset": "tatsu-lab/alpaca",
    "max_samples": 1000,
    "push_to_hub": false
  }'
```

---

## Data Formats Supported

The pipeline auto-detects and handles all common formats:

```jsonl
// Alpaca format
{"instruction": "Explain LoRA", "input": "", "output": "LoRA is..."}

// ShareGPT / conversation format
{"conversations": [{"from": "human", "value": "Hello"}, {"from": "gpt", "value": "Hi!"}]}

// Simple Q&A
{"question": "What is ML?", "answer": "Machine learning is..."}

// Prompt-completion
{"prompt": "The capital of France is", "completion": " Paris."}

// Chat messages (OpenAI format)
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}

// Raw text (for causal LM pretraining)
{"text": "Fine-tuning is the process of adapting a pretrained model..."}
```

---

## Configuration

```json
{
  "base_model": "mistralai/Mistral-7B-Instruct-v0.3",
  "hf_dataset": "tatsu-lab/alpaca",
  "quantization": "4bit",
  "lora": {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"]
  },
  "training": {
    "num_train_epochs": 3,
    "learning_rate": 2e-4,
    "max_seq_length": 2048,
    "per_device_train_batch_size": 4
  },
  "push_to_hub": true,
  "hub_model_id": "myuser/my-fine-tuned-model"
}
```

---

## Project Structure

```
domain-adapter-pipeline/
├── main.py                        # CLI entry point
├── src/
│   ├── training/
│   │   ├── pipeline.py            # Main orchestrator (5 stages)
│   │   ├── lora_trainer.py        # LoRA/QLoRA training (Unsloth + PEFT)
│   │   └── dpo_trainer.py         # DPO alignment training
│   ├── data/
│   │   └── preparer.py            # Multi-format data loader + formatter
│   ├── evaluation/
│   │   └── evaluator.py           # Perplexity + Claude-as-judge eval
│   ├── export/
│   │   └── exporter.py            # Merge + GGUF + HuggingFace Hub push
│   └── api/
│       └── app.py                 # FastAPI job management
├── configs/
│   ├── medical_qa.json            # Medical Q&A fine-tuning config
│   └── customer_support.json      # Customer support chatbot config
├── data/
│   └── sample_train.jsonl         # Sample training data
└── tests/
```

---

## Roadmap

- [ ] W&B / MLflow experiment tracking integration
- [ ] Multi-GPU training with DeepSpeed ZeRO
- [ ] ORPO (Odds Ratio Preference Optimization)
- [ ] Streamlit training dashboard with live loss curves
- [ ] Modal / RunPod cloud training launcher
- [ ] Automated hyperparameter search with Optuna

---

## Author

Built by [Murugan Paramasivan](https://github.com/muruganparamasivan-automind) — AI/Agentic AI Solution Leader

---

## License

MIT License
