"""
Domain Adapter Pipeline — FastAPI Backend
Launch and monitor fine-tuning jobs via REST API.
"""

import uuid
import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor

from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Domain Adapter Pipeline API",
    description="Fine-tune any HuggingFace LLM with LoRA + DPO via REST API",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

executor = ThreadPoolExecutor(max_workers=2)
jobs: dict = {}


class TrainRequest(BaseModel):
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    dataset_path: str = "data/train.jsonl"
    hf_dataset: Optional[str] = None
    output_dir: Optional[str] = None
    quantization: str = "4bit"
    max_samples: Optional[int] = None
    eval_split: float = 0.1
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    hf_token: Optional[str] = None
    lora: Optional[dict] = None
    training: Optional[dict] = None
    run_eval: bool = True
    export_gguf: bool = False


class GenerateDataRequest(BaseModel):
    domain: str
    task_description: str
    num_samples: int = 50
    output_path: str = "data/synthetic_train.jsonl"
    examples: Optional[list] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "Domain Adapter Pipeline"}


@app.get("/models")
def list_models():
    from src.training.pipeline import SUPPORTED_MODELS
    return {"models": SUPPORTED_MODELS}


@app.post("/train")
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """Start an async fine-tuning job."""
    job_id = str(uuid.uuid4())[:8]
    config = request.dict(exclude_none=True)
    config.setdefault("output_dir", f"outputs/job_{job_id}")

    jobs[job_id] = {"status": "queued", "result": None, "error": None, "config": config}

    def run():
        jobs[job_id]["status"] = "running"
        try:
            from src.training.pipeline import TrainingPipeline
            pipeline = TrainingPipeline(**config)
            result = pipeline.run()
            jobs[job_id] = {"status": "complete", "result": result, "error": None}
        except Exception as e:
            jobs[job_id] = {"status": "failed", "result": None, "error": str(e)}
            logger.error(f"Job {job_id} failed: {e}")

    background_tasks.add_task(lambda: executor.submit(run))
    return {"job_id": job_id, "status": "queued", "config": config}


@app.get("/train/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return {"job_id": job_id, **jobs[job_id]}


@app.get("/jobs")
def list_jobs():
    return [{"job_id": k, "status": v["status"]} for k, v in jobs.items()]


@app.post("/generate-data")
async def generate_data(request: GenerateDataRequest, background_tasks: BackgroundTasks):
    """Use Claude to generate synthetic fine-tuning data."""
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "generating", "result": None}

    def run():
        try:
            from src.data.preparer import DatasetGenerator
            gen = DatasetGenerator()
            samples = gen.generate(
                domain=request.domain,
                task_description=request.task_description,
                num_samples=request.num_samples,
                output_path=request.output_path,
                examples=request.examples,
            )
            jobs[job_id] = {"status": "complete", "result": {"samples": len(samples), "path": request.output_path}}
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}

    background_tasks.add_task(lambda: executor.submit(run))
    return {"job_id": job_id, "status": "generating"}


@app.post("/push-to-hub")
def push_to_hub(output_dir: str, repo_id: str, hf_token: Optional[str] = None):
    """Push an existing fine-tuned model to HuggingFace Hub."""
    try:
        config_path = Path(output_dir) / "pipeline_results.json"
        config = {}
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f).get("config", {})
        config["hf_token"] = hf_token

        from src.export.exporter import ModelExporter
        exporter = ModelExporter(config, Path(output_dir))
        result = exporter.push_to_hub(repo_id)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8004, reload=True)
