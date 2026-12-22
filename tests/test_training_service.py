"""Tests of the training service with real processes standing in for the training script.

The scripts below take the options of qlora_finetune.py and write the same files. No
model is trained: that needs a GPU.
"""
import asyncio
import json
import sys
import time

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from agent_loop.models.core.settings import Settings
from agent_loop.models.inference.api import app
from agent_loop.models.inference.routers.training import router as training_router
from agent_loop.models.inference.services.dependencies import get_training_service
from agent_loop.models.inference.services.training import TrainingService

SCRIPT_HEADER = """
import json, sys, time
options = dict(option.lstrip("-").partition("=")[::2] for option in sys.argv[1:])
def progress(step, total, **metrics):
    with open(options["progress-file"], "a") as f:
        f.write(json.dumps({"step": step, "total_steps": total, "epoch": step / total, "metrics": metrics}) + "\\n")
print("options", json.dumps(options), flush=True)
"""
SUCCEEDS = 'progress(1, 2, loss=2.5)\nprogress(2, 2, loss=1.25)\nprint("saved")'
FAILS = 'print("CUDA is not available")\nsys.exit(3)'
RUNS_FOREVER = 'progress(1, 4, loss=2.0)\ntime.sleep(600)'


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"messages": []}\n')
    return str(path)


@pytest_asyncio.fixture
async def service(tmp_path):
    """Service with a short poll, writing its jobs in a temporary directory."""
    async with httpx.AsyncClient() as http_client:
        training_service = TrainingService(http_client, jobs_dir=tmp_path / "jobs")
        training_service.poll_interval = 0.05
        yield training_service
        await training_service.cleanup()


@pytest_asyncio.fixture
async def api(service):
    """The training API on that service."""
    training_app = FastAPI()
    training_app.include_router(training_router)
    training_app.dependency_overrides[get_training_service] = lambda: service
    transport = httpx.ASGITransport(app=training_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def use_script(service, tmp_path, body):
    script = tmp_path / "train.py"
    script.write_text(SCRIPT_HEADER + body)
    service.command = [sys.executable, str(script)]


async def wait_for(condition, timeout=20.0):
    """Wait until an async condition returns something true, and return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = await condition()
        if result:
            return result
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met in time")


@pytest.mark.asyncio
async def test_job_reports_what_the_process_did(api, service, tmp_path, dataset):
    """Status, metrics and logs come from the process; they used to be made up."""
    use_script(service, tmp_path, SUCCEEDS)
    submitted = await api.post("/training/train", json={
        "base_model": "gemma:3n-e2b",
        "dataset_path": dataset,
        "training_config": {"epochs": 1, "learning_rate": 0.0002, "lora_r": 8}
    })
    
    # httpx returns once the background task is over
    assert submitted.status_code == 202
    assert submitted.json()["websocket_url"] is None
    job_id = submitted.json()["job_id"]
    
    status = (await api.get(f"/training/train/{job_id}/status")).json()
    assert status["status"] == "completed"
    assert status["metrics"] == {"loss": 1.25}
    assert status["progress"]["current_step"] == 2
    assert status["progress"]["progress_percentage"] == 100.0
    
    # The clock stops with the job
    again = (await api.get(f"/training/train/{job_id}/status")).json()
    assert again["timing"] == status["timing"]
    
    logs = (await api.get(status["logs_url"])).json()
    assert logs["total_entries"] == 2
    assert logs["logs"][-1] == "saved"
    options = json.loads(logs["logs"][0].removeprefix("options "))
    assert options["model-config"] == "gemma-3n-e2b"
    assert options["data"] == dataset
    assert options["num-epochs"] == "1"
    assert options["lora-r"] == "8"
    
    last_only = (await api.get(f"{status['logs_url']}?limit=1")).json()
    assert last_only["logs"] == ["saved"]


@pytest.mark.asyncio
async def test_failed_process_is_a_failed_job(api, service, tmp_path, dataset):
    """The simulation always succeeded: a crash is now visible, with its reason."""
    use_script(service, tmp_path, FAILS)
    submitted = await api.post(
        "/training/train", json={"base_model": "gemma:3n-e2b", "dataset_path": dataset}
    )
    
    status = (await api.get(f"/training/train/{submitted.json()['job_id']}/status")).json()
    assert status["status"] == "failed"
    assert "code 3: CUDA is not available" in status["error_message"]
    assert status["metrics"] is None


@pytest.mark.asyncio
async def test_cancel_stops_the_process(api, service, tmp_path, dataset):
    """Cancelling ends the process at once, and the job stays cancelled."""
    use_script(service, tmp_path, RUNS_FOREVER)
    submission = asyncio.create_task(api.post(
        "/training/train", json={"base_model": "gemma:3n-e2b", "dataset_path": dataset}
    ))
    
    async def running_job():
        jobs = (await api.get("/training/jobs?status=running")).json()["jobs"]
        if jobs:
            status = (await api.get(f"/training/train/{jobs[0]['job_id']}/status")).json()
            return status if status["progress"] else None
    
    status = await wait_for(running_job)
    assert status["progress"]["progress_percentage"] == 25.0
    
    url = f"/training/train/{status['job_id']}"
    assert (await api.delete(url)).status_code == 200
    await asyncio.wait_for(submission, timeout=20)  # over long before the 600 s sleep
    
    assert (await api.get(f"{url}/status")).json()["status"] == "cancelled"
    assert (await api.delete(url)).status_code == 400


@pytest.mark.asyncio
async def test_shutdown_stops_running_jobs(service, tmp_path, dataset, api):
    """Stopping the API does not leave a training process behind."""
    use_script(service, tmp_path, RUNS_FOREVER)
    submission = asyncio.create_task(api.post(
        "/training/train", json={"base_model": "gemma:3n-e2b", "dataset_path": dataset}
    ))
    
    async def running():
        return (await api.get("/training/jobs?status=running")).json()["jobs"]
    
    await wait_for(running)
    await asyncio.wait_for(service.cleanup(), timeout=20)
    await asyncio.wait_for(submission, timeout=20)


@pytest.mark.asyncio
@pytest.mark.parametrize("training_config, message", [
    ({"epochs": 0}, "'epochs' must be a positive number"),
    ({"learning_rate": "--help"}, "'learning_rate' must be a positive number"),
    ({"epoch": 3}, "unknown training_config key 'epoch'"),
])
async def test_invalid_config_is_refused(api, service, dataset, training_config, message):
    """A value the script would ignore or choke on is refused before any process starts."""
    response = await api.post("/training/train", json={
        "base_model": "gemma:3n-e2b",
        "dataset_path": dataset,
        "training_config": training_config
    })
    
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert service.jobs == {}


@pytest.mark.asyncio
async def test_training_api_is_off_by_default(test_client):
    """It starts GPU jobs and the API has no authentication: it must be asked for."""
    assert Settings.model_fields["training_api_enabled"].default is False
    if not Settings().training_api_enabled:
        assert (await test_client.get("/training/jobs")).status_code == 404
        assert "/training/jobs" not in app.openapi()["paths"]
