"""Tests of the QLoRA script parts that need neither a GPU nor a model."""
import json
import subprocess
import sys
from types import SimpleNamespace

from agent_loop.models.inference.services.training import TRAINING_OPTIONS
from agent_loop.models.training.qlora.qlora_config import QLoRAConfig


def test_script_starts_and_accepts_the_api_options(tmp_path):
    """It was a SyntaxError. --dry-run stops before loading the model."""
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"messages": []}\n')
    
    result = subprocess.run(
        [
            sys.executable, "-m", "agent_loop.models.training.qlora.qlora_finetune",
            f"--data={dataset}", f"--output-dir={tmp_path}", "--dry-run", "--no-wandb",
            f"--progress-file={tmp_path / 'progress.jsonl'}",
            *(f"{option}=1" for option in TRAINING_OPTIONS.values()),
        ],
        capture_output=True,
        text=True,
        timeout=120
    )
    
    assert result.returncode == 0, result.stderr
    assert "DRY RUN" in result.stderr


def test_epochs_replace_the_number_of_steps():
    """5 examples, batches of 2 accumulated twice: 2 steps per epoch."""
    config = QLoRAConfig(per_device_train_batch_size=2, gradient_accumulation_steps=2)
    
    assert config.total_steps(5) == config.max_steps
    config.num_train_epochs = 3
    assert config.total_steps(5) == 6


def test_progress_file_holds_the_numeric_metrics(tmp_path):
    """One JSON line per log event of the trainer."""
    from agent_loop.models.training.qlora.qlora_finetune import ProgressFileCallback
    
    path = tmp_path / "progress.jsonl"
    state = SimpleNamespace(global_step=10, max_steps=40, epoch=0.25)
    ProgressFileCallback(str(path)).on_log(None, state, None, logs={"loss": 1.5, "note": "text"})
    
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"step": 10, "total_steps": 40, "epoch": 0.25, "metrics": {"loss": 1.5}}
    ]
