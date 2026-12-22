"""Tests for the agent-loop command line."""
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from agent_loop.cli import PROJECT_ROOT, app

runner = CliRunner()


def test_cli_starts_as_a_module():
    """The file itself runs: it used to be a SyntaxError before any command."""
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "cli.py"), "version"],
        capture_output=True,
        text=True,
        timeout=60
    )
    
    assert result.returncode == 0, result.stderr
    assert "Agent Loop CLI" in result.stdout


def test_mix_datasets_dedupes_and_splits(tmp_path: Path):
    """The documented `mix-datasets *.jsonl --out-dir` call writes train and val sets."""
    dataset = tmp_path / "data.jsonl"
    prompts = [f"prompt {i}" for i in range(10)] + ["prompt 0"]
    dataset.write_text("".join(json.dumps({"prompt": prompt}) + "\n" for prompt in prompts))
    
    result = runner.invoke(
        app, ["training", "mix-datasets", str(dataset), "--out-dir", str(tmp_path / "out")]
    )
    
    assert result.exit_code == 0, result.output
    train = (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    val = (tmp_path / "out" / "val.jsonl").read_text().splitlines()
    assert (len(train), len(val)) == (8, 2)
    assert {json.loads(line)["prompt"] for line in train + val} == set(prompts)


def test_finetune_refuses_a_missing_dataset(tmp_path: Path):
    """Fine-tuning stops with a clear message before starting any process."""
    with patch("agent_loop.cli.subprocess.run") as run:
        result = runner.invoke(
            app, ["training", "finetune", "--data", str(tmp_path / "missing.jsonl")]
        )
    
    assert result.exit_code == 1
    assert "Dataset file not found" in result.output
    run.assert_not_called()


def test_serve_runs_the_api_in_the_same_process():
    """Stopping the command must stop the server, so no child process is started."""
    with patch("agent_loop.cli.uvicorn.run") as run:
        result = runner.invoke(app, ["inference", "serve", "--host", "127.0.0.1", "--port", "9000"])
    
    assert result.exit_code == 0, result.output
    assert run.call_args.args == ("agent_loop.models.inference.app:app",)
    assert run.call_args.kwargs["host"] == "127.0.0.1"
    assert run.call_args.kwargs["port"] == 9000
