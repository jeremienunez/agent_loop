"""
Training service for async fine-tuning jobs with proper state management.

This service handles:
- Job queuing and execution with BackgroundTasks
- Real-time status tracking with thread-safe state management
- Integration with the training module for actual fine-tuning, in its own process
- Job logs and progress, read from the files that process writes
- Proper error handling and resource cleanup
"""
import asyncio
import json
import os
import subprocess
import sys
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Any, Tuple

import httpx
import structlog
from fastapi import BackgroundTasks

from agent_loop.models.core.settings import settings
from ..models.schemas import (
    TrainingRequest, 
    TrainingResponse, 
    TrainingStatusResponse,
    TrainingJobsListResponse
)

logger = structlog.get_logger(__name__)

# Names used by Ollama for the models qlora_finetune.py has a configuration for
MODEL_CONFIGS = {
    "gemma:3n-e2b": "gemma-3n-e2b",
    "gemma3n:e2b": "gemma-3n-e2b",
    "gemma-3n-e2b": "gemma-3n-e2b",
    "gemma:3n-e4b": "gemma-3n-e4b",
    "gemma3n:e4b": "gemma-3n-e4b",
    "gemma-3n-e4b": "gemma-3n-e4b",
}

# training_config key -> option of qlora_finetune.py
TRAINING_OPTIONS = {
    "epochs": "--num-epochs",
    "max_steps": "--max-steps",
    "batch_size": "--batch-size",
    "learning_rate": "--learning-rate",
    "lora_r": "--lora-r",
    "lora_alpha": "--lora-alpha",
    "max_seq_length": "--max-seq-length",
}


class JobStatus(str, Enum):
    """Training job status enum."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingJob:
    """Thread-safe training job state container."""
    
    def __init__(self, job_id: str, request: TrainingRequest):
        self.job_id = job_id
        self.request = request
        self.status = JobStatus.QUEUED
        self.created_at = datetime.now(timezone.utc)
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        
        # Progress tracking
        self.current_epoch = 0.0
        self.total_epochs = request.training_config.get("epochs", 3)
        self.current_step = 0
        self.total_steps = 0
        self.progress_percentage = 0.0
        
        # Metrics
        self.metrics: Dict[str, float] = {}
        
        # Error handling
        self.error_message: Optional[str] = None
        
        # Paths
        self.checkpoint_path: Optional[str] = None
        self.logs_path: Optional[str] = None
        
        # Thread safety
        self._lock = Lock()
    
    def update_progress(
        self, 
        epoch: float, 
        current_step: int, 
        total_steps: int, 
        metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """Thread-safe progress update."""
        with self._lock:
            self.current_epoch = epoch
            self.current_step = current_step
            self.total_steps = total_steps
            
            if total_steps > 0:
                self.progress_percentage = current_step / total_steps * 100
            
            if metrics:
                self.metrics.update(metrics)
    
    def update_status(self, status: JobStatus, error_message: Optional[str] = None) -> None:
        """Thread-safe status update; a cancelled job stays cancelled."""
        with self._lock:
            if self.status == JobStatus.CANCELLED:
                return
            self.status = status
            
            if status == JobStatus.RUNNING and not self.started_at:
                self.started_at = datetime.now(timezone.utc)
            elif status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
                self.completed_at = datetime.now(timezone.utc)
            
            if error_message:
                self.error_message = error_message
    
    def to_status_response(self) -> TrainingStatusResponse:
        """Convert to API response format - thread-safe."""
        with self._lock:
            progress = None
            if self.total_steps > 0:
                progress = {
                    "current_epoch": self.current_epoch,
                    "total_epochs": self.total_epochs,
                    "current_step": self.current_step,
                    "total_steps": self.total_steps,
                    "progress_percentage": round(self.progress_percentage, 2)
                }
            
            timing = None
            if self.started_at:
                end = self.completed_at or datetime.now(timezone.utc)
                elapsed = (end - self.started_at).total_seconds()
                remaining = None
                
                if self.progress_percentage > 0:
                    estimated_total = elapsed / (self.progress_percentage / 100)
                    remaining = max(0, estimated_total - elapsed)
                
                timing = {
                    "started_at": self.started_at.isoformat(),
                    "elapsed_seconds": round(elapsed),
                    "estimated_remaining_seconds": round(remaining) if remaining else None
                }
            
            return TrainingStatusResponse(
                job_id=self.job_id,
                status=self.status.value,
                progress=progress,
                metrics=self.metrics.copy() if self.metrics else None,
                timing=timing,
                logs_url=f"/training/train/{self.job_id}/logs" if self.status != JobStatus.QUEUED else None,
                checkpoint_path=self.checkpoint_path,
                error_message=self.error_message
            )


class TrainingService:
    """
    Runs fine-tuning jobs in the background, one process per job.
    
    Features:
    - Thread-safe job state management
    - Background task execution with proper resource cleanup
    - Webhook notifications for job completion
    - Integration with existing training module
    """
    
    def __init__(self, http_client: httpx.AsyncClient, jobs_dir: Optional[Path] = None):
        self.http_client = http_client
        # One directory per job: training.log, progress.jsonl and checkpoints
        self.jobs_dir = jobs_dir or settings.results_dir / "jobs"
        self.command = [sys.executable, "-m", "agent_loop.models.training.qlora.qlora_finetune"]
        self.poll_interval = 1.0  # seconds
        self.jobs: Dict[str, TrainingJob] = {}
        self.jobs_lock = Lock()
        
        # Thread pool for CPU-intensive training operations
        self.executor = ThreadPoolExecutor(
            max_workers=int(os.getenv("TRAINING_MAX_WORKERS", "2")),
            thread_name_prefix="training-worker"
        )
        
        # Webhook notifications
        self.webhook_timeout = 10.0
        
        logger.info(
            "TrainingService initialized",
            extra={
                "max_workers": self.executor._max_workers,
                "webhook_timeout": self.webhook_timeout
            }
        )
    
    async def submit_training_job(
        self, 
        request: TrainingRequest, 
        background_tasks: BackgroundTasks
    ) -> TrainingResponse:
        """
        Submit a new training job for background execution.
        
        Args:
            request: Training configuration and parameters
            background_tasks: FastAPI BackgroundTasks for async execution
            
        Returns:
            TrainingResponse with job ID and initial status
        """
        # Generate unique job ID
        job_id = f"train_{str(uuid.uuid4()).replace('-', '_')}"
        
        # Validate dataset path exists
        if not Path(request.dataset_path).exists():
            raise ValueError(f"Dataset path does not exist: {request.dataset_path}")
        
        # Create job instance; building the options validates training_config
        job = TrainingJob(job_id, request)
        self._build_training_options(job)
        
        # Store job
        with self.jobs_lock:
            self.jobs[job_id] = job
        
        # Schedule background execution
        background_tasks.add_task(self._execute_training_job, job)
        
        logger.info(
            "Training job submitted",
            extra={
                "job_id": job_id,
                "base_model": request.base_model,
                "dataset_path": request.dataset_path,
                "experiment_name": request.experiment_name
            }
        )
        
        return TrainingResponse(
            job_id=job_id,
            status=job.status.value,
            message="Training job submitted successfully",
            experiment_name=request.experiment_name,
            created_at=job.created_at
        )
    
    async def get_job_status(self, job_id: str) -> Optional[TrainingStatusResponse]:
        """Get current status of a training job."""
        with self.jobs_lock:
            job = self.jobs.get(job_id)
        
        if not job:
            return None
        
        return job.to_status_response()
    
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a training job if it's not completed."""
        with self.jobs_lock:
            job = self.jobs.get(job_id)
        
        if not job:
            return False
        
        if job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
            return False
        
        job.update_status(JobStatus.CANCELLED)
        
        logger.info(
            "Training job cancelled",
            extra={"job_id": job_id}
        )
        
        return True
    
    async def list_jobs(
        self, 
        page: int = 1, 
        per_page: int = 10,
        status_filter: Optional[str] = None
    ) -> TrainingJobsListResponse:
        """List training jobs with pagination and filtering."""
        with self.jobs_lock:
            all_jobs = list(self.jobs.values())
        
        # Filter by status if requested
        if status_filter:
            all_jobs = [job for job in all_jobs if job.status.value == status_filter]
        
        # Sort by creation time (newest first)
        all_jobs.sort(key=lambda j: j.created_at, reverse=True)
        
        # Pagination
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        page_jobs = all_jobs[start_idx:end_idx]
        
        # Convert to API format
        jobs_data = []
        for job in page_jobs:
            job_dict = {
                "job_id": job.job_id,
                "status": job.status.value,
                "experiment_name": job.request.experiment_name,
                "created_at": job.created_at.isoformat(),
                "base_model": job.request.base_model
            }
            
            if job.completed_at:
                job_dict["completed_at"] = job.completed_at.isoformat()
            
            jobs_data.append(job_dict)
        
        return TrainingJobsListResponse(
            jobs=jobs_data,
            total=len(all_jobs),
            page=page,
            per_page=per_page
        )
    
    def read_job_logs(self, job_id: str, limit: int) -> Tuple[List[str], int]:
        """Read the end of a job's log file.
        
        Returns:
            The last `limit` lines and the total number of lines
        """
        with self.jobs_lock:
            job = self.jobs.get(job_id)
        
        if not job or not job.logs_path or not Path(job.logs_path).exists():
            return [], 0
        
        last_lines: deque[str] = deque(maxlen=limit)
        total = 0
        with open(job.logs_path, encoding="utf-8", errors="replace") as log_file:
            for line in log_file:
                last_lines.append(line.rstrip("\n"))
                total += 1
        return list(last_lines), total
    
    async def _execute_training_job(self, job: TrainingJob) -> None:
        """
        Execute training job in background thread.
        
        This method runs the actual training process and handles:
        - Status updates
        - Progress tracking  
        - Error handling
        - Webhook notifications
        - Resource cleanup
        """
        try:
            # Run training in thread pool to avoid blocking event loop
            loop = asyncio.get_running_loop()
            
            await loop.run_in_executor(
                self.executor,
                self._run_training_sync,
                job
            )
            
            if job.status == JobStatus.CANCELLED:
                return
            
            # Job completed successfully
            job.update_status(JobStatus.COMPLETED)
            
            # Send webhook notification if configured
            if job.request.webhook_url:
                await self._send_webhook_notification(job, "completed")
            
        except Exception as e:
            error_msg = f"Training failed: {str(e)}"
            job.update_status(JobStatus.FAILED, error_msg)
            
            logger.error(
                "Training job failed",
                extra={
                    "job_id": job.job_id,
                    "error": str(e)
                },
                exc_info=True
            )
            
            # Send failure webhook notification
            if job.request.webhook_url:
                await self._send_webhook_notification(job, "failed")
    
    def _run_training_sync(self, job: TrainingJob) -> None:
        """
        Run the fine-tuning process of a job, from a worker thread, until it ends.
        
        The job state only holds what the process reports: nothing is estimated.
        
        Raises:
            RuntimeError: If the process fails, with the last line it logged
        """
        if job.status == JobStatus.CANCELLED:
            return
        
        job_dir = (self.jobs_dir / job.job_id).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "training.log"
        progress_path = job_dir / "progress.jsonl"
        job.logs_path = str(log_path)
        job.checkpoint_path = str(job_dir)
        
        command = [
            *self.command,
            *self._build_training_options(job),
            f"--output-dir={job_dir}",
            f"--progress-file={progress_path}",
            "--no-rich",
            "--no-wandb",
        ]
        
        with open(log_path, "w", encoding="utf-8") as log_file:
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
            job.update_status(JobStatus.RUNNING)
            try:
                while True:
                    try:
                        process.wait(timeout=self.poll_interval)
                        break
                    except subprocess.TimeoutExpired:
                        self._read_progress(job, progress_path)
                        if job.status == JobStatus.CANCELLED:
                            break
            finally:
                self._stop_process(process)
        
        self._read_progress(job, progress_path)
        
        if job.status != JobStatus.CANCELLED and process.returncode != 0:
            last_lines, _ = self.read_job_logs(job.job_id, 1)
            raise RuntimeError(
                f"process ended with code {process.returncode}: {''.join(last_lines)}"
            )
    
    @staticmethod
    def _stop_process(process: "subprocess.Popen[bytes]") -> None:
        """Stop a process that is still running: politely, then for good."""
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    
    @staticmethod
    def _read_progress(job: TrainingJob, progress_path: Path) -> None:
        """Update a job from the last complete line of its progress file."""
        if not progress_path.exists():
            return
        
        lines = progress_path.read_text(encoding="utf-8").split("\n")[:-1]
        if lines:
            entry = json.loads(lines[-1])
            job.update_progress(
                epoch=entry["epoch"] or 0.0,
                current_step=entry["step"],
                total_steps=entry["total_steps"],
                metrics=entry["metrics"]
            )
    
    def _build_training_options(self, job: TrainingJob) -> List[str]:
        """Translate a job request into qlora_finetune.py options.
        
        Raises:
            ValueError: If training_config has an unknown key or a value that is not a
                positive number
        """
        request = job.request
        options = [f"--data={Path(request.dataset_path).resolve()}"]
        
        if request.base_model in MODEL_CONFIGS:
            options.append(f"--model-config={MODEL_CONFIGS[request.base_model]}")
        else:
            options += ["--model-config=custom", f"--model-name={request.base_model}"]
        
        for key, value in request.training_config.items():
            if key not in TRAINING_OPTIONS:
                raise ValueError(
                    f"unknown training_config key '{key}' (known: {', '.join(TRAINING_OPTIONS)})"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"training_config '{key}' must be a positive number")
            options.append(f"{TRAINING_OPTIONS[key]}={value}")
        
        if request.resume_from_checkpoint:
            options.append(f"--resume={request.resume_from_checkpoint}")
        
        return options
    
    async def _send_webhook_notification(self, job: TrainingJob, event: str) -> None:
        """Send webhook notification for job completion."""
        if not job.request.webhook_url:
            return
        
        try:
            payload = {
                "job_id": job.job_id,
                "event": event,
                "status": job.status.value,
                "experiment_name": job.request.experiment_name,
                "created_at": job.created_at.isoformat(),
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "final_metrics": job.metrics,
                "checkpoint_path": job.checkpoint_path,
                "error_message": job.error_message
            }
            
            response = await self.http_client.post(
                job.request.webhook_url,
                json=payload,
                timeout=self.webhook_timeout
            )
            
            response.raise_for_status()
            
            logger.info(
                "Webhook notification sent",
                extra={
                    "job_id": job.job_id,
                    "webhook_url": job.request.webhook_url,
                    "event": event,
                    "status_code": response.status_code
                }
            )
            
        except Exception as e:
            logger.error(
                "Failed to send webhook notification",
                extra={
                    "job_id": job.job_id,
                    "webhook_url": job.request.webhook_url,
                    "error": str(e)
                },
                exc_info=True
            )
    
    async def cleanup(self) -> None:
        """Cleanup resources during app shutdown."""
        logger.info("Shutting down TrainingService")
        
        # Cancel the jobs that are not over: their process stops at its next check
        with self.jobs_lock:
            for job in self.jobs.values():
                if job.status in [JobStatus.QUEUED, JobStatus.RUNNING]:
                    job.update_status(JobStatus.CANCELLED)
        
        # Shutdown thread pool, without blocking the event loop
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)
        
        logger.info("TrainingService shutdown completed")