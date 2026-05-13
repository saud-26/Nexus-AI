"""
NEXUS AI — Pydantic Request / Response Schemas
All data models for API communication, validation, and serialization.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────

class MessageRole(str, Enum):
    """Chat message role."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class FileType(str, Enum):
    """Supported file types."""
    CSV = "csv"
    XLSX = "xlsx"
    PDF = "pdf"
    DOCX = "docx"


class TaskStatus(str, Enum):
    """Task lifecycle status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class TriggerType(str, Enum):
    """Workflow trigger type."""
    MANUAL = "manual"
    SCHEDULED = "scheduled"
    EVENT = "event"


class ReportType(str, Enum):
    """Generated report format."""
    PDF = "pdf"
    PPTX = "pptx"
    SUMMARY = "summary"


# ── Chat ──────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    """Single chat message."""
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    model: Optional[str] = None


class ChatRequest(BaseModel):
    """Incoming chat request."""
    message: str = Field(..., min_length=1, max_length=10000)
    session_id: str = Field(default="default")
    model: Optional[str] = None
    use_memory: bool = True


class ChatResponse(BaseModel):
    """Chat response from the LLM."""
    response: str
    session_id: str
    model: str
    task_type: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    tokens_used: Optional[int] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Files ─────────────────────────────────────────────────────────────

class FileUploadResponse(BaseModel):
    """Response after uploading a file."""
    file_id: str
    filename: str
    file_type: FileType
    size_bytes: int
    summary: str
    insights: List[str]
    recommendations: List[str]
    created_at: datetime = Field(default_factory=datetime.utcnow)


class FileAnalysisResult(BaseModel):
    """Detailed file analysis result."""
    file_id: str
    filename: str
    file_type: FileType
    stats: Optional[Dict[str, Any]] = None
    summary: str
    insights: List[str]
    recommendations: List[str]
    charts: Optional[List[Dict[str, Any]]] = None
    key_topics: Optional[List[str]] = None
    action_items: Optional[List[str]] = None


# ── Analytics ─────────────────────────────────────────────────────────

class AnalyticsRequest(BaseModel):
    """Analytics endpoint request."""
    file_id: str
    column: Optional[str] = None
    periods: int = Field(default=12, ge=1, le=365)
    chart_type: Optional[str] = None


class KPIResult(BaseModel):
    """Single KPI metric."""
    label: str
    value: float
    delta: Optional[float] = None
    trend: Optional[str] = None  # "up", "down", "flat"
    unit: Optional[str] = None


class AnalyticsResponse(BaseModel):
    """Analytics endpoint response."""
    file_id: str
    analysis_type: str
    insights: str
    charts: List[Dict[str, Any]] = Field(default_factory=list)
    kpis: List[KPIResult] = Field(default_factory=list)
    data: Optional[Dict[str, Any]] = None


# ── Reports ───────────────────────────────────────────────────────────

class ReportSection(BaseModel):
    """Single section of a report."""
    title: str
    content: Optional[str] = None
    chart_data: Optional[Dict[str, Any]] = None


class ReportRequest(BaseModel):
    """Report generation request."""
    report_type: ReportType
    title: str = Field(..., min_length=1, max_length=200)
    file_id: Optional[str] = None
    sections: List[ReportSection] = Field(default_factory=list)
    include_charts: bool = True
    data: Optional[Dict[str, Any]] = None


class ReportResponse(BaseModel):
    """Report generation response."""
    report_id: str
    report_type: ReportType
    title: str
    file_path: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Tasks ─────────────────────────────────────────────────────────────

class TaskStep(BaseModel):
    """Single step within a task."""
    action: str
    params: Dict[str, Any] = Field(default_factory=dict)
    order: int = 0


class TaskCreate(BaseModel):
    """Create a new task."""
    name: str = Field(..., min_length=1, max_length=200)
    trigger_type: TriggerType = TriggerType.MANUAL
    cron_expr: Optional[str] = None
    steps: List[TaskStep] = Field(default_factory=list)


class TaskResponse(BaseModel):
    """Task detail response."""
    task_id: str
    name: str
    trigger_type: TriggerType
    cron_expr: Optional[str] = None
    steps: List[TaskStep]
    status: TaskStatus = TaskStatus.PENDING
    last_run: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Memory ────────────────────────────────────────────────────────────

class MemoryItem(BaseModel):
    """Single memory entry."""
    id: str
    session_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    relevance_score: Optional[float] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MemorySearchRequest(BaseModel):
    """Semantic memory search request."""
    query: str = Field(..., min_length=1, max_length=2000)
    n_results: int = Field(default=5, ge=1, le=50)
    session_id: Optional[str] = None


# ── Workflows ─────────────────────────────────────────────────────────

class WorkflowStep(BaseModel):
    """Single step in a workflow."""
    step_type: str  # "analyze_file", "send_email", "generate_report", "browse_web", "run_script"
    params: Dict[str, Any] = Field(default_factory=dict)
    order: int = 0


class WorkflowCreate(BaseModel):
    """Create a new workflow."""
    name: str = Field(..., min_length=1, max_length=200)
    trigger: TriggerType = TriggerType.MANUAL
    cron_expr: Optional[str] = None
    steps: List[WorkflowStep] = Field(default_factory=list)


class WorkflowResponse(BaseModel):
    """Workflow detail response."""
    workflow_id: str
    name: str
    trigger: TriggerType
    steps: List[WorkflowStep]
    status: TaskStatus = TaskStatus.PENDING
    last_run: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Health / System ──────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """System health check response."""
    status: str = "ok"
    ollama_connected: bool = False
    chroma_connected: bool = False
    supabase_connected: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SystemStats(BaseModel):
    """System-level statistics."""
    total_conversations: int = 0
    total_files: int = 0
    total_reports: int = 0
    total_memories: int = 0
    active_tasks: int = 0
