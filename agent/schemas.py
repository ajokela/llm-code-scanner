"""Pydantic schemas for structured LLM outputs."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class FindingType(str, Enum):
    BUG = "bug"
    PERFORMANCE = "performance"
    SECURITY = "security"
    CODE_QUALITY = "code_quality"
    POTENTIAL_ISSUE = "potential_issue"


class ToolCall(BaseModel):
    """Structured tool call from the LLM."""
    tool: str = Field(description="Tool to call: read_file, grep, list_files, analyze_code, create_finding")
    arguments: dict = Field(description="Arguments for the tool")


class CodeFinding(BaseModel):
    """A bug or issue found in the code."""
    file_path: str = Field(description="Path to the file with the issue")
    line_start: int = Field(description="Starting line number")
    line_end: Optional[int] = Field(default=None, description="Ending line number")
    finding_type: FindingType = Field(description="Type of finding")
    severity: Severity = Field(description="Severity level")
    title: str = Field(max_length=100, description="Short title for the finding")
    description: str = Field(description="Detailed description of the issue")
    suggestion: Optional[str] = Field(default=None, description="Suggested fix")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    code_snippet: Optional[str] = Field(default=None, description="Relevant code snippet")


class AnalysisDecision(BaseModel):
    """LLM's decision on what to analyze next."""
    action: str = Field(description="Action: explore, analyze, report, done")
    target: Optional[str] = Field(default=None, description="Target file or directory")
    reasoning: str = Field(description="Why this action was chosen")


class ScanResult(BaseModel):
    """Result of scanning a repository."""
    repository: str
    files_scanned: int
    findings: list[CodeFinding]
    duration_seconds: float
    iterations_used: int
