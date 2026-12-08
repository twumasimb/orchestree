"""
Comprehensive logging system for Orchestree execution.

This module provides structured logging capabilities that capture every step
of behavior tree execution including composition, validation, parsing,
execution, and summarization. Logs can be streamed in real-time via callbacks
and exported in multiple formats (human-readable text or JSON Lines).
"""

import json
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class LogLevel(Enum):
    """Log level enum for filtering events."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Phase(Enum):
    """Execution phases for contextual logging."""
    INIT = "init"
    COMPOSITION = "composition"
    VALIDATION = "validation"
    PARSING = "parsing"
    EXECUTION = "execution"
    SUMMARIZATION = "summarization"
    CHAT = "chat"


@dataclass
class LogEvent:
    """A single log event capturing a specific moment in execution.

    Attributes:
        timestamp: ISO format timestamp when event occurred
        phase: Execution phase (composition, parsing, execution, etc.)
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        event_type: Specific event identifier (e.g., 'bt_generation_attempt')
        message: Human-readable description
        data: Structured data associated with the event
        metadata: Additional contextual information
    """
    timestamp: str
    phase: str
    level: str
    event_type: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_text(self, truncate_at: int = 100) -> str:
        """Format event as human-readable text.

        Args:
            truncate_at: Character limit for truncating large values (0 = no truncation)

        Returns:
            Formatted text representation
        """
        # Format timestamp (remove milliseconds for readability)
        ts = self.timestamp.split('.')[0].replace('T', ' ')

        # Base line
        line = f"[{ts}] [{self.phase}] [{self.level}] {self.message}"

        # Add data if present
        if self.data:
            data_lines = []
            for key, value in self.data.items():
                value_str = self._format_value(value, truncate_at)
                data_lines.append(f"  {key}: {value_str}")
            if data_lines:
                line += "\n" + "\n".join(data_lines)

        return line

    def to_json(self) -> str:
        """Format event as JSON string for structured export."""
        return json.dumps(asdict(self), default=str)

    def _format_value(self, value: Any, truncate_at: int) -> str:
        """Format a value with optional truncation."""
        if isinstance(value, (dict, list)):
            value_str = json.dumps(value, indent=2, default=str)
        else:
            value_str = str(value)

        if truncate_at > 0 and len(value_str) > truncate_at:
            return value_str[:truncate_at] + f"... [{len(value_str) - truncate_at} more chars]"
        return value_str


class ExecutionLog:
    """Container for all log events from a single execution run.

    Provides methods for filtering, querying, and exporting logs in various formats.
    """

    def __init__(self, run_id: str | None = None):
        """Initialize execution log.

        Args:
            run_id: Unique identifier for this run (generated if not provided)
        """
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self.events: list[LogEvent] = []
        self.start_time = datetime.now()
        self.end_time: datetime | None = None

    def add_event(self, event: LogEvent) -> None:
        """Add an event to the log."""
        self.events.append(event)

    def finalize(self) -> None:
        """Mark the log as complete."""
        self.end_time = datetime.now()

    def filter(
        self,
        phase: str | None = None,
        level: str | None = None,
        event_type: str | None = None,
        min_level: str | None = None
    ) -> list[LogEvent]:
        """Filter events by criteria.

        Args:
            phase: Filter by execution phase
            level: Filter by exact log level
            event_type: Filter by event type
            min_level: Filter by minimum log level (DEBUG < INFO < WARNING < ERROR)

        Returns:
            List of matching events
        """
        filtered = self.events

        if phase:
            filtered = [e for e in filtered if e.phase == phase]

        if level:
            filtered = [e for e in filtered if e.level == level]

        if event_type:
            filtered = [e for e in filtered if e.event_type == event_type]

        if min_level:
            level_order = {
                LogLevel.DEBUG.value: 0,
                LogLevel.INFO.value: 1,
                LogLevel.WARNING.value: 2,
                LogLevel.ERROR.value: 3
            }
            min_priority = level_order.get(min_level, 0)
            filtered = [
                e for e in filtered
                if level_order.get(e.level, 0) >= min_priority
            ]

        return filtered

    def to_text(self, truncate_at: int = 100, min_level: str | None = None) -> str:
        """Export all events as human-readable text.

        Args:
            truncate_at: Character limit for truncating large values
            min_level: Minimum log level to include (DEBUG/INFO/WARNING/ERROR)

        Returns:
            Formatted text string
        """
        events = self.filter(min_level=min_level) if min_level else self.events

        lines = [
            f"{'=' * 80}",
            f"Execution Log: {self.run_id}",
            f"Started: {self.start_time.isoformat()}",
        ]

        if self.end_time:
            duration = (self.end_time - self.start_time).total_seconds()
            lines.append(f"Ended: {self.end_time.isoformat()} (duration: {duration:.2f}s)")

        lines.append(f"Total Events: {len(self.events)} (showing: {len(events)})")
        lines.append(f"{'=' * 80}")
        lines.append("")

        for event in events:
            lines.append(event.to_text(truncate_at=truncate_at))
            lines.append("")

        return "\n".join(lines)

    def to_jsonl(self, min_level: str | None = None) -> str:
        """Export events as JSON Lines format.

        Args:
            min_level: Minimum log level to include

        Returns:
            JSON Lines string (one JSON object per line)
        """
        events = self.filter(min_level=min_level) if min_level else self.events
        return "\n".join(event.to_json() for event in events)

    def save(
        self,
        path: str | Path,
        format: str = "text",
        truncate_at: int = 100,
        min_level: str | None = None
    ) -> None:
        """Save log to file.

        Args:
            path: File path to save to
            format: Export format ('text' or 'jsonl')
            truncate_at: Character limit for text format
            min_level: Minimum log level to include
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "text":
            content = self.to_text(truncate_at=truncate_at, min_level=min_level)
        elif format == "jsonl":
            content = self.to_jsonl(min_level=min_level)
        else:
            raise ValueError(f"Unknown format: {format}. Use 'text' or 'jsonl'.")

        path.write_text(content, encoding="utf-8")

    def get_summary(self) -> dict[str, Any]:
        """Get summary statistics about the log."""
        by_phase = {}
        by_level = {}

        for event in self.events:
            by_phase[event.phase] = by_phase.get(event.phase, 0) + 1
            by_level[event.level] = by_level.get(event.level, 0) + 1

        return {
            "run_id": self.run_id,
            "total_events": len(self.events),
            "by_phase": by_phase,
            "by_level": by_level,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": (
                (self.end_time - self.start_time).total_seconds()
                if self.end_time else None
            )
        }


class OrchestratorLogger:
    """Main logger class for orchestration execution.

    Provides structured logging with real-time streaming via callbacks,
    phase tracking, and log level filtering.
    """

    def __init__(
        self,
        execution_log: ExecutionLog,
        level: str = "DEBUG",
        callback: Callable[[LogEvent], None] | None = None
    ):
        """Initialize logger.

        Args:
            execution_log: ExecutionLog instance to store events
            level: Minimum log level to capture (DEBUG/INFO/WARNING/ERROR)
            callback: Optional callback function called for each event
        """
        self.execution_log = execution_log
        self.level = LogLevel[level.upper()]
        self.callback = callback
        self.current_phase: Phase = Phase.INIT

        # Level priority for filtering
        self._level_priority = {
            LogLevel.DEBUG: 0,
            LogLevel.INFO: 1,
            LogLevel.WARNING: 2,
            LogLevel.ERROR: 3
        }

    def set_phase(self, phase: Phase | str) -> None:
        """Set current execution phase for context."""
        if isinstance(phase, str):
            phase = Phase(phase.lower())
        self.current_phase = phase

    def set_callback(self, callback: Callable[[LogEvent], None] | None) -> None:
        """Update the callback function."""
        self.callback = callback

    def set_level(self, level: str) -> None:
        """Update the minimum log level."""
        self.level = LogLevel[level.upper()]

    def log_event(
        self,
        level: LogLevel | str,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        phase: Phase | str | None = None
    ) -> None:
        """Log an event.

        Args:
            level: Log level for this event
            event_type: Event type identifier
            message: Human-readable message
            data: Structured data associated with event
            metadata: Additional metadata
            phase: Override current phase (optional)
        """
        # Convert level to enum if needed
        if isinstance(level, str):
            level = LogLevel[level.upper()]

        # Check if this event meets minimum level
        if self._level_priority[level] < self._level_priority[self.level]:
            return

        # Determine phase
        if phase is None:
            phase = self.current_phase
        elif isinstance(phase, str):
            phase = Phase(phase.lower())

        # Create event
        event = LogEvent(
            timestamp=datetime.now().isoformat(),
            phase=phase.value,
            level=level.value,
            event_type=event_type,
            message=message,
            data=data or {},
            metadata=metadata or {}
        )

        # Store event
        self.execution_log.add_event(event)

        # Call callback if registered
        if self.callback:
            try:
                self.callback(event)
            except Exception as e:  # noqa: BLE001  a callback must not break logging
                # Don't let callback errors break logging
                print(f"[Logger] Callback error: {e}")

    def debug(self, event_type: str, message: str, data: dict[str, Any] | None = None, **kwargs) -> None:
        """Log a DEBUG level event."""
        self.log_event(LogLevel.DEBUG, event_type, message, data, **kwargs)

    def info(self, event_type: str, message: str, data: dict[str, Any] | None = None, **kwargs) -> None:
        """Log an INFO level event."""
        self.log_event(LogLevel.INFO, event_type, message, data, **kwargs)

    def warning(self, event_type: str, message: str, data: dict[str, Any] | None = None, **kwargs) -> None:
        """Log a WARNING level event."""
        self.log_event(LogLevel.WARNING, event_type, message, data, **kwargs)

    def error(self, event_type: str, message: str, data: dict[str, Any] | None = None, **kwargs) -> None:
        """Log an ERROR level event."""
        self.log_event(LogLevel.ERROR, event_type, message, data, **kwargs)


class TextFormatter:
    """Formatter for human-readable text output."""

    @staticmethod
    def format_event(event: LogEvent, truncate_at: int = 100) -> str:
        """Format a single event as text."""
        return event.to_text(truncate_at=truncate_at)

    @staticmethod
    def format_log(execution_log: ExecutionLog, truncate_at: int = 100, min_level: str | None = None) -> str:
        """Format entire log as text."""
        return execution_log.to_text(truncate_at=truncate_at, min_level=min_level)


class JSONFormatter:
    """Formatter for structured JSON output."""

    @staticmethod
    def format_event(event: LogEvent) -> str:
        """Format a single event as JSON."""
        return event.to_json()

    @staticmethod
    def format_log(execution_log: ExecutionLog, min_level: str | None = None) -> str:
        """Format entire log as JSON Lines."""
        return execution_log.to_jsonl(min_level=min_level)
