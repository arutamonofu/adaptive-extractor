"""Agent repository and functional API for managing trained agents.

This module provides both functional APIs and a repository pattern for agent storage,
including version tracking, metadata management, and audit trails.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, field_validator

from ae.core.exceptions import AgentNotFoundError, InvalidAgentError, RepositoryError
from ae.core.utils import atomic_write_text

logger = logging.getLogger(__name__)


class AgentMetadata(BaseModel):
    """Metadata associated with a trained agent.

    Attributes:
        created_at: Timestamp when the agent was created.
        model_version: Version of the LLM model used.
        metrics: Performance metrics (e.g., f1, precision, recall).
        config_snapshot: Configuration used during training.
        git_commit: Git commit hash at time of creation (optional).
        description: Human-readable description (optional).
        initial_instruction_file: Path to the initial instruction file used (optional).
        instruction_hash: SHA256 hash (first 12 chars) of the initial instruction (optional).
        schema_hash: SHA256 hash (first 12 chars) of the schema fields (optional).
    """

    created_at: datetime
    model_version: str
    metrics: Dict[str, float]
    config_snapshot: Dict[str, Any]
    git_commit: Optional[str] = None
    description: Optional[str] = None
    initial_instruction_file: Optional[str] = None
    instruction_hash: Optional[str] = None
    schema_hash: Optional[str] = None

    @field_validator("created_at", mode="before")
    @classmethod
    def parse_datetime(cls, v: Any) -> datetime:
        if isinstance(v, str):
            try:
                return datetime.fromisoformat(v)
            except ValueError:
                pass
        return v


def _generate_filename(
    timestamp: Optional[Union[str, datetime]] = None,
) -> str:
    """Generate a unique filename for an agent.

    Format: agent_{timestamp}.json

    Args:
        timestamp: Optional timestamp. If None, uses current time.

    Returns:
        Generated filename.
    """
    if timestamp is None:
        timestamp = datetime.now()
    if isinstance(timestamp, datetime):
        # Format: YYYYMMDD_HHMMSS_ffffff (microsecond precision avoids 1-second collisions)
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S_%f")
    else:
        # If it's a string, make it filename-safe
        timestamp_str = timestamp.replace(":", "").replace("-", "").replace(".", "_")[:22]

    return f"agent_{timestamp_str}.json"


def _create_default_metadata(agent_path: Path) -> AgentMetadata:
    """Create default metadata for an agent without metadata file.

    Args:
        agent_path: Path to the agent file.

    Returns:
        Default metadata.
    """
    return AgentMetadata(
        created_at=datetime.fromtimestamp(agent_path.stat().st_mtime),
        model_version="unknown",
        metrics={},
        config_snapshot={},
    )


def save_agent(
    agent: Dict[str, Any],
    agents_dir: Path,
    metadata: Optional[Union[AgentMetadata, Dict[str, Any]]] = None,
    filename: Optional[str] = None,
    metrics: Optional[Dict[str, float]] = None,
    config_snapshot: Optional[Dict[str, Any]] = None,
    model_version: str = "unknown",
    description: Optional[str] = None,
    initial_instruction_file: Optional[str] = None,
    instruction_hash: Optional[str] = None,
    schema_hash: Optional[str] = None,
) -> Path:
    """Save an agent with metadata.

    Args:
        agent: The trained agent object (must be JSON-serializable).
        agents_dir: Directory where agents are stored.
        metadata: Optional AgentMetadata instance. If not provided, creates default.
        filename: Optional custom filename. If None, generates automatically.
        metrics: Performance metrics (used if metadata not provided).
        config_snapshot: Configuration snapshot (used if metadata not provided).
        model_version: LLM model version (used if metadata not provided).
        description: Human-readable description.
        initial_instruction_file: Path to instruction file.
        instruction_hash: Hash of instruction.
        schema_hash: Hash of the task schema.

    Returns:
        Path to the saved agent file.

    Raises:
        RepositoryError: If save operation fails.
    """
    try:
        agents_dir = Path(agents_dir)
        agents_dir.mkdir(parents=True, exist_ok=True)

        if metadata is None:
            timestamp = datetime.now()
            metadata = AgentMetadata(
                created_at=timestamp,
                model_version=model_version,
                metrics=metrics or {},
                config_snapshot=config_snapshot or {},
                description=description,
                initial_instruction_file=initial_instruction_file,
                instruction_hash=instruction_hash,
                schema_hash=schema_hash,
            )
        elif isinstance(metadata, dict):
            metadata = AgentMetadata(**metadata)

        if filename is None:
            base_filename = _generate_filename(metadata.created_at)
            candidate_path = agents_dir / base_filename
            suffix_idx = 1
            while candidate_path.exists() or candidate_path.with_suffix(".meta.json").exists():
                stem = Path(base_filename).stem
                candidate_path = agents_dir / f"{stem}_{suffix_idx}.json"
                suffix_idx += 1
            agent_path = candidate_path
        else:
            agent_path = agents_dir / filename
        metadata_path = agent_path.with_suffix(".meta.json")

        # Serialize both payloads before writing either file so a serialization failure
        # never leaves an agent without .meta.json or truncates existing files.
        agent_payload = json.dumps(agent, indent=2, ensure_ascii=False)
        metadata_payload = json.dumps(
            metadata.model_dump(mode="json"), indent=2, ensure_ascii=False
        )

        atomic_write_text(agent_path, agent_payload)
        atomic_write_text(metadata_path, metadata_payload)

        logger.info(f"Saved agent to {agent_path}")
        logger.debug(f"Saved metadata to {metadata_path}")

        return agent_path

    except Exception as e:
        raise RepositoryError(
            "save_agent", "save", f"Failed to save agent: {e}"
        ) from e


def load_agent(
    agent_path: Path,
) -> Tuple[Dict[str, Any], AgentMetadata]:
    """Load an agent with metadata.

    Args:
        agent_path: Path to the agent file.

    Returns:
        Tuple of (agent, metadata).

    Raises:
        AgentNotFoundError: If agent file not found.
        InvalidAgentError: If agent or metadata is invalid/corrupted.
    """
    agent_path = Path(agent_path)

    if not agent_path.exists():
        raise AgentNotFoundError(str(agent_path))

    metadata_path = agent_path.with_suffix(".meta.json")

    try:
        with open(agent_path, "r", encoding="utf-8") as f:
            agent = json.load(f)

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata_dict = json.load(f)
            metadata = AgentMetadata.model_validate(metadata_dict)
        else:
            logger.warning(f"Metadata not found for {agent_path}, creating default")
            metadata = _create_default_metadata(agent_path)

        logger.debug(f"Loaded agent from {agent_path}")
        return agent, metadata

    except json.JSONDecodeError as e:
        raise InvalidAgentError(
            str(agent_path), f"Invalid JSON format: {e}"
        ) from e
    except Exception as e:
        raise InvalidAgentError(
            str(agent_path), f"Failed to load agent: {e}"
        ) from e


_SERVICE_AGENT_JSON_NAMES = frozenset({"run_summary.json", "_run_summary.json", "checkpoint.json"})


def _is_agent_json_file(path: Path) -> bool:
    """Return True when path is an agent JSON artifact rather than metadata or service state."""
    name = path.name
    return (
        not name.endswith(".meta.json")
        and not name.endswith("_checkpoint.json")
        and name not in _SERVICE_AGENT_JSON_NAMES
    )


def list_agents(
    agents_dir: Path,
    sort_by: str = "created_at",
) -> List[Path]:
    """List all agent files.

    Args:
        agents_dir: Directory where agents are stored.
        sort_by: Sort criterion ("created_at" or "name").

    Returns:
        List of agent file paths.
    """
    agents_dir = Path(agents_dir)
    agents = [p for p in agents_dir.glob("*.json") if _is_agent_json_file(p)]

    if sort_by == "created_at":
        agents.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    elif sort_by == "name":
        agents.sort()

    return agents


def get_latest_agent(
    agents_dir: Path,
) -> Optional[Path]:
    """Get the most recently created agent.

    Args:
        agents_dir: Directory where agents are stored.

    Returns:
        Path to the latest agent, or None if no agents found.
    """
    agents = list_agents(agents_dir, sort_by="created_at")
    return agents[0] if agents else None


def delete_agent(
    agent_path: Path,
) -> None:
    """Delete an agent and its metadata.

    Args:
        agent_path: Path to the agent file.

    Raises:
        AgentNotFoundError: If agent file not found.
    """
    agent_path = Path(agent_path)

    if not agent_path.exists():
        raise AgentNotFoundError(str(agent_path))

    metadata_path = agent_path.with_suffix(".meta.json")

    agent_path.unlink()
    logger.info(f"Deleted agent {agent_path}")

    if metadata_path.exists():
        metadata_path.unlink()
        logger.debug(f"Deleted metadata {metadata_path}")


def get_agent_info(
    agent_path: Path,
) -> Dict[str, Any]:
    """Get information about an agent without loading it fully.

    Args:
        agent_path: Path to the agent file.

    Returns:
        Dictionary with agent information.
    """
    _, metadata = load_agent(agent_path)

    return {
        "path": str(agent_path),
        "created_at": metadata.created_at.isoformat()
        if isinstance(metadata.created_at, datetime)
        else metadata.created_at,
        "model_version": metadata.model_version,
        "metrics": metadata.metrics,
        "description": metadata.description,
    }


class AgentRepository:
    (
        "Repository pattern wrapper for managing trained agents with metadata.\n"
        "\n"
        "    Delegates repository actions directly to core functional APIs to maintain backward "
        "compatibility.\n"
        "    "
    )

    def __init__(self, agents_dir: Path):
        """Initialize the agent repository."""
        self.agents_dir = Path(agents_dir)
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Initialized AgentRepository at {self.agents_dir}")

    def save(
        self,
        agent: Dict[str, Any],
        metadata: AgentMetadata,
        filename: Optional[str] = None,
    ) -> Path:
        """Save an agent with its metadata."""
        return save_agent(
            agent=agent,
            agents_dir=self.agents_dir,
            metadata=metadata,
            filename=filename,
        )

    def load(self, agent_path: Path) -> Tuple[Dict[str, Any], AgentMetadata]:
        """Load an agent with its metadata."""
        return load_agent(agent_path)

    def list_agents(
        self, sort_by: str = "created_at"
    ) -> List[Path]:
        """List all agent files."""
        return list_agents(self.agents_dir, sort_by=sort_by)

    def get_latest(self) -> Optional[Path]:
        """Get the most recently created agent."""
        return get_latest_agent(self.agents_dir)

    def delete(self, agent_path: Path) -> None:
        """Delete an agent and its metadata."""
        delete_agent(agent_path)

    def get_agent_info(self, agent_path: Path) -> Dict[str, Any]:
        """Get information about an agent without loading it fully."""
        return get_agent_info(agent_path)
