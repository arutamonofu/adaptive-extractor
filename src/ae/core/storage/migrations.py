"""Migration utilities for agent and data format evolution.

This module provides migration functions for handling backward compatibility
when agent or data formats change between versions.
"""

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ae.core.exceptions import InvalidDataFormatError
from ae.core.storage.ground_truth import ID_COLUMNS
from ae.core.utils import atomic_write_text as _atomic_write_text

logger = logging.getLogger(__name__)

_FALLBACK_NANOZYMES_FIELDS = [
    "formula",
    "activity",
    "syngony",
    "surface",
    "length",
    "width",
    "depth",
    "reaction_type",
    "km_value",
    "km_unit",
    "vmax_value",
    "vmax_unit",
    "ph",
    "temperature",
    "c_min",
    "c_max",
    "c_const",
    "c_const_unit",
    "ccat_value",
    "ccat_unit",
]


class AgentMigrator:
    """Handles migration of agent files between format versions.

    Example:
        ```python
        migrator = AgentMigrator()

        # Migrate an agent file
        if migrator.needs_migration(agent_path):
            migrator.migrate(agent_path)

        # Or migrate in-memory data
        data = migrator.migrate_data(agent_dict)
        ```
    """

    # Current agent format version
    CURRENT_VERSION = "1.0"

    def __init__(self) -> None:
        """Initialize the agent migrator."""
        self._migrations: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            # Add migration functions here when format changes
            # "0.9": self._migrate_v09_to_v10,
        }

    def detect_version(self, agent_data: Dict[str, Any]) -> Optional[str]:
        """Detect the format version of agent data.

        Args:
            agent_data: Agent data dictionary.

        Returns:
            Version string or None if undetectable.
        """
        # Check for explicit version field
        if "version" in agent_data:
            return agent_data["version"]

        # Infer version from structure
        # Current format (v1.0) has "dspy" key at root level
        if "dspy" in agent_data:
            return "1.0"

        # No version detected - needs migration
        return None

    def needs_migration(self, agent_path: Path) -> bool:
        """Check if an agent file needs migration.

        Args:
            agent_path: Path to agent JSON file.

        Returns:
            True if migration is needed, False otherwise.
        """
        try:
            with open(agent_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError, OSError) as e:
            logger.error(f"Cannot read agent file {agent_path}: {e}")
            return False

        if not isinstance(data, dict):
            logger.error(f"Invalid agent file {agent_path}: expected JSON object")
            return False

        version = self.detect_version(data)
        if version is None:
            logger.warning(f"Cannot detect version for {agent_path}")
            return True

        return version != self.CURRENT_VERSION

    def migrate(self, agent_path: Path, backup: bool = True) -> Path:
        """Migrate an agent file to the current format.

        Args:
            agent_path: Path to agent JSON file.
            backup: Whether to create a backup before migration.

        Returns:
            Path to migrated agent file.

        Raises:
            InvalidDataFormatError: If migration fails.
        """
        try:
            with open(agent_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise InvalidDataFormatError(str(agent_path), f"valid JSON ({e})") from e

        if not isinstance(data, dict):
            raise InvalidDataFormatError(str(agent_path), "JSON object")

        migrated_data = self.migrate_data(data)

        if backup:
            backup_path = agent_path.with_suffix(agent_path.suffix + ".bak")
            _atomic_write_text(backup_path, json.dumps(data, indent=2))
            logger.info(f"Created backup: {backup_path}")

        _atomic_write_text(agent_path, json.dumps(migrated_data, indent=2))

        logger.info(f"Migrated agent {agent_path} to version {self.CURRENT_VERSION}")

        return agent_path

    def migrate_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Migrate agent data to the current format.

        Args:
            data: Agent data dictionary.

        Returns:
            Migrated data dictionary.

        Raises:
            InvalidDataFormatError: If migration fails.
        """
        version = self.detect_version(data)

        if version is None:
            # Try to handle as current format
            logger.warning("Undetectable version, attempting to use as-is")
            return data

        if version == self.CURRENT_VERSION:
            return data

        # Apply migrations sequentially
        current_version = version
        migrated_data = data.copy()

        while current_version != self.CURRENT_VERSION:
            if current_version not in self._migrations:
                logger.warning(
                    f"No migration path from {current_version} to {self.CURRENT_VERSION}. "
                    f"Using data as-is."
                )
                return migrated_data

            migrate_func = self._migrations[current_version]
            migrated_data = migrate_func(migrated_data)
            detected_version = self.detect_version(migrated_data)

            if detected_version is None:
                # Migration function should set version
                migrated_data["version"] = self.CURRENT_VERSION
                break

            current_version = detected_version

        return migrated_data

    # Migration functions (to be added when format changes)

    def _migrate_v09_to_v10(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Example migration function from v0.9 to v1.0.

        Args:
            data: Agent data in v0.9 format.

        Returns:
            Agent data in v1.0 format.
        """
        # This is a placeholder - implement when format changes
        data["version"] = "1.0"
        return data


def _get_project_root() -> Path:
    current = Path(__file__).resolve()
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return Path(__file__).resolve().parent.parent.parent.parent.parent


class GroundTruthMigrator:
    """Handles migration of ground truth CSV files.

    This migrator handles changes in ground truth format, such as:
    - New required columns
    - Renamed columns
    - Deprecated columns
    """

    def __init__(
        self,
        schema_config: Optional[Any] = None,
        schema_path: Optional[Path] = None,
    ) -> None:
        """Initialize the ground truth migrator."""
        self._schema_config = schema_config
        self._schema_path = Path(schema_path) if schema_path is not None else None
        self._column_renames: Dict[str, Dict[str, str]] = {
            # Example: "nanozymes": {"old_name": "new_name"}
        }

    def _get_schema_fields_and_aliases(self) -> Tuple[List[str], Dict[str, List[str]]]:
        """Load schema field names and row_converter column aliases."""
        task_config = self._schema_config
        if task_config is None:
            try:
                from ae.core.schema.loader import load_schema_from_yaml

                if self._schema_path is not None:
                    task_config = load_schema_from_yaml(self._schema_path)
                else:
                    from ae.core.config import Settings

                    settings = Settings.load()
                    task_config = load_schema_from_yaml(settings.paths.schema_file)
            except Exception as e:
                logger.error(f"Failed to dynamically load schema columns: {e}")

        if task_config is not None:
            fields = list(task_config.experiment_fields.keys())
            aliases: Dict[str, List[str]] = {}
            row_conv = getattr(task_config, "row_converter", None)
            for field_name in fields:
                candidates = [field_name]
                if row_conv is not None and hasattr(row_conv, "get_column_names"):
                    for col_name in row_conv.get_column_names(field_name):
                        if col_name not in candidates:
                            candidates.append(col_name)
                aliases[field_name] = candidates
            return fields, aliases

        return list(_FALLBACK_NANOZYMES_FIELDS), {f: [f] for f in _FALLBACK_NANOZYMES_FIELDS}

    def _get_expected_columns(self) -> List[str]:
        """Dynamically load expected columns from the schema YAML.

        Returns:
            List of expected columns.
        """
        fields, _ = self._get_schema_fields_and_aliases()
        return ["filename"] + fields

    def _analyze_columns(
        self,
        columns: Sequence[Any],
        task_name: Optional[str] = None,
    ) -> Tuple[bool, int, List[str], Dict[str, str]]:
        (
            "Analyze CSV columns against valid ID_COLUMNS, schema fields, and row_converter "
            "aliases."
        )
        lower_to_orig: Dict[str, str] = {
            str(c).lower().strip(): str(c) for c in columns
        }
        has_id_col = any(id_col in lower_to_orig for id_col in ID_COLUMNS)

        fields, aliases = self._get_schema_fields_and_aliases()
        matched_fields = 0
        missing_fields: List[str] = []
        for field_name in fields:
            candidates = aliases.get(field_name, [field_name])
            if any(cand.lower().strip() in lower_to_orig for cand in candidates):
                matched_fields += 1
            else:
                missing_fields.append(field_name)

        renames: Dict[str, str] = {}
        rename_scope = (
            self._column_renames.get(task_name)
            if task_name and task_name in self._column_renames
            else self._column_renames.get("schema")
        )
        if rename_scope:
            for old_name, new_name in rename_scope.items():
                old_lower = old_name.lower().strip()
                new_lower = new_name.lower().strip()
                if old_lower in lower_to_orig and new_lower not in lower_to_orig:
                    renames[lower_to_orig[old_lower]] = new_name

        return has_id_col, matched_fields, missing_fields, renames

    def detect_format(self, csv_path: Path) -> Optional[str]:
        """Detect the format version of a ground truth CSV.

        Args:
            csv_path: Path to CSV file.

        Returns:
            Format type name or None if undetectable.
        """
        import pandas as pd

        try:
            df = pd.read_csv(csv_path, nrows=1)
            fields, _ = self._get_schema_fields_and_aliases()
            if not fields:
                return None
            has_id_col, matched_fields, missing_fields, _ = self._analyze_columns(
                list(df.columns)
            )
            if has_id_col and not missing_fields:
                return "schema"
            if matched_fields > len(fields) * 0.5:
                logger.warning(
                    f"Partial match for schema: {matched_fields}/{len(fields)} fields"
                )
                return "schema"
            return None
        except Exception as e:
            logger.error(f"Cannot detect format for {csv_path}: {e}")
            return None

    def needs_migration(self, csv_path: Path, task_name: Optional[str] = None) -> bool:
        """Return True only when the GT CSV is missing ID/schema columns or has pending renames."""
        import pandas as pd

        try:
            fmt = self.detect_format(csv_path)
            if fmt is None:
                return False
            df = pd.read_csv(csv_path, nrows=1)
            has_id_col, _, missing_fields, renames = self._analyze_columns(
                list(df.columns),
                task_name=task_name or fmt,
            )
            return (not has_id_col) or bool(missing_fields) or bool(renames)
        except Exception as e:
            logger.error(f"Cannot inspect ground truth CSV {csv_path}: {e}")
            return False

    def migrate(
        self,
        csv_path: Path,
        task_name: Optional[str] = None,
        output_path: Optional[Path] = None,
        backup: bool = True,
    ) -> Path:
        (
            "Migrate a ground truth CSV to the current format while preserving ID, aliased, and "
            "extra columns.\n"
            "\n"
            "        Args:\n"
            "            csv_path: Path to input CSV file.\n"
            "            task_name: Optional schema/task scope for column renames.\n"
            "            output_path: Optional output path (default: overwrite input).\n"
            "            backup: Whether to create a .bak copy before overwriting target_path.\n"
            "\n"
            "        Returns:\n"
            "            Path to migrated CSV file.\n"
            "        "
        )
        import pandas as pd

        csv_path = Path(csv_path)
        df = pd.read_csv(csv_path)

        _, _, _, renames = self._analyze_columns(list(df.columns), task_name=task_name)
        if renames:
            df = df.rename(columns=renames)

        has_id_col, _, missing_fields, _ = self._analyze_columns(
            list(df.columns), task_name=task_name
        )
        if not has_id_col:
            df["filename"] = None

        for col in missing_fields:
            if col not in df.columns:
                df[col] = None

        target_path = Path(output_path) if output_path is not None else csv_path
        if backup and target_path.exists():
            backup_path = target_path.with_suffix(target_path.suffix + ".bak")
            _atomic_write_text(backup_path, target_path.read_text(encoding="utf-8"))
            logger.info(f"Created backup: {backup_path}")

        _atomic_write_text(target_path, df.to_csv(index=False))

        logger.info(f"Migrated ground truth {csv_path} to schema format")

        return target_path


def migrate_all_agents(agents_dir: Path, dry_run: bool = True) -> List[Dict[str, Any]]:
    """Migrate all agents in a directory.

    Args:
        agents_dir: Directory containing agent JSON files.
        dry_run: If True, only report what would be migrated.

    Returns:
        List of migration reports.
    """
    migrator = AgentMigrator()
    reports = []

    for agent_file in sorted(Path(agents_dir).glob("*.json")):
        if agent_file.name.endswith(".meta.json"):
            continue
        try:
            with open(agent_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                raise InvalidDataFormatError(str(agent_file), "JSON object")

            needs_migration = migrator.needs_migration(agent_file)

            if needs_migration:
                report = {
                    "path": str(agent_file),
                    "action": "would_migrate" if dry_run else "migrated",
                    "status": "success",
                }

                if not dry_run:
                    try:
                        migrator.migrate(agent_file)
                    except Exception as e:
                        report["status"] = "failed"
                        report["error"] = str(e)

                reports.append(report)
            else:
                reports.append({
                    "path": str(agent_file),
                    "action": "skip",
                    "status": "up_to_date",
                })

        except Exception as e:
            reports.append({
                "path": str(agent_file),
                "action": "skip",
                "status": "error",
                "error": str(e),
            })

    return reports


def migrate_all_ground_truth(
    ground_truth_dir: Path,
    dry_run: bool = True,
    migrator: Optional[GroundTruthMigrator] = None,
) -> List[Dict[str, Any]]:
    """Migrate all ground truth files in a directory.

    Args:
        ground_truth_dir: Directory containing ground truth CSV files.
        dry_run: If True, only report what would be migrated.
        migrator: Optional GroundTruthMigrator instance.

    Returns:
        List of migration reports.
    """
    migrator = migrator or GroundTruthMigrator()
    reports = []

    for csv_file in sorted(Path(ground_truth_dir).glob("*.csv")):
        try:
            task_name = migrator.detect_format(csv_file)

            if task_name:
                if not migrator.needs_migration(csv_file, task_name):
                    reports.append({
                        "path": str(csv_file),
                        "task": task_name,
                        "action": "skip",
                        "status": "up_to_date",
                    })
                    continue

                report = {
                    "path": str(csv_file),
                    "task": task_name,
                    "action": "would_migrate" if dry_run else "migrated",
                    "status": "success",
                }

                if not dry_run:
                    try:
                        migrator.migrate(csv_file, task_name)
                    except Exception as e:
                        report["status"] = "failed"
                        report["error"] = str(e)

                reports.append(report)
            else:
                reports.append({
                    "path": str(csv_file),
                    "action": "skip",
                    "status": "unknown_format",
                })

        except Exception as e:
            reports.append({
                "path": str(csv_file),
                "action": "skip",
                "status": "error",
                "error": str(e),
            })

    return reports
