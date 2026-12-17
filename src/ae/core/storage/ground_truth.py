"""Ground truth repository and functional API for managing ground truth data.

This module provides functions and repository classes for loading ground truth experiment
data from CSV files, grouping them by document, and validating dataset coverage.
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Union

import pandas as pd

from ae.core.exceptions import DataNotFoundError, DataValidationError, InvalidDataFormatError
from ae.core.schema.normalization import is_missing_value_marker
from ae.core.utils import normalize_document_key

logger = logging.getLogger(__name__)

# Valid ID column names (in priority order)
ID_COLUMNS = ["pdf", "filename", "source", "doi", "document"]





def _load_csv(csv_path: Path) -> pd.DataFrame:
    """Load CSV file into pandas DataFrame.

    Args:
        csv_path: Path to CSV file.

    Returns:
        pandas DataFrame.

    Raises:
        DataNotFoundError: If file not found.
        InvalidDataFormatError: If CSV cannot be parsed.
    """
    if not csv_path.exists():
        raise DataNotFoundError("Ground truth CSV", str(csv_path))

    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as e:
        raise InvalidDataFormatError(str(csv_path), "CSV (file is empty)") from e
    except Exception as e:
        raise InvalidDataFormatError(
            str(csv_path), f"CSV (read error: {e})"
        ) from e

    if df.empty:
        logger.warning(f"Ground truth CSV is empty: {csv_path}")
        return df

    # Normalize column names for consistent access
    df.columns = df.columns.str.lower().str.strip()
    _normalize_missing_markers_in_frame(df)
    return df


def _normalize_missing_markers_in_frame(df: pd.DataFrame) -> None:
    """Replace string missing-value markers in GT cells with canonical pandas NA."""
    for col in df.columns:
        series = df[col]
        if series.dtype == object or str(series.dtype).startswith("string"):
            mask = series.map(
                lambda v: isinstance(v, str) and is_missing_value_marker(v)
            )
            if mask.any():
                df[col] = series.mask(mask, other=pd.NA)


def _identify_id_column(df: pd.DataFrame, csv_path: Path) -> str:
    """Identify the ID column in the DataFrame.

    Args:
        df: pandas DataFrame.
        csv_path: Path to CSV file (for error messages).

    Returns:
        Name of the ID column.

    Raises:
        DataValidationError: If no valid ID column found.
    """
    for col in ID_COLUMNS:
        if col in df.columns:
            return col

    raise DataValidationError(
        "Ground truth CSV",
        [
            f"No valid document ID column found in {csv_path}",
            f"Expected one of: {', '.join(ID_COLUMNS)}",
            f"Found columns: {', '.join(df.columns.tolist())}",
        ]
    )


def _group_and_convert(
    df: pd.DataFrame,
    id_column: str,
    row_converter: Callable[[pd.Series], Optional[Any]],
    csv_path: Path,
) -> Dict[str, List[Any]]:
    """Group DataFrame by ID and convert to experiments.

    Args:
        df: pandas DataFrame.
        id_column: Name of ID column.
        row_converter: Function to convert rows to experiments.
        csv_path: Path to CSV file (for error messages).

    Returns:
        Dictionary mapping document keys to lists of experiments.
    """
    gt_data: Dict[str, List[Any]] = {}
    conversion_errors = 0
    total_rows = 0

    norm_keys = df[id_column].where(df[id_column].notna()).map(
        lambda v: normalize_document_key(str(v)) if pd.notna(v) else None
    )

    for doc_key_raw, group in df.groupby(norm_keys, sort=False, dropna=True):
        doc_key = str(doc_key_raw)
        experiments = []

        for idx, row in group.iterrows():
            total_rows += 1
            raw_doc_id = row[id_column]
            try:
                exp = row_converter(row)
                if exp is not None:
                    experiments.append(exp)
                else:
                    logger.debug(
                        f"Row converter returned None for row {idx} in {raw_doc_id}"
                    )
                    conversion_errors += 1
            except Exception as e:
                logger.warning(
                    f"Failed to convert row {idx} for {raw_doc_id}: {e}"
                )
                conversion_errors += 1

        if experiments:
            gt_data.setdefault(doc_key, []).extend(experiments)

    if conversion_errors > 0:
        logger.warning(
            f"Ground truth conversion: {conversion_errors}/{total_rows} rows failed"
        )

    if not gt_data:
        logger.warning(f"No valid experiments found in {csv_path}")

    return gt_data


def load_ground_truth(
    csv_path: Path,
    row_converter: Callable[[pd.Series], Optional[Any]],
) -> Dict[str, List[Any]]:
    """Load ground truth from CSV file.

    Args:
        csv_path: Path to the ground truth CSV file.
        row_converter: Function to convert rows to experiment objects.

    Returns:
        Dictionary mapping document keys to lists of experiments.

    Raises:
        DataNotFoundError: If CSV file not found.
        InvalidDataFormatError: If CSV format is invalid.
        DataValidationError: If data validation fails.
    """
    try:
        df = _load_csv(csv_path)

        if df.empty:
            raise InvalidDataFormatError("Ground truth CSV", "CSV file is empty")

        id_column = _identify_id_column(df, csv_path)
        gt_data = _group_and_convert(df, id_column, row_converter, csv_path)

        logger.info(
            f"Loaded ground truth: {len(gt_data)} documents, "
            f"{sum(len(exps) for exps in gt_data.values())} experiments"
        )

        return gt_data

    except (DataNotFoundError, InvalidDataFormatError, DataValidationError):
        raise
    except Exception as e:
        raise DataValidationError(
            "Ground truth",
            [f"Unexpected error loading ground truth: {e}"]
        ) from e


def validate_coverage(
    gt_data: Dict[str, List[Any]],
    available_docs: Union[Iterable[str], Set[str], List[str]],
) -> Dict[str, Any]:
    """Validate ground truth coverage against available documents.

    Args:
        gt_data: Ground truth data.
        available_docs: Iterable of available document keys.

    Returns:
        Dictionary with coverage information.
    """
    available_set = {normalize_document_key(d) for d in available_docs}
    gt_set = set(gt_data.keys())

    covered = gt_set.intersection(available_set)
    missing = available_set - gt_set
    extra_gt = gt_set - available_set

    total_records = sum(len(recs) for recs in gt_data.values())

    stats = {
        "total_gt_documents": len(gt_set),
        "total_available_documents": len(available_set),
        "total_documents": len(available_set),
        "covered_documents": len(covered),
        "coverage_percentage": (len(covered) / len(available_set) * 100) if available_set else 0.0,
        "missing_documents": sorted(missing),
        "extra_gt_documents": sorted(extra_gt),
        "total_records": total_records,
        "total_experiments": total_records,
    }

    if missing:
        logger.warning(
            f"Ground truth missing for {len(missing)} documents: {list(missing)[:5]}..."
        )
    if extra_gt:
        logger.warning(
            f"Ground truth exists for {len(extra_gt)} unavailable documents"
        )

    return stats


class GroundTruthRepository:
    """Repository for managing ground truth experiment data.

    Note: Maintained for backward compatibility.
    New code should use the functional API (load_ground_truth, etc.).
    """

    def __init__(self):
        """Initialize the ground truth repository."""
        logger.debug("Initialized GroundTruthRepository")

    def _normalize_document_key(self, document_id: str) -> str:
        """Normalize document ID. Added for test compatibility."""
        return normalize_document_key(document_id)

    def load(
        self,
        csv_path: Path,
        row_converter: Callable[[pd.Series], Optional[Any]],
    ) -> Dict[str, List[Any]]:
        """Load ground truth from CSV file."""
        return load_ground_truth(csv_path, row_converter)

    def validate_coverage(
        self,
        gt_data: Dict[str, List[Any]],
        available_documents: Union[Iterable[str], Set[str], List[str]],
    ) -> Dict[str, Any]:
        """Validate ground truth coverage."""
        return validate_coverage(gt_data, available_documents)
