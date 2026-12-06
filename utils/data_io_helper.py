import pandas as pd
from pathlib import Path

def read_csv_to_dataframe(file_path: str | Path, column_names: list[str] | None = None, has_header: bool = True,) -> pd.DataFrame:
    """Read a CSV file and return a pandas DataFrame.

    Args:
        file_path: Path to the CSV file.
        column_names: Optional custom column names to apply.
        has_header: Whether the CSV file already contains a header row.
    """
    if column_names is not None:
        header_row = 0 if has_header else None
        return pd.read_csv(file_path, names=column_names, header=header_row)

    header_row = 0 if has_header else None
    return pd.read_csv(file_path, header=header_row)


def _class_counts(s: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def clean_dataframe(df: pd.DataFrame, columns: str | list[str], target_column: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Clean a DataFrame and return it together with a JSON-safe report.

    Args:
        df: The DataFrame to clean (not modified).
        columns: Text column name or list of text column names that define an email.
        target_column: Label column. Use None for an unlabeled set (e.g. test).

    Returns:
        (cleaned DataFrame, report dict)
    """
    cols = [columns] if isinstance(columns, str) else list(columns)
    if not cols:
        raise ValueError("`columns` must not be empty.")

    df = df.copy()
    report = {
        "rows_in": len(df),
        "columns": cols,
        "target_column": target_column,
    }
    report["missing_text_cells_filled"] = int(df[cols].isna().to_numpy().sum())
    for col in cols:
        df[col] = df[col].fillna("").astype(str).str.strip()
    if target_column is not None:
        report["class_distribution_before"] = _class_counts(df[target_column])
        missing = df[target_column].isna()
        report["missing_target_removed"] = int(missing.sum())
        df = df[~missing]
    empty = (df[cols] == "").all(axis=1)
    report["empty_rows_removed"] = int(empty.sum())
    df = df[~empty]
    if target_column is not None:
        conflicts = (
            df.groupby(cols, dropna=False)[target_column]
            .nunique()
            .loc[lambda s: s > 1]
        )
        report["conflicting_groups"] = int(len(conflicts))
    dup_mask = df.duplicated(subset=cols, keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    df = df[~dup_mask].reset_index(drop=True)
    report["rows_out"] = len(df)
    if target_column is not None:
        report["class_distribution_after"] = _class_counts(df[target_column])
    return df, report
