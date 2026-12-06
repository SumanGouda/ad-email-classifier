import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.data_io_helper import clean_dataframe, read_csv_to_dataframe  # noqa: E402

TEXT_COLUMNS = ["subject", "body"]

# row 1 duplicates row 0 once whitespace is stripped; rows 2 and 3 are the same
# email with conflicting labels; row 4 is empty; row 6 has no label.
RAW = pd.DataFrame({
    "subject": ["Sale", "Sale ", "Hi", "Hi", None, "Deal", "Promo"],
    "body": ["50% off", "50% off", "hello", "hello", None, "now", "x"],
    "category": pd.array([1, 1, 2, 3, 4, 5, None], dtype="Int64"),
})


@pytest.mark.parametrize(
    "has_header, column_names, expected_columns",
    [
        (True, None, ["text", "label"]),                     # use the file's own header
        (False, None, [0, 1]),                               # no header: pandas numbers the columns
        (True, ["body", "category"], ["body", "category"]),  # custom names replace the header row
        (False, ["body", "category"], ["body", "category"]), # custom names on a headerless file
    ],
)
def test_read_csv_to_dataframe(tmp_path, has_header, column_names, expected_columns):
    lines = (["text,label"] if has_header else []) + ["hello,0", "world,1"]
    csv_path = tmp_path / "emails.csv"
    csv_path.write_text("\n".join(lines) + "\n")

    df = read_csv_to_dataframe(csv_path, column_names=column_names, has_header=has_header)

    assert list(df.columns) == expected_columns
    assert len(df) == 2                  # the header row is never counted as data
    assert df.iloc[0, 0] == "hello"


@pytest.mark.parametrize(
    "target_column, expected",
    [
        ("category", {
            "rows_in": 7, "missing_text_cells_filled": 2, "missing_target_removed": 1,
            "empty_rows_removed": 1, "conflicting_groups": 1, "duplicates_removed": 2,
            "rows_out": 3, "class_distribution_after": {"1": 1, "2": 1, "5": 1},
        }),
        (None, {  # unlabeled (test) set: no label-based steps
            "rows_in": 7, "missing_text_cells_filled": 2,
            "empty_rows_removed": 1, "duplicates_removed": 2, "rows_out": 4,
        }),
    ],
)
def test_clean_dataframe(target_column, expected):
    data = RAW if target_column else RAW.drop(columns="category")
    original = data.copy()

    df_clean, report = clean_dataframe(data, TEXT_COLUMNS, target_column)

    for key, value in expected.items():
        assert report[key] == value, key
    if target_column is None:
        assert not {"conflicting_groups", "missing_target_removed"} & report.keys()

    assert len(df_clean) == report["rows_out"]
    assert not df_clean.duplicated(subset=TEXT_COLUMNS).any()
    assert not df_clean[TEXT_COLUMNS].isna().any().any()
    assert (df_clean[TEXT_COLUMNS] == df_clean[TEXT_COLUMNS].apply(lambda c: c.str.strip())).all().all()
    assert data.equals(original)      # the input DataFrame is not modified
    json.dumps(report)                # the report is JSON-safe


def test_clean_dataframe_single_str_column():
    # columns can be a plain string instead of a list
    df = pd.DataFrame({
        "text": ["  hello  ", "hello", "", None],
        "category": [0, 0, 1, 2],
    })
    original = df.copy()

    df_clean, report = clean_dataframe(df, columns="text", target_column="category")

    assert report["columns"] == ["text"]
    assert report["missing_text_cells_filled"] == 1   # the None
    assert report["empty_rows_removed"] == 2          # "" and the None (now "")
    assert report["duplicates_removed"] == 1          # "  hello  " == "hello" after stripping
    assert report["rows_out"] == 1
    assert df_clean["text"].tolist() == ["hello"]
    assert df.equals(original)                        # the input is not modified
