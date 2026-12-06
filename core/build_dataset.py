import sys
import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_io_helper import read_csv_to_dataframe, clean_dataframe
from config.config import (
    raw_data_folder, processed_data_folder, csv_filename,
    text_columns, target_column
)


def main() -> None:
    """Read the raw CSV into a DataFrame and save it to the processed folder."""
    src = raw_data_folder / csv_filename
    if not src.exists():
        print(f"Error: Raw data file not found at '{src}'. Aborting.")
        return

    dst = processed_data_folder / csv_filename
    dst.parent.mkdir(parents=True, exist_ok=True)

    df = read_csv_to_dataframe(src, has_header=True)
    df, report = clean_dataframe(df, columns=text_columns, target_column=target_column)

    keep_cols = [text_columns] if target_column is None else [text_columns, target_column]
    keep_cols = list(dict.fromkeys(keep_cols))
    df = df[keep_cols]

    metadata_dir = processed_data_folder / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"metadata_{Path(csv_filename).stem}.json"

    df.to_csv(dst, index=False)
    print(f"DataFrame saved to {dst}")

    runs = json.loads(metadata_path.read_text()) if metadata_path.exists() else []
    runs.append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": csv_filename,
        **report,
    })
    metadata_path.write_text(json.dumps(runs, indent=2))
    print(f"Metadata saved to {metadata_path}")

if __name__ == "__main__":
    main()
