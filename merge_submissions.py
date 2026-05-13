import argparse
import csv
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ENGLISH_INPUT = PROJECT_DIR / "ds" / "v1_val_English.csv"
DEFAULT_URDU_INPUT = PROJECT_DIR / "ds" / "v1_val_Urdu.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_DIR / "artifacts"


def read_predictions(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"prediction file not found: {path}")

    data = pd.read_csv(path)
    if "prediction" not in data.columns:
        raise ValueError(f"{path} must contain a 'prediction' column")
    return data["prediction"].astype(str).tolist()


def read_keys(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"validation csv not found: {path}")

    data = pd.read_csv(path)
    if "key" in data.columns:
        key_column = "key"
    else:
        key_column = data.columns[0]
    return data[key_column].astype(str).tolist()


def write_submission(
    input_csv: Path,
    first_predictions_csv: Path,
    second_predictions_csv: Path,
    output_csv: Path,
    first_column: str,
    second_column: str,
) -> None:
    keys = read_keys(input_csv)
    first_predictions = read_predictions(first_predictions_csv)
    second_predictions = read_predictions(second_predictions_csv)

    if len(keys) != len(first_predictions):
        raise ValueError(
            f"row count mismatch: {input_csv} has {len(keys)} rows, "
            f"but {first_predictions_csv} has {len(first_predictions)} predictions"
        )
    if len(keys) != len(second_predictions):
        raise ValueError(
            f"row count mismatch: {input_csv} has {len(keys)} rows, "
            f"but {second_predictions_csv} has {len(second_predictions)} predictions"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", first_column, second_column])
        writer.writerows(zip(keys, first_predictions, second_predictions))

    print(f"saved {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge FAME v1 validation predictions into competition submission files."
    )
    parser.add_argument("--english-input", type=Path, default=DEFAULT_ENGLISH_INPUT)
    parser.add_argument("--urdu-input", type=Path, default=DEFAULT_URDU_INPUT)
    parser.add_argument("--p3", type=Path, default=DEFAULT_ARTIFACTS_DIR / "v1_val_English_p3.csv")
    parser.add_argument("--p4", type=Path, default=DEFAULT_ARTIFACTS_DIR / "v1_val_English_p4.csv")
    parser.add_argument("--p5", type=Path, default=DEFAULT_ARTIFACTS_DIR / "v1_val_Urdu_p5.csv")
    parser.add_argument("--p6", type=Path, default=DEFAULT_ARTIFACTS_DIR / "v1_val_Urdu_p6.csv")
    parser.add_argument(
        "--english-output",
        type=Path,
        default=PROJECT_DIR / "submission_v1_val_English_English.csv",
    )
    parser.add_argument(
        "--urdu-output",
        type=Path,
        default=PROJECT_DIR / "submission_v1_val_English_Urdu.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_submission(args.english_input, args.p3, args.p4, args.english_output, "p3", "p4")
    write_submission(args.urdu_input, args.p5, args.p6, args.urdu_output, "p5", "p6")


if __name__ == "__main__":
    main()
