import argparse
from pathlib import Path

from utils import (
    DEFAULT_ENGLISH_CSV,
    DEFAULT_MODEL_DIR,
    DEFAULT_URDU_CSV,
    build_prototypes,
    evaluate,
    predict_csv,
    read_manifest,
    split_by_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="POLY-SIM/FAME prototype baseline")
    parser.add_argument("--english-csv", type=Path, default=DEFAULT_ENGLISH_CSV)
    parser.add_argument("--urdu-csv", type=Path, default=DEFAULT_URDU_CSV)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default=None, help="cuda:0 or cpu. Defaults to auto for audio extraction.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build speaker prototype model")
    build_parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    build_parser.add_argument("--device", default=None)
    build_parser.add_argument("--val-ratio", type=float, default=0.0)
    build_parser.add_argument("--seed", type=int, default=2026)
    build_parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit")
    build_parser.add_argument("--batch-size", type=int, default=16, help="Audio batch size for feature extraction")
    build_parser.add_argument("--face-workers", type=int, default=4, help="Threads for fallback face extraction")
    build_parser.add_argument("--audio-only", action="store_true")
    build_parser.add_argument("--face-only", action="store_true")

    eval_parser = subparsers.add_parser("eval", help="Evaluate on a video-level validation split")
    eval_parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    eval_parser.add_argument("--device", default=None)
    eval_parser.add_argument("--val-ratio", type=float, default=0.2)
    eval_parser.add_argument("--seed", type=int, default=2026)
    eval_parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit")
    eval_parser.add_argument("--audio-weight", type=float, default=0.6)
    eval_parser.add_argument("--batch-size", type=int, default=16)
    eval_parser.add_argument("--face-workers", type=int, default=4)
    eval_parser.add_argument("--skip-build", action="store_true", help="Reuse an existing model-dir")

    pred_parser = subparsers.add_parser("predict-csv", help="Predict labels for a CSV")
    pred_parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    pred_parser.add_argument("--device", default=None)
    pred_parser.add_argument("--input-csv", type=Path, required=True)
    pred_parser.add_argument("--output-csv", type=Path, required=True)
    pred_parser.add_argument("--mode", choices=["multimodal", "audio"], default="multimodal")
    pred_parser.add_argument("--audio-weight", type=float, default=0.6)
    pred_parser.add_argument("--batch-size", type=int, default=16)
    pred_parser.add_argument("--face-workers", type=int, default=4)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = read_manifest([args.english_csv, args.urdu_csv])

    if args.command == "build":
        if args.max_rows:
            data = data.head(args.max_rows).copy()
        train_data, _ = split_by_video(data, args.val_ratio, args.seed)
        build_prototypes(
            train_data,
            args.model_dir,
            use_audio=not args.face_only,
            use_face=not args.audio_only,
            device=args.device,
            batch_size=args.batch_size,
            face_workers=args.face_workers,
        )
    elif args.command == "eval":
        if args.max_rows:
            data = data.head(args.max_rows).copy()
        train_data, val_data = split_by_video(data, args.val_ratio, args.seed)
        if not args.skip_build:
            print("building prototype model from the validation training split")
            build_prototypes(
                train_data,
                args.model_dir,
                device=args.device,
                batch_size=args.batch_size,
                face_workers=args.face_workers,
            )
        evaluate(
            val_data,
            args.model_dir,
            args.audio_weight,
            args.device,
            batch_size=args.batch_size,
            face_workers=args.face_workers,
        )
    elif args.command == "predict-csv":
        predict_csv(
            args.input_csv,
            args.output_csv,
            args.model_dir,
            args.mode,
            args.audio_weight,
            args.device,
            batch_size=args.batch_size,
            face_workers=args.face_workers,
        )


if __name__ == "__main__":
    main()
