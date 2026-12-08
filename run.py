"""Main CLI entrypoint for Indonesian Wikipedia NER pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.ner_id.config import DEFAULT_SEED, get_output_paths
from src.ner_id.data import run_prepare
from src.ner_id.pipeline import run_evaluate, run_train
from src.ner_id.predict import run_predict


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Base output directory (default: outputs). Resolved relative to project root.",
    )

    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Named Entity Recognition for Indonesian Wikipedia (WikiAnn id) CLI.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prepare = subparsers.add_parser(
        "prepare",
        parents=[common],
        help="Audit local dataset, filter overlaps/conflicts, and save split assignments.",
    )
    p_prepare.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic subsetting (default: {DEFAULT_SEED}).",
    )
    p_prepare.add_argument(
        "--smoke",
        action="store_true",
        help="Enable deterministic smoke subset (300 train / 150 val / 150 test rows).",
    )
    p_prepare.add_argument("--max-train-rows", type=int, default=None, help="Optional cap on filtered train rows.")
    p_prepare.add_argument("--max-val-rows", type=int, default=None, help="Optional cap on filtered validation rows.")
    p_prepare.add_argument("--max-test-rows", type=int, default=None, help="Optional cap on filtered test rows.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[common],
        help="Train baseline and candidate CRF/token models and select best on validation.",
    )
    p_train.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed stored in effective_config.json (default: {DEFAULT_SEED}).",
    )

    # evaluate
    subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="Reload baseline and selected models and run strict IOB2 evaluation on test.",
    )

    # predict
    p_predict = subparsers.add_parser(
        "predict",
        parents=[common],
        help="Run inference on a JSONL file using saved model artifacts.",
    )
    p_predict.add_argument("--input", required=True, help="Path to input JSONL file.")
    p_predict.add_argument("--output", required=True, help="Path to output JSONL file.")
    p_predict.add_argument(
        "--model",
        choices=["selected", "baseline"],
        default="selected",
        help="Which saved model role to load when --model-dir is omitted (default: selected).",
    )
    p_predict.add_argument(
        "--model-dir",
        default=None,
        help="Optional explicit path to a saved model directory.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_paths = get_output_paths(getattr(args, "output_dir", None))

    if args.command == "prepare":
        audit = run_prepare(
            output_paths=output_paths,
            seed=args.seed,
            smoke=args.smoke,
            max_train_rows=args.max_train_rows,
            max_val_rows=args.max_val_rows,
            max_test_rows=args.max_test_rows,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "prepare",
                    "output_dir": str(output_paths.root),
                    "split_id": audit["split_id"],
                    "final_kept_counts": audit["filtering_summary"]["final_kept_counts"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        selection = run_train(output_paths=output_paths, seed=args.seed)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "train",
                    "output_dir": str(output_paths.root),
                    "selected_model_name": selection["selected_model_name"],
                    "baseline_val_micro_f1": selection["baseline_val_micro_f1"],
                    "selected_val_micro_f1": selection["selected_val_micro_f1"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        final_metrics = run_evaluate(output_paths=output_paths)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "evaluate",
                    "output_dir": str(output_paths.root),
                    "baseline_test_micro_f1": round(
                        final_metrics["test_evaluation"]["baseline"]["micro"]["f1"], 6
                    ),
                    "selected_test_micro_f1": round(
                        final_metrics["test_evaluation"]["selected"]["micro"]["f1"], 6
                    ),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        try:
            outputs = run_predict(
                output_paths=output_paths,
                input_path=args.input,
                output_path=args.output,
                model_role=args.model,
                model_dir=args.model_dir,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"Prediction error: {exc}", file=sys.stderr)
            return 2

        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "predict",
                    "num_predictions": len(outputs),
                    "output_path": str(Path(args.output)),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
