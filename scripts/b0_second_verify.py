"""Verify second-B0 replays and write paired first/second development results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

EXPECTED_PARAMS = {"LLPSense": 135681, "RNAPSEC": 135169}
METRICS = ("ap", "auroc", "mcc", "brier")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_predictions(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def verify(first_run: Path, second_run: Path, tests_run: int) -> dict:
    result = {
        "status": "passed",
        "generated_at": datetime.now().astimezone().isoformat(),
        "scope": "complete_author_binary_b0_second_direct_fusion",
        "tests_run": tests_run,
        "paired_first_run": str(first_run),
        "second_run": str(second_run),
        "outer_holdout_scored": 0,
        "tasks": {},
    }
    for source in ("LLPSense", "RNAPSEC"):
        prefix = source.lower()
        first = json.loads((first_run / f"{prefix}_fit_final/summary.json").read_text())
        second = json.loads((second_run / f"{prefix}_fit/summary.json").read_text())
        replay = json.loads((second_run / f"{prefix}_fit_replay/summary.json").read_text())
        fit_dir = second_run / f"{prefix}_fit"
        replay_dir = second_run / f"{prefix}_fit_replay"
        assert second["params"] == EXPECTED_PARAMS[source]
        assert second["outer_holdout_scored"] == replay["outer_holdout_scored"] == 0
        assert second["preprocessing"]["missing_mask_input"] is False
        assert second["preprocessing"]["all_conditions_finite"] is True
        for key in ("original_records_sha256", "model_inputs_sha256", "pooled_sha256"):
            assert first[key] == second[key] == replay[key]
        for key in ("original_train", "weighted_train_points", "validation_true_points", "validation_all_expanded", "validation_groups"):
            assert first[key] == second[key] == replay[key]
        hashes = {}
        for name in ("history.tsv", "validation_predictions.tsv", "b0_weights.npz"):
            left, right = sha(fit_dir / name), sha(replay_dir / name)
            assert left == right, f"Non-identical replay: {source} {name}"
            hashes[name] = left
        left_summary, right_summary = dict(second), dict(replay)
        left_summary.pop("seconds")
        right_summary.pop("seconds")
        assert left_summary == right_summary
        first_predictions = read_predictions(first_run / f"{prefix}_fit_final/validation_predictions.tsv")
        second_predictions = read_predictions(fit_dir / "validation_predictions.tsv")
        assert len(second_predictions) == second["validation_all_expanded"]
        assert [
            (row["expanded_id"], row["original_id"], row["group"], row["label"], row["true_point"])
            for row in first_predictions
        ] == [
            (row["expanded_id"], row["original_id"], row["group"], row["label"], row["true_point"])
            for row in second_predictions
        ]
        comparison = {}
        for scope in ("true_points", "all_expanded"):
            comparison[scope] = {
                metric: second["metrics"][scope][metric] - first["metrics"][scope][metric]
                for metric in METRICS
            }
        result["tasks"][source] = {
            "input_width": second["input_width"],
            "params_first": first["params"],
            "params_second": second["params"],
            "params_delta": second["params"] - first["params"],
            "epochs": second["epochs"],
            "best_epoch": second["best_epoch"],
            "first_metrics": first["metrics"],
            "second_metrics": second["metrics"],
            "delta_second_minus_first": comparison,
            "validation_mcc_threshold": second["validation_mcc_threshold"],
            "artifact_sha256": hashes,
            "identical_replay": True,
            "paired_prediction_rows": len(second_predictions),
            "outer_holdout_scored": 0,
        }
    result["source_code_sha256"] = sha(Path(__file__))
    with (second_run / "verification.json").open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-run", type=Path, required=True)
    parser.add_argument("--second-run", type=Path, required=True)
    parser.add_argument("--tests-run", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(verify(args.first_run, args.second_run, args.tests_run), ensure_ascii=False))


if __name__ == "__main__":
    main()
