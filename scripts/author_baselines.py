"""Retrain the fixed Author-LLPSense XGBoost and Author-RNAPSEC AdaBoost baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from b0_acceptance_split import apply_development_split
from b0_full_data import read_fold
from b0_third_train import choose_threshold, metric_bundle
from rebuild_bertig import sha

LLPSENSE_COMMIT = "deddce28b2895c23cf564fbe7f8de53a2a679b58"
RNAPSEC_COMMIT = "2c4c7889649a929020c9615a1d50f09aaed60813"
RNAPSEC_DEPTHS = (5, 6, 7, 8, 9, 10, None)
RNAPSEC_LEARNING_RATES = (0.5, 1.0, 1.5, 2.0, 2.5)
RNAPSEC_DROP = (
    "mor_label", "aa_label", "rnapsec_all_col_idx", "protein_sequence", "rna_sequence",
    "protein_name", "aa_rna_label",
)


def llpsense_conditions(sample: dict) -> np.ndarray:
    """Use the exact order in Author-LLPSense LLPSXG.extract."""
    values = [sample["temp"], sample["conc"], sample["pH"]]
    values += list(sample["cagent"]) + list(sample["salt"]) + [sample["glyc"]]
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (13,) or not np.isfinite(result).all():
        raise ValueError("Invalid author LLPSense conditions")
    return result


def rnapsec_feature_columns(columns: list[str]) -> list[str]:
    selected = [name for name in columns if name not in RNAPSEC_DROP]
    if len(selected) != 131 or len(set(selected)) != 131:
        raise ValueError("Author RNAPSEC input must contain exactly 131 features")
    conditions = ["rna_conc_log", "protein_conc_log", "pH", "temp", "ionic_strength"]
    if selected[-5:] != conditions:
        raise ValueError("Author RNAPSEC condition columns differ")
    biological = selected[:-5]
    if sum(name.startswith("protein_") for name in biological) != 29:
        raise ValueError("Author RNAPSEC protein feature width is not 29")
    if sum(name.startswith("rna_") for name in biological) != 97:
        raise ValueError("Author RNAPSEC RNA feature width is not 97")
    return selected


def probabilities_to_logits(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(probability / (1 - probability))


def evaluate(rows: list[dict], probability: np.ndarray, threshold: float) -> dict:
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    return metric_bundle(rows, labels, probabilities_to_logits(probability), threshold)


def save_predictions(path: Path, rows: list[dict], probability: np.ndarray) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("record_id", "original_id", "group", "label", "true_point", "probability"))
        writer.writerows(
            (row["id"], row["original_id"], row["group"], row["label"], int(row["true_point"]), float(value))
            for row, value in zip(rows, probability, strict=True)
        )


def final_metrics(train_rows: list[dict], valid_rows: list[dict], train_probability: np.ndarray, valid_probability: np.ndarray) -> tuple[dict, float]:
    true_indices = np.asarray([index for index, row in enumerate(valid_rows) if row["true_point"]])
    labels = np.asarray([row["label"] for row in valid_rows])
    threshold = choose_threshold(labels[true_indices], valid_probability[true_indices])
    result = {
        "train_true_points": evaluate([row for row in train_rows if row["true_point"]], train_probability[[i for i, row in enumerate(train_rows) if row["true_point"]]], threshold),
        "train_all_expanded": evaluate(train_rows, train_probability, threshold),
        "validation_true_points": evaluate([valid_rows[int(i)] for i in true_indices], valid_probability[true_indices], threshold),
        "validation_all_expanded": evaluate(valid_rows, valid_probability, threshold),
    }
    return result, threshold


def run_llpsense(data: Path, author_npz: Path, features: Path, split: Path, out: Path) -> dict:
    start = time.monotonic()
    originals, rows, audit = read_fold(data, "LLPSense", 0)
    mapping = json.loads(split.read_text())
    mapping["file_sha256"] = sha(split.read_bytes())
    train_rows, valid_rows, split_metadata = apply_development_split(rows, mapping, audit, 0, "LLPSense")
    original_by_id = {row["id"]: row for row in originals if row["source"] == "LLPSense"}
    author_rows = np.load(author_npz, allow_pickle=True)["data"]
    by_original: dict[int, list[dict]] = {}
    for sample in author_rows:
        by_original.setdefault(int(sample["seq_id"]), []).append(sample)
    feature_data = np.load(features / "author_prott5_eos_mean.npz", allow_pickle=False)
    feature_map = {str(name): feature_data["features"][i] for i, name in enumerate(feature_data["construct_ids"])}
    feature_audit = json.loads((features / "embedding_summary.json").read_text())
    if feature_audit["author_commit"] != LLPSENSE_COMMIT or feature_audit["constructs"] != len(feature_map):
        raise ValueError("Author feature cache does not match the fixed LLPSense commit")

    def matrix(selected: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        vectors = []
        counts_by_original = {}
        for item in rows:
            counts_by_original[item["original_id"]] = counts_by_original.get(item["original_id"], 0) + 1
        for row in selected:
            original = original_by_id[row["original_id"]]
            samples = by_original[int(original["source_index"])]
            sample = samples[int(row["source_expanded_index"])]
            if int(sample["score"]) != row["label"] or len(samples) != counts_by_original[row["original_id"]]:
                raise ValueError("Author NPZ and fixed expanded mapping differ")
            protein = np.asarray(feature_map[row["construct_id"]], dtype=np.float32)
            vectors.append(np.concatenate([protein, llpsense_conditions(sample)]))
        result = np.stack(vectors)
        labels = np.asarray([row["label"] for row in selected], dtype=np.int64)
        if result.shape != (len(selected), 1037) or not np.isfinite(result).all():
            raise ValueError("Invalid Author-LLPSense input matrix")
        return result, labels

    x_train, y_train = matrix(train_rows)
    x_valid, y_valid = matrix(valid_rows)
    params = {
        "n_estimators": 877, "max_depth": 14, "learning_rate": 0.023722174554030036,
        "min_child_weight": 2, "colsample_bytree": 0.5655509178160505,
        "subsample": 0.5482175662874387, "gamma": 0.0012682360748828933,
        "reg_lambda": 0.3024802937837069, "reg_alpha": 0.04238171400820899,
        "random_state": 42, "objective": "binary:logistic", "booster": "gbtree",
        "eval_metric": "logloss", "device": "cuda:0", "sampling_method": "uniform",
    }
    model = xgb.XGBClassifier(**params)
    model.fit(x_train, y_train)
    train_probability = model.predict_proba(x_train)[:, 1]
    valid_probability = model.predict_proba(x_valid)[:, 1]
    metrics, threshold = final_metrics(train_rows, valid_rows, train_probability, valid_probability)
    out.mkdir(parents=True, exist_ok=False)
    save_predictions(out / "validation_predictions.tsv", valid_rows, valid_probability)
    with (out / "model.pkl").open("xb") as handle:
        pickle.dump(model, handle)
    summary = {
        "model": "Author-LLPSense XGBoost", "author_commit": LLPSENSE_COMMIT,
        "source": "LLPSense", "outer_fold": 0, "seed": 42,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "author_npz_sha256": sha(author_npz.read_bytes()),
        "author_feature_sha256": feature_audit["feature_sha256"],
        "train_expanded": len(train_rows), "validation_true_points": sum(row["true_point"] for row in valid_rows),
        "validation_all_expanded": len(valid_rows),
        "validation_groups": len({row["group"] for row in valid_rows}),
        "train_prevalence_expanded": float(y_train.mean()),
        "validation_prevalence_true": float(y_valid[[i for i, row in enumerate(valid_rows) if row["true_point"]]].mean()),
        "feature_width": 1037, "parameters": params, "sample_weight": None,
        "xgboost": xgb.__version__, "sklearn": sklearn.__version__,
        "validation_mcc_threshold": threshold, "metrics": metrics,
        "source_code_sha256": sha(Path(__file__).read_bytes()),
        "outer_holdout_scored": 0, "seconds": round(time.monotonic() - start, 2),
        **split_metadata,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def make_rnapsec_model(max_depth: int | None, learning_rate: float) -> AdaBoostClassifier:
    base = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    return AdaBoostClassifier(
        base_estimator=base, n_estimators=50, learning_rate=learning_rate,
        random_state=42, algorithm="SAMME.R",
    )


def run_rnapsec(data: Path, author_csv: Path, out: Path) -> dict:
    start = time.monotonic()
    if sklearn.__version__ != "1.2.2":
        raise ValueError("Author-RNAPSEC requires the shared environment with scikit-learn 1.2.2")
    originals, rows, audit = read_fold(data, "RNAPSEC", 0)
    train_rows = [row for row in rows if row["split_by_fold"]["0"] == "train"]
    valid_rows = [row for row in rows if row["split_by_fold"]["0"] == "validation"]
    if (len(train_rows), len(valid_rows)) != (514, 116):
        raise ValueError("RNAPSEC common fold-0 development counts differ")
    original_by_id = {row["id"]: row for row in originals if row["source"] == "RNAPSEC"}
    frame = pd.read_csv(author_csv, index_col=False)
    frame = frame[frame["mor_label"].isin([0, 1])].drop_duplicates().reset_index(drop=True)
    columns = rnapsec_feature_columns(list(frame.columns))
    frame = frame.set_index("rnapsec_all_col_idx", drop=False)
    if frame.index.has_duplicates:
        raise ValueError("Duplicate rnapsec_all_col_idx after author filtering")

    def matrix(selected: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source_indices = [int(original_by_id[row["original_id"]]["source_index"]) for row in selected]
        missing = sorted(set(source_indices) - set(frame.index))
        if missing:
            raise ValueError(f"Author RNAPSEC rows missing: {missing}")
        selected_frame = frame.loc[source_indices]
        labels = selected_frame["mor_label"].to_numpy(dtype=np.int64)
        expected = np.asarray([row["label"] for row in selected], dtype=np.int64)
        if not np.array_equal(labels, expected):
            raise ValueError("Author RNAPSEC labels differ from fixed labels")
        values = selected_frame[columns].to_numpy(dtype=np.float64)
        condition_values = selected_frame[list(columns[-5:])].to_numpy(dtype=np.float64)
        expected_conditions = np.asarray([original_by_id[row["original_id"]]["conditions"] for row in selected])
        if not np.allclose(condition_values, expected_conditions, rtol=0, atol=1e-12):
            raise ValueError("Author RNAPSEC conditions differ from fixed records")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite Author RNAPSEC feature")
        groups = np.asarray([row["group"] for row in selected])
        return values, labels, groups

    x_train, y_train, group_train = matrix(train_rows)
    x_valid, y_valid, _ = matrix(valid_rows)
    if {row["group"] for row in train_rows} & {row["group"] for row in valid_rows}:
        raise ValueError("RNAPSEC protected group crosses Train/Validation")
    cv_rows = []
    best = None
    best_score = -np.inf
    n_splits = 3
    while n_splits >= 2:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(splitter.split(x_train, y_train, group_train))
        if all(len(np.unique(y_train[valid])) == 2 and len(np.unique(y_train[train])) == 2 for train, valid in folds):
            break
        n_splits -= 1
    else:
        raise ValueError("No feasible grouped RNAPSEC inner validation")
    for max_depth in RNAPSEC_DEPTHS:
        for learning_rate in RNAPSEC_LEARNING_RATES:
            scores = []
            for fold, (inner_train, inner_valid) in enumerate(folds):
                candidate = make_rnapsec_model(max_depth, learning_rate)
                candidate.fit(x_train[inner_train], y_train[inner_train])
                probability = candidate.predict_proba(x_train[inner_valid])[:, 1]
                score = float(roc_auc_score(y_train[inner_valid], probability))
                scores.append(score)
                cv_rows.append({
                    "max_depth": "None" if max_depth is None else max_depth,
                    "learning_rate": learning_rate, "inner_fold": fold, "auroc": score,
                })
            mean_score = float(np.mean(scores))
            # Fixed tie rule: retain the first candidate in depth-list then ascending-learning-rate order.
            if mean_score > best_score:
                best_score = mean_score
                best = (max_depth, learning_rate)
    model = make_rnapsec_model(*best)
    model.fit(x_train, y_train)
    train_probability = model.predict_proba(x_train)[:, 1]
    valid_probability = model.predict_proba(x_valid)[:, 1]
    metrics, threshold = final_metrics(train_rows, valid_rows, train_probability, valid_probability)
    out.mkdir(parents=True, exist_ok=False)
    save_predictions(out / "validation_predictions.tsv", valid_rows, valid_probability)
    with (out / "inner_cv.tsv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cv_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(cv_rows)
    with (out / "model.pkl").open("xb") as handle:
        pickle.dump(model, handle)
    summary = {
        "model": "Author-RNAPSEC AdaBoost", "author_commit": RNAPSEC_COMMIT,
        "source": "RNAPSEC", "outer_fold": 0, "seed": 42,
        "original_records_sha256": audit["original_records_sha256"],
        "model_inputs_sha256": audit["model_inputs_sha256"],
        "author_csv_sha256": sha(author_csv.read_bytes()),
        "feature_columns": columns, "feature_width": 131,
        "feature_groups": {"protein": 29, "rna": 97, "conditions": 5},
        "train": len(train_rows), "validation": len(valid_rows),
        "validation_groups": len({row["group"] for row in valid_rows}),
        "inner_group_folds": n_splits, "inner_candidates": 35,
        "inner_selection_metric": "mean positive-probability AUROC",
        "inner_tie_rule": "first in max_depth [5,6,7,8,9,10,None], then learning_rate [0.5,1,1.5,2,2.5]",
        "selected_max_depth": best[0], "selected_learning_rate": best[1],
        "selected_inner_mean_auroc": best_score, "n_estimators": 50, "algorithm": "SAMME.R",
        "train_prevalence": float(y_train.mean()), "validation_prevalence": float(y_valid.mean()),
        "sklearn": sklearn.__version__, "validation_mcc_threshold": threshold,
        "metrics": metrics, "source_code_sha256": sha(Path(__file__).read_bytes()),
        "outer_holdout_scored": 0, "seconds": round(time.monotonic() - start, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="model", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True)
    llpsense = subparsers.add_parser("llpsense", parents=[common])
    llpsense.add_argument("--author-npz", type=Path, required=True)
    llpsense.add_argument("--features", type=Path, required=True)
    llpsense.add_argument("--development-split", type=Path, required=True)
    rnapsec = subparsers.add_parser("rnapsec", parents=[common])
    rnapsec.add_argument("--author-csv", type=Path, required=True)
    args = parser.parse_args()
    if args.model == "llpsense":
        result = run_llpsense(args.data, args.author_npz, args.features, args.development_split, args.out)
    else:
        result = run_rnapsec(args.data, args.author_csv, args.out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
