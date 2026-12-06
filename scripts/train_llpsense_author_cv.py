"""Train one requested model on one frozen author fold using existing trainers."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from b0_third_train import train as train_b0
from b1_train import train as train_relation
from training_runtime import PreparedFold

def read_verified(path: Path, digest: str) -> bytes:
    value = path.read_bytes()
    if sha256(value).hexdigest() != digest:
        raise ValueError(f'Fingerprint mismatch: {path}')
    return value


def load_fold(fold: int, run_dir: Path, data: Path) -> PreparedFold:
    features = run_dir / 'features'
    plan_path = run_dir / 'cv_plan.json'
    plan_payload = plan_path.read_bytes()
    plan = json.loads(plan_payload)
    if plan['schema'] != 'llpsense_author_cv_training.v1':
        raise ValueError('Expected the audited author cross-validation plan')
    fold_path = Path(plan['author_fold_path'])
    author = json.loads(read_verified(fold_path, plan['author_fold_sha256']))
    index_path = fold_path.parent / 'fold_indices.npz'
    read_verified(index_path, plan['author_indices_sha256'])
    with np.load(index_path, allow_pickle=False) as arrays:
        source_folds = arrays['fold_by_source_index']
    audit = json.loads((data / 'data_audit.json').read_text())
    originals_bytes = read_verified(data / 'original_records.jsonl', plan['original_records_sha256'])
    model_bytes = read_verified(data / 'model_inputs.jsonl', plan['model_inputs_sha256'])
    if any(audit[key] != plan[key] for key in ('original_records_sha256', 'model_inputs_sha256', 'source_manifest_sha256')):
        raise ValueError('The audited cohort differs from the frozen observations')

    assignments = plan['fold_by_eligible_original']
    originals = {}
    for line in originals_bytes.splitlines():
        row = json.loads(line)
        if row['id'] in assignments:
            canonical = int(source_folds[row['source_index']])
            source_group = row['source_group'].removeprefix('LLPSense:')
            if (row['source'] != 'LLPSense' or canonical != assignments[row['id']]
                    or canonical != author['group_to_validation_fold'][source_group]):
                raise ValueError('Approved observation assignment differs from the author fold')
            originals[row['id']] = row
    if set(originals) != assignments.keys() or len(originals) != plan['kept_originals']:
        raise ValueError('Approved observations differ from the frozen metadata')
    train, validation = [], []
    for line in model_bytes.splitlines():
        row = json.loads(line)
        assigned = assignments.get(row['original_id'])
        if assigned is None:
            continue
        original = originals[row['original_id']]
        row['group'] = original['source_group']
        (validation if assigned == fold else train).append(row)
    measured = [row for row in validation if row['true_point']]
    expected = plan['fold_counts'][fold - 1]
    if (len(train) + len(validation) != plan['kept_model_rows'] or len(validation) != expected['validation_rows']
            or len(measured) != expected['validation_points'] or sum(row['label'] for row in measured) != expected['validation_point_positives']):
        raise ValueError('Prepared fold counts differ from the verified plan')
    for key in ('original_id', 'construct_id', 'group'):
        if {row[key] for row in train} & {row[key] for row in validation}:
            raise ValueError(f'Train and validation share {key}')
    used = {row['construct_id'] for row in train + validation}
    pooled = features / 'pooled.npz'
    read_verified(pooled, plan['pooled_sha256'])
    with np.load(pooled, allow_pickle=False) as arrays:
        vectors = arrays['features']
        identifiers = arrays['construct_ids']
        if (vectors.shape != (len(identifiers), 1045) or len(used) != len(identifiers)
                or set(identifiers) != used or not np.isfinite(vectors).all()):
            raise ValueError('Invalid frozen protein vectors for this cohort')
        embeddings = dict(zip(identifiers, vectors, strict=True))
    metadata = {
        'split_protocol': 'llpsense_author_groupkfold_5', 'author_fold': fold,
        'author_fold_sha256': plan['author_fold_sha256'], 'author_indices_sha256': plan['author_indices_sha256'],
        'author_cohort_plan_sha256': sha256(plan_payload).hexdigest(),
        'validation_order_sha256': sha256(json.dumps([(row['id'], row['group'], row['label']) for row in validation]).encode()).hexdigest(),
        'validation_measured_positives': expected['validation_point_positives'],
    }
    return PreparedFold(originals, train, validation, embeddings, features, audit, {'pooled_sha256': plan['pooled_sha256']}, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Verified CV plan and frozen feature cache')
    parser.add_argument('--data', type=Path, required=True, help='Frozen observations and audit directory')
    parser.add_argument('--fold', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--model', choices=('b0', 'b1', 'b1_global', 'l'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--eval-every-steps', type=int, default=100)
    args = parser.parse_args()
    prepared = load_fold(args.fold, args.run_dir, args.data)
    common = dict(data=args.data, source='LLPSense', outer_fold=args.fold, features=prepared.features_dir,
                  out=args.out, seed=42, lr=0.0003, dropout=0.1, weight_decay=0.0001,
                  batch_size=64, max_steps=args.max_steps, eval_every_steps=args.eval_every_steps,
                  patience_checks=6, device='cuda', selection='bce', prepared_fold=prepared)
    if args.model == 'b0':
        result = train_b0(**common)
    else:
        result = train_relation(**common, chunk_rows_arg=1024,
                                readout_mode='global' if args.model == 'b1_global' else 'pairwise',
                                local_mode='learned' if args.model == 'l' else 'none')
    print(json.dumps({'fold': args.fold, 'model': args.model, 'best_step': result['best_global_step'],
                      'steps': result['total_steps'], 'bce': result['best_selection_value'], 'seconds': result['seconds']}))


if __name__ == '__main__':
    main()
