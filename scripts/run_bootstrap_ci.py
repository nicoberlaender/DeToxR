import argparse
import json
import sys
from pathlib import Path
from typing import List, Set

import numpy as np
import pandas as pd
from sklearn.metrics import (
    hamming_loss,
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import _load_split_from_excel, SUBSTANCE_NAMES
from src.evaluation.evaluator import PolyIntoxicationEvaluator


PRED_COLUMNS = [f"Prediction: {s}" for s in SUBSTANCE_NAMES]


def load_predictions(path: Path, evaluator: PolyIntoxicationEvaluator) -> List[Set[str]]:
    """Load predictions from a JSON file or an Excel file with 'Prediction: ...' columns."""
    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
        missing = [c for c in PRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Excel file is missing prediction columns: {missing}"
            )
        pred_sets = []
        for _, row in df.iterrows():
            substances = set()
            for col, name in zip(PRED_COLUMNS, SUBSTANCE_NAMES):
                if int(row[col]) == 1:
                    substances.add(name)
            pred_sets.append(substances)
        return pred_sets

    with open(path, "r", encoding="utf-8") as f:
        predictions = json.load(f)
    return [evaluator.parse_prediction_string(p) for p in predictions]


def compute_poly_metrics(y_true_matrix: np.ndarray, y_pred_matrix: np.ndarray) -> dict:
    """Compute all poly-intoxication metrics from binary matrices."""
    hamming = hamming_loss(y_true_matrix, y_pred_matrix)

    exact_matches = np.all(y_true_matrix == y_pred_matrix, axis=1).sum()
    exact_match = exact_matches / len(y_true_matrix)

    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true_matrix, y_pred_matrix, average="micro", zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_matrix, y_pred_matrix, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_matrix, y_pred_matrix, average="weighted", zero_division=0
    )
    p_per_label, r_per_label, f1_per_label, _ = precision_recall_fscore_support(
        y_true_matrix, y_pred_matrix, average=None, zero_division=0
    )

    tp = (y_true_matrix * y_pred_matrix).sum(axis=0)
    fp = ((1 - y_true_matrix) * y_pred_matrix).sum(axis=0)
    tn = ((1 - y_true_matrix) * (1 - y_pred_matrix)).sum(axis=0)

    spec_per_label = np.divide(
        tn, tn + fp,
        out=np.zeros_like(tn, dtype=float),
        where=(tn + fp) != 0,
    )
    spec_macro = float(np.mean(spec_per_label))
    fpr_macro = 1.0 - spec_macro
    fnr_macro = 1.0 - float(r_macro)

    return {
        "hamming_loss": float(hamming),
        "exact_match_ratio": float(exact_match),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "f1_micro": float(f1_micro),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "specificity_macro": spec_macro,
        "fpr_macro": fpr_macro,
        "fnr_macro": fnr_macro,
        "precision_per_label": p_per_label.tolist(),
        "recall_per_label": r_per_label.tolist(),
        "f1_per_label": f1_per_label.tolist(),
        "specificity_per_label": spec_per_label.tolist(),
    }


def bootstrap_poly(
    y_true_matrix: np.ndarray,
    y_pred_matrix: np.ndarray,
    all_labels: list,
    n_iterations: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Run bootstrap resampling for poly-intoxication evaluation."""
    rng = np.random.default_rng(seed)
    n_samples = len(y_true_matrix)
    alpha = 1 - confidence_level

    point_estimates = compute_poly_metrics(y_true_matrix, y_pred_matrix)
    overall_keys = [
        "hamming_loss", "exact_match_ratio",
        "precision_micro", "recall_micro", "f1_micro",
        "precision_macro", "recall_macro", "f1_macro",
        "precision_weighted", "recall_weighted", "f1_weighted",
        "specificity_macro", "fpr_macro", "fnr_macro",
    ]
    per_label_keys = [
        "precision_per_label", "recall_per_label",
        "f1_per_label", "specificity_per_label",
    ]

    boot_overall = {k: [] for k in overall_keys}
    boot_per_label = {k: [] for k in per_label_keys}

    for _ in range(n_iterations):
        idx = rng.integers(0, n_samples, size=n_samples)
        m = compute_poly_metrics(y_true_matrix[idx], y_pred_matrix[idx])
        for k in overall_keys:
            boot_overall[k].append(m[k])
        for k in per_label_keys:
            boot_per_label[k].append(m[k])

    results = {"point_estimates": {}, "per_label": {}}

    for k in overall_keys:
        vals = np.array(boot_overall[k])
        lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        results["point_estimates"][k] = {
            "value": point_estimates[k],
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "std": float(np.std(vals)),
        }

    for k in per_label_keys:
        arr = np.array(boot_per_label[k])  # (n_iterations, n_labels)
        metric_name = k.replace("_per_label", "")
        results["per_label"][metric_name] = {}
        for j, label in enumerate(all_labels):
            col = arr[:, j]
            lo, hi = np.percentile(col, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            results["per_label"][metric_name][label] = {
                "value": float(point_estimates[k][j]),
                "ci_lower": float(lo),
                "ci_upper": float(hi),
                "std": float(np.std(col)),
            }

    return results


# For paired difference delta = metric(name_a) - metric(name_b): whether larger delta favors name_a.
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "hamming_loss": False,
    "exact_match_ratio": True,
    "precision_micro": True,
    "recall_micro": True,
    "f1_micro": True,
    "precision_macro": True,
    "recall_macro": True,
    "f1_macro": True,
    "precision_weighted": True,
    "recall_weighted": True,
    "f1_weighted": True,
    "specificity_macro": True,
    "fpr_macro": False,
    "fnr_macro": False,
}


def paired_bootstrap_compare(
    y_true_matrix: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    all_labels: list,
    n_iterations: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
    name_a: str = "A",
    name_b: str = "B",
    metric_keys: list[str] | None = None,
) -> dict:
    """Paired bootstrap: same resampling indices for both predictors.

    For each metric, delta = metric(A) - metric(B) on each bootstrap replicate.
    Confidence intervals for delta are percentile intervals over those replicates.

    Significance vs. no advantage for A (bootstrap percentile CI excluding zero):
    - If higher is better for the metric, a positive improvement for A means delta > 0.
    - If lower is better (e.g. hamming_loss), improvement for A means delta < 0.

    This is the appropriate comparison when both systems are scored on identical cases;
    separate (unpaired) bootstrap CIs for A and B are conservative and ignore pairing.

    metric_keys: subset of overall metric names to compute (default: all poly metrics).
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true_matrix)
    alpha = 1 - confidence_level

    all_overall_keys = [
        "hamming_loss", "exact_match_ratio",
        "precision_micro", "recall_micro", "f1_micro",
        "precision_macro", "recall_macro", "f1_macro",
        "precision_weighted", "recall_weighted", "f1_weighted",
        "specificity_macro", "fpr_macro", "fnr_macro",
    ]
    if metric_keys is None:
        overall_keys = all_overall_keys
    else:
        unknown = set(metric_keys) - set(all_overall_keys)
        if unknown:
            raise ValueError(
                "metric_keys contains unknown entries: "
                + ", ".join(sorted(unknown))
            )
        overall_keys = list(metric_keys)

    point_a = compute_poly_metrics(y_true_matrix, y_pred_a)
    point_b = compute_poly_metrics(y_true_matrix, y_pred_b)

    boot_delta: dict[str, list[float]] = {k: [] for k in overall_keys}

    for _ in range(n_iterations):
        idx = rng.integers(0, n_samples, size=n_samples)
        m_a = compute_poly_metrics(y_true_matrix[idx], y_pred_a[idx])
        m_b = compute_poly_metrics(y_true_matrix[idx], y_pred_b[idx])
        for k in overall_keys:
            boot_delta[k].append(float(m_a[k] - m_b[k]))

    per_metric: dict[str, dict] = {}
    for k in overall_keys:
        deltas = np.array(boot_delta[k])
        lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        obs = float(point_a[k] - point_b[k])
        higher_better = METRIC_HIGHER_IS_BETTER[k]
        favorable = (obs > 0) if higher_better else (obs < 0)
        ci_excludes_zero = bool(lo > 0 or hi < 0)
        ci_favorable = bool(hi < 0) if not higher_better else bool(lo > 0)
        # One-sided bootstrap p for H1: A better than B (percentile of null side).
        if higher_better:
            p_one_sided = float(np.mean(deltas <= 0))
        else:
            p_one_sided = float(np.mean(deltas >= 0))
        p_two_sided = float(min(1.0, 2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))
        per_metric[k] = {
            "delta_point": obs,
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "std": float(np.std(deltas)),
            "higher_is_better": higher_better,
            "favorable_for_a": favorable,
            "ci_excludes_zero_two_sided": ci_excludes_zero,
            "ci_entirely_favorable_for_a": ci_favorable,
            "p_one_sided_a_better": p_one_sided,
            "p_two_sided": p_two_sided,
        }

    return {
        "name_a": name_a,
        "name_b": name_b,
        "per_metric": per_metric,
        "metadata": {
            "n_iterations": n_iterations,
            "confidence_level": confidence_level,
            "seed": seed,
            "n_samples": int(n_samples),
        },
    }


def print_results(results: dict, all_labels: list):
    """Pretty-print bootstrap CI results."""
    print("\n" + "=" * 90)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS - Polyintoxication")
    print("=" * 90)

    print(f"\n{'Metric':<25} {'Value':>10} {'95% CI':>22} {'Std':>10}")
    print("-" * 70)
    for k, v in results["point_estimates"].items():
        name = k.replace("_", " ").title()
        print(
            f"{name:<25} {v['value']:>10.4f} "
            f"[{v['ci_lower']:.4f}, {v['ci_upper']:.4f}] "
            f"{v['std']:>10.4f}"
        )

    for metric_name, label_data in results["per_label"].items():
        print(f"\nPer-Label {metric_name.replace('_', ' ').title()}:")
        print(f"  {'Substance':<35} {'Value':>8} {'95% CI':>22} {'Std':>8}")
        print("  " + "-" * 76)
        for label in all_labels:
            v = label_data[label]
            print(
                f"  {label:<35} {v['value']:>8.4f} "
                f"[{v['ci_lower']:.4f}, {v['ci_upper']:.4f}] "
                f"{v['std']:>8.4f}"
            )

    print("\n" + "=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description="Compute bootstrap 95%% confidence intervals for poly-intoxication evaluation metrics"
    )
    parser.add_argument(
        "--predictions", type=str, required=True,
        help="Path to predictions file (JSON or Excel with 'Prediction: ...' columns)",
    )
    parser.add_argument(
        "--ground-truth", type=str, default=None,
        help="Path to ground truth Excel file (default: data/test_split.xlsx)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="evaluation",
        help="Directory to save bootstrap results (default: evaluation)",
    )
    parser.add_argument(
        "--n-iterations", type=int, default=10000,
        help="Number of bootstrap iterations (default: 10000)",
    )
    parser.add_argument(
        "--confidence-level", type=float, default=0.95,
        help="Confidence level for intervals (default: 0.95)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    gt_path = Path(args.ground_truth) if args.ground_truth else Path("data/test_split.xlsx")

    ci_pct = int(args.confidence_level * 100)
    print("=" * 90)
    print(f"BOOTSTRAP {ci_pct}% CONFIDENCE INTERVALS")
    print("=" * 90)
    print(f"\n  Predictions:      {args.predictions}")
    print(f"  Ground truth:     {gt_path}")
    print(f"  Iterations:       {args.n_iterations}")
    print(f"  Confidence level: {args.confidence_level}")
    print(f"  Seed:             {args.seed}")
    print()

    print("Loading ground truth...")
    dataset = _load_split_from_excel(gt_path, gt_path.stem)

    ground_truth_sets = [set(sample["substances"]) for sample in dataset]

    evaluator = PolyIntoxicationEvaluator()
    predictions_path = Path(args.predictions)
    print("Loading predictions...")
    y_pred_sets = load_predictions(predictions_path, evaluator)

    all_labels = evaluator.substance_names
    pred_labels = set()
    for ps in y_pred_sets:
        pred_labels.update(ps)
    unknown = pred_labels - set(all_labels)
    if unknown:
        print(f"\nWarning: Unknown substances in predictions: {unknown}")
        all_labels = all_labels + sorted(unknown)

    y_true_matrix = evaluator.sets_to_binary_matrix(ground_truth_sets, all_labels)
    y_pred_matrix = evaluator.sets_to_binary_matrix(y_pred_sets, all_labels)

    print(f"\nRunning {args.n_iterations} bootstrap iterations...")
    results = bootstrap_poly(
        y_true_matrix=y_true_matrix,
        y_pred_matrix=y_pred_matrix,
        all_labels=all_labels,
        n_iterations=args.n_iterations,
        confidence_level=args.confidence_level,
        seed=args.seed,
    )
    results["metadata"] = {
        "labels": all_labels,
        "predictions_file": str(args.predictions),
        "ground_truth_file": str(gt_path),
        "n_iterations": args.n_iterations,
        "confidence_level": args.confidence_level,
        "seed": args.seed,
        "n_samples": len(dataset),
    }
    print_results(results, all_labels)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{predictions_path.stem}_bootstrap_ci.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
