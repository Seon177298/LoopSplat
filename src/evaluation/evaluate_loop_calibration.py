import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


def _safe_probability(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 1e-6, 1.0 - 1e-6)


def load_events(log_path: Path, accept_threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = []
    probabilities = []
    decisions = []
    with open(log_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip() == "":
                continue
            event = json.loads(line)
            label = event.get("label", -1)
            p_loop = event.get("p_loop")
            if label not in (0, 1):
                continue
            if p_loop is None:
                continue
            p_loop = float(p_loop)
            if not np.isfinite(p_loop):
                continue
            labels.append(int(label))
            probabilities.append(p_loop)
            accepted = event.get("accepted")
            if isinstance(accepted, bool):
                decisions.append(bool(accepted))
            else:
                decisions.append(bool(p_loop >= accept_threshold))
    if len(labels) == 0:
        return np.array([]), np.array([]), np.array([])
    labels_array = np.array(labels, dtype=np.int32)
    probs_array = _safe_probability(np.array(probabilities, dtype=np.float64))
    decision_array = np.array(decisions, dtype=bool)
    return labels_array, probs_array, decision_array


def expected_calibration_error(labels: np.ndarray, probabilities: np.ndarray, num_bins: int) -> float:
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    n_samples = len(labels)
    if n_samples == 0:
        return float("nan")
    ece = 0.0
    for idx in range(num_bins):
        left = bins[idx]
        right = bins[idx + 1]
        if idx == num_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        if not np.any(mask):
            continue
        bin_confidence = float(np.mean(probabilities[mask]))
        bin_accuracy = float(np.mean(labels[mask]))
        ece += abs(bin_accuracy - bin_confidence) * (np.sum(mask) / n_samples)
    return float(ece)


def _binary_metrics(labels: np.ndarray, accepted: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum((accepted == 1) & (labels == 1)))
    fp = int(np.sum((accepted == 1) & (labels == 0)))
    fn = int(np.sum((accepted == 0) & (labels == 1)))
    tn = int(np.sum((accepted == 0) & (labels == 0)))
    accept_count = int(np.sum(accepted))
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    recall = tp / (tp + fn) if tp + fn > 0 else float("nan")
    # backward-compatible name: fraction of accepted edges that are false (1-precision when defined)
    false_accept_rate = fp / (tp + fp) if tp + fp > 0 else float("nan")
    # classical false positive rate over negatives
    false_positive_rate = fp / (fp + tn) if fp + tn > 0 else float("nan")
    accept_rate = accept_count / len(labels) if len(labels) > 0 else float("nan")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "precision": float(precision),
        "recall": float(recall),
        "false_accept_rate": float(false_accept_rate),
        "false_positive_rate": float(false_positive_rate),
        "accept_count": accept_count,
        "accept_rate": float(accept_rate),
    }


def plot_reliability_diagram(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
    num_bins: int,
) -> None:
    if plt is None:
        return
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    accuracies = np.full(num_bins, np.nan, dtype=np.float64)
    confidences = np.full(num_bins, np.nan, dtype=np.float64)
    counts = np.zeros(num_bins, dtype=np.int32)

    for idx in range(num_bins):
        left = bins[idx]
        right = bins[idx + 1]
        if idx == num_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        counts[idx] = int(np.sum(mask))
        if counts[idx] == 0:
            continue
        accuracies[idx] = float(np.mean(labels[mask]))
        confidences[idx] = float(np.mean(probabilities[mask]))

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    valid_mask = ~np.isnan(accuracies)
    if np.any(valid_mask):
        plt.bar(
            centers[valid_mask],
            accuracies[valid_mask],
            width=1.0 / num_bins,
            alpha=0.55,
            edgecolor="black",
            label="Empirical accuracy",
        )
        plt.scatter(
            confidences[valid_mask],
            accuracies[valid_mask],
            c="tab:blue",
            s=35,
            label="Bin confidence vs accuracy",
        )
    plt.xlabel("Confidence (p_loop)")
    plt.ylabel("Empirical accuracy")
    plt.title("Loop Closure Reliability Diagram")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=250)
    plt.close()


def plot_risk_coverage_curve(labels: np.ndarray, probabilities: np.ndarray, output_path: Path) -> None:
    if plt is None:
        return
    order = np.argsort(-probabilities)
    labels_sorted = labels[order]
    n_samples = len(labels_sorted)
    coverage = np.arange(1, n_samples + 1, dtype=np.float64) / max(n_samples, 1)
    cumulative_errors = np.cumsum(1 - labels_sorted)
    selective_risk = cumulative_errors / np.arange(1, n_samples + 1, dtype=np.float64)

    plt.figure(figsize=(7, 6))
    plt.plot(coverage, selective_risk, color="tab:red", linewidth=2)
    plt.xlabel("Coverage (fraction accepted by confidence rank)")
    plt.ylabel("Selective risk (false-loop rate)")
    plt.title("Loop Risk-Coverage Curve")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=250)
    plt.close()


def evaluate_loop_calibration(
    log_path: Path,
    output_dir: Path,
    num_bins: int = 15,
    accept_threshold: float = 0.6,
) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels, probabilities, decisions = load_events(log_path, accept_threshold=accept_threshold)
    if len(labels) == 0:
        metrics = {
            "num_labeled_events": 0,
            "ece": float("nan"),
            "nll": float("nan"),
            "brier": float("nan"),
            "positive_count": 0,
            "negative_count": 0,
            "precision": float("nan"),
            "recall": float("nan"),
            "false_accept_rate": float("nan"),
            "false_positive_rate": float("nan"),
            "accept_count": 0,
            "accept_rate": float("nan"),
            "accept_threshold": float(accept_threshold),
            "metric_notes": "accept-based metrics are undefined when accept_count is zero",
        }
        with open(output_dir / "loop_calibration_metrics.json", "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
        return metrics

    ece = expected_calibration_error(labels, probabilities, num_bins=num_bins)
    safe_probs = _safe_probability(probabilities)
    nll = float(-np.mean(labels * np.log(safe_probs) + (1 - labels) * np.log(1.0 - safe_probs)))
    brier = float(np.mean((safe_probs - labels) ** 2))
    binary = _binary_metrics(labels, decisions)

    metrics = {
        "num_labeled_events": int(len(labels)),
        "ece": ece,
        "nll": nll,
        "brier": brier,
        "positive_count": binary["positive_count"],
        "negative_count": binary["negative_count"],
        "precision": binary["precision"],
        "recall": binary["recall"],
        "false_accept_rate": binary["false_accept_rate"],
        "false_positive_rate": binary["false_positive_rate"],
        "accept_count": binary["accept_count"],
        "accept_rate": binary["accept_rate"],
        "accept_threshold": float(accept_threshold),
        "plots_generated": bool(plt is not None),
        "metric_notes": "precision/false_accept_rate are undefined when accept_count is zero",
    }

    plot_reliability_diagram(
        labels=labels,
        probabilities=safe_probs,
        output_path=output_dir / "reliability_diagram.png",
        num_bins=num_bins,
    )
    plot_risk_coverage_curve(
        labels=labels,
        probabilities=safe_probs,
        output_path=output_dir / "risk_coverage_curve.png",
    )

    with open(output_dir / "loop_calibration_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate loop calibration logs")
    parser.add_argument("--log_path", type=str, required=True, help="Path to loop_calibration_events.jsonl")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save calibration artifacts")
    parser.add_argument("--num_bins", type=int, default=15, help="Number of bins for reliability diagram and ECE")
    parser.add_argument("--accept_threshold", type=float, default=0.6, help="Acceptance threshold for loop decisions")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = evaluate_loop_calibration(
        log_path=Path(args.log_path),
        output_dir=Path(args.output_dir),
        num_bins=args.num_bins,
        accept_threshold=args.accept_threshold,
    )
    print(json.dumps(metrics, indent=2))
