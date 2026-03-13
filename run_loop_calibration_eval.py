import argparse
from pathlib import Path

from src.evaluation.evaluate_loop_calibration import evaluate_loop_calibration
import yaml


def _update_recursive(base: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict):
            if key not in base or not isinstance(base[key], dict):
                base[key] = {}
            _update_recursive(base[key], value)
        else:
            base[key] = value


def _load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        cfg_special = yaml.safe_load(file)
    inherit_from = cfg_special.get("inherit_from")
    cfg = {}
    if inherit_from:
        inherit_path = Path(inherit_from)
        if not inherit_path.is_absolute():
            inherit_path = (path.parent / inherit_path).resolve()
        cfg = _load_config(inherit_path)
    _update_recursive(cfg, cfg_special)
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate loop calibration artifacts")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="SLAM checkpoint path")
    parser.add_argument("--config_path", type=str, default="", help="Config path (defaults to checkpoint/config.yaml)")
    parser.add_argument("--num_bins", type=int, default=15, help="Number of reliability bins")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path)
    config_path = Path(args.config_path) if args.config_path else checkpoint_path / "config.yaml"
    config = _load_config(config_path)
    calibration_cfg = config.get("lc", {}).get("calibration", {})
    accept_threshold = float(calibration_cfg.get("accept_threshold", 0.6))

    metrics = evaluate_loop_calibration(
        log_path=checkpoint_path / "loop_calibration_events.jsonl",
        output_dir=checkpoint_path / "loop_calibration",
        num_bins=int(args.num_bins),
        accept_threshold=accept_threshold,
    )
    print(metrics)
