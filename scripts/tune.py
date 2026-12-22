import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tuning.optuna_tuner import run_optuna_tuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter tuning")
    parser.add_argument("--config", type=str, default="configs/tuning.yaml", help="Path to tuning YAML")
    parser.add_argument("--n_trials", type=int, default=None, help="Override number of trials")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset")
    args = parser.parse_args()

    best = run_optuna_tuning(args.config, n_trials_override=args.n_trials, force_synthetic=args.synthetic)
    print(f"Tuning complete. Best trial #{best['best_trial_number']} Val Dice={best['best_value']:.4f}")
    print(f"Best params: {best['best_params']}")


if __name__ == "__main__":
    main()
