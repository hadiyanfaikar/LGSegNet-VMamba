import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.ablation import run_ablation_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LGSegNet-VMamba ablation study")
    parser.add_argument("--config", type=str, default="configs/ablation.yaml", help="Path to ablation YAML")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset")
    args = parser.parse_args()

    records = run_ablation_study(args.config, force_synthetic=args.synthetic)
    print(f"Completed {len(records)} ablation experiments.")
    for r in records:
        print(r)


if __name__ == "__main__":
    main()
