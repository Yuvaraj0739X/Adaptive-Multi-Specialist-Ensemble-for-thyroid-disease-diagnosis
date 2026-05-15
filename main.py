"""
End-to-end pipeline orchestrator for the Adaptive Multi-Specialist
Ensemble Thyroid Disease Diagnosis system.

Usage:
    python main.py --mode full --experiment-name exp1
    python main.py --mode train
    python main.py --mode evaluate
"""

import argparse
import time


def run_train(experiment_name):
    from train import main as train_main
    train_main(experiment_name)


def run_evaluate():
    from evaluate import main as evaluate_main
    evaluate_main()


def run_visualize():
    from src.visualization import generate_all_plots
    generate_all_plots()


def run_export():
    from export_results import main as export_main
    export_main()


def main():
    parser = argparse.ArgumentParser(
        description='Adaptive Multi-Specialist Ensemble for Thyroid Disease Diagnosis'
    )
    parser.add_argument(
        '--mode',
        choices=['train', 'evaluate', 'visualize', 'full'],
        default='full',
        help='Pipeline mode: train, evaluate, visualize, or full (default: full)',
    )
    parser.add_argument(
        '--experiment-name',
        default='experiment_1',
        help='Name for TensorBoard experiment logs (default: experiment_1)',
    )
    args = parser.parse_args()

    start = time.time()

    print("=" * 60)
    print("  ADAPTIVE MULTI-SPECIALIST ENSEMBLE")
    print("  Thyroid Disease Diagnosis System")
    print("=" * 60)
    print(f"  Mode: {args.mode}")
    print(f"  Experiment: {args.experiment_name}")
    print("=" * 60)

    if args.mode in ('train', 'full'):
        print("\n>>> STAGE: Training")
        run_train(args.experiment_name)

    if args.mode in ('evaluate', 'full'):
        print("\n>>> STAGE: Evaluation")
        run_evaluate()

    if args.mode in ('visualize', 'full'):
        print("\n>>> STAGE: Visualization")
        run_visualize()

    if args.mode == 'full':
        print("\n>>> STAGE: Export for Paper")
        run_export()

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  Pipeline complete. Total time: {elapsed:.1f}s")
    print("=" * 60)


if __name__ == '__main__':
    main()
