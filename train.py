"""
Training script: preprocess data, train all 3 specialists, save models,
and log everything to TensorBoard.
"""

import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.preprocessing import preprocess_pipeline
from src.data_loader import get_feature_groups
from src.models import create_specialists
from src.logger import TBLogger


def main(experiment_name='experiment_1'):
    logger = TBLogger(experiment_name)

    print("=" * 60)
    print("PHASE 1: Data Preprocessing")
    print("=" * 60)
    data = preprocess_pipeline()

    X_train_balanced = data['X_train_balanced']
    y_train_balanced = data['y_train_balanced']
    X_test = data['X_test']
    y_test = data['y_test']

    print("\n" + "=" * 60)
    print("PHASE 2: Feature Decomposition")
    print("=" * 60)
    hormonal, clinical, all_features = get_feature_groups(X_train_balanced)

    print("\n" + "=" * 60)
    print("PHASE 3: Specialist Training")
    print("=" * 60)
    specialists = create_specialists(hormonal, clinical, all_features)

    for step, (key, specialist) in enumerate(specialists.items()):
        print(f"\n--- Training {specialist.name} Specialist ---")
        start = time.time()

        specialist.fit(
            X_train_balanced,
            y_train_balanced,
            eval_set=(X_test, y_test),
        )

        elapsed = time.time() - start
        print(f"[{specialist.name}] Training time: {elapsed:.2f}s")

        # Evaluate on test set
        y_pred = specialist.predict(X_test)
        y_proba = specialist.predict_proba(X_test)[:, 1]
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1': f1_score(y_test, y_pred, zero_division=0),
            'Training_Time': elapsed,
        }

        print(f"[{specialist.name}] Test accuracy: {metrics['Accuracy']:.4f}")

        # Feature importance (top 5)
        importance = specialist.get_feature_importance()
        top_5 = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"[{specialist.name}] Top 5 features: "
              + ", ".join(f"{f}={v}" for f, v in top_5))

        # ── TensorBoard logging ──
        logger.log_specialist_training(specialist.name, metrics, step)
        logger.log_feature_importance(specialist.name, importance, step)
        logger.log_confusion_matrix(specialist.name, y_test, y_pred, step)
        logger.log_roc_curve(specialist.name, y_test, y_proba, step)
        logger.log_evaluation_metrics(specialist.name, metrics, step)

    print("\n" + "=" * 60)
    print("PHASE 4: Saving Models")
    print("=" * 60)
    for specialist in specialists.values():
        specialist.save_model()

    logger.close()
    print("\nTraining complete. View logs: tensorboard --logdir=logs/")
    return specialists


if __name__ == '__main__':
    main()
