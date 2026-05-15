"""
Export results for paper: copy figures, LaTeX tables, and generate summary.
"""

import os
import shutil

import pandas as pd

from src.config import CONFIG


# Mapping of source figure filenames to paper-friendly names
FIGURE_MAPPING = {
    'confusion_matrices_grid.png': 'fig2_confusion_matrices.png',
    'performance_comparison.png': 'fig3_performance_comparison.png',
    'shap_hormonal.png': 'fig4a_shap_hormonal.png',
    'shap_clinical.png': 'fig4b_shap_clinical.png',
    'shap_generalist.png': 'fig4c_shap_generalist.png',
    'specialist_distribution.png': 'fig5_specialist_distribution.png',
    'roc_curves.png': 'fig6_roc_curves.png',
    'class_distribution.png': 'fig7_class_distribution.png',
}

TABLE_FILES = [
    'table1_performance.tex',
    'table2_ablation.tex',
]


def export_figures():
    """Copy and rename figures to paper_materials/figures/."""
    src_dir = CONFIG['FIGURES_PATH']
    dst_dir = os.path.join(CONFIG['PAPER_PATH'], 'figures')
    os.makedirs(dst_dir, exist_ok=True)

    for src_name, dst_name in FIGURE_MAPPING.items():
        src = os.path.join(src_dir, src_name)
        dst = os.path.join(dst_dir, dst_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  {src_name} -> {dst_name}")
        else:
            print(f"  WARNING: {src_name} not found, skipping")


def export_tables():
    """Copy LaTeX tables to paper_materials/tables/."""
    src_dir = CONFIG['TABLES_PATH']
    dst_dir = os.path.join(CONFIG['PAPER_PATH'], 'tables')
    os.makedirs(dst_dir, exist_ok=True)

    for filename in TABLE_FILES:
        src = os.path.join(src_dir, filename)
        dst = os.path.join(dst_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  {filename}")
        else:
            print(f"  WARNING: {filename} not found, skipping")


def generate_summary():
    """Generate a results_summary.txt with key metrics."""
    summary_path = os.path.join(CONFIG['PAPER_PATH'], 'results_summary.txt')
    lines = []
    lines.append("=" * 60)
    lines.append("RESULTS SUMMARY")
    lines.append("Adaptive Multi-Specialist Ensemble for Thyroid Diagnosis")
    lines.append("=" * 60)

    # Load comparison table
    comp_path = os.path.join(CONFIG['METRICS_PATH'], 'comparison_table.csv')
    if os.path.exists(comp_path):
        df = pd.read_csv(comp_path, index_col=0)
        lines.append("\n--- Performance Comparison ---")
        lines.append(df.to_string())
    else:
        lines.append("\nComparison table not found.")

    # Load ablation table
    abl_path = os.path.join(CONFIG['METRICS_PATH'], 'ablation_table.csv')
    if os.path.exists(abl_path):
        df = pd.read_csv(abl_path, index_col=0)
        lines.append("\n\n--- Ablation Study ---")
        lines.append(df.to_string())

    # Load specialist analysis
    spec_path = os.path.join(CONFIG['METRICS_PATH'], 'specialist_analysis.csv')
    if os.path.exists(spec_path):
        df = pd.read_csv(spec_path, index_col=0)
        lines.append("\n\n--- Specialist Weight Statistics ---")
        lines.append(df.to_string())

    # Dataset info
    lines.append("\n\n--- Dataset ---")
    lines.append("Source: Kaggle (bidemiayinde/thyroid-sickness-determination)")
    lines.append("Samples: 3,772 | Features: 27 (after dropping TBG)")
    lines.append("Classes: Negative (3,541) vs. Sick (231)")
    lines.append("Split: 90% train / 10% test (stratified)")
    lines.append("Balancing: SMOTE-NC on training set only")

    # Figures listing
    lines.append("\n\n--- Figures ---")
    for dst_name in FIGURE_MAPPING.values():
        lines.append(f"  {dst_name}")

    # Tables listing
    lines.append("\n--- LaTeX Tables ---")
    for t in TABLE_FILES:
        lines.append(f"  {t}")

    lines.append("\n" + "=" * 60)

    with open(summary_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"  Summary saved to {summary_path}")


def main():
    print("\n" + "=" * 60)
    print("EXPORTING PAPER MATERIALS")
    print("=" * 60)

    print("\nFigures:")
    export_figures()

    print("\nLaTeX Tables:")
    export_tables()

    print("\nSummary:")
    generate_summary()

    print(f"\nAll materials exported to: {CONFIG['PAPER_PATH']}")


if __name__ == '__main__':
    main()
