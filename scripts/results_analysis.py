import os

import pandas as pd
from config import config
import numpy as np
import logomaker as lm
import matplotlib.pyplot as plt

def extract_fp_df(df):
    df = df[df["Prediction"] == 1]
    df = df[df["Class"] == 0]
    return df[['ID', 'Class', 'Prediction']]

def extract_fn_df(df):
    df = df[df["Prediction"] == 0]
    df = df[df["Class"] == 1]
    return df[['ID', 'Class', 'Prediction', 'SP_15']]

def assign_tm(df, neg_df):
    merged_df = pd.merge(df, neg_df, on='ID')
    return merged_df[['ID', 'Class', 'Prediction', 'TM']]

def get_tm_fraction(df, neg_df):
    # FP dataframes
    FP_predictions = extract_fp_df(df)

    # Add TM column
    FP_predictions_w_tm = assign_tm(FP_predictions, neg_df)

    return FP_predictions_w_tm.TM.value_counts(normalize=True)[True]

def plot_sequence_logo(data, path):
    cleaned_sequences = data.str.replace('X', '-', regex=False)

    pfm_df = lm.alignment_to_matrix(
        sequences=cleaned_sequences,
        to_type='counts'  # Get raw counts of each residue at each position
    )
    icm_df = lm.transform_matrix(
        pfm_df,
        from_type='counts',
        to_type='information'
    )

    logo = lm.Logo(icm_df,
                   # Style options (optional)
                   color_scheme='hydrophobicity',  # A common color scheme for amino acids
                   vpad=.1,
                   width=.8)

    logo.ax.set_xlabel('Position in Alignment')
    logo.ax.set_ylabel('Information Content (bits)')
    logo.ax.set_title('Sequence Logo')

    # Set custom axis ticks for better readability (using 1-based indexing for positions)
    x_ticks = np.arange(len(icm_df))
    x_labels = x_ticks + 1
    logo.ax.set_xticks(x_ticks)
    logo.ax.set_xticklabels(x_labels)
    plt.savefig(path, dpi=1000, format="pdf",
                bbox_inches="tight",
                pad_inches=0.2)


def plot_method_comparison(df):
    # Create plot with 5 subplots (one for each metric)
    fig, axes = plt.subplots(1, 5, figsize=(24, 6))

    metrics = ['MCC', 'Precision', 'Recall', 'Accuracy', 'F1 score']

    methods = ['PSWM', 'SVM', 'FFNN']
    # Color palette: Orange for PSWM, Blue for SVM, Green for NN
    colors = ['#E69F00', '#56B4E9', '#009E73']

    for i, metric in enumerate(metrics):
        ax = axes[i]

        # Extract values for this specific metric
        values = [
            df.loc[i, 'Value_PSWM'],
            df.loc[i, 'Value_SVM'],
            df.loc[i, 'Value']
        ]

        bars = ax.bar(methods, values, color=colors, edgecolor='black', alpha=0.8)

        ax.set_title(metric, fontsize=16, fontfamily='Liberation Serif', fontweight='bold')
        ax.set_ylim(0, 1.15)  # Slightly higher to fit labels
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        ax.tick_params(axis='x', labelsize=12)
        ax.tick_params(axis='y', labelsize=12)

        # Remove top and right spines for cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = f"{config.config['results_analysis_dir']}/methods_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    os.makedirs(config.config["results_analysis_dir"], exist_ok=True)

    # Load dataframes
    svm_predictions = pd.read_csv(f"{config.config['svm_dir']}/test_df_w_prediction.tsv", sep="\t")
    pswm_predictions = pd.read_csv(f"{config.config['pswm_dir']}/test_df_w_prediction.tsv", sep="\t")
    pswm_training_set = pd.read_csv(f"{config.config['pswm_dir']}/train.tsv", sep="\t")
    neg_df = pd.read_csv(f"{config.config['data_collection_dir']}/negative.tsv", sep="\t")
    neg_df.columns = ['ID', 'Taxa', 'Kingdom', 'Seq_length', 'TM']

    # Calculate TM fractions
    svm_fp_tm_fraction = get_tm_fraction(svm_predictions, neg_df)
    pswm_fp_tm_fraction = get_tm_fraction(pswm_predictions, neg_df)
    # TODO plot

    # Compare sequence logos of PSWM FN
    pswm_fn = extract_fn_df(pswm_predictions)
    pos_pswm_training_set = pswm_training_set.dropna(subset=['SP_15'])
    plot_sequence_logo(pswm_fn['SP_15'], f"{config.config["results_analysis_dir"]}/fn_sp_15_sequence_logo.pdf")
    plot_sequence_logo(pos_pswm_training_set['SP_15'], f"{config.config["results_analysis_dir"]}/train_sp_15_sequence_logo.pdf")

    # Load metrics .tsv
    svm_metrics = pd.read_csv(f"{config.config['svm_dir']}/test_df_metrics.tsv", sep="\t")
    pswm_metrics = pd.read_csv(f"{config.config['pswm_dir']}/test_df_metrics.tsv", sep="\t")
    ffnn_metrics = pd.read_csv(f"{config.config['nn_dir']}/test_df_metrics.tsv", sep="\t")

    merged_ml_metrics = pd.merge(
        svm_metrics,
        pswm_metrics,
        on='Metric',
        how='inner',
        suffixes=('_SVM', '_PSWM'),
    )

    merged_df = pd.merge(
        merged_ml_metrics,
        ffnn_metrics,
        on='Metric',
        how='inner',
        suffixes=('', ''),
    )

    to_analyse_df = merged_df[['Metric', 'Value_PSWM', 'Value_SVM', 'Value']]
    plot_method_comparison(to_analyse_df)



if __name__ == "__main__":
    main()