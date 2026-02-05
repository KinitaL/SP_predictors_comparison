import csv
import os
import torch.nn as nn
from sklearn.metrics import confusion_matrix, accuracy_score, matthews_corrcoef, precision_score, recall_score, f1_score
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch import optim

from config import config

def plot_confusion_matrix(y_true, y_pred, title):
    cm_ = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm_.ravel()
    plot_cm = np.array([[TP, FP],
                        [FN, TN]])

    cell_colors = np.array([['#fde725ff', '#483677ff'],
                            ['#2d708eff', '#3cbb75ff']])

    fig, ax = plt.subplots(figsize=(5, 4))
    for r in range(2):
        for c in range(2):
            ax.add_patch(plt.Rectangle((c, 1-r), 1, 1, color=cell_colors[r, c],
                                       edgecolor=None, linewidth=0))
            text_color = 'black' if (r, c) == (0, 0) else 'white'
            ax.text(c + 0.5, 1.5 - r, plot_cm[r, c],
                    ha='center', va='center', fontsize=12,
                    fontfamily='Liberation Serif', color=text_color)

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(['True Positive', 'True Negative'], fontname='Liberation Serif')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', which='both', length=0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(['Predicted Negative', 'Predicted Positive'],
                       rotation=90, va='center', fontname='Liberation Serif')

    ax.set_title(f'Confusion Matrix: {title}',
                 fontsize=14, fontfamily='Liberation Serif', pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{config.config['nn_dir']}/confusion_matrix_{title}.pdf", dpi=1000, format="pdf", bbox_inches="tight", pad_inches=0.2)
    plt.clf()

class SPPredFFNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SPPredFFNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64, bias=True),
            nn.ReLU(),
            nn.Linear(64, 128, bias=True),
            nn.ReLU(),
            nn.Linear(128, 64, bias=True),
            nn.ReLU(),
            nn.Linear(64, output_size, bias=True),
        )
        self.double()

    def forward(self, x):
        out = self.layers(x)
        # During training, we must return the continuous probability (float)
        # so that backpropagation and gradient descent work.
        if self.training:
            return out

        # During inference (eval mode) or export, we round the output
        # to the nearest integer (0.0 or 1.0) to give a hard class label.
        return torch.round(out)

def main():
    os.makedirs(config.config["nn_dir"], exist_ok=True)

    num_epoch = config.config["nn_num_epoch"]

    Xtr = np.load(f"{config.config['feature_selection_dir']}/x_train.npy")
    Xte = np.load(f"{config.config['feature_selection_dir']}/x_test.npy")

    Y_train = np.load(f"{config.config['feature_selection_dir']}/y_train.npy")
    Y_test = np.load(f"{config.config['feature_selection_dir']}/y_test.npy")

    loss_function = nn.MSELoss()
    model = SPPredFFNN(
        np.shape(Xtr)[1],
        1,
    )
    optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)

    # Training
    for epoch in range(num_epoch):
        # cast input to Double to match model.double()
        input = torch.from_numpy(Xtr).double()

        # unsqueeze(1): Reshapes (6417,) to (6417, 1) to match model output
        target = torch.from_numpy(Y_train).double().unsqueeze(1)

        # forward
        out = model(input)
        loss = loss_function(out, target)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")


    # save the model
    torch.save(model.state_dict(), f"{config.config['nn_dir']}/model.pth")
    # switch to evaluation mode
    model.eval()
    dummy_input = torch.from_numpy(Xtr[:10]).double()
    torch.onnx.export(
        model,
        dummy_input,
        f"{config.config['nn_dir']}/model.onnx",
        input_names=['Sequence'],
        output_names=['Class'],
    )

    # model.load_state_dict(torch.load(f"{config.config['nn_dir']}/model.pth", weights_only=True))
    # model.eval()

    # predicting
    test_input = torch.from_numpy(Xte).double()
    target = torch.from_numpy(Y_test).double().unsqueeze(1)
    output = model(test_input)
    # loss = loss_function(output, target)

    # metrics
    test_df = pd.read_csv(f"{config.config['pswm_dir']}/test.tsv", sep="\t")
    numpy_arr_output = output[:, 0].detach().numpy().astype(np.int64)
    predictions_df = pd.DataFrame({'Prediction': numpy_arr_output})
    test_df_w_prediction = pd.concat([test_df, predictions_df], axis=1)
    test_df_w_prediction.to_csv(
        f"{config.config['nn_dir']}/test_df_w_prediction.tsv",
        sep='\t',
        quoting=csv.QUOTE_NONE,
        index=False,
    )
    test_mcc = matthews_corrcoef(Y_test, numpy_arr_output)

    plot_confusion_matrix(Y_test, numpy_arr_output, "FFNN")
    metrics_mcc_values = [
        test_mcc,
        precision_score(Y_test, numpy_arr_output),
        recall_score(Y_test, numpy_arr_output),
        accuracy_score(Y_test, numpy_arr_output),
        f1_score(Y_test, numpy_arr_output),
    ]
    print(metrics_mcc_values)

if __name__ == '__main__':
    main()