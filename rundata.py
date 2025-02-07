import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from fit import BioVarFitter 

# Specify outcome variable
outcome = "logFer"

# Define paths based on outcome
data_folder = "data"
output_base = f"results/{outcome}"
output_dirs = {
    "models": os.path.join(output_base, "models"),
    "plots": os.path.join(output_base, "plots"),
    "coefficients": os.path.join(output_base, "coefficients")
}

# Ensure output directories exist
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)

# Loop over data files in the data folder
for filename in os.listdir(data_folder):
    if filename.endswith(".feather"): 
        file_path = os.path.join(data_folder, filename)
        print(f"Processing: {file_path}")

        # Read data file
        df = pd.read_feather(file_path)
        df = df.dropna(subset=[outcome])  # Ensure no NaNs in the outcome variable

        # Fit model
        bvf = BioVarFitter(
            ['hour_continuous', 'month', 'year'], 
            [24, 12, None], 
            df=df, 
            covariate_labels=['Age'], 
            ylabel=outcome
        )
        bvf.fit(bootstraps=1000)

        # Remove .feather from filename
        base_filename = os.path.splitext(filename)[0]

        # Save the fitted model
        model_filename = os.path.join(output_dirs["models"], f"{base_filename}.pkl")
        with open(model_filename, "wb") as f:
            pickle.dump(bvf, f)
        print(f"Saved model to {model_filename}")

        # # Generate and save plots
        # f, axs = plt.subplots(1, 3, figsize=(12, 5))
        # for ax, label in zip(axs, ['hour', 'month', 'year']):
        #     t, pred_mean, pred_std, y, yerr = bvf.compute_mean_binned_prediction_vs_t(label)
        #     pl = ax.plot(t, pred_mean, 'C0-')
        #     ax.fill_between(
        #         t,
        #         pred_mean - pred_std,
        #         pred_mean + pred_std,
        #         color=pl[0].get_color(),
        #         alpha=0.2,
        #     )
        #     ax.errorbar(t, y, yerr=yerr, marker='o', color='k', ls='')
        #     ax.set_xlabel(label)
        #     ax.set_ylabel('mean logFer')

        # plt.tight_layout()

        # # Save the plot
        # plot_filename = os.path.join(output_dirs["plots"], f"{base_filename}.png")
        # plt.savefig(plot_filename, dpi=300)
        # plt.close()
        # print(f"Saved plot to {plot_filename}")