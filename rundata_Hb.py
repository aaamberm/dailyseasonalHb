import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from fit import BioVarFitter 

# Define the data folder
data_folder = "data"

# Ensure the output directories exist
os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Loop over all Feather files in the data folder
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from fit import BioVarFitter 

# Define the data folder
data_folder = "data"

# Ensure the output directories exist
os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Loop over all Feather files in the data folder
for filename in os.listdir(data_folder):
    if filename.endswith(".feather"):  # Ensure only Feather files are processed
        file_path = os.path.join(data_folder, filename)
        print(f"Processing: {file_path}")

        # Read the Feather file
        df = pd.read_feather(file_path)

        # Fit the model
        bvf = BioVarFitter(['hour', 'month', 'year'], [24, 12, None], df=df, covariate_labels=['Age'])
        bvf.fit(bootstraps=1000)

        # Remove the .feather extension from filename
        base_filename = os.path.splitext(filename)[0]

        # Save the fitted model
        model_filename = os.path.join("models", f"{base_filename}.pkl")
        with open(model_filename, "wb") as f:
            pickle.dump(bvf, f)
        print(f"Saved model to {model_filename}")

        # Generate and save plots
        f, axs = plt.subplots(1, 3, figsize=(12, 5))
        for ax, label in zip(axs, ['hour', 'month', 'year']):
            t, pred_mean, pred_std, y, yerr = bvf.compute_mean_binned_prediction_vs_t(label)
            pl = ax.plot(t, pred_mean, 'C0-')
            ax.fill_between(
                t,
                pred_mean - pred_std,
                pred_mean + pred_std,
                color=pl[0].get_color(),
                alpha=0.2,
            )
            ax.errorbar(t, y, yerr=yerr, marker='o', color='k', ls='')
            ax.set_xlabel(label)
            ax.set_ylabel('mean Hb [mmol/L]')

        plt.tight_layout()

        # Save the plot
        plot_filename = os.path.join("plots", f"{base_filename}.png")
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")

