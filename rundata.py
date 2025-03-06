import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from fit import BioVarFitter

# Specify outcome variable
outcome = "logFer"  # Change to "logFer" or "Hb" as needed

# Define colors based on outcome
plot_color = "blue" if outcome == "Hb" else "red"

# Define title name based on used dataset
dataset_titles = {
    "females": "All Females",
    "females_a45": "Females Aged 45+",
    "females_a60": "Females Aged 60+",
    "females_openingtimes": "Females (excluding opening times)",
    "females_openingtimes2": "Females (excluding opening times2)",
    "females_u45": "Females Under 45",
    "females_u60": "Females Under 60",
    "males_a60": "Males Aged 60+",
    "males_openingtimes": "Males (excluding opening times)",
    "males_openingtimes2": "Males (excluding opening times2)",
    "males_u60": "Males Under 60"
}

# Define paths based on outcome
data_folder = "data"
output_base = f"results/{outcome}"
output_dirs = {
    "models": os.path.join(output_base, "models"),
    "plots": os.path.join(output_base, "plots"),
    "coefficients": os.path.join(output_base, "coefficients"),
}

# Ensure output directories exist
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)

# Manually define y-axis limits for each plot type and gender
y_axis_limits = {
    "Hb": {
        "males": {
            "hour_continuous": (9.1, 9.7),
            "month": (9.25, 9.55),
            "year": (9.25, 9.55)
        },
        "females": {
            "hour_continuous": (8.2, 8.8),
            "month": (8.35, 8.65),
            "year": (8.35, 8.65)
        },
    },
    "logFer": {
        "males": {
            "hour_continuous": (2.0, 2.5),
            "month": (2.0, 2.5),
            "year": (2.0, 2.5),
        },
        "females": {
            "hour_continuous": (1.5, 2.5),
            "month": (1.5, 2.5),
            "year": (1.5, 2.5),
        },
    },
}

# Identify male and female datasets based on filenames
male_files = [f for f in os.listdir(data_folder) if "male" in f.lower() and f.endswith(".feather")]
female_files = [f for f in os.listdir(data_folder) if "female" in f.lower() and f.endswith(".feather")]

# Function to process and plot each dataset
def process_and_plot(file_list, gender_key):
    for filename in file_list:
        file_path = os.path.join(data_folder, filename)
        print(f"Processing: {file_path}")

        # Read data
        df = pd.read_feather(file_path)
        df = df.dropna(subset=[outcome])

        # Fit model
        bvf = BioVarFitter(
            ["hour_continuous", "month", "year"],
            [24, 12, None],
            df=df,
            covariate_labels=["Age"],
            ylabel=outcome,
        )
        bvf.fit(bootstraps=1000)

        # Save the fitted model
        base_filename = os.path.splitext(filename)[0]
        model_filename = os.path.join(output_dirs["models"], f"{base_filename}.pkl")
        with open(model_filename, "wb") as f:
            pickle.dump(bvf, f)
        print(f"Saved model to {model_filename}")

        suptitle_text = dataset_titles.get(base_filename, "Dataset Not Found")  # Default if not in dict

        # Plot setup
        f, axs = plt.subplots(1, 3, figsize=(12, 5))
        f.suptitle(f"{suptitle_text}", fontsize=16)
        labels = ["hour_continuous", "month", "year"]

        for ax, label in zip(axs, labels):
            # Compute mean binned predictions (your original approach)
            t, pred_mean, pred_std, t_data, y_mean, y_std = bvf.compute_mean_binned_prediction_vs_t(label, smooth=True)

            # Plot the model fit (single fit as in your original code)
            ax.plot(t, pred_mean, color=plot_color)
            ax.fill_between(
                t,
                pred_mean - pred_std,
                pred_mean + pred_std,
                color=plot_color,
                alpha=0.2,
            )
            ax.errorbar(t_data, y_mean, yerr=y_std, marker="o", color="k", ls="")

            # Set axis labels and manually-defined y-limits
            ax.set_xlabel(label)
            ax.set_ylabel(f"Mean {outcome}")
            ax.set_ylim(y_axis_limits[outcome][gender_key][label])  # Apply fixed y-axis limits
            ax.legend()

        # Adjust layout
        plt.tight_layout()

        # Save the plot
        plot_filename = os.path.join(output_dirs["plots"], f"{base_filename}.png")
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")

# Process male and female datasets separately with manually-set y-axis limits
process_and_plot(male_files, "males")
process_and_plot(female_files, "females")
