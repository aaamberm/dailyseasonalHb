import os
import pandas as pd
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Generate summary statistics for datasets.")
parser.add_argument(
    "-data_folder",
    type=str,
    default="./data",
    help="Path to folder containing .feather files.",
)
parser.add_argument(
    "-output_folder",
    type=str,
    default="./results/summarystats",
    help="Path to folder to store summary statistics.",
)
parser.add_argument(
    "-columns",
    nargs="+",
    default=["Hb", "Ferritine", "Age"],
    help="List of columns to include in the summary.",
)

args = parser.parse_args()

data_folder = Path(args.data_folder)
output_folder = Path(args.output_folder)
columns = args.columns

output_folder.mkdir(parents=True, exist_ok=True)

# Summary function
def summarize_dataset(df, columns, output_path):
    df = df.copy()
    df[columns] = df[columns].apply(pd.to_numeric, errors='coerce')
    summary = df[columns].describe().T
    summary['median'] = df[columns].median()
    summary['IQR'] = df[columns].quantile(0.75) - df[columns].quantile(0.25)
    summary = summary.round(2).astype(str)
    with open(output_path, "w") as file:
        file.write(summary.to_string())

# Process all feather files in the data folder
for file in os.listdir(data_folder):
    if file.endswith(".feather"):
        file_path = data_folder / file
        df = pd.read_feather(file_path)
        name = file.replace(".feather", "")
        output_path = output_folder / f"summary_statistics_{name}.txt"
        try:
            summarize_dataset(df, columns, output_path)
            print(f"Summary written for {file}")
        except Exception as e:
            print(f"Failed to summarize {file}: {e}")