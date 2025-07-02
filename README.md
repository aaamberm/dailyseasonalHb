README: Running the Analysis Scripts
====================================

Prerequisites
-------------
Ensure you have the following Python packages installed:

    pip install pandas numpy matplotlib pyarrow

------------------------------------------------------------

1. rundata.py — Run BioVarFitter on Datasets using fit.py
----------------------------------------

Purpose:
    This script fits models to male and female datasets using the BioVarFitter class 
    and exports plots, coefficients, and model objects.

Usage:

    python rundata.py \
      -outcome Hb \
      -data_folder /path/to/data \
      -output_folder /path/to/results

Arguments:
    -outcome         Outcome variable to model ("Hb" or "logFer").
    -data_folder     Directory containing .feather files.
    -output_folder   Where results (plots, models, etc.) will be saved.

Output Structure:

    results/
      Hb/
        models/
        plots/
        coefficients/
        summary/

------------------------------------------------------------

2. summarize_datasets.py — Generate Summary Statistics
-------------------------------------------------------

Purpose:
    Scans a folder for .feather files and generates summary statistics 
    (mean, std, median, IQR, etc.) for selected columns.

Usage:

    python summarize_datasets.py \
      -data_folder /path/to/data \
      -output_folder /path/to/results/summarystats \
      -columns Hb Ferritine Age

Arguments:
    -data_folder     Folder with input .feather datasets.
    -output_folder   Folder where summary .txt files will be saved.
    -columns         List of numeric columns to include in the summary 
                    (e.g., Hb, Ferritine, Age).

Output:

    Each dataset gets a corresponding summary file:

        results/summarystats/
          summary_statistics_males.txt
          summary_statistics_females.txt
          ...

    Each file contains readable summary stats like:

                count   mean    std   min   25%   50%   75%   max  median   IQR
        Hb         ...     ...    ...   ...   ...   ...   ...   ...     ...   ...
        Ferritine  ...     ...    ...   ...   ...   ...   ...   ...     ...   ...
        Age        ...     ...    ...   ...   ...   ...   ...   ...     ...   ...

------------------------------------------------------------