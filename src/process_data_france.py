import pandas as pd
import numpy as np
import re
import os
from pathlib import Path
import glob
from datetime import datetime

import warnings
warnings.filterwarnings('ignore', category=FutureWarning, message='.*Downcasting behavior.*')


def clean_numeric(series):
    """
    Convert string values to numeric, handling various formats.
    Handles: 'n.a.', 'n.d.', '-', empty strings, commas, spaces
    """
    if series.dtype == 'object':
        # Replace common non-numeric indicators
        series = series.replace(['n.a.', 'n.d.', '-', '', 'n.s.'], np.nan)
        series = series.infer_objects(copy=False)
        # Remove thousands separators and convert
        series = series.astype(str).str.replace(',', '').str.replace(' ', '')
        series = pd.to_numeric(series, errors='coerce')
    return series


def process_file(file_path, sheet_name='Risultati'):
    """
    Process a single XLSX file and return transformed dataframe.
    Returns None if processing fails.
    """
    filename = os.path.basename(file_path)
    print(f"\n{'='*60}")
    print(f"Processing: {filename}")
    print(f"{'='*60}")

    try:
        # Load the wide dataset from XLSX
        # print(f"  Loading data from sheet '{sheet_name}'...")
        df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
        # print(f"  Initial shape: {df.shape}")

        # Identify columns that contain a year
        year_pattern = re.compile(r"(20\d{2}|19\d{2})$")
        year_cols = [col for col in df.columns if year_pattern.search(str(col))]

        # print(f"  Found {len(year_cols)} year-specific columns")

        if len(year_cols) == 0:
            print(f"  WARNING: No year columns found in {filename}, skipping...")
            return None

        # Melt to long format
        # print("  Melting to long format...")
        df_long = df.melt(
            id_vars=[col for col in df.columns if col not in year_cols],
            value_vars=year_cols,
            var_name="variable_year",
            value_name="value"
        )

        # Extract year from column names
        df_long["year"] = df_long["variable_year"].str.extract(r"(20\d{2}|19\d{2})").astype(int)

        # Clean variable names
        df_long["variable"] = df_long["variable_year"].str.replace(r"\s*\d{4}$", "", regex=True)
        df_long["variable"] = df_long["variable"].str.replace("\nmigl EUR", "", regex=False)
        df_long["variable"] = df_long["variable"].str.strip()

        # print(f"  Sample cleaned variables: {df_long['variable'].unique()[:5]}")

        # Pivot back to wide format
        # print("  Pivoting back to wide format...")
        id_cols = [col for col in df.columns if col not in year_cols]
        df_tidy = df_long.pivot_table(
            index=id_cols + ["year"],
            columns="variable",
            values="value",
            aggfunc="first"
        ).reset_index()

        # print(f"  Columns after pivot: {list(df_tidy.columns[:10])}")

        # Column mapping
        column_rename_map = {
            # ID and basic info
            'Numero BvD ID': 'BvD_ID',
            'Codice NACE Rev. 2, core code (4 cifre)': 'Industry Codes',
            'Stato attivita': 'Company_Status',

            # Financial variables
            'Numero dipendenti': 'Employees',
            'Immobilizzazioni immateriali': 'Intangible Assets',
            'Immobilizzazioni materiali': 'Tangible Assets',
            'Rimanenze': 'Inventories',
            'Crediti verso clienti': 'Accounting Receivables',
            'Disponibilità liquide e mezzi equivalenti': 'Cash and Cash Equivalents',
            'Totale Attivo': 'Total Assets',
            'Patrimonio netto': 'Equity',
            'Indebitamento a lungo termine': 'Long-Term Financial Debt',
            'Debiti': 'Debt_tot',
            'Debiti vs Fornitori': 'Accounting Payables',
            'Ricavi vendite e prestazioni': 'Sales',
            'Costo del venduto': 'Costs of Good Sold',
            'Risultato operativo [EBIT]': 'Ebit',
            'Oneri finanziari': 'Financial Interests',
            'Totale imposte': 'Taxes',
            'Utile/perdita di esercizio [utile netto]': 'Net Income',
        }

        print("  Renaming columns...")
        df_tidy = df_tidy.rename(columns=column_rename_map)

        print("  Creating D_fallite from Company Status...")
        if 'Company_Status' in df_tidy.columns:
            failure_statuses = ['Dissolved (bankruptcy)', 'In liquidation', 'Active (insolvency proceedings)']
            df_tidy['D_fallite'] = df_tidy['Company_Status'].isin(failure_statuses).astype(int)
        else:
            df_tidy['D_fallite'] = np.nan

        # Target columns
        target_columns = [
            'BvD_ID', 'year', 'Industry Codes',
            'Employees', 'Intangible Assets', 'Tangible Assets', 'Inventories',
            'Accounting Receivables', 'Cash and Cash Equivalents', 'Total Assets',
            'Equity', 'Debt_tot', 'Accounting Payables',
            'Sales', 'Costs of Good Sold', 'Ebit', 'Financial Interests',
            'Taxes', 'Net Income', 'D_fallite',
            # 'legal form', 'Indipendence', 'Long-Term Financial Debt',
        ]

        # Add missing columns
        print("  Adding missing columns...")
        for col in target_columns:
            if col not in df_tidy.columns:
                df_tidy[col] = np.nan

        # Convert numeric columns
        print("  Converting data types...")
        numeric_columns = [
            'Employees', 'Intangible Assets', 'Tangible Assets', 'Inventories',
            'Accounting Receivables', 'Cash and Cash Equivalents', 'Total Assets',
            'Equity', 'Sales', 'Costs of Good Sold', 'Ebit', 'Financial Interests',
            'Taxes', 'Net Income', 'D_fallite', 'Debt_tot'
        ]

        for col in numeric_columns:
            if col in df_tidy.columns:
                df_tidy[col] = clean_numeric(df_tidy[col])

        df_tidy['year'] = df_tidy['year'].astype(int)

        # Select target columns
        final_columns = [col for col in target_columns if col in df_tidy.columns]
        df_final = df_tidy[final_columns].copy()

        print(f"  Successfully processed: {df_final.shape}")
        print(f"    - Years: {df_final['year'].min()} to {df_final['year'].max()}")
        print(f"    - Companies: {df_final['BvD_ID'].nunique()}")

        return df_final

    except Exception as e:
        print(f"  ERROR processing {filename}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("Libraries imported successfully!")
    print(f"Pandas version: {pd.__version__}")
    print(f"Numpy version: {np.__version__}")

    # Set BASE_DIR to your local project path before running
    BASE_DIR = "/path/to/your/projects"  # set this to your local project root

    input_folder = os.path.join(BASE_DIR, "datasets", "prin-data-france-raw")
    output_dir = os.path.join(BASE_DIR, "datasets", "prin-data-france-processed")
    output_file = os.path.join(output_dir, "france_all.csv")
    file_pattern = "*.xlsx"  # Changed to XLSX
    sheet_name = "Risultati"  # Sheet name containing the data

    print("Configuration:")
    print(f"  Input folder: {input_folder}")
    print(f"  Output file: {output_file}")
    print(f"  File pattern: {file_pattern}")
    print(f"  Sheet name: {sheet_name}")

    print("clean_numeric() function defined")
    print("process_file() function defined")

    all_files = glob.glob(os.path.join(input_folder, file_pattern))
    files_to_process = all_files

    print("="*60)
    print("FILE DISCOVERY")
    print("="*60)
    print(f"\nFound {len(all_files)} total XLSX files")

    # print("\nFiles to process:")
    # for i, f in enumerate(files_to_process, 1):
    #     file_size = os.path.getsize(f) / (1024 * 1024)  # Size in MB
    #     print(f"  {i}. {os.path.basename(f)} ({file_size:.2f} MB)")

    if len(files_to_process) == 0:
        print("\nWARNING: No files found to process!")
        print("Please check the input_folder path and file_pattern.")

    print("="*60)
    print("STARTING FILE PROCESSING")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_dataframes = []
    successful_files = []
    failed_files = []

    for i, file_path in enumerate(files_to_process, 1):
        print(f"\n[{i}/{len(files_to_process)}]")
        df_processed = process_file(file_path)

        if df_processed is not None:
            all_dataframes.append(df_processed)
            successful_files.append(os.path.basename(file_path))
        else:
            failed_files.append(os.path.basename(file_path))

        # if i == 1:
        #     break

    print(f"\n{'='*60}")
    print("PROCESSING SUMMARY")
    print(f"{'='*60}")
    print(f"Successfully processed: {len(successful_files)} files")
    print(f"Failed: {len(failed_files)} files")
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if len(all_dataframes) > 0:
        print("="*60)
        print("MERGING ALL DATAFRAMES")
        print("="*60)
        print(f"Concatenating {len(all_dataframes)} dataframes...")

        merged_df = pd.concat(all_dataframes, ignore_index=True)
        print(f"Initial merged shape: {merged_df.shape}")

        # Remove duplicates
        print("\nRemoving duplicates based on BvD_ID and year...")
        initial_rows = len(merged_df)
        merged_df = merged_df.drop_duplicates(subset=['BvD_ID', 'year'], keep='first')
        duplicates_removed = initial_rows - len(merged_df)
        print(f"  Removed {duplicates_removed:,} duplicate rows")
        print(f"  Final shape: {merged_df.shape}")

        # Sort
        print("\nSorting by BvD_ID and year...")
        merged_df = merged_df.sort_values(['BvD_ID', 'year']).reset_index(drop=True)

        # Add index column
        # merged_df.insert(0, 'Unnamed: 0', range(len(merged_df)))

        print("\nMerge complete!")
    else:
        print("\nERROR: No dataframes were successfully processed!")
        print("Cannot create merged file.")
        merged_df = None

    if merged_df is not None:
        print(merged_df.info())

    os.makedirs(output_dir, exist_ok=True)

    if merged_df is not None:
        print(f"Saving merged data to: {output_file}")
        merged_df.to_csv(output_file, index=False)

        # Verify file was saved
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file) / (1024 * 1024)
            print(f"\nFile saved successfully!")
            print(f"  Location: {output_file}")
            print(f"  Size: {file_size:.2f} MB")
        else:
            print("\nERROR: File was not saved!")
    else:
        print("\nNo data to save.")

    print("="*60)
    print("FINAL SUMMARY")
    print("="*60)

    print(f"\nSuccessfully processed files: {len(successful_files)}")
    for f in successful_files:
        print(f"  - {f}")

    if failed_files:
        print(f"\nFailed to process files: {len(failed_files)}")
        for f in failed_files:
            print(f"  - {f}")

    if merged_df is not None:
        print(f"\nFinal Dataset:")
        print(merged_df.info())

    print(f"\n{'='*60}")
    print("PROCESS COMPLETE")
    print(f"{'='*60}")
