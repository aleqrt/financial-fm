import os
import pandas as pd


def impute_employ(data):
    print("Employ_ imputation using Forward Fill -> Backward Fill -> Fill with at least 1 employ...")
    if "Employ_" in data.columns and "year" in data.columns:
        data = data.sort_values(by=["BvD_ID", "year"])
        data["Employ_"] = data.groupby("BvD_ID")["Employ_"].transform(lambda x: x.ffill().bfill().fillna(1))
    return data


def impute_with_zero(data, columns):
    for col in columns:
        print(f"Imputation of {col} with 0...")
        data[col] = data[col].fillna(0)
    return data


def impute_patrimonio_netto(data):
    print("Imputation of Equity using Total Assets - Debt_tot...")
    if "Equity" in data.columns and "Total Assets" in data.columns and "Debt_tot" in data.columns:
        data["Total Assets"] = data["Total Assets"].fillna(0)
        data["Debt_tot"] = data["Debt_tot"].fillna(0)

        data["Equity"] = data["Equity"].fillna(data["Total Assets"] - data["Debt_tot"])
        data["Equity"] = data["Equity"].fillna(0)
    return data


def impute_cash_hold(data):
    print("Cash and Cash Equivalents Imputation Using Forward/Backward Fill...")
    if "Cash and Cash Equivalents" in data.columns and "year" in data.columns:
        data = data.sort_values(by=["BvD_ID", "year"])
        data["Cash and Cash Equivalents"] = data.groupby("BvD_ID")["Cash and Cash Equivalents"].transform(lambda x: x.ffill().bfill().fillna(0))
    return data


def create_debt_tot(data):
    print("Creating the Debt_tot variable as the sum of Long_debt_, Debt_ and Debt_suppliers_...")
    if "Debt_" in data.columns and "Long_debt_" in data.columns:
        data["Debt_tot"] = data["Debt_"].fillna(0) + data["Long_debt_"].fillna(0) + data["Debt_fornitori_"].fillna(0)
        data = data.drop(columns=["Debt_", "Long_debt_", "Debt_fornitori_"])
    return data


def impute_stock(data):
    print("Inventories imputation with default value 0 when missing...")
    if "Inventories" in data.columns:
        data["Inventories"] = data["Inventories"].fillna(0)
    return data


def impute_nace(data):
    print("Nace imputation...")
    if "Nace" in data.columns and "BvD_ID" in data.columns:
        data = data.sort_values(by=["BvD_ID", "year"])
        data["Nace"] = data.groupby("BvD_ID")["Nace"].transform(
            lambda col: col.ffill().bfill()
        )
    return data


def impute_data(data):
    data = impute_employ(data)
    data = impute_with_zero(data, ["Financial Interests", "Taxes", "Intangible Assets", "Costs of Good Sold"])
    data = impute_cash_hold(data)
    data = create_debt_tot(data)
    data = impute_patrimonio_netto(data)
    data = impute_stock(data)
    data = impute_nace(data)
    # data = impute_costo_venduto(data)
    print("Preprocessing done.")
    print("Info dataset:")
    print(data.info())
    print("Number of NaN:")
    print(data.isnull().sum(axis=0))
    return data


# Esempio di utilizzo
if __name__ == "__main__":
    file_path = os.path.join("..", "datasets", "financial-fm", "Whole Sample dati contabili per LexisNexis.dta")
    print("Load dataset...")
    df = pd.read_stata(file_path)
    print("Start preprocessing...")
    df_preprocessed = impute_data(df)

    # Salva il risultato
    output_path = os.path.join("..", "datasets", "financial-fm", "preprocessed_data.csv")
    print(f"Salve preprocessed dataset {output_path}...")
    df_preprocessed.to_csv(output_path, index=False)
    print("--- All done. ---")
