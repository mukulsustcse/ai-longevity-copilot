from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EHR_PATH = RAW_DATA_DIR / "ehr_records.csv"
LIFESTYLE_PATH = RAW_DATA_DIR / "lifestyle_survey.csv"
WEARABLE_PATH = RAW_DATA_DIR / "wearable_telemetry_1.csv"
DICT_PATH = RAW_DATA_DIR / "data_dictionary.xlsx"


def print_section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def inspect_dataframe(name: str, df: pd.DataFrame) -> None:
    print_section(f"{name} — BASIC INFO")
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    for col in df.columns:
        print(f" - {col}")

    print_section(f"{name} — DTYPES")
    print(df.dtypes.to_string())

    print_section(f"{name} — HEAD (FIRST 5 ROWS)")
    print(df.head().to_string(index=False))

    print_section(f"{name} — MISSING VALUES (TOP 30)")
    missing = df.isna().sum().sort_values(ascending=False)
    print(missing.head(30).to_string())

    print_section(f"{name} — NUMERIC SUMMARY")
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.shape[1] > 0:
        print(numeric_df.describe().T.to_string())
    else:
        print("No numeric columns found.")

    if "patient_id" in df.columns:
        print_section(f"{name} — PATIENT ID CHECK")
        print(f"Unique patient_id count: {df['patient_id'].nunique()}")
        print(f"Duplicate patient_id rows: {df['patient_id'].duplicated().sum()}")


def inspect_excel_dictionary(path: Path) -> None:
    print_section("DATA DICTIONARY — SHEET NAMES")
    try:
        xls = pd.ExcelFile(path)
        print(xls.sheet_names)

        for sheet_name in xls.sheet_names:
            df_sheet = pd.read_excel(path, sheet_name=sheet_name)
            print_section(f"DATA DICTIONARY — SHEET: {sheet_name}")
            print(f"Shape: {df_sheet.shape}")
            print(df_sheet.head(10).to_string(index=False))
    except Exception as e:
        print(f"Could not read Excel dictionary: {e}")


def wearable_patient_distribution(wearable: pd.DataFrame) -> None:
    if "patient_id" not in wearable.columns:
        print_section("WEARABLE PATIENT DISTRIBUTION")
        print("patient_id column not found.")
        return

    counts = wearable.groupby("patient_id").size()

    print_section("WEARABLE — ROW COUNT PER PATIENT")
    print(counts.describe().to_string())

    print_section("WEARABLE — SAMPLE COUNTS (FIRST 20 PATIENTS)")
    print(counts.head(20).to_string())

    print_section("WEARABLE — PATIENTS WITH MIN/MAX ROWS")
    print(f"Min rows per patient: {counts.min()}")
    print(f"Max rows per patient: {counts.max()}")

    unusual = counts[(counts != counts.mode().iloc[0])]
    print_section("WEARABLE — UNUSUAL PATIENT COUNTS")
    if len(unusual) == 0:
        print("All patients have the same number of wearable rows.")
    else:
        print(unusual.to_string())


def merge_key_check(ehr: pd.DataFrame, lifestyle: pd.DataFrame, wearable: pd.DataFrame) -> None:
    print_section("MERGE KEY CHECK")

    ehr_ids = set(ehr["patient_id"].unique()) if "patient_id" in ehr.columns else set()
    lifestyle_ids = set(lifestyle["patient_id"].unique()) if "patient_id" in lifestyle.columns else set()
    wearable_ids = set(wearable["patient_id"].unique()) if "patient_id" in wearable.columns else set()

    print(f"EHR unique patient_id: {len(ehr_ids)}")
    print(f"Lifestyle unique patient_id: {len(lifestyle_ids)}")
    print(f"Wearable unique patient_id: {len(wearable_ids)}")

    print(f"\nPatients in EHR but not Lifestyle: {len(ehr_ids - lifestyle_ids)}")
    print(f"Patients in EHR but not Wearable: {len(ehr_ids - wearable_ids)}")
    print(f"Patients in Lifestyle but not EHR: {len(lifestyle_ids - ehr_ids)}")
    print(f"Patients in Wearable but not EHR: {len(wearable_ids - ehr_ids)}")
    print(f"Patients common to all 3: {len(ehr_ids & lifestyle_ids & wearable_ids)}")


def main() -> None:
    print_section("PROJECT PATH CHECK")
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"RAW_DATA_DIR: {RAW_DATA_DIR}")

    print_section("FILE EXISTENCE CHECK")
    for path in [EHR_PATH, LIFESTYLE_PATH, WEARABLE_PATH, DICT_PATH]:
        print(f"{path.name}: {'FOUND' if path.exists() else 'MISSING'} -> {path}")

    if not EHR_PATH.exists() or not LIFESTYLE_PATH.exists() or not WEARABLE_PATH.exists():
        raise FileNotFoundError(
            "One or more required files are missing in data/raw/. "
            "Please place ehr_records.csv, lifestyle_survey.csv, wearable_telemetry_1.csv, "
            "and data_dictionary.xlsx there."
        )

    ehr = pd.read_csv(EHR_PATH)
    lifestyle = pd.read_csv(LIFESTYLE_PATH)
    wearable = pd.read_csv(WEARABLE_PATH)

    inspect_dataframe("EHR", ehr)
    inspect_dataframe("LIFESTYLE", lifestyle)
    inspect_dataframe("WEARABLE", wearable)

    wearable_patient_distribution(wearable)
    merge_key_check(ehr, lifestyle, wearable)

    if DICT_PATH.exists():
        inspect_excel_dictionary(DICT_PATH)
    else:
        print_section("DATA DICTIONARY")
        print("data_dictionary.xlsx not found. Skipping dictionary inspection.")

    print_section("DONE")
    print("Inspection completed successfully.")


if __name__ == "__main__":
    main()