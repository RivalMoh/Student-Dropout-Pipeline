from pipeline.etl import extract_data, transform_data, load_data
from pipeline.features import run_feature_engineering
from pipeline.modeling import run_modeling

if __name__ == "__main__":
    print("\n--- Starting ETL Pipeline ---")
    raw_data = extract_data("data/raw/data.csv")
    students_df, academics_df, financials_df = transform_data(raw_data)
    load_data(students_df, academics_df, financials_df, "outputs/dropout_prediction.db")

    print("\n--- Starting Feature Engineering ---")
    run_feature_engineering(
        "outputs/dropout_prediction.db", "outputs/master_modeling_table.csv"
    )

    print("\n--- Starting Modeling Pipeline ---")
    run_modeling("outputs/master_modeling_table.csv")