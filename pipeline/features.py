import pandas as pd
import sqlite3


def run_feature_engineering(db_path, output_path):
    print("Extracting data from database...")
    conn = sqlite3.connect("dropout_prediction.db")
    students_df = pd.read_sql_query("SELECT * FROM students", conn)
    academics_df = pd.read_sql_query("SELECT * FROM academic_records", conn)
    financials_df = pd.read_sql_query("SELECT * FROM financial_records", conn)
    conn.close()

    print("Pivoting academic records...")
    academics_wide = academics_df.pivot(index="student_id", columns="semester_index")

    # Flatten the multi-level columns
    academics_wide.columns = [
        f"{col[0]}_sem_{col[1]}" for col in academics_wide.columns.values
    ]
    academics_wide = academics_wide.reset_index()

    print("Merging datasets into master modeling table...")
    master_df = students_df.merge(financials_df, on="student_id", how="inner")
    master_df = master_df.merge(academics_wide, on="student_id", how="inner")

    print(f"Original student count: {len(students_df)}")
    print(f"Final student count after merging: {len(master_df)}")

    print("Calculcating performances deltas...")
    master_df["grade_delta"] = master_df["grade_sem_2"] - master_df["grade_sem_1"]
    master_df["approved_units_delta"] = (
        master_df["approved_sem_2"] - master_df["approved_sem_1"]
    )

    print("\nEngineered features output:")
    print(
        master_df[
            [
                "student_id",
                "grade_sem_1",
                "grade_sem_2",
                "grade_delta",
                "approved_units_delta",
            ]
        ].head()
    )

    print("\nData Distribution:")
    print(master_df["current_status"].value_counts(normalize=True) * 100)

    master_df.to_csv("output_path", index=False)
    return master_df


if __name__ == "__main__":
    run_feature_engineering(
        "outputs/dropout_prediction.db", "outputs/master_modeling_table.csv"
    )
