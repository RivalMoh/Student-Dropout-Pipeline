import pandas as pd
import sqlite3


def extract_data(source_path):
    print("Extracting data...")
    df = pd.read_csv(source_path, sep=";")
    return df


def transform_data(df):
    print("Transforming data...")

    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    df.insert(
        0, "student_id", ["STU_" + str(i).zfill(4) for i in range(1, len(df) + 1)]
    )

    student_cols = [
        "student_id",
        "application_mode",
        "course",
        "gender",
        "age_at_enrollment",
        "admission_grade",
        "unemployment_rate",
        "inflation_rate",
        "gdp",
        "target",
    ]

    # student_info
    student_df = df[student_cols].copy()
    student_df.rename(columns={"target": "current_status"}, inplace=True)

    # financial_info
    financial_cols = [
        "student_id",
        "debtor",
        "tuition_fees_up_to_date",
        "scholarship_holder",
    ]
    financials_df = df[financial_cols].copy()

    # academic_records
    metrics = [
        "credited",
        "enrolled",
        "evaluations",
        "approved",
        "grade",
        "without_evaluations",
    ]

    sem1_cols = ["student_id"] + [
        f"curricular_units_1st_sem_({metric})" for metric in metrics
    ]
    sem1_df = df[sem1_cols].copy()
    sem1_df["semester_index"] = 1
    sem1_df.columns = ["student_id"] + metrics + ["semester_index"]

    sem2_cols = ["student_id"] + [
        f"curricular_units_2nd_sem_({metric})" for metric in metrics
    ]
    sem2_df = df[sem2_cols].copy()
    sem2_df["semester_index"] = 2
    sem2_df.columns = ["student_id"] + metrics + ["semester_index"]

    academic_df = pd.concat([sem1_df, sem2_df], ignore_index=True)

    return student_df, academic_df, financials_df


def load_data(students_df, academics_df, financials_df, db_path):
    print("Loading data into database...")
    conn = sqlite3.connect("db_path")
    students_df.to_sql("students", conn, if_exists="replace", index=False)
    academics_df.to_sql("academic_records", conn, if_exists="replace", index=False)
    financials_df.to_sql("financial_records", conn, if_exists="replace", index=False)

    print("ETL Pipeline completed successfully.")

    print("\n--- Database Validation Check ---")

    test_query = """
    select s.student_id, s.current_status, f.tuition_fees_up_to_date, a.semester_index, a.grade
    from students s
    join financial_records f on s.student_id = f.student_id
    join academic_records a on s.student_id = a.student_id
    where s.student_id = 'STU_0001'
    """

    validation_df = pd.read_sql_query(test_query, conn)
    print(validation_df)

    conn.close()


if __name__ == "__main__":
    raw_data = extract_data("data/raw/data.csv")
    clean_students_df, clean_academics_df, clean_financials_df = transform_data(
        raw_data
    )
    load_data(
        clean_students_df,
        clean_academics_df,
        clean_financials_df,
        "outputs/dropout_prediction.db",
    )
