import pandas as pd


def get_basic_info(df):
    """Return basic information about the dataset."""

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_missing_values(df):
    """Return missing-value information for each column."""

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    missing_df["Missing Percentage"] = (
        missing_df["Missing Values"] / len(df) * 100
    ).round(2)

    return missing_df[missing_df["Missing Values"] > 0]


def get_data_types(df):
    """Return data types of all columns."""

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    return dtype_df


def get_numeric_summary(df):
    """Return statistical summary for numerical columns."""

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return pd.DataFrame()

    return numeric_df.describe().T


def get_categorical_summary(df):
    """Return information about categorical columns."""

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    summary = []

    for column in categorical_columns:
        summary.append({
            "Column": column,
            "Unique Values": df[column].nunique(),
            "Most Common Value": df[column].mode().iloc[0]
            if not df[column].mode().empty else "N/A"
        })

    return pd.DataFrame(summary)


def detect_outliers(df):
    """Detect potential outliers using the IQR method."""

    numeric_columns = df.select_dtypes(include="number").columns

    results = []

    for column in numeric_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        results.append({
            "Column": column,
            "Outliers": len(outliers),
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2)
        })

    return pd.DataFrame(results)