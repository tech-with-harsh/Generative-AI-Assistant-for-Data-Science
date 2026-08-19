import os
import time

from dotenv import load_dotenv
from google import genai


# ==================================================
# LOAD ENVIRONMENT VARIABLES
# ==================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Please add it to your .env file."
    )


# ==================================================
# CREATE GEMINI CLIENT
# ==================================================

client = genai.Client(api_key=api_key)


# ==================================================
# GEMINI AI RESPONSE
# RETRY + MODEL FALLBACK
# ==================================================

def generate_ai_response(
    prompt,
    max_output_tokens=1800
):

    # Use valid Gemini model IDs
    models = [
        "gemini-2.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview"
    ]

    last_error = None

    for model in models:

        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "temperature": 0.1,
                        "max_output_tokens": max_output_tokens
                    }
                )

                # Make sure the response actually contains text
                if response and response.text:

                    return response.text.strip()

                last_error = (
                    f"{model} returned an empty response."
                )

                break

            except Exception as e:

                last_error = e
                error_text = str(e)

                # ------------------------------------------
                # TEMPORARY API ERRORS
                # ------------------------------------------

                temporary_error = (
                    "503" in error_text
                    or "UNAVAILABLE" in error_text
                    or "429" in error_text
                    or "500" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                )

                if temporary_error:

                    if attempt < 2:

                        wait_time = 2 ** attempt

                        time.sleep(wait_time)

                        continue

                    else:

                        # Try the next model
                        break

                # ------------------------------------------
                # MODEL NOT FOUND / INVALID MODEL
                # ------------------------------------------

                if (
                    "404" in error_text
                    or "NOT_FOUND" in error_text
                    or "not found" in error_text.lower()
                ):

                    # Try the next model
                    break

                # ------------------------------------------
                # OTHER ERROR
                # ------------------------------------------

                if attempt < 2:

                    time.sleep(2 ** attempt)

                else:

                    break


    # ==================================================
    # ALL MODELS FAILED
    # ==================================================

    return (
        "⚠️ The AI service could not generate a response "
        "right now.\n\n"
        "Please try again in a few seconds."
    )

# ==================================================
# AI DATA CLEANING ASSISTANT
# ==================================================

# ==================================================
# AI DATA CLEANING ASSISTANT
# ==================================================

def generate_cleaning_recommendations(df):

    rows = df.shape[0]
    columns = df.shape[1]

    problems = []
    good_points = []

    # ==================================================
    # 1. MISSING VALUES
    # ==================================================

    missing = df.isnull().sum()
    total_missing = int(missing.sum())

    if total_missing > 0:

        missing_columns = []

        for column, count in missing.items():

            if count > 0:

                percentage = (count / rows) * 100

                missing_columns.append(
                    f"{column}: {count} missing "
                    f"({percentage:.1f}%)"
                )

        problems.append(
            {
                "type": "Missing Values",
                "details": "; ".join(missing_columns)
            }
        )

    else:

        good_points.append(
            "No missing values were found."
        )


    # ==================================================
    # 2. DUPLICATE ROWS
    # ==================================================

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        problems.append(
            {
                "type": "Duplicate Rows",
                "details": (
                    f"{duplicate_count} duplicate rows were found."
                )
            }
        )

    else:

        good_points.append(
            "No duplicate rows were found."
        )


    # ==================================================
    # 3. DATA TYPES
    # ==================================================

    for column in df.columns:

        dtype = str(df[column].dtype)

        # Check whether column looks like a date/time
        column_name = column.lower()

        looks_like_date = any(
            word in column_name
            for word in [
                "date",
                "time",
                "timestamp",
                "datetime"
            ]
        )

        if looks_like_date and dtype == "object":

            problems.append(
                {
                    "type": "Date/Time Stored as Text",
                    "details": (
                        f"The column '{column}' appears to "
                        f"contain date/time information but is "
                        f"stored as text."
                    )
                }
            )


    # ==================================================
    # 4. CATEGORICAL CONSISTENCY
    # ==================================================

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        values = (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(values) == 0:
            continue

        # Detect values that differ only by capitalization
        normalized = {}

        for value in values.unique():

            key = value.lower()

            if key not in normalized:

                normalized[key] = []

            normalized[key].append(value)


        inconsistent_groups = []

        for key, variants in normalized.items():

            unique_variants = list(set(variants))

            if len(unique_variants) > 1:

                inconsistent_groups.append(
                    unique_variants
                )


        if inconsistent_groups:

            problems.append(
                {
                    "type": "Inconsistent Category Names",
                    "details": (
                        f"The column '{column}' contains values "
                        f"that may represent the same category "
                        f"but use different formatting: "
                        f"{inconsistent_groups[:5]}"
                    )
                }
            )


    # ==================================================
    # 5. NUMERICAL VALUES
    # ==================================================

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numerical_columns:

        series = df[column].dropna()

        if len(series) < 5:
            continue

        # Detect statistical outliers using IQR
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_limit = q1 - (1.5 * iqr)
        upper_limit = q3 + (1.5 * iqr)

        outlier_count = int(
            (
                (series < lower_limit)
                | (series > upper_limit)
            ).sum()
        )

        if outlier_count > 0:

            problems.append(
                {
                    "type": "Unusual Numerical Values",
                    "details": (
                        f"The column '{column}' contains "
                        f"{outlier_count} values that are "
                        f"statistically unusual."
                    )
                }
            )


    # ==================================================
    # 6. SENSOR / PHYSICAL DATA
    # ==================================================

    sensor_keywords = [
        "temperature",
        "temp",
        "humidity",
        "pressure",
        "moisture",
        "soil",
        "heart_rate",
        "pulse",
        "light"
    ]

    sensor_columns = []

    for column in df.columns:

        column_name = column.lower()

        if any(
            keyword in column_name
            for keyword in sensor_keywords
        ):

            sensor_columns.append(column)


    if sensor_columns:

        for column in sensor_columns:

            problems.append(
                {
                    "type": "Sensor Range Check",
                    "details": (
                        f"'{column}' appears to be a physical "
                        f"sensor measurement. Its values should "
                        f"be checked against the expected range "
                        f"of the actual sensor."
                    )
                }
            )


    # ==================================================
    # DATASET SUMMARY
    # ==================================================

    data_types = []

    for column in df.columns:

        data_types.append(
            f"{column}: {df[column].dtype}"
        )


    # ==================================================
    # NO PROBLEMS
    # ==================================================

    if not problems:

        return """
## 🧹 Data Cleaning Recommendations

### Overall Data Quality

✅ **Your dataset looks clean based on the checks performed.**

- No missing values were found.
- No duplicate rows were found.
- No obvious formatting problems were detected.
- No statistical numerical issues were detected.

### Recommended Action

Your dataset can be used for further analysis.

However, always check whether the values make sense
for the real-world context of your dataset.
"""


    # ==================================================
    # PREPARE FACTS FOR AI
    # ==================================================

    problem_text = []

    for index, problem in enumerate(
        problems,
        start=1
    ):

        problem_text.append(
            f"""
Problem {index}
Type: {problem["type"]}
Details: {problem["details"]}
"""
        )


    facts = "\n".join(problem_text)


    # ==================================================
    # AI PROMPT
    # ==================================================

    prompt = f"""
You are a professional Data Cleaning Assistant.

The user is a beginner.

Your job is to explain the DATA CLEANING FINDINGS below
in very simple English.

DO NOT perform your own analysis.
DO NOT invent additional problems.
Only explain the findings provided below.

==================================================
DATASET
==================================================

Rows: {rows}
Columns: {columns}

==================================================
ACTUAL FINDINGS
==================================================

{facts}

==================================================
GOOD POINTS
==================================================

{chr(10).join(good_points)}

==================================================
RESPONSE FORMAT
==================================================

You MUST follow this exact structure:

# 🧹 AI Data Cleaning Recommendations

## 1. Overall Data Quality

Write 2 short sentences explaining the overall
quality of the dataset.

## 2. Problems Found

For EVERY problem provided above, create a section:

### Problem 1: [Problem Name]

**What is the problem?**

Explain the problem in simple English.

**Why does it matter?**

Explain why this problem can affect analysis.

**What should I do?**

Give one simple practical action.

Then continue with Problem 2, Problem 3, etc.

## 3. Good Points

Mention the positive findings provided above.

## 4. Recommended Actions

Give a numbered list of the most important actions.

==================================================
IMPORTANT RULES
==================================================

- Use simple English.
- Complete every sentence.
- Never stop a sentence halfway.
- Never leave a heading empty.
- Do not show Python code.
- Do not mention Python functions.
- Do not use terms such as .astype(), .title(),
  .fillna(), .dropna(), etc.
- Do not invent information.
- Do not create problems that are not in the findings.
- If a value is statistically unusual, say it should
  be checked. Do NOT automatically say it is wrong.
- For sensor values, explain that the user should compare
  them with the expected range of the actual sensor.
- Keep explanations short but complete.
- Finish the entire response.
"""


    # ==================================================
    # GENERATE AI RESPONSE
    # ==================================================

    response = generate_ai_response(
        prompt,
        max_output_tokens=1800
    )


    # ==================================================
    # SAFETY CHECK
    # ==================================================

    if not response:

        response = (
            "## 🧹 AI Data Cleaning Recommendations\n\n"
            "The AI could not generate the explanation. "
            "Please try again."
        )


    return response

# ==================================================
# AI VISUALIZATION RECOMMENDATIONS
# ==================================================

def generate_visualization_recommendations(df):

    # ----------------------------------------------
    # BASIC DATASET INFORMATION
    # ----------------------------------------------

    rows = df.shape[0]
    columns = df.shape[1]

    numeric_columns = list(
        df.select_dtypes(include="number").columns
    )

    categorical_columns = list(
        df.select_dtypes(
            include=["object", "category"]
        ).columns
    )

    datetime_columns = list(
        df.select_dtypes(
            include=["datetime64"]
        ).columns
    )


    # ----------------------------------------------
    # DATASET SUMMARY
    # ----------------------------------------------

    numeric_info = []

    for column in numeric_columns:

        series = df[column]

        numeric_info.append(
            f"- {column}: "
            f"mean {series.mean():.2f}, "
            f"min {series.min()}, "
            f"max {series.max()}, "
            f"unique values {series.nunique()}"
        )

    if not numeric_info:
        numeric_text = "No numerical columns."
    else:
        numeric_text = "\n".join(numeric_info)


    categorical_info = []

    for column in categorical_columns:

        top_values = (
            df[column]
            .dropna()
            .value_counts()
            .head(5)
            .to_dict()
        )

        categorical_info.append(
            f"- {column}: {top_values}"
        )

    if not categorical_info:
        categorical_text = "No categorical columns."
    else:
        categorical_text = "\n".join(categorical_info)


    if datetime_columns:
        datetime_text = "\n".join(
            f"- {column}" for column in datetime_columns
        )
    else:
        datetime_text = "No date/time columns."


    # ----------------------------------------------
    # AI PROMPT
    # ----------------------------------------------

    prompt = f"""
You are a professional Data Visualization Expert.

The user is a beginner.

Your job is to recommend charts for the dataset
described below.

CRITICAL RULE: You MUST start your response with the
best chart recommendation. Write it FIRST before
anything else.

After the best chart, recommend other useful charts.

Use ONLY the information provided.

==================================================
DATASET
==================================================

Rows: {rows}
Columns: {columns}

==================================================
NUMERICAL COLUMNS
==================================================

{numeric_text}

==================================================
CATEGORICAL COLUMNS
==================================================

{categorical_text}

==================================================
DATE/TIME COLUMNS
==================================================

{datetime_text}

==================================================
RESPONSE FORMAT
==================================================

Start your response EXACTLY like this:

# 📊 AI Visualization Recommendation

## 1. Best Chart

[Write the best chart name and columns here]

[Explain WHY this is the best chart]

## 2. Other Useful Charts

### Chart 2: [Chart Name]

**Which columns to use?**

[Name the columns]

**Why is it useful?**

[Explain in simple English]

(Continue with Chart 3, Chart 4, etc.)

## 3. Overview

Write 2 short sentences describing the dataset.

==================================================
IMPORTANT RULES
==================================================

- Recommend the single BEST chart first, then list
  other useful charts in order of importance.
- The best chart must be the one that reveals the
  most important pattern in this specific dataset.
- If there are date/time columns, a Line Chart
  is usually best for showing trends.
- If there are at least two numerical columns
  and no obvious time dimension, a Scatter Plot
  is usually best for exploring relationships.
- If there are categorical and numerical columns
  and no clear trend or correlation, a Bar Chart
  is usually best for comparisons.
- For other recommendations, suggest complementary
  chart types that reveal different aspects of the data.
- Only recommend charts that are possible with the
  columns actually present in the dataset.
- Never invent column names.
- Do not provide Python code.
- Use simple English.
- Complete every sentence.
- Finish the entire response.
"""


    # ----------------------------------------------
    # GENERATE AI RESPONSE
    # ----------------------------------------------

    response = generate_ai_response(
        prompt,
        max_output_tokens=2500
    )


    # ----------------------------------------------
    # SAFETY CHECK
    # ----------------------------------------------

    if not response:

        response = (
            "## 📊 AI Visualization Recommendations\n\n"
            "The AI could not generate the recommendations. "
            "Please try again."
        )


    return response


# ==================================================
# ASK AI ANY QUESTION ABOUT THE DATASET
# ==================================================

def ask_dataset_question(df, question):

    """
    Answer natural-language questions about the uploaded dataset.

    The AI receives:
    - Dataset structure
    - Column names
    - Data types
    - Statistics
    - Category information
    - Dataset rows when the dataset is reasonably small

    The AI is instructed to answer only using the dataset.
    """

    # --------------------------------------------------
    # BASIC DATASET INFORMATION
    # --------------------------------------------------

    rows = df.shape[0]
    columns = df.shape[1]

    column_info = []

    for column in df.columns:

        column_info.append(
            f"- {column} | "
            f"Type: {df[column].dtype} | "
            f"Unique values: {df[column].nunique()}"
        )


    # --------------------------------------------------
    # NUMERICAL SUMMARY
    # --------------------------------------------------

    numeric_columns = list(
        df.select_dtypes(
            include="number"
        ).columns
    )

    if numeric_columns:

        numeric_summary = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_string()
        )

    else:

        numeric_summary = (
            "No numerical columns available."
        )


    # --------------------------------------------------
    # CATEGORICAL SUMMARY
    # --------------------------------------------------

    categorical_columns = list(
        df.select_dtypes(
            include=["object", "category"]
        ).columns
    )

    categorical_info = []

    for column in categorical_columns:

        top_values = (
            df[column]
            .value_counts(dropna=False)
            .head(10)
            .to_dict()
        )

        categorical_info.append(
            f"{column}: {top_values}"
        )


    if categorical_info:

        categorical_summary = "\n".join(
            categorical_info
        )

    else:

        categorical_summary = (
            "No categorical columns available."
        )


    # --------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------

    missing_values = df.isnull().sum()

    missing_info = []

    for column, count in missing_values.items():

        if count > 0:

            missing_info.append(
                f"{column}: {count} missing values"
            )


    if missing_info:

        missing_summary = "\n".join(
            missing_info
        )

    else:

        missing_summary = (
            "No missing values."
        )


    # --------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------

    duplicate_count = int(
        df.duplicated().sum()
    )


    # --------------------------------------------------
    # DATASET CONTENT
    # --------------------------------------------------

    # For small/medium datasets, provide the actual rows.
    # This allows AI to answer questions about specific records.

    if rows <= 1000:

        dataset_content = df.to_csv(
            index=False
        )

    else:

        # For very large datasets, don't send the entire
        # dataset to the AI.

        dataset_content = (
            "The dataset is very large, so only a sample "
            "of the rows is provided below.\n\n"
            + df.head(200).to_csv(index=False)
        )


    # Prevent extremely large prompts
    max_dataset_characters = 120000

    if len(dataset_content) > max_dataset_characters:

        dataset_content = (
            dataset_content[
                :max_dataset_characters
            ]
            + "\n\n[Dataset content shortened]"
        )


    # --------------------------------------------------
    # AI PROMPT
    # --------------------------------------------------

    prompt = f"""
You are an intelligent and friendly Data Science Assistant.

The user has uploaded a dataset and is asking a question
about it.

Your job is to answer the user's question using the
provided dataset information.

==================================================
USER QUESTION
==================================================

{question}


==================================================
DATASET INFORMATION
==================================================

Number of rows: {rows}

Number of columns: {columns}

Columns:

{chr(10).join(column_info)}


==================================================
NUMERICAL STATISTICS
==================================================

{numeric_summary}


==================================================
CATEGORICAL INFORMATION
==================================================

{categorical_summary}


==================================================
MISSING VALUES
==================================================

{missing_summary}


==================================================
DUPLICATE ROWS
==================================================

{duplicate_count}


==================================================
DATASET CONTENT
==================================================

{dataset_content}


==================================================
IMPORTANT RULES
==================================================

1. Answer the user's question directly.

2. Use simple English.

3. The user may ask ANY natural-language question
   about the dataset.

4. Do not require the user to use technical terms.

5. If the question asks for a calculation such as:
   - average
   - maximum
   - minimum
   - count
   - percentage
   - comparison
   - total
   - ranking

   calculate the answer using the provided data.

6. If the question asks about a particular row,
   customer, product, employee, location or record,
   use the dataset content to answer.

7. If the user asks for a comparison, clearly compare
   the requested values.

8. If the user asks about trends or patterns,
   explain the pattern using the available data.

9. If the user asks about missing values, duplicates,
   data types or data quality, use the dataset information.

10. If the user asks a general question about the dataset,
    explain it using the available information.

11. NEVER invent values or facts.

12. If the dataset does not contain enough information
    to answer the question, clearly say:

    "I don't have enough information in the uploaded
    dataset to answer that accurately."

13. Do not pretend to know information that is not
    present in the dataset.

14. Do not show Python code.

15. Do not mention internal programming instructions.

16. If a column contains codes or abbreviations and
    their meaning cannot be determined from the dataset,
    tell the user that the meaning cannot be confirmed.

17. If the user asks a question unrelated to the dataset,
    you may answer briefly if it is a general data-science
    question. Otherwise explain that this assistant is
    primarily designed to answer questions about the
    uploaded dataset.

18. Complete every sentence.
    Never stop the response halfway.

19. Keep the answer concise but informative.

20. Use bullet points or small sections when useful.


==================================================
ANSWER FORMAT
==================================================

Start with:

### 💡 AI Answer

Then answer the question naturally.

If calculations or comparisons are involved,
show the important values clearly.

If useful, finish with:

### 📌 What This Means

Give a short explanation of what the result means.
"""


    # --------------------------------------------------
    # SEND TO GEMINI
    # --------------------------------------------------

    return generate_ai_response(
        prompt,
        max_output_tokens=1600
    )

# ==================================================
# AI INSIGHT GENERATOR
# ==================================================

def generate_data_insights(df):

    # ----------------------------------------------
    # NUMERICAL STATISTICS
    # ----------------------------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns


    if len(numeric_columns) > 0:

        numeric_summary = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_string()
        )

    else:

        numeric_summary = (
            "No numerical columns available."
        )


    # ----------------------------------------------
    # CATEGORICAL INFORMATION
    # ----------------------------------------------

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns


    categorical_summary = []


    for column in categorical_columns:

        top_values = (
            df[column]
            .value_counts()
            .head(5)
            .to_string()
        )

        categorical_summary.append(
            f"{column}:\n{top_values}"
        )


    if categorical_summary:

        categorical_text = "\n\n".join(
            categorical_summary
        )

    else:

        categorical_text = (
            "No categorical columns available."
        )


    # ----------------------------------------------
    # DATASET INFORMATION
    # ----------------------------------------------

    rows = df.shape[0]
    columns = df.shape[1]

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )


    # ----------------------------------------------
    # AI PROMPT
    # ----------------------------------------------

    prompt = f"""
You are a friendly data science assistant.

Analyze the dataset information below and provide
useful insights for a beginner.

DATASET SIZE

Rows: {rows}
Columns: {columns}

Missing values: {missing_values}

Duplicate rows: {duplicate_rows}


NUMERICAL SUMMARY

{numeric_summary}


CATEGORICAL SUMMARY

{categorical_text}


TASK

Generate 5 important insights.

For every insight:

1. State the finding.
2. Explain what it means.
3. Explain why it may be useful.

Use simple English.

Do not invent information.

Only use the information provided.

Do not provide Python code.
"""


    return generate_ai_response(
        prompt,
        max_output_tokens=900
    )


# ==================================================
# FAST AI DATA SCIENCE REPORT
# ==================================================

def generate_data_report(df):

    # ----------------------------------------------
    # BASIC INFORMATION
    # ----------------------------------------------

    rows = df.shape[0]
    columns = df.shape[1]

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )


    # ----------------------------------------------
    # NUMERICAL COLUMNS
    # ----------------------------------------------

    numeric_columns = list(
        df.select_dtypes(
            include="number"
        ).columns
    )


    if numeric_columns:

        numeric_summary = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_string()
        )

    else:

        numeric_summary = (
            "No numerical columns."
        )


    # ----------------------------------------------
    # CATEGORICAL COLUMNS
    # ----------------------------------------------

    categorical_columns = list(
        df.select_dtypes(
            include=["object", "category"]
        ).columns
    )


    categorical_summary = []


    for column in categorical_columns:

        values = (
            df[column]
            .value_counts()
            .head(3)
            .to_dict()
        )

        categorical_summary.append(
            f"{column}: {values}"
        )


    if categorical_summary:

        categorical_text = "\n".join(
            categorical_summary
        )

    else:

        categorical_text = (
            "No categorical columns."
        )


    # ----------------------------------------------
    # AI REPORT PROMPT
    # ----------------------------------------------

    prompt = f"""
You are a professional data scientist.

Create a concise and beginner-friendly
Data Science Analysis Report.

DATASET

Rows: {rows}

Columns: {columns}

Missing values: {missing_values}

Duplicate rows: {duplicate_rows}


NUMERICAL STATISTICS

{numeric_summary}


CATEGORICAL INFORMATION

{categorical_text}


Create these sections:

# Data Science Analysis Report

## 1. Executive Summary

Give a short overview of the dataset.


## 2. Dataset Overview

Explain the size and structure.


## 3. Data Quality

Explain missing values and duplicate rows.


## 4. Statistical Analysis

Explain the most important numerical patterns.


## 5. Key Insights

Give 5 important insights.


## 6. Cleaning Recommendations

Give practical recommendations.


## 7. Visualization Recommendations

Suggest useful charts.


## 8. Conclusion

Give a short conclusion.


IMPORTANT:

- Use only the provided information.
- Do not invent facts.
- Keep every section concise.
- Use simple English.
- Do not provide Python code.
- Make the report suitable for a college project.
"""


    return generate_ai_response(
        prompt,
        max_output_tokens=1200
    )