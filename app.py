import streamlit as st
import pandas as pd

from data_analyzer import (
    get_basic_info,
    get_missing_values,
    get_data_types,
    get_numeric_summary,
    get_categorical_summary,
    detect_outliers
)

from ai_engine import (
    generate_cleaning_recommendations,
    generate_visualization_recommendations,
    ask_dataset_question,
    generate_data_insights,
    generate_data_report
)

from report_generator import create_pdf_report

from visualizer import create_chart
# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🤖 Generative AI Data Science Assistant")

st.write(
    "Upload a dataset and use AI-powered tools to "
    "analyze, clean, visualize and understand your data."
)


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "📂 Upload your dataset",
    type=["csv", "xlsx"]
)


# --------------------------------------------------
# DATA PROCESSING
# --------------------------------------------------

df = None

if uploaded_file is not None:

    # Read CSV
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    # Read Excel
    else:
        df = pd.read_excel(uploaded_file)

    st.success(
        f"Successfully uploaded: {uploaded_file.name}"
    )


    # --------------------------------------------------
    # BASIC INFORMATION
    # --------------------------------------------------

    info = get_basic_info(df)

    st.subheader("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Rows", info["rows"])

    with col2:
        st.metric("Columns", info["columns"])

    with col3:
        st.metric(
            "Missing Values",
            info["missing_values"]
        )

    with col4:
        st.metric(
            "Duplicate Rows",
            info["duplicate_rows"]
        )


    # --------------------------------------------------
    # DATA PREVIEW
    # --------------------------------------------------

    st.subheader("👀 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


    # --------------------------------------------------
    # DATA TYPES
    # --------------------------------------------------

    st.subheader("🔤 Data Types")

    dtype_df = get_data_types(df)

    st.dataframe(
        dtype_df,
        use_container_width=True
    )


    # --------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------

    st.subheader("🧹 Missing Value Analysis")

    missing_df = get_missing_values(df)

    if missing_df.empty:

        st.success(
            "✅ No missing values detected!"
        )

    else:

        st.warning(
            f"⚠️ {len(missing_df)} columns contain missing values."
        )

        st.dataframe(
            missing_df,
            use_container_width=True
        )


    # --------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------

    st.subheader("♻️ Duplicate Analysis")

    duplicate_count = df.duplicated().sum()

    if duplicate_count == 0:

        st.success(
            "✅ No duplicate rows detected!"
        )

    else:

        st.warning(
            f"⚠️ {duplicate_count} duplicate rows detected."
        )


    # --------------------------------------------------
    # NUMERICAL STATISTICS
    # --------------------------------------------------

    st.subheader("📈 Numerical Statistics")

    numeric_summary = get_numeric_summary(df)

    if numeric_summary.empty:

        st.info(
            "No numerical columns found."
        )

    else:

        st.dataframe(
            numeric_summary,
            use_container_width=True
        )


    # --------------------------------------------------
    # CATEGORICAL ANALYSIS
    # --------------------------------------------------

    st.subheader("🏷️ Categorical Analysis")

    categorical_summary = get_categorical_summary(df)

    if categorical_summary.empty:

        st.info(
            "No categorical columns found."
        )

    else:

        st.dataframe(
            categorical_summary,
            use_container_width=True
        )


    # --------------------------------------------------
    # OUTLIER DETECTION
    # --------------------------------------------------

    st.subheader("🚨 Outlier Detection")

    outlier_df = detect_outliers(df)

    if outlier_df.empty:

        st.info(
            "No numerical columns available for outlier detection."
        )

    else:

        st.dataframe(
            outlier_df,
            use_container_width=True
        )

        st.caption(
            "Outliers are detected using the IQR "
            "(Interquartile Range) method."
        )


if df is not None:

    # ==================================================
    # AI DATA CLEANING ASSISTANT
    # ==================================================

    st.divider()

    st.subheader("🤖 AI Data Cleaning Assistant")

    st.write(
        "Let AI check your dataset and explain possible "
        "data-quality problems in simple words."
    )

    st.caption(
        "The AI provides recommendations. "
        "It does not automatically change your original dataset."
    )


    if st.button("✨ Analyze My Dataset"):

        with st.spinner(
            "🤖 AI is checking your dataset..."
        ):

            try:

                recommendations = (
                    generate_cleaning_recommendations(df)
                )

                if recommendations:

                    st.success(
                        "✅ Dataset analysis completed!"
                    )

                    st.markdown(
                        recommendations
                    )

                else:

                    st.warning(
                        "⚠️ No cleaning recommendations "
                        "were generated."
                    )

            except Exception:

                st.error(
                    "❌ Unable to analyze the dataset right now."
                )

                st.info(
                    "Please try again."
                )

    # --------------------------------------------------
    # AI VISUALIZATION RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("📊 AI Visualization Assistant")

    st.write(
        "Let AI recommend the most useful charts "
        "for your dataset."
    )

    if st.button("📊 Recommend Visualizations"):

        with st.spinner("🤖 AI is analyzing your dataset..."):

            try:

                visualization_recommendations = (
                    generate_visualization_recommendations(df)
                )

                if visualization_recommendations:

                    st.success(
                        "✅ Visualization recommendations generated!"
                    )

                    st.markdown(
                        visualization_recommendations
                    )

                else:

                    st.warning(
                        "⚠️ The AI did not return recommendations. "
                        "Please try again."
                    )

            except Exception:

                st.error(
                    "❌ Unable to generate visualization "
                    "recommendations right now."
                )

                st.info(
                    "Please try again after a few seconds."
                )


    # --------------------------------------------------
    # INTERACTIVE CHART GENERATOR
    # --------------------------------------------------

    st.divider()

    st.subheader("📈 Create Visualization")

    all_columns = list(df.columns)

    numeric_columns = list(
        df.select_dtypes(include="number").columns
    )

    categorical_columns = list(
        df.select_dtypes(
            include=["object", "category"]
        ).columns
    )

    chart_type = st.selectbox(
        "Select chart type",
        [
            "Bar Chart",
            "Line Chart",
            "Scatter Plot",
            "Histogram",
            "Pie Chart"
        ]
    )


    # --------------------------------------------------
    # HISTOGRAM
    # --------------------------------------------------

    if chart_type == "Histogram":

        if not numeric_columns:

            st.warning(
                "No numerical columns are available "
                "for a histogram."
            )

        else:

            x_column = st.selectbox(
                "Select numerical column",
                numeric_columns
            )

            y_column = None


    # --------------------------------------------------
    # SCATTER PLOT
    # --------------------------------------------------

    elif chart_type == "Scatter Plot":

        if len(numeric_columns) < 2:

            st.warning(
                "Scatter plot requires at least "
                "two numerical columns."
            )

        else:

            x_column = st.selectbox(
                "Select X-axis",
                numeric_columns
            )

            y_options = [
                column
                for column in numeric_columns
                if column != x_column
            ]

            y_column = st.selectbox(
                "Select Y-axis",
                y_options
            )


    # --------------------------------------------------
    # PIE CHART
    # --------------------------------------------------

    elif chart_type == "Pie Chart":

        if not categorical_columns:

            st.warning(
                "Pie chart requires a categorical "
                "column such as Region or Product."
            )

        elif not numeric_columns:

            st.warning(
                "Pie chart requires a numerical "
                "column such as Revenue or Quantity."
            )

        else:

            x_column = st.selectbox(
                "Select Category",
                categorical_columns
            )

            y_column = st.selectbox(
                "Select Value",
                numeric_columns
            )


    # --------------------------------------------------
    # BAR CHART
    # --------------------------------------------------

    elif chart_type == "Bar Chart":

        if not numeric_columns:

            st.warning(
                "Bar chart requires a numerical column."
            )

        else:

            x_column = st.selectbox(
                "Select Category / X-axis",
                all_columns
            )

            y_column = st.selectbox(
                "Select Numerical Value / Y-axis",
                numeric_columns
            )


    # --------------------------------------------------
    # LINE CHART
    # --------------------------------------------------

    elif chart_type == "Line Chart":

        if not numeric_columns:

            st.warning(
                "Line chart requires a numerical column."
            )

        else:

            x_column = st.selectbox(
                "Select X-axis",
                all_columns
            )

            y_column = st.selectbox(
                "Select Numerical Value / Y-axis",
                numeric_columns
            )


    # --------------------------------------------------
    # GENERATE CHART
    # --------------------------------------------------

    if (
        "x_column" in locals()
        and x_column is not None
        and (
            chart_type == "Histogram"
            or "y_column" in locals()
        )
    ):

        if st.button("🚀 Generate Chart"):

            try:

                fig = create_chart(
                    df,
                    chart_type,
                    x_column,
                    y_column
                )

                if fig is not None:

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.error(
                        "Unable to create this chart."
                    )

            except Exception as e:

                st.error(
                    f"Chart generation error: {e}"
                )

    # ==================================================
    # ASK AI ABOUT DATASET
    # ==================================================

    st.divider()

    st.subheader("💬 Ask AI About Your Dataset")

    st.write(
        "Ask any question about your uploaded dataset "
        "using normal language."
    )

    st.caption(
        "The AI uses your uploaded dataset to answer "
        "questions, perform calculations and explain patterns."
    )


    question = st.text_area(
        "💬 What would you like to know?",
        placeholder=(
            "Examples:\n"
            "• Which region has the highest revenue?\n"
            "• What is the average temperature?\n"
            "• How many customers are from Mumbai?\n"
            "• Which product sold the most?\n"
            "• Are there any missing values?\n"
            "• What are the main patterns in this dataset?\n"
            "• Compare sales between different regions."
        ),
        height=130
    )


    if st.button(
        "🤖 Ask AI",
        use_container_width=False
    ):

        if question.strip() == "":

            st.warning(
                "⚠️ Please enter a question first."
            )

        else:

            with st.spinner(
                "🤖 AI is analyzing your dataset and question..."
            ):

                try:

                    answer = ask_dataset_question(
                        df,
                        question
                    )

                    st.success(
                        "✅ Analysis completed!"
                    )

                    st.markdown(answer)

                except Exception as e:

                    st.error(
                        "❌ Unable to answer the question right now."
                    )

                    st.info(
                        "Please try again. If the problem continues, "
                        "check your Gemini API connection."
                    )

    # --------------------------------------------------
    # AI DATA SCIENCE REPORT
    # --------------------------------------------------

    st.divider()

    st.subheader("📄 AI Data Science Report")

    st.write(
        "Generate a professional data analysis report "
        "using Generative AI."
    )

    if st.button("📄 Generate Full Report"):

        with st.spinner(
            "AI is preparing your report..."
        ):

            report = generate_data_report(df)

        st.markdown(report)

        pdf_data = create_pdf_report(report)

        st.download_button(
            label="⬇️ Download Report",
            data=pdf_data,
            file_name="AI_Data_Science_Report.pdf",
            mime="application/pdf"
        )
