import plotly.express as px


def create_chart(
    df,
    chart_type,
    x_column,
    y_column=None
):

    # ----------------------------------------------
    # BAR CHART
    # ----------------------------------------------

    if chart_type == "Bar Chart":

        chart_data = (
            df.groupby(x_column)[y_column]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            chart_data,
            x=x_column,
            y=y_column,
            title=f"{y_column} by {x_column}"
        )


    # ----------------------------------------------
    # LINE CHART
    # ----------------------------------------------

    elif chart_type == "Line Chart":

        chart_data = df.copy()

        fig = px.line(
            chart_data,
            x=x_column,
            y=y_column,
            title=f"{y_column} over {x_column}"
        )


    # ----------------------------------------------
    # SCATTER PLOT
    # ----------------------------------------------

    elif chart_type == "Scatter Plot":

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=f"{y_column} vs {x_column}"
        )


    # ----------------------------------------------
    # HISTOGRAM
    # ----------------------------------------------

    elif chart_type == "Histogram":

        fig = px.histogram(
            df,
            x=x_column,
            title=f"Distribution of {x_column}"
        )


    # ----------------------------------------------
    # PIE CHART
    # ----------------------------------------------

    elif chart_type == "Pie Chart":

        chart_data = (
            df.groupby(x_column)[y_column]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            chart_data,
            names=x_column,
            values=y_column,
            title=f"{y_column} by {x_column}"
        )


    else:

        return None


    return fig