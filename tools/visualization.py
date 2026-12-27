
import pandas as pd
import plotly.express as px


def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_column: str = None,
    y_column: str = None,
    title: str = None,
    aggregation: str = "sum"
):

    supported_charts = [
        "histogram",
        "bar",
        "line",
        "box",
        "scatter",
        "heatmap",
        "pie"
    ]

    if chart_type not in supported_charts:
        raise ValueError(
            f"Unsupported chart type. Choose from: {supported_charts}"
        )

    if df.empty:
        raise ValueError("Cannot create a chart from an empty dataset.")

    if chart_type != "heatmap":
        if not x_column or x_column not in df.columns:
            raise ValueError("A valid x_column is required.")

    if y_column and y_column not in df.columns:
        raise ValueError("The specified y_column does not exist.")

    figure = None

    # 1. Histogram
    if chart_type == "histogram":

        if not pd.api.types.is_numeric_dtype(df[x_column]):
            raise ValueError("Histogram requires a numerical column.")

        figure = px.histogram(
            df,
            x=x_column,
            title=title or f"Distribution of {x_column}",
            labels={x_column: x_column},
            template="plotly_white"
        )

    # 2. Bar Chart
    elif chart_type == "bar":

        if y_column:
            if not pd.api.types.is_numeric_dtype(df[y_column]):
                raise ValueError("Bar chart requires a numerical y_column.")

            grouped = (
                df.groupby(x_column, dropna=False)[y_column]
                .agg(aggregation)
                .reset_index()
                .sort_values(y_column, ascending=False)
                .head(20)
            )

            figure = px.bar(
                grouped,
                x=x_column,
                y=y_column,
                title=title or f"{aggregation.title()} {y_column} by {x_column}",
                template="plotly_white"
            )

        else:
            counts = (
                df[x_column]
                .value_counts(dropna=False)
                .head(20)
                .reset_index()
            )

            counts.columns = [x_column, "count"]

            figure = px.bar(
                counts,
                x=x_column,
                y="count",
                title=title or f"Count by {x_column}",
                template="plotly_white"
            )

    # 3. Line Chart
    elif chart_type == "line":

        if not y_column:
            raise ValueError("Line chart requires a y_column.")

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise ValueError("Line chart requires a numerical y_column.")

        working_df = df[[x_column, y_column]].dropna().copy()

        working_df = working_df.sort_values(x_column)

        figure = px.line(
            working_df,
            x=x_column,
            y=y_column,
            markers=True,
            title=title or f"{y_column} Trend",
            template="plotly_white"
        )

    # 4. Box Plot
    elif chart_type == "box":

        if y_column:
            if not pd.api.types.is_numeric_dtype(df[y_column]):
                raise ValueError("Box plot requires a numerical y_column.")

            figure = px.box(
                df,
                x=x_column,
                y=y_column,
                title=title or f"{y_column} Distribution by {x_column}",
                template="plotly_white"
            )

        else:
            if not pd.api.types.is_numeric_dtype(df[x_column]):
                raise ValueError("Box plot requires a numerical column.")

            figure = px.box(
                df,
                y=x_column,
                title=title or f"Box Plot of {x_column}",
                template="plotly_white"
            )

    # 5. Scatter Plot
    elif chart_type == "scatter":

        if not y_column:
            raise ValueError("Scatter plot requires a y_column.")

        if not (
            pd.api.types.is_numeric_dtype(df[x_column])
            and pd.api.types.is_numeric_dtype(df[y_column])
        ):
            raise ValueError("Scatter plot requires two numerical columns.")

        figure = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=title or f"{y_column} vs {x_column}",
            template="plotly_white"
        )

    # 6. Correlation Heatmap
    elif chart_type == "heatmap":

        numerical_df = df.select_dtypes(include="number")

        if numerical_df.shape[1] < 2:
            raise ValueError(
                "At least two numerical columns are required for a heatmap."
            )

        correlation_matrix = numerical_df.corr()

        figure = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=title or "Correlation Heatmap",
            template="plotly_white"
        )

    # 7. Pie Chart
    elif chart_type == "pie":

        if y_column:
            if not pd.api.types.is_numeric_dtype(df[y_column]):
                raise ValueError("Pie chart requires a numerical y_column.")

            grouped = (
                df.groupby(x_column, dropna=False)[y_column]
                .agg(aggregation)
                .reset_index()
                .sort_values(y_column, ascending=False)
                .head(10)
            )

            figure = px.pie(
                grouped,
                names=x_column,
                values=y_column,
                title=title or f"{y_column} Distribution by {x_column}"
            )

        else:
            counts = (
                df[x_column]
                .value_counts(dropna=False)
                .head(10)
                .reset_index()
            )

            counts.columns = [x_column, "count"]

            figure = px.pie(
                counts,
                names=x_column,
                values="count",
                title=title or f"Distribution of {x_column}"
            )

    figure.update_layout(
        title_x=0.5,
        margin=dict(l=30, r=30, t=60, b=30)
    )

    return figure


if __name__ == "__main__":

    df = pd.read_csv("evaluation/datasets/ecommerce_sales.csv")

    # Test a bar chart
    chart = create_chart(
        df,
        chart_type="bar",
        x_column="category",
        y_column="sales",
        aggregation="sum"
    )

    chart.show()
