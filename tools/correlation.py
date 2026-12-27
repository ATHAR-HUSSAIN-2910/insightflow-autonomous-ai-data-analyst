
import pandas as pd


def analyse_correlations(df: pd.DataFrame) -> dict:

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return {
            "status": "insufficient_data",
            "message": "At least two numerical columns are required.",
            "pearson_correlation": {},
            "spearman_correlation": {},
            "strong_correlations": []
        }

    pearson_matrix = numerical_df.corr(method="pearson")
    spearman_matrix = numerical_df.corr(method="spearman")

    strong_correlations = []

    columns = numerical_df.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            col1 = columns[i]
            col2 = columns[j]

            pearson_value = pearson_matrix.loc[col1, col2]
            spearman_value = spearman_matrix.loc[col1, col2]

            if pd.notna(pearson_value) and abs(pearson_value) >= 0.7:

                if abs(pearson_value) >= 0.7:
                    strength = "strong"
                elif abs(pearson_value) >= 0.4:
                    strength = "moderate"
                else:
                    strength = "weak"

                direction = (
                    "positive" if pearson_value > 0 else "negative"
                )

                strong_correlations.append({
                    "column_1": col1,
                    "column_2": col2,
                    "pearson_correlation": round(float(pearson_value), 4),
                    "spearman_correlation": (
                        round(float(spearman_value), 4)
                        if pd.notna(spearman_value) else None
                    ),
                    "strength": strength,
                    "direction": direction
                })

    return {
        "status": "success",
        "pearson_correlation": pearson_matrix.round(4).to_dict(),
        "spearman_correlation": spearman_matrix.round(4).to_dict(),
        "strong_correlations": strong_correlations
    }
