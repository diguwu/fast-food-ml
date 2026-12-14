#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


QUESTIONS = [
    "Which restaurant has the highest number of food items in the dataset?",
    "Which food items have the highest number of calories? Find the top 10 items.",
    "What is the average calorie count of food items for each restaurant?",
    "Which restaurant offers food items with the highest average protein content?",
    "Which restaurant has the highest average total fat, and which has the lowest?",
    "Which food items contain the highest amount of sugar, and how many calories do they contain?",
    "How does salad versus other affect average calories, fat, carbohydrates, and protein?",
    "Which restaurant offers the best combination of low calories and high protein?",
    "Identify the 10 least healthy items using a Health Risk Score.",
    "Which restaurant has the healthiest overall menu using calories, fat, sugar, sodium, fiber, protein, and vitamins?",
]

NUTRIENTS = [
    "calories", "cal_fat", "total_fat", "sat_fat", "trans_fat", "cholesterol",
    "sodium", "total_carb", "fiber", "sugar", "protein", "vit_a", "vit_c", "calcium",
]


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base / "fastfood.csv", help="Input CSV path")
    parser.add_argument("--output", type=Path, default=base / "charts", help="PNG output directory")
    return parser.parse_args()


def clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    source_rows = len(df)
    df.columns = [str(column).strip().lower() for column in df.columns]
    required = {"restaurant", "item", "salad", *NUTRIENTS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Fast Food CSV is missing required columns: {', '.join(sorted(missing))}")
    for column in ("restaurant", "item", "salad"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    for column in NUTRIENTS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[(df["restaurant"] != "") & (df["item"] != "")].copy()
    df = df.dropna(subset=["calories", "total_fat", "protein", "sodium", "sugar"])
    missing_nutrient_values = {}
    for column in NUTRIENTS:
        if column in df:
            df[column] = df[column].clip(lower=0)
            missing_nutrient_values[column] = int(df[column].isna().sum())
            if df[column].isna().any():
                df[column] = df[column].fillna(df[column].median())
    if df.empty:
        raise ValueError("No usable Fast Food rows remain after cleaning.")
    df.attrs["nutrient_imputations"] = {key: value for key, value in missing_nutrient_values.items() if value}
    df.attrs["source_rows"] = source_rows
    return df


def minmax(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    low, high = values.min(), values.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.0, index=series.index)
    scaled = (values - low) / (high - low)
    return scaled if higher_is_better else 1 - scaled


def print_table(title: str, table: pd.DataFrame, max_rows: int = 30) -> None:
    print(f"\n{title}")
    if table.empty:
        print("  No qualifying data.")
    else:
        print(table.head(max_rows).to_string(index=False))


def save_bar(
    data: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    destination: Path,
    *,
    label: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
    if data.empty:
        ax.text(0.5, 0.5, "No qualifying records in the supplied data", ha="center", va="center", fontsize=15)
        ax.set_axis_off()
    else:
        plot_data = data.head(20).copy()
        ax.barh(plot_data[category].astype(str)[::-1], plot_data[value][::-1], color="#2a6f97")
        ax.set_xlabel(label or value.replace("_", " ").title())
        ax.set_ylabel("")
        ax.set_title(title, fontsize=15, weight="bold")
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df = clean_data(args.data)
    print("FAST FOOD ANALYSIS")
    print(f"Usable food items: {len(df)} (dropped {df.attrs['source_rows'] - len(df)}) | restaurants: {df['restaurant'].nunique()} | observed salad categories: {', '.join(sorted(df['salad'].unique()))}")
    print("Cleaning: trimmed text, coerced nutrient columns to numeric, removed incomplete identity/core nutrition rows, clipped negative nutrient values to zero.")
    if df.attrs["nutrient_imputations"]:
        print(f"Optional nutrient blanks filled with each column's median: {df.attrs['nutrient_imputations']}")
    if set(df["salad"].str.casefold()) == {"other"}:
        print("Data limitation: all supplied salad values are Other; a Salad-vs-Other comparison is not estimable.")

    # Q1: restaurant menu size.
    q1 = df.groupby("restaurant", as_index=False).agg(food_items=("item", "size"))
    q1 = q1.sort_values(["food_items", "restaurant"], ascending=[False, True])
    print_table("Q1 — Food-item counts by restaurant", q1)
    save_bar(q1, "restaurant", "food_items", "Restaurants with the largest item counts", args.output / "q01_food_item_counts.png", label="Food items")

    # Q2: highest calorie items.
    q2 = df.sort_values(["calories", "item"], ascending=[False, True]).head(10)
    q2 = q2[["restaurant", "item", "calories"]]
    print_table("Q2 — Top 10 items by calories", q2)
    q2_plot = q2.copy()
    q2_plot["label"] = q2_plot["restaurant"] + " — " + q2_plot["item"]
    save_bar(q2_plot, "label", "calories", "Top 10 items by calories", args.output / "q02_highest_calories.png", label="Calories")

    # Q3: mean calories by restaurant.
    q3 = df.groupby("restaurant", as_index=False).agg(
        average_calories=("calories", "mean"), food_items=("item", "size")
    ).sort_values("average_calories", ascending=False)
    print_table("Q3 — Average calories by restaurant", q3)
    save_bar(q3, "restaurant", "average_calories", "Average calories per menu item", args.output / "q03_average_calories_by_restaurant.png", label="Average calories")

    # Q4: mean protein.
    q4 = df.groupby("restaurant", as_index=False).agg(
        average_protein=("protein", "mean"), food_items=("item", "size")
    ).sort_values("average_protein", ascending=False)
    print_table("Q4 — Average protein by restaurant", q4)
    save_bar(q4, "restaurant", "average_protein", "Average protein per menu item", args.output / "q04_average_protein_by_restaurant.png", label="Average protein")

    # Q5: both highest and lowest restaurants are displayed.
    q5 = df.groupby("restaurant", as_index=False).agg(average_total_fat=("total_fat", "mean"))
    q5 = q5.sort_values(["average_total_fat", "restaurant"], ascending=[False, True])
    print_table("Q5 — Average total fat by restaurant (highest first)", q5)
    save_bar(q5, "restaurant", "average_total_fat", "Average total fat by restaurant", args.output / "q05_average_total_fat_by_restaurant.png", label="Average total fat (g)")

    # Q6: top sugar values and their calorie counts.
    q6 = df.sort_values(["sugar", "item"], ascending=[False, True]).head(10).copy()
    print_table("Q6 — Top 10 sugar items and calories", q6[["restaurant", "item", "sugar", "calories"]])
    q6["label"] = q6["restaurant"] + " — " + q6["item"]
    fig, ax = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
    top = q6.sort_values("sugar")
    ax.barh(top["label"], top["sugar"], color="#2a6f97")
    ax.set_xlabel("Sugar (g)")
    ax.set_title("Top sugar items (calorie values printed at bar ends)", weight="bold")
    ax.grid(axis="x", alpha=0.25)
    for y, row in enumerate(top.itertuples()):
        ax.text(row.sugar, y, f"  {row.calories:g} kcal", va="center", fontsize=8)
    fig.savefig(args.output / "q06_highest_sugar_and_calories.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Q7: descriptive comparison; if only one category, make the limitation visible.
    q7 = df.groupby("salad", as_index=False).agg(
        items=("item", "size"), average_calories=("calories", "mean"), average_total_fat=("total_fat", "mean"),
        average_carbohydrates=("total_carb", "mean"), average_protein=("protein", "mean")
    )
    print_table("Q7 — Nutrient averages by salad field", q7)
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    if q7["salad"].nunique() < 2:
        ax.text(
            0.5, 0.56, "Only 'Other' is present in the source field",
            ha="center", va="center", fontsize=16, weight="bold", transform=ax.transAxes,
        )
        ax.text(
            0.5, 0.43, "Salad-versus-other differences cannot be computed",
            ha="center", va="center", fontsize=12, transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        metrics = ["average_calories", "average_total_fat", "average_carbohydrates", "average_protein"]
        q7.set_index("salad")[metrics].plot(kind="bar", ax=ax)
        ax.set_title("Average nutrients by salad classification", weight="bold")
        ax.set_ylabel("Average value in source units")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["Calories", "Total fat", "Carbohydrates", "Protein"])
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "q07_salad_vs_other.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Q8: score each item then average by restaurant for low calorie/high protein.
    q8_rows = df.copy()
    q8_rows["low_calorie_high_protein_score"] = 100 * (
        0.50 * minmax(q8_rows["calories"], False) + 0.50 * minmax(q8_rows["protein"])
    )
    q8 = q8_rows.groupby("restaurant", as_index=False).agg(
        score=("low_calorie_high_protein_score", "mean"), average_calories=("calories", "mean"),
        average_protein=("protein", "mean"), food_items=("item", "size")
    ).sort_values(["score", "restaurant"], ascending=[False, True])
    print("Q8 score (0–100): equal-weight inverse min-max calories and min-max protein, scored per item then averaged by restaurant.")
    print_table("Q8 — Restaurant balance of low calories and high protein", q8)
    save_bar(q8, "restaurant", "score", "Restaurant low-calorie/high-protein balance", args.output / "q08_low_calorie_high_protein.png", label="Balance score (0–100)")

    # Q9: weighted risk composite; higher values indicate higher relative risk in this dataset.
    q9 = df.copy()
    risk_parts = [
        ("calories", 0.25), ("total_fat", 0.20), ("sat_fat", 0.20),
        ("trans_fat", 0.15), ("cholesterol", 0.10), ("sodium", 0.10),
    ]
    q9["health_risk_score"] = 100 * sum(weight * minmax(q9[column]) for column, weight in risk_parts)
    q9 = q9.sort_values(["health_risk_score", "item"], ascending=[False, True]).head(10).copy()
    q9["label"] = q9["restaurant"] + " — " + q9["item"]
    print("Q9 Health Risk Score (0–100): 25% calories + 20% total fat + 20% saturated fat + 15% trans fat + 10% cholesterol + 10% sodium; each nutrient min-max normalized.")
    print_table("Q9 — 10 highest relative health-risk scores", q9[["restaurant", "item", "calories", "total_fat", "sat_fat", "trans_fat", "cholesterol", "sodium", "health_risk_score"]])
    save_bar(q9, "label", "health_risk_score", "10 highest relative Health Risk Scores", args.output / "q09_health_risk_score.png", label="Risk score (0–100)")

    # Q10: restaurant-average score across all requested nutrients.
    q10_rows = df.copy()
    health_weights = {
        "calories": (0.20, False), "total_fat": (0.15, False), "sugar": (0.15, False),
        "sodium": (0.15, False), "fiber": (0.10, True), "protein": (0.10, True),
        "vit_a": (0.05, True), "vit_c": (0.05, True), "calcium": (0.05, True),
    }
    q10_rows["healthiest_menu_score"] = 100 * sum(
        weight * minmax(q10_rows[column], higher_is_better)
        for column, (weight, higher_is_better) in health_weights.items()
    )
    q10 = q10_rows.groupby("restaurant", as_index=False).agg(
        healthiest_menu_score=("healthiest_menu_score", "mean"), items=("item", "size"),
        average_calories=("calories", "mean"), average_total_fat=("total_fat", "mean"),
        average_sugar=("sugar", "mean"), average_sodium=("sodium", "mean"),
        average_fiber=("fiber", "mean"), average_protein=("protein", "mean"),
        average_vit_a=("vit_a", "mean"), average_vit_c=("vit_c", "mean"), average_calcium=("calcium", "mean"),
    ).sort_values(["healthiest_menu_score", "restaurant"], ascending=[False, True])
    print("Q10 Healthiest Menu Score (0–100): within-dataset min-max per item, then restaurant mean; lower calories (20%), total fat (15%), sugar (15%), sodium (15%) and higher fiber (10%), protein (10%), vitamin A (5%), vitamin C (5%), calcium (5%).")
    print_table("Q10 — Overall restaurant nutrition rankings", q10)
    save_bar(q10, "restaurant", "healthiest_menu_score", "Healthiest overall menu by custom nutrition score", args.output / "q10_healthiest_restaurant.png", label="Healthiest menu score (0–100)")

    print(f"\nSaved 10 charts to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
