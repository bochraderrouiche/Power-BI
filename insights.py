
import pandas as pd


def generate_business_insights(df):

    insights = []

    if df is None or df.empty:
        return ["No data available for analysis."]

    # 1. Best city by sales
    if {"City", "Sales"}.issubset(df.columns):
        city_sales = df.groupby("City")["Sales"].sum()
        best_city = city_sales.idxmax()
        best_city_sales = city_sales.max()

        insights.append(
            f"🏙️ Best city: {best_city} "
            f"with total sales of {best_city_sales:,.2f}."
        )

    # 2. Best product line
    if {"Product line", "Sales"}.issubset(df.columns):
        product_sales = df.groupby("Product line")["Sales"].sum()
        best_product = product_sales.idxmax()

        insights.append(
            f"🛍️ Top product line: {best_product}."
        )

    # 3. Most used payment method
    if "Payment" in df.columns:
        payment = df["Payment"].mode()

        if not payment.empty:
            insights.append(
                f"💳 Most used payment method: {payment.iloc[0]}."
            )

    # 4. Average customer rating
    if "Rating" in df.columns:
        avg_rating = pd.to_numeric(
            df["Rating"], errors="coerce"
        ).mean()

        if pd.notna(avg_rating):
            insights.append(
                f"⭐ Average customer rating: {avg_rating:.2f}/10."
            )

    # 5. Total sales
    if "Sales" in df.columns:
        total_sales = pd.to_numeric(
            df["Sales"], errors="coerce"
        ).sum()

        insights.append(
            f"💰 Total sales: {total_sales:,.2f}."
        )

    # 6. Best time period
    if {"Time", "Sales"}.issubset(df.columns):
        times = pd.to_datetime(
            df["Time"].astype(str),
            format="%I:%M %p",
            errors="coerce"
        )

        temp = df.copy()
        temp["Hour"] = times.dt.hour

        if temp["Hour"].notna().any():
            hourly_sales = temp.groupby("Hour")["Sales"].sum()
            best_hour = hourly_sales.idxmax()

            insights.append(
                f"🕒 Highest sales hour: {best_hour}:00."
            )

    return insights
