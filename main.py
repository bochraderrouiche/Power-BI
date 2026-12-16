
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PyBI Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. DESIGN
# =========================================================

BLUE = [
    "#123B63",
    "#1768AC",
    "#3B82B8",
    "#6BAED6",
    "#9ECAE1",
    "#C6DBEF"
]

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
    color: #183B56;
}

section[data-testid="stSidebar"] {
    background-color: #102A43;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3, h4 {
    color: #123B63 !important;
    font-weight: 700 !important;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #C9D9E8;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #365B7D !important;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #123B63 !important;
    font-weight: 700;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #1768AC;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #123B63;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SESSION STATE
# =========================================================

if "data" not in st.session_state:
    st.session_state.data = None

if "ml_output" not in st.session_state:
    st.session_state.ml_output = None

if "anomaly_output" not in st.session_state:
    st.session_state.anomaly_output = None


# =========================================================
# 4. DATA LOADING
# =========================================================

def load_data(file):

    try:
        extension = Path(file.name).suffix.lower()

        if extension == ".csv":

            try:
                data = pd.read_csv(file)

            except UnicodeDecodeError:
                file.seek(0)
                data = pd.read_csv(file, encoding="latin1")

        elif extension in [".xlsx", ".xls"]:

            data = pd.read_excel(file)

        else:

            st.error("Unsupported file format.")
            return None

        data.columns = [
            str(column).strip()
            for column in data.columns
        ]

        return data

    except Exception as error:

        st.error(f"Data loading error: {error}")
        return None


def load_default_dataset():

    file_path = Path("data/SuperMarket Analysis.csv")

    if file_path.exists():

        try:

            data = pd.read_csv(file_path)

            data.columns = [
                str(column).strip()
                for column in data.columns
            ]

            return data

        except Exception as error:

            st.error(
                f"Default dataset error: {error}"
            )

    return pd.DataFrame()


if st.session_state.data is None:

    st.session_state.data = load_default_dataset()

df = st.session_state.data.copy()


# =========================================================
# 5. GENERAL FUNCTIONS
# =========================================================

def format_number(value):

    try:
        return f"{float(value):,.2f}"

    except (ValueError, TypeError):
        return str(value)


def create_excel(data, profile=None, quality=None):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        data.to_excel(
            writer,
            index=False,
            sheet_name="Dataset"
        )

        data.describe(
            include="all"
        ).to_excel(
            writer,
            sheet_name="Statistics"
        )

        if profile is not None:

            profile.to_excel(
                writer,
                sheet_name="ML Profiles"
            )

        if quality is not None:

            quality.to_excel(
                writer,
                index=False,
                sheet_name="Data Quality"
            )

    output.seek(0)

    return output


def numeric_columns(data):

    return list(
        data.select_dtypes(include=np.number).columns
    )


def make_quality_report(data):

    report = pd.DataFrame({

        "Column": data.columns,

        "Data Type": data.dtypes.astype(str).values,

        "Missing Values": data.isna().sum().values,

        "Missing Percentage": (
            data.isna().mean().values * 100
        ).round(2),

        "Unique Values": data.nunique().values

    })

    return report


def business_insights(data):

    insights = []

    if data.empty:
        return ["No data available."]

    if {"City", "Sales"}.issubset(data.columns):

        city_sales = data.groupby("City")["Sales"].sum()

        if not city_sales.empty:

            insights.append(
                f"Best city by sales: {city_sales.idxmax()} "
                f"({city_sales.max():,.2f})."
            )

    if {"Product line", "Sales"}.issubset(data.columns):

        product_sales = (
            data.groupby("Product line")["Sales"].sum()
        )

        if not product_sales.empty:

            insights.append(
                f"Top product line: {product_sales.idxmax()}."
            )

    if "Payment" in data.columns:

        payment = data["Payment"].mode()

        if not payment.empty:

            insights.append(
                f"Most used payment method: {payment.iloc[0]}."
            )

    if "Rating" in data.columns:

        rating = pd.to_numeric(
            data["Rating"],
            errors="coerce"
        ).mean()

        if pd.notna(rating):

            insights.append(
                f"Average customer rating: {rating:.2f}/10."
            )

    if "Sales" in data.columns:

        sales = pd.to_numeric(
            data["Sales"],
            errors="coerce"
        ).sum()

        insights.append(
            f"Total sales: {sales:,.2f}."
        )

    if {"Time", "Sales"}.issubset(data.columns):

        temp = data.copy()

        temp["Hour"] = pd.to_datetime(
            temp["Time"].astype(str),
            format="%I:%M %p",
            errors="coerce"
        ).dt.hour

        temp = temp.dropna(subset=["Hour"])

        if not temp.empty:

            hourly = temp.groupby("Hour")["Sales"].sum()

            insights.append(
                f"Highest sales hour: {hourly.idxmax()}:00."
            )

    return insights


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("📊 PyBI Studio")

st.sidebar.caption(
    "Business Intelligence Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Upload",
        "Data Quality",
        "Visualization",
        "Machine Learning",
        "Export & Reports"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "PyBI Studio | Data Analytics"
)


# =========================================================
# 7. MAIN HEADER
# =========================================================

st.title("📊 PyBI Studio")

st.write(
    "Business Intelligence Dashboard for supermarket "
    "data analysis, visualization and machine learning."
)

st.markdown("---")


# =========================================================
# 8. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("📈 Business Dashboard")

    if df.empty:

        st.warning(
            "No dataset found. Please upload a dataset."
        )

    else:

        total_sales = (
            pd.to_numeric(
                df["Sales"],
                errors="coerce"
            ).sum()
            if "Sales" in df.columns else 0
        )

        total_invoices = (
            df["Invoice ID"].nunique()
            if "Invoice ID" in df.columns
            else len(df)
        )

        total_quantity = (
            pd.to_numeric(
                df["Quantity"],
                errors="coerce"
            ).sum()
            if "Quantity" in df.columns else 0
        )

        average_rating = (
            pd.to_numeric(
                df["Rating"],
                errors="coerce"
            ).mean()
            if "Rating" in df.columns else np.nan
        )

        gross_income = (
            pd.to_numeric(
                df["gross income"],
                errors="coerce"
            ).sum()
            if "gross income" in df.columns else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Sales",
            format_number(total_sales)
        )

        c2.metric(
            "Total Invoices",
            f"{total_invoices:,}"
        )

        c3.metric(
            "Total Quantity",
            f"{total_quantity:,.0f}"
        )

        c4.metric(
            "Average Rating",
            f"{average_rating:.2f}"
            if pd.notna(average_rating) else "N/A"
        )

        c5, c6 = st.columns(2)

        c5.metric(
            "Gross Income",
            format_number(gross_income)
        )

        c6.metric(
            "Dataset Rows",
            f"{len(df):,}"
        )

        st.markdown("---")

        left, right = st.columns(2)

        if {"City", "Sales"}.issubset(df.columns):

            with left:

                st.subheader("Sales by City")

                city_sales = (
                    df.groupby("City")["Sales"]
                    .sum()
                    .reset_index()
                )

                fig = px.bar(
                    city_sales,
                    x="City",
                    y="Sales",
                    color="City",
                    color_discrete_sequence=BLUE
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        if {"Product line", "Sales"}.issubset(df.columns):

            with right:

                st.subheader("Sales by Product Line")

                product_sales = (
                    df.groupby("Product line")["Sales"]
                    .sum()
                    .reset_index()
                )

                fig = px.pie(
                    product_sales,
                    names="Product line",
                    values="Sales",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        st.markdown("---")

        st.subheader("Recent Transactions")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.markdown("---")

        st.subheader("🧠 Business Insights")

        for insight in business_insights(df):

            st.info(insight)


# =========================================================
# 9. DATA UPLOAD
# =========================================================

elif page == "Data Upload":

    st.header("📂 Data Upload")

    st.write(
        "Upload your own CSV or Excel dataset."
    )

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        new_data = load_data(uploaded_file)

        if new_data is not None:

            st.session_state.data = new_data

            st.session_state.ml_output = None
            st.session_state.anomaly_output = None

            df = new_data.copy()

            st.success(
                "Dataset uploaded successfully!"
            )

    if not df.empty:

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{len(df.columns):,}")
        c3.metric(
            "Missing Values",
            f"{df.isna().sum().sum():,}"
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

        st.subheader("Column Information")

        st.dataframe(
            make_quality_report(df),
            use_container_width=True
        )


# =========================================================
# 10. DATA QUALITY
# =========================================================

elif page == "Data Quality":

    st.header("🧹 Data Quality & Data Cleaning")

    if df.empty:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        # ---------------------------------------------
        # A. GENERAL QUALITY INDICATORS
        # ---------------------------------------------

        st.subheader("A. Data Quality Overview")

        missing_total = int(
            df.isna().sum().sum()
        )

        duplicate_total = int(
            df.duplicated().sum()
        )

        total_cells = (
            df.shape[0] * df.shape[1]
        )

        missing_percentage = (
            missing_total / total_cells * 100
            if total_cells else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Rows",
            f"{len(df):,}"
        )

        c2.metric(
            "Total Columns",
            f"{len(df.columns):,}"
        )

        c3.metric(
            "Missing Values",
            f"{missing_total:,}"
        )

        c4.metric(
            "Duplicate Rows",
            f"{duplicate_total:,}"
        )

        st.metric(
            "Missing Data Percentage",
            f"{missing_percentage:.2f}%"
        )

        st.markdown("---")

        # ---------------------------------------------
        # B. MISSING VALUES ANALYSIS
        # ---------------------------------------------

        st.subheader("B. Missing Values Analysis")

        missing_report = pd.DataFrame({

            "Column": df.columns,

            "Missing Values": df.isna().sum().values,

            "Missing Percentage": (
                df.isna().mean().values * 100
            ).round(2)

        })

        st.dataframe(
            missing_report,
            use_container_width=True
        )

        missing_chart = missing_report[
            missing_report["Missing Values"] > 0
        ]

        if not missing_chart.empty:

            fig = px.bar(
                missing_chart,
                x="Column",
                y="Missing Values",
                color="Missing Values",
                color_continuous_scale="Blues",
                title="Missing Values by Column"
            )

            fig.update_layout(
                xaxis_tickangle=-45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.success(
                "Excellent! No missing values were found."
            )

        st.markdown("---")

        # ---------------------------------------------
        # C. DUPLICATE ANALYSIS
        # ---------------------------------------------

        st.subheader("C. Duplicate Records")

        duplicate_rows = df[
            df.duplicated(keep=False)
        ]

        if not duplicate_rows.empty:

            st.warning(
                f"{duplicate_total} duplicated rows detected."
            )

            st.dataframe(
                duplicate_rows.head(50),
                use_container_width=True
            )

        else:

            st.success(
                "No duplicated rows detected."
            )

        st.markdown("---")

        # ---------------------------------------------
        # D. DATA TYPES
        # ---------------------------------------------

        st.subheader("D. Data Types Inspection")

        type_report = pd.DataFrame({

            "Column": df.columns,

            "Data Type": df.dtypes.astype(str).values,

            "Unique Values": df.nunique().values,

            "Example": [
                str(df[col].dropna().iloc[0])
                if df[col].notna().any()
                else "No value"
                for col in df.columns
            ]

        })

        st.dataframe(
            type_report,
            use_container_width=True
        )

        # ---------------------------------------------
        # E. NUMERICAL STATISTICS
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("E. Numerical Statistics")

        nums = numeric_columns(df)

        if nums:

            st.dataframe(
                df[nums].describe().T,
                use_container_width=True
            )

        else:

            st.info(
                "No numeric columns available."
            )

        # ---------------------------------------------
        # F. OUTLIER DETECTION
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("F. Outlier Detection using IQR")

        if nums:

            selected_outlier_column = st.selectbox(
                "Select a numerical column",
                nums
            )

            values = pd.to_numeric(
                df[selected_outlier_column],
                errors="coerce"
            ).dropna()

            if not values.empty:

                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)

                iqr = q3 - q1

                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outliers = values[
                    (values < lower_bound)
                    | (values > upper_bound)
                ]

                a, b, c = st.columns(3)

                a.metric(
                    "Lower Bound",
                    format_number(lower_bound)
                )

                b.metric(
                    "Upper Bound",
                    format_number(upper_bound)
                )

                c.metric(
                    "Outliers Detected",
                    f"{len(outliers):,}"
                )

                fig = px.box(
                    df,
                    y=selected_outlier_column,
                    title=f"Boxplot: {selected_outlier_column}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:

            st.info(
                "No numerical columns available for outlier detection."
            )

        # ---------------------------------------------
        # G. DATA CLEANING
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("G. Data Cleaning Tools")

        st.warning(
            "Cleaning operations modify the current dataset. "
            "Keep an original copy before applying changes."
        )

        clean_col1, clean_col2 = st.columns(2)

        with clean_col1:

            if st.button(
                "Remove Duplicate Rows",
                key="remove_duplicates"
            ):

                cleaned = df.drop_duplicates().copy()

                st.session_state.data = cleaned

                st.session_state.ml_output = None
                st.session_state.anomaly_output = None

                st.success(
                    f"Removed {len(df) - len(cleaned)} duplicate rows."
                )

                st.rerun()

        with clean_col2:

            if st.button(
                "Remove Rows with Missing Values",
                key="remove_missing"
            ):

                cleaned = df.dropna().copy()

                st.session_state.data = cleaned

                st.session_state.ml_output = None
                st.session_state.anomaly_output = None

                st.success(
                    f"Removed {len(df) - len(cleaned)} rows."
                )

                st.rerun()

        st.markdown("---")

        st.subheader("Fill Missing Numerical Values")

        numeric_missing = [
            col for col in nums
            if df[col].isna().any()
        ]

        if numeric_missing:

            selected_fill_column = st.selectbox(
                "Column to fill",
                numeric_missing
            )

            fill_method = st.selectbox(
                "Filling method",
                ["Median", "Mean", "Zero"]
            )

            if st.button(
                "Apply Missing Value Treatment"
            ):

                cleaned = df.copy()

                if fill_method == "Median":

                    fill_value = cleaned[
                        selected_fill_column
                    ].median()

                elif fill_method == "Mean":

                    fill_value = cleaned[
                        selected_fill_column
                    ].mean()

                else:

                    fill_value = 0

                cleaned[selected_fill_column] = (
                    cleaned[selected_fill_column].fillna(
                        fill_value
                    )
                )

                st.session_state.data = cleaned

                st.session_state.ml_output = None

                st.success(
                    f"Missing values filled using {fill_method}."
                )

                st.rerun()

        else:

            st.info(
                "No missing numerical values to fill."
            )

        # ---------------------------------------------
        # H. DOWNLOAD QUALITY REPORT
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("H. Download Quality Report")

        quality_report = make_quality_report(df)

        st.download_button(
            "Download Data Quality Report",
            data=quality_report.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="PyBI_Data_Quality_Report.csv",
            mime="text/csv"
        )


# =========================================================
# 11. VISUALIZATION
# =========================================================

elif page == "Visualization":

    st.header("📊 Advanced Data Visualization")

    if df.empty:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        # ---------------------------------------------
        # A. FILTERS
        # ---------------------------------------------

        st.subheader("A. Interactive Filters")

        filtered = df.copy()

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            if "City" in filtered.columns:

                cities = sorted(
                    filtered["City"].dropna().unique().tolist()
                )

                selected_cities = st.multiselect(
                    "Select City",
                    cities,
                    default=cities
                )

                filtered = filtered[
                    filtered["City"].isin(selected_cities)
                ]

            if "Product line" in filtered.columns:

                products = sorted(
                    filtered["Product line"].dropna().unique().tolist()
                )

                selected_products = st.multiselect(
                    "Select Product Line",
                    products,
                    default=products
                )

                filtered = filtered[
                    filtered["Product line"].isin(selected_products)
                ]

        with filter_col2:

            if "Payment" in filtered.columns:

                payments = sorted(
                    filtered["Payment"].dropna().unique().tolist()
                )

                selected_payments = st.multiselect(
                    "Select Payment Method",
                    payments,
                    default=payments
                )

                filtered = filtered[
                    filtered["Payment"].isin(selected_payments)
                ]

            if "Gender" in filtered.columns:

                genders = sorted(
                    filtered["Gender"].dropna().unique().tolist()
                )

                selected_genders = st.multiselect(
                    "Select Gender",
                    genders,
                    default=genders
                )

                filtered = filtered[
                    filtered["Gender"].isin(selected_genders)
                ]

        # DATE FILTER

        if "Date" in filtered.columns:

            date_data = pd.to_datetime(
                filtered["Date"],
                errors="coerce"
            )

            valid_dates = date_data.dropna()

            if not valid_dates.empty:

                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()

                selected_range = st.date_input(
                    "Select Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date
                )

                if (
                    isinstance(selected_range, tuple)
                    and len(selected_range) == 2
                ):

                    start_date, end_date = selected_range

                    filtered = filtered[
                        (
                            date_data.dt.date >= start_date
                        )
                        &
                        (
                            date_data.dt.date <= end_date
                        )
                    ]

        st.markdown("---")

        if filtered.empty:

            st.warning(
                "No records match the selected filters."
            )

        else:

            st.success(
                f"{len(filtered):,} transactions selected."
            )

            # -----------------------------------------
            # B. FILTERED KPIs
            # -----------------------------------------

            st.subheader("B. Filtered Performance Indicators")

            sales_value = (
                pd.to_numeric(
                    filtered["Sales"],
                    errors="coerce"
                ).sum()
                if "Sales" in filtered.columns else 0
            )

            income_value = (
                pd.to_numeric(
                    filtered["gross income"],
                    errors="coerce"
                ).sum()
                if "gross income" in filtered.columns else 0
            )

            quantity_value = (
                pd.to_numeric(
                    filtered["Quantity"],
                    errors="coerce"
                ).sum()
                if "Quantity" in filtered.columns else 0
            )

            avg_rating = (
                pd.to_numeric(
                    filtered["Rating"],
                    errors="coerce"
                ).mean()
                if "Rating" in filtered.columns else np.nan
            )

            a, b, c, d = st.columns(4)

            a.metric(
                "Sales",
                format_number(sales_value)
            )

            b.metric(
                "Gross Income",
                format_number(income_value)
            )

            c.metric(
                "Quantity",
                f"{quantity_value:,.0f}"
            )

            d.metric(
                "Average Rating",
                f"{avg_rating:.2f}"
                if pd.notna(avg_rating) else "N/A"
            )

            st.markdown("---")

            # -----------------------------------------
            # C. SALES ANALYSIS
            # -----------------------------------------

            st.subheader("C. Sales Analysis")

            if {"Product line", "Sales"}.issubset(filtered.columns):

                product_sales = (
                    filtered.groupby("Product line")["Sales"]
                    .sum()
                    .reset_index()
                )

                fig = px.bar(
                    product_sales,
                    x="Product line",
                    y="Sales",
                    color="Product line",
                    color_discrete_sequence=BLUE,
                    title="Sales by Product Line"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            col1, col2 = st.columns(2)

            if {"City", "Sales"}.issubset(filtered.columns):

                with col1:

                    city_sales = (
                        filtered.groupby("City")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        city_sales,
                        x="City",
                        y="Sales",
                        color="City",
                        title="Sales by City"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            if {"Gender", "Sales"}.issubset(filtered.columns):

                with col2:

                    gender_sales = (
                        filtered.groupby("Gender")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.pie(
                        gender_sales,
                        names="Gender",
                        values="Sales",
                        hole=0.4,
                        title="Sales by Gender"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # -----------------------------------------
            # D. PAYMENT ANALYSIS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("D. Payment Analysis")

            col1, col2 = st.columns(2)

            if "Payment" in filtered.columns:

                with col1:

                    payment_counts = (
                        filtered["Payment"]
                        .value_counts()
                        .reset_index()
                    )

                    payment_counts.columns = [
                        "Payment",
                        "Transactions"
                    ]

                    fig = px.pie(
                        payment_counts,
                        names="Payment",
                        values="Transactions",
                        title="Payment Method Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            if {"Payment", "Sales"}.issubset(filtered.columns):

                with col2:

                    payment_sales = (
                        filtered.groupby("Payment")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        payment_sales,
                        x="Payment",
                        y="Sales",
                        color="Payment",
                        title="Sales by Payment Method"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # -----------------------------------------
            # E. TIME SERIES ANALYSIS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("E. Time Series Analysis")

            if {"Date", "Sales"}.issubset(filtered.columns):

                trend = filtered.copy()

                trend["Date"] = pd.to_datetime(
                    trend["Date"],
                    errors="coerce"
                )

                trend = trend.dropna(
                    subset=["Date"]
                )

                if not trend.empty:

                    daily_sales = (
                        trend.groupby("Date")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.line(
                        daily_sales,
                        x="Date",
                        y="Sales",
                        markers=True,
                        title="Daily Sales Trend"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    monthly_data = trend.copy()

                    monthly_data["Month"] = (
                        monthly_data["Date"].dt.to_period("M").astype(str)
                    )

                    monthly_sales = (
                        monthly_data.groupby("Month")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        monthly_sales,
                        x="Month",
                        y="Sales",
                        title="Monthly Sales"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # -----------------------------------------
            # F. QUANTITY AND INCOME
            # -----------------------------------------

            st.markdown("---")

            st.subheader("F. Quantity and Income Analysis")

            col1, col2 = st.columns(2)

            if {"Product line", "Quantity"}.issubset(filtered.columns):

                with col1:

                    quantity_data = (
                        filtered.groupby("Product line")["Quantity"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        quantity_data,
                        x="Product line",
                        y="Quantity",
                        color="Product line",
                        title="Quantity by Product Line"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            if {"City", "gross income"}.issubset(filtered.columns):

                with col2:

                    income_data = (
                        filtered.groupby("City")["gross income"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        income_data,
                        x="City",
                        y="gross income",
                        color="City",
                        title="Gross Income by City"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # -----------------------------------------
            # G. CUSTOMER RATINGS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("G. Customer Ratings Analysis")

            if "Rating" in filtered.columns:

                ratings = pd.to_numeric(
                    filtered["Rating"],
                    errors="coerce"
                ).dropna()

                if not ratings.empty:

                    col1, col2 = st.columns(2)

                    with col1:

                        fig = px.histogram(
                            x=ratings,
                            nbins=10,
                            title="Rating Distribution",
                            labels={
                                "x": "Rating",
                                "y": "Number of Transactions"
                            }
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    with col2:

                        if "Product line" in filtered.columns:

                            rating_product = (
                                filtered.groupby("Product line")["Rating"]
                                .mean()
                                .reset_index()
                            )

                            fig = px.bar(
                                rating_product,
                                x="Product line",
                                y="Rating",
                                title="Average Rating by Product Line"
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

            # -----------------------------------------
            # H. HOURLY ANALYSIS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("H. Hourly Sales Analysis")

            if {"Time", "Sales"}.issubset(filtered.columns):

                hourly_data = filtered.copy()

                hourly_data["Hour"] = pd.to_datetime(
                    hourly_data["Time"].astype(str),
                    format="%I:%M %p",
                    errors="coerce"
                ).dt.hour

                hourly_data = hourly_data.dropna(
                    subset=["Hour"]
                )

                if not hourly_data.empty:

                    hourly_sales = (
                        hourly_data.groupby("Hour")["Sales"]
                        .sum()
                        .reset_index()
                    )

                    fig = px.bar(
                        hourly_sales,
                        x="Hour",
                        y="Sales",
                        title="Sales by Hour"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            # -----------------------------------------
            # I. CORRELATION ANALYSIS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("I. Correlation Analysis")

            numeric_data = filtered.select_dtypes(
                include=np.number
            )

            if numeric_data.shape[1] >= 2:

                correlation = numeric_data.corr()

                fig = px.imshow(
                    correlation,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Numerical Features Correlation"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Correlation measures statistical association. "
                    "It does not prove causation."
                )

            else:

                st.info(
                    "At least two numerical columns are required."
                )

            # -----------------------------------------
            # J. TOP PRODUCTS
            # -----------------------------------------

            st.markdown("---")

            st.subheader("J. Top 5 Product Lines")

            if {"Product line", "Sales"}.issubset(filtered.columns):

                top_products = (
                    filtered.groupby("Product line")["Sales"]
                    .sum()
                    .nlargest(5)
                    .reset_index()
                )

                fig = px.bar(
                    top_products,
                    x="Sales",
                    y="Product line",
                    orientation="h",
                    color="Sales",
                    color_continuous_scale="Blues"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # -----------------------------------------
            # K. DOWNLOAD FILTERED DATA
            # -----------------------------------------

            st.markdown("---")

            st.subheader("K. Export Filtered Data")

            st.download_button(
                "Download Filtered Dataset",
                data=filtered.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="PyBI_Filtered_Data.csv",
                mime="text/csv"
            )


# =========================================================
# 12. MACHINE LEARNING STUDIO
# =========================================================

elif page == "Machine Learning":

    st.header("🤖 Machine Learning Studio")

    st.write(
        "Transaction segmentation, model evaluation, "
        "PCA visualization and anomaly detection."
    )

    if df.empty:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        # ---------------------------------------------
        # A. FEATURE SELECTION
        # ---------------------------------------------

        st.subheader("A. Data Preparation")

        available_features = numeric_columns(df)

        preferred_features = [
            "Unit price",
            "Quantity",
            "Sales",
            "gross income",
            "Rating"
        ]

        default_features = [
            col for col in preferred_features
            if col in available_features
        ]

        if len(available_features) < 2:

            st.error(
                "At least two numerical features are required."
            )

        else:

            selected_features = st.multiselect(
                "Select features for Machine Learning",
                available_features,
                default=default_features
            )

            if len(selected_features) < 2:

                st.warning(
                    "Select at least two numerical features."
                )

            else:

                ml_data = df[selected_features].copy()

                ml_data = ml_data.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                # Remove columns that are entirely empty

                usable_features = [
                    col for col in selected_features
                    if ml_data[col].notna().any()
                ]

                ml_data = ml_data[usable_features]

                if len(usable_features) < 2:

                    st.error(
                        "At least two features must contain valid values."
                    )

                else:

                    imputer = SimpleImputer(
                        strategy="median"
                    )

                    prepared_data = imputer.fit_transform(
                        ml_data
                    )

                    scaler = StandardScaler()

                    scaled_data = scaler.fit_transform(
                        prepared_data
                    )

                    clean_data = pd.DataFrame(
                        prepared_data,
                        columns=usable_features,
                        index=ml_data.index
                    )

                    st.success(
                        f"Prepared {len(clean_data)} rows "
                        f"and {len(usable_features)} features."
                    )

                    st.caption(
                        "Missing values are replaced by the median. "
                        "Features are standardized before clustering."
                    )

                    st.markdown("---")

                    # ---------------------------------
                    # B. MODEL SELECTION
                    # ---------------------------------

                    st.subheader("B. Clustering Algorithms")

                    algorithm = st.selectbox(
                        "Choose an algorithm",
                        [
                            "K-Means",
                            "Hierarchical Clustering",
                            "DBSCAN"
                        ]
                    )

                    labels = None

                    max_k = min(
                        8,
                        len(clean_data) - 1
                    )

                    if len(clean_data) < 3:

                        st.error(
                            "At least three valid rows are required."
                        )

                    else:

                        # =============================
                        # K-MEANS
                        # =============================

                        if algorithm == "K-Means":

                            k_value = st.slider(
                                "Number of clusters (K)",
                                min_value=2,
                                max_value=max_k,
                                value=min(3, max_k)
                            )

                            # ELBOW METHOD

                            st.subheader("C. Elbow Method")

                            elbow_rows = []

                            k_range = range(
                                2,
                                max_k + 1
                            )

                            for k in k_range:

                                temporary_model = KMeans(
                                    n_clusters=k,
                                    random_state=42,
                                    n_init=10
                                )

                                temporary_model.fit(
                                    scaled_data
                                )

                                elbow_rows.append({

                                    "K": k,

                                    "Inertia": temporary_model.inertia_

                                })

                            elbow_df = pd.DataFrame(
                                elbow_rows
                            )

                            fig = px.line(
                                elbow_df,
                                x="K",
                                y="Inertia",
                                markers=True,
                                title="Elbow Method"
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                            st.info(
                                "The elbow point is where the decrease "
                                "in inertia starts to slow down."
                            )

                            # SILHOUETTE COMPARISON

                            st.subheader(
                                "D. Silhouette Score Comparison"
                            )

                            silhouette_rows = []

                            for k in k_range:

                                temporary_model = KMeans(
                                    n_clusters=k,
                                    random_state=42,
                                    n_init=10
                                )

                                temporary_labels = (
                                    temporary_model.fit_predict(
                                        scaled_data
                                    )
                                )

                                score = silhouette_score(
                                    scaled_data,
                                    temporary_labels
                                )

                                silhouette_rows.append({

                                    "K": k,

                                    "Silhouette Score": score

                                })

                            silhouette_df = pd.DataFrame(
                                silhouette_rows
                            )

                            fig = px.bar(
                                silhouette_df,
                                x="K",
                                y="Silhouette Score",
                                color="Silhouette Score",
                                color_continuous_scale="Blues",
                                title="Silhouette Score by K"
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                            best_k = int(
                                silhouette_df.loc[
                                    silhouette_df[
                                        "Silhouette Score"
                                    ].idxmax(),
                                    "K"
                                ]
                            )

                            st.info(
                                f"Best K according to Silhouette Score: {best_k}"
                            )

                            if st.button(
                                "Run K-Means",
                                key="run_kmeans"
                            ):

                                model = KMeans(
                                    n_clusters=k_value,
                                    random_state=42,
                                    n_init=10
                                )

                                labels = model.fit_predict(
                                    scaled_data
                                )

                                st.session_state.ml_output = {
                                    "labels": labels,
                                    "features": usable_features,
                                    "algorithm": algorithm,
                                    "k": k_value
                                }

                                st.success(
                                    "K-Means completed successfully!"
                                )

                        # =============================
                        # HIERARCHICAL
                        # =============================

                        elif algorithm == "Hierarchical Clustering":

                            k_value = st.slider(
                                "Number of clusters",
                                min_value=2,
                                max_value=max_k,
                                value=min(3, max_k),
                                key="hierarchical_k"
                            )

                            if st.button(
                                "Run Hierarchical Clustering",
                                key="run_hierarchical"
                            ):

                                model = AgglomerativeClustering(
                                    n_clusters=k_value,
                                    linkage="ward"
                                )

                                labels = model.fit_predict(
                                    scaled_data
                                )

                                st.session_state.ml_output = {
                                    "labels": labels,
                                    "features": usable_features,
                                    "algorithm": algorithm,
                                    "k": k_value
                                }

                                st.success(
                                    "Hierarchical Clustering completed!"
                                )

                        # =============================
                        # DBSCAN
                        # =============================

                        elif algorithm == "DBSCAN":

                            eps_value = st.slider(
                                "Epsilon",
                                min_value=0.1,
                                max_value=3.0,
                                value=0.7,
                                step=0.1
                            )

                            min_samples = st.slider(
                                "Minimum Samples",
                                min_value=2,
                                max_value=20,
                                value=5
                            )

                            if st.button(
                                "Run DBSCAN",
                                key="run_dbscan"
                            ):

                                model = DBSCAN(
                                    eps=eps_value,
                                    min_samples=min_samples
                                )

                                labels = model.fit_predict(
                                    scaled_data
                                )

                                st.session_state.ml_output = {
                                    "labels": labels,
                                    "features": usable_features,
                                    "algorithm": algorithm,
                                    "k": None
                                }

                                st.success(
                                    "DBSCAN completed successfully!"
                                )

                    # ---------------------------------
                    # E. DISPLAY CLUSTER RESULTS
                    # ---------------------------------

                    output = st.session_state.ml_output

                    if (
                        output is not None
                        and output["features"] == usable_features
                        and output["algorithm"] == algorithm
                    ):

                        current_labels = np.asarray(
                            output["labels"]
                        )

                        result = clean_data.copy()

                        result["Cluster"] = (
                            current_labels.astype(str)
                        )

                        st.markdown("---")

                        st.subheader("E. Model Evaluation")

                        noise_mask = current_labels == -1

                        valid_mask = ~noise_mask

                        evaluation_data = scaled_data[
                            valid_mask
                        ]

                        evaluation_labels = current_labels[
                            valid_mask
                        ]

                        unique_clusters = np.unique(
                            evaluation_labels
                        )

                        cluster_count = len(unique_clusters)

                        noise_count = int(
                            noise_mask.sum()
                        )

                        a, b, c = st.columns(3)

                        a.metric(
                            "Clusters Found",
                            cluster_count
                        )

                        b.metric(
                            "Transactions Analyzed",
                            len(result)
                        )

                        c.metric(
                            "Noise / Outliers",
                            noise_count
                        )

                        if (
                            cluster_count >= 2
                            and cluster_count < len(evaluation_labels)
                        ):

                            silhouette = silhouette_score(
                                evaluation_data,
                                evaluation_labels
                            )

                            db_score = davies_bouldin_score(
                                evaluation_data,
                                evaluation_labels
                            )

                            ch_score = calinski_harabasz_score(
                                evaluation_data,
                                evaluation_labels
                            )

                            m1, m2, m3 = st.columns(3)

                            m1.metric(
                                "Silhouette Score",
                                f"{silhouette:.3f}"
                            )

                            m2.metric(
                                "Davies-Bouldin Index",
                                f"{db_score:.3f}"
                            )

                            m3.metric(
                                "Calinski-Harabasz",
                                f"{ch_score:.2f}"
                            )

                            st.caption(
                                "Better clustering generally has a higher "
                                "Silhouette Score, a lower Davies-Bouldin "
                                "Index, and a higher Calinski-Harabasz Score."
                            )

                        else:

                            st.warning(
                                "Not enough valid clusters to calculate "
                                "the evaluation metrics. Try different parameters."
                            )

                        # ---------------------------------
                        # F. CLUSTER DISTRIBUTION
                        # ---------------------------------

                        st.markdown("---")

                        st.subheader("F. Cluster Distribution")

                        counts = (
                            result["Cluster"]
                            .value_counts()
                            .rename_axis("Cluster")
                            .reset_index(name="Transactions")
                        )

                        fig = px.bar(
                            counts,
                            x="Cluster",
                            y="Transactions",
                            color="Cluster",
                            title="Transactions per Cluster"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        # ---------------------------------
                        # G. PCA
                        # ---------------------------------

                        st.markdown("---")

                        st.subheader("G. PCA Visualization")

                        pca = PCA(
                            n_components=2
                        )

                        pca_values = pca.fit_transform(
                            scaled_data
                        )

                        pca_df = pd.DataFrame({

                            "Principal Component 1": pca_values[:, 0],

                            "Principal Component 2": pca_values[:, 1],

                            "Cluster": current_labels.astype(str)

                        })

                        explained = (
                            pca.explained_variance_ratio_.sum() * 100
                        )

                        st.write(
                            f"Variance explained by the two components: "
                            f"{explained:.2f}%"
                        )

                        fig = px.scatter(
                            pca_df,
                            x="Principal Component 1",
                            y="Principal Component 2",
                            color="Cluster",
                            title="PCA Transaction Segmentation",
                            opacity=0.75
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.caption(
                            "PCA reduces the selected features to two "
                            "components for visualization. It does not "
                            "replace the original clustering features."
                        )

                        # ---------------------------------
                        # H. CLUSTER PROFILING
                        # ---------------------------------

                        st.markdown("---")

                        st.subheader("H. Cluster Profiling")

                        profile = result.groupby(
                            "Cluster"
                        )[usable_features].mean().round(2)

                        st.write(
                            "Average values of the selected features "
                            "for each cluster."
                        )

                        st.dataframe(
                            profile,
                            use_container_width=True
                        )

                        # HEATMAP

                        st.subheader("Cluster Profile Heatmap")

                        profile_std = profile.std().replace(
                            0,
                            1
                        )

                        profile_scaled = (
                            profile - profile.mean()
                        ) / profile_std

                        fig = px.imshow(
                            profile_scaled,
                            text_auto=".2f",
                            aspect="auto",
                            color_continuous_scale="RdBu_r",
                            title="Standardized Cluster Profiles"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        # ---------------------------------
                        # I. BUSINESS RECOMMENDATIONS
                        # ---------------------------------

                        st.markdown("---")

                        st.subheader("I. Business Interpretation")

                        for cluster_name, row in profile.iterrows():

                            st.markdown(
                                f"**Cluster {cluster_name}**"
                            )

                            if "Sales" in profile.columns:

                                average_sales = profile[
                                    "Sales"
                                ].mean()

                                if row["Sales"] > average_sales:

                                    st.success(
                                        "This group has above-average "
                                        "transaction sales. Study its "
                                        "characteristics to understand "
                                        "what contributes to higher sales."
                                    )

                                else:

                                    st.info(
                                        "This group has below-average "
                                        "transaction sales. Review its "
                                        "product and quantity patterns."
                                    )

                            if "Rating" in profile.columns:

                                average_rating = profile[
                                    "Rating"
                                ].mean()

                                if row["Rating"] < average_rating:

                                    st.warning(
                                        "This group has below-average "
                                        "ratings. Review customer experience "
                                        "and service quality."
                                    )

                        # ---------------------------------
                        # J. DOWNLOAD CLUSTER RESULTS
                        # ---------------------------------

                        st.markdown("---")

                        st.subheader("J. Export Clustering Results")

                        st.download_button(
                            "Download Clustered Dataset",
                            data=result.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="PyBI_Clustering_Results.csv",
                            mime="text/csv"
                        )

                        st.download_button(
                            "Download Cluster Profiles",
                            data=profile.to_csv().encode(
                                "utf-8-sig"
                            ),
                            file_name="PyBI_Cluster_Profiles.csv",
                            mime="text/csv"
                        )

        # ---------------------------------------------
        # K. ANOMALY DETECTION
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("K. Anomaly Detection")

        st.write(
            "Isolation Forest identifies transactions "
            "with unusual numerical patterns."
        )

        anomaly_features = [
            col for col in numeric_columns(df)
            if df[col].notna().any()
        ]

        if len(anomaly_features) >= 2:

            anomaly_selected = st.multiselect(
                "Select features for anomaly detection",
                anomaly_features,
                default=[
                    col for col in [
                        "Unit price",
                        "Quantity",
                        "Sales",
                        "gross income"
                    ]
                    if col in anomaly_features
                ],
                key="anomaly_features"
            )

            contamination = st.slider(
                "Expected anomaly proportion",
                min_value=0.01,
                max_value=0.20,
                value=0.05,
                step=0.01
            )

            if st.button(
                "Run Anomaly Detection",
                key="run_anomaly"
            ):

                if len(anomaly_selected) < 2:

                    st.error(
                        "Select at least two numerical features."
                    )

                else:

                    try:

                        anomaly_data = (
                            df[anomaly_selected]
                            .replace(
                                [np.inf, -np.inf],
                                np.nan
                            )
                        )

                        anomaly_imputer = SimpleImputer(
                            strategy="median"
                        )

                        anomaly_prepared = (
                            anomaly_imputer.fit_transform(
                                anomaly_data
                            )
                        )

                        anomaly_scaler = StandardScaler()

                        anomaly_scaled = (
                            anomaly_scaler.fit_transform(
                                anomaly_prepared
                            )
                        )

                        anomaly_model = IsolationForest(
                            contamination=contamination,
                            random_state=42
                        )

                        predictions = (
                            anomaly_model.fit_predict(
                                anomaly_scaled
                            )
                        )

                        anomaly_result = df.copy()

                        anomaly_result["Anomaly Status"] = np.where(
                            predictions == -1,
                            "Anomaly",
                            "Normal"
                        )

                        st.session_state.anomaly_output = (
                            anomaly_result
                        )

                        st.success(
                            "Anomaly detection completed!"
                        )

                    except Exception as error:

                        st.error(
                            f"Anomaly Detection Error: {error}"
                        )

            if st.session_state.anomaly_output is not None:

                anomaly_result = (
                    st.session_state.anomaly_output
                )

                if "Anomaly Status" in anomaly_result.columns:

                    anomaly_count = int(
                        (
                            anomaly_result["Anomaly Status"]
                            == "Anomaly"
                        ).sum()
                    )

                    normal_count = int(
                        (
                            anomaly_result["Anomaly Status"]
                            == "Normal"
                        ).sum()
                    )

                    x, y = st.columns(2)

                    x.metric(
                        "Anomalies",
                        anomaly_count
                    )

                    y.metric(
                        "Normal Transactions",
                        normal_count
                    )

                    st.dataframe(
                        anomaly_result[
                            anomaly_result["Anomaly Status"] == "Anomaly"
                        ].head(50),
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Anomaly Results",
                        data=anomaly_result.to_csv(
                            index=False
                        ).encode("utf-8-sig"),
                        file_name="PyBI_Anomaly_Results.csv",
                        mime="text/csv"
                    )

        else:

            st.info(
                "At least two numerical features are required."
            )


# =========================================================
# 13. EXPORT & REPORTS
# =========================================================

elif page == "Export & Reports":

    st.header("📥 Export & Reports")

    if df.empty:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        # ---------------------------------------------
        # A. SUMMARY
        # ---------------------------------------------

        st.subheader("A. Dataset Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Rows",
            f"{len(df):,}"
        )

        c2.metric(
            "Columns",
            f"{len(df.columns):,}"
        )

        c3.metric(
            "Missing Values",
            f"{df.isna().sum().sum():,}"
        )

        c4.metric(
            "Duplicate Rows",
            f"{df.duplicated().sum():,}"
        )

        # ---------------------------------------------
        # B. CSV EXPORT
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("B. Download Dataset")

        st.download_button(
            "Download CSV",
            data=df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="PyBI_Studio_Dataset.csv",
            mime="text/csv"
        )

        # ---------------------------------------------
        # C. EXCEL REPORT
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("C. Excel Report")

        quality = make_quality_report(df)

        excel_file = create_excel(
            df,
            quality=quality
        )

        st.download_button(
            "Download Excel Report",
            data=excel_file,
            file_name="PyBI_Studio_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # ---------------------------------------------
        # D. STATISTICAL SUMMARY
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("D. Statistical Summary")

        st.dataframe(
            df.describe(
                include="all"
            ).T,
            use_container_width=True
        )

        # ---------------------------------------------
        # E. DATA QUALITY REPORT
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("E. Data Quality Report")

        st.dataframe(
            quality,
            use_container_width=True
        )

        # ---------------------------------------------
        # F. MACHINE LEARNING EXPORT
        # ---------------------------------------------

        if st.session_state.ml_output is not None:

            st.markdown("---")

            st.subheader("F. Machine Learning Results")

            st.info(
                "Clustering results are available in the "
                "Machine Learning section."
            )


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#486581;
        padding:15px;
        font-size:14px;
    ">
        <b style="color:#123B63;">PyBI Studio</b>
        <br>
        Business Intelligence Dashboard
        <br>
        Built with Python, Streamlit, Pandas,
        Plotly and Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)

