import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Interactive CSV EDA Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data Loading & Caching Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading sample dataset...")
def load_sample_data() -> pd.DataFrame:
    """Generate a realistic sample dataset so users can test EDA immediately."""
    rng = np.random.default_rng(42)
    n = 400
    regions = rng.choice(["North", "South", "East", "West"], size=n, p=[0.3, 0.25, 0.25, 0.2])
    segments = rng.choice(["Enterprise", "SMB", "Startup"], size=n, p=[0.25, 0.45, 0.3])

    marketing_spend = np.round(rng.lognormal(mean=7.2, sigma=0.65, size=n), 2)
    customer_tenure_months = rng.integers(1, 73, size=n)
    noise = rng.normal(0, 1800, size=n)
    annual_revenue = np.round(
        np.maximum(
            500,
            marketing_spend * 6.8
            + customer_tenure_months * 140
            + np.where(segments == "Enterprise", 18000, np.where(segments == "SMB", 5000, 1000))
            + noise,
        ),
        2,
    )
    churn_risk_score = np.round(
        np.clip(68 - customer_tenure_months * 0.55 - (annual_revenue / 6000) + rng.normal(0, 12, size=n), 2, 99),
        1,
    )

    df = pd.DataFrame(
        {
            "region": regions,
            "segment": segments,
            "marketing_spend": marketing_spend,
            "tenure_months": customer_tenure_months,
            "annual_revenue": annual_revenue,
            "churn_risk_score": churn_risk_score,
        }
    )

    # Inject a few realistic missing values to demonstrate data quality checks
    df.loc[rng.choice(n, size=12, replace=False), "marketing_spend"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "churn_risk_score"] = np.nan
    return df


@st.cache_data(show_spinner="Parsing CSV file...")
def parse_uploaded_csv(file_bytes: bytes, sep: str, encoding: str) -> pd.DataFrame:
    """Parse uploaded CSV bytes safely."""
    return pd.read_csv(io.BytesIO(file_bytes), sep=sep, encoding=encoding)


def style_figure(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """Apply consistent layout styling across Plotly figures."""
    fig.update_layout(
        title={"text": title, "font": {"size": 16}},
        height=height,
        margin={"l": 40, "r": 30, "t": 55, "b": 40},
        hovermode="closest",
    )
    return fig


def render_chart(fig: go.Figure) -> None:
    """Render a Plotly figure across Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Sidebar: Upload & Dataset Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Data Source")
    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help="Select a comma- or delimiter-separated CSV file from your computer.",
    )
    use_sample = st.checkbox(
        "Use built-in sample dataset",
        value=uploaded_file is None,
        help="Load sample SaaS/revenue data if you don't have a CSV handy.",
    )

    sep = st.selectbox("Delimiter", options=[",", ";", "\t", "|"], index=0)
    encoding = st.selectbox("Encoding", options=["utf-8", "latin-1", "cp1252"], index=0)

# Resolve active DataFrame
df: pd.DataFrame | None = None
dataset_label = ""

if uploaded_file is not None:
    try:
        df = parse_uploaded_csv(uploaded_file.getvalue(), sep=sep, encoding=encoding)
        dataset_label = uploaded_file.name
    except Exception as exc:
        st.error(f"Could not parse CSV file: {exc}")
        st.stop()
elif use_sample:
    df = load_sample_data()
    dataset_label = "Sample Customer Revenue Dataset"

st.title("📊 Interactive CSV Exploratory Data Analysis")
st.caption("Upload a CSV file to inspect data health, distributions, relationships, and correlations.")

if df is None or df.empty:
    st.info("Upload a CSV file in the sidebar or enable **Use built-in sample dataset** to begin.")
    st.stop()

# Optional row sampling for very large datasets so charts stay responsive
with st.sidebar:
    st.divider()
    st.subheader("Performance")
    max_plot_rows = st.slider(
        "Max rows for scatter/distribution plots",
        min_value=100,
        max_value=max(500, min(len(df), 25000)),
        value=min(len(df), 5000),
        step=100,
        help="Sampling large tables keeps interactive browser charts fast.",
    )

plot_df = df.sample(n=max_plot_rows, random_state=42) if len(df) > max_plot_rows else df

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [
    c for c in df.columns if c not in numeric_cols and df[c].nunique(dropna=True) <= 100
]
all_cols = df.columns.tolist()

# ---------------------------------------------------------------------------
# Top KPI Summary Strip
# ---------------------------------------------------------------------------
st.subheader(f"Dataset: `{dataset_label}`")
total_cells = df.shape[0] * df.shape[1]
missing_cells = int(df.isna().sum().sum())
missing_pct = (missing_cells / total_cells * 100) if total_cells > 0 else 0.0
memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Rows", f"{df.shape[0]:,}")
k2.metric("Columns", f"{df.shape[1]:,}")
k3.metric("Numeric Columns", f"{len(numeric_cols):,}")
k4.metric("Missing Cells", f"{missing_cells:,}", delta=f"{missing_pct:.1f}%", delta_color="inverse")
k5.metric("Memory Usage", f"{memory_mb:.2f} MB")

# ---------------------------------------------------------------------------
# Main EDA Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_dist, tab_scatter, tab_corr, tab_cat = st.tabs(
    [
        "📋 Overview & Quality",
        "📈 Histograms & Distributions",
        "🔵 Scatter Explorer",
        "🔥 Correlation Heatmap",
        "🏷️ Categorical Breakdown",
    ]
)

# --- Tab 1: Overview, Data Types, Missingness & Preview ---
with tab_overview:
    st.markdown("### Data Preview")
    st.dataframe(df.head(100), width="stretch")

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown("### Column Summary & Missingness")
        schema_rows = []
        for col in all_cols:
            na_cnt = int(df[col].isna().sum())
            schema_rows.append(
                {
                    "Column": col,
                    "dtype": str(df[col].dtype),
                    "Non-Null": int(df[col].notna().sum()),
                    "Missing": na_cnt,
                    "Missing %": round(na_cnt / len(df) * 100, 2) if len(df) else 0.0,
                    "Unique": int(df[col].nunique(dropna=True)),
                }
            )
        schema_df = pd.DataFrame(schema_rows)
        st.dataframe(schema_df, width="stretch", hide_index=True)

        missing_only = schema_df[schema_df["Missing"] > 0].sort_values("Missing", ascending=False)
        if not missing_only.empty:
            fig_na = px.bar(
                missing_only,
                x="Column",
                y="Missing",
                hover_data=["Missing %"],
                color="Missing %",
                color_continuous_scale="OrRd",
            )
            style_figure(fig_na, "Missing Values by Column", height=320)
            render_chart(fig_na)
        else:
            st.success("No missing values detected in this dataset.")

    with col_right:
        st.markdown("### Numeric Descriptive Statistics")
        if numeric_cols:
            desc = df[numeric_cols].describe().T
            desc["skew"] = df[numeric_cols].skew(numeric_only=True)
            st.dataframe(desc.round(3), width="stretch")
        else:
            st.info("No numeric columns found for summary statistics.")

    # Export cleaned/schema summary
    csv_export = schema_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Column Summary (CSV)",
        data=csv_export,
        file_name="column_summary.csv",
        mime="text/csv",
    )

# --- Tab 2: Histograms & Distribution Plots ---
with tab_dist:
    if not numeric_cols:
        st.warning("No numeric columns available to plot histograms or distributions.")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([2, 1.5, 1.5])
        with ctrl1:
            target_col = st.selectbox("Select numeric column", options=numeric_cols, key="dist_col")
        with ctrl2:
            color_col = st.selectbox(
                "Group / color by (optional)",
                options=["None"] + categorical_cols,
                key="dist_color",
            )
        with ctrl3:
            bins = st.slider("Histogram bins", min_value=10, max_value=100, value=30, key="dist_bins")

        color_arg = None if color_col == "None" else color_col
        marginal_mode = st.radio(
            "Marginal distribution on histogram",
            options=["box", "violin", "rug", "None"],
            horizontal=True,
        )
        marginal_arg = None if marginal_mode == "None" else marginal_mode

        fig_hist = px.histogram(
            plot_df,
            x=target_col,
            color=color_arg,
            nbins=bins,
            marginal=marginal_arg,
            barmode="overlay" if color_arg else "relative",
            opacity=0.75,
        )
        style_figure(fig_hist, f"Histogram of {target_col}", height=460)
        render_chart(fig_hist)

        st.markdown("### Box & Violin Distribution Comparison")
        dist_type = st.segmented_control(
            "Distribution plot style",
            options=["Box Plot", "Violin Plot"],
            default="Box Plot",
        )
        y_group = None if color_col == "None" else color_col
        if dist_type == "Violin Plot":
            fig_dist = px.violin(
                plot_df,
                x=target_col,
                y=y_group,
                color=y_group,
                box=True,
                points="outliers",
            )
        else:
            fig_dist = px.box(
                plot_df,
                x=target_col,
                y=y_group,
                color=y_group,
                points="outliers",
            )
        style_figure(fig_dist, f"{dist_type} — {target_col}", height=400)
        render_chart(fig_dist)

# --- Tab 3: Interactive Scatter Plot ---
with tab_scatter:
    if len(numeric_cols) < 2:
        st.warning("At least two numeric columns are required for a scatter plot.")
    else:
        s1, s2, s3 = st.columns(3)
        with s1:
            x_col = st.selectbox("X-axis", options=numeric_cols, index=0, key="scat_x")
        with s2:
            default_y_idx = 1 if len(numeric_cols) > 1 else 0
            y_col = st.selectbox("Y-axis", options=numeric_cols, index=default_y_idx, key="scat_y")
        with s3:
            scat_color = st.selectbox(
                "Color by",
                options=["None"] + categorical_cols + numeric_cols,
                key="scat_color",
            )

        s4, s5 = st.columns(2)
        with s4:
            size_options = ["None"] + numeric_cols
            scat_size = st.selectbox("Bubble size by", options=size_options, key="scat_size")
        with s5:
            show_ols = st.checkbox(
                "Add linear trendline (requires statsmodels)",
                value=False,
                help="Enable if you have `statsmodels` installed.",
            )

        trendline_arg = "ols" if show_ols else None
        try:
            fig_scat = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color=None if scat_color == "None" else scat_color,
                size=None if scat_size == "None" else scat_size,
                trendline=trendline_arg,
                opacity=0.75,
            )
            style_figure(fig_scat, f"{y_col} vs. {x_col}", height=500)
            render_chart(fig_scat)
        except Exception as exc:
            st.warning(
                f"Trendline could not be rendered ({exc}). Showing scatter plot without trendline."
            )
            fig_scat = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color=None if scat_color == "None" else scat_color,
                size=None if scat_size == "None" else scat_size,
                opacity=0.75,
            )
            style_figure(fig_scat, f"{y_col} vs. {x_col}", height=500)
            render_chart(fig_scat)

# --- Tab 4: Correlation Heatmap ---
with tab_corr:
    if len(numeric_cols) < 2:
        st.warning("At least two numeric columns are required to compute a correlation matrix.")
    else:
        c1, c2 = st.columns([1.5, 2.5])
        with c1:
            method = st.radio(
                "Correlation method",
                options=["pearson", "spearman", "kendall"],
                horizontal=True,
            )
        with c2:
            selected_corr_cols = st.multiselect(
                "Columns to include",
                options=numeric_cols,
                default=numeric_cols[: min(len(numeric_cols), 12)],
            )

        if len(selected_corr_cols) >= 2:
            corr_matrix = df[selected_corr_cols].corr(method=method)
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            style_figure(fig_corr, f"{method.capitalize()} Correlation Matrix", height=520)
            render_chart(fig_corr)
        else:
            st.info("Select at least two numeric columns above.")

# --- Tab 5: Categorical Breakdown ---
with tab_cat:
    if not categorical_cols:
        st.info("No categorical columns with 100 or fewer unique values were detected.")
    else:
        cat_col = st.selectbox("Select categorical column", options=categorical_cols, key="cat_col")
        top_n = st.slider("Top categories to display", min_value=5, max_value=30, value=15)

        counts_df = (
            df[cat_col]
            .fillna("(Missing)")
            .astype(str)
            .value_counts()
            .head(top_n)
            .reset_index()
        )
        counts_df.columns = [cat_col, "Count"]
        counts_df["Share %"] = (counts_df["Count"] / len(df) * 100).round(2)

        fig_bar = px.bar(
            counts_df,
            x=cat_col,
            y="Count",
            hover_data=["Share %"],
            color="Count",
            color_continuous_scale="Tealgrn",
        )
        style_figure(fig_bar, f"Top {len(counts_df)} Values in {cat_col}", height=440)
        render_chart(fig_bar)
