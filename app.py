import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------
# 1. Data loading & cleaning (handles the "bad" CSV)
# ----------------------------------------------------
# NOTE: The parser below is where the CSV bytes/stream get read and converted into a DataFrame.
# This is the core function that reads the uploaded file (or local fallback) and normalizes it.
@st.cache_data
def load_serverless_data(file):
    raw = pd.read_csv(file, header=None)[0]
    header = raw.iloc[0].split(",")
    rows = raw.iloc[1:].apply(lambda x: x.split(","))
    df = pd.DataFrame(rows.tolist(), columns=header)

    numeric_cols = [
        "InvocationsPerMonth",
        "AvgDurationMs",
        "MemoryMB",
        "ColdStartRate",
        "ProvisionedConcurrency",
        "GBSeconds",
        "DataTransferGB",
        "CostUSD",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col])

    return df


@st.cache_resource
def train_forecast_model(df: pd.DataFrame):
    features = [
        "InvocationsPerMonth",
        "AvgDurationMs",
        "MemoryMB",
        "ColdStartRate",
        "ProvisionedConcurrency",
        "GBSeconds",
        "DataTransferGB",
    ]
    X = df[features]
    y = df["CostUSD"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression().fit(X_train, y_train)
    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)

    return model, features, r2_train, r2_test

def train_formula_model(df: pd.DataFrame):
    # build the combined compute term
    df = df.copy()
    df["ComputeLoad"] = (
        df["InvocationsPerMonth"] * df["AvgDurationMs"] * df["MemoryMB"]
    )

    X = df[["ComputeLoad", "DataTransferGB"]]
    y = df["CostUSD"]

    model = LinearRegression().fit(X, y)

    pricing_coeff = model.coef_[0]        
    transfer_coeff = model.coef_[1]      
    bias = model.intercept_               

    r2 = model.score(X, y)

    return pricing_coeff, transfer_coeff, bias, r2


# sidebar – file upload + number of functions loaded
st.set_page_config(page_title="Serverless FinOps @ RetailNova", layout="wide")

st.sidebar.title("Serverless Cost Dashboard")
st.sidebar.markdown("RetailNova – FinOps at Scale")

# sidebar dataset uploading
uploaded = st.sidebar.file_uploader(
    "Upload the Serverless Cost CSV", type=["csv"], help="Select dataset file from your local directory."
)

# data loading logic
if uploaded is not None:
    df = load_serverless_data(uploaded)
else:
    df = load_serverless_data("Serverless Cost Optimization Data.csv")

st.sidebar.success(f"Loaded {len(df)} functions")

# global metrics to use in multiple exercises
total_cost = df["CostUSD"].sum()
total_inv = df["InvocationsPerMonth"].sum()

df["inv_pct"] = df["InvocationsPerMonth"] / total_inv * 100
df["cost_pct"] = df["CostUSD"] / total_cost * 100

env_cost = df.groupby("Environment")["CostUSD"].sum().reset_index()
env_cost["cost_pct"] = env_cost["CostUSD"] / total_cost * 100

# console Tabs 
tab_overview, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Overview",
        "1️⃣ Top Cost Contributors",
        "2️⃣ Memory Right-Sizing",
        "3️⃣ Provisioned Concurrency",
        "4️⃣ Low-Value Workloads",
        "5️⃣ Cost Forecasting",
        "6️⃣ Containerization Candidates",
    ]
)

# overview 
with tab_overview:
    st.header("RetailNova Serverless Cost Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Monthly Serverless Cost (USD)", f"${total_cost:,.2f}")
    col2.metric("Number of Functions", len(df))
    col3.metric("Total Monthly Invocations", f"{total_inv:,.0f}")

    st.subheader("Cost by Environment")
    chart_env = (
        alt.Chart(env_cost)
        .mark_bar()
        .encode(
            x=alt.X("Environment:N", title="Environment"),
            y=alt.Y("CostUSD:Q", title="Monthly Cost (USD)"),
            tooltip=["Environment", "CostUSD", alt.Tooltip("cost_pct:Q", format=".1f")],
        )
    )
    st.altair_chart(chart_env, width="stretch")

    st.caption(
        "Production dominates total spend, while devevelopment and staging costs are a small but non zero."
    )


# ex 1: Top cost contributors
with tab1:
    st.header("Exercise 1 – Identify Top Cost Contributors")

    df_cost_sorted = df.sort_values("CostUSD", ascending=False).copy()
    df_cost_sorted["cum_cost_pct"] = (
        df_cost_sorted["CostUSD"].cumsum() / total_cost * 100
    )

    top_80 = df_cost_sorted[df_cost_sorted["cum_cost_pct"] <= 80]

    st.markdown(
        f"- **Top {len(top_80)} functions** contribute ≈ **80%** of total monthly serverless cost.\n"
    )

    st.subheader("Top Cost Functions (sorted by CostUSD)")
    st.dataframe(
        top_80[
            [
                "FunctionName",
                "Environment",
                "CostUSD",
                "cum_cost_pct",
                "InvocationsPerMonth",
            ]
        ],
        width="stretch",
    )

    st.subheader("Cost vs Invocations")
    chart_scatter = (
        alt.Chart(df)
        .mark_circle(size=80)
        .encode(
            x=alt.X(
                "InvocationsPerMonth:Q",
                scale=alt.Scale(type="log"),
                title="Invocations per Month (log scale)",
            ),
            y=alt.Y("CostUSD:Q", title="Monthly Cost (USD)"),
            color="Environment:N",
            tooltip=[
                "FunctionName",
                "Environment",
                "InvocationsPerMonth",
                "CostUSD",
                "GBSeconds",
            ],
        )
        .interactive()
    )
    st.altair_chart(chart_scatter, width="stretch")

# ex 2: Memory right-sizing
with tab2:
    st.header("Exercise 2 – Memory Right-Sizing")

    st.markdown(
        "We look for functions that have < 1 second durations but very high memory (≥ 2048 MB). "
        "These are candidates for reducing memory and cutting GB-second cost."
    )


    mem_candidates = df[(df["AvgDurationMs"] < 1000) & (df["MemoryMB"] >= 2048)].copy()

    if mem_candidates.empty:
        st.info("No obvious over-provisioned memory candidates under the current heuristic.")
    else:
        price_per_gbsec = total_cost / df["GBSeconds"].sum()

        tiers = [128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096]

        def simulate_downsize(row):
            current_mem = row["MemoryMB"]
            if current_mem not in tiers:
                return pd.Series({"NewMem": current_mem, "SavedCost": 0.0})

            idx = tiers.index(current_mem)
            if idx == 0:
                return pd.Series({"NewMem": current_mem, "SavedCost": 0.0})

            new_mem = tiers[idx - 1]
            factor = new_mem / current_mem
            new_gbsec = row["GBSeconds"] * factor
            saved_gbsec = row["GBSeconds"] - new_gbsec
            saved_cost = saved_gbsec * price_per_gbsec
            return pd.Series({"NewMem": new_mem, "SavedCost": saved_cost})

        sim = mem_candidates.apply(simulate_downsize, axis=1)
        mem_candidates["NewMemoryMB"] = sim["NewMem"]
        mem_candidates["EstMonthlySavingsUSD"] = sim["SavedCost"]

        st.subheader("Right-Sizing Opportunities (one step down in memory tier)")
        st.dataframe(
            mem_candidates[
                [
                    "FunctionName",
                    "Environment",
                    "InvocationsPerMonth",
                    "AvgDurationMs",
                    "MemoryMB",
                    "NewMemoryMB",
                    "GBSeconds",
                    "CostUSD",
                    "EstMonthlySavingsUSD",
                ]
            ].sort_values("EstMonthlySavingsUSD", ascending=False),
            use_container_width=True,
        )

        st.caption(
            "Estimated savings assume cost is proportional to GB-seconds. "
            "Validate latency impact in performance tests before applying changes."
        )


    st.subheader("Duration vs Memory (all functions)")

    df_mem = df.copy()
    df_mem["OverProvisioned"] = np.where(
        (df_mem["AvgDurationMs"] < 1000) & (df_mem["MemoryMB"] >= 2048),
        "Over-provisioned candidate",
        "Normal",
    )

    chart_mem = (
        alt.Chart(df_mem)
        .mark_circle(size=120)
        .encode(
            x=alt.X(
                "MemoryMB:O",
                title="Configured Memory (MB)",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "AvgDurationMs:Q",
                title="Average Duration (ms)",
            ),
            color=alt.Color(
                "OverProvisioned:N",
                title="Right-sizing status",
            ),
            shape=alt.Shape(
                "Environment:N",
                title="Environment",
            ),
            size=alt.Size(
                "CostUSD:Q",
                title="Monthly Cost (USD)",
                legend=alt.Legend(title="Cost (bubble size)"),
            ),
            tooltip=[
                "FunctionName",
                "Environment",
                "InvocationsPerMonth",
                "AvgDurationMs",
                "MemoryMB",
                "CostUSD",
                "OverProvisioned",
            ],
        )
        .properties(height=450)
        .interactive()
    )

    dur_threshold = (
        alt.Chart(pd.DataFrame({"y": [1000]}))
        .mark_rule(color="red", strokeDash=[4, 4])
        .encode(y="y:Q")
    )

    st.altair_chart(chart_mem + dur_threshold, use_container_width=True)

    st.caption(
        "Each bubble is a function. Columns on the x-axis are memory tiers (MB); "
        "higher up means longer execution time. Bubble size reflects monthly cost. "
        "Colour highlights functions that are short-running but in high memory tiers "
        "(over-provisioned candidates), below the red 1-second line."
    )

# ex 3: Provisioned Concurrency analysis
with tab3:
    st.header("Exercise 3 – Provisioned Concurrency")

    pc = df[df["ProvisionedConcurrency"] > 0].copy()
    st.markdown(
        f"- **{len(pc)} functions** currently use Provisioned Concurrency.\n"
        "- We compare **cold start rate** vs **PC level** and look for functions "
        "where PC might be unnecessary or misconfigured."
    )

    st.subheader("Cold Start Rate vs Provisioned Concurrency (PC > 0)")

    chart_pc = (
        alt.Chart(pc)
        .mark_circle(size=120)  
        .encode(
            
            x=alt.X(
                "ProvisionedConcurrency:O",
                title="Provisioned Concurrency (units)",
                axis=alt.Axis(labelAngle=0) 
            ),
            y=alt.Y(
                "ColdStartRate:Q",
                title="Cold Start Rate",
                axis=alt.Axis(format=".0%") 
            ),
            size=alt.Size(
                "CostUSD:Q",
                title="Monthly Cost (USD)",
                legend=alt.Legend(title="Cost (bubble size)")
            ),
            color=alt.Color(
                "Environment:N",
                title="Environment"
            ),
            tooltip=[
                "FunctionName",
                "Environment",
                "ProvisionedConcurrency",
                "ColdStartRate",
                "InvocationsPerMonth",
                "CostUSD",
            ],
        )
        .properties(height=400)
        .interactive()
    )

    threshold = (
        alt.Chart(pd.DataFrame({"y": [0.01]}))
        .mark_rule(color="red", strokeDash=[4, 4])
        .encode(y="y:Q")
    )

    st.altair_chart(chart_pc + threshold, width="stretch")

    st.caption(
        "Each bubble is a function using provisioned concurrency."
        "X = PC level, Y = cold-start rate, bubble size = monthly cost."
        "Large bubbles above the red line (1% cold starts) are high-impact candidates."
        "Large bubbles far below the red line may be over-provisioned."
    )

# ex 4: Detect unused / low-value workloads
with tab4:
    st.header("Exercise 4 – Unused or Low-Value Workloads")

    st.markdown(
        "We search for functions with **< 1% of total invocations** but **> 2% of total cost**. "
        "These are expensive per call and should be questioned."
    )

    low_value = df[(df["inv_pct"] < 1) & (df["cost_pct"] > 2)].copy()
    st.dataframe(
        low_value[
            [
                "FunctionName",
                "Environment",
                "InvocationsPerMonth",
                "inv_pct",
                "CostUSD",
                "cost_pct",
                "GBSeconds",
            ]
        ].sort_values("cost_pct", ascending=False),
        width="stretch",
    )
    

# ex 5: Cost forecasting model 
with tab5:
    st.header("Exercise 5 – Cost Forecasting Model")

    st.markdown(
        "Cost prediction formula:\n\n"
        "`Cost ≈ Invocations × Duration × Memory × PricingCoefficients + DataTransfer`\n\n"
        "We learn pricing coefficients from dataset."
    
    )

    pricing_coeff, transfer_coeff, bias, r2 = train_formula_model(df)

    st.subheader("Learned Pricing Parameters from Dataset")
    st.write(f"- **PricingCoefficients (compute)**: `{pricing_coeff:.6e}`")
    st.write(f"- **Data transfer price per GB**: `{transfer_coeff:.4f} $/GB`")
    st.write(f"- **Fixed overhead (bias)**: `{bias:.2f} $/month`")
    st.write(f"- **R² of formula on dataset**: `{r2:.3f}`")

    st.markdown(
        "Fitted formula:\n\n"
        f"`CostUSD ≈ {pricing_coeff:.6e} × Invocations × DurationMs × MemoryMB "
        f"+ {transfer_coeff:.4f} × DataTransferGB + {bias:.2f}`"
    )

    st.subheader("Interactive Cost Estimator (using the assignment formula)")

    col_left, col_right = st.columns(2)

    with col_left:
        inv = st.number_input(
            "Invocations per month",
            min_value=int(df["InvocationsPerMonth"].min()),
            max_value=int(df["InvocationsPerMonth"].max()),
            value=int(df["InvocationsPerMonth"].median()),
            step=1000,
        )
        duration = st.number_input(
            "Average duration (ms)",
            min_value=int(df["AvgDurationMs"].min()),
            max_value=int(df["AvgDurationMs"].max()),
            value=int(df["AvgDurationMs"].median()),
            step=50,
        )
        memory = st.selectbox(
            "Configured memory (MB)",
            options=sorted(df["MemoryMB"].unique().tolist()),
            index=0,
        )

    with col_right:
        data_transfer = st.number_input(
            "Data transfer out (GB)",
            min_value=float(df["DataTransferGB"].min()),
            max_value=float(df["DataTransferGB"].max()),
            value=float(df["DataTransferGB"].median()),
            step=1.0,
        )

    if st.button("Predict Monthly Cost (Formula Model)"):
        compute_load = inv * duration * memory
        predicted_cost = (
            pricing_coeff * compute_load
            + transfer_coeff * data_transfer
            + bias
        )
        st.success(f"Estimated monthly cost: **${predicted_cost:,.2f}**")

    

# ex 6: Workloads better suited for containers
with tab6:
    st.header("Exercise 6 – Workloads Better Suited for Containers")

    st.markdown(
        "Flags used to identify container workloads that are better suited for containers:\n"
        "- Long-running (> 3 seconds),\n"
        "- High memory (> 2 GB), and\n"
        "- Low invocation volume (< 100k per month).\n\n"
        "These workloads can often be more cost-effective on containers such as ECS/Fargate."
    )

    container_candidates = df[
        (df["AvgDurationMs"] > 3000)
        & (df["MemoryMB"] > 2048)
        & (df["InvocationsPerMonth"] < 100000)
    ].copy()

    st.dataframe(
        container_candidates[
            [
                "FunctionName",
                "Environment",
                "InvocationsPerMonth",
                "AvgDurationMs",
                "MemoryMB",
                "GBSeconds",
                "CostUSD",
            ]
        ],
        width="stretch",
    )

    st.caption(
        "These functions have long execution times and large memory footprints but relatively low traffic. "
        "Moving them to containers can cap reduce costs and avoid GB-second spikes during long ETL jobs."
    )