import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Farm Production Cost & Profit Analytics", page_icon="🌾", layout="wide")

st.markdown("""
<style>
.main {background-color:#f6f8f2;}
[data-testid="stMetric"] {background:white; padding:16px; border-radius:12px; border:1px solid #e4eadf;}
div[data-testid="stSidebar"] {background:#edf4e8;}
h1,h2,h3 {color:#245b35;}
</style>
""", unsafe_allow_html=True)

st.title("🌾 Farm Production Cost & Profit Analytics Dashboard")
st.caption("Data mining prototype | Regression, farm clustering, trend analysis, and recommendations")

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

uploaded = st.sidebar.file_uploader("Upload farm dataset CSV", type=["csv"])
default_file = "farm_production_cost_profit_500_records.csv"

try:
    if uploaded:
        df = load_data(uploaded)
    elif os.path.exists(default_file):
        df = pd.read_csv(default_file)
    else:
        st.warning("Upload the 500-record CSV dataset in the sidebar to begin.")
        st.info("Place farm_production_cost_profit_500_records.csv beside app.py in your GitHub repository, or upload it here.")
        st.stop()
except Exception as e:
    st.error(f"Could not read dataset: {e}")
    st.stop()

required = ["Crop_Type", "Farm_Location", "Production_Season", "Year",
            "Total_Production_Cost_PHP", "Total_Sales_PHP", "Net_Profit_PHP",
            "Harvest_Quantity_kg", "Land_Area_ha", "Yield_Per_Hectare_tonnes"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Dataset is missing required columns: " + ", ".join(missing))
    st.stop()

st.sidebar.header("Dashboard Filters")
crop_options = sorted(df["Crop_Type"].dropna().unique())
location_options = sorted(df["Farm_Location"].dropna().unique())
season_options = sorted(df["Production_Season"].dropna().unique())
selected_crops = st.sidebar.multiselect("Crop type", crop_options, default=crop_options)
selected_locations = st.sidebar.multiselect("Farm location", location_options, default=location_options)
selected_seasons = st.sidebar.multiselect("Production season", season_options, default=season_options)
year_min, year_max = int(df["Year"].min()), int(df["Year"].max())
years = st.sidebar.slider("Production year", year_min, year_max, (year_min, year_max))

filtered = df[
    df["Crop_Type"].isin(selected_crops) &
    df["Farm_Location"].isin(selected_locations) &
    df["Production_Season"].isin(selected_seasons) &
    df["Year"].between(years[0], years[1])
].copy()

if filtered.empty:
    st.warning("No records match your filters. Please adjust the selections.")
    st.stop()

total_cost = filtered["Total_Production_Cost_PHP"].sum()
total_sales = filtered["Total_Sales_PHP"].sum()
total_profit = filtered["Net_Profit_PHP"].sum()
avg_profit = filtered["Net_Profit_PHP"].mean()

c1,c2,c3,c4 = st.columns(4)
c1.metric("Farm Records", f"{len(filtered):,}")
c2.metric("Total Production Cost", f"₱{total_cost:,.0f}")
c3.metric("Total Sales", f"₱{total_sales:,.0f}")
c4.metric("Total Net Profit", f"₱{total_profit:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Cost & Crop Analysis", "Data Mining", "Recommendations", "Dataset"])

with tab1:
    left,right = st.columns(2)
    with left:
        by_crop = filtered.groupby("Crop_Type", as_index=False)[["Total_Production_Cost_PHP","Total_Sales_PHP","Net_Profit_PHP"]].sum()
        fig = px.bar(by_crop, x="Crop_Type", y=["Total_Production_Cost_PHP","Total_Sales_PHP","Net_Profit_PHP"],
                     barmode="group", title="Costs, Sales & Profit by Crop", labels={"value":"PHP","variable":"Measure"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        yearly = filtered.groupby("Year", as_index=False)[["Total_Sales_PHP","Net_Profit_PHP"]].sum()
        fig = px.line(yearly, x="Year", y=["Total_Sales_PHP","Net_Profit_PHP"], markers=True,
                      title="Sales and Profit Trend", labels={"value":"PHP","variable":"Measure"})
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Filtered Farm Records")
    st.dataframe(filtered, use_container_width=True)

with tab2:
    cost_cols = ["Seed_Cost_PHP","Fertilizer_Cost_PHP","Pesticide_Cost_PHP","Labor_Cost_PHP",
                 "Irrigation_Cost_PHP","Equipment_Cost_PHP","Transportation_Cost_PHP","Other_Expenses_PHP"]
    cost_labels = {"Seed_Cost_PHP":"Seeds","Fertilizer_Cost_PHP":"Fertilizer","Pesticide_Cost_PHP":"Pesticides",
                   "Labor_Cost_PHP":"Labor","Irrigation_Cost_PHP":"Irrigation","Equipment_Cost_PHP":"Equipment",
                   "Transportation_Cost_PHP":"Transport","Other_Expenses_PHP":"Other"}
    expense_sum = filtered[cost_cols].sum().rename(index=cost_labels).reset_index()
    expense_sum.columns = ["Expense Category","Total PHP"]
    fig = px.pie(expense_sum, names="Expense Category", values="Total PHP", title="Production Expense Share")
    st.plotly_chart(fig, use_container_width=True)
    crop_stats = filtered.groupby("Crop_Type", as_index=False).agg(
        Avg_Cost=("Total_Production_Cost_PHP","mean"),
        Avg_Sales=("Total_Sales_PHP","mean"),
        Avg_Profit=("Net_Profit_PHP","mean"),
        Avg_Yield=("Yield_Per_Hectare_tonnes","mean"))
    st.subheader("Average Performance by Crop")
    st.dataframe(crop_stats.round(2), use_container_width=True)
    fig = px.scatter(filtered, x="Total_Production_Cost_PHP", y="Net_Profit_PHP", color="Crop_Type",
                     size="Harvest_Quantity_kg", hover_data=["Farm_ID","Farm_Location"],
                     title="Production Cost vs Net Profit")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Regression: Predict Net Farm Profit")
    st.caption("This is a prototype model trained on the selected dataset. Synthetic sample data is not a substitute for real farm observations.")
    features = ["Land_Area_ha","Year","Total_Production_Cost_PHP","Total_Sales_PHP",
                "Harvest_Quantity_kg","Yield_Per_Hectare_tonnes","Selling_Price_PHP_per_kg",
                "Crop_Type","Farm_Location","Production_Season","Weather_Condition","Soil_Type"]
    features = [f for f in features if f in filtered.columns]
    model_df = filtered[features + ["Net_Profit_PHP"]].dropna()
    if len(model_df) >= 20:
        X = model_df[features]
        y = model_df["Net_Profit_PHP"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train = pd.get_dummies(X_train, drop_first=False)
        X_test = pd.get_dummies(X_test, drop_first=False).reindex(columns=X_train.columns, fill_value=0)
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m1,m2,m3 = st.columns(3)
        m1.metric("MAE", f"₱{mean_absolute_error(y_test,pred):,.0f}")
        m2.metric("RMSE", f"₱{np.sqrt(mean_squared_error(y_test,pred)):,.0f}")
        m3.metric("R²", f"{r2_score(y_test,pred):.3f}")
        result = pd.DataFrame({"Actual Profit PHP":y_test.values, "Predicted Profit PHP":pred})
        st.dataframe(result.round(2), use_container_width=True)
        fig = px.scatter(result, x="Actual Profit PHP", y="Predicted Profit PHP", title="Actual vs Predicted Profit")
        st.plotly_chart(fig, use_container_width=True)
        st.info("Metrics are computed on a random holdout split. If the dataset is synthetic or includes mathematically derived target variables, performance may be overly optimistic.")
    else:
        st.warning("At least 20 records are needed to train and evaluate the demo model with the current filters.")

    st.subheader("Clustering: Farm Performance Groups")
    cluster_features = ["Total_Production_Cost_PHP","Harvest_Quantity_kg","Total_Sales_PHP","Net_Profit_PHP"]
    cluster_data = filtered[cluster_features].dropna()
    if len(cluster_data) >= 3:
        k = st.slider("Number of farm groups (clusters)", 2, min(6, len(cluster_data)-1), 3)
        scaled = StandardScaler().fit_transform(cluster_data)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        clustered = filtered.loc[cluster_data.index].copy()
        clustered["Cluster"] = labels.astype(str)
        fig = px.scatter(clustered, x="Total_Production_Cost_PHP", y="Net_Profit_PHP", color="Cluster",
                         hover_data=["Farm_ID","Crop_Type"], title="Farm Clusters by Cost and Profit")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(clustered.groupby("Cluster")[cluster_features].mean().round(2), use_container_width=True)

with tab4:
    st.subheader("Rule-based Recommendations")
    crop_summary = filtered.groupby("Crop_Type").agg(
        mean_cost=("Total_Production_Cost_PHP","mean"),
        mean_profit=("Net_Profit_PHP","mean"),
        mean_yield=("Yield_Per_Hectare_tonnes","mean"))
    highest_cost_crop = crop_summary["mean_cost"].idxmax()
    highest_profit_crop = crop_summary["mean_profit"].idxmax()
    lowest_profit_crop = crop_summary["mean_profit"].idxmin()
    st.write(f"**Cost review:** {highest_cost_crop} has the highest average production cost in the filtered records (₱{crop_summary.loc[highest_cost_crop,'mean_cost']:,.0f}). Review its input use and budget before making changes.")
    st.write(f"**Positive performance:** {highest_profit_crop} has the highest average net profit (₱{crop_summary.loc[highest_profit_crop,'mean_profit']:,.0f}) in this selection. Compare its production conditions before applying practices elsewhere.")
    st.write(f"**Further assessment:** {lowest_profit_crop} has the lowest average net profit (₱{crop_summary.loc[lowest_profit_crop,'mean_profit']:,.0f}). Check selling price, harvest loss, and production expenses.")
    if filtered["Net_Profit_PHP"].mean() < 0:
        st.warning("Average profit is negative in the selected data. Review cost and revenue records and consider a farm-specific budget assessment.")
    else:
        st.success("Average profit is positive in the selected records. Continue monitoring expenses, market prices, and crop performance.")
    st.caption("These are data-driven descriptive rules, not guaranteed agronomic advice. Confirm findings with local agricultural experts and real farm records.")

with tab5:
    st.subheader("Dataset")
    st.write(f"Rows in full uploaded dataset: {len(df):,} | Variables: {len(df.columns)}")
    st.dataframe(df, use_container_width=True)
    st.download_button("Download filtered records as CSV", filtered.to_csv(index=False).encode("utf-8"),
                       file_name="farm_filtered_records.csv", mime="text/csv")

st.markdown("---")
st.caption("Academic prototype dashboard | Replace sample data with validated real farm records before drawing research conclusions.")
