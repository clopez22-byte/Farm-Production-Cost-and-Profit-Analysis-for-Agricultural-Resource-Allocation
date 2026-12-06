# Farm Production Cost & Profit Analytics Dashboard

Interactive Streamlit dashboard for a farm data mining project. It includes:
- Dashboard filters for crop, location, season, and year
- Overview cards and charts for costs, sales, and profit
- Expense category analysis and crop comparisons
- Regression model to predict net profit with MAE, RMSE, and R²
- K-Means clustering for farm performance groups
- Data-informed rule-based recommendations
- Dataset viewer and filtered CSV download

## Run on GitHub Codespaces or locally

1. Upload `app.py`, `requirements.txt`, and `farm_production_cost_profit_500_records.csv` to the same GitHub repository folder.
2. Open the repository in GitHub Codespaces (or use Python locally).
3. In the terminal, install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the dashboard:

   ```bash
   streamlit run app.py
   ```

5. Codespaces will show a forwarded port. Open the Streamlit port in the browser.

## Deploy on Streamlit Community Cloud

1. Push these files to a GitHub repository.
2. Visit https://share.streamlit.io/
3. Choose the repository, branch, and `app.py` as the main file.
4. Deploy the app.

## Dataset note

The provided 500-record dataset is synthetic sample data for prototype and learning use. It is not official PSA or FAOSTAT data. Use validated real farm records for actual research findings. The model metrics are demo evaluation results and may be optimistic because synthetic targets can be mathematically related to the inputs.
