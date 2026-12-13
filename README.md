# Customer Segmentation & Association Mining Dashboard

Interactive retail analytics dashboard using K-Means clustering and the Apriori algorithm.

## Features
- K-Means clustering with at least 3 configurable customer segments.
- Customer profiles: total spend, purchase frequency, average basket size, unique products, and total quantity.
- Apriori association rules with default minimum support **0.01** and confidence **0.50**.
- Interactive Plotly scatter plot, segment profile chart, association-rule table and lift chart.
- Written business recommendations for each segment and merchandising ideas based on association rules.
- Optional upload of your own transaction CSV.

## Project files
- `app.py` — Streamlit dashboard and analysis
- `data/retail_transactions.csv` — sample transaction data
- `requirements.txt` — Python dependencies

## Run in VS Code
1. Open this folder in VS Code and open Terminal → New Terminal.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Start the dashboard:
   ```bash
   python -m streamlit run app.py
   ```
   If needed, use `py -m streamlit run app.py`.
4. Streamlit opens in your browser, usually at `http://localhost:8501`.

## CSV format
Each row is a product line and must contain:
`transaction_id, customer_id, date, product, quantity, line_total`

Use pseudonymous customer IDs and remove personal information.

## Method
Customer-level purchase features are standardized before K-Means. Apriori converts each transaction into a product basket, discovers frequent itemsets, and creates rules filtered by support and confidence. Lift above 1 indicates a positive association compared with independence.

## Important
The included dataset is synthetic demonstration data, not real customer data. Validate all results on a larger, representative, anonymized dataset before using them for business decisions.
