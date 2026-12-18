# Multi-Target ETF-Proxy Portfolio Analytics

Browser-based Streamlit application for multi-target ETF-proxy regression using YCharts Daily Total Return Level CSV exports.

## Streamlit Community Cloud

- Main file: `streamlit_app.py`
- Dependencies: `requirements.txt`

After deployment, upload the YCharts CSV inside the app, not to GitHub.

## Features

- Editable table for any number of target funds
- Editable Sector, Style ETF Proxy, or Custom proxy sets
- Separate regression and attribution output for every target
- Common sample across all targets and proxies
- Contribution and p-value colour formatting
- Correlation and VIF diagnostics
- Downloadable multi-target PDF report

## Data privacy

Do not commit YCharts CSV files, holdings, client data, or generated PDF reports to GitHub.
