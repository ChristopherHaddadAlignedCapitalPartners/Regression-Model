import io
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

FREQUENCY_SETTINGS = {
    "Daily": {"periods_per_year": 252, "label": "Daily"},
    "Weekly": {"periods_per_year": 52, "label": "Weekly"},
    "Monthly": {"periods_per_year": 12, "label": "Monthly"},
}

SECTOR_PRESET = {
    "IDU": "Utilities - IDU",
    "IYC": "Consumer Discretionary - IYC",
    "IYE": "Energy - IYE",
    "IYF": "Financials - IYF",
    "IYH": "Health Care - IYH",
    "IYJ": "Industrials - IYJ",
    "IYK": "Consumer Staples - IYK",
    "IYM": "Materials - IYM",
    "IYR": "Real Estate - IYR",
    "IYW": "Technology - IYW",
    "IYZ": "Communication Services - IYZ",
}

STYLE_ETF_PRESET = {
    "IJR": "Small Cap - IJR",
    "MTUM": "Momentum - MTUM",
    "VUG": "Growth / Large Cap - VUG",
    "QUAL": "Quality - QUAL",
    "RPV": "Value - RPV",
    "USMV": "Minimum Volatility - USMV",
}

CANADIAN_FACTOR_PRESET = {
    "^MSCAHDYTRL": "MSCI Canada High Dividend Yield",
    "^MSCALGTRL": "MSCI Canada Large Cap Growth",
    "^MSCALVTRL": "MSCI Canada Large Cap Value",
    "^MSCAMTRL": "MSCI Canada Momentum",
    "^MSCAMVCTRL": "MSCI Canada Minimum Volatility",
    "^MSCAQTRL": "MSCI Canada Quality",
    "^MSCASGTRL": "MSCI Canada Small Cap Growth",
    "^MSCASVTRL": "MSCI Canada Small Cap Value",
}

US_FACTOR_PRESET = {
    "^MSUSHDYTRL": "MSCI USA High Dividend Yield",
    "^MSUSALGTRL": "MSCI USA Large Cap Growth",
    "^MSUSALVTRL": "MSCI USA Large Cap Value",
    "^MSUSAMTRL": "MSCI USA Momentum",
    "^MSUSMVUTRL": "MSCI USA Minimum Volatility",
    "^MSUSAQTRL": "MSCI USA Quality",
    "^MSUSASGTRL": "MSCI USA Small Cap Growth",
    "^MSUSASVTRL": "MSCI USA Small Cap Value",
}

INTERNATIONAL_FACTOR_PRESET = {
    "^MSEFHDYTRL": "MSCI EAFE High Dividend Yield",
    "^MSEFLGTRL": "MSCI EAFE Large Cap Growth",
    "^MSEFLVTRL": "MSCI EAFE Large Cap Value",
    "^MSEAFEMTRL": "MSCI EAFE Momentum",
    "^MSEFMVUTRL": "MSCI EAFE Minimum Volatility",
    "^MSEAFEQTRL": "MSCI EAFE Quality",
    "^MSEFSGTRL": "MSCI EAFE Small Cap Growth",
    "^MSEFSVTRL": "MSCI EAFE Small Cap Value",
}

ALL_REGIONAL_FACTOR_PRESET = {
    **CANADIAN_FACTOR_PRESET,
    **US_FACTOR_PRESET,
    **INTERNATIONAL_FACTOR_PRESET,
}

PRESETS = {
    "Sector ETFs": SECTOR_PRESET,
    "Style ETF Proxies": STYLE_ETF_PRESET,
    "Canadian Factors": CANADIAN_FACTOR_PRESET,
    "U.S. Factors": US_FACTOR_PRESET,
    "International Factors": INTERNATIONAL_FACTOR_PRESET,
    "All Regional Factors": ALL_REGIONAL_FACTOR_PRESET,
    "Custom": {},
}


def infer_frequency(date_index):
    dates = pd.Series(pd.DatetimeIndex(date_index).sort_values().unique())
    if len(dates) < 3:
        raise ValueError("At least three valid dates are required to infer frequency.")
    median_days = dates.diff().dropna().dt.days.median()
    if median_days <= 3:
        return "Daily", median_days
    if median_days <= 10:
        return "Weekly", median_days
    return "Monthly", median_days


def clean_editor_table(table, label):
    cleaned = table.copy()
    cleaned["Ticker"] = cleaned["Ticker"].astype(str).str.strip().str.upper()
    cleaned["Name"] = cleaned["Name"].astype(str).str.strip()
    cleaned = cleaned[
        (cleaned["Ticker"] != "")
        & (cleaned["Ticker"].str.lower() != "nan")
        & (cleaned["Name"] != "")
        & (cleaned["Name"].str.lower() != "nan")
    ]
    if cleaned.empty:
        raise ValueError(f"Add at least one {label} ticker and display name.")
    duplicates = cleaned.loc[
        cleaned["Ticker"].duplicated(keep=False), "Ticker"
    ].unique().tolist()
    if duplicates:
        raise ValueError(
            f"Duplicate {label} tickers are not allowed: " + ", ".join(duplicates)
        )
    return dict(zip(cleaned["Ticker"], cleaned["Name"]))


def load_ycharts_file(uploaded_file):
    raw = pd.read_csv(uploaded_file, skiprows=6)
    required_metadata = ["Symbol", "Name", "Metric"]
    missing = [column for column in required_metadata if column not in raw.columns]
    if missing:
        raise ValueError("The time-series CSV is missing: " + ", ".join(missing))
    df = raw.set_index("Symbol").drop(columns=["Name", "Metric"]).T
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.loc[df.index.notna()].sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if df.empty:
        raise ValueError("No valid time-series dates or prices were found in the CSV.")
    return df


def read_available_series(uploaded_file):
    """Return exact CSV symbols and readable names without changing identifiers."""
    uploaded_file.seek(0)
    raw = pd.read_csv(uploaded_file, skiprows=6)
    uploaded_file.seek(0)
    required_metadata = ["Symbol", "Name", "Metric"]
    missing = [column for column in required_metadata if column not in raw.columns]
    if missing:
        raise ValueError("The time-series CSV is missing: " + ", ".join(missing))
    available = raw[required_metadata].copy()
    available["Symbol"] = available["Symbol"].astype(str).str.strip()
    available["Name"] = available["Name"].astype(str).str.strip()
    available = available[available["Symbol"] != ""]
    available = available.drop_duplicates(subset=["Symbol"], keep="first")
    symbol_name_map = dict(zip(available["Symbol"], available["Name"]))
    return available["Symbol"].tolist(), symbol_name_map


def calculate_common_returns(
    df, target_map, proxy_map, selection_mode, horizon_years,
    periods_per_year, custom_start=None, custom_end=None
):
    target_cols = list(target_map)
    proxy_cols = list(proxy_map)
    required_cols = target_cols + proxy_cols
    overlap = sorted(set(target_cols).intersection(proxy_cols))
    if overlap:
        raise ValueError(
            "A ticker cannot be both a target and a reference series: "
            + ", ".join(overlap)
        )
    missing = [ticker for ticker in required_cols if ticker not in df.columns]
    if missing:
        raise KeyError(
            "These symbols were not found in the CSV: "
            + ", ".join(missing)
            + ". A YCharts webpage symbol may differ from the exact Symbol stored in the downloaded CSV "
            + "(for example, CIG11012 may appear as M:CIG11012.TO). Select the exact symbol from the "
            + "uploaded-file dropdown or check the CSV Symbol field."
        )

    return_series = {}
    history_rows = []
    for ticker in required_cols:
        prices = df[ticker].dropna().sort_index()
        ticker_returns = prices.pct_change(fill_method=None)
        return_series[ticker] = ticker_returns
        history_rows.append(
            {
                "Ticker": ticker,
                "Display Name": target_map.get(ticker, proxy_map.get(ticker, ticker)),
                "Type": "Target" if ticker in target_map else "Reference Series",
                "First Valid Return": ticker_returns.first_valid_index(),
                "Valid Return Count": int(ticker_returns.count()),
            }
        )

    all_returns = pd.concat(return_series, axis=1, sort=False).sort_index()
    all_returns.columns = required_cols
    common_returns = all_returns[required_cols].dropna().sort_index()
    minimum_model_obs = len(proxy_cols) + 2

    if selection_mode == "Custom date range":
        if custom_start is None or custom_end is None:
            raise ValueError("Select both a From date and a To date.")
        start_timestamp = pd.Timestamp(custom_start)
        end_timestamp = pd.Timestamp(custom_end)
        if start_timestamp > end_timestamp:
            raise ValueError("The From date must be earlier than or equal to the To date.")
        selected_returns = common_returns.loc[
            (common_returns.index >= start_timestamp)
            & (common_returns.index <= end_timestamp)
        ].copy()
        if selected_returns.empty:
            raise ValueError("No complete observations were found inside the selected date range.")
        if len(selected_returns) < minimum_model_obs:
            raise ValueError(
                f"The selected date range contains only {len(selected_returns)} complete observations "
                f"for {len(proxy_cols)} reference series. Use at least {minimum_model_obs} observations "
                "by widening the dates or selecting fewer reference series."
            )
        return selected_returns, pd.DataFrame(history_rows)

    required_obs = horizon_years * periods_per_year
    if required_obs < minimum_model_obs:
        raise ValueError(
            f"The selected {horizon_years}Y horizon provides only {required_obs} observations "
            f"for {len(proxy_cols)} reference series. Use at least {minimum_model_obs} observations "
            "by choosing a longer horizon, a higher-frequency export, or fewer reference series."
        )
    if len(common_returns) < required_obs:
        raise ValueError(
            f"Insufficient common history for {horizon_years}Y at this frequency. "
            f"Required: {required_obs}; available: {len(common_returns)}."
        )
    return common_returns.tail(required_obs).copy(), pd.DataFrame(history_rows)


def hac_maxlags_for_frequency(periods_per_year):
    if periods_per_year == 252:
        return 5
    if periods_per_year == 52:
        return 4
    return 3


def run_target_models(returns, target_map, proxy_map, periods_per_year):
    proxy_cols = list(proxy_map)
    x = sm.add_constant(returns[proxy_cols], has_constant="add")
    sample_start = returns.index.min()
    sample_end = returns.index.max()
    results = {}

    for target_ticker, target_name in target_map.items():
        conventional_model = sm.OLS(returns[target_ticker], x).fit()
        hac_lags = hac_maxlags_for_frequency(periods_per_year)
        model = conventional_model.get_robustcov_results(
            cov_type="HAC",
            maxlags=hac_lags,
            use_t=True,
        )
        parameter_names = conventional_model.model.exog_names
        coefficients = pd.Series(model.params, index=parameter_names)
        standard_errors = pd.Series(model.bse, index=parameter_names)
        t_statistics = pd.Series(model.tvalues, index=parameter_names)
        p_values = pd.Series(model.pvalues, index=parameter_names)
        rows = []
        total_proxy_contribution = 0.0
        for proxy in proxy_cols:
            contribution = (coefficients[proxy] * returns[proxy]).sum()
            total_proxy_contribution += contribution
            rows.append(
                {
                    "Component": proxy_map[proxy],
                    "Coefficient": coefficients[proxy],
                    "Standard Error": standard_errors[proxy],
                    "T-Statistic": t_statistics[proxy],
                    "P-Value": p_values[proxy],
                    "Total Return": (1 + returns[proxy]).prod() - 1,
                    "Annualized Return": (
                        (1 + returns[proxy]).prod()
                        ** (periods_per_year / len(returns))
                        - 1
                    ),
                    "Estimated Contribution": contribution,
                }
            )

        periodic_alpha = coefficients["const"]
        annualized_alpha = periodic_alpha * periods_per_year
        alpha_contribution = periodic_alpha * len(returns)
        rows.append(
            {
                "Component": "Regression Intercept",
                "Coefficient": periodic_alpha,
                "Standard Error": standard_errors["const"],
                "T-Statistic": t_statistics["const"],
                "P-Value": p_values["const"],
                "Total Return": np.nan,
                "Annualized Return": annualized_alpha,
                "Estimated Contribution": alpha_contribution,
            }
        )

        attribution = pd.DataFrame(rows)
        proxy_mask = attribution["Component"] != "Regression Intercept"
        attribution.loc[proxy_mask, "Total Return Rank"] = (
            attribution.loc[proxy_mask, "Total Return"]
            .rank(ascending=False, method="dense")
        )
        attribution.loc[proxy_mask, "Contribution Rank"] = (
            attribution.loc[proxy_mask, "Estimated Contribution"]
            .rank(ascending=False, method="dense")
        )
        attribution.loc[proxy_mask, "Rank Difference"] = (
            attribution.loc[proxy_mask, "Total Return Rank"]
            - attribution.loc[proxy_mask, "Contribution Rank"]
        )

        residual_volatility = model.resid.std(ddof=1) * np.sqrt(periods_per_year)
        summary = pd.DataFrame(
            {
                "Metric": [
                    "Target Ticker",
                    "Observations",
                    "R-Squared",
                    "Adjusted R-Squared",
                    "Annualized Regression Intercept",
                    "Residual Volatility",
                    "F Statistic",
                    "Residual Degrees of Freedom",
                    "Inference Method",
                    "HAC Maximum Lags",
                    "Sample Start",
                    "Sample End",
                ],
                "Value": [
                    target_ticker,
                    int(model.nobs),
                    model.rsquared,
                    model.rsquared_adj,
                    annualized_alpha,
                    residual_volatility,
                    model.fvalue,
                    model.df_resid,
                    "HAC / Newey-West",
                    hac_lags,
                    sample_start.strftime("%Y-%m-%d"),
                    sample_end.strftime("%Y-%m-%d"),
                ],
            }
        )

        fund_compounded_return = (1 + returns[target_ticker]).prod() - 1
        fund_arithmetic_return = returns[target_ticker].sum()
        total_fitted_contribution = total_proxy_contribution + alpha_contribution
        reconciliation = pd.DataFrame(
            {
                "Metric": [
                    "Compounded Target Return",
                    "Arithmetic Target Return",
                    "Reference-Series Contributions",
                    "Intercept Contribution",
                    "Total Estimated Contribution",
                    "Reconciliation Difference",
                ],
                "Value": [
                    fund_compounded_return,
                    fund_arithmetic_return,
                    total_proxy_contribution,
                    alpha_contribution,
                    total_fitted_contribution,
                    fund_arithmetic_return - total_fitted_contribution,
                ],
            }
        )

        results[target_name] = {
            "ticker": target_ticker,
            "name": target_name,
            "model": model,
            "conventional_model": conventional_model,
            "hac_lags": hac_lags,
            "attribution": attribution,
            "summary": summary,
            "reconciliation": reconciliation,
        }

    correlation_cols = list(target_map.keys()) + proxy_cols
    corr_matrix = returns[correlation_cols].corr()
    correlation_labels = {**target_map, **proxy_map}
    corr_matrix = corr_matrix.rename(
        index=correlation_labels,
        columns=correlation_labels,
    )
    vif_data = pd.DataFrame(
        {
            "Reference Ticker": proxy_cols,
            "Reference Name": [proxy_map[ticker] for ticker in proxy_cols],
            "VIF": [
                variance_inflation_factor(returns[proxy_cols].values, position)
                for position in range(len(proxy_cols))
            ],
        }
    )
    vif_data["Interpretation"] = vif_data["VIF"].map(
        lambda value: "Excellent"
        if value < 2
        else "Good"
        if value < 5
        else "Moderate Multicollinearity"
        if value < 10
        else "High Multicollinearity"
    )
    return results, corr_matrix, vif_data


def style_attribution(attribution):
    def contribution_color(value):
        if pd.isna(value):
            return ""
        if value > 0:
            return "background-color:#C6EFCE;color:#006100"
        if value < 0:
            return "background-color:#FFC7CE;color:#9C0006"
        return ""

    def pvalue_color(value):
        if pd.isna(value):
            return ""
        if value < 0.05:
            return "background-color:#C6EFCE;color:#006100"
        return "background-color:#FFEB9C;color:#000000"

    def rank_difference_color(value):
        if pd.isna(value):
            return ""
        if value > 0:
            return "background-color:#C6EFCE;color:#006100"
        if value < 0:
            return "background-color:#FFC7CE;color:#9C0006"
        return "background-color:#FFEB9C;color:#000000"

    return (
        attribution.style
        .map(contribution_color, subset=["Estimated Contribution"])
        .map(pvalue_color, subset=["P-Value"])
        .map(rank_difference_color, subset=["Rank Difference"])
        .format(
            {
                "Coefficient": "{:.4f}",
                "Standard Error": "{:.3f}",
                "T-Statistic": "{:.3f}",
                "P-Value": lambda value: "<0.0001" if pd.notna(value) and value < 0.0001 else ("" if pd.isna(value) else f"{value:.4f}"),
                "Total Return": "{:.2%}",
                "Annualized Return": "{:.2%}",
                "Estimated Contribution": "{:.2%}",
                "Total Return Rank": "{:.0f}",
                "Contribution Rank": "{:.0f}",
                "Rank Difference": "{:.0f}",
            },
            na_rep="",
        )
    )


def format_summary(summary):
    result = summary.copy()

    def format_row(row):
        metric, value = row["Metric"], row["Value"]
        if metric in ["Target Ticker", "Inference Method", "Sample Start", "Sample End"]:
            return str(value)
        if metric in ["Observations", "HAC Maximum Lags"]:
            return f"{int(value)}"
        if metric in ["R-Squared", "Adjusted R-Squared", "F Statistic"]:
            return f"{float(value):.4f}"
        if metric in ["Annualized Regression Intercept", "Residual Volatility"]:
            return f"{float(value):.2%}"
        if metric == "Residual Degrees of Freedom":
            return f"{float(value):.0f}"
        return str(value)

    result["Value"] = result.apply(format_row, axis=1)
    return result


def format_attribution_for_pdf(attribution):
    result = attribution.copy()
    result["Coefficient"] = result["Coefficient"].map(
        lambda value: "" if pd.isna(value) else f"{value:.4f}"
    )
    for column in ["Standard Error", "T-Statistic"]:
        result[column] = result[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.3f}"
        )
    result["P-Value"] = result["P-Value"].map(
        lambda value: ""
        if pd.isna(value)
        else ("<0.0001" if value < 0.0001 else f"{value:.4f}")
    )
    for column in ["Total Return", "Annualized Return", "Estimated Contribution"]:
        result[column] = result[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.2%}"
        )
    for column in ["Total Return Rank", "Contribution Rank", "Rank Difference"]:
        result[column] = result[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.0f}"
        )
    return result


def add_table_page(pdf, dataframe, title, figure_size=(14, 8.5), font_size=8, source_attribution=None):
    fig, ax = plt.subplots(figsize=figure_size)
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", color="#1F4E79", pad=20)
    table = ax.table(
        cellText=dataframe.values,
        colLabels=dataframe.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.5)
    table.auto_set_column_width(col=list(range(len(dataframe.columns))))
    for column_number in range(len(dataframe.columns)):
        table[0, column_number].set_facecolor("#5B9BD5")
        table[0, column_number].set_text_props(color="white", fontweight="bold")
    p_value_col = list(dataframe.columns).index("P-Value") if "P-Value" in dataframe.columns else None
    contribution_col = list(dataframe.columns).index("Estimated Contribution") if "Estimated Contribution" in dataframe.columns else None
    rank_difference_col = list(dataframe.columns).index("Rank Difference") if "Rank Difference" in dataframe.columns else None
    for row_number in range(1, len(dataframe) + 1):
        base_color = "#F2F6FC" if row_number % 2 == 0 else "white"
        for column_number in range(len(dataframe.columns)):
            table[row_number, column_number].set_facecolor(base_color)
            table[row_number, column_number].set_edgecolor("#BFBFBF")
        if source_attribution is not None:
            if p_value_col is not None:
                p_value = source_attribution.iloc[row_number - 1]["P-Value"]
                table[row_number, p_value_col].set_facecolor("#C6EFCE" if p_value < 0.05 else "#FFEB9C")
            if contribution_col is not None:
                contribution = source_attribution.iloc[row_number - 1]["Estimated Contribution"]
                if contribution > 0:
                    table[row_number, contribution_col].set_facecolor("#C6EFCE")
                elif contribution < 0:
                    table[row_number, contribution_col].set_facecolor("#FFC7CE")
            if rank_difference_col is not None:
                rank_difference = source_attribution.iloc[row_number - 1]["Rank Difference"]
                if pd.notna(rank_difference):
                    if rank_difference > 0:
                        table[row_number, rank_difference_col].set_facecolor("#C6EFCE")
                    elif rank_difference < 0:
                        table[row_number, rank_difference_col].set_facecolor("#FFC7CE")
                    else:
                        table[row_number, rank_difference_col].set_facecolor("#FFEB9C")
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_summary_reconciliation_page(pdf, target_name, target_ticker, summary_df, reconciliation_df):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
    fig.suptitle(
        f"{target_name} ({target_ticker})",
        fontsize=18,
        fontweight="bold",
        color="#1F4E79",
        y=0.97,
    )
    for axis, title, dataframe in [
        (axes[0], "Model Summary", summary_df),
        (axes[1], "Return Reconciliation", reconciliation_df),
    ]:
        axis.axis("off")
        axis.set_title(title, fontsize=14, fontweight="bold", color="#1F4E79", pad=12)
        table = axis.table(
            cellText=dataframe.values,
            colLabels=dataframe.columns,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.45)
        table.auto_set_column_width(col=list(range(len(dataframe.columns))))
        for column_number in range(len(dataframe.columns)):
            table[0, column_number].set_facecolor("#5B9BD5")
            table[0, column_number].set_text_props(color="white", fontweight="bold")
            table[0, column_number].set_edgecolor("#BFBFBF")
        for row_number in range(1, len(dataframe) + 1):
            row_color = "#F2F6FC" if row_number % 2 == 0 else "white"
            for column_number in range(len(dataframe.columns)):
                table[row_number, column_number].set_facecolor(row_color)
                table[row_number, column_number].set_edgecolor("#BFBFBF")
    plt.subplots_adjust(top=0.91, bottom=0.06, hspace=0.18)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def create_pdf(
    results, returns, corr_matrix, vif_data, history, horizon_years,
    frequency_name, generated_at, selection_mode
):
    buffer = io.BytesIO()
    sample_start = returns.index.min()
    sample_end = returns.index.max()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.72, "Multi-Target Regression Analysis", ha="center", fontsize=22, fontweight="bold", color="#1F4E79")
        fig.text(0.5, 0.62, f"Data Frequency: {frequency_name}", ha="center", fontsize=13)
        period_description = (
            f"Rolling Horizon: {horizon_years}Y"
            if selection_mode == "Rolling horizon"
            else f"Custom Date Range: {sample_start:%Y-%m-%d} to {sample_end:%Y-%m-%d}"
        )
        fig.text(0.5, 0.56, period_description, ha="center", fontsize=13)
        fig.text(0.5, 0.50, f"Observations: {len(returns)}", ha="center", fontsize=13)
        fig.text(0.5, 0.44, f"Common Sample: {sample_start:%Y-%m-%d} to {sample_end:%Y-%m-%d}", ha="center", fontsize=13)
        fig.text(0.5, 0.37, "Targets: " + ", ".join(results.keys()), ha="center", fontsize=10, color="#666666")
        fig.text(0.5, 0.32, "Inference: HAC / Newey-West robust standard errors", ha="center", fontsize=10, color="#666666")
        fig.text(0.5, 0.27, f"Generated: {generated_at:%d %b %Y}", ha="center", fontsize=10, color="#666666")
        plt.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for target_name, result in results.items():
            add_table_page(
                pdf,
                format_attribution_for_pdf(result["attribution"]),
                f"{target_name} ({result['ticker']}) - Regression Attribution",
                figure_size=(18, 8.5),
                font_size=6.5,
                source_attribution=result["attribution"],
            )

        for target_name, result in results.items():
            reconciliation_pdf = result["reconciliation"].copy()
            reconciliation_pdf["Value"] = reconciliation_pdf["Value"].map(lambda value: f"{value:.2%}")
            add_summary_reconciliation_page(
                pdf,
                target_name,
                result["ticker"],
                format_summary(result["summary"]),
                reconciliation_pdf,
            )

        for target_name, result in results.items():
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.5, 0.96, f"{target_name} ({result['ticker']}) - OLS Regression with HAC Inference", ha="center", va="top", fontsize=16, fontweight="bold", color="#1F4E79")
            fig.text(0.03, 0.91, result["model"].summary().as_text(), ha="left", va="top", fontsize=7, family="monospace")
            plt.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 10))
        image = ax.imshow(corr_matrix.values, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_matrix.columns)), labels=corr_matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr_matrix.index)), labels=corr_matrix.index)
        for row_number in range(len(corr_matrix.index)):
            for column_number in range(len(corr_matrix.columns)):
                ax.text(column_number, row_number, f"{corr_matrix.iloc[row_number, column_number]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title("Target and Reference-Series Correlation Matrix", fontsize=16, fontweight="bold", color="#1F4E79", pad=20)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        vif_pdf = vif_data.copy()
        vif_pdf["VIF"] = vif_pdf["VIF"].map(lambda value: f"{value:.2f}")
        add_table_page(pdf, vif_pdf, "Variance Inflation Factors", (8.5, 11), 9)

        history_pdf = history.copy()
        history_pdf["First Valid Return"] = history_pdf["First Valid Return"].map(
            lambda value: "" if pd.isna(value) else value.strftime("%Y-%m-%d")
        )
        add_table_page(pdf, history_pdf, "Data History", (11, 8.5), 8)

    buffer.seek(0)
    return buffer.getvalue()


st.set_page_config(
    page_title="Multi-Target Regression Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        min-width: 430px;
        max-width: 430px;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 430px;
    }
    @media (max-width: 900px) {
        [data-testid="stSidebar"] {
            min-width: 340px;
            max-width: 340px;
        }
        [data-testid="stSidebar"] > div:first-child {
            width: 340px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Multi-Target Regression Analytics")
st.caption(
    "Upload time-series data containing dates and price/index levels for every target and reference series. "
    "The app calculates returns, runs one regression per target, and produces a PDF report."
)

with st.sidebar:
    st.header("Analysis Settings")
    uploaded_file = st.file_uploader(
        "Upload time-series CSV with dates and price/index levels for all targets and reference series",
        type=["csv"],
        help="Expected format: a YCharts time-series export containing Symbol, Name, Metric, and date columns. Include every target and preset/custom reference ticker.",
    )
    frequency_choice = st.selectbox(
        "Data Frequency",
        ["Auto-detect", "Daily", "Weekly", "Monthly"],
        help="Auto-detect uses the median spacing between valid dates. Choose the frequency manually if the export is irregular.",
    )
    selection_mode = st.radio(
        "Analysis Period Method",
        ["Rolling horizon", "Custom date range"],
        help=(
            "Rolling horizon uses the latest 1, 3, 5, or 10 years of complete observations. "
            "Custom date range uses all complete observations between the selected From and To dates."
        ),
    )

    horizon_years = 1
    custom_start = None
    custom_end = None

    if selection_mode == "Rolling horizon":
        horizon_years = st.selectbox(
            "Analysis Horizon",
            [1, 3, 5, 10],
            format_func=lambda value: f"{value} Year" if value == 1 else f"{value} Years",
        )
    else:
        default_end = datetime.now().date()
        default_start = default_end.replace(year=default_end.year - 1)
        if uploaded_file is not None:
            try:
                uploaded_file.seek(0)
                preview_df = load_ycharts_file(uploaded_file)
                uploaded_file.seek(0)
                available_start = preview_df.index.min().date()
                available_end = preview_df.index.max().date()
                default_start = available_start
                default_end = available_end
                st.caption(
                    f"Dates available in uploaded file: {available_start:%Y-%m-%d} "
                    f"to {available_end:%Y-%m-%d}"
                )
            except Exception:
                uploaded_file.seek(0)
        custom_start = st.date_input("From date", value=default_start)
        custom_end = st.date_input("To date", value=default_end)

    st.subheader("Targets")
    st.caption(
        "Select exact symbols from the uploaded CSV or type symbols manually. "
        "The symbol shown on a YCharts webpage may differ from the Symbol stored in the downloaded file "
        "(for example, CIG11012 may appear as M:CIG11012.TO)."
    )

    available_symbols = []
    available_name_map = {}
    if uploaded_file is not None:
        try:
            available_symbols, available_name_map = read_available_series(uploaded_file)
        except Exception as target_list_error:
            st.warning(f"Could not read the uploaded-file symbol list: {target_list_error}")

    selected_target_symbols = st.multiselect(
        "Select target symbols from uploaded CSV",
        options=available_symbols,
        help=(
            "This list uses the exact Symbol values in the uploaded file, which avoids differences "
            "between YCharts webpage identifiers and CSV identifiers."
        ),
        placeholder="Upload a CSV, then select one or more target symbols",
    )

    if selected_target_symbols:
        selected_target_names = pd.DataFrame(
            {
                "Ticker": selected_target_symbols,
                "Name": [
                    available_name_map.get(symbol, symbol)
                    for symbol in selected_target_symbols
                ],
            }
        )
        st.caption("Edit the display names for dropdown-selected targets if desired.")
        selected_target_table = st.data_editor(
            selected_target_names,
            hide_index=True,
            width="stretch",
            key="selected_target_name_editor",
            disabled=["Ticker"],
            column_config={
                "Ticker": st.column_config.TextColumn("Selected CSV Symbol"),
                "Name": st.column_config.TextColumn("Display Name", required=True),
            },
        )
    else:
        selected_target_table = pd.DataFrame(columns=["Ticker", "Name"])

    st.caption(
        "Optional manual entry: enter the exact CSV symbol and the display name you want shown "
        "in the dashboard and PDF if the target is not selected above."
    )
    manual_target_table = st.data_editor(
        pd.DataFrame({"Ticker": [""], "Name": [""]}),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key="manual_target_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Manually Entered Target Symbol"),
            "Name": st.column_config.TextColumn("Display Name"),
        },
    )

    target_table = pd.concat(
        [selected_target_table, manual_target_table],
        ignore_index=True,
    )

    st.subheader("Reference Series")
    st.caption(
        "Use a preset, select exact reference symbols from the uploaded CSV, or enter exact CSV symbols "
        "and display names manually. Preset rows remain editable."
    )

    preset_name = st.selectbox(
        "Starting Reference-Series Preset",
        list(PRESETS.keys()),
    )
    preset = PRESETS[preset_name]
    preset_table = pd.DataFrame(
        {"Ticker": list(preset.keys()), "Name": list(preset.values())}
    )
    if preset_table.empty:
        preset_table = pd.DataFrame(columns=["Ticker", "Name"])
    else:
        st.caption(
            "Preset reference series: edit symbols or display names, delete rows, or add rows. "
            "Equal-weighted and broad regional market indices are excluded from the regional presets."
        )
        preset_table = st.data_editor(
            preset_table,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key=f"preset_reference_editor_{preset_name}",
            column_config={
                "Ticker": st.column_config.TextColumn("Preset Reference Symbol"),
                "Name": st.column_config.TextColumn("Display Name"),
            },
        )

    selected_reference_symbols = st.multiselect(
        "Select additional reference symbols from uploaded CSV",
        options=available_symbols,
        help=(
            "This dropdown uses the exact Symbol values stored in the uploaded CSV. "
            "Do not select a target symbol as a reference series."
        ),
        placeholder="Select one or more exact CSV symbols",
        key="reference_symbol_selector",
    )

    if selected_reference_symbols:
        selected_reference_names = pd.DataFrame(
            {
                "Ticker": selected_reference_symbols,
                "Name": [
                    available_name_map.get(symbol, symbol)
                    for symbol in selected_reference_symbols
                ],
            }
        )
        st.caption(
            "Edit the display names for dropdown-selected reference series if desired."
        )
        selected_reference_table = st.data_editor(
            selected_reference_names,
            hide_index=True,
            width="stretch",
            key="selected_reference_name_editor",
            disabled=["Ticker"],
            column_config={
                "Ticker": st.column_config.TextColumn("Selected CSV Symbol"),
                "Name": st.column_config.TextColumn("Display Name", required=True),
            },
        )
    else:
        selected_reference_table = pd.DataFrame(columns=["Ticker", "Name"])

    st.caption(
        "Optional manual entry: enter the exact CSV symbol and the display name you want shown "
        "in the dashboard and PDF for each additional reference series."
    )
    manual_reference_table = st.data_editor(
        pd.DataFrame({"Ticker": [""], "Name": [""]}),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key="manual_reference_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Manually Entered Reference Symbol"),
            "Name": st.column_config.TextColumn("Display Name"),
        },
    )

    proxy_table = pd.concat(
        [preset_table, selected_reference_table, manual_reference_table],
        ignore_index=True,
    )

    run_analysis = st.button("Run Analysis", type="primary", use_container_width=True)

if "analysis" not in st.session_state:
    st.session_state.analysis = None
    st.session_state.pdf_bytes = None
    st.session_state.pdf_filename = None

if run_analysis:
    try:
        if uploaded_file is None:
            raise ValueError("Upload a time-series CSV before running the analysis.")
        target_map = clean_editor_table(target_table, "target")
        proxy_map = clean_editor_table(proxy_table, "reference-series")

        with st.spinner("Running target regressions and creating the PDF..."):
            source_df = load_ycharts_file(uploaded_file)
            inferred_frequency, median_days = infer_frequency(source_df.index)
            selected_frequency = inferred_frequency if frequency_choice == "Auto-detect" else frequency_choice
            periods_per_year = FREQUENCY_SETTINGS[selected_frequency]["periods_per_year"]
            returns, history = calculate_common_returns(
                source_df,
                target_map,
                proxy_map,
                selection_mode,
                horizon_years,
                periods_per_year,
                custom_start,
                custom_end,
            )
            results, corr_matrix, vif_data = run_target_models(
                returns, target_map, proxy_map, periods_per_year
            )
            generated_at = datetime.now()
            pdf_bytes = create_pdf(
                results,
                returns,
                corr_matrix,
                vif_data,
                history,
                horizon_years,
                selected_frequency,
                generated_at,
                selection_mode,
            )
            pdf_filename = f"Regression_{generated_at.strftime('%d%b%Y')}.pdf"

        st.session_state.analysis = {
            "results": results,
            "returns": returns,
            "history": history,
            "correlation": corr_matrix,
            "vif": vif_data,
            "horizon_years": horizon_years,
            "frequency": selected_frequency,
            "inferred_frequency": inferred_frequency,
            "median_days": median_days,
            "generated_at": generated_at,
            "selection_mode": selection_mode,
        }
        st.session_state.pdf_bytes = pdf_bytes
        st.session_state.pdf_filename = pdf_filename
        st.success("Analysis completed successfully.")
    except Exception as error:
        st.session_state.analysis = None
        st.session_state.pdf_bytes = None
        st.session_state.pdf_filename = None
        st.error(str(error))

analysis = st.session_state.analysis
if analysis is None:
    st.info("Upload a CSV, define targets and reference series, then click Run Analysis.")
else:
    results = analysis["results"]
    returns = analysis["returns"]
    if frequency_choice == "Auto-detect":
        st.info(
            f"Auto-detected frequency: {analysis['frequency']} "
            f"(median date spacing: {analysis['median_days']:.1f} days)."
        )
    st.caption(
        f"Frequency: {analysis['frequency']} | Common sample: "
        f"{returns.index.min():%Y-%m-%d} to {returns.index.max():%Y-%m-%d} | "
        f"Observations: {len(returns)} | Targets: {len(results)} | "
        f"Period Method: {analysis['selection_mode']} | "
        f"Generated: {analysis['generated_at']:%d %b %Y}"
    )

    target_names = list(results.keys())
    tabs = st.tabs(target_names + ["Shared Diagnostics", "Data History"])

    for tab, target_name in zip(tabs[: len(target_names)], target_names):
        result = results[target_name]
        with tab:
            summary_lookup = result["summary"].set_index("Metric")["Value"]
            reconciliation_lookup = result["reconciliation"].set_index("Metric")["Value"]
            metric_columns = st.columns(4)
            metric_columns[0].metric(
                "Compounded Target Return",
                f"{float(reconciliation_lookup['Compounded Target Return']):.2%}",
            )
            metric_columns[1].metric("R-Squared", f"{float(summary_lookup['R-Squared']):.2%}")
            metric_columns[2].metric("Adjusted R-Squared", f"{float(summary_lookup['Adjusted R-Squared']):.2%}")
            metric_columns[3].metric("Residual Volatility", f"{float(summary_lookup['Residual Volatility']):.2%}")

            st.subheader(f"{target_name} Regression Attribution")
            st.caption(
                "Coefficient is the regression coefficient for each reference series. On the Regression Intercept row, "
                "Coefficient is the intercept for one data period (one day, week, or month). Total Return is the "
                "compounded return over the selected sample. Annualized Return converts that compounded return to "
                "an annual rate using 252 daily, 52 weekly, or 12 monthly periods. On the intercept row, Annualized "
                "Return is the annualized regression intercept. Standard Error, T-Statistic, and P-Value use "
                "HAC/Newey-West inference. Coefficients, fitted returns, contributions, and R-Squared are unchanged."
            )
            st.dataframe(style_attribution(result["attribution"]), hide_index=True, width="stretch")

            contributions = (
                result["attribution"]
                .query("Component != 'Regression Intercept'")
                .set_index("Component")["Estimated Contribution"]
                .sort_values()
            )
            st.subheader("Estimated Return Contributions")
            st.bar_chart(contributions)

            left, right = st.columns(2)
            with left:
                st.subheader("Model Summary")
                st.dataframe(format_summary(result["summary"]), hide_index=True, width="stretch")
            with right:
                st.subheader("Return Reconciliation")
                reconciliation_display = result["reconciliation"].copy()
                reconciliation_display["Value"] = reconciliation_display["Value"].map(lambda value: f"{value:.2%}")
                st.dataframe(reconciliation_display, hide_index=True, width="stretch")

            with st.expander("Full OLS Regression"):
                st.code(result["model"].summary().as_text(), language=None)

    with tabs[-2]:
        st.subheader("Target and Reference-Series Correlation Matrix")
        st.dataframe(
            analysis["correlation"].style.background_gradient(cmap="RdYlGn", vmin=-1, vmax=1).format("{:.2f}"),
            width="stretch",
        )
        st.subheader("Variance Inflation Factors")
        st.dataframe(analysis["vif"].style.format({"VIF": "{:.2f}"}), hide_index=True, width="stretch")

    with tabs[-1]:
        st.subheader("Available Data History")
        st.dataframe(analysis["history"], hide_index=True, width="stretch")

    st.download_button(
        "Download Regression PDF Report",
        data=st.session_state.pdf_bytes,
        file_name=st.session_state.pdf_filename,
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
