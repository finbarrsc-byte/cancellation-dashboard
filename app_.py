# ============================================================
# SECTION 1 — IMPORTS & SETUP
# ============================================================
import re
import numpy as np
import pandas as pd
import panel as pn
import holoviews as hv
import hvplot.pandas  # noqa: registers the .hvplot accessor on DataFrames
from bokeh.models import NumeralTickFormatter

pn.extension(theme="dark")
hv.extension('bokeh')

# Consistent red/black styling with number formatting applied ONCE
hv.opts.defaults(
    hv.opts.Bars(
        bgcolor='black',
        color='#E53935',
        fontsize={'title': 12, 'labels': 10, 'ticks': 9},
        backend_opts={
            "xaxis.axis_label_text_color": "white",
            "yaxis.axis_label_text_color": "white",
            "xaxis.major_label_text_color": "white",
            "yaxis.major_label_text_color": "white",
            "title.text_color": "white",
            "xaxis.formatter": NumeralTickFormatter(format="0.0a"),
        },
    ),
    hv.opts.Curve(
        bgcolor='black',
        color='#E53935',
        line_width=2,
        fontsize={'title': 12, 'labels': 10, 'ticks': 9},
        backend_opts={
            "xaxis.axis_label_text_color": "white",
            "yaxis.axis_label_text_color": "white",
            "xaxis.major_label_text_color": "white",
            "yaxis.major_label_text_color": "white",
            "title.text_color": "white",
        },
    ),
)

ALL_LABEL = 'All'


# ============================================================
# SECTION 2 — DATA PREP
# ============================================================
df = pd.read_parquet("cleaned_online_retail_II.parquet")
data = df.copy()

# Global exclusion of non-product & administrative entries
EXCLUDED_DESCRIPTIONS = {
    "Manual",
    "Discount",
    "POSTAGE",
    "CRUK Commission",
    "Adjustment by john on 26/01/2010 17",
    "This is a test product.",
}

if 'Description' in data.columns:
    data = data[
        ~data['Description'].astype(str).str.strip().isin(EXCLUDED_DESCRIPTIONS)
    ].copy()

    data['Description_Clean'] = (
        data['Description'].astype(str)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)
        .str.title()
    )

# Cancellation flag & derived quantity/value columns
data['Is_Cancelled'] = data['Quantity'] < 0
data['Cancelled_Qty'] = np.where(data['Is_Cancelled'], data['Quantity'].abs(), 0)
data['Line_Value'] = data['Quantity'] * data['Price']
data['Cancelled_Value'] = np.where(
    data['Is_Cancelled'], data['Quantity'].abs() * data['Price'], 0.0
)

# Month/Year selection lookup (replaces heavy date range slider)
data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'])
data['MonthYear'] = data['InvoiceDate'].dt.to_period('M').astype(str)

month_lookup = (
    data.assign(Display=data['InvoiceDate'].dt.strftime('%m/%y'))
    [['MonthYear', 'Display']]
    .drop_duplicates()
)
month_options = month_lookup['Display'].tolist()
display_to_period = dict(zip(month_lookup['Display'], month_lookup['MonthYear']))

# Categorical dtypes for speed
for col in ['Country', 'StockCode', 'Customer ID']:
    if col in data.columns:
        data[col] = data[col].astype('category')

# Flag administrative StockCodes
ADMIN_STOCKCODES = {
    'POST', 'D', 'M', 'C2', 'DOT', 'BANK CHARGES', 'BANK_CHARGES', 'AMAZONFEE',
    'CRUK', 'PADS', 'S', 'ADJUST', 'ADJUST2', 'TEST001', 'TEST002', 'SP1002',
    'GIFT_0001_10', 'GIFT_0001_20', 'GIFT_0001_30', 'GIFT_0001_40', 'GIFT_0001_50',
}
_admin_pattern = re.compile(r'(?i)^(test|manual|adjust|sample|bank|amazonfee|discount|postage)')

def _is_admin_code(code):
    code_str = str(code).strip().upper()
    if code_str in ADMIN_STOCKCODES or _admin_pattern.match(code_str):
        return True
    if not re.match(r'^\d', code_str):
        return True
    return False

_admin_flag_map = {code: _is_admin_code(code) for code in data['StockCode'].cat.categories}
data['Is_Admin_Code'] = data['StockCode'].map(_admin_flag_map)


# ============================================================
# SECTION 3 — FILTER WIDGETS
# ============================================================
def make_select_all_multichoice(name, options, **kwargs):
    """MultiChoice widget where 'All' and specific selections are mutually exclusive."""
    widget = pn.widgets.MultiChoice(
        name=name,
        options=[ALL_LABEL] + options,
        value=[ALL_LABEL],
        placeholder=f'Select {name}...',
        **kwargs,
    )

    def _enforce_exclusivity(event):
        new_val = event.new
        old_val = event.old
        if not new_val:
            widget.value = [ALL_LABEL]
            return
        if ALL_LABEL in new_val and len(new_val) > 1:
            if ALL_LABEL in old_val:
                widget.value = [v for v in new_val if v != ALL_LABEL]
            else:
                widget.value = [ALL_LABEL]

    widget.param.watch(_enforce_exclusivity, 'value')
    return widget

# Top 10 default values for filters based on highest cancellations
country_options = (
    data[data['Is_Cancelled']]
    .groupby('Country', observed=True)
    .size()
    .sort_values(ascending=False)
    .head(10)
    .index.astype(str)
    .tolist()
)

product_options = (
    data[data['Is_Cancelled']]
    .groupby('StockCode', observed=True)
    .size()
    .sort_values(ascending=False)
    .head(10)
    .index.astype(str)
    .tolist()
)

customer_options = (
    data[data['Is_Cancelled']]
    .groupby('Customer ID', observed=True)
    .size()
    .sort_values(ascending=False)
    .head(10)
    .index.astype(str)
    .tolist()
)

month_widget = make_select_all_multichoice('Month', month_options)
country_widget = make_select_all_multichoice('Country', country_options)
product_widget = make_select_all_multichoice('Product (StockCode)', product_options)
customer_widget = make_select_all_multichoice('Customer ID', customer_options)


# ============================================================
# SECTION 4 — REACTIVE DATA PIPELINES
# ============================================================
def get_filtered_data(months, countries, products, customers):
    """Main filtered dataset — binds directly to .param.value."""
    mask = pd.Series(True, index=data.index)

    if months and ALL_LABEL not in months:
        selected_periods = [display_to_period[m] for m in months if m in display_to_period]
        mask &= data['MonthYear'].isin(selected_periods)
    if countries and ALL_LABEL not in countries:
        mask &= data['Country'].astype(str).isin(countries)
    if products and ALL_LABEL not in products:
        mask &= data['StockCode'].astype(str).isin(products)
    if customers and ALL_LABEL not in customers:
        mask &= data['Customer ID'].astype(str).isin(customers)

    return data.loc[mask]

filtered_data = pn.bind(
    get_filtered_data,
    months=month_widget.param.value,
    countries=country_widget.param.value,
    products=product_widget.param.value,
    customers=customer_widget.param.value,
)

def get_country_rate_source(months, products, customers):
    """Excludes Country filter so country rate KPI ranks across all countries."""
    mask = pd.Series(True, index=data.index)

    if months and ALL_LABEL not in months:
        selected_periods = [display_to_period[m] for m in months if m in display_to_period]
        mask &= data['MonthYear'].isin(selected_periods)
    if products and ALL_LABEL not in products:
        mask &= data['StockCode'].astype(str).isin(products)
    if customers and ALL_LABEL not in customers:
        mask &= data['Customer ID'].astype(str).isin(customers)

    return data.loc[mask]

country_rate_source = pn.bind(
    get_country_rate_source,
    months=month_widget.param.value,
    products=product_widget.param.value,
    customers=customer_widget.param.value,
)


# ============================================================
# SECTION 5 — KPI CARDS
# ============================================================
def kpi_card(title, value_str):
    return pn.Column(
        pn.pane.Markdown(
            f"**{title}**",
            styles={
                "color": "#CCCCCC",
                "font-size": "13px",
                "text-align": "center",
            },
            margin=(0, 0, 8, 0),
        ),

        pn.pane.HTML(
            f"""
            <div style="
                color:#E53935;
                font-size:28px;
                font-weight:bold;
                text-align:center;
                line-height:1;
            ">
                {value_str}
            </div>
            """
        ),

        styles={
            "background": "#111111",
            "border": "1px solid #E53935",
            "border-radius": "8px",
            "padding": "12px",
        },

        width=225,
        height=120,
    )

def build_kpi_row(fd, country_fd):
    if fd.empty:
        cancelled_count, cancelled_value, total_tx, rate = 0, 0.0, 0, 0.0
        top_product_label = "N/A"
    else:
        cancelled = fd[fd['Is_Cancelled']]
        cancelled_count = len(cancelled)
        cancelled_value = cancelled['Cancelled_Value'].sum()
        total_tx = len(fd)
        rate = (cancelled_count / total_tx * 100) if total_tx else 0.0

        prod_cancel = cancelled[~cancelled['Is_Admin_Code']]
        if not prod_cancel.empty:
            counts = prod_cancel.groupby('StockCode', observed=True).size()
            top_code = counts.idxmax()
            top_product_label = str(top_code)
        else:
            top_product_label = "N/A"

    if country_fd.empty:
        top_country_label = "N/A"
    else:
        c_total = country_fd.groupby('Country', observed=True).size().rename('Total')
        c_cancel = country_fd[country_fd['Is_Cancelled']].groupby('Country', observed=True).size().rename('Cancelled')
        c_rates = pd.concat([c_total, c_cancel], axis=1).fillna(0)
        c_rates = c_rates[c_rates['Total'] >= 20]
        if c_rates.empty:
            top_country_label = "N/A (<20 tx)"
        else:
            c_rates['Rate'] = c_rates['Cancelled'] / c_rates['Total'] * 100
            top_country = c_rates['Rate'].idxmax()
            top_country_label = f"{top_country} ({c_rates['Rate'].max():.1f}%)"

    return pn.Row(
        kpi_card("Total Cancelled Tx", f"{cancelled_count:,}"),
        kpi_card("Total Cancelled Value", f"£{cancelled_value:,.2f}"),
        kpi_card("Overall Cancel Rate", f"{rate:.2f}%"),
        kpi_card("Top Cancelled Product", top_product_label),
        kpi_card("Highest Cancel-Rate Country", top_country_label),
    )

kpi_row = pn.bind(build_kpi_row, fd=filtered_data, country_fd=country_rate_source)


# ============================================================
# SECTION 6 — CHARTS
# ============================================================
def _empty_msg(text):
    return pn.pane.Markdown(f"*{text}*", styles={'color': 'white', 'background': 'black'}, height=350)

def chart_top_cancelled_products_volume(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    top10 = (
        cancelled.groupby('StockCode', observed=True)
        .agg(Cancellation_Count=('Invoice', 'count'))
        .sort_values('Cancellation_Count', ascending=False)
        .head(10)
        .sort_values('Cancellation_Count', ascending=True)
        .reset_index()
    )
    top10['StockCode'] = top10['StockCode'].astype(str)
    return top10.hvplot.barh(
        x='StockCode', y='Cancellation_Count',
        title='Top 10 Cancelled Products by Frequency',
        xlabel='Cancellation Count', ylabel='StockCode',
        width=520, height=350, shared_axes=False
    )

def chart_top_cancelled_products_value(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    top10 = (
        cancelled.groupby('StockCode', observed=True)
        .agg(Total_Cancelled_Value=('Cancelled_Value', 'sum'))
        .sort_values('Total_Cancelled_Value', ascending=False)
        .head(10)
        .sort_values('Total_Cancelled_Value', ascending=True)
        .reset_index()
    )
    top10['StockCode'] = top10['StockCode'].astype(str)
    return top10.hvplot.barh(
        x='StockCode', y='Total_Cancelled_Value',
        title='Top 10 Products by Cancelled Value',
        xlabel='Cancelled Value (£)', ylabel='StockCode',
        width=520, height=350, shared_axes=False
    )

def chart_customers_by_frequency(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    top10 = (
        cancelled.groupby('Customer ID', observed=True)
        .agg(Cancellation_Count=('Invoice', 'count'))
        .sort_values('Cancellation_Count', ascending=False)
        .head(10)
        .sort_values('Cancellation_Count', ascending=True)
        .reset_index()
    )
    top10['Customer ID'] = top10['Customer ID'].astype(str)
    return top10.hvplot.barh(
        x='Customer ID', y='Cancellation_Count',
        title='Top 10 Customers by Cancellation Frequency',
        xlabel='Cancellation Count', ylabel='Customer ID',
        width=520, height=350, shared_axes=False
    )

def chart_customers_by_value(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    top10 = (
        cancelled.groupby('Customer ID', observed=True)
        .agg(Total_Cancelled_Value=('Cancelled_Value', 'sum'))
        .sort_values('Total_Cancelled_Value', ascending=False)
        .head(10)
        .sort_values('Total_Cancelled_Value', ascending=True)
        .reset_index()
    )
    top10['Customer ID'] = top10['Customer ID'].astype(str)
    return top10.hvplot.barh(
        x='Customer ID', y='Total_Cancelled_Value',
        title='Top 10 Customers by Cancellation Value',
        xlabel='Cancelled Value (£)', ylabel='Customer ID',
        width=520, height=350, shared_axes=False
    )

def chart_cancelled_by_country(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    top10 = (
        cancelled.groupby('Country', observed=True)
        .agg(Cancelled_Transactions=('Invoice', 'count'))
        .sort_values('Cancelled_Transactions', ascending=False)
        .head(10)
        .sort_values('Cancelled_Transactions', ascending=True)
        .reset_index()
    )
    top10['Country'] = top10['Country'].astype(str)
    return top10.hvplot.barh(
        x='Country', y='Cancelled_Transactions',
        title='Top 10 Countries by Cancelled Transactions',
        xlabel='Cancelled Transactions', ylabel='Country',
        width=520, height=350, shared_axes=False
    )

def chart_countries_by_rate(fd):
    if fd.empty:
        return _empty_msg("No data for current filters.")
    total_tx = fd.groupby('Country', observed=True).size().rename('Total_Transactions')
    cancelled_tx = fd[fd['Is_Cancelled']].groupby('Country', observed=True).size().rename('Cancelled_Transactions')
    rates = pd.concat([total_tx, cancelled_tx], axis=1).fillna(0)
    rates = rates[rates['Total_Transactions'] >= 20]
    if rates.empty:
        return _empty_msg("No countries meet the minimum 20-transaction threshold.")
    rates['Cancellation_Rate_%'] = rates['Cancelled_Transactions'] / rates['Total_Transactions'] * 100
    top10 = (
        rates.sort_values('Cancellation_Rate_%', ascending=False)
        .head(10)
        .sort_values('Cancellation_Rate_%', ascending=True)
        .reset_index()
    )
    top10['Country'] = top10['Country'].astype(str)
    return top10.hvplot.barh(
        x='Country', y='Cancellation_Rate_%',
        title='Top 10 Countries by Cancellation Rate (min. 20 tx)',
        xlabel='Cancellation Rate (%)', ylabel='Country',
        width=520, height=350, shared_axes=False
    )

def chart_daily_trend(fd):
    cancelled = fd[fd['Is_Cancelled']]
    if cancelled.empty:
        return _empty_msg("No cancelled transactions for current filters.")
    daily = (
        cancelled.set_index('InvoiceDate')
        .resample('D').size()
        .rename('Cancelled_Transactions')
        .reset_index()
    )
    ymax = daily['Cancelled_Transactions'].max()
    ymin = daily['Cancelled_Transactions'].min()
    ylim = (max(0, ymin - 5), ymax * 1.1 if ymax > 0 else 10)

    return daily.hvplot.line(
        x='InvoiceDate', y='Cancelled_Transactions',
        title='Daily Cancellation Trend',
        xlabel='Date', ylabel='Cancelled Transactions',
        width=1050, height=320, ylim=ylim
    )

chart1 = pn.bind(chart_top_cancelled_products_volume, fd=filtered_data)
chart2 = pn.bind(chart_top_cancelled_products_value, fd=filtered_data)
chart3 = pn.bind(chart_customers_by_frequency, fd=filtered_data)
chart4 = pn.bind(chart_customers_by_value, fd=filtered_data)
chart5 = pn.bind(chart_cancelled_by_country, fd=filtered_data)
chart6 = pn.bind(chart_countries_by_rate, fd=filtered_data)
chart7 = pn.bind(chart_daily_trend, fd=filtered_data)


# ============================================================
# SECTION 7 — LAYOUT & THEME
# ============================================================
header = pn.pane.Markdown(
    "# Cancellation Analytics Dashboard",
    styles={'color': '#E53935', 'margin-bottom': '0'},
)

filters_panel = pn.Column(
    pn.pane.Markdown("### Filters", styles={'color': '#E53935'}),
    month_widget,
    country_widget,
    product_widget,
    customer_widget,
    styles={
        'background': '#0D0D0D',
        'border': '1px solid #E53935',
        'border-radius': '8px',
        'padding': '10px',
    },
    width=170,
)

main_col = pn.Column(
    header,
    kpi_row,
    pn.Row(chart1, chart2),
    pn.Row(chart3, chart4),
    pn.Row(chart5, chart6),
    pn.Row(chart7),
    styles={'background': 'black'},
)

dashboard = pn.Row(
    filters_panel,
    main_col,
    styles={'background': 'black', 'padding': '15px'},
)

dashboard.servable()