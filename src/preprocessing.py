"""
Stage 2 preprocessing rules for the Online Retail II dataset.

The evidence behind every rule is in notebooks/02_data_preprocessing.ipynb
(sections 1-10). Decisions taken by the project owner:

  D1  Exclude "A" bad-debt invoices, non-"C" negative quantities (stock
      adjustments) and lines with Price <= 0.
  D2  Drop exact duplicate rows (keep the first copy).
  D3  Exclude non-product stock codes everywhere (Monetary and NMF).
  D4  Keep online-shop codes (DCGS*, SP1002, PADS) as products.
  D5  Returns: keep customer cancellation lines in a separate table, so that
      Stage 3 can compute net values "as of" each snapshot (only returns dated
      before the snapshot are subtracted -> no leakage).
  D6  Keep extreme customers (e.g. 12346); reversed orders are neutralised by D5.
  D7  Exclude lines without a Customer ID from customer-level data.

All rules are fixed row-level rules. Nothing is learned from the data, so
applying them to the whole dataset does not leak future information.
"""

import pandas as pd

# The 8 original columns of the dataset
KEY_COLS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]

# Stock codes that are not products (decision D3, see notebook section 6).
# Gift vouchers (GIFT_0001_10, GIFT_0001_20, ...) are handled by a prefix rule.
NON_PRODUCT_CODES = {
    "POST", "DOT", "C2", "C3",        # postage / carriage
    "M", "ADJUST", "ADJUST2",         # manual entries and adjustments
    "D",                              # discount
    "BANK CHARGES", "AMAZONFEE",      # fees
    "CRUK",                           # charity commission
    "B",                              # adjust bad debt
    "TEST001", "TEST002",             # test products
    "S",                              # samples
}


def load_raw(path):
    """Load the raw Parquet file and add the Revenue column."""
    df = pd.read_parquet(path)
    df["Revenue"] = df["Quantity"] * df["Price"]
    return df


def is_non_product(stock_codes):
    """True for stock codes that are not real products (decision D3)."""
    codes = stock_codes.str.upper().str.strip()
    return codes.isin(NON_PRODUCT_CODES) | codes.str.startswith("GIFT")


def clean_transactions(raw):
    """
    Apply the Stage 2 rules to the raw data.

    Returns a dictionary with:
      purchases   - valid product purchase lines of identified customers
      returns     - cancellation lines of identified customers (negative Quantity)
      non_product - purchase lines removed only because of their stock code
                    (kept so decision D3 can be revisited)
      log         - table with the number of rows before/after each rule
    """
    log = []

    def record(table, step, before, after):
        log.append({"Table": table, "Step": step, "RowsBefore": before,
                    "RowsAfter": after, "RowsRemoved": before - after})

    # D2: drop exact duplicates (applies to both purchases and returns)
    df = raw.drop_duplicates(subset=KEY_COLS, keep="first")
    record("all", "Drop exact duplicate rows (D2)", len(raw), len(df))

    first_char = df["Invoice"].str.upper().str[0]
    is_cancel = first_char == "C"
    is_normal_invoice = first_char.str.isdigit()

    # ---- Purchases ------------------------------------------------------
    p = df[is_normal_invoice]
    record("purchases", "Keep normal invoices (drop 'C' cancellations and 'A' bad debt) (D1)", len(df), len(p))

    n = len(p)
    p = p[(p["Quantity"] > 0) & (p["Price"] > 0)]
    record("purchases", "Keep Quantity > 0 and Price > 0 (D1)", n, len(p))

    n = len(p)
    p = p[p["Customer ID"].notna()]
    record("purchases", "Keep known Customer ID (D7)", n, len(p))

    n = len(p)
    non_product_mask = is_non_product(p["StockCode"])
    non_product = p[non_product_mask]
    p = p[~non_product_mask]
    record("purchases", "Drop non-product stock codes (D3)", n, len(p))

    # ---- Returns (customer cancellations) --------------------------------
    r = df[is_cancel & (df["Quantity"] < 0)]
    record("returns", "Keep 'C' invoices with Quantity < 0", len(df), len(r))

    n = len(r)
    r = r[r["Customer ID"].notna() & (r["Price"] > 0)]
    record("returns", "Keep known Customer ID and Price > 0 (D1, D7)", n, len(r))

    n = len(r)
    r = r[~is_non_product(r["StockCode"])]
    record("returns", "Drop non-product stock codes (D3)", n, len(r))

    def tidy(table):
        return table.sort_values(["InvoiceDate", "Invoice"]).reset_index(drop=True)

    return {
        "purchases": tidy(p),
        "returns": tidy(r),
        "non_product": tidy(non_product),
        "log": pd.DataFrame(log),
    }
