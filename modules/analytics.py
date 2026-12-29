import json
import re
import numpy as np
import pandas as pd
import plotly.express as px
from config.llm_client import generate_text

CATEGORIES = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _style_chart(fig, title: str):
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#FFFDF9",
        plot_bgcolor="#FFFDF9",
        font=dict(color="#1C1917", family="Plus Jakarta Sans"),
        margin=dict(l=28, r=24, t=50, b=28),
        colorway=["#0F766E", "#C2410C", "#B45309", "#1E293B", "#0D9488"],
    )
    fig.update_traces(
        marker_line_color="#1C1917",
        marker_line_width=0.6,
        selector=dict(type="bar"),
    )
    fig.update_xaxes(gridcolor="rgba(28,25,23,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(28,25,23,0.12)", zeroline=False)
    return fig


def load_and_clean_orders(
    orders_df: pd.DataFrame, products_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_rows = len(orders_df)
    df = orders_df.drop_duplicates().copy()
    dupes_removed = raw_rows - len(df)

    prod_id_o = _pick_col(df, ["product_id", "prod_id"])
    prod_id_p = _pick_col(products_df, ["product_id", "prod_id"])
    if prod_id_o and prod_id_p:
        merge_cols = [c for c in products_df.columns if c not in df.columns or c == prod_id_p]
        df = df.merge(products_df[merge_cols], left_on=prod_id_o, right_on=prod_id_p, how="left")

    qty_col = _pick_col(df, ["units", "quantity", "qty"]) or "units"
    price_col = _pick_col(df, ["price_pkr", "unit_price", "price"])
    disc_col = _pick_col(df, ["discount_pct", "discount"])
    status_col = _pick_col(df, ["status", "order_status"])
    city_col = _pick_col(df, ["city"])
    channel_col = _pick_col(df, ["channel"])
    date_col = _pick_col(df, ["order_date", "date"])
    name_col = _pick_col(df, ["product_name", "product"]) or "product_id"
    cat_col = _pick_col(df, ["category"])

    df[qty_col] = pd.to_numeric(df.get(qty_col, 0), errors="coerce").fillna(0)
    if price_col:
        df[price_col] = pd.to_numeric(df[price_col], errors="coerce").fillna(0)
    else:
        df["unit_price_calc"] = 0.0
        price_col = "unit_price_calc"

    disc = pd.to_numeric(df[disc_col], errors="coerce").fillna(0).clip(0, 100) if disc_col else 0.0

    df["net_revenue_pkr"] = df[qty_col] * df[price_col] * (1.0 - disc / 100.0)
    df["_product_label"] = df[name_col].astype(str)
    df["_category_label"] = df[cat_col].astype(str) if cat_col else "General"
    df["_city_label"] = df[city_col].astype(str) if city_col else "Unknown"
    df["_channel_label"] = df[channel_col].astype(str) if channel_col else "Unknown"
    df["_status_label"] = df[status_col].astype(str) if status_col else "Completed"

    if date_col:
        df["_dt"] = pd.to_datetime(df[date_col], errors="coerce")
        df["month"] = df["_dt"].dt.to_period("M").astype(str)
    else:
        df["month"] = "Unknown"

    completed_df = df[df["_status_label"].str.lower() == "completed"].copy()
    leakage_df = df[df["_status_label"].str.lower().isin(["cancelled", "canceled", "returned"])]

    summary = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "duplicates_removed": dupes_removed,
        "completed_orders": len(completed_df),
        "completed_revenue_pkr": float(completed_df["net_revenue_pkr"].sum()),
        "leakage_revenue_pkr": float(leakage_df["net_revenue_pkr"].sum()),
        "top_city": (
            completed_df.groupby("_city_label")["net_revenue_pkr"].sum().idxmax()
            if not completed_df.empty
            else "N/A"
        ),
        "status_counts": df["_status_label"].value_counts().to_dict(),
    }
    return df, completed_df, summary


def _fallback_classify(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["refund", "charged", "duplicate", "billing", "invoice", "payment"]):
        return "Billing"
    if any(k in t for k in ["missing", "wrong item", "incorrect", "incomplete", "forgot"]):
        return "Order Fulfillment"
    if any(k in t for k in ["late", "delay", "courier", "shipping", "delivery", "days"]):
        return "Delivery"
    if any(k in t for k in ["defect", "broken", "stopped", "faulty", "damage", "noise", "battery"]):
        return "Product Defect"
    return "Positive Feedback"


def classify_reviews(
    reviews_df: pd.DataFrame,
    examples_df: pd.DataFrame | None = None,
    batch_size: int = 80,
    max_reviews: int | None = None,
) -> pd.DataFrame:
    work_df = reviews_df.head(max_reviews).copy() if max_reviews else reviews_df.copy()
    id_col = _pick_col(work_df, ["review_id", "id"]) or work_df.columns[0]
    text_col = _pick_col(work_df, ["review_text", "review", "text"]) or work_df.columns[-1]

    few_shot = ""
    if examples_df is not None and not examples_df.empty:
        ex_text = _pick_col(examples_df, ["review_text", "text", "review"]) or examples_df.columns[0]
        ex_lbl = _pick_col(examples_df, ["label", "predicted_label", "category"]) or examples_df.columns[-1]
        few_shot = "\n".join(
            f'- "{str(r[ex_text])[:180]}" -> {r[ex_lbl]}'
            for _, r in examples_df.head(10).iterrows()
        )

    texts = work_df[text_col].astype(str).tolist()
    preds: list[str] = []

    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        numbered = "\n".join(f"{idx}: {txt[:240]}" for idx, txt in enumerate(chunk))
        prompt = (
            f"Classify each review into EXACTLY one of: {', '.join(CATEGORIES)}.\n"
            f"Reference examples:\n{few_shot}\n\n"
            "Return ONLY a JSON array of strings in order.\n\n"
            f"{numbered}"
        )
        try:
            raw = generate_text(prompt, temperature=0.0, fallback_text="")
            match = re.search(r"\[.*\]", raw, re.S) if raw else None
            parsed = json.loads(match.group(0)) if match else []
            if len(parsed) != len(chunk):
                raise ValueError("Batch length mismatch")
            preds.extend(
                [p if p in CATEGORIES else _fallback_classify(t) for p, t in zip(parsed, chunk)]
            )
        except Exception:
            preds.extend([_fallback_classify(t) for t in chunk])

    work_df["review_id"] = work_df[id_col]
    work_df["predicted_label"] = preds
    return work_df


def build_predictions_csv_bytes(classified_df: pd.DataFrame) -> bytes:
    return classified_df[["review_id", "predicted_label"]].to_csv(index=False).encode("utf-8")


def build_charts(
    completed_df: pd.DataFrame,
    all_orders_df: pd.DataFrame,
    reviews_df: pd.DataFrame | None = None,
) -> dict:
    charts = {}

    top5 = (
        completed_df.groupby("_product_label", as_index=False)["net_revenue_pkr"]
        .sum()
        .sort_values("net_revenue_pkr", ascending=False)
        .head(5)
    )
    charts["top_products"] = _style_chart(
        px.bar(top5, x="_product_label", y="net_revenue_pkr"),
        "Top 5 Products by Completed Revenue (PKR)",
    )

    monthly = (
        completed_df[completed_df["month"] != "Unknown"]
        .groupby("month", as_index=False)["net_revenue_pkr"]
        .sum()
        .sort_values("month")
    )
    charts["monthly_trend"] = _style_chart(
        px.line(monthly, x="month", y="net_revenue_pkr", markers=True),
        "Monthly Completed Revenue Trend (PKR)",
    )

    city_sales = (
        completed_df.groupby("_city_label", as_index=False)["net_revenue_pkr"]
        .sum()
        .sort_values("net_revenue_pkr", ascending=False)
    )
    charts["city_sales"] = _style_chart(
        px.bar(city_sales, x="_city_label", y="net_revenue_pkr"),
        "City-Wise Completed Sales (PKR)",
    )

    channel_sales = completed_df.groupby("_channel_label", as_index=False)["net_revenue_pkr"].sum()
    charts["channel_sales"] = _style_chart(
        px.pie(channel_sales, names="_channel_label", values="net_revenue_pkr", hole=0.45),
        "Online vs. Store Revenue",
    )

    status_df = all_orders_df["_status_label"].value_counts().reset_index()
    status_df.columns = ["status", "count"]
    charts["order_status"] = _style_chart(
        px.bar(status_df, x="status", y="count"),
        "Orders by Status (Completed / Returned / Cancelled)",
    )

    if reviews_df is not None and "predicted_label" in reviews_df.columns:
        cat_df = reviews_df["predicted_label"].value_counts().reset_index()
        cat_df.columns = ["label", "count"]
        charts["review_cats"] = _style_chart(
            px.pie(cat_df, names="label", values="count", hole=0.45),
            "Customer Review Categories",
        )

        if "order_id" in reviews_df.columns and "order_id" in all_orders_df.columns:
            joined = reviews_df.merge(
                all_orders_df[["order_id", "_product_label", "_category_label"]].drop_duplicates("order_id"),
                on="order_id",
                how="left",
            )
            joined["_product_label"] = joined["_product_label"].fillna("Unknown")
            defect_rates = (
                joined.groupby("_product_label")["predicted_label"]
                .apply(lambda s: (s == "Product Defect").mean() * 100)
                .reset_index(name="defect_rate_pct")
                .sort_values("defect_rate_pct", ascending=False)
            )
            charts["defect_rates"] = _style_chart(
                px.bar(defect_rates, x="_product_label", y="defect_rate_pct"),
                "Defect Complaint Rate by Product (%)",
            )

    return charts
