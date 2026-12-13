"""
工具集：每个工具对 Superstore 真实数据执行一种分析，返回结构化结果。
设计成 Function Calling 风格——每个工具有明确的 name / 描述 / 参数 schema。
"""
import pandas as pd
import numpy as np

# ---------- 工具注册表（Function Calling 风格的 schema）----------
TOOL_SCHEMAS = [
    {"name": "overall_metrics", "description": "查询整体销售额、利润、订单量、利润率等总览指标", "params": []},
    {"name": "region_comparison", "description": "按地区（华东/华南/华北等）对比销售额或利润", "params": ["metric"]},
    {"name": "category_breakdown", "description": "按商品类别（家具/办公用品/技术）拆分销售额或利润", "params": ["metric"]},
    {"name": "subcategory_profit", "description": "查各子类别的利润排名，找出最赚钱或亏损的子类别", "params": ["order"]},
    {"name": "discount_impact", "description": "分析折扣高低对利润的影响", "params": []},
    {"name": "monthly_trend", "description": "查看销售额或利润随月份的变化趋势", "params": ["metric"]},
    {"name": "segment_analysis", "description": "按客户细分（消费者/企业/小型企业）分析销售或利润", "params": ["metric"]},
    {"name": "top_products", "description": "查销售额或利润排名靠前的商品", "params": ["metric", "top_n"]},
    {"name": "loss_analysis", "description": "分析亏损订单，找出亏损集中在哪些地区/类别/折扣区间", "params": []},
]


def _fmt_money(x):
    return f"${x:,.0f}"


def _load(df):
    return df


def overall_metrics(df, **kw):
    sales = df["Sales"].sum()
    profit = df["Profit"].sum()
    orders = df["Order ID"].nunique()
    rows = len(df)
    margin = profit / sales * 100
    loss_rows = (df["Profit"] < 0).sum()
    return {
        "tool": "overall_metrics",
        "summary": (f"总销售额 {_fmt_money(sales)}，总利润 {_fmt_money(profit)}，"
                    f"整体利润率 {margin:.1f}%；共 {orders:,} 笔订单、{rows:,} 条明细，"
                    f"其中 {loss_rows:,} 条明细亏损（占 {loss_rows/rows*100:.1f}%）。"),
        "chart": {"type": "bar", "labels": ["销售额", "利润"],
                  "values": [round(sales), round(profit)]},
    }


def region_comparison(df, metric="Sales", **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    g = df.groupby("Region")[col].sum().sort_values(ascending=False)
    name = "利润" if col == "Profit" else "销售额"
    lines = [f"{r}: {_fmt_money(v)}" for r, v in g.items()]
    return {
        "tool": "region_comparison",
        "summary": f"各地区{name}排名：" + "；".join(lines) + f"。最高的是 {g.index[0]}（{_fmt_money(g.iloc[0])}）。",
        "chart": {"type": "bar", "labels": list(g.index), "values": [round(v) for v in g.values]},
    }


def category_breakdown(df, metric="Sales", **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    g = df.groupby("Category")[col].sum().sort_values(ascending=False)
    name = "利润" if col == "Profit" else "销售额"
    lines = [f"{c}: {_fmt_money(v)}" for c, v in g.items()]
    return {
        "tool": "category_breakdown",
        "summary": f"各商品类别{name}：" + "；".join(lines) + "。",
        "chart": {"type": "bar", "labels": list(g.index), "values": [round(v) for v in g.values]},
    }


def subcategory_profit(df, order="low", **kw):
    g = df.groupby("Sub-Category")["Profit"].sum().sort_values()
    if "高" in str(order) or "top" in str(order).lower() or "最赚" in str(order):
        g = g.sort_values(ascending=False)
        head = f"最赚钱的子类别 Top5：" + "；".join(f"{c} {_fmt_money(v)}" for c, v in g.head(5).items())
    else:
        head = f"亏损最严重的子类别 Top5：" + "；".join(f"{c} {_fmt_money(v)}" for c, v in g.head(5).items())
    return {
        "tool": "subcategory_profit",
        "summary": head + "。",
        "chart": {"type": "bar", "labels": list(g.head(8).index),
                  "values": [round(v) for v in g.head(8).values]},
    }


def discount_impact(df, **kw):
    df = df.copy()
    df["折扣档"] = pd.cut(df["Discount"],
                        [-0.01, 0, 0.2, 0.4, 0.81],
                        labels=["无折扣", "1-20%", "21-40%", "40%以上"])
    g = df.groupby("折扣档", observed=True)["Profit"].agg(["mean", "sum", "count"])
    lines = [f"{idx}: 平均每单利润 {_fmt_money(row['mean'])}、合计 {_fmt_money(row['sum'])}"
             for idx, row in g.iterrows()]
    over20 = g.loc[g.index.astype(str).isin(["21-40%", "40%以上"]), "sum"].sum()
    return {
        "tool": "discount_impact",
        "summary": ("折扣对利润影响：" + "；".join(lines) +
                    f"。折扣超过 20% 的订单合计利润 {_fmt_money(over20)}，是亏损主要来源。"),
        "chart": {"type": "bar", "labels": [str(i) for i in g.index],
                  "values": [round(v) for v in g["mean"].values]},
    }


def monthly_trend(df, metric="Sales", **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    d = df.copy()
    d["月份"] = pd.to_datetime(d["Order Date"]).dt.to_period("M")
    g = d.groupby("月份")[col].sum()
    name = "利润" if col == "Profit" else "销售额"
    peak = g.idxmax()
    return {
        "tool": "monthly_trend",
        "summary": (f"{name}月度趋势：覆盖 {len(g)} 个月，从 {_fmt_money(g.iloc[0])} "
                    f"变化到 {_fmt_money(g.iloc[-1])}，峰值出现在 {peak}（{_fmt_money(g.max())}）。"),
        "chart": {"type": "line", "labels": [str(i) for i in g.index],
                  "values": [round(v) for v in g.values]},
    }


def segment_analysis(df, metric="Sales", **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    g = df.groupby("Segment")[col].sum().sort_values(ascending=False)
    name = "利润" if col == "Profit" else "销售额"
    return {
        "tool": "segment_analysis",
        "summary": f"各客户细分{name}：" + "；".join(f"{s} {_fmt_money(v)}" for s, v in g.items()) + "。",
        "chart": {"type": "bar", "labels": list(g.index), "values": [round(v) for v in g.values]},
    }


def top_products(df, metric="Sales", top_n=5, **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    g = df.groupby("Product Name")[col].sum().sort_values(ascending=False)
    name = "利润" if col == "Profit" else "销售额"
    n = int(top_n) if str(top_n).isdigit() else 5
    items = [f"{i+1}. {p[:28]}（{_fmt_money(v)}）" for i, (p, v) in enumerate(g.head(n).items())]
    return {
        "tool": "top_products",
        "summary": f"{name}最高的 {n} 个商品：" + "；".join(items),
        "chart": {"type": "bar", "labels": [p[:14] for p in g.head(n).index],
                  "values": [round(v) for v in g.head(n).values]},
    }


def loss_analysis(df, **kw):
    loss = df[df["Profit"] < 0]
    total_loss = loss["Profit"].sum()
    by_cat = loss.groupby("Category")["Profit"].sum().sort_values()
    by_disc = loss["Discount"].mean()
    return {
        "tool": "loss_analysis",
        "summary": (f"共 {len(loss):,} 条亏损明细，累计亏损 {_fmt_money(total_loss)}。"
                    f"亏损最多的类别是 {by_cat.index[0]}（{_fmt_money(by_cat.iloc[0])}）；"
                    f"亏损订单平均折扣达 {by_disc*100:.0f}%。"),
        "chart": {"type": "bar", "labels": list(by_cat.index),
                  "values": [round(v) for v in by_cat.values]},
    }


TOOL_FUNCS = {
    "overall_metrics": overall_metrics,
    "region_comparison": region_comparison,
    "category_breakdown": category_breakdown,
    "subcategory_profit": subcategory_profit,
    "discount_impact": discount_impact,
    "monthly_trend": monthly_trend,
    "segment_analysis": segment_analysis,
    "top_products": top_products,
    "loss_analysis": loss_analysis,
}
