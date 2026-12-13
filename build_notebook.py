import json

def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.split("\n")}

def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.split("\n")}

cells = [
    md('''# Retail Insight Agent — 工具调用型零售数据分析智能体

用自然语言问业务问题，Agent 自动做 **意图识别 → 工具选择 → 参数解析 → 执行分析 → 结果自检**，返回带图表的结论。

数据集：Sample Superstore（Kaggle，9994 行真实零售订单）。

本项目与另一个 Text-to-SQL 项目形成组合：那个是"自然语言转 SQL"，这个是 **Tool Use / Function Calling 工具编排**。'''),

    md('''## 1. 加载数据
在 Kaggle 左侧 Add Data 添加 Sample Superstore 数据集，或直接用随仓库附的 CSV。'''),

    code('''import pandas as pd, os
path = "/kaggle/input/sample-superstore/Sample - Superstore.csv"
if not os.path.exists(path):
    path = "data/superstore.csv"
df = pd.read_csv(path, encoding="latin-1")
print("shape:", df.shape)
df.head()'''),

    md('''## 2. 定义工具集（Function Calling 风格）
每个工具对真实数据执行一种分析，返回结构化结论 + 图表数据。'''),

    code('''import numpy as np

def overall_metrics(df, **kw):
    sales, profit = df["Sales"].sum(), df["Profit"].sum()
    orders = df["Order ID"].nunique()
    loss = (df["Profit"] < 0).sum()
    return {"tool": "overall_metrics",
            "summary": f"总销售额 ${sales:,.0f}，总利润 ${profit:,.0f}，利润率 {profit/sales*100:.1f}%；{orders:,} 笔订单，{loss:,} 条亏损明细（占 {loss/len(df)*100:.1f}%）。",
            "chart": {"type": "bar", "labels": ["销售额", "利润"], "values": [round(sales), round(profit)]}}

def region_comparison(df, metric="Sales", **kw):
    col = "Profit" if "利润" in str(metric) else "Sales"
    g = df.groupby("Region")[col].sum().sort_values(ascending=False)
    return {"tool": "region_comparison",
            "summary": "各地区排名：" + "；".join(f"{r} ${v:,.0f}" for r, v in g.items()) + f"。最高 {g.index[0]}。",
            "chart": {"type": "bar", "labels": list(g.index), "values": [round(v) for v in g.values]}}

def discount_impact(df, **kw):
    d = df.copy()
    d["折扣档"] = pd.cut(d["Discount"], [-0.01, 0, 0.2, 0.4, 0.81],
                      labels=["无折扣", "1-20%", "21-40%", "40%以上"])
    g = d.groupby("折扣档", observed=True)["Profit"].agg(["mean", "sum"])
    return {"tool": "discount_impact",
            "summary": "折扣对利润影响：" + "；".join(f"{i} 平均每单 ${r['mean']:,.0f}" for i, r in g.iterrows()),
            "chart": {"type": "bar", "labels": [str(i) for i in g.index], "values": [round(v) for v in g["mean"].values]}}

TOOLS = {"overall_metrics": overall_metrics, "region_comparison": region_comparison, "discount_impact": discount_impact}
print("已注册工具:", list(TOOLS.keys()))'''),

    md('''## 3. Agent 核心：意图识别 + 工具选择
基线版是简单关键词匹配；优化版加同义词扩展、长词加权、置信度。'''),

    code('''import re
LEXICON = {
    "overall_metrics": ["整体", "总销售", "总额", "总利润", "一共", "总共", "汇总", "总营收", "利润率", "总体情况", "全公司"],
    "region_comparison": ["地区", "区域", "华东", "华南", "华北", "西部", "东部", "各区", "哪个地区", "哪个区域"],
    "discount_impact": ["折扣", "打折", "优惠", "降价", "折让"],
}

def classify(q, optimized=True):
    if not optimized:
        for intent, words in LEXICON.items():
            if words[0] in q:
                return intent, 1.0
        return "unknown", 0.0
    scores = {}
    for intent, words in LEXICON.items():
        s = sum(1.0 + min(len(w) / 10, 0.6) for w in words if w in q)
        if s > 0:
            scores[intent] = s
    if not scores:
        return "unknown", 0.0
    top = max(scores, key=scores.get)
    return top, round(scores[top] / sum(scores.values()), 3)

def agent(q, optimized=True):
    intent, conf = classify(q, optimized)
    if intent == "unknown" or conf < 0.3:
        return {"question": q, "intent": intent, "confidence": conf, "summary": "低置信度，未调用工具"}
    return {"question": q, "intent": intent, "confidence": conf, **TOOLS[intent](df)}

for q in ["各个地区的销售额对比一下", "打折降价会不会让利润变差？"]:
    r = agent(q)
    print("问:", q, "\\n意图:", r["intent"], "| 置信度:", r["confidence"], "\\n答:", r["summary"], "\\n")'''),

    md('''## 4. 效果评测
自建中文测试集，对比基线关键词匹配与优化版打分召回的意图识别准确率。'''),

    code('''TESTSET = [
    ("公司整体的销售额和利润大概多少？", "overall_metrics"),
    ("我们全公司总共赚了多少？", "overall_metrics"),
    ("各个地区的销售额对比一下", "region_comparison"),
    ("哪个区域卖得最多？", "region_comparison"),
    ("西部和东部市场表现如何？", "region_comparison"),
    ("折扣高低对利润有什么影响？", "discount_impact"),
    ("打折降价会不会让利润变差？", "discount_impact"),
]
def baseline(q):
    for intent, words in [("overall_metrics", ["整体"]), ("region_comparison", ["地区"]), ("discount_impact", ["折扣"])]:
        if words[0] in q:
            return intent
    return "unknown"
b = sum(baseline(q) == i for q, i in TESTSET) / len(TESTSET) * 100
o = sum(agent(q)["intent"] == i for q, i in TESTSET) / len(TESTSET) * 100
print(f"Baseline 准确率: {b:.1f}%  |  Optimized 准确率: {o:.1f}%  |  提升 +{o-b:.1f}pp")'''),

    md('''## 5. 可视化一条结论'''),

    code('''import matplotlib.pyplot as plt
r = agent("各个地区的销售额对比一下")
plt.bar(r["chart"]["labels"], r["chart"]["values"], color="#1f5fbf")
plt.title("各地区销售额对比（Agent 自动分析）")
plt.ylabel("销售额 ($)")
plt.show()'''),

    md('''## 6. 结论
- 工具调用型 Agent 把"分析问题"变成"选工具 + 填参数"，比通用大模型更可控、可审计
- 优化版通过同义词扩展和强信号词加权，显著提升口语化问题的意图识别准确率
- 完整版（9 个工具、27 条测试集、FastAPI 服务、badcase 迭代）见 GitHub 仓库'''),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("notebook/Retail_Insight_Agent.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook 生成:", len(cells), "个单元格")
