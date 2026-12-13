"""
Agent 引擎：中文业务问题 → 意图识别 → 工具选择 → 参数解析 → 执行 → 结果自检。
Baseline：简单关键词匹配（恰好命中才选对）。
Optimized：同义词扩展 + 三级打分召回 + 置信度阈值 + 指标/方向参数解析。
"""
import re
from . import tools

# 意图词典： canonical_intent -> 触发词（含同义词/口语说法）
INTENT_LEXICON = {
    "overall_metrics": ["整体", "总销售", "总额", "总利润", "一共", "总共", "汇总",
                         "总营收", "利润率", "总体情况", "全公司"],
    "region_comparison": ["地区", "区域", "华东", "华南", "华北", "西部", "东部", "各区",
                           "哪个地区", "哪个区域", "南方", "北方"],
    "category_breakdown": ["类别", "品类", "家具", "办公用品", "技术类", "各品类", "产品类别",
                            "哪个类别", "产品线"],
    "subcategory_profit": ["子类别", "子类", "最赚钱", "最亏", "亏损的子", "哪类最赚",
                            "细分类", "哪个子类别", "子品类"],
    "discount_impact": ["折扣", "打折", "优惠", "降价", "折让", "discount"],
    "monthly_trend": ["趋势", "月份", "每月", "月度", "逐月", "几个月", "走势", "随时间",
                       "上半年", "下半年", "按月"],
    "segment_analysis": ["细分", "客户群", "客户类型", "消费者", "企业客户", "小型企业",
                          "客户分层", "客群"],
    "top_products": ["排名", "前十", "前五", "top", "最好卖", "销量最高", "卖得最好",
                      "爆款", "热销", "哪个商品最", "商品排行"],
    "loss_analysis": ["亏损", "亏钱", "亏损原因", "不赚钱", "负利润", "赔钱", "哪里亏"],
}

# 高区分度信号词：出现即强烈指向该意图（避免"最赚钱的前五个商品"被"最赚"误判为子类别分析）
STRONG_SIGNALS = {
    "top_products": ["商品", "产品", "爆款", "热销", "卖得最好", "最好卖"],
    "subcategory_profit": ["子类别", "子品类", "细分类", "子类"],
    "category_breakdown": ["家具", "办公用品", "技术类"],
}

# 指标词：判断查销售额还是利润
PROFIT_WORDS = ["利润", "盈利", "毛利", "赚"]
SALES_WORDS = ["销售", "销售额", "营收", "收入", "成交额", "卖"]

# 方向词
HIGH_WORDS = ["高", "最多", "最好", "最赚", "排名", "top", "前十", "前五", "最高"]
LOW_WORDS = ["低", "最亏", "最少", "亏损", "最差"]


def _detect_metric(q):
    """解析指标参数：Profit 或 Sales。利润优先（更具体）。"""
    if any(w in q for w in PROFIT_WORDS):
        return "Profit"
    if any(w in q for w in SALES_WORDS):
        return "Sales"
    return "Sales"


def _detect_order(q):
    if any(w in q for w in HIGH_WORDS) and not any(w in q for w in LOW_WORDS):
        return "high"
    return "low"


def _detect_topn(q):
    m = re.search(r"(前|top)\s*(\d+)", q, re.I)
    if m:
        return min(int(m.group(2)), 10)
    if "前十" in q:
        return 10
    if "前五" in q:
        return 5
    return 5


def _params_for(intent, q):
    metric = _detect_metric(q)
    p = {}
    if intent in ("region_comparison", "category_breakdown", "monthly_trend", "segment_analysis", "top_products"):
        p["metric"] = metric
    if intent == "subcategory_profit":
        p["order"] = _detect_order(q)
    if intent == "top_products":
        p["top_n"] = _detect_topn(q)
    return p


def classify_baseline(q):
    """基线：只有问题里恰好出现某意图的'第一触发词'才命中，其余返回 unknown。"""
    for intent, words in INTENT_LEXICON.items():
        primary = words[0]
        if primary in q:
            return intent, 1.0
    return "unknown", 0.0


def classify_optimized(q):
    """优化版：全词表打分召回 + 关键词边界加权 + 置信度。"""
    scores = {}
    for intent, words in INTENT_LEXICON.items():
        score = 0.0
        for w in words:
            if w in q:
                # 长词更具体，权重更高
                score += 1.0 + min(len(w) / 10, 0.6)
        # 强信号词加权：命中且该意图有专属实体词时额外加分
        for w in STRONG_SIGNALS.get(intent, []):
            if w in q:
                score += 2.0
        if score > 0:
            scores[intent] = score
    if not scores:
        # 兜底：含有分析性动词但无精确词 → 归到总览
        if any(w in q for w in ["多少", "怎么样", "情况", "分析", "看看"]):
            return "overall_metrics", 0.45
        return "unknown", 0.0
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    top_intent, top_score = ranked[0]
    # 置信度 = Top1 相对总分的占比
    conf = top_score / sum(scores.values())
    return top_intent, round(conf, 3)


def run(df, question, mode="optimized"):
    """执行一次 Agent 调用，返回统一结果结构。"""
    if mode == "baseline":
        intent, conf = classify_baseline(question)
    else:
        intent, conf = classify_optimized(question)

    result = {
        "question": question,
        "mode": mode,
        "intent": intent,
        "confidence": conf,
        "params": {},
        "tool": None,
        "summary": None,
        "chart": None,
        "self_check": None,
    }
    if intent == "unknown" or conf < 0.3:
        result["self_check"] = "低置信度，未调用工具（转人工/澄清）"
        return result

    params = _params_for(intent, question)
    result["params"] = params
    try:
        out = tools.TOOL_FUNCS[intent](df, **params)
        result["tool"] = out["tool"]
        result["summary"] = out["summary"]
        result["chart"] = out.get("chart")
        # 结果自检：结论里必须有数字、且非空
        has_number = bool(re.search(r"\d", out["summary"]))
        result["self_check"] = "通过" if has_number and len(out["summary"]) > 10 else "异常（结论缺数字）"
    except Exception as e:
        result["self_check"] = f"工具执行失败：{e}"
    return result
