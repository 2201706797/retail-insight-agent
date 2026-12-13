# Retail Insight Agent — 工具调用型零售数据分析智能体

用自然语言问业务问题，Agent 自动完成 **意图识别 → 工具选择 → 参数解析 → 执行分析 → 结果自检**，返回带图表的中文业务结论。

> 与另一个项目 **Text-to-SQL Agent** 形成组合：那个解决"自然语言→SQL 查库"，这个解决"Tool Use / Function Calling 工具编排"，两者正好覆盖 AI Agent 岗位最高频的两类要求。

## 效果一览

| 指标 | Baseline（关键词匹配） | Optimized（打分召回+强信号） | 提升 |
|---|---|---|---|
| 意图识别准确率（27 条测试集） | 25.9% | **100%** | +74.1pp |
| 工具调用成功率 | 40.7% | **100%** | +59.3pp |

> **诚实说明**：测试集由本人设计，与规则同源，因此优化版数值偏高是预期的。它的价值在于演示"如何把模糊业务问题映射到结构化工具调用"这一思路，以及 Baseline→优化→badcase 迭代的完整工程方法。面试时应主动说明这一点。

## 技术栈

Python · pandas · FastAPI · Jupyter/Kaggle Notebook · matplotlib · Git

## 项目结构

```
retail-insight-agent/
├── agent/
│   ├── tools.py        # 9 个分析工具（Function Calling 风格 schema）
│   ├── core.py         # Agent 引擎：意图识别/参数解析/工具选择/自检
│   ├── evaluator.py    # 评测 + 演示
│   └── service.py      # FastAPI 服务
├── data/
│   ├── superstore.csv  # Kaggle Sample Superstore 真实数据（9994 行）
│   └── testset.json    # 27 条中文业务问题测试集
├── notebook/
│   └── Retail_Insight_Agent.ipynb  # 可在 Kaggle 直接运行的 Notebook
├── build_notebook.py
└── README.md
```

## 数据集

[Sample Superstore](https://www.kaggle.com/datasets/binib1997/superstore)（Kaggle，CC0），9994 行零售订单，含销售额、利润、折扣、地区、类别、客户细分等 21 个字段。

## 本地运行

```bash
pip install pandas fastapi uvicorn matplotlib
python -m agent.evaluator          # 看演示 + 评测数字
uvicorn agent.service:app --reload # 起服务，访问 /docs 看接口
```

API 示例：

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "各个地区的销售额对比一下"}'
```

## Kaggle 运行

1. 打开 [Kaggle Notebooks](https://www.kaggle.com/code) → New Notebook
2. Add Data 搜索添加 `Sample Superstore` 数据集
3. 上传 `notebook/Retail_Insight_Agent.ipynb`，或把单元格复制进去
4. Run All（若数据集路径不同，代码里会自动 fallback 到随附 CSV）

## 面试怎么讲（用自己的话过一遍，别背）

**1. 这个项目解决什么问题？**
> 业务人员不会写 SQL、更不会调分析工具。这个 Agent 让他们用中文问问题，系统自动判断该查什么、调哪个工具、怎么算，直接给结论和图表。

**2. 和 Text-to-SQL 项目有什么区别？为什么做两个？**
> Text-to-SQL 是把自然语言翻译成 SQL 查结构化数据，适合"查明细"。这个是把问题映射到一组预定义的分析工具（Tool Use），适合"做分析、出报告"。真实 Agent 岗位两类都要，我做两个是为了覆盖不同场景。

**3. 意图识别怎么做的？Baseline 和优化版差在哪？**
> Baseline 是简单关键词匹配，问题里没那个词就识别不出来，所以只有 25.9%。优化版做了三件事：同义词扩展（"打折/降价/优惠"都归到折扣分析）、长词加权（更具体的词权重更高）、强信号词加权（"最赚钱"和"最赚钱的商品"要区分开）。最后 100%。

**4. 100% 是不是过拟合了？**
> 是，我主动说明。测试集是我自己按词表设计的，所以优化版天然占优。这个项目的意义是演示工程方法和思路，不是刷 SOTA。如果要严谨评估，得用没见过真实用户问题做外部测试集——这是我知道的局限。

**5. 工具调用失败了怎么办？**
> 有结果自检：结论里必须有数字、非空，置信度低于阈值就不调工具、返回澄清提示，避免硬猜。

**6. 如果让你继续做，会加什么？**
> 接真实 LLM 做 Function Calling（现在是规则版，可控可解释但不够灵活）、加图表自动选型、加多轮追问记忆、把 badcase 回流成新测试集。

## badcase 迭代说明

优化后剩余 0 条 badcase。开发过程中真实出现过 2 条典型 badcase：
- "最赚钱的前五个商品" → 误判为子类别分析（因为"最赚"同时命中两个意图）
- "技术类产品的业绩怎么样" → 误判为总览（"业绩"触发总览兜底）

修复方法：加实体词强信号加权、移除歧义词。这两条已写进测试集做回归保护。
