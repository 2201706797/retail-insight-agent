# Retail Insight Agent

一个面向零售数据的对话式分析 Agent。用自然语言提问，系统自动完成 **意图识别 → 工具选择 → 参数解析 → 分析执行 → 结果自检**，返回带数字的中文业务结论。

基于 Kaggle [Sample Superstore](https://www.kaggle.com/datasets/binib1997/superstore) 数据集（9994 行真实零售订单、21 个字段）。

## 功能特性

- **9 个分析工具**：整体指标、地区对比、类别拆解、子类别利润、折扣影响、月度趋势、客户细分、商品排名、亏损分析
- **意图识别**：同义词扩展 + 关键词打分 + 长词/强信号词加权 + 置信度阈值
- **结果自检**：结论必须包含数字且非空；置信度不足时不调用工具，返回澄清提示
- **完整评测**：Baseline → Optimized 对比，27 条中文业务问题测试集，badcase 回归保护
- **多种运行方式**：命令行评测、FastAPI HTTP 服务、Kaggle Notebook

## 效果

| 指标 | Baseline（关键词匹配） | Optimized（打分召回 + 强信号） |
|---|---|---|
| 意图识别准确率（27 条测试集） | 25.9% | 100% |
| 工具调用成功率 | 40.7% | 100% |

测试集与打分规则同源，用于回归验证和方法演示；上述数值不代表跨领域泛化表现。评估真实泛化能力需要另行准备独立采集的用户问题集。

## 技术栈

Python · pandas · FastAPI · Jupyter / Kaggle Notebook · matplotlib · Git

## 项目结构

```
retail-insight-agent/
├── agent/
│   ├── tools.py        # 9 个分析工具（Function Calling 风格 schema）
│   ├── core.py         # Agent 引擎：意图识别 / 参数解析 / 工具选择 / 自检
│   ├── evaluator.py    # 评测 + 命令行演示
│   └── service.py      # FastAPI 服务
├── data/
│   ├── superstore.csv  # Sample Superstore 数据集（9994 行）
│   └── testset.json    # 27 条中文业务问题测试集
├── notebook/
│   └── Retail_Insight_Agent.ipynb  # 可在 Kaggle 直接运行的 Notebook
├── build_notebook.py
└── README.md
```

## 本地运行

```bash
pip install pandas fastapi uvicorn matplotlib

python -m agent.evaluator           # 命令行演示 + 评测结果
uvicorn agent.service:app --reload  # 启动 HTTP 服务，/docs 查看接口
```

HTTP 接口示例：

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "各个地区的销售额对比一下"}'
```

服务提供三个端点：`GET /health`（健康检查）、`GET /tools`（工具列表）、`POST /query`（提问）。

## Kaggle 运行

1. 打开 [Kaggle Notebooks](https://www.kaggle.com/code) → New Notebook
2. Add Data 搜索并添加 `Sample Superstore` 数据集
3. 上传 `notebook/Retail_Insight_Agent.ipynb`，或将单元格复制进去
4. Run All —— 若数据集路径不同，代码会自动回退到随附的 CSV

## 工作原理

用户问题经过分词后，先做同义词归一（如"打折 / 降价 / 优惠"统一映射到折扣分析），再按关键词打分选出意图；具体词和强信号词权重更高，以区分"最赚钱"与"最赚钱的商品"等相近问法。得分超过置信度阈值时调用对应工具并解析参数，执行分析后由自检环节校验结论是否包含有效数字。得分不足时返回澄清提示，不做猜测。

## 开发记录

评测集覆盖 27 条中文业务问题，优化后剩余 0 条 badcase。开发过程中出现过两条典型 badcase：

- "最赚钱的前五个商品"曾被误判为子类别分析（"最赚"同时命中两个意图），通过增加实体词强信号权重修复；
- "技术类产品的业绩怎么样"曾被误判为总览（"业绩"触发兜底规则），通过移除歧义词修复。

两条均已加入测试集，作为回归保护。
