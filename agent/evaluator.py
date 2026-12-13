"""评测：Baseline vs Optimized 的意图识别准确率 + 工具调用成功率，输出 badcase。"""
import json
import os
import pandas as pd
from . import core

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data():
    return pd.read_csv(os.path.join(BASE, "data", "superstore.csv"), encoding="latin-1")


def load_testset():
    with open(os.path.join(BASE, "data", "testset.json"), encoding="utf-8") as f:
        return json.load(f)


def evaluate(mode):
    df = load_data()
    ts = load_testset()
    correct = 0
    call_ok = 0
    badcases = []
    for item in ts:
        r = core.run(df, item["q"], mode=mode)
        hit = r["intent"] == item["intent"]
        called = r["tool"] is not None and r["self_check"] == "通过"
        correct += int(hit)
        call_ok += int(called)
        if not hit or not called:
            badcases.append({
                "q": item["q"], "expect": item["intent"],
                "got": r["intent"], "conf": r["confidence"],
                "self_check": r["self_check"],
            })
    return {
        "mode": mode,
        "total": len(ts),
        "intent_acc": correct / len(ts) * 100,
        "call_success": call_ok / len(ts) * 100,
        "badcases": badcases,
    }


def demo():
    df = load_data()
    qs = ["各个地区的销售额对比一下", "最赚钱的前五个商品", "打折降价会不会让利润变差？"]
    print("=== 演示：Agent 真实回答 ===")
    for q in qs:
        r = core.run(df, q, mode="optimized")
        print(f"\n问：{q}")
        print(f"  意图={r['intent']} 工具={r['tool']} 置信度={r['confidence']}")
        print(f"  答：{r['summary']}")
        print(f"  自检：{r['self_check']}")


if __name__ == "__main__":
    demo()
    print("\n=== 评测结果 ===")
    b = evaluate("baseline")
    o = evaluate("optimized")
    for r in (b, o):
        print(f"\n[{r['mode']}] 意图识别 {r['intent_acc']:.1f}% | "
              f"工具调用成功 {r['call_success']:.1f}% | "
              f"badcase {len(r['badcases'])}/{r['total']}")
    print(f"\n提升：意图识别 +{o['intent_acc']-b['intent_acc']:.1f}pp，"
          f"工具调用 +{o['call_success']-b['call_success']:.1f}pp")
    print(f"\n=== 剩余 badcase（{len(o['badcases'])} 条，用于迭代分析）===")
    for bc in o["badcases"]:
        print(f"  - {bc['q']} | 期望={bc['expect']} 实际={bc['got']} conf={bc['conf']}")
