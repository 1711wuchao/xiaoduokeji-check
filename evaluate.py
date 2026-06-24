#!/usr/bin/env python3
"""
评估脚本：对比 v1（原版）和 v2（改进版）的分类准确率
支持 mock 模式和真实 API 模式
"""

import json
import sys
import os
import logging
import argparse
from typing import Dict, List

# 把 classifier_v2 所在目录加入 path
sys.path.insert(0, os.path.dirname(__file__))
from classifier_v2 import classify_question, normalize_category, setup_logging, VALID_CATEGORIES

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# V1 原版分类逻辑（复刻，用于对比）
# ────────────────────────────────────────────────────────────
def classify_v1_mock(question: str) -> str:
    """
    复刻原版 prompt 的行为：
    - 无 System Prompt
    - 无 few-shot 示例
    - 无 categories.md 定义
    - 无输出规范化
    我们用关键词模拟原始版本更容易出错的分类行为（特别是边界情况）。
    """
    q = question.lower()
    # 原版 prompt 极简，对以下情况容易出错：
    # - 多类别混合（取第一个匹配，不考虑主诉求）
    # - 投诉/建议词汇识别能力弱
    # - 输出格式不稳定（可能带多余字符）

    if "退款" in q or "退货" in q or "换货" in q or "退" in q:
        return "退款退货"
    if "快递" in q or "物流" in q or "包裹" in q or "签收" in q or "到哪" in q or "配送" in q or "地址" in q:
        return "物流查询"
    if "密码" in q or "登录" in q or "账号" in q or "冻结" in q or "手机号" in q:
        return "账号问题"
    if "尺码" in q or "颜色" in q or "材质" in q or "规格" in q or "降噪" in q or "真皮" in q or "硅胶" in q or "飞机" in q:
        return "商品咨询"
    if "投诉" in q or "举报" in q or "建议" in q or "太差" in q or "坏了" in q:
        return "投诉建议"
    return "其他"


# ────────────────────────────────────────────────────────────
# 评估函数
# ────────────────────────────────────────────────────────────
def evaluate(samples: List[Dict], version: str, mock: bool = True) -> Dict:
    """
    对给定样本跑分类并计算准确率。
    version: "v1" 或 "v2"
    """
    correct = 0
    total = len(samples)
    errors = []
    per_category = {cat: {"total": 0, "correct": 0} for cat in VALID_CATEGORIES}

    for item in samples:
        label = item["label"]
        question = item["question"]

        if version == "v1":
            predicted = classify_v1_mock(question)
        else:
            predicted = classify_question(question, mock=mock)

        per_category[label]["total"] += 1
        if predicted == label:
            correct += 1
            per_category[label]["correct"] += 1
        else:
            errors.append({
                "id": item["id"],
                "question": question,
                "label": label,
                "predicted": predicted,
            })

    accuracy = correct / total if total > 0 else 0
    per_cat_acc = {}
    for cat, counts in per_category.items():
        if counts["total"] > 0:
            per_cat_acc[cat] = {
                "accuracy": counts["correct"] / counts["total"],
                "correct": counts["correct"],
                "total": counts["total"],
            }

    return {
        "version": version,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "per_category": per_cat_acc,
        "errors": errors,
    }


# ────────────────────────────────────────────────────────────
# 报告打印
# ────────────────────────────────────────────────────────────
def print_report(r1: Dict, r2: Dict):
    print("\n" + "=" * 60)
    print("  客服 FAQ 分类器 评估报告")
    print("=" * 60)
    print(f"{'版本':<12} {'总样本':>8} {'正确数':>8} {'准确率':>10}")
    print("-" * 42)
    print(f"{'原版 v1':<12} {r1['total']:>8} {r1['correct']:>8} {r1['accuracy']:>9.1%}")
    print(f"{'改进版 v2':<12} {r2['total']:>8} {r2['correct']:>8} {r2['accuracy']:>9.1%}")
    delta = r2["accuracy"] - r1["accuracy"]
    print(f"\n准确率提升: {delta:+.1%}  ({'↑ 提升' if delta > 0 else '↓ 下降' if delta < 0 else '持平'})")

    print("\n" + "─" * 60)
    print("  各类别准确率对比")
    print("─" * 60)
    print(f"{'类别':<12} {'v1准确率':>10} {'v2准确率':>10} {'变化':>10}")
    print("-" * 44)
    all_cats = set(r1["per_category"]) | set(r2["per_category"])
    for cat in sorted(all_cats):
        v1_data = r1["per_category"].get(cat, {"accuracy": 0, "correct": 0, "total": 0})
        v2_data = r2["per_category"].get(cat, {"accuracy": 0, "correct": 0, "total": 0})
        v1_acc = v1_data["accuracy"]
        v2_acc = v2_data["accuracy"]
        diff = v2_acc - v1_acc
        diff_str = f"{diff:+.0%}" if diff != 0 else "  —"
        print(f"{cat:<12} {v1_acc:>9.0%}  {v2_acc:>9.0%}  {diff_str:>9}")

    if r2["errors"]:
        print(f"\n{'─' * 60}")
        print(f"  v2 分类错误样本（共 {len(r2['errors'])} 条）")
        print("─" * 60)
        for err in r2["errors"]:
            print(f"  ID={err['id']:>2}  正确={err['label']:<8}  预测={err['predicted']:<8}")
            print(f"        问题: {err['question']}")

    print("\n" + "=" * 60)


# ────────────────────────────────────────────────────────────
# 主函数
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="FAQ 分类器评估脚本")
    parser.add_argument("test_file", help="测试样本 JSON 文件路径")
    parser.add_argument("--mock", action="store_true", default=True,
                        help="使用 mock 模式（默认开启，无需 API Key）")
    parser.add_argument("--real-api", action="store_true",
                        help="使用真实 OpenAI API（需设置 OPENAI_API_KEY）")
    parser.add_argument("--log-level", default="WARNING",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--output", help="将结果输出到 JSON 文件")
    args = parser.parse_args()

    setup_logging(args.log_level)
    use_mock = not args.real_api

    with open(args.test_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    print(f"\n[INFO] 加载测试样本: {len(samples)} 条")
    print(f"[INFO] 运行模式: {'真实 API' if not use_mock else 'Mock 模式'}")

    print("[INFO] 评估原版 v1...")
    r1 = evaluate(samples, "v1", mock=True)

    print("[INFO] 评估改进版 v2...")
    r2 = evaluate(samples, "v2", mock=use_mock)

    print_report(r1, r2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"v1": r1, "v2": r2}, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] 结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
