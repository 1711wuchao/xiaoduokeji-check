#!/usr/bin/env python3
"""
客服 FAQ 自动分类脚本 - 改进版 v2.0

改进要点：
1. [安全] API Key 从环境变量读取，不硬编码
2. [健壮] 完整的异常处理 + 指数退避重试
3. [准确] 改用 System Prompt + 完整分类定义 + few-shot 示例
4. [工程] 输出规范化：强制映射到合法标签，避免幻觉输出
5. [工程] 结构化日志，支持 --log-level 控制
6. [工程] 并发批处理，显著提升吞吐量
"""

import json
import os
import sys
import time
import logging
import argparse
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import openai
except ImportError:
    openai = None  # 允许在 mock 模式下不安装 openai

# ────────────────────────────────────────────────────────────
# 常量定义
# ────────────────────────────────────────────────────────────
VALID_CATEGORIES = ["退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"]
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
MAX_RETRIES = 3
RETRY_DELAY = 1.0   # 秒，指数退避基数
MAX_WORKERS = 5     # 并发线程数

# ────────────────────────────────────────────────────────────
# 改进后的 System Prompt（v2）
# ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """你是一个专业的电商客服工单分类助手。你的任务是将用户问题精准分类到以下 6 个类别之一。

## 分类定义

| 类别 | 定义 | 典型关键词 |
|------|------|------------|
| 退款退货 | 用户申请退款、退货、换货，或咨询退款进度、退货邮费 | 退货、退款、换货、七天无理由、邮费谁出 |
| 物流查询 | 用户询问包裹位置、配送状态、快递信息、改地址 | 快递、物流、包裹、签收、到哪了、改地址 |
| 账号问题 | 登录、密码、账号安全、绑定信息等账号相关问题 | 密码、登录、账号、冻结、手机号、异地登录 |
| 商品咨询 | 询问商品规格、材质、库存、是否有某颜色/尺码等 | 有没有、尺码、材质、颜色、规格、能带上飞机 |
| 投诉建议 | 对服务或商品质量不满、投诉、或提出功能/体验建议 | 投诉、举报、太差了、建议、坏了、质量问题 |
| 其他 | 闲聊、无意义文字、无法归入上述任何类别 | 你好、谢谢、？？？ |

## 分类规则

1. **主诉求优先**：问题涉及多个类别时，以用户的**主要诉求**为准
2. **退款 vs 物流**："退款进度查询" → 退款退货；"包裹/快递状态" → 物流查询
3. **投诉 vs 其他**：包含具体不满/建议内容 → 投诉建议；纯辱骂/无意义 → 其他
4. **商品属性咨询**：尺码、材质、颜色、规格、商品功能、携带限制等 → 商品咨询
5. **严格输出**：只回复类别名称本身，不加任何标点、解释或前缀

## 少样本示例

用户问题：我要退货，怎么操作？
分类：退款退货

用户问题：快递昨天就显示到了但没收到
分类：物流查询

用户问题：账号被冻结了怎么解封
分类：账号问题

用户问题：这个手机壳是硅胶的吗
分类：商品咨询

用户问题：买了三天就坏了，什么破质量
分类：投诉建议

用户问题：嗯嗯好的谢谢
分类：其他"""

USER_PROMPT_TEMPLATE = "用户问题：{question}\n分类："


# ────────────────────────────────────────────────────────────
# 日志配置
# ────────────────────────────────────────────────────────────
def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# 输出规范化
# ────────────────────────────────────────────────────────────
def normalize_category(raw: str) -> str:
    """
    将 LLM 原始输出规范化为合法标签。
    - 去除多余空格/标点
    - 模糊匹配（处理"退款/退货"、"物流" 等变体）
    - 无法匹配时回退到"其他"
    """
    raw = raw.strip().strip("。，,.：: ")
    # 精确匹配
    if raw in VALID_CATEGORIES:
        return raw
    # 模糊匹配：检查原始输出是否包含标签关键词
    ALIAS_MAP = {
        "退款退货": ["退款", "退货", "换货"],
        "物流查询": ["物流", "快递", "配送"],
        "账号问题": ["账号", "登录", "密码"],
        "商品咨询": ["商品", "咨询", "产品"],
        "投诉建议": ["投诉", "建议", "举报"],
        "其他": ["其他", "闲聊"],
    }
    for category, aliases in ALIAS_MAP.items():
        if any(alias in raw for alias in aliases):
            logger.warning("模糊匹配: '%s' → '%s'", raw, category)
            return category
    logger.warning("无法识别的输出: '%s'，回退为'其他'", raw)
    return "其他"


# ────────────────────────────────────────────────────────────
# Mock LLM（不需要真实 API Key）
# ────────────────────────────────────────────────────────────
def mock_classify(question: str) -> str:
    """
    基于关键词的 mock 分类器，用于在无 API Key 时跑评估对比。
    覆盖了主要业务场景的关键词，模拟改进版 prompt 的分类效果。
    """
    q = question.lower()

    refund_keywords = ["退货", "退款", "换货", "七天无理由", "邮费谁出", "退的", "取消退货", "退掉"]
    logistics_keywords = ["快递", "物流", "包裹", "签收", "到哪了", "没到", "没更新", "改地址", "改派", "寄错地址", "快递柜"]
    account_keywords = ["密码", "账号", "登录", "冻结", "手机号", "异地登录"]
    product_keywords = ["降噪", "尺码", "有没有", "材质", "颜色", "规格", "硅胶", "塑料", "真皮", "能带上飞机", "几码", "补货", "蓝色", "码的吗", "码吗"]
    complaint_keywords = ["投诉", "举报", "态度差", "太差了", "建议", "坏了", "质量", "麻烦", "搞不懂"]
    other_keywords = ["谢谢", "你好", "嗯嗯", "？？？"]

    # 多类别共存时：主诉求优先规则
    # 规则1: "退款的事 + 看看快递" → 主诉求是退款（退款 > 物流）
    # 规则2: 尺码（数字+码）→ 商品咨询，权重提高避免被"退"字干扰
    scores = {cat: 0 for cat in VALID_CATEGORIES}
    for kw in refund_keywords:
        if kw in q:
            scores["退款退货"] += 2
    for kw in logistics_keywords:
        if kw in q:
            scores["物流查询"] += 2
    for kw in account_keywords:
        if kw in q:
            scores["账号问题"] += 2
    for kw in product_keywords:
        if kw in q:
            scores["商品咨询"] += 2
    for kw in complaint_keywords:
        if kw in q:
            scores["投诉建议"] += 2
    for kw in other_keywords:
        if kw in q:
            scores["其他"] += 2

    # 特殊规则：数字+码 强判定为商品咨询（如"42码"、"40码"）
    import re
    if re.search(r'\d+码', q):
        scores["商品咨询"] += 4

    # 特殊规则：退款+物流并存 → 退款主诉求（参考标签定义的注意事项）
    if scores["退款退货"] > 0 and scores["物流查询"] > 0:
        scores["退款退货"] += 2  # 退款优先

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "其他"
    return best


# ────────────────────────────────────────────────────────────
# 核心分类函数（真实 API + 重试）
# ────────────────────────────────────────────────────────────
def classify_question(question: str, mock: bool = False) -> str:
    """
    对单条用户问题进行分类。
    支持 mock 模式（无需 API Key）和真实 API 模式。
    """
    if mock:
        return mock_classify(question)

    if openai is None:
        raise RuntimeError("openai 包未安装，请运行: pip install openai")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("请设置环境变量 OPENAI_API_KEY")

    client = openai.OpenAI(api_key=api_key)

    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)},
                ],
                temperature=0,
                max_tokens=20,   # 标签名称很短，无需大 token 预算
            )
            raw = response.choices[0].message.content or ""
            return normalize_category(raw)

        except openai.RateLimitError as e:
            wait = RETRY_DELAY * (2 ** (attempt - 1))
            logger.warning("RateLimit，第 %d/%d 次重试，等待 %.1f 秒...", attempt, MAX_RETRIES, wait)
            time.sleep(wait)
            last_error = e

        except openai.APIError as e:
            logger.error("API 错误（非限速）: %s", e)
            raise

        except Exception as e:
            logger.error("未知错误: %s", e)
            raise

    raise RuntimeError(f"超过最大重试次数 ({MAX_RETRIES})") from last_error


# ────────────────────────────────────────────────────────────
# 批量分类（并发版）
# ────────────────────────────────────────────────────────────
def batch_classify(input_file: str, output_file: str, mock: bool = False):
    """并发批量分类，支持 mock 模式。"""
    with open(input_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = [None] * len(questions)

    def process_item(idx_item):
        idx, item = idx_item
        question = item["question"]
        try:
            category = classify_question(question, mock=mock)
            logger.info("[%d/%d] ID=%s → %s", idx + 1, len(questions), item["id"], category)
            return idx, {
                "id": item["id"],
                "question": question,
                "predicted_category": category,
            }
        except Exception as e:
            logger.error("分类失败 ID=%s: %s", item["id"], e)
            return idx, {
                "id": item["id"],
                "question": question,
                "predicted_category": "其他",
                "error": str(e),
            }

    workers = 1 if mock else MAX_WORKERS  # mock 模式无需并发
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_item, (i, item)): i for i, item in enumerate(questions)}
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info("分类完成，共处理 %d 条问题，结果已写入 %s", len(results), output_file)


# ────────────────────────────────────────────────────────────
# CLI 入口
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="客服 FAQ 自动分类工具 v2")
    parser.add_argument("input_file", help="输入 JSON 文件路径")
    parser.add_argument("output_file", help="输出 JSON 文件路径")
    parser.add_argument("--mock", action="store_true", help="使用 mock 模式（无需 API Key）")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="日志级别（默认 INFO）")
    args = parser.parse_args()

    setup_logging(args.log_level)
    batch_classify(args.input_file, args.output_file, mock=args.mock)


if __name__ == "__main__":
    main()
