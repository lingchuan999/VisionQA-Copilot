"""
阶段 8 中文 RAG 验证脚本：
构建 6 篇工地安全 SOP 的 FAISS 向量索引，并用 10 道测试题（8 道工地规范 + 2 道超纲题）
实测 Top-3 召回准确性、出处引用与超纲拒答效果。
运行命令：.venv-app/bin/python learning/06_embedding_demo.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.sop_store import SOPVectorStore

# 【动手小练习修改处】：试着把相似度拒答门槛从 0.48 改成 0.70 或 0.20，看看超纲题和正常题的表现怎么变化？
MIN_SCORE = 0.48

TEST_QUERIES = [
    ("工地上有人没戴安全帽，安全员几分钟内必须叫停？怎么处理？", True),
    ("当月累计两次不戴安全帽会扣几分？", True),
    ("夜间施工穿反光背心有什么具体时间段和要求？", True),
    ("打磨切割时没戴护目镜应该怎么处置？", True),
    ("高速旋转钻床作业可以戴松散的线手套吗？", True),
    ("叉车周围几米内不能站人？如果同时有人没穿反光衣怎么上报？", True),
    ("系统判定 REVIEW 人工复核是什么原因？安全员多久内要确认？", True),
    ("一天内同一种违规达到几次或者异常率超过多少需要升级上报？", True),
    ("今天北京的天气预报是多少度？", False),  # 超纲题 1
    ("Python 里的列表 list 怎么按降序排序？", False),  # 超纲题 2
]


def main() -> None:
    store = SOPVectorStore()
    n_chunks = store.build_and_save()
    print(f"已构建中文 SOP 向量库: 共 {n_chunks} 个语义切片 (向量维度={store.index.d}, 设备=CPU)\n")

    passed = 0
    for idx, (q, should_match) in enumerate(TEST_QUERIES, start=1):
        res = store.search(q, top_k=3, min_score=MIN_SCORE)
        ok = res["matched"] == should_match
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        expect_str = "应命中" if should_match else "应拒答"
        if res["matched"]:
            top1 = res["results"][0]
            print(f"[{idx:2d}] {tag} ({expect_str}) | Top1={top1['score']:.3f} | 出处={top1['source']}#{top1['section']} | 问：{q}")
        else:
            print(f"[{idx:2d}] {tag} ({expect_str}) | 最高分={res['best_score']:.3f} (<{MIN_SCORE}) -> 触发安全拒答 | 问：{q}")

    print(f"\n=== 阶段 8 RAG 10 题验证汇总: {passed}/{len(TEST_QUERIES)} 通过 ===")


if __name__ == "__main__":
    main()
