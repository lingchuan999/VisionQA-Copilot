"""
阶段 3 零基础手算小脚本：用 10 个工地“未戴安全帽”样本，直观演示 TP / FP / FN 与 Precision / Recall。
运行命令：.venv-train/bin/python learning/03_metrics_handcalc.py
"""

# 假设工地照片里实际共有 10 个“未戴安全帽”的工人：
# - TP (True Positive，抓对了)：模型成功抓出 8 个真违规
# - FP (False Positive，误报/抓错了)：模型把 2 个戴了帽子的人错报成了违规
# - FN (False Negative，漏报/放跑了)：有 2 个真没戴帽子的工人模型没看见
# 【动手小练习修改处】：试着把 FP 改成 0、FN 改成 5（模拟把门槛调得很高），看看 Precision 和 Recall 怎么变？
TP = 8
FP = 2
FN = 2

precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0

print(f"TP(抓对了)={TP}, FP(误报)={FP}, FN(漏报)={FN}")
print(f"查准率 Precision = TP / (TP + FP) = {TP} / {TP + FP} = {precision:.2%}  (模型报的警里，有多少是真的)")
print(f"查全率 Recall    = TP / (TP + FN) = {TP} / {TP + FN} = {recall:.2%}  (所有真违规里，抓出来了多少)")
