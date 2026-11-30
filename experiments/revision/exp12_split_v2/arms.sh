# 实验 12 的 28 组（run_seeds.py 的名字）：数据集 2 两套正样本 14 组，数据集 1 新 / 旧标注 14 组
A="off_none off_band off_boxmask nl_none nl_band bias_band bias_boxmask"
DS2=$(for p in c_ t_; do for a in $A; do printf "%s%s " $p $a; done; done)
DS1=$(for p in d1_s224_ d1old_; do for a in $A; do printf "%s%s " $p $a; done; done)
