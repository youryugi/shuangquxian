# 实验 13 的 18 组 + 要补判断依据的实验 12 参照组
NEW_DS2=$(for p in c_ t_; do for m in ev lw; do for a in plain band boxmask; do printf "%s%s_%s " $p $m $a; done; done; done)
NEW_DS1=$(for m in ev lw; do for a in plain band boxmask; do printf "d1_s224_%s_%s " $m $a; done; done)
REF_EV=$(for p in c_ t_ d1_s224_; do for a in off_none off_band off_boxmask nl_none nl_band bias_band; do printf "%s%s " $p $a; done; done)
