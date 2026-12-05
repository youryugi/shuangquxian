"""批量跑 5 折 × 多 seed 的实验矩阵（并行若干个进程；已有 metrics.json 的 run 跳过）。

    python run_seeds.py                                   # 默认 4 个实验 × 5 折 × seed 0-9，4 个并行
    python run_seeds.py --exps hbatbox_aug_none hbatbox_aug_abs --folds 0 --seeds 0 1 2 --jobs 2

每个 run 的控制台输出写到 <runs>/log_<exp>_f<fold>_seed<k>.txt，总日志 <runs>/run_seeds.log。
run 目录：<runs>/ds2/<exp>/f<fold>_seed<k>/；d1_* 实验（数据集 1，定义在 dataset1/d1_exps.py）在 <runs>/ds1/<exp>/ 下
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "shared" / "datasets"
PY = sys.executable
sys.path.insert(0, str(HERE / "dataset1"))
from d1_exps import D1_EXPS  # noqa: E402


def dataset_of(exp):
    """d1_* = 数据集 1，其余 = 数据集 2。"""
    if exp.startswith("d1old_"):      # 实验 11：数据集 1 + 旧标注（shared/datasets/ds1old_*）
        return "ds1old"
    return "ds1" if exp.startswith("d1_") else "ds2"

# 实验名 -> (数据目录后缀, 额外参数)
EXPS = {
    "hbatbox_aug_none": ("_hbatbox", ["--mode", "none", "--augment"]),   # 主设置：HBAT 派生框 + 翻转，无注意力
    "hbatbox_aug_abs":  ("_hbatbox", ["--mode", "abs", "--augment"]),    # 主设置：本文方法
    "aug_none":         ("",         ["--mode", "none", "--augment"]),   # 对照：官方框 + 翻转
    "aug_abs":          ("",         ["--mode", "abs", "--augment"]),
    "hbatbox_none":     ("_hbatbox", ["--mode", "none"]),
    "hbatbox_abs":      ("_hbatbox", ["--mode", "abs"]),
    "basic_none":       ("",         ["--mode", "none"]),
    "basic_abs":        ("",         ["--mode", "abs"]),
    # ── 第 7 轮：上限诊断，真实带直接当 gate 融合（训练 + 推理都给真实带）
    "hbatbox_aug_oracle":      ("_hbatbox", ["--mode", "oracle", "--augment"]),
    # ── 第 8 轮：把带的范围信息做进网络
    "hbatbox_aug_abs_extent":  ("_hbatbox", ["--mode", "abs", "--augment", "--fuse", "extent"]),        # a: 4 通道范围特征
    "hbatbox_aug_oracle_extent": ("_hbatbox", ["--mode", "oracle", "--augment", "--fuse", "extent"]),
    "hbatbox_aug_none_s4":     ("_hbatbox", ["--mode", "none", "--augment", "--det-stride", "4"]),     # b: 检测头在 56×56
    "hbatbox_aug_abs_s4":      ("_hbatbox", ["--mode", "abs", "--augment", "--det-stride", "4"]),
    # ── 第 9 轮：数据量曲线（训练子集只由 fold 决定，两臂相同）
    "hbatbox_aug_none_frac50": ("_hbatbox", ["--mode", "none", "--augment", "--train-frac", "0.5"]),
    "hbatbox_aug_abs_frac50":  ("_hbatbox", ["--mode", "abs", "--augment", "--train-frac", "0.5"]),
    "hbatbox_aug_none_frac25": ("_hbatbox", ["--mode", "none", "--augment", "--train-frac", "0.25"]),
    "hbatbox_aug_abs_frac25":  ("_hbatbox", ["--mode", "abs", "--augment", "--train-frac", "0.25"]),
    # ── 第 10 轮：λ 扫描 + gate 融合（尽职调查）
    "hbatbox_aug_abs_lam0.1":  ("_hbatbox", ["--mode", "abs", "--augment", "--lam-att", "0.1"]),
    "hbatbox_aug_abs_lam0.3":  ("_hbatbox", ["--mode", "abs", "--augment", "--lam-att", "0.3"]),
    "hbatbox_aug_abs_lam1.5":  ("_hbatbox", ["--mode", "abs", "--augment", "--lam-att", "1.5"]),
    "hbatbox_aug_abs_gate":    ("_hbatbox", ["--mode", "abs", "--augment", "--fuse", "gate"]),
    # ── 第 13 轮：对照——attention 头用填实的 HBAT 框当监督（masks_box，没有任何 band 形状），之后做同样的 mask → 框步骤
    "hbatbox_aug_boxmask":     ("_hbatbox", ["--mode", "abs", "--augment", "--mask-dir", "masks_box"]),
    # ── 第 16 轮：U 形解码的 attention 头，在 224×224 上输出和监督（--attn-head unet）；框掩码对照用同一个头
    "hbatbox_aug_abs_unet":     ("_hbatbox", ["--mode", "abs", "--augment", "--attn-head", "unet"]),
    "hbatbox_aug_boxmask_unet": ("_hbatbox", ["--mode", "abs", "--augment", "--attn-head", "unet", "--mask-dir", "masks_box"]),
    # ── 第 17 轮：train_param.py（第三项 = 脚本）。翻转增强修好（几何翻转）；box = 原 baseline 只修翻转，
    #    param = 顶点 + 真实 HBAT 参数，pseudo = 同结构、参数从框反推（只用框标注的对照）
    "hbatbox_augfix_none":   ("_hbatbox", ["--head", "box"], "train_param.py"),
    "hbatbox_augfix_param":  ("_hbatbox", ["--head", "param"], "train_param.py"),
    "hbatbox_augfix_pseudo": ("_hbatbox", ["--head", "pseudo"], "train_param.py"),
    # ── 2026-11-21：train_basic.py 的翻转 bug（目标偏 8 px）修好后重跑第 4–16 轮的核心 arm（参数与对应的 hbatbox_aug_* 相同）
    "hbatbox_flipfix_none":         ("_hbatbox", ["--mode", "none", "--augment"]),
    "hbatbox_flipfix_abs":          ("_hbatbox", ["--mode", "abs", "--augment"]),
    "hbatbox_flipfix_boxmask":      ("_hbatbox", ["--mode", "abs", "--augment", "--mask-dir", "masks_box"]),
    # 实验 5：counterfactual 训练（exp5_signal_edit/cf_edit.py），都在框检测器 baseline（--mode none）上，和 hbatbox_flipfix_none 配对
    "cf_band":                      ("_hbatbox", ["--mode", "none", "--augment", "--cf-edit", "band"]),
    "cf_band_noremove":             ("_hbatbox", ["--mode", "none", "--augment", "--cf-edit", "band", "--cf-remove", "0"]),
    "cf_box":                       ("_hbatbox", ["--mode", "none", "--augment", "--cf-edit", "box"]),
    "hbatbox_flipfix_oracle":       ("_hbatbox", ["--mode", "oracle", "--augment"]),
    "hbatbox_flipfix_abs_unet":     ("_hbatbox", ["--mode", "abs", "--augment", "--attn-head", "unet"]),
    "hbatbox_flipfix_boxmask_unet": ("_hbatbox", ["--mode", "abs", "--augment", "--attn-head", "unet", "--mask-dir", "masks_box"]),
    # 回归检查：--flip-legacy 应逐位复现旧的 hbatbox_aug_none
    "hbatbox_fliplegacy_none":      ("_hbatbox", ["--mode", "none", "--augment", "--flip-legacy"]),
    # 第 19 轮：固定测试集 + 嵌套训练子集（回应 R2-6）。每折测试集、验证集不变，训练集取 25 / 50 / 75%（子集只由 fold 决定，
    # 25 ⊂ 50 ⊂ 75 ⊂ 100，各 arm、各 seed 相同）；100% = 上面的 hbatbox_flipfix_*。必须 --workers 1。
    **{f"hbatbox_flipfix_{arm}_frac{p}": ("_hbatbox", args + ["--train-frac", f"0.{p}"])
       for p in (25, 50, 75)
       for arm, args in (("none", ["--mode", "none", "--augment"]),
                         ("abs", ["--mode", "abs", "--augment"]),
                         ("boxmask", ["--mode", "abs", "--augment", "--mask-dir", "masks_box"]))},
    # 第 20 轮（想法 6 + 7）：attention 损失按目标均衡 + 翼尖加权（make_weight_maps.py --beta 2）；box-mask 对照用同一规则的框权重图。
    # 与 hbatbox_flipfix_{abs,boxmask} 配对（同 seed 初始化、同数据顺序和翻转），必须 --workers 1。
    "hbatbox_flipfix_abs_wloss":     ("_hbatbox", ["--mode", "abs", "--augment", "--attn-weight-dir", "wmaps_band_b2"]),
    "hbatbox_flipfix_boxmask_wloss": ("_hbatbox", ["--mode", "abs", "--augment", "--mask-dir", "masks_box", "--attn-weight-dir", "wmaps_box_b2"]),
    # 第 21 轮：标注敏感性（make_annot_masks.py）。只换训练 / 验证集的 band 监督掩码，检测框和测试集不变；
    # 与 hbatbox_flipfix_{none,abs,boxmask} 配对，必须 --workers 1。
    **{f"hbatbox_flipfix_abs_ann_{lv}": ("_hbatbox", ["--mode", "abs", "--augment", "--mask-dir", f"masks_ann_{lv}"])
       for lv in ("t025", "t050", "t075", "t125", "t150", "t200", "tuni", "sp075", "sp125",
                  "ap2", "ap5", "sl10", "sl20", "rep1", "rep2")},
    # 实验 4（注意力机制对比，../exp4_attention/）：投稿版 Table III 的四个通用注意力模块，插在 band 融合的同一位置
    # （bottleneck 检测特征上），无监督；另加 unsup = 和 band 臂结构完全相同、attention 损失权重 0（不监督）。
    # 与 hbatbox_flipfix_{none,abs,boxmask} 配对（同 seed 初始化、同数据顺序和翻转），必须 --workers 1。
    **{f"hbatbox_flipfix_{b}": ("_hbatbox", ["--mode", "none", "--augment", "--attn-block", b])
       for b in ("se", "cbam", "nonlocal", "coord")},
    "hbatbox_flipfix_unsup": ("_hbatbox", ["--mode", "abs", "--augment", "--lam-att", "0"]),
    # 第 24 轮：attention 损失按 HBAT visibility 加权（make_weight_maps.py --vis clear=1,medium=2,weak=4，不做每图归一化），
    # 让 weak / medium 目标的 band 画出来；box-mask 对照用同一目标的同样权重。与 hbatbox_flipfix_{abs,boxmask} 配对，必须 --workers 1。
    "hbatbox_flipfix_abs_vis":     ("_hbatbox", ["--mode", "abs", "--augment", "--attn-weight-dir", "wmaps_band_vis124"]),
    "hbatbox_flipfix_boxmask_vis": ("_hbatbox", ["--mode", "abs", "--augment", "--mask-dir", "masks_box", "--attn-weight-dir", "wmaps_box_vis124"]),
    # 实验 6（../exp6_band_read/）：按 band 读特征，标注监督"取样点在哪"；与 hbatbox_flipfix_none 配对，必须 --workers 1
    **{f"read_{sup}": ("_hbatbox", ["--sup", sup], "../exp6_band_read/train_read.py")
       for sup in ("free", "box", "boxarc", "band", "oracle")},
    # 实验 7（../exp7_band_positive/）：把正样本格从框中心挪到曲线上；与 hbatbox_flipfix_none 配对，必须 --workers 1
    **{f"pos_{p}": ("_hbatbox", ["--pos", p], "../exp7_band_positive/train_pos.py")
       for p in ("center", "apex", "boxtop", "band", "boxarc", "box")},
    # 框反推顶点做正样本 + band 融合 / box-mask 融合，之后走拟合定框（exp7_band_positive/eval_fit.py）
    "pos_boxtop_abs":     ("_hbatbox", ["--pos", "boxtop", "--mode", "abs"], "../exp7_band_positive/train_pos.py"),
    "pos_boxtop_boxmask": ("_hbatbox", ["--pos", "boxtop", "--mode", "abs", "--mask-dir", "masks_box"], "../exp7_band_positive/train_pos.py"),
    # 实验 8（../exp8_fusion_path/）：改 band 进入检测器的结构；c_ = 框中心正样本，t_ = 框反推顶点。必须 --workers 1
    **{f"{pre}_{v}_{arm}": ("_hbatbox", ["--variant", v, "--arm", arm, "--pos", pos], "../exp8_fusion_path/train_path.py")
       for pre, pos in (("c", "center"), ("t", "boxtop"))
       for v, arms in (("orig", ("oracle",)), ("early", ("band", "boxmask", "oracle")),
                       ("strip", ("none", "band", "boxmask", "oracle")), ("nlattn", ("band", "boxmask")))
       for arm in arms if not (pos == "center" and v == "orig")},
    **{f"c_{v}_unsup": ("_hbatbox", ["--variant", v, "--arm", "unsup", "--pos", "center"], "../exp8_fusion_path/train_path.py")
       for v in ("early", "nlattn")},
    # 实验 9（../exp9_band_guided_nl/）：band 引导的 Non-local 融合；c_ = 框中心正样本，t_ = 框反推顶点。必须 --workers 1
    **{f"{pre}_{m}_{arm}": ("_hbatbox", ["--method", m, "--arm", arm, "--pos", pos], "../exp9_band_guided_nl/train_nl.py")
       for pre, pos in (("c", "center"), ("t", "boxtop"))
       for m, arms in (("nl", ("none", "band")), ("bias", ("band", "boxmask", "unsup")), ("aff", ("band", "boxmask")))
       for arm in arms},
    # 实验 9 在数据集 1 上的复现（主 config s224，框中心正样本）
    **{f"d1_s224_{m}_{arm}": ("_hbatbox", ["--method", m, "--arm", arm, "--pos", "center", "--copy-sampling", "one", "--input-size", "224"],
                              "../exp9_band_guided_nl/train_nl.py")
       for m, arm in (("nl", "none"), ("nl", "band"), ("bias", "band"), ("bias", "boxmask"))},
    # 实验 10 第 2 步：band 概率下限从 0.02 降到 0.001，Non-local 几乎只能从 band 上取信息
    **{f"c_strict_{arm}": ("_hbatbox", ["--method", "bias", "--arm", arm, "--pos", "center", "--eps", "0.001"], "../exp9_band_guided_nl/train_nl.py")
       for arm in ("band", "boxmask", "unsup")},
    # 实验 11（../exp11_ds1_old_annotation/）：数据集 1 用旧标注（selected_318_hbat），框中心正样本，s224
    **{f"d1old_{name}": ("_hbatbox", ["--method", m, "--arm", arm, "--pos", "center", "--copy-sampling", "one", "--input-size", "224"],
                         "../exp9_band_guided_nl/train_nl.py")
       for name, m, arm in (("none", "off", "none"), ("band", "off", "band"), ("boxmask", "off", "boxmask"), ("nl_none", "nl", "none"),
                            ("nl_band", "nl", "band"), ("bias_band", "bias", "band"), ("bias_boxmask", "bias", "boxmask"))},
    # 实验 12（../exp12_split_v2/）：v2 划分上重跑。全部用 train_nl.py（--method off 与实验 1 / 实验 7 的训练逐位相同，且会缓存 attention 给定框用）。
    # 前缀：c_ = 数据集 2 框中心正样本，t_ = 数据集 2 框反推顶点，d1_s224_ = 数据集 1 新标注，d1old_ = 数据集 1 旧标注
    **{f"{pre}{name}": ("_hbatbox", ["--method", m, "--arm", arm, "--pos", pos, *extra], "../exp9_band_guided_nl/train_nl.py")
       for pre, pos, extra in (("c_", "center", []), ("t_", "boxtop", []),
                               ("d1_s224_", "center", ["--copy-sampling", "one", "--input-size", "224"]),
                               ("d1old_", "center", ["--copy-sampling", "one", "--input-size", "224"]))
       for name, m, arm in (("off_none", "off", "none"), ("off_band", "off", "band"), ("off_boxmask", "off", "boxmask"))},
    # 实验 13（../exp13_band_evidence/）：① ev 监督判断依据 / ② lw band 加权的局部注意力；在 v2 划分上，前缀同实验 12
    **{f"{pre}{m}_{arm}": ("_hbatbox", ["--method", m, "--arm", arm, "--pos", pos, *extra], "../exp13_band_evidence/train_ev.py")
       for pre, pos, extra in (("c_", "center", []), ("t_", "boxtop", []), ("d1_s224_", "center", ["--copy-sampling", "one", "--input-size", "224"]))
       for m in ("ev", "lw") for arm in ("plain", "band", "boxmask")},
    # 实验 14（../exp14_fit_layer/）：可微拟合层，训练时加拟合损失；在 v2 划分上（--datasets ../shared/datasets_v2），前缀同实验 12
    **{f"{pre}fl_{arm}": ("_hbatbox", ["--arm", arm, "--pos", pos, *extra], "../exp14_fit_layer/train_fl.py")
       for pre, pos, extra in (("c_", "center", []), ("t_", "boxtop", []), ("d1_s224_", "center", ["--copy-sampling", "one", "--input-size", "224"]))
       for arm in ("band", "boxmask")},
}
EXPS.update(D1_EXPS)   # 数据集 1：dataset1/d1_exps.py
# 实验 15（../exp15_band_attention/）：方法插件 methods/<名字>.py 自动注册。
# c_ba_<名字>_<arm> = 数据集 2 框中心正样本；d1old_ba_<名字>_<arm> = 数据集 1 旧标注（都在 v2 工作副本里跑）。
_BA = HERE.parent / "exp15_band_attention" / "methods"
if _BA.is_dir():
    for _f in sorted(_BA.glob("*.py")):
        if _f.stem.startswith("_"):
            continue
        for _arm in ("band", "boxmask", "unsup", "none", "boxarc", "xfband", "insband", "xfbox", "insbox"):
            EXPS[f"c_ba_{_f.stem}_{_arm}"] = ("_hbatbox", ["--method", _f.stem, "--arm", _arm], "../exp15_band_attention/train_ba.py")
            EXPS[f"d1old_ba_{_f.stem}_{_arm}"] = ("_hbatbox", ["--method", _f.stem, "--arm", _arm, "--copy-sampling", "one", "--input-size", "224"],
                                                 "../exp15_band_attention/train_ba.py")
            # 实验 16：数据集 1 新标注（s224，与实验 12 的 d1_s224_* 同设置）
            EXPS[f"d1_s224_ba_{_f.stem}_{_arm}"] = ("_hbatbox", ["--method", _f.stem, "--arm", _arm, "--copy-sampling", "one", "--input-size", "224"],
                                                   "../exp15_band_attention/train_ba.py")
DEFAULT_EXPS = ["hbatbox_aug_none", "hbatbox_aug_abs", "aug_none", "aug_abs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=DEFAULT_EXPS, choices=list(EXPS))
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--runs", default=str(HERE / "runs_cv"))
    ap.add_argument("--jobs", type=int, default=4, help="并行进程数")
    ap.add_argument("--workers", type=int, default=2, help="每个进程的 DataLoader worker 数")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--datasets", default=str(DATASETS), help="数据目录；实验 14 在本机用 ../shared/datasets_v2（v2 划分）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    log = open(runs / "run_seeds.log", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    # 顺序：同一 (fold, seed) 的各实验相邻，配对的两臂尽量一起完成
    jobs = []
    for fold in args.folds:
        for seed in args.seeds:
            for exp in args.exps:
                suffix, extra, *script = EXPS[exp]
                script = script[0] if script else "train_basic.py"
                ds = dataset_of(exp)
                data = Path(args.datasets) / f"{ds}_f{fold}_s100{suffix}"
                run_dir = runs / ds / exp / f"f{fold}_seed{seed}"
                if (run_dir / "metrics.json").exists():
                    continue
                if not data.exists():
                    raise SystemExit(f"dataset dir missing: {data} (run prepare_data.py --dataset {ds} --fold {fold} first)")
                cmd = [PY, "-X", "utf8", str(HERE / script), "--data", str(data), "--exp", exp, "--seed", str(seed),
                       "--runs", str(runs), "--fold-in-path", "--workers", str(args.workers), *extra, *args.extra]
                jobs.append((exp, fold, seed, cmd))
    say(f"{len(jobs)} runs to do  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    if args.dry_run:
        for exp, fold, seed, cmd in jobs:
            print(exp, fold, seed, " ".join(cmd[3:]))
        return

    running = []   # (proc, exp, fold, seed, logfile, t0)
    t_start = time.time()
    done = 0
    while jobs or running:
        while jobs and len(running) < args.jobs:
            exp, fold, seed, cmd = jobs.pop(0)
            lf = open(runs / f"log_{exp}_f{fold}_seed{seed}.txt", "w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE))
            running.append((p, exp, fold, seed, lf, time.time()))
        time.sleep(2)
        still = []
        for p, exp, fold, seed, lf, t0 in running:
            if p.poll() is None:
                still.append((p, exp, fold, seed, lf, t0))
                continue
            lf.close()
            done += 1
            try:
                last = (runs / f"log_{exp}_f{fold}_seed{seed}.txt").read_text(encoding="utf-8").strip().splitlines()[-1]
            except Exception:
                last = ""
            say(f"[{done}] {exp} f{fold} seed{seed} rc={p.returncode} {time.time() - t0:.0f}s | {last[:160]}")
        running = still
    say(f"ALL_DONE in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
