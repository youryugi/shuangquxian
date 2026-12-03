"""PBST = PBT（第 1 级）+ BST 的第 2 级（实验 15 第 2 轮，pbt + bst）。

第 1 级 = methods/pbt.py 的整个网络和全部损失，原样：注意力头 A（56×56，经 bc.consume 一次）→ 读图器 R + pbt_fuse
  → 三个检测头 → hm1 / wh1 / off1；教师前向（corrupt 后的真实掩码）、检测感知 KD、BN 冻结统计，全部由 pbt.extra_loss 做
  （readout 只到第 1 级的头，不经第 2 级）。
第 2 级 = methods/bst.py 的第 2 级，原样（追踪算子 / 描述子直接调用 bst.BSTNet._trace / _descriptor，参数取 bst 的 OPTS；
  门、并集框、hm2 的代码逐行照抄 bst.forward，只把"融合后的特征"换成 pbt_fuse 的输出）：
  无参数的脊对比追踪（no_grad、fp32，A detach，第 1 级框 detach 做种子），训练时块丢弃只乘在脊上读数（bst 审查后的规则：
  丢弃只删支持、不会在填实 / 均匀图上造假脊）；描述子 D；门 g = valid · sigmoid(4·(score − 2) + MLP([P, D]))（末层零初始化）；
  第 1 级框与追踪框软并集（残差 wh / off）；hm2 = hm1 + conv([P, D])（末层零初始化）。
  返回 (hm2, wh2, off2, a_logit)，trainer 的检测损失 + 0.7·BCE+Dice 作用在第 2 级输出上；
  extra_loss = pbt.extra_loss（教师 + KD）+ bst.extra_loss（第 1 级 hm1 / wh1 / off1 的检测损失，权重 lam_s1 = 1）。

注意力图 A 只经 bc.consume 一次，读图器和追踪都用它：uniform / gt 消融两处一起换。

初始化：先按 pbt 的 RNG 顺序建 pbt 的全部模块（PBTNet.__init__：基类 → seed + 20000 → pbt_reader / pbt_fuse），
再 torch.manual_seed(seed + 30000) 建 bst_proj / bst_gate / bst_hm。所以同 seed 下 pbt 的全部参数与 pbt.build 逐位相同；
门强制关（bst_force_gate = 0）、零初始化的 hm 头 → 初始化时输出与 pbt 逐位相同（检查见 README / 报告）。

与 bst.py 的唯一差别：训练时块丢弃的专用 generator 用 seed + 40000（bst 是 seed + 30000）。pbt 的 corrupt 已经用
seed + 30000 的 CUDA generator，同 seed 的两个 Philox 流会给出相同的随机数（丢弃块与厚度 / 竖条扰动相关），所以错开。
OPTS = pbt.OPTS ∪ bst.OPTS（键不重叠），build() 时把值写回两个模块的 OPTS（--opt 覆盖因此对两边都生效）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
from methods import bst, pbt

ARMS = ("band", "boxmask", "unsup")

assert not (set(pbt.OPTS) & set(bst.OPTS)), "pbt / bst 的 OPTS 键重叠"
OPTS = {**pbt.OPTS, **bst.OPTS}

GEN_OFFSET = 40000   # 第 2 级块丢弃 generator 的 seed 偏移（pbt 的 corrupt 用 30000）


def _sync_opts():
    """把 pbst.OPTS 的值原地写进 pbt.OPTS / bst.OPTS（两个模块的函数按自己的全局 OPTS 读参数）。"""
    for mod in (pbt, bst):
        for k in mod.OPTS:
            mod.OPTS[k] = OPTS[k]


def _check_opts():
    for mod in (pbt, bst):
        for k in mod.OPTS:
            assert mod.OPTS[k] == OPTS[k], f"OPTS 不同步：{k}"


class PBSTNet(pbt.PBTNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)     # pbt 的全部模块，RNG 顺序与 pbt.build 相同
        self.seed = seed = init_seed
        torch.manual_seed(seed + 30000)
        mid = bc.MID
        self.bst_proj = nn.Sequential(nn.Conv2d(mid, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.bst_gate = nn.Sequential(nn.Conv2d(28, 32, 1), nn.ReLU(inplace=True), nn.Conv2d(32, 4, 1))
        self.bst_hm = nn.Sequential(nn.Conv2d(28, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        for m in (self.bst_gate[-1], self.bst_hm[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self._gen = None
        self.bst_force_gate = None    # 只用于检查：把门固定成常数（0 = 关）

    # bst 的追踪算子与描述子，原样调用（_trace 读 bst.OPTS，训练时用 self._generator 做块丢弃）
    _trace = bst.BSTNet._trace
    _descriptor = staticmethod(bst.BSTNet._descriptor)

    def _generator(self, dev):
        if self._gen is None or self._gen.device != dev:
            self._gen = torch.Generator(device=dev)
            self._gen.manual_seed(self.seed + GEN_OFFSET)
        return self._gen

    def _stage2(self, A, feat, hm1, wh1, off1):
        """bst.forward 的第 2 级（逐行照抄；feat = 送进第 1 级检测头的融合特征）。"""
        dt = A.device.type
        with torch.autocast(device_type=dt, enabled=False):
            t = self._trace(A.detach().float(), wh1.detach().float(), off1.detach().float())
            D = self._descriptor(t)
        P = self.bst_proj(feat)
        Z = torch.cat([P, D.to(P.dtype)], 1)
        hm2 = hm1 + self.bst_hm(Z)
        gl = self.bst_gate(Z)
        with torch.autocast(device_type=dt, enabled=False):
            o = bst.OPTS
            g = t["valid"][:, None] * torch.sigmoid(o["w_s"] * (t["score"][:, None] - o["score_thr"]) + gl.float())
            if self.bst_force_gate is not None:
                g = torch.full_like(g, float(self.bst_force_gate))
            wh1f, off1f = wh1.float(), off1.float()
            G, S = bc.G_DET, bc.S_DET
            yi, xi = torch.meshgrid(torch.arange(G, device=A.device, dtype=torch.float32),
                                    torch.arange(G, device=A.device, dtype=torch.float32), indexing="ij")
            oc = off1f.clamp(-0.5, 0.5)           # 与解码一致的第 1 级框（不 detach：梯度经并集回到 wh1 / off1）
            cx = (xi + oc[:, :1]) * S; cy = (yi + oc[:, 1:]) * S
            w = wh1f[:, :1] * bc.IMG; h = wh1f[:, 1:] * bc.IMG
            T = t["T"]
            d1 = g[:, 0:1] * F.relu(cx - w / 2 - T[:, 0:1])     # 左边外扩量
            d2 = g[:, 1:2] * F.relu(cy - h / 2 - T[:, 1:2])     # 上
            d3 = g[:, 2:3] * F.relu(T[:, 2:3] - (cx + w / 2))   # 右
            d4 = g[:, 3:4] * F.relu(T[:, 3:4] - (cy + h / 2))   # 下
            # 并集框 = 第 1 级框按 d 外扩；写成残差，g = 0 时 wh2 / off2 与第 1 级逐位相同
            wh2 = wh1f + torch.cat([d1 + d3, d2 + d4], 1) / bc.IMG
            off2 = off1f + torch.cat([d3 - d1, d4 - d2], 1) / (2 * S)
        return hm2, wh2, off2, g, t["valid"]

    def forward(self, x, band=None):
        assert not bst.OPTS["trace_grad_A"], "trace_grad_A=True 没有实现"
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)        # 唯一一次 consume：读图器与追踪共用
        fz = self.pbt_fuse(torch.cat([feat, self.pbt_reader(A)], dim=1))   # = pbt.readout(feat, A) 里的融合特征
        hm1, wh1, off1 = self.heatmap_head(fz), torch.sigmoid(self.wh_head(fz)), self.offset_head(fz)
        hm2, wh2, off2, g, valid = self._stage2(A, fz, hm1, wh1, off1)
        if self.training:
            # pbt.extra_loss 要 feat（bottleneck，教师 / KD 前向用 detach 的）与 m_s；bst.extra_loss 要第 1 级输出与门
            self.aux.update(feat=feat, m_s=A, hm1=hm1, wh1=wh1, off1=off1, g=g.detach(), valid=valid.detach())
        return hm2, wh2, off2, a_logit


def build(arm, seed):
    assert arm in ARMS, arm
    _sync_opts()
    return bc.paired(PBSTNet, seed, use_attn=True, extra_prefixes=("pbt_", "bst_"), init_seed=seed)


def extra_loss(model, b, arm):
    """pbt 的教师 + KD（作用于第 1 级 readout）+ bst 的第 1 级检测损失（lam_s1 = 1）。"""
    _check_opts()
    l_pbt, info = pbt.extra_loss(model, b, arm)
    l_s1, info_s1 = bst.extra_loss(model, b, arm)
    return l_pbt + l_s1, {**info, **info_s1}
