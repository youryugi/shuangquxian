"""两个数据集的标注核对页：(一) HBAT 和官方框对不上的；(二) 可能漏标的。读当前标注，补完可以重跑。

(一) 和官方框对不上（HBAT 每条 band 推出的框 vs 官方框，匹配 = IoU >= 0.3 或一方中心落在另一方框里）
    O  官方有框、HBAT 没有 band（也没有挂这个官方框的 unparam 记录）
    H  HBAT 有 band、官方没有框；标注时选了 gt_box_id = none 的记为"标注时确认官方漏标"
    D  配上了，但两框 IoU < 0.2（两种框的 IoU 中位数 0.53 / 0.65，只标差得明显的）
    U  unparam：只有官方框，没有 band
(二) 可能漏标：data/missing_label_audit/candidates_ds{1,2}.json 里的 A（检测器共识）和 C（官方增强图标了），
    按当前 HBAT 标注重新判断：已被 band 框覆盖的标"已补"，其余"未处理"。

输出 data/label_audit/：
    index.html                    两类分开、按数据集分节，每张图一张叠图 + 问题清单
    ds{1,2}/<item>.png            叠图：绿 = HBAT band（细框 = 由 band 推出的框）、蓝虚线 = 官方框，
                                  标号见图例
    only_{mismatch,missing}_ds{1,2}.txt   给 hbat.py --only 用
    summary.json
用法（仓库根目录）：
    python -X utf8 tools/annotation/audit_labels.py
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/revision/shared"))
from common import (DATASETS, hbat_objects, load_image, load_json, load_split,  # noqa: E402
                    official_boxes)
import hbat  # noqa: E402

OUT = REPO / "data/label_audit"
PREV = REPO / "data/missing_label_audit"
D_IOU = 0.2  # 两种框的 IoU 中位数只有 0.53（ds1）/ 0.65（ds2），0.5 会标出大半，只留差得明显的
HBAT_CMD = {
    "ds1": "python -X utf8 tools/annotation/hbat.py --folder data/primary_roboflow/hbat/images "
           "--only data/label_audit/{lst} --hints data/label_audit/{hint} --out data/primary_roboflow/hbat",
    "ds2": "python -X utf8 tools/annotation/hbat.py --folder data/additional_utilities/original/original_Utilities "
           "--gt data/additional_utilities/original/gt_boxes_official_aug6 --only data/label_audit/{lst} --hints data/label_audit/{hint} "
           "--out data/additional_utilities/hbat",
}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def related(a, b):
    return iou(a, b) >= 0.3 or center_in(a, b) or center_in(b, a)


def r1(b):
    return [round(float(v), 1) for v in b]


def analyse(ds):
    split = load_split(ds)
    ann = load_json(DATASETS[ds]["hbat_json"])
    prev = load_json(PREV / f"candidates_{ds}.json")["images"] if (PREV / f"candidates_{ds}.json").exists() else {}
    prev_by_item = {v["item"]: v for v in prev.values()}
    recs = []
    for item_id, item in sorted(split["items"].items()):
        f = item["eval_file"]
        objs, key = hbat_objects(ann, item_id, item, f)
        objs = objs or []
        img, size = load_image(ds, item_id, f)
        off = official_boxes(ds, item_id, item, f, size)
        bands = []   # (obj index, box, obj)
        unparam = []
        for i, o in enumerate(objs):
            b = hbat.hyperbola_to_bbox(o, size)
            if b is None:
                unparam.append((i, o))
            else:
                bands.append((i, [b["x1"], b["y1"], b["x1"] + b["width"], b["y1"] + b["height"]], o))
        unparam_gids = {o.get("gt_box_id") for _, o in unparam if o.get("gt_box_id") is not None}

        mism = []
        # O: official box without band
        for j, ob in enumerate(off):
            if any(related(bb, ob) for _, bb, _ in bands):
                continue
            if j in unparam_gids:
                mism.append({"kind": "U", "box": r1(ob), "note": f"官方框 {j} 只有 unparam 记录，没有 band"})
            else:
                mism.append({"kind": "O", "box": r1(ob), "note": f"官方框 {j} 里没有 HBAT band"})
        # H / D: band vs official
        for i, bb, o in bands:
            rel = [(iou(bb, ob), j) for j, ob in enumerate(off) if related(bb, ob)]
            if not rel:
                why = "标注时确认官方漏标（gt_box_id = none）" if o.get("gt_box_id") is None else \
                      f"挂在官方框 {o.get('gt_box_id')} 上，但位置对不上"
                mism.append({"kind": "H", "box": r1(bb), "note": f"band {i}（{o.get('param_status')}）官方没有框：{why}"})
                continue
            best, j = max(rel)
            if best < D_IOU:
                mism.append({"kind": "D", "box": r1(bb), "box_official": r1(off[j]),
                             "note": f"band {i}（{o.get('param_status')}）和官方框 {j} IoU {best:.2f}"})

        miss = []
        p = prev_by_item.get(item_id)
        if p:
            cands = [("A", e["box"], f"检测器共识 {int(e['support'] * 100)}%") for e in p["A_detector"]] + \
                    [("C", e["box"], "官方增强图 aug" + "".join(map(str, e["augs"])) + " 标了") for e in p["C_other_aug"]]
            for kind, b, why in cands:
                done = [i for i, bb, _ in bands if related(b, bb)]
                miss.append({"kind": kind, "box": r1(b), "note": why,
                             "status": f"已补（band {done[0]}）" if done else "未处理"})
        recs.append({"item": item_id, "hbat_key": key or Path(f).name, "file": f, "size": list(size),
                     "img": img, "bands": bands, "unparam": unparam, "official": off,
                     "category": item.get("category"), "mismatch": mism, "missing": miss})
    return recs


def draw(r, path, marks):
    if r["img"] is not None:
        im = Image.fromarray(r["img"][:, :, ::-1])
    else:
        im = Image.open(REPO / r["file"]).convert("RGB")
    im = im.convert("RGB").resize(tuple(r["size"]))
    s = max(1.0, 640 / r["size"][0])
    im = im.resize((int(r["size"][0] * s), int(r["size"][1] * s)))
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for _, _, o in r["bands"]:
        poly, _ = hbat.hyperbola_band_polygon(o)
        if poly:
            od.polygon([(x * s, y * s) for x, y in poly], fill=(0, 255, 0, 60), outline=(0, 200, 0, 255))
    im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    d = ImageDraw.Draw(im)
    S = lambda b: [v * s for v in b]
    for ob in r["official"]:
        x1, y1, x2, y2 = S(ob)
        for x in np.arange(x1, x2, 8):
            d.line([x, y1, min(x + 4, x2), y1], fill=(60, 120, 255), width=2)
            d.line([x, y2, min(x + 4, x2), y2], fill=(60, 120, 255), width=2)
        for y in np.arange(y1, y2, 8):
            d.line([x1, y, x1, min(y + 4, y2)], fill=(60, 120, 255), width=2)
            d.line([x2, y, x2, min(y + 4, y2)], fill=(60, 120, 255), width=2)
    for i, bb, _ in r["bands"]:
        d.rectangle(S(bb), outline=(0, 160, 0), width=1)
        d.text((S(bb)[2] - 10, S(bb)[1] + 2), str(i), fill=(0, 255, 0))
    col = {"O": (255, 150, 0), "U": (255, 220, 0), "H": (255, 0, 255), "D": (0, 230, 230),
           "A": (255, 0, 0), "C": (200, 0, 255)}
    for n, e in enumerate(marks, 1):
        c = col[e["kind"]] if e.get("status", "未处理") == "未处理" else (150, 150, 150)
        d.rectangle(S(e["box"]), outline=c, width=3)
        d.text((S(e["box"])[0] + 3, S(e["box"])[1] + 2), f"{e['kind']}{n}", fill=c)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


LEGEND_MISM = ("绿 = HBAT band（细框 = band 推出的框，数字 = band 序号）；蓝虚线 = 官方框。"
               "<b style='color:#f90'>O</b> 官方有框、没 band；<b style='color:#cc0'>U</b> 只有 unparam；"
               "<b style='color:#f0f'>H</b> 有 band、官方没框；<b style='color:#0bb'>D</b> 配上但 IoU &lt; 0.2")
LEGEND_MISS = ("绿 = HBAT band；蓝虚线 = 官方框。<b style='color:red'>A</b> 检测器共识（% = 报出它的 run 比例）；"
               "<b style='color:#c0f'>C</b> 官方增强图标了、这张没标；灰 = 已被当前 band 覆盖（已补）")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, sections = {}, {"mismatch": [], "missing": []}
    for ds in ("ds1", "ds2"):
        recs = analyse(ds)
        sm = {"n_images": len(recs)}
        for part in ("mismatch", "missing"):
            flagged = [r for r in recs if r[part]]
            if part == "missing":
                todo = [r for r in flagged if any(e["status"] == "未处理" for e in r["missing"])]
            else:
                todo = flagged
            kinds = {}
            for r in flagged:
                for e in r[part]:
                    k = e["kind"] + ("" if part == "mismatch" or e["status"] == "未处理" else "_done")
                    kinds[k] = kinds.get(k, 0) + 1
            sm[part] = {"n_images": len(flagged), "n_images_todo": len(todo), "by_kind": kinds}
            lst = f"only_{part}_{ds}.txt"
            with open(OUT / lst, "w", encoding="utf-8") as fh:
                fh.write(f"# audit_labels.py {part} {ds}，配合 hbat.py --only\n")
                for r in todo:
                    fh.write(f"{r['hbat_key']}  # {r['item']} " + "; ".join(
                        f"{e['kind']}{n}" for n, e in enumerate(r[part], 1)
                        if part == "mismatch" or e["status"] == "未处理") + "\n")
            # hbat.py --hints：每张图要检查的位置，编号与核对页 / 叠图一致
            hints = {r["hbat_key"]: {"size": r["size"], "boxes": [
                {"box": e["box"], "tag": f"{e['kind']}{n}",
                 "text": e["note"] + (f"（{e['status']}）" if "status" in e else ""),
                 "done": e.get("status", "未处理") != "未处理"}
                for n, e in enumerate(r[part], 1)]} for r in flagged}
            json.dump(hints, open(OUT / f"hints_{part}_{ds}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            h = [f"<h3>{ds}：{len(flagged)} / {len(recs)} 张"
                 + (f"（未处理 {len(todo)} 张）" if part == "missing" else "") + f" — {html.escape(json.dumps(kinds, ensure_ascii=False))}</h3>",
                 f"<p><code>{html.escape(HBAT_CMD[ds].format(lst=lst, hint='hints_' + part + '_' + ds + '.json'))}</code></p>"]
            order = sorted(flagged, key=lambda r: (not any(e.get("status", "未处理") == "未处理" for e in r[part]),
                                                   -len(r[part]), r["item"]))
            for r in order:
                png = Path(part) / ds / f"{r['item']}.png"
                draw(r, OUT / png, r[part])
                li = "".join(
                    f"<li{' style=color:gray' if e.get('status', '未处理') != '未处理' else ''}>"
                    f"<b>{e['kind']}{n}</b> {html.escape(e['note'])}"
                    + (f" — {e['status']}" if "status" in e else "") + "</li>"
                    for n, e in enumerate(r[part], 1))
                h.append(f"<div class=card><img src='{png.as_posix()}'><div><b>{html.escape(r['item'])}</b> "
                         f"({html.escape(str(r['category'] or ''))}) band {len(r['bands'])} / unparam {len(r['unparam'])} "
                         f"/ 官方 {len(r['official'])}<br><small>{html.escape(r['hbat_key'])}</small>"
                         f"<label style='float:right'><input type=checkbox class=chk data-k='{part}/{ds}/{r['item']}'> 已看</label>"
                         f"<ul>{li}</ul></div></div>")
            sections[part].append("\n".join(h))
        summary[ds] = sm
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>标注核对</title><style>
body{{font-family:sans-serif;margin:16px;max-width:1400px}} .card{{display:inline-flex;gap:8px;margin:6px;padding:6px;
border:1px solid #ccc;border-radius:6px;vertical-align:top;width:660px;flex-direction:column}}
.card img{{width:640px}} .card ul{{margin:4px 0;padding-left:18px}} .card.seen{{opacity:.45}}
code{{background:#eee;padding:2px 4px;font-size:12px}} nav a{{margin-right:12px}}</style></head><body>
<h1>标注核对</h1><nav><a href='#mismatch'>一、和官方框对不上</a><a href='#missing'>二、可能漏标</a></nav>
<pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=1))}</pre>
<h2 id=mismatch>一、和官方框对不上</h2><p>{LEGEND_MISM}</p>{''.join(sections['mismatch'])}
<h2 id=missing>二、可能漏标</h2><p>{LEGEND_MISS}</p>{''.join(sections['missing'])}
<script>
document.querySelectorAll('.chk').forEach(c=>{{const k='audit:'+c.dataset.k;c.checked=localStorage.getItem(k)==='1';
const card=c.closest('.card');card.classList.toggle('seen',c.checked);
c.onchange=()=>{{localStorage.setItem(k,c.checked?'1':'0');card.classList.toggle('seen',c.checked);}};}});
</script></body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
