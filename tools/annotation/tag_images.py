"""数据集 1 的图像标记页：给图打标记（密集排 / 大 tail / 扁平钢筋排 / 类别存疑 / 备注），以后按标记选择是否排除。

页面 data/image_tags/index.html：每张图一张叠图（绿 = 当前 HBAT band，黄线 = 去掉 tail 的第一道弧），
下面是勾选框。目标数 >= 7 或 tail >= 图高 15% 的图排在前面，并按分组预先勾好；其余图在后面，默认不勾。
勾选存在浏览器里（刷新不丢）；点"导出"下载 image_tags_ds1.json，放到 data/image_tags/ 下即为正式标记。
已有 data/image_tags/image_tags_ds1.json 时，页面以它为初值。

用法（仓库根目录）：
    python -X utf8 tools/annotation/tag_images.py
"""
import html
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/revision/shared"))
from common import DATASETS, hbat_objects, load_image, load_json, load_split  # noqa: E402
import hbat  # noqa: E402

OUT = REPO / "data/image_tags"
TAGS = [("dense_row", "密集小 ^ 排"), ("large_tail", "大 tail（振铃列）"), ("flat_rebar", "浅层扁平钢筋排"),
        ("category_doubt", "类别存疑"), ("exclude", "倾向排除")]
DENSE = {"3241", "3243", "3249", "3254", "3262", "3263", "3264", "3269", "3279"}
FLAT = {"3170", "3172", "3174", "3176", "3178", "3180", "3182", "3184", "3186", "3188"}


def main():
    sp = load_split("ds1")["items"]
    ann = load_json(DATASETS["ds1"]["hbat_json"])
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    saved = OUT / "image_tags_ds1.json"
    saved = load_json(saved)["images"] if saved.exists() else {}
    cards = []
    for k, it in sp.items():
        objs, _ = hbat_objects(ann, k, it, it["eval_file"])
        objs = objs or []
        img, size = load_image("ds1", k, it["eval_file"])
        mt = max([float(o.get("tail") or 0) for o in objs] or [0]) / size[1]
        sug = []
        if k in DENSE:
            sug.append("dense_row")
        if k in FLAT:
            sug.append("flat_rebar")
        if mt >= 0.15:
            sug.append("large_tail")
        if k in DENSE and it.get("category") == "pipe":
            sug.append("category_doubt")
        flagged = bool(sug) or len(objs) >= 7
        im = Image.fromarray(img[:, :, ::-1]) if img is not None else Image.open(REPO / it["eval_file"])
        im = im.convert("RGB").resize(size)
        ov = Image.new("RGBA", size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for o in objs:
            poly, _ = hbat.hyperbola_band_polygon(o)
            if poly:
                od.polygon(poly, fill=(0, 255, 0, 45), outline=(0, 255, 0, 255))
                if (o.get("tail") or 0) > 0:
                    p2, _ = hbat.hyperbola_band_polygon(o, tail_scale=0)
                    od.line(p2 + [p2[0]], fill=(255, 230, 0, 255), width=2)
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").resize((480, 480))
        im.save(OUT / "img" / f"{k}.jpg", quality=88)
        cards.append({"item": k, "category": it.get("category"), "n": len(objs), "tail": round(mt, 2),
                      "flagged": flagged, "tags": saved.get(k, {}).get("tags", sug), "note": saved.get(k, {}).get("note", "")})
    cards.sort(key=lambda c: (not c["flagged"], c["item"] not in DENSE, c["item"] not in FLAT, -c["tail"], c["item"]))
    data = json.dumps(cards, ensure_ascii=False)
    tags = json.dumps(TAGS, ensure_ascii=False)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>数据集 1 图像标记</title><style>
body{{font-family:sans-serif;margin:0;background:#f4f4f4}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;z-index:9;display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
button{{font-size:15px;padding:6px 14px;cursor:pointer}}
.grid{{display:flex;flex-wrap:wrap;gap:10px;padding:12px}}
.card{{background:#fff;border:2px solid #ddd;border-radius:6px;width:480px;padding:6px}}
.card.tagged{{border-color:#e67e22}} .card img{{width:480px;display:block}}
.card label{{display:inline-block;margin:3px 8px 3px 0;font-size:14px}}
.card input[type=text]{{width:100%;box-sizing:border-box;margin-top:4px}}
h2{{margin:12px 16px 0}} small{{color:#666}}
</style></head><body>
<header><b>数据集 1 图像标记</b>
<span id=stat></span>
<label><input type=checkbox id=onlyflag checked> 只看重点图（目标多 / tail 大）</label>
<button id=exp>导出 image_tags_ds1.json</button>
<small>绿 = HBAT band；黄线 = 去掉 tail 的第一道弧。勾选自动保存在本浏览器。导出后把文件放到 data/image_tags/。</small>
</header>
<div class=grid id=grid></div>
<script>
const CARDS={data}, TAGS={tags}, KEY='imgtags_ds1_v1';
let st=JSON.parse(localStorage.getItem(KEY)||'null');
if(!st){{st={{}};CARDS.forEach(c=>st[c.item]={{tags:c.tags,note:c.note}});}}
const save=()=>{{localStorage.setItem(KEY,JSON.stringify(st));stat();}};
function stat(){{const c={{}};Object.values(st).forEach(v=>v.tags.forEach(t=>c[t]=(c[t]||0)+1));
document.getElementById('stat').textContent=TAGS.map(([k,l])=>l+' '+(c[k]||0)).join('　');}}
function render(){{const g=document.getElementById('grid');g.innerHTML='';
const only=document.getElementById('onlyflag').checked;
CARDS.filter(c=>!only||c.flagged).forEach(c=>{{const s=st[c.item]||(st[c.item]={{tags:[],note:''}});
const d=document.createElement('div');d.className='card'+(s.tags.length?' tagged':'');
d.innerHTML=`<img loading=lazy src="img/${{c.item}}.jpg"><b>${{c.item}}</b> <small>${{c.category}} · ${{c.n}} 个目标 · 最大 tail ${{c.tail}}H</small><br>`+
TAGS.map(([k,l])=>`<label><input type=checkbox data-t="${{k}}" ${{s.tags.includes(k)?'checked':''}}> ${{l}}</label>`).join('')+
`<input type=text placeholder="备注" value="${{(s.note||'').replace(/"/g,'&quot;')}}">`;
d.querySelectorAll('input[type=checkbox]').forEach(cb=>cb.onchange=()=>{{const t=cb.dataset.t;
s.tags=cb.checked?[...new Set([...s.tags,t])]:s.tags.filter(x=>x!==t);d.classList.toggle('tagged',s.tags.length>0);save();}});
d.querySelector('input[type=text]').oninput=e=>{{s.note=e.target.value;save();}};
g.appendChild(d);}});stat();}}
document.getElementById('onlyflag').onchange=render;
document.getElementById('exp').onclick=()=>{{const out={{dataset:'ds1',tags:Object.fromEntries(TAGS),exported:new Date().toISOString(),
images:Object.fromEntries(Object.entries(st).filter(([k,v])=>v.tags.length||v.note).sort())}};
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{{type:'application/json'}}));
a.download='image_tags_ds1.json';a.click();}};
render();
</script></body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"{OUT / 'index.html'}  ({sum(c['flagged'] for c in cards)} 张重点图 / 共 {len(cards)} 张)")


if __name__ == "__main__":
    main()
