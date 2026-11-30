#!/usr/bin/env python3
"""大修看板：读卡片，生成 OVERVIEW.md。只用标准库。

  python board.py                刷新 OVERVIEW.md
  python board.py ok W-INTRO-1   确认该段的中文、English 已跟上上游（可一次给多个 ID）
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYNC = ROOT / "sync.json"
OUT = ROOT / "OVERVIEW.md"
LAYERS = ["思路", "中文", "English"]
ICON = {"有结果": "✅", "进行中": "🟡", "未做": "❌"}


def parse(path):
    """'## ID 标题' 开一张卡；'- 键: 值' 是字段；'### 层名' 之后是该层正文。"""
    cards, card, layer = [], None, None
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        head = re.match(r"^## (\S+)\s*(.*)$", line)
        if head:
            card = {"id": head[1], "title": head[2], "fields": {}, "layers": {}, "body": [],
                    "link": f"{path.relative_to(ROOT).as_posix()}#L{n}"}
            cards.append(card)
            layer = None
            continue
        if card is None:
            continue
        sub = re.match(r"^### (\S+)\s*$", line)
        if sub:
            layer = sub[1]
            card["layers"][layer] = []
            continue
        if layer:
            card["layers"][layer].append(line)
            continue
        field = re.match(r"^- ([^:：]+)[:：]\s*(.*)$", line)
        if field:
            card["fields"][field[1].strip()] = field[2].strip()
        else:
            card["body"].append(line)
    for c in cards:
        c["layers"] = {k: "\n".join(v).strip() for k, v in c["layers"].items()}
        c["body"] = "\n".join(c["body"]).strip()
    return cards


def refs(card, key):
    return [x for x in re.split(r"[,，、\s]+", card["fields"].get(key, "")) if x]


def digest(*texts):
    return hashlib.sha1("\x00".join(t.strip() for t in texts).encode()).hexdigest()[:10]


def upstream(block, layer, evidence):
    """中文 依赖 思路 + 引用的证据卡；English 依赖 中文。"""
    if layer == "English":
        return digest(block["layers"].get("中文", ""))
    cited = []
    for e in refs(block, "证据"):
        c = evidence.get(e)
        if c:
            cited.append(json.dumps([c["title"], c["fields"], c["body"]], ensure_ascii=False))
    return digest(block["layers"].get("思路", ""), *cited)


def state(block, layer, evidence, sync):
    if not block["layers"].get(layer):
        return "—"
    if layer == "思路":
        return "✅"
    stamp = sync.get(block["id"], {}).get(layer)
    if stamp is None:
        return "❔"
    return "✅" if stamp == upstream(block, layer, evidence) else "⚠️"


def load():
    claims = parse(ROOT / "claims.md")
    comments = parse(ROOT / "comments.md")
    evidence = parse(ROOT / "evidence.md")
    blocks = [b for p in sorted((ROOT / "writing").glob("*.md")) for b in parse(p)]
    return claims, comments, evidence, blocks


def main():
    claims, comments, evidence, blocks = load()
    ev = {c["id"]: c for c in evidence}
    sync = json.loads(SYNC.read_text(encoding="utf-8")) if SYNC.exists() else {}

    if len(sys.argv) > 1:
        if sys.argv[1] != "ok" or len(sys.argv) < 3:
            sys.exit(__doc__)
        by_id = {b["id"]: b for b in blocks}
        for bid in sys.argv[2:]:
            if bid not in by_id:
                sys.exit(f"没有这个段落 ID: {bid}")
            b = by_id[bid]
            sync[bid] = {k: upstream(b, k, ev) for k in LAYERS[1:] if b["layers"].get(k)}
        SYNC.write_text(json.dumps(sync, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")

    cm = {c["id"]: c for c in comments}
    cl = {c["id"]: c for c in claims}
    problems = []
    all_cards = claims + comments + evidence + blocks
    ids = [c["id"] for c in all_cards]
    for d in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"ID 重复: {d}")
    for c in all_cards:
        for key, table in (("意见", cm), ("主张", cl), ("证据", ev)):
            for r in refs(c, key):
                if r not in table:
                    problems.append(f"[{c['id']}]({c['link']}) 引用了不存在的{key} `{r}`")
    for c in evidence:
        if c["fields"].get("状态") not in ICON:
            problems.append(f"[{c['id']}]({c['link']}) 状态要写 有结果 / 进行中 / 未做")
        for target in re.findall(r"\]\(([^)#]+)", c["fields"].get("来源", "")):
            if not (ROOT / target).exists():
                problems.append(f"[{c['id']}]({c['link']}) 来源文件不存在: {target}")

    def link(c):
        return f"[{c['id']}]({c['link']})"

    def ev_cell(card):
        return " ".join(f"{ICON.get(ev[e]['fields'].get('状态'), '?')}{link(ev[e])}"
                        for e in refs(card, "证据") if e in ev) or "—"

    def users(key, target):
        return [b for b in blocks if target in refs(b, key)]

    def where(bs):
        return " ".join(link(b) for b in bs) or "**无**"

    for c in comments:
        if not any(not b["id"].startswith("A-") for b in users("意见", c["id"])) \
                and c["fields"].get("改稿") != "不需要":
            problems.append(f"{link(c)} 没有任何正文段落回应它")
        if not any(b["id"].startswith("A-") for b in users("意见", c["id"])):
            problems.append(f"{link(c)} 没有回复信段落")
    for c in claims:
        if not users("主张", c["id"]):
            problems.append(f"{link(c)} 没有写作段落接手")
    for b in blocks:
        for layer in LAYERS[1:]:
            s = state(b, layer, ev, sync)
            up = "思路或证据卡" if layer == "中文" else "中文"
            if s == "⚠️":
                problems.append(f"{link(b)} 的{layer}过期：{up}改过了")
            elif s == "❔":
                problems.append(f"{link(b)} 的{layer}还没确认（看过后运行 `python board.py ok {b['id']}`）")

    out = ["# 大修看板", "",
           "自动生成，不要手改。改卡片后运行 `python board.py`。用法见 [README.md](README.md)。", "",
           "实验：✅ 有结果　🟡 进行中　❌ 未做　｜　写作：✅ 已跟上　⚠️ 上游改过　❔ 未确认　— 空", "",
           f"## 待处理（{len(problems)}）", ""]
    out += [f"- {p}" for p in problems] or ["无"]

    out += ["", "## 1. 要守住的说法", "",
            "| 说法 | 现状 | 谁在质疑 | 手上的实验 | 还要做 | 落点 |", "|---|---|---|---|---|---|"]
    for c in claims:
        if c["fields"].get("类型") == "力保":
            out.append(f"| {link(c)} {c['title']} | **{c['fields'].get('现状', '?')}** | "
                       f"{', '.join(refs(c, '意见'))} | {ev_cell(c)} | {c['fields'].get('还要做', '—')} | {where(users('主张', c['id']))} |")
    out += ["", "让步和跟着改的地方：", "", "| 说法 | 类型 | 意见 | 实验 | 落点 |", "|---|---|---|---|---|"]
    for c in claims:
        if c["fields"].get("类型") != "力保":
            out.append(f"| {link(c)} {c['title']} | {c['fields'].get('类型', '?')} | {', '.join(refs(c, '意见'))} | "
                       f"{ev_cell(c)} | {where(users('主张', c['id']))} |")

    out += ["", "## 2. 要应对的审稿意见", "",
            "| 意见 | 要点 | 打法 | 实验 | 牵动的说法 | 正文落点 | 回复信 中 / EN |", "|---|---|---|---|---|---|---|"]
    for c in comments:
        hit = " ".join(link(x) for x in claims if c["id"] in refs(x, "意见")) or "—"
        us = users("意见", c["id"])
        body = [b for b in us if not b["id"].startswith("A-")]
        ans = [b for b in us if b["id"].startswith("A-")]
        reply = " ".join(f"{link(b)} {state(b, '中文', ev, sync)} {state(b, 'English', ev, sync)}"
                         for b in ans) or "**无**"
        place = "不需要" if not body and c["fields"].get("改稿") == "不需要" else where(body)
        out.append(f"| {link(c)} | {c['title']} | {c['fields'].get('打法', '?')} | {ev_cell(c)} | {hit} | {place} | {reply} |")

    out += ["", "## 3. 实验 → 服务于谁", "",
            "| 实验 | 状态 | 内容 | 说法 | 意见 | 写作段落 |", "|---|---|---|---|---|---|"]
    for c in evidence:
        e = c["id"]
        out.append("| {} | {} | {} | {} | {} | {} |".format(
            link(c), ICON.get(c["fields"].get("状态"), "?"), c["title"],
            ", ".join(x["id"] for x in claims if e in refs(x, "证据")) or "—",
            ", ".join(x["id"] for x in comments if e in refs(x, "证据")) or "—",
            " ".join(link(b) for b in users("证据", e)) or "—"))

    out += ["", "## 4. 写作进度", "",
            "| 段落 | 内容 | 思路 | 中文 | English |", "|---|---|---|---|---|"]
    for b in blocks:
        marks = " | ".join(state(b, layer, ev, sync) for layer in LAYERS)
        out.append(f"| {link(b)} | {b['title']} | {marks} |")

    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"已写 {OUT}；意见 {len(comments)}，主张 {len(claims)}，证据 {len(evidence)}，"
          f"段落 {len(blocks)}，待处理 {len(problems)}")
    for p in problems:
        print(" -", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p))


if __name__ == "__main__":
    main()
