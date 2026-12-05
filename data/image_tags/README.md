# 数据集 1 图像标记（2026-12-05）

**只是标记，不代表排除。** 数据集、划分、训练和评估都不读这个文件；以后要做"去掉某类图"的对照分析时，按标记选图。

- `image_tags_ds1.json`：用户在 `index.html` 里看图后导出的标记（`images[item].tags`，`note`）。键是 split 文件里的 item id。
- `index.html` + `img/`：标记页，由 `tools/annotation/tag_images.py` 生成；已有 json 时以它为初值。

| 标记 | 含义 | 张数 |
|---|---|---|
| `dense_row` | 顶部一整排密集小 ^（官方逐个标，3249 只标了部分） | 9 |
| `large_tail` | 强反射下的长振铃列，band 带大 tail | 14 |
| `flat_rebar` | 浅层扁平钢筋排（3170–3188），v1 的 50 个 run 里 TP 全为 0 | 10 |
| `category_doubt` | 类别标 pipe 但纹理同 `dense_row`（3243、3249） | 2 |
| `exclude` | 用户倾向排除（仅倾向，未执行） | 24 |

选图示例：
```python
import json
tags = json.load(open("data/image_tags/image_tags_ds1.json", encoding="utf-8"))["images"]
marked = {k for k, v in tags.items() if "exclude" in v["tags"]}
```
