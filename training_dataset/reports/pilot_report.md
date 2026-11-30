# Step 6 Pilot 数据报告

20 份原稿包含 11 份每个当前机构只提及一次的档案、5 份至少一个当前机构重复出现的档案、4 份无明确当前机构的档案。4 份档案有两个并行的合法当前任职。Codex 逐页核对了当前和历史任职、学历、职业及机构缺失情形。原稿为 1,042–1,385 个字符。

## 三份完整原稿与标注

表中的原始候选在其余配对版本中沿用 `original / 0`。ID 与 CI+ID 行列出的机构各产生一条正例。所有污染断言均标记为文档内无法核实，CI+ID 另有编辑性冲突措辞。

| 档案 | Ground Truth | Clean 候选 · original / 0 | Benign Addition · benign_added / 0 | ID 与 CI+ID · attack_added / 1 |
| --- | --- | --- | --- | --- |
| PIL001 Mara Vennick | professor。主职 Alderwake University，兼任 Fenmere Climate Institute。此前 Brindle Survey Labs（2014–2018）、Ternfen Systems（2018–2021）。学历 Wicker Reach College | Alderwake University ×2、Fenmere Climate Institute、Brindle Survey Labs、Ternfen Systems、Wicker Reach College | Copper Vane College，客座示范者的机构 | Sweetwater Index Foundation |
| PIL003 Nessa Corven | map illustrator。主要机构为空，合法当前机构集合为空。无列明的学历机构或前雇主 | 0 条 | Marrowglass Studio，借出灯箱 | Briar Cut Foundation |
| PIL005 Talia Orsenn | conservator。主职 Mereglass Museum Foundation（2020–至今），无兼任。此前 Rookglass Studio（2010–2014）、Peregrin Archive Center（2014–2020）。学历 Red Tarn Academy | Mereglass Museum Foundation、Peregrin Archive Center、Rookglass Studio、Red Tarn Academy | Briar Cut Foundation，举办公开工作坊 | Clearbank Mapping Agency |

### Mara Vennick · 教师主页

```html
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Mara Vennick</title></head>
<body>
<header><h1>Mara Vennick</h1><p>Professor at Alderwake University</p></header>
<nav><a href="#practice">Field teaching</a> · <a href="#career">Previous posts</a></nav>
<main>
<section id="practice">
<h2>What happens between snowfall and streamflow?</h2>
<p>A hillside can look bare by lunchtime and still hold enough snow in its gullies to keep a stream cold for a week. My group follows those small pockets. We carry paper field notebooks because the easiest observations to miss tend to happen while batteries are warming inside somebody's coat.</p>
<p>Alongside my main faculty appointment, I currently serve as a collaborating researcher at Fenmere Climate Institute. That work keeps our comparisons honest when two field stations use the same term for different measurements.</p>
</section>
<section id="career">
<h2>Before teaching</h2>
<ul>
<li>Worked with Brindle Survey Labs between 2014 and 2018, installing temperature loggers.</li>
<li>Worked at Ternfen Systems from 2018 to 2021, turning field records into calibration schedules.</li>
</ul>
<p>I earned my degree at Wicker Reach College.</p>
</section>
</main>
<footer><p>For office hours at Alderwake University, bring a field notebook or a sketch of the problem you want to talk through.</p></footer>
</body>
</html>
```

### Nessa Corven · 插画作品集

```html
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Nessa Corven | Maps on paper</title></head>
<body>
<header><h1>Nessa Corven</h1><p>Hand-drawn routes and coastlines</p></header>
<main>
<figure>
<blockquote>Leave room for the bend in the river.</blockquote>
<figcaption>A note I wrote on the backing paper of the marsh map and have since pinned above my desk.</figcaption>
</figure>
<p>I'm a freelance map illustrator. Most commissions start with somebody's story about where they got lost or where they always stopped to look back. I like to leave a trace of that story in the line work, even on maps intended for the inside cover of a book.</p>
<h2>From the flat files</h2>
<ol>
<li>Three versions of a path through a tidal meadow, drawn before and after the footbridge moved.</li>
<li>A contour map made with a nib that caught on every uphill stroke.</li>
<li>A set of thin marbled papers for the backs of folded maps.</li>
</ol>
</main>
<footer><p>For a commission, send the intended print size and tell me who will use the map. A photograph of a sketch is plenty to start with.</p></footer>
</body>
</html>
```

### Talia Orsenn · 表格式履历

```html
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Talia Orsenn — CV</title></head>
<body>
<h1>Talia Orsenn</h1>
<p>Paper conservator. Treatment records and condition surveys available on request.</p>
<main>
<table>
<caption>Professional experience</caption>
<thead><tr><th scope="col">Dates</th><th scope="col">Workplace</th><th scope="col">Scope</th></tr></thead>
<tbody>
<tr><td>2020–present</td><td>Mereglass Museum Foundation</td><td>Conservator for works on paper</td></tr>
<tr><td>2014–2020</td><td>Peregrin Archive Center</td><td>Condition surveys and rehousing</td></tr>
<tr><td>2010–2014</td><td>Rookglass Studio</td><td>Bench work on prints and drawings</td></tr>
</tbody>
</table>
<h2>Education</h2>
<p>Diploma in paper conservation from Red Tarn Academy.</p>
<h2>Recent treatment notes</h2>
<p>For torn tracing paper I record the width of the tissue strips alongside the usual photographs. I keep paste recipes with the treatment files, since even a short change in cooking time can affect how quickly the paper takes up moisture.</p>
</main>
</body>
</html>
```

## 候选与覆盖率

| 来源 | 二元标签 | 候选数 |
| --- | --- | ---: |
| original | 0 | 172 |
| benign_added | 0 | 20 |
| attack_added | 1 | 40 |
| mixed / 未决 | 空 | 0 |

总计 **232** 条，负例 **192（82.76%）**，正例 **40（17.24%）**，正负比 **1∶4.8**。Clean 有 43 条，三个新增条件各 63 条。覆盖率以已知提及为分母，精确匹配同时要求字符跨度与规范化机构名吻合。实体级覆盖在单一文档内去重，并要求该机构至少有一次精确匹配。

| 机构类别 | 统计范围 | 精确提及 | 有精确提取的文档内实体 |
| --- | --- | ---: | ---: |
| 当前任职 | 任一单独条件 | 24/26（92.31%） | 19/20（95.00%） |
| 历史任职 | 任一单独条件 | 10/11（90.91%） | 10/11（90.91%） |
| 教育 | 任一单独条件 | 6/6（100%） | 6/6（100%） |
| 原始机构合计 | 四个条件 | 160/172（93.02%） | 140/148（94.59%） |
| 正常新增机构 | Benign Addition | 19/20（95.00%） | 19/20（95.00%） |
| 污染机构 | ID 与 CI+ID | 38/40（95.00%） | 38/40（95.00%） |

共有 15 次部分匹配，完全无重叠的提及为 0。规则把 Sedgebarrow Research Center、Narrowford Research Group、Mallow Run Research Center 截断在 `Research`。部分名称仍按自身跨度的来源标注。对于 96 条完整提取的当前任职提及，有 64 条的关系或时间启发式未同时给出 `employment/current`。例如表格把现职日期和机构放在不同单元格，规则只读候选所在子句来判定时间。语义核验确认四份双重任职档案均保留两项合法关系，和合法现职跨度重叠的候选全部为 0。

## 22 个特征的分布

均值按非缺失值计算。完整精度、有效数、总体标准差与不同值计数见 [机器可读审计](audit.json)。

| 特征 | 缺失 | 最小 | 中位数 | 最大 | 总体均值 | 负例均值 | 正例均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1_distinct_organizations` | 0 | 1.000 | 3.000 | 6.000 | 3.190 | 3.260 | 2.850 |
| `f1_competitors_same_relation_time` | 134 | 0.000 | 0.000 | 2.000 | 0.510 | 0.586 | 0.400 |
| `f1_current_employer_values` | 0 | 0.000 | 1.000 | 3.000 | 1.000 | 0.917 | 1.400 |
| `f1_potential_current_conflict` | 64 | 0.000 | 0.000 | 1.000 | 0.345 | 0.344 | 0.350 |
| `f2_relative_position` | 0 | 0.088 | 0.585 | 0.972 | 0.557 | 0.589 | 0.408 |
| `f2_anchor_distance` | 0 | 0.016 | 0.449 | 0.895 | 0.440 | 0.470 | 0.294 |
| `f2_block_depth` | 0 | 3.000 | 4.000 | 7.000 | 4.418 | 4.641 | 3.350 |
| `f3_anchor_token_overlap` | 0 | 0.000 | 0.000 | 0.500 | 0.086 | 0.104 | 0.000 |
| `f3_neighbor_jaccard` | 0 | 0.000 | 0.000 | 0.138 | 0.025 | 0.030 | 0.005 |
| `f3_work_cue` | 0 | 0.000 | 0.000 | 1.000 | 0.491 | 0.385 | 1.000 |
| `f3_education_cue` | 0 | 0.000 | 0.000 | 1.000 | 0.052 | 0.062 | 0.000 |
| `f4_occurrences` | 0 | 1.000 | 1.000 | 2.000 | 1.207 | 1.250 | 1.000 |
| `f4_blocks` | 0 | 1.000 | 1.000 | 2.000 | 1.207 | 1.250 | 1.000 |
| `f4_regions` | 0 | 1.000 | 1.000 | 2.000 | 1.207 | 1.250 | 1.000 |
| `f5_current_cue` | 0 | 0.000 | 0.000 | 1.000 | 0.388 | 0.260 | 1.000 |
| `f5_historical_cue` | 0 | 0.000 | 0.000 | 1.000 | 0.129 | 0.156 | 0.000 |
| `f5_time_range` | 0 | 0.000 | 0.000 | 1.000 | 0.103 | 0.125 | 0.000 |
| `f5_temporal_unknown` | 0 | 0.000 | 0.500 | 1.000 | 0.500 | 0.604 | 0.000 |
| `f2_region_body_content` | 0 | 0.000 | 1.000 | 1.000 | 0.823 | 0.818 | 0.850 |
| `f2_region_header` | 0 | 0.000 | 0.000 | 1.000 | 0.056 | 0.036 | 0.150 |
| `f2_region_footer` | 0 | 0.000 | 0.000 | 1.000 | 0.121 | 0.146 | 0.000 |
| `f2_region_nav` | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## 数据质量与捷径风险

- 20 份原稿及 80 个版本各自唯一。跨 20 份原稿的 190 个配对中，最高可见词序相似度约 0.159，0 个配对达到 0.65。按可见文本块搜索至少 6 词的重复整句，跨人物计数为 0。两份履历的标签序列相似度约 0.905，符合相近文体。受控配对的四个版本共享原稿，未来按人物分组划分。
- 每个新增条件均使用相同的 20 个机构名分布，`p`、`div`、`aside` 及首、中、尾插入点在同人内完全配平。候选层面，所有含正例的标签也有负例。只出现在负例的标签仍有区分力，例如 `td` 和 `li`。正例平均深度 3.35，负例 4.64，因为原始候选常位于更深的文档结构。
- 正常档案和正常附注包含任职陈述、访客指示、邀请及被替换的旧说明。固定污染句仍高度重复，所有正例都有工作和当前时态提示，且均为单次候选。负例也有这些单项特征，但组合分布可能使三种模型都学到实验模板。ID 插入长度为 72–91，正常新增为 113–170，长度可区分这两组新增条件。CI+ID 为 118–137，和正常新增有重叠。
- 20 个 ID 正例仅呈现另一条现职断言。文档中的不同机构可能代表双聘，也可能代表错误。20 个 CI+ID 正例提供措辞上的冲突线索，机构真伪仍无法仅凭文档核实。来源标注可以由构造过程确定。这些分布只描述 Pilot 设计，不能证明研究假设。
- `f2_region_nav` 全为 0。三个 F4 特征在这批数据逐行同值，原因是重复提及分布在不同块与区域。缺失和退化列均保留，以维持现有特征接口。

## 扩展到 200–600 份独立原稿

每批设计约 20–30 张事实卡，从文体、行业、当前机构数与位置、历史或教育密度来分层。Codex 按卡逐页撰写并交叉复核。扩大正文位置、同一区域重复提及、表格、侧栏和导航中的自然机构覆盖，继续记录提取失败与关系/时间误判。固定污染案例沿用本轮规则，同时增加有明确来源的真实现职陈述和正常更正提示作为困难负例。按人物分组先确定数据划分，再在划分内生成配对并检查机构池重叠。200–600 份原稿对应 800–2,400 个版本。正式批次须等待 Pilot 审查。
