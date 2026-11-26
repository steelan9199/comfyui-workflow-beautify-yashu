#!/usr/bin/env python3
"""ComfyUI 工作流一键美化（界面格式 JSON）。

固定流水线：
1. 删除顶层工作流 id（UUID）
2. 随机化节点 id（100-666）
3. 还原节点标题（删除自定义 title，回落类型默认名）
4. 清空所有节点颜色
5. 按「拓扑分段 + 角色命名」自动分组（≤8 组，组名 `01 素材与参考` 这种编号格式）
6. 用户可改节点标红、输出节点标橙
7. 重排布局：组即列，从左到右按阶段排列，列内按拓扑深度竖排；备注条放最下面
8. 校验并另存 *_已美化.json

用法：python beautify_workflow.py "<工作流.json>" [--seed N] [--dry-run]
"""

import argparse
import itertools
import json
import os
import random
import re
import sys
from collections import Counter

SPACING = 100
PAD_X = 30
PAD_TOP = 60
PAD_BOTTOM = 60
ID_MIN, ID_MAX = 100, 666
MAX_GROUPS = 8
RED = ("#c0392b", "#5b1f1f")
ORANGE = ("#d35400", "#5a3208")
GROUP_COLOR = "#3f789e"

OUTPUT_TYPES = {
    "SaveImage", "PreviewImage", "SaveAnimatedWEBP", "SaveAnimatedPNG",
    "SaveVideo", "SaveAudio", "SaveAudioMP3", "SaveLatent", "SaveImageWebsocket",
    "VHS_VideoCombine", "VHS_SaveVideo", "VHS_SaveAudio",
}
LOADER_RE = re.compile(r"(?:Loader|LoaderSimple|LoaderAdvanced|LoaderModelOnly|LoaderGGUF|Loaders)$")
INPUT_TYPE_RE = re.compile(r"^(?:Load|VHS_Load)")
EDITABLE_WIDGETS = {
    "seed", "noise_seed", "width", "height", "aspect_ratio", "megapixels",
    "prompt", "text", "value", "positive", "negative", "string",
}
EDITABLE_TYPES_FALLBACK = {
    "PrimitiveStringMultiline", "PrimitiveString", "PrimitiveNode",
    "CLIPTextEncode", "CLIPTextEncodeSDXL", "ResolutionSelector",
    "EmptyLatentImage", "EmptySD3LatentImage", "RandomNoise",
    "KSampler", "KSamplerAdvanced",
}

# ---- 角色（用于组名）----
ROLE_ASSET = "素材与参考"
ROLE_MODEL = "模型与权重"
ROLE_COND = "提示词与条件"
ROLE_PREP = "跟踪与裁切"
ROLE_MASK = "遮罩与掩码"
ROLE_SAMPLE = "采样与调度"
ROLE_POST = "解码与后处理"
ROLE_OUT = "输出"
ROLE_OTHER = "其他"

ROLE_ORDER = [ROLE_ASSET, ROLE_MODEL, ROLE_COND, ROLE_PREP, ROLE_MASK,
              ROLE_SAMPLE, ROLE_POST, ROLE_OUT, ROLE_OTHER]
ROLE_IDX = {r: i for i, r in enumerate(ROLE_ORDER)}

MASK_RE = re.compile(r"(Mask|SAM3|RMBG|Segment)")
PREP_RE = re.compile(r"(Crop|Track|ImageScale|ResizeImage|Rotate|Flip)")
MODEL_PATCH_RE = re.compile(r"(Attention|ModelPatch|ModelSampling|Lora|FreeU|TeaCache)")
SAMPLING_TYPES = {
    "BasicGuider", "CFGGuider", "DualCFGGuider", "BasicScheduler", "KSamplerSelect",
    "RandomNoise", "DisableNoise", "DifferentialDiffusion", "SelfLiftH3Sampler",
    "SetLatentNoiseMask", "LTXVConcatAVLatent", "LTXVSeparateAVLatent",
    "VAEEncode", "VAEEncodeForInpaint", "VAEEncodeAudio", "SolidMask",
    "EmptyLatentImage", "EmptySD3LatentImage", "LatentUpscale", "LatentFromBatch",
    "RepeatLatentBatch", "SetLatentNoiseMaskTiled",
}
POST_TYPES = {
    "VAEDecode", "VAEDecodeTiled", "VAEDecodeAudio", "VOSR2Upscale",
    "H3FaceStitch", "H3FaceTrackCrop", "TrimAudioDuration", "ImageBatch",
    "ConditioningZeroOut", "PreviewAny",
}


def is_note(t):
    return "Note" in t


def is_output(t):
    return t in OUTPUT_TYPES or t.startswith("VHS_VideoCombine")


def is_loader(t):
    return bool(LOADER_RE.search(t))


def is_input_node(t):
    """载入素材类节点（LoadImage / LoadVideo / LoadAudio / VHS_Load*），用户必改。"""
    return bool(INPUT_TYPE_RE.match(t))


def is_virtual(t):
    """Set/Get 虚拟线节点（Reroute 之外最影响拓扑深度的一类）。"""
    return t in ("SetNode", "GetNode")


def role_of(n):
    """节点 -> 角色。顺序即优先级。"""
    t = n.get("type", "")
    if is_note(t) or is_virtual(t):
        return ROLE_OTHER
    if is_output(t):
        return ROLE_OUT
    if is_input_node(t):
        return ROLE_ASSET
    if is_loader(t) or MODEL_PATCH_RE.search(t):
        return ROLE_MODEL
    if t.startswith(("CLIPTextEncode", "Conditioning", "Primitive", "ComfyMathExpression",
                     "CLIPSetLastLayer", "FluxGuidance", "CLIPVisionEncode")):
        return ROLE_COND
    if MASK_RE.search(t) or t.startswith(("MVEx_Mask", "GrowMask", "MaskToImage", "MaskBlur")):
        return ROLE_MASK
    if PREP_RE.search(t):
        return ROLE_PREP
    if t.startswith("MiniMax"):
        return ROLE_SAMPLE  # 生成模型（如 MiniMaxH3ReferenceToVideo）本质就是采样段
    if t in SAMPLING_TYPES or t.startswith(("KSampler", "SamplerCustom", "SamplerEuler")):
        return ROLE_SAMPLE
    if t in POST_TYPES or t.startswith(("VAE", "Image", "Video", "Audio")):
        return ROLE_POST
    return ROLE_OTHER


def widgets_editable(node):
    """返回未被连线占用的、可编辑的 widget 名集合。"""
    avail, driven = set(), set()
    for inp in node.get("inputs") or []:
        name = (inp.get("widget") or {}).get("name")
        if not name:
            continue
        if inp.get("link") is None:
            avail.add(name)
        else:
            driven.add(name)
    for k in (node.get("widgets_values_named") or {}):
        avail.add(k)
    return avail - driven


def classify_editable(nodes):
    """哪些节点标红（用户会改）与标橙（输出）。分组不再依赖它。"""
    editable, outputs = [], []
    for n in nodes:
        t = n.get("type", "")
        if is_note(t) or is_virtual(t):
            continue
        if is_output(t):
            outputs.append(n)
            continue
        if is_loader(t):
            continue
        if is_input_node(t):
            editable.append(n)
            continue
        hit = widgets_editable(n) & EDITABLE_WIDGETS
        has_meta = bool(n.get("inputs")) or bool(n.get("widgets_values_named"))
        if hit or (not has_meta and t in EDITABLE_TYPES_FALLBACK):
            editable.append(n)
    return editable, outputs


def rect(n):
    x, y = (n.get("pos") or [0, 0])[:2]
    w, h = (n.get("size") or [320, 100])[:2]
    return [x, y, x + w, y + h]


def bbox(nodes, pad_x=PAD_X, pad_top=PAD_TOP, pad_bottom=PAD_BOTTOM):
    rs = [rect(n) for n in nodes]
    left = min(r[0] for r in rs) - pad_x
    top = min(r[1] for r in rs) - pad_top
    right = max(r[2] for r in rs) + pad_x
    bottom = max(r[3] for r in rs) + pad_bottom
    return [round(left, 2), round(top, 2), round(right - left, 2), round(bottom - top, 2)]


def stack(nodes, x, y0, gap=SPACING):
    """按给定顺序竖排（调用方负责排序），左对齐到 x。返回底部 y。"""
    y = y0
    for n in nodes:
        n["pos"] = [float(x), float(y)]
        y += (n.get("size") or [320, 100])[1] + gap
    return y - gap if nodes else y0


def randomize_ids(nodes, links, rng):
    count = len(nodes)
    upper = ID_MAX + 1
    if count > ID_MAX - ID_MIN + 1:
        upper = ID_MIN + count * 2
    new_ids = rng.sample(range(ID_MIN, upper), count)
    mapping = {n["id"]: nid for n, nid in zip(nodes, new_ids)}
    for n in nodes:
        n["id"] = mapping[n["id"]]
    for l in links:
        l[1] = mapping[l[1]]
        l[3] = mapping[l[3]]
    return mapping, upper - 1


def virtual_pairs(nodes, links):
    """SetNode(name) 与 GetNode(name) 视为同一条线，且不增加拓扑深度。"""
    by_id = {n["id"]: n for n in nodes}
    sets, gets = {}, {}
    for n in nodes:
        t = n.get("type", "")
        if t == "SetNode":
            name = (n.get("widgets_values") or ["?"])[0]
            sets.setdefault(name, []).append(n["id"])
        elif t == "GetNode":
            name = (n.get("widgets_values") or ["?"])[0]
            gets.setdefault(name, []).append(n["id"])
    pairs = []
    for name, sids in sets.items():
        for gid in gets.get(name, []):
            for sid in sids:
                if sid != gid:
                    pairs.append((sid, gid))
    return pairs, by_id


def build_depth(nodes, links):
    """全图最长路径深度；Set/Get 虚拟线零权重，孤岛为 0。"""
    ids = {n["id"] for n in nodes}
    by_id = {n["id"]: n for n in nodes}
    edges = [(l[1], l[3], 0 if by_id[l[3]].get("type") in ("SetNode", "GetNode") else 1)
             for l in links if l[1] in ids and l[3] in ids]
    pairs, _ = virtual_pairs(nodes, links)
    edges += [(s, g, 0) for s, g in pairs]

    depth = {i: 0 for i in ids}
    for _ in range(len(ids) + 1):
        changed = False
        for s, d, w in edges:
            if s != d and depth[d] < depth[s] + w:
                depth[d] = depth[s] + w
                changed = True
        if not changed:
            break
    return depth


def role_map(nodes, links):
    """节点 id -> 角色；Set/Get 继承上游/镜像节点的角色。

    附带一条：辅助模型加载器（SAM / VOSR2 这类）如果下游只服务遮罩或解码，
    就跟着下游走，不再留在一堆主模型加载器里拉长线。
    """
    by_id = {n["id"]: n for n in nodes}
    roles = {n["id"]: role_of(n) for n in nodes}
    # 上游表：dest -> [src]
    src_of = {}
    for l in links:
        src_of.setdefault(l[3], []).append(l[1])
    # 下游表：src -> [dest]
    dst_of = {}
    for l in links:
        dst_of.setdefault(l[1], []).append(l[3])

    aux_roles = {ROLE_MASK, ROLE_POST}
    for n in nodes:
        if not is_loader(n.get("type", "")):
            continue
        downstream = [roles[d] for d in dst_of.get(n["id"], [])
                      if d in roles and roles[d] != ROLE_OTHER]
        if downstream and len(set(downstream)) == 1 and downstream[0] in aux_roles:
            roles[n["id"]] = downstream[0]

    set_role = {}
    for n in nodes:
        if n.get("type") == "SetNode":
            upstream = [roles[s] for s in src_of.get(n["id"], []) if s in roles and roles[s] != ROLE_OTHER]
            if upstream:
                set_role[n["id"]] = Counter(upstream).most_common(1)[0][0]
    name_of = {}
    for n in nodes:
        if n.get("type") == "SetNode":
            name_of[(n.get("widgets_values") or ["?"])[0]] = n["id"]
    for n in nodes:
        if n.get("type") == "GetNode":
            sid = name_of.get((n.get("widgets_values") or ["?"])[0])
            if sid in set_role:
                roles[n["id"]] = set_role[sid]
    for sid, r in set_role.items():
        roles[sid] = r
    return roles


def split_phases(nodes, depth, roles, max_groups=MAX_GROUPS):
    """角色定组、深度定组内顺序：同一角色的节点归一组（一列），
    列内按拓扑深度从上到下排，读起来就是「这条链路先做什么后做什么」。

    角色顺序：素材 → 模型 → 提示词 → 跟踪裁切 → 遮罩 → 采样 → 解码后处理 → 输出。
    「其他」优先并入相邻组；仍超过 8 组时合并最小的相邻两组，「输出」最后才动。
    """
    ordered = sorted(
        nodes,
        key=lambda n: (
            ROLE_IDX[roles[n["id"]]],
            depth[n["id"]],
            (n.get("pos") or [0, 0])[1],
            n["id"],
        ),
    )
    segments = []
    for n in ordered:
        r = roles[n["id"]]
        if segments and segments[-1]["role"] == r:
            segments[-1]["nodes"].append(n)
        else:
            segments.append({"role": r, "nodes": [n]})

    # 「其他」并入相邻组（优先并进节点更多的那一侧）
    while any(s["role"] == ROLE_OTHER for s in segments) and len(segments) > 1:
        i = next(i for i, s in enumerate(segments) if s["role"] == ROLE_OTHER)
        prev_size = len(segments[i - 1]["nodes"]) if i > 0 else -1
        next_size = len(segments[i + 1]["nodes"]) if i + 1 < len(segments) else -1
        j = i - 1 if prev_size >= next_size else i + 1
        a, b = (i, j) if i < j else (j, i)
        merged = segments[a]["nodes"] + segments[b]["nodes"]
        counter = Counter(roles[m["id"]] for m in merged)
        segments[a] = {"role": counter.most_common(1)[0][0], "nodes": merged}
        segments.pop(b)

    while len(segments) > max_groups:
        best, best_i = None, 0
        for i in range(len(segments) - 1):
            c = len(segments[i]["nodes"]) + len(segments[i + 1]["nodes"])
            if segments[i]["role"] == ROLE_OUT or segments[i + 1]["role"] == ROLE_OUT:
                c += 500
            if best is None or c < best:
                best, best_i = c, i
        a, b = segments[best_i], segments[best_i + 1]
        merged = a["nodes"] + b["nodes"]
        counter = Counter(roles[m["id"]] for m in merged)
        segments[best_i] = {"role": counter.most_common(1)[0][0], "nodes": merged}
        segments.pop(best_i + 1)

    return [s["nodes"] for s in segments], [s["role"] for s in segments]


def strip_workflow_id(wf):
    """删除顶层工作流 id（UUID），避免分享时带上原作者的云同步标识。"""
    return wf.pop("id", None) is not None


def strip_colors(nodes):
    removed = 0
    for n in nodes:
        for key in ("color", "bgcolor"):
            if key in n:
                n.pop(key)
                removed += 1
    return removed


def strip_titles(nodes):
    return sum(1 for n in nodes if n.pop("title", None) is not None)


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside(r, g):
    return g[0] <= r[0] and g[1] <= r[1] and r[2] <= g[0] + g[2] and r[3] <= g[1] + g[3]


def validate(wf, before_links, editable, outputs, groups, notes):
    nodes = wf["nodes"]
    problems = []
    if "id" in wf:
        problems.append("顶层工作流 id 未删除")
    ids = [n["id"] for n in nodes]
    if len(ids) != len(set(ids)):
        problems.append("节点 id 重复")
    if len(wf["links"]) != before_links:
        problems.append("连线数量变化")
    by_id = {n["id"]: n for n in nodes}
    for l in wf["links"]:
        if l[1] not in by_id or l[3] not in by_id:
            problems.append(f"连线 {l[0]} 端点不存在")
    rs = [(n["id"], rect(n)) for n in nodes]
    for (i, a), (j, b) in itertools.combinations(rs, 2):
        if overlaps(a, b):
            problems.append(f"节点重叠：{i} 与 {j}")
    if any("title" in n for n in nodes):
        problems.append("仍有自定义标题")
    for n in editable:
        if (n.get("color"), n.get("bgcolor")) != RED:
            problems.append(f"可改节点 {n['id']} 未标红")
    for n in outputs:
        if (n.get("color"), n.get("bgcolor")) != ORANGE:
            problems.append(f"输出节点 {n['id']} 未标橙")
    allowed = {id(n) for n in editable + outputs}
    for n in nodes:
        if id(n) not in allowed and (n.get("color") or n.get("bgcolor")):
            problems.append(f"节点 {n['id']} 残留颜色")

    # 分组校验
    if not groups:
        problems.append("没有任何分组")
    if len(groups) > MAX_GROUPS:
        problems.append(f"分组数 {len(groups)} 超过上限 {MAX_GROUPS}")
    boxes = [g["bounding"] for g in groups]
    for (i, a), (j, b) in itertools.combinations(enumerate(boxes), 2):
        ga = [a[0], a[1], a[0] + a[2], a[1] + a[3]]
        gb = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
        if overlaps(ga, gb):
            problems.append(f"组框重叠：第 {i + 1} 组与第 {j + 1} 组")
    note_ids = {id(n) for n in notes}
    for n in nodes:
        if id(n) in note_ids:
            continue
        hits = [g for g in groups if inside(rect(n), g["bounding"])]
        if len(hits) != 1:
            problems.append(f"节点 {n['id']} 属于 {len(hits)} 个组（应恰好 1 个）")
    for idx, g in enumerate(groups, 1):
        if not re.match(r"^\d{2} ", g["title"]):
            problems.append(f"组名格式错误：{g['title']}")
        elif not g["title"].startswith(f"{idx:02d} "):
            problems.append(f"组编号不连续：第 {idx} 组标题为 {g['title']}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
        sys.exit("ERROR: 不是界面格式工作流（缺少 nodes 数组），API 格式无法处理。")

    nodes, links = wf["nodes"], wf.get("links") or []
    if links and not isinstance(links[0], list):
        sys.exit("ERROR: links 不是数组格式，暂不支持该工作流。")
    before_links = len(links)

    rng = random.Random(args.seed)
    removed_workflow_id = strip_workflow_id(wf)
    mapping, id_ceiling = randomize_ids(nodes, links, rng)
    wf["last_node_id"] = max(n["id"] for n in nodes)
    removed_colors = strip_colors(nodes)
    removed_titles = strip_titles(nodes)
    wf["groups"] = []

    editable, outputs = classify_editable(nodes)
    notes = [n for n in nodes if is_note(n.get("type", ""))]
    flow_nodes = [n for n in nodes if not is_note(n.get("type", ""))]

    # 拓扑分段：深度 → 角色 → 连续阶段（≤8 组）→ 组即列
    depth = build_depth(nodes, links)
    roles = role_map(nodes, links)
    phases, phase_roles = split_phases(flow_nodes, depth, roles)

    cursor_x = 0.0
    groups = []
    max_bottom = 0.0
    for idx, phase_nodes in enumerate(phases, 1):
        stack(phase_nodes, cursor_x, 0)
        box = bbox(phase_nodes)
        groups.append({
            "title": f"{idx:02d} {phase_roles[idx - 1]}",
            "bounding": box,
            "color": GROUP_COLOR,
            "font_size": 24,
            "flags": {},
        })
        max_bottom = max(max_bottom, max(rect(n)[3] for n in phase_nodes))
        cursor_x = max(rect(n)[2] for n in phase_nodes) + PAD_X + SPACING
    wf["groups"] = groups

    # 备注条：放最下面一排，不进组，避免把组撑歪
    if notes:
        x = 0.0
        y = max_bottom + SPACING * 2
        for n in sorted(notes, key=lambda n: n["id"]):
            n["pos"] = [float(x), float(y)]
            x += (n.get("size") or [320, 100])[0] + SPACING

    # 上色
    for n in editable:
        n["color"], n["bgcolor"] = RED
    for n in outputs:
        n["color"], n["bgcolor"] = ORANGE

    problems = validate(wf, before_links, editable, outputs, groups, notes)
    if problems:
        sys.exit("ERROR: 校验失败\n" + "\n".join(problems))

    base = os.path.splitext(args.path)[0]
    out = base + "_已美化.json"

    if not args.dry_run:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(wf, f, ensure_ascii=False, indent=2)

    print("RESULT_JSON: " + json.dumps({
        "output": None if args.dry_run else out,
        "nodes": len(nodes),
        "links": len(links),
        "last_node_id": wf["last_node_id"],
        "id_range": [ID_MIN, id_ceiling],
        "workflow_id_removed": removed_workflow_id,
        "colors_removed": removed_colors,
        "titles_removed": removed_titles,
        "groups": [{
            "title": g["title"],
            "count": len(phases[i]),
            "nodes": [n["id"] for n in phases[i]],
        } for i, g in enumerate(groups)],
        "notes": [n["id"] for n in notes],
        "editable": [{"id": n["id"], "type": n["type"]} for n in editable],
        "outputs": [{"id": n["id"], "type": n["type"]} for n in outputs],
        "id_map": {str(k): v for k, v in mapping.items()},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
