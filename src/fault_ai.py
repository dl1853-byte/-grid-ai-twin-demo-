"""Visual-inspection module for the demo.

This module intentionally avoids private inspection images and large GPU model
weights. It provides a deterministic, YOLO-like detector with lightweight image
heuristics, manual override and work-order generation. In production, replace
``analyze_image`` with an Ultralytics/ONNX/TensorRT inference function and keep
its output schema unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFECT_LIBRARY = {
    "绝缘子破损": {"base_risk": 88, "label": "broken_insulator", "color": (220, 40, 40)},
    "导线异物": {"base_risk": 75, "label": "foreign_object", "color": (255, 140, 0)},
    "鸟巢隐患": {"base_risk": 63, "label": "bird_nest", "color": (200, 120, 20)},
    "金具锈蚀": {"base_risk": 58, "label": "corrosion", "color": (170, 85, 40)},
    "杆塔倾斜": {"base_risk": 82, "label": "tower_tilt", "color": (190, 40, 190)},
    "树障接近": {"base_risk": 72, "label": "tree_clearance", "color": (20, 150, 60)},
    "山火烟雾": {"base_risk": 95, "label": "wildfire_smoke", "color": (235, 80, 35)},
    "配电房设备过热": {"base_risk": 79, "label": "overheat", "color": (240, 50, 70)},
}

KEYWORD_HINTS = {
    "绝缘子破损": ["insulator", "broken", "damage", "绝缘", "破损", "瓷瓶"],
    "导线异物": ["foreign", "object", "kite", "wire", "异物", "导线", "风筝"],
    "鸟巢隐患": ["bird", "nest", "鸟", "鸟巢"],
    "金具锈蚀": ["corrosion", "rust", "锈", "腐蚀", "金具"],
    "杆塔倾斜": ["tilt", "tower", "pole", "杆塔", "倾斜", "塔"],
    "树障接近": ["tree", "vegetation", "branch", "树", "树障", "通道"],
    "山火烟雾": ["fire", "wildfire", "smoke", "flame", "山火", "烟", "火"],
    "配电房设备过热": ["thermal", "hot", "overheat", "infrared", "红外", "过热", "发热"],
}


@dataclass
class DetectionResult:
    defect_type: str
    english_label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    severity: str
    risk_score: float
    suggestion: str
    evidence: str
    model_note: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImageFeatures:
    brightness: float
    edge_proxy: float
    red_bias: float
    green_ratio: float
    orange_ratio: float
    dark_ratio: float
    hot_ratio: float
    smoke_ratio: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _image_features(image: Image.Image) -> ImageFeatures:
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness_map = arr.mean(axis=2)
    brightness = float(brightness_map.mean())
    edge_proxy = float(np.abs(np.diff(arr, axis=1)).mean() + np.abs(np.diff(arr, axis=0)).mean())
    red_bias = float(r.mean() - g.mean())
    green_ratio = float(((g > 0.34) & (g > r * 1.08) & (g > b * 1.08)).mean())
    orange_ratio = float(((r > 0.55) & (g > 0.20) & (g < 0.72) & (b < 0.32) & (r > g * 1.10)).mean())
    dark_ratio = float((brightness_map < 0.23).mean())
    hot_ratio = float(((r > 0.62) & (g < 0.36) & (b < 0.36)).mean())
    gray = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    smoke_ratio = float(((brightness_map > 0.22) & (brightness_map < 0.72) & (gray < 0.10)).mean())
    return ImageFeatures(
        brightness=brightness,
        edge_proxy=edge_proxy,
        red_bias=red_bias,
        green_ratio=green_ratio,
        orange_ratio=orange_ratio,
        dark_ratio=dark_ratio,
        hot_ratio=hot_ratio,
        smoke_ratio=smoke_ratio,
    )


def _keyword_defect(image_name: str | None) -> str | None:
    if not image_name:
        return None
    name = image_name.lower()
    for defect, keywords in KEYWORD_HINTS.items():
        if any(k.lower() in name for k in keywords):
            return defect
    return None


def rank_defects(
    image: Image.Image,
    requested_defect: str | None = None,
    image_name: str | None = None,
    seed: int = 1,
) -> list[tuple[str, float, str]]:
    """Return top defect candidates with lightweight evidence.

    Scores are heuristic only. They make the demo respond to uploaded images, but
    they are not a substitute for a trained power-equipment detector.
    """
    if requested_defect and requested_defect != "自动判断":
        return [(requested_defect, 0.96, "人工指定缺陷类型，系统按该类型生成检测框和工单。")]

    f = _image_features(image)
    scores = {k: 0.18 for k in DEFECT_LIBRARY}
    evidence: dict[str, list[str]] = {k: [] for k in DEFECT_LIBRARY}

    keyword_hit = _keyword_defect(image_name)
    if keyword_hit:
        scores[keyword_hit] += 0.55
        evidence[keyword_hit].append(f"文件名包含与“{keyword_hit}”相关的关键词")

    if f.orange_ratio > 0.012 or f.hot_ratio > 0.018:
        scores["山火烟雾"] += min(0.52, f.orange_ratio * 8.0 + f.hot_ratio * 5.0)
        scores["配电房设备过热"] += min(0.42, f.hot_ratio * 6.0 + f.red_bias * 1.1)
        evidence["山火烟雾"].append("图像存在明显橙红色/火焰或烟雾色块")
        evidence["配电房设备过热"].append("图像存在高温红色区域特征")

    if f.smoke_ratio > 0.25 and f.brightness > 0.32:
        scores["山火烟雾"] += min(0.30, f.smoke_ratio * 0.55)
        evidence["山火烟雾"].append("灰白烟雾状低饱和区域占比较高")

    if f.green_ratio > 0.10:
        scores["树障接近"] += min(0.46, f.green_ratio * 1.8)
        evidence["树障接近"].append("绿色植被区域占比较高")

    if f.edge_proxy > 0.105:
        scores["导线异物"] += min(0.28, f.edge_proxy * 1.8)
        scores["杆塔倾斜"] += min(0.24, f.edge_proxy * 1.5)
        evidence["导线异物"].append("线状/边缘纹理较明显")
        evidence["杆塔倾斜"].append("杆塔或线状结构边缘较多")

    if f.dark_ratio > 0.35 and f.hot_ratio > 0.006:
        scores["配电房设备过热"] += 0.28
        evidence["配电房设备过热"].append("暗背景叠加热区，符合红外/室内过热场景")

    if 0.040 < f.edge_proxy < 0.13 and f.brightness > 0.45:
        scores["绝缘子破损"] += 0.16
        scores["金具锈蚀"] += 0.10
        evidence["绝缘子破损"].append("普通巡检图像纹理，需结合真实模型确认绝缘子细节")

    # Seeded tie-breaker keeps repeated demo runs stable but avoids identical outputs.
    rng = np.random.default_rng(seed + int(image.size[0]) + int(image.size[1]))
    for k in scores:
        scores[k] += float(rng.uniform(0.0, 0.025))

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    output: list[tuple[str, float, str]] = []
    for defect, score in ranked[:3]:
        ev = "；".join(evidence[defect]) if evidence[defect] else "缺少强特征，按巡检图像通用风险模式给出候选。"
        output.append((defect, float(np.clip(score, 0.05, 0.98)), ev))
    return output


def _build_bbox(image: Image.Image, defect_type: str, seed: int) -> tuple[int, int, int, int]:
    width, height = image.size
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = arr.mean(axis=2)

    masks = {
        "山火烟雾": ((r > 0.55) & (g > 0.18) & (b < 0.40)) | ((brightness > 0.30) & (brightness < 0.75) & ((np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) < 0.12)),
        "配电房设备过热": (r > 0.62) & (g < 0.42) & (b < 0.42),
        "树障接近": (g > 0.34) & (g > r * 1.08) & (g > b * 1.08),
    }
    mask = masks.get(defect_type)
    if mask is not None and mask.mean() > 0.004:
        ys, xs = np.where(mask)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        pad_x, pad_y = max(8, width // 30), max(8, height // 30)
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(width - 2, x2 + pad_x),
            min(height - 2, y2 + pad_y),
        )

    rng = np.random.default_rng(seed + width + height + len(defect_type))
    box_w = int(width * rng.uniform(0.24, 0.46))
    box_h = int(height * rng.uniform(0.20, 0.40))
    x1 = int(rng.uniform(0.06, 0.60) * width)
    y1 = int(rng.uniform(0.10, 0.58) * height)
    x2 = min(width - 4, x1 + box_w)
    y2 = min(height - 4, y1 + box_h)
    return x1, y1, x2, y2


def analyze_image(
    image: Image.Image,
    requested_defect: str | None = None,
    voltage_kv: int = 220,
    seed: int = 1,
    image_name: str | None = None,
) -> tuple[DetectionResult, Image.Image, list[tuple[str, float, str]], ImageFeatures]:
    """Analyze one image and return a YOLO-like detection plus annotated image."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    candidates = rank_defects(image, requested_defect, image_name=image_name, seed=seed)
    defect_type, confidence_seed, evidence = candidates[0]
    info = DEFECT_LIBRARY[defect_type]
    bbox = _build_bbox(image, defect_type, seed)
    features = _image_features(image)

    confidence = 0.58 + confidence_seed * 0.40
    if requested_defect and requested_defect != "自动判断":
        confidence = 0.96
    confidence = float(np.clip(confidence, 0.56, 0.98))

    voltage_factor = 1.0 + max(0, voltage_kv - 110) / 1000
    risk = float(np.clip(info["base_risk"] * confidence * voltage_factor, 25, 99))
    severity = "低"
    if risk >= 82:
        severity = "高"
    elif risk >= 62:
        severity = "中"

    suggestion = _make_suggestion(defect_type, severity, voltage_kv, risk)
    if confidence < 0.70 and not (requested_defect and requested_defect != "自动判断"):
        suggestion += " 当前为低置信度候选，建议人工选择缺陷类型或接入真实YOLO权重复核。"

    result = DetectionResult(
        defect_type=defect_type,
        english_label=str(info["label"]),
        confidence=round(confidence, 3),
        bbox_xyxy=bbox,
        severity=severity,
        risk_score=round(risk, 1),
        suggestion=suggestion,
        evidence=evidence,
        model_note="演示启发式识别；生产环境应替换为训练后的YOLO/ONNX模型。",
    )
    annotated = draw_detection(image, result)
    return result, annotated, candidates, features


def draw_detection(image: Image.Image, result: DetectionResult) -> Image.Image:
    """Draw bounding box and label."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    color = DEFECT_LIBRARY[result.defect_type]["color"]
    x1, y1, x2, y2 = result.bbox_xyxy
    line_width = max(3, image.size[0] // 160)
    for offset in range(line_width):
        draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
    label = f"{result.defect_type} {result.confidence:.2f} 风险{result.risk_score:.0f}"
    text_w = min(image.size[0] - x1, max(210, int(len(label) * 13)))
    draw.rectangle([x1, max(0, y1 - 30), x1 + text_w, y1], fill=color)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, min(20, image.size[0] // 45)))
    except OSError:
        font = None
    draw.text((x1 + 5, max(0, y1 - 27)), label, fill=(255, 255, 255), font=font)
    return annotated


def _make_suggestion(defect_type: str, severity: str, voltage_kv: int, risk: float) -> str:
    if severity == "高":
        prefix = "立即告警：建议4小时内复核，24小时内完成处置或采取临时降载/转供。"
    elif severity == "中":
        prefix = "重要告警：建议24小时内复核，72小时内完成处置。"
    else:
        prefix = "一般告警：建议纳入计划巡视并持续观察。"

    action_map = {
        "绝缘子破损": "准备绝缘子备件、登塔或带电作业方案，复查同串绝缘子和金具。",
        "导线异物": "评估异物材质和安全距离，安排无人机复核和清除作业。",
        "鸟巢隐患": "确认是否带电安全距离不足，必要时安排停电或绝缘斗臂车清除。",
        "金具锈蚀": "核查锈蚀深度、连接强度和历史缺陷记录，列入检修计划。",
        "杆塔倾斜": "复核基础沉降、拉线和地质情况，必要时开展加固。",
        "树障接近": "计算导线弧垂和风偏安全距离，协调通道清障。",
        "山火烟雾": "联动山火监测、属地应急和调度值班，准备负荷转供。",
        "配电房设备过热": "复核红外温升、负荷电流、接头压接和通风条件。",
    }
    return f"{prefix}{voltage_kv}kV设备风险分 {risk:.1f}。{action_map.get(defect_type, '派发现场核查工单。')}"


def build_work_order(result: DetectionResult, line_id: str = "L_C_A_500_01") -> dict[str, Any]:
    """Create a demo work order from a detection result."""
    priority = "P1" if result.severity == "高" else "P2" if result.severity == "中" else "P3"
    eta = "4小时内复核，24小时内处置" if priority == "P1" else "24小时内复核，72小时内处置" if priority == "P2" else "纳入计划巡视"
    return {
        "work_order_id": f"WO-{line_id}-{result.defect_type}".replace(" ", ""),
        "line_id": line_id,
        "priority": priority,
        "defect_type": result.defect_type,
        "severity": result.severity,
        "risk_score": result.risk_score,
        "required_team": "输电带电检修班" if result.severity == "高" else "输电运维班",
        "spare_parts": _spare_parts(result.defect_type),
        "eta": eta,
        "suggestion": result.suggestion,
        "status": "待调度员确认",
    }


def _spare_parts(defect_type: str) -> list[str]:
    if "绝缘子" in defect_type:
        return ["复合绝缘子", "均压环", "连接金具", "安全工器具"]
    if "过热" in defect_type:
        return ["接线端子", "压接工具", "红外测温仪", "备用风机"]
    if "树障" in defect_type:
        return ["清障工具", "绝缘操作杆", "安全围栏"]
    if "山火" in defect_type:
        return ["无人机电池", "应急通信设备", "便携灭火器"]
    if "鸟巢" in defect_type:
        return ["绝缘斗臂车", "清障工具", "安全围栏"]
    return ["无人机电池", "望远镜", "常用金具", "安全工器具"]
