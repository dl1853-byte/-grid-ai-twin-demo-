# 源网荷储智能运维与调度数字孪生演示平台

这是一个演示层原型，使用虚拟数据模拟：

1. 输配电 AI 视觉巡检与检修工单；
2. 水电、风电、储能、火电协同调度；
3. 负荷预测、局部高峰识别和调度优化；
4. Streamlit 网页可视化。

## 本地运行

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

打开：

```text
http://localhost:8501
```

## 公网部署

查看：

```text
docs/DEPLOY_STREAMLIT_CLOUD.md
```

## 说明

当前 AI 巡检模块是演示级启发式识别，不是真实训练模型。它支持上传图片、手动指定缺陷类型、生成候选排序和工单。生产版本应把 `src/fault_ai.py` 中的 `analyze_image()` 替换为 YOLO/ONNX/TensorRT 推理。
