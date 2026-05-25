from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.dispatch import build_dispatch_recommendations, optimize_dispatch, summarize_dispatch
from src.fault_ai import DEFECT_LIBRARY, analyze_image, build_work_order
from src.simulator import SCENARIOS, generate_fault_events, generate_timeseries, load_topology

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "assets" / "sample_faults"

st.set_page_config(
    page_title="源网荷储智能运维与调度数字孪生演示",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e5e7eb; padding: 0.8rem 0.9rem; border-radius: 0.8rem;}
    .ai-card {border: 1px solid #e5e7eb; border-radius: 14px; padding: 16px 18px; background: #ffffff; box-shadow: 0 1px 2px rgba(15,23,42,0.04); margin-bottom: 12px;}
    .ai-card h4 {margin: 0 0 8px 0; color: #0f172a;}
    .pill {display:inline-block; padding: 4px 10px; border-radius:999px; background:#eef2ff; color:#3730a3; font-size:0.85rem; margin-right:6px; margin-bottom:6px;}
    .risk-high {background:#fef2f2; color:#991b1b; border:1px solid #fecaca;}
    .risk-mid {background:#fff7ed; color:#9a3412; border:1px solid #fed7aa;}
    .risk-low {background:#f0fdf4; color:#166534; border:1px solid #bbf7d0;}
    .small-note {font-size:0.88rem; color:#64748b; line-height:1.6;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_timeseries(scenario: str, seed: int) -> pd.DataFrame:
    return generate_timeseries(scenario, seed=seed)


@st.cache_data(show_spinner=False)
def cached_dispatch(scenario: str, seed: int) -> pd.DataFrame:
    return optimize_dispatch(cached_timeseries(scenario, seed))


@st.cache_data(show_spinner=False)
def cached_faults(scenario: str, seed: int) -> pd.DataFrame:
    return generate_fault_events(scenario, seed=seed)


@st.cache_data(show_spinner=False)
def cached_topology() -> dict:
    return load_topology()


def fmt_mw(value: float) -> str:
    return f"{value:,.1f} MW"


def fmt_mwh(value: float) -> str:
    return f"{value:,.1f} MWh"


def fmt_yuan(value: float) -> str:
    if abs(value) >= 10000:
        return f"{value / 10000:,.2f} 万元"
    return f"{value:,.0f} 元"


def severity_class(severity: str) -> str:
    if severity == "高":
        return "risk-high"
    if severity == "中":
        return "risk-mid"
    return "risk-low"


def build_network_figure(topology: dict, current_row: pd.Series | None = None, fault_df: pd.DataFrame | None = None) -> go.Figure:
    nodes = {n["id"]: n for n in topology["nodes"]}
    fig = go.Figure()

    for line in topology["lines"]:
        a = nodes[line["from"]]
        b = nodes[line["to"]]
        loading = None
        if current_row is not None:
            if line["id"] == "L_C_A_500_01":
                loading = float(current_row.get("line_c_to_a_loading_pct", 50))
            elif line["id"] == "L_A_B_220_01":
                loading = float(current_row.get("line_a_to_b_loading_pct", 50))
        width = 2 if loading is None else max(2, min(8, loading / 16))
        fig.add_trace(
            go.Scattergeo(
                lon=[a["lon"], b["lon"]],
                lat=[a["lat"], b["lat"]],
                mode="lines",
                line=dict(width=width),
                hoverinfo="text",
                text=f"{line['id']}<br>{line['voltage_kv']}kV<br>容量 {line['capacity_mw']}MW"
                + (f"<br>估算负载率 {loading:.1f}%" if loading is not None else ""),
                showlegend=False,
            )
        )

    type_symbol = {
        "hydro": "triangle-up",
        "wind": "circle",
        "storage": "square",
        "thermal": "diamond",
        "load": "x",
        "substation": "star",
    }
    fig.add_trace(
        go.Scattergeo(
            lon=[n["lon"] for n in topology["nodes"]],
            lat=[n["lat"] for n in topology["nodes"]],
            mode="markers+text",
            text=[n["name"] for n in topology["nodes"]],
            textposition="top center",
            marker=dict(
                size=[16 if n["type"] in ["substation", "load"] else 14 for n in topology["nodes"]],
                symbol=[type_symbol.get(n["type"], "circle") for n in topology["nodes"]],
                line=dict(width=1),
            ),
            hovertext=[
                f"{n['name']}<br>{n['type']}<br>{n['area']}<br>容量 {n.get('capacity_mw', '-') }MW"
                for n in topology["nodes"]
            ],
            hoverinfo="text",
            name="设备/负荷节点",
        )
    )

    if fault_df is not None and not fault_df.empty:
        fault_lons, fault_lats, texts, sizes = [], [], [], []
        for _, row in fault_df.iterrows():
            line = next((l for l in topology["lines"] if l["id"] == row["line_id"]), None)
            if not line:
                continue
            a = nodes[line["from"]]
            b = nodes[line["to"]]
            fault_lons.append((a["lon"] + b["lon"]) / 2)
            fault_lats.append((a["lat"] + b["lat"]) / 2)
            texts.append(f"{row['event_id']}<br>{row['defect_type']}<br>风险 {row['risk_score']}<br>{row['suggestion']}")
            sizes.append(12 + row["risk_score"] / 8)
        fig.add_trace(
            go.Scattergeo(
                lon=fault_lons,
                lat=fault_lats,
                mode="markers",
                marker=dict(size=sizes, symbol="circle-open", line=dict(width=3)),
                hovertext=texts,
                hoverinfo="text",
                name="AI告警",
            )
        )

    fig.update_geos(
        projection_type="mercator",
        lataxis_range=[20.8, 25.3],
        lonaxis_range=[106.8, 117.4],
        showland=True,
        showcountries=True,
        showsubunits=True,
        fitbounds=False,
    )
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=20, b=0), legend=dict(orientation="h"))
    return fig


def build_load_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    series = [
        ("A区城市商业居民", "load_city_mw"),
        ("B区工业园", "load_industrial_mw"),
        ("B区数据中心", "load_datacenter_mw"),
        ("C区乡镇负荷", "load_rural_mw"),
    ]
    for name, col in series:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines", stackgroup="load", name=name))
    fig.update_layout(title="分区负荷曲线", yaxis_title="MW", height=390, margin=dict(l=0, r=0, t=45, b=0))
    return fig


def build_dispatch_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for name, col in [
        ("风电使用", "wind_used_mw"),
        ("水电", "hydro_mw"),
        ("储能放电", "discharge_mw"),
        ("外部购电", "import_mw"),
        ("火电", "thermal_mw"),
    ]:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines", stackgroup="dispatch", name=name))
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["load_total_mw"], mode="lines", name="总负荷", line=dict(width=3)))
    fig.add_trace(go.Scatter(x=df["timestamp"], y=-df["charge_mw"], mode="lines", name="储能充电", line=dict(dash="dot")))
    fig.update_layout(title="源网荷储调度结果", yaxis_title="MW", height=430, margin=dict(l=0, r=0, t=45, b=0))
    return fig


def build_storage_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["storage_soc_mwh"], mode="lines+markers", name="储能SOC"))
    fig.add_trace(go.Bar(x=df["timestamp"], y=df["storage_net_mw"], name="净放电功率"))
    fig.update_layout(title="储能SOC与充放电", yaxis_title="MWh / MW", height=350, margin=dict(l=0, r=0, t=45, b=0))
    return fig


def build_fault_bar(fault_df: pd.DataFrame) -> go.Figure:
    grouped = fault_df.groupby(["severity", "defect_type"], as_index=False).size()
    fig = go.Figure()
    for sev in ["高", "中", "低"]:
        sub = grouped[grouped["severity"] == sev]
        if not sub.empty:
            fig.add_trace(go.Bar(x=sub["defect_type"], y=sub["size"], name=f"{sev}风险"))
    fig.update_layout(title="AI巡检缺陷统计", yaxis_title="事件数", height=330, margin=dict(l=0, r=0, t=45, b=0))
    return fig


def render_result_panel(result, candidates, features, work_order):
    st.markdown("#### 识别结果与处置建议")
    st.markdown(
        f"""
        <div class="ai-card">
          <h4>{result.defect_type}</h4>
          <span class="pill {severity_class(result.severity)}">{result.severity}风险</span>
          <span class="pill">置信度 {result.confidence:.1%}</span>
          <span class="pill">风险分 {result.risk_score:.1f}</span>
          <p style="margin-top:10px; margin-bottom:0; line-height:1.7;">{result.suggestion}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, result.risk_score / 100), text=f"综合风险评分：{result.risk_score:.1f} / 100")

    cols = st.columns(3)
    cols[0].metric("缺陷类型", result.defect_type)
    cols[1].metric("置信度", f"{result.confidence:.1%}")
    cols[2].metric("工单优先级", work_order["priority"])

    st.markdown("#### 候选识别排序")
    candidate_df = pd.DataFrame(
        [{"候选缺陷": name, "候选分": round(score, 3), "依据": evidence} for name, score, evidence in candidates]
    )
    st.dataframe(candidate_df, width="stretch", hide_index=True)

    st.markdown("#### 自动生成工单")
    order_table = pd.DataFrame(
        [
            ["工单编号", work_order["work_order_id"]],
            ["线路", work_order["line_id"]],
            ["优先级", work_order["priority"]],
            ["班组", work_order["required_team"]],
            ["时限", work_order["eta"]],
            ["状态", work_order["status"]],
            ["备件/工具", "、".join(work_order["spare_parts"])],
        ],
        columns=["字段", "内容"],
    )
    st.dataframe(order_table, width="stretch", hide_index=True)

    with st.expander("查看原始JSON与图像特征"):
        st.json({"detection": result.as_dict(), "work_order": work_order, "image_features": features.as_dict()})


st.title("源网荷储智能运维与调度数字孪生演示平台")
st.caption("演示层原型：虚拟数据 + AI巡检模拟 + 调度优化 + 网页可视化。生产环境必须接入真实数据、权限、审计和安全校核。")

with st.sidebar:
    st.header("演示参数")
    scenario = st.selectbox("运行场景", list(SCENARIOS.keys()), index=1)
    seed = st.slider("随机种子", 1, 99, 42)
    current_hour = st.slider("当前小时", 0, 23, 14)
    st.info(SCENARIOS[scenario].description)

    st.divider()
    st.subheader("快速说明")
    st.write("1. 页面全部使用虚拟数据。")
    st.write("2. 调度模型使用线性规划。")
    st.write("3. 视觉识别为启发式YOLO风格演示，可替换真实模型。")
    st.write("4. 上传非电力巡检图时，可用缺陷类型下拉框手动指定场景。")

load_df = cached_timeseries(scenario, seed)
dispatch_df = cached_dispatch(scenario, seed)
fault_df = cached_faults(scenario, seed)
topology = cached_topology()
current_row = dispatch_df.iloc[current_hour]
summary = summarize_dispatch(dispatch_df)

tabs = st.tabs(["全网态势", "AI巡检与检修", "负荷预测", "调度优化", "公网部署", "数据与接口"])

with tabs[0]:
    st.subheader("全网实时态势")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("当前总负荷", fmt_mw(current_row["load_total_mw"]))
    c2.metric("A区局部峰值指数", f"{current_row['local_peak_index']:.2f}")
    c3.metric("水电出力", fmt_mw(current_row["hydro_mw"]))
    c4.metric("火电出力", fmt_mw(current_row["thermal_mw"]))
    c5.metric("储能SOC", fmt_mwh(current_row["storage_soc_mwh"]))

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("新能源/水电占比", f"{summary['renewable_share_pct']:.1f}%")
    c7.metric("火电减少量", fmt_mwh(summary["thermal_reduction_mwh"]))
    c8.metric("碳减排估算", f"{summary['carbon_reduction_ton']:.1f} 吨")
    c9.metric("当日调度成本节约", fmt_yuan(summary["cost_saving_yuan"]))

    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(build_network_figure(topology, current_row, fault_df.head(4)), width="stretch", key="overview_network_chart")
    with right:
        st.plotly_chart(build_load_figure(load_df), width="stretch", key="overview_load_chart")

with tabs[1]:
    st.subheader("输配电AI视觉巡检与检修工单")
    st.write("上传图片会先做轻量启发式分析；若图片不是典型电力巡检图，可在“缺陷类型”中手动指定，以便演示工单流转。真实项目应接入训练后的YOLO/ONNX模型。")

    left, right = st.columns([0.95, 1.05])
    with left:
        sample_files = sorted(SAMPLE_DIR.glob("*.png"))
        sample_name = st.selectbox("选择样例图", [p.name for p in sample_files])
        uploaded = st.file_uploader("或上传巡检图片", type=["png", "jpg", "jpeg"])
        defect_choice = st.selectbox("缺陷类型", ["自动判断"] + list(DEFECT_LIBRARY.keys()))
        voltage = st.selectbox("电压等级", [110, 220, 500], index=1)
        if uploaded is not None:
            image = Image.open(uploaded)
            image_name = uploaded.name
        else:
            image = Image.open(SAMPLE_DIR / sample_name)
            image_name = sample_name
        result, annotated, candidates, features = analyze_image(
            image,
            defect_choice,
            voltage_kv=int(voltage),
            seed=seed,
            image_name=image_name,
        )
        st.image(annotated, caption="AI识别结果", use_container_width=True)
        st.caption("提示：当前版本不是训练模型，对任意上传图片只能做演示级判断。要提高真实识别率，需要接入公开数据集或自有巡检图片训练YOLO模型。")

    with right:
        work_order = build_work_order(result, line_id="L_C_A_500_01")
        render_result_panel(result, candidates, features, work_order)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(build_fault_bar(fault_df), width="stretch", key="fault_bar_chart")
    with c2:
        st.plotly_chart(build_network_figure(topology, current_row, fault_df), width="stretch", key="fault_network_chart")

    st.markdown("#### 当前告警队列")
    st.dataframe(fault_df, width="stretch", hide_index=True)

with tabs[2]:
    st.subheader("负荷预测与局部高峰识别")
    peak_row = load_df.loc[load_df["load_city_mw"].idxmax()]
    valley_row = load_df.loc[load_df["load_total_mw"].idxmin()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("A区城市峰值", fmt_mw(peak_row["load_city_mw"]))
    c2.metric("峰值时间", pd.to_datetime(peak_row["timestamp"]).strftime("%H:%M"))
    c3.metric("全网低谷", fmt_mw(valley_row["load_total_mw"]))
    c4.metric("低谷时间", pd.to_datetime(valley_row["timestamp"]).strftime("%H:%M"))

    st.plotly_chart(build_load_figure(load_df), width="stretch", key="forecast_load_chart")
    st.dataframe(
        load_df[[
            "timestamp",
            "load_city_mw",
            "load_industrial_mw",
            "load_datacenter_mw",
            "load_rural_mw",
            "load_total_mw",
            "wind_available_mw",
            "hydro_available_mw",
            "temperature_c",
            "local_peak_index",
        ]],
        width="stretch",
        hide_index=True,
    )

with tabs[3]:
    st.subheader("水电、风电、储能、火电协同调度")
    st.write("优化目标：优先消纳风电和水电，在高峰时使用水电/储能支援，在低谷时火电压降并给储能充电，同时保证工业园和数据中心刚性负荷。")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("总供电量", fmt_mwh(summary["total_load_mwh"]))
    c2.metric("火电电量", fmt_mwh(summary["thermal_mwh"]), delta=fmt_mwh(-summary["thermal_reduction_mwh"]))
    c3.metric("碳排放", f"{summary['carbon_ton']:.1f} 吨", delta=f"-{summary['carbon_reduction_ton']:.1f} 吨")
    c4.metric("弃风/弃电", fmt_mwh(summary["curtailment_mwh"]))
    c5.metric("缺供电量", fmt_mwh(summary["unserved_mwh"]))

    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(build_dispatch_figure(dispatch_df), width="stretch", key="dispatch_stack_chart")
    with right:
        st.plotly_chart(build_storage_figure(dispatch_df), width="stretch", key="storage_soc_chart")

    st.markdown("#### 调度建议")
    for rec in build_dispatch_recommendations(dispatch_df):
        st.write(f"- {rec}")

    st.markdown("#### 调度明细")
    st.dataframe(
        dispatch_df[[
            "timestamp",
            "load_total_mw",
            "wind_used_mw",
            "hydro_mw",
            "thermal_mw",
            "import_mw",
            "charge_mw",
            "discharge_mw",
            "storage_soc_mwh",
            "curtail_mw",
            "unserved_mw",
            "carbon_ton",
            "dispatch_cost_yuan",
        ]],
        width="stretch",
        hide_index=True,
    )

with tabs[4]:
    st.subheader("生成公网网址的部署流程")
    st.markdown(
        """
        这个应用是 Streamlit 动态应用，不能直接放到 GitHub Pages。推荐部署到 Streamlit Community Cloud。

        **需要你配合的账号与动作**

        1. 准备一个 GitHub 账号。
        2. 新建一个公开仓库，例如 `grid-ai-twin-demo`。
        3. 把本项目文件上传到仓库根目录，确保根目录直接包含 `streamlit_app.py` 和 `requirements.txt`。
        4. 打开 Streamlit Community Cloud，选择 GitHub 仓库、分支和入口文件 `streamlit_app.py`。
        5. 部署完成后，会生成 `https://xxx.streamlit.app` 形式的公网地址。

        **建议仓库根目录结构**

        ```text
        grid-ai-twin-demo/
          streamlit_app.py
          requirements.txt
          src/
          data/
          assets/
          docs/
          .streamlit/config.toml
        ```

        **可选：用命令上传到 GitHub**

        ```bash
        git init
        git add .
        git commit -m "init grid ai twin demo"
        git branch -M main
        git remote add origin https://github.com/你的用户名/grid-ai-twin-demo.git
        git push -u origin main
        ```
        """
    )
    st.info("我不能替你注册或登录 GitHub/Streamlit 账号，也不能在你的账号中直接创建仓库。你完成账号授权和仓库上传后，我可以继续根据报错帮你修改部署配置。")

with tabs[5]:
    st.subheader("数据、接口与替换点")
    st.markdown(
        """
        **当前原型的数据流**

        ```text
        虚拟拓扑 topology.json
          + 虚拟负荷/风电/水电曲线
          + AI巡检启发式识别器
          ↓
        调度优化器 scipy.linprog
          ↓
        Streamlit 网页可视化
        ```

        **后续替换点**

        - `src/simulator.py`：替换为 SCADA、EMS、BMS、水情、气象、计量系统数据。
        - `src/fault_ai.py`：替换为 YOLO / ONNX / TensorRT 推理服务。
        - `src/dispatch.py`：扩展潮流约束、机组启停约束、梯级水电水量约束、需求响应约束。
        - `data/topology.json`：替换为真实 GIS/PMS/调度模型导出的拓扑。
        """
    )
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "下载虚拟时序数据 CSV",
            data=load_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="virtual_timeseries.csv",
            mime="text/csv",
        )
        st.download_button(
            "下载调度结果 CSV",
            data=dispatch_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="dispatch_result.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            "下载故障事件 CSV",
            data=fault_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="fault_events.csv",
            mime="text/csv",
        )
        st.download_button(
            "下载拓扑 JSON",
            data=json.dumps(topology, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="topology.json",
            mime="application/json",
        )
