# Streamlit Community Cloud 公网部署说明

## 1. GitHub 仓库结构

把项目文件放到仓库根目录，根目录应直接包含：

```text
streamlit_app.py
requirements.txt
src/
data/
assets/
docs/
.streamlit/config.toml
```

不要把整个项目再套一层中文或空格目录后上传，否则部署时入口路径容易选错。

## 2. 上传到 GitHub

在项目目录打开终端：

```bash
git init
git add .
git commit -m "init grid ai twin demo"
git branch -M main
git remote add origin https://github.com/你的用户名/grid-ai-twin-demo.git
git push -u origin main
```

也可以在 GitHub 网页端选择 **Add file -> Upload files** 直接上传。

## 3. Streamlit Community Cloud 设置

1. 登录 Streamlit Community Cloud。
2. 点击 **Create app**。
3. 选择 **Yup, I have an app**。
4. Repository 选择你的 GitHub 仓库。
5. Branch 选择 `main`。
6. Main file path 填：`streamlit_app.py`。
7. 点击 Deploy。

部署完成后会得到类似下面的公网地址：

```text
https://你的项目名.streamlit.app
```

## 4. 常见错误

### 找不到 streamlit_app.py

原因：文件没有放在仓库根目录，或者 Main file path 写错。

处理：确认 GitHub 仓库页面第一层就能看到 `streamlit_app.py`。

### ModuleNotFoundError

原因：`requirements.txt` 没有上传或依赖没有写进去。

处理：确认仓库根目录有 `requirements.txt`。

### 图片识别不准确

当前版本是演示级启发式识别，不是真实训练模型。真实识别需要：

- 收集或下载电力巡检数据集；
- 标注缺陷框；
- 训练 YOLO；
- 用 ONNX 或 Ultralytics 替换 `src/fault_ai.py` 的 `analyze_image()`。
