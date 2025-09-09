# 🚗 多模态语义搜索系统（NLP_Retrieval_System）

一个基于 **CLIP** 和 **Milvus** 的跨模态语义检索系统，支持**文本→图像**、**文本→文本**的高效搜索，专为**自动驾驶与交通场景**优化。

> 适用于：需要从大量驾驶场景数据中**快速检索语义相似内容**的研发人员、数据标注团队、算法工程师。(仅支持英文输入)

---

## ✨ 核心功能

| 功能 | 描述                                         |
|------|--------------------------------------------|
| 🔍 文本搜图像 | 输入“Driving in the rain at night”，返回相似场景图像  |
| 🧠 文本搜文本 | 输入“Pedestrians cross the road”，返回语义相近的文本描述 |
| ⚡ 毫秒级搜索 | 基于 Milvus 向量数据库，支持百万级数据秒级响应                |
| 🔒 本地部署 | 支持离线运行，保护数据隐私                              |
| 🖥️ 可视化界面 | 基于 Gradio，无需前端开发即可交互使用                     |

---

## 🛠 技术架构

| 模块 | 技术 | 用途 |
|------|------|------|
| 特征提取 | [OpenAI CLIP](https://github.com/openai/CLIP) | 图像与文本统一编码为向量 |
| 向量搜索 | [Milvus](https://milvus.io/) | 存储与检索高维向量 |
| 前端界面 | [Gradio](https://gradio.app/) | 快速搭建 Web 交互界面 |
| 数据处理 | Towhee / Pillow / Pandas | 数据清洗、 embedding 管道 |
| 部署方式 | Docker + Python | 支持本地与服务器部署 |

---
## 📦 安装

### 前提条件

- Python 3.8+
- Milvus 2.2+ (Standalone 或 Cluster 模式)
- GPU 推荐 (加速 CLIP 模型推理)

## ✅ 文件结构


| 功能 | 描述                                                                                             |
|------|------------------------------------------------------------------------------------------------|
| app.py | 带有 Gradio 界面的主应用程序文件                                                                           |
| insert_text.py | 插入文本数据的脚本                                                                                      |
| milvus_utils.py | 与 Milvus (向量数据库) 相关的工具类                                                                        |
| csvdata | CSV 数据文件目录,包含nuScene的部分图片(2424张)与1000条有关nuScene驾驶场景的文本描述                                       |
| models | 模型文件目录,模型为clip_vit_base_patch16                                                                |
| 1_build_text_image_search_engine.ipynb | 构建文本和图像搜索引擎的 Jupyter 笔记本(本工程参考)                                                                |
| img_data | 部分nuScene数据集(包含CAM_BACK,CAM_BACK_LEFT,CAM_BACK_RIGHT,CAM_FRONT,CAM_FRONT_LEFT,CAM_FRONT_RIGHT) |
| requirements.txt | 所需 Python 包列表                                                                                  |


 ##  🔧 容器启动教程

### 启动 Milvus
- 打开dockerdesktop
- cd path/to/your path
- docker-compose up -d

### 查看容器状态
- docker ps -a

### 获取 Milvus 服务 IP（Windows）
- ipconfig


 ## 🖥️ 项目启动

- 管理员身份打开pycharm
- 运行app.py
- 项目在localhost7860运行，也可通过给gradio分享功能让所有人使用

 ### ⚡ gradio分享功能

- Gradio 的共享链接功能依赖公网穿透服务，校园网或防火墙可能屏蔽相关端口
- 解决方案：可使用本地部署或部署到云服务器（如阿里云、腾讯云、Hugging Face Spaces）






