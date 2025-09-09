import gradio as gr
import pandas as pd
import numpy as np
from towhee import pipe, ops
from PIL import Image
import time

LOCAL_CLIP = './models/local_clip_model'

df_image = pd.read_csv('csvdata/nuScenes_v1.0_mini.csv')
id2path = df_image.set_index('id')['path'].to_dict()

df_text = pd.read_csv('csvdata/driving_scene_text.csv')
id2text = df_text.set_index('id')['text'].to_dict()

text2vec_pipe = (
    pipe.input('text')
    .map('text', 'vec', ops.image_text_embedding.clip(
        model_name=LOCAL_CLIP, modality='text', device = 0))
    .map('vec', 'vec_norm', lambda x: x / np.linalg.norm(x))
    .output('vec_norm')
)

def retrieve_by_mode(text, mode):
    """
    按检索模式返回结果：
    - mode='text2image'：文搜图→返回5张PIL图像
    - mode='text2text'：文搜文→返回5条匹配文本及相似度分数
    """
    # 空输入处理
    if not text.strip():
        if mode == 'text2image':
            return [None] * 5, [0.0] * 5
        else:
            return [("", 0.0)] * 5  # (文本, 相似度)

    start_time = time.time()
    # 1. 生成输入文本的归一化向量
    vec_norm = text2vec_pipe(text).to_list()[0][0]
    # 2. 构建Milvus检索管道（按模式过滤ID范围）
    if mode == 'text2image':
        # 文搜图：仅检索图像ID（2000+），返回5个ID
        search_pipe = (
            pipe.input('vec')
            .map('vec', 'res', ops.ann_search.milvus_client(
                host='127.0.0.1', port='19530',
                collection_name='multimodal_search',
                metric_type='IP',  # 内积（归一化后等价于余弦相似度）
                limit=5,
                expr=f"id >= 2000"  # 过滤条件
            ))
            .map('res', 'ids_with_scores', lambda x: [(int(i[0]), float(i[1])) for i in x])  # 提取ID和分数
            .output('ids_with_scores')
        )
        # 检索→获取图像路径→加载PIL图像
        ids_with_scores = search_pipe(vec_norm).to_list()[0][0]
        results = [Image.open(id2path[i]).convert('RGB') for i, score in ids_with_scores]
        scores = [score for i, score in ids_with_scores]
        return results, scores

    else:  # mode='text2text'
        # 文搜文：返回5个ID及分数
        search_pipe = (
            pipe.input('vec')
            .map('vec', 'res', ops.ann_search.milvus_client(
                host='127.0.0.1', port='19530',
                collection_name='multimodal_search',
                metric_type='IP',
                limit=5,
                expr=f"id <= 1000"  # 过滤条件：仅文本ID
            ))
            .map('res', 'ids_with_scores', lambda x: [(int(i[0]), float(i[1])) for i in x])  # 提取ID和分数
            .output('ids_with_scores')
        )
        # 检索→获取文本内容和相似度分数
        ids_with_scores = search_pipe(vec_norm).to_list()[0][0]
        results = [(id2text[i], score) for i, score in ids_with_scores]

    # 打印耗时（调试用）
    end_time = time.time()
    print(f"{mode} 耗时: {end_time - start_time:.2f}秒")
    return results


# 自定义CSS（增强文本结果区样式）
custom_css = """
/* ================= 主题变量 ================= */
/* ========= 基础变量定义 - 便于统一修改 ========= */
:root {
    --primary: #4CAF50;
    --primary-light: #81C784;
    --primary-dark: #388E3C;
    --border-gray: #ddd; /* 默认浅色边框 */
    --transition-speed: 0.3s;
    --border-radius: 8px;
    --content-width: 500px; /* 统一宽度 */
}

/* 浅色主题变量 */
:root {
    --bg-light: #ffffff;
    --bg-card-light: #f5f5f5;
    --bg-card-hover-light: #eeeeee;
    --text-dark: #333333;
    --text-medium: #555555;
    --text-light: #888888;
}

/* 深色主题变量 */
[data-theme="dark"] {
    --bg-dark: #1e1e1e;
    --bg-card-dark: #2c2c2c;
    --bg-card-hover-dark: #363636;
    --text-on-dark: #e0e0e0;
    --border-gray: #444; /* 深色边框 */
}

/* ========= 顶部标题与描述 ========= */
#title { 
    text-align: center; 
    color: var(--primary); 
    font-weight: 700; 
    font-size: 2.5rem;
    margin-bottom: 0.8rem;
    letter-spacing: 0.5px;
    word-wrap: break-word; /* 标题换行 */
}
#description { 
    text-align: center; 
    margin-bottom: 3rem; 
    font-size: 1.2rem;
    max-width: 900px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.6;
    word-wrap: break-word; /* 描述文本换行 */
}
.footer { 
    text-align: center; 
    font-size: 0.9em; 
    margin-top: 4rem; 
    padding: 2rem;
    border-top: 1px solid var(--border-gray);
    word-wrap: break-word;
}


.image-row {
    display: flex;
    justify-content: center;
    gap: 25px;
    max-width: calc(var(--content-width) * 5 + 100px);
    margin: 0 auto 3rem;
    flex-wrap: wrap;
}
.image-card {
    flex: 0 0 auto;
    width: var(--content-width); 
    display: flex;
    flex-direction: column;
    align-items: center;
    transition: all var(--transition-speed) ease;
    border-radius: var(--border-radius);
    overflow: hidden;
    border: 1px solid var(--border-gray);
}
.image-card:hover {
    transform: translateY(-8px);
    box-shadow: 0 15px 35px rgba(0,0,0,0.3);
    border-color: var(--primary);
}
.image-card img {
    width: 100%;
    height: 320px; /* 图片更大 */
    object-fit: cover;
    transition: transform var(--transition-speed) ease;
}
.image-card:hover img {
    transform: scale(1.08);
}
.score-txt {
    width: 100%;
    margin: 15px 0;
    font-size: 0.95em;
    text-align: center; /* 文本居中 */
    padding: 0 20px;
    font-weight: 500;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    word-wrap: break-word; /* 分数文本换行 */
}
.similarity-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 100%;
    margin-top: 8px;
}
.similarity-bar {
    height: 4px;
    width: 90%; /* 进度条宽度 */
    background: var(--border-gray);
    border-radius: 2px;
    margin-top: 6px;
    overflow: hidden;
}
.similarity-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--primary) 0%, var(--primary-light) 100%);
    border-radius: 2px;
    transition: width 0.5s ease-out;
}
.similarity-text {
    font-size: 0.85em;
    color: var(--primary-light);
    margin-top: 5px;
    font-weight: 500;
    white-space: normal; /* 允许换行 */
}

#text_result_zone {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 12px;
    border-radius: var(--border-radius);
    width: var(--content-width); /* 使用统一宽度 */
    max-width: var(--content-width);
    margin: 0 auto;
    border: 1px solid var(--border-gray);
}
.text-result-card {
    border-radius: var(--border-radius) !important;
    padding: 10px 12px 10px 40px !important;
    border: 1px solid var(--border-gray) !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.15) !important;
    position: relative;
    transition: all var(--transition-speed) ease;
    min-height: 55px;
    overflow: visible; /* 允许内容完整显示 */
}
.text-result-card:hover {
    transform: translateX(3px);
    border-color: var(--primary-light) !important;
}
.text-result-rank {
    position: absolute; 
    top: 0; 
    left: 0;
    width: 32px; 
    height: 32px;
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%); 
    color: #fff;
    display: flex; 
    align-items: center; 
    justify-content: center;
    font-weight: 700; 
    font-size: 0.9em;
    border-radius: 0 0 8px 0;
    box-shadow: 0 2px 5px rgba(0,0,0,0.2);
}
.text-result-content {
    margin-top: 0;
    font-size: 0.9em !important; /* 稍大一点字体 */
    line-height: 1.6 !important; /* 增加行高 */
    white-space: normal !important; /* 允许文本换行 */
    overflow: visible !important; /* 取消隐藏 */
    text-overflow: clip !important; /* 取消省略号 */
    max-width: 100%;
}
.text-result-score {
    margin-top: 6px;
    font-size: 0.82em !important;
    display: flex;
    justify-content: space-between;
    align-items: center;
    white-space: normal;
}

/* ========= 浅色主题样式 ========= */
@media (prefers-color-scheme: light) {
    body {
        background-color: var(--bg-light);
    }
    
    #description, .footer {
        color: var(--text-medium);
    }
    
    .image-card, #text_result_zone, .text-result-card {
        background-color: var(--bg-card-light);
    }
    
    .image-card:hover, .text-result-card:hover {
        background-color: var(--bg-card-hover-light);
    }
    
    .score-txt, .text-result-content, .text-result-score {
        color: var(--text-dark);
    }
}

/* ========= 深色主题样式 ========= */
@media (prefers-color-scheme: dark) {
    body {
        background-color: var(--bg-dark);
    }
    
    #description, .footer {
        color: var(--text-light);
    }
    
    .image-card, #text_result_zone, .text-result-card {
        background-color: var(--bg-card-dark);
    }
    
    .image-card:hover, .text-result-card:hover {
        background-color: var(--bg-card-hover-dark);
    }
    
    .score-txt, .text-result-content, .text-result-score {
        color: var(--text-on-dark);
    }
}

/* 响应式调整 */
@media (max-width: 1800px) {
    :root {
        --content-width: 450px;
    }
    .image-card img {
        height: 300px;
    }
}

@media (max-width: 1600px) {
    :root {
        --content-width: 420px;
    }
    .image-card img {
        height: 280px;
    }
}

@media (max-width: 1400px) {
    :root {
        --content-width: 380px;
    }
    .image-card img {
        height: 260px;
    }
}

@media (max-width: 1200px) {
    :root {
        --content-width: 350px;
    }
    .image-card img {
        height: 240px;
    }
}

@media (max-width: 1024px) {
    :root {
        --content-width: 320px;
    }
    .image-card img {
        height: 220px;
    }
}

@media (max-width: 900px) {
    :root {
        --content-width: 380px;
    }
    .image-row {
        gap: 20px;
    }
    .image-card {
        width: var(--content-width);
    }
    .image-card img {
        height: 250px;
    }
    #text_result_zone {
        width: var(--content-width);
    }
}

@media (max-width: 768px) {
    :root {
        --content-width: 350px;
    }
    .image-card img {
        height: 230px;
    }
    #description {
        font-size: 1.1rem;
        padding: 0 10px;
    }
}

@media (max-width: 480px) {
    :root {
        --content-width: 320px;
    }
    .image-card img {
        height: 210px;
    }
    .text-result-content {
        font-size: 0.85em !important;
    }
    #title {
        font-size: 2rem;
        padding: 0 10px;
    }
    #description {
        font-size: 1rem;
    }
}

"""


examples = [
    ["A white SUV slowly passes a cyclist in a bike lane on a tree-lined urban street under soft daylight.", "text2image"],  # 文搜图示例
    ["Pedestrians cross a city street at a zebra crossing as the traffic light turns red", "text2image"],
    ["A gray compact SUV is parked next to a red full-size SUV on a city street", "text2image"],  # 文搜文示例
    ["City center lane reversal for event traffic", "text2text"],
    ["rural T tractor", "text2text"]
]

# 构建Gradio界面
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as iface:
    gr.Markdown("<h1 id='title'>CLIP+Milvus 多模态搜索系统</h1>")
    gr.Markdown("<div id='description'>输入英文描述，选择检索模式，返回最相似的结果</div>")
    gr.Markdown("<div id='description'>数据集包含nuScenes_v1.0_mini的部分图片(2424张)与1000条有关nuScene驾驶场景的文本描述</div>")

    # 核心交互区：文本输入 + 模式选择 + 按钮
    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="输入描述（英文）",
                placeholder="例如: City center lane reversal for event traffic",
                lines=2
            )
        with gr.Column(scale=1):
            mode_select = gr.Dropdown(
                choices=["text2image", "text2text"],
                label="检索模式",
                value="text2image",  # 默认文搜图
                interactive=True
            )

    with gr.Row():
        submit_btn = gr.Button("搜索", variant="primary")
        clear_btn = gr.Button("清空")

    # 示例区域（支持模式联动）
    gr.Examples(
        examples=examples,
        inputs=[text_input, mode_select],
        label="示例查询（点击尝试）"
    )

    # 结果展示区（根据模式动态切换，为文本区添加ID便于CSS定位）
    gr.Markdown("### 搜索结果")
    # 文搜图结果区（默认显示，隐藏时清空）
    with gr.Column(visible=True, elem_classes="image-result-zone") as image_result_zone:
        image_outputs, score_outputs = [], []
        with gr.Row():
            for i in range(5):
                with gr.Column(min_width=150, elem_classes="image-container"):
                    im = gr.Image(
                        label=f"图片 {i + 1}",
                        type="pil",
                        elem_classes="thumbnail",
                        height=150,
                        width=150
                    )
                    # 添加相似度分数显示
                    score_md = gr.Markdown(elem_classes="image-score")
                    image_outputs.append(im)
                    score_outputs.append(score_md)

    # 文搜文结果区（默认隐藏，添加ID用于CSS样式定位）
    with gr.Column(visible=False, elem_id="text_result_zone") as text_result_zone:
        text_outputs = []
        for i in range(5):
            with gr.Column(elem_classes="text-result-card"):
                # 排名标识
                gr.Markdown(f"<div class='text-result-rank'>{i + 1}</div>", visible=True)
                # 文本内容
                content = gr.Markdown(label=f"文本结果 {i + 1}", elem_classes="text-result-content")
                # 相似度分数
                score = gr.Markdown(elem_classes="text-result-score")
                # 相似度进度条
                bar = gr.HTML(elem_classes="similarity-bar")
                text_outputs.append((content, score, bar))

    # 状态指示器（保留）
    progress = gr.Textbox(
        label="状态",
        value="等待输入...",
        interactive=False
    )

    # 页脚（更新功能说明）
    gr.Markdown("""
    <div class='footer'>
        CLIP+Milvus 双模式检索系统 | 支持文本→图像、文本→文本跨模态检索
    </div>
    """)


    def update_progress(text):
        """更新状态提示"""
        return "正在搜索中，请稍候..." if text.strip() else "等待输入..."


    def switch_result_zone(mode):
        """根据模式切换结果展示区（显示对应区域，隐藏另一区域）"""
        return {
            image_result_zone: gr.update(visible=(mode == "text2image")),
            text_result_zone: gr.update(visible=(mode == "text2text"))
        }


    def clear_all():
        """清空所有输入和结果"""
        updates = {
            text_input: "",
            progress: "等待输入...",
            **{img: None for img in image_outputs},
            **{score_md: "" for score_md in score_outputs}
        }
        # 清空文本结果的各个部分
        for content, score, bar in text_outputs:
            updates[content] = ""
            updates[score] = ""
            updates[bar] = ""
        return updates


    # 1. 模式切换时更新结果区显示
    mode_select.change(
        fn=switch_result_zone,
        inputs=mode_select,
        outputs=[image_result_zone, text_result_zone]
    )

    # 2. 文本输入变化时更新状态
    text_input.change(
        fn=update_progress,
        inputs=text_input,
        outputs=progress
    )


    # 3. 搜索按钮：使用动态函数选择输出目标
    def dynamic_retrieve(text, mode):
        """动态调用检索函数并返回对应格式结果"""
        if mode == "text2image":
            results, scores = retrieve_by_mode(text, mode)
            updates = {}
            for i, img_component in enumerate(image_outputs):
                if i < len(results):
                    updates[img_component] = results[i]
                else:
                    updates[img_component] = None

            # 更新相似度分数显示
            for i, score_component in enumerate(score_outputs):
                if i < len(scores):
                    updates[score_component] = f"相似度: {scores[i]:.2f}"
                else:
                    updates[score_component] = ""
            return updates
        else:
            results = retrieve_by_mode(text, mode)
            updates = {}
            for i, (content, score_comp, bar_comp) in enumerate(text_outputs):
                if i < len(results):
                    text_content, similarity = results[i]
                    # 限制相似度显示为两位小数
                    similarity_str = f"相似度: {similarity:.2f}"
                    # 生成进度条HTML，限制最大宽度为100%
                    bar_width = min(100, max(30, similarity * 100))  # 确保至少有30%的基础宽度
                    bar_html = f"<div class='similarity-fill' style='width: {bar_width}%'></div>"

                    updates[content] = text_content
                    updates[score_comp] = similarity_str
                    updates[bar_comp] = bar_html
                else:
                    updates[content] = ""
                    updates[score_comp] = ""
                    updates[bar_comp] = ""
            return updates


    submit_btn.click(
        fn=dynamic_retrieve,  # 动态结果分发函数
        inputs=[text_input, mode_select],
        outputs=image_outputs + score_outputs + [item for trio in text_outputs for item in trio]  # 合并所有输出组件
    ).then(
        lambda: "搜索完成!",  # 搜索结束后更新状态
        None,
        progress
    )

    # 4. 清空按钮：重置所有内容
    clear_btn.click(
        fn=clear_all,
        outputs=[text_input, progress] + image_outputs + score_outputs + [item for trio in text_outputs for item in
                                                                          trio]
    )

# 启动界面（支持共享和内嵌）
if __name__ == '__main__':
    iface.launch(share=True, inline=True)