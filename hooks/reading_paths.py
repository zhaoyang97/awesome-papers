"""Curated routes, shared between the two editions of the site."""

from mkdocs.exceptions import PluginError


# Each step has a short label and a reason to read it in either edition.
ROUTES = (
    ("attention", ("从注意力到语言模型", "From attention to language models"), (
        ("2014_attention", "Bahdanau Attention", "先看翻译模型如何学会对齐源句和译文。", "Start with learned alignment between source and target words."),
        ("2017_transformer", "Transformer", "看注意力如何从辅助模块变成并行架构的核心。", "See how attention became the core of a parallel architecture."),
        ("2018_bert", "BERT", "用掩码预训练理解双向编码器这条路线。", "Follow the encoder branch through masked pretraining."),
        ("2018_gpt1", "GPT-1", "对照 BERT，看因果语言建模如何走向通用生成。", "Contrast BERT with the causal language modeling approach."),
        ("2020_gpt3", "GPT-3", "看规模扩大后，模型如何用示例完成新任务。", "See what scale changed about learning from examples in the prompt."),
    )),
    ("diffusion", ("从去噪到可控图像生成", "From denoising to controllable image generation"), (
        ("2020_ddpm", "DDPM", "先弄懂逐步加噪、学习去噪和采样的关系。", "Learn how adding noise, predicting noise, and sampling fit together."),
        ("2022_cfg", "Classifier-Free Guidance", "看同一模型的有条件与无条件预测如何控制生成。", "See how conditional and unconditional predictions guide generation."),
        ("2022_stable_diffusion", "Stable Diffusion", "理解为什么把去噪搬到潜空间能降低成本。", "Understand why denoising in latent space reduces cost."),
        ("2022_controlnet", "ControlNet", "看边缘、姿态等条件如何约束图像的结构。", "See how edges or poses can constrain image structure."),
        ("2022_dit", "DiT", "对照 U-Net，看 Transformer 如何充当去噪网络。", "Compare a Transformer denoiser with the earlier U-Net."),
    )),
    ("reinforcement", ("深度强化学习：价值、搜索与策略", "Deep reinforcement learning: value, search, and policy"), (
        ("2013_dqn", "DQN", "从 Atari 入手，看模型如何从像素预测动作价值。", "Start with predicting action values directly from Atari pixels."),
        ("2016_alphago", "AlphaGo", "看价值网络和策略网络如何配合树搜索。", "See how policy and value networks work with tree search."),
        ("2017_alphazero", "AlphaZero", "与 AlphaGo 对照，看自我对弈如何替代人类棋谱。", "Contrast AlphaGo with an approach that learns from self-play alone."),
        ("2017_ppo", "PPO", "换一条路线，看不依赖树搜索的策略如何稳定更新。", "Switch to stabilizing policy updates without tree search."),
        ("2022_instructgpt", "InstructGPT", "看策略优化如何用于人类偏好反馈。", "See how policy optimization is used with human preference feedback."),
    )),
)

# Branches that are useful even when they are not on a linear route.
BRANCHES = {
    "2017_transformer": (
        ("2018_bert", "BERT", "接着读双向编码器和掩码预训练。", "Continue with bidirectional encoders and masked pretraining."),
        ("2018_gpt1", "GPT-1", "对照只用解码器的生成路线。", "Compare the decoder-only route to generation."),
        ("2020_vit", "ViT", "看 Transformer 如何把图像块当作词元。", "See how the architecture treats image patches as tokens."),
    ),
    "2020_vit": (
        ("2017_transformer", "Transformer", "回看图像块继承了怎样的序列架构。", "Revisit the sequence architecture that ViT inherited."),
        ("2021_swin_transformer", "Swin Transformer", "对照分层特征和滑动窗口如何适配视觉任务。", "Compare how hierarchy and shifted windows adapt attention to vision."),
        ("2022_mae", "MAE", "看掩码重建如何训练视觉编码器。", "See how masked reconstruction trains a visual encoder."),
    ),
}


def on_files(files, config, **kwargs):
    notes = {file.name: file.url for file in files.documentation_pages() if file.name != "index"}
    required = {step[0] for _, _, steps in ROUTES for step in steps}
    required.update(BRANCHES)
    required.update(step[0] for steps in BRANCHES.values() for step in steps)
    if missing := required - notes.keys():
        raise PluginError(f"Reading paths refer to missing notes: {', '.join(sorted(missing))}")
    config.extra["reading_path_urls"] = {name: notes[name] for name in required}


def on_page_context(context, page, config, **kwargs):
    lang = 0 if config.theme.get("language") == "zh" else 1
    urls = config.extra["reading_path_urls"]

    def entry(step):
        return {"url": urls[step[0]], "title": step[1], "reason": step[2 + lang]}

    if page.is_homepage:
        if page.content.count("<!-- reading-paths -->") != 1:
            raise PluginError("Homepage must contain exactly one <!-- reading-paths --> slot")
        context["reading_paths"] = [
            {"id": route_id, "title": title[lang], "steps": [entry(step) for step in steps]}
            for route_id, title, steps in ROUTES
        ]
        return

    name = page.file.name
    for route_id, title, steps in ROUTES:
        ids = [step[0] for step in steps]
        if name in ids:
            index = ids.index(name)
            # Continue forward first, then provide a nearby prerequisite.
            alternatives = list(steps[index + 1:]) + list(reversed(steps[:index]))
            context["reading_path"] = {"id": route_id, "title": title[lang]}
            context["further_reading"] = [entry(step) for step in alternatives[:2]]
            break
    if name in BRANCHES:
        context["further_reading"] = [entry(step) for step in BRANCHES[name]]
