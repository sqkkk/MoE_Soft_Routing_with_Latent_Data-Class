from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "e47674b6-c438-4c47-8a28-f093f333c7c0.png"
OUTPUT_PATH = ROOT / "lcpr_moe_research_plan_formal_yahei.pdf"
FONT_DIR = Path("C:/Windows/Fonts")
FONT_REGULAR = "MicrosoftYaHei"
FONT_BOLD = "MicrosoftYaHei-Bold"


pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(FONT_DIR / "msyh.ttc")))
pdfmetrics.registerFont(TTFont(FONT_BOLD, str(FONT_DIR / "msyhbd.ttc")))


def make_styles():
    base = getSampleStyleSheet()
    base["Normal"].fontName = FONT_REGULAR
    base["Normal"].fontSize = 10.5
    base["Normal"].leading = 17
    base["Normal"].wordWrap = "CJK"

    return {
        "title": ParagraphStyle(
            "TitleCN",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=23,
            leading=31,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#10264d"),
            spaceAfter=10,
            wordWrap="CJK",
        ),
        "subtitle": ParagraphStyle(
            "SubtitleCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=12,
            leading=18,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4d5f78"),
            spaceAfter=18,
            wordWrap="CJK",
        ),
        "h1": ParagraphStyle(
            "Heading1CN",
            parent=base["Heading1"],
            fontName=FONT_BOLD,
            fontSize=15,
            leading=22,
            textColor=colors.HexColor("#10264d"),
            spaceBefore=10,
            spaceAfter=7,
            wordWrap="CJK",
        ),
        "h2": ParagraphStyle(
            "Heading2CN",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=12.5,
            leading=18,
            textColor=colors.HexColor("#1d5f55"),
            spaceBefore=7,
            spaceAfter=5,
            wordWrap="CJK",
        ),
        "body": ParagraphStyle(
            "BodyCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=10.5,
            leading=17,
            firstLineIndent=0,
            alignment=TA_LEFT,
            spaceAfter=5,
            wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "BulletCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=10.2,
            leading=16,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=3,
            wordWrap="CJK",
        ),
        "note": ParagraphStyle(
            "NoteCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=10,
            leading=16,
            textColor=colors.HexColor("#42526e"),
            backColor=colors.HexColor("#f5f8fb"),
            borderColor=colors.HexColor("#d6e2ef"),
            borderWidth=0.5,
            borderPadding=6,
            spaceBefore=5,
            spaceAfter=7,
            wordWrap="CJK",
        ),
        "equation": ParagraphStyle(
            "EquationCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=10.5,
            leading=17,
            leftIndent=18,
            textColor=colors.HexColor("#263238"),
            spaceBefore=3,
            spaceAfter=5,
            wordWrap="CJK",
        ),
        "caption": ParagraphStyle(
            "CaptionCN",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#506070"),
            spaceBefore=7,
            wordWrap="CJK",
        ),
    }


styles = make_styles()


def p(text, style="body"):
    return Paragraph(text, styles[style])


def h1(text):
    return p(text, "h1")


def h2(text):
    return p(text, "h2")


def bullet(text):
    return Paragraph(f"• {text}", styles["bullet"])


def numbered(items):
    flowables = []
    for i, item in enumerate(items, 1):
        flowables.append(Paragraph(f"{i}. {item}", styles["bullet"]))
    return flowables


def key_value_table(rows, col_widths):
    table = Table(
        [[Paragraph(a, styles["body"]), Paragraph(b, styles["body"])] for a, b in rows],
        colWidths=col_widths,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef5f4")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1d5f55")),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d7e3e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = doc.pagesize
    canvas.setFont(FONT_REGULAR, 8.5)
    canvas.setFillColor(colors.HexColor("#6b778c"))
    canvas.drawString(doc.leftMargin, 11 * mm, "基于潜在数据类的持久化 MoE 路由研究计划")
    canvas.drawRightString(width - doc.rightMargin, 11 * mm, str(page_num))
    canvas.setStrokeColor(colors.HexColor("#d9e2ec"))
    canvas.setLineWidth(0.4)
    canvas.line(doc.leftMargin, 16 * mm, width - doc.rightMargin, 16 * mm)
    canvas.restoreState()


def add_intro(story):
    story.append(Spacer(1, 16 * mm))
    story.append(p("基于潜在数据类的持久化 MoE 路由研究计划", "title"))
    story.append(p("Latent Class Prior for Persistent MoE Routing", "subtitle"))
    story.append(p("日期：2026 年 5 月 15 日", "subtitle"))
    story.append(Spacer(1, 8 * mm))
    story.append(h1("1. 研究目标与核心假设"))
    story.append(
        p(
            "现有 MoE router 通常基于当前 token 的 hidden state 独立选择 experts。这一设计具有较高灵活性，"
            "但在长文本、代码、数学推理以及同一文档内的连续片段中，可能导致相邻 token 的 expert set 频繁变化，"
            "从而带来路由抖动、缓存与预取效率下降，以及专家分工不稳定等问题。"
        )
    )
    story.append(
        p(
            "本研究拟引入一种可学习的 latent class prior：模型首先根据当前文档或片段估计其潜在上下文类别，"
            "再由该类别产生对 experts 的软偏好，并将其加入 token-level router logits。最终 expert 选择仍由 token-level router 决定，"
            "latent class 仅提供上下文层面的可持续先验。"
        )
    )
    story.append(
        p(
            "核心假设是：稳定上下文偏好，而不是硬性固定 expert pool，可以在保持 token-level 表达自由度的同时，"
            "降低无意义的 expert switching，并促进更清晰的专家分工。"
        )
    )
    story.append(
        p(
            "方法边界：本方案不采用 hard expert pool，不强制所有 experts 全局均匀使用；负载相关目标主要作为安全约束，"
            "用于避免 dead expert、持续过载和 capacity overflow。"
        )
    )


def add_figure_page(story):
    story.append(NextPageTemplate("Landscape"))
    story.append(PageBreak())
    story.append(h1("2. 技术框架示意图"))
    with PILImage.open(IMAGE_PATH) as img:
        img_w, img_h = img.size
    max_w = landscape(A4)[0] - 32 * mm
    max_h = landscape(A4)[1] - 80 * mm
    scale = min(max_w / img_w, max_h / img_h)
    story.append(Image(str(IMAGE_PATH), width=img_w * scale, height=img_h * scale, hAlign="CENTER"))
    story.append(
        p(
            "图 1：基于潜在数据类的持久化 MoE 路由框架。图中 latent class prior 作为软偏置参与路由分数融合，"
            "时序控制器负责调节先验的保持与切换。专家选择仍保留 token-level router 的自由度，并通过全局回退与安全约束降低退化风险。",
            "caption",
        )
    )
    story.append(NextPageTemplate("Portrait"))
    story.append(PageBreak())


def add_method(story):
    story.append(h1("3. 方法设计"))
    story.append(h2("3.1 基础路由"))
    story.append(p("普通 MoE router 的基础打分可表示为："))
    story.append(p("r_{t,e} = h_t^T w_e", "equation"))
    story.append(p("其中，h_t 表示第 t 个 token 的 hidden state，w_e 表示 expert e 对应的 router 向量。"))

    story.append(h2("3.2 类条件专家偏置"))
    story.append(
        p(
            "对于输入片段或文档 x，引入 class router 预测 latent class 分布 p(c|x)。每个 class c 学习一个 expert bias "
            "b_c ∈ R^E，用于表达该上下文类别对各个 expert 的软偏好。融合后的路由分数为："
        )
    )
    story.append(p("s_{t,e} = r_{t,e} + beta * sum_c p(c|x) b_{c,e}", "equation"))
    story.append(
        p(
            "其中 beta 控制 class prior 的影响强度。直观上，当前 token 仍根据自身 hidden state 进行选择，"
            "但文档或片段级上下文会提示哪些 experts 更可能适合当前任务。"
        )
    )

    story.append(h2("3.3 软先验与全局回退"))
    story.append(
        p(
            "本研究不建议令某个 class 只能访问固定 expert set E_c。硬性 expert pool 在 class 预测错误时容易损害质量，"
            "也会限制 token-level router 的纠错能力。推荐策略是仅对 expert logits 施加 soft bias，并保留 global fallback："
            "至少允许一个 expert 来自原始 global router。"
        )
    )
    story.append(
        p(
            "该设计使模型同时具备上下文先验和局部修正能力，避免 latent class prior 将路由结果锁死。"
        )
    )

    story.append(h2("3.4 时序持久化"))
    story.append(
        p(
            "时序持久化的目标是稳定 class prior，而不是直接锁定具体 expert。可采用如下平滑形式："
        )
    )
    story.append(p("p_t(c) = rho_t p_{t-1}(c) + (1 - rho_t) ClassRouter(x_t)", "equation"))
    story.append(
        p(
            "当 rho_t 较大时，模型沿用上一片段的 class prior；当 rho_t 较小时，模型切换到新的 class prior。"
            "这一机制稳定的是上下文偏好，因此相较于强制 expert mask，表达能力损失更小。"
        )
    )


def add_balance_training(story):
    story.append(h1("4. 负载均衡与专家分工"))
    story.append(
        p(
            "负载均衡不应被简单理解为所有 experts 的使用频率越均匀越好。合理的 MoE 模型应允许不同 latent class "
            "对不同 experts 形成稳定偏好；例如代码、数学和叙事文本可能自然依赖不同专家子集。这类不均衡可能正是 specialization 的体现。"
        )
    )
    story.append(
        p(
            "因此，本研究不将全局均匀负载作为主要优化目标，而是采用 specialization-aware routing 的立场："
            "允许有信息量的不均衡，同时避免 collapse 和容量风险。"
        )
    )
    story.append(p("负载安全约束重点关注三类情况："))
    story.extend(
        numbered(
            [
                "dead expert：部分 experts 长期完全未被使用。",
                "persistent overload：少数 experts 长期处于过载状态。",
                "capacity overflow：过载导致 token 丢弃或路由质量下降。",
            ]
        )
    )
    story.append(
        p(
            "相应地，balance loss 应作为弱约束或安全项，而不是主目标；评估时也不应单独追求更高 entropy，"
            "而应同时观察专家分工结构、过载风险、capacity overflow 与 validation loss 的变化。"
        )
    )

    story.append(h1("5. 训练流程"))
    rows = [
        (
            "阶段一：普通 MoE warmup",
            "先训练不含 class bias 与 temporal smoothing 的普通 MoE，使 experts 在 token-level router 下自然形成初步分化。",
        ),
        (
            "阶段二：学习 latent class",
            "基于文档或片段表示学习 latent class。第一版可使用 token hidden states 的 mean pooling 作为 segment representation，"
            "class router 采用小型 MLP，class 数量可设为 4 或 8。",
        ),
        (
            "阶段三：逐步加入 class bias",
            "令 beta 从 0 逐步升至目标值（例如 0.5 或 1.0），以降低 loss spike 风险。",
        ),
        (
            "阶段四：加入 temporal smoothing",
            "最后引入时序稳定项，使相邻 token 或相邻片段的 class prior 不发生无意义跳变。第一版优先使用可微 smoothing，"
            "暂不引入复杂 RL 或 option-critic 机制。",
        ),
    ]
    story.append(key_value_table(rows, [5.2 * cm, 11.5 * cm]))


def add_experiments(story):
    story.append(h1("6. 最小实验设计"))
    story.append(
        p(
            "第一版实验目标不是追求 SOTA，而是验证该机制是否产生稳定、可解释、可复现的路由信号。建议采用中小规模模型进行机制验证。"
        )
    )
    story.append(h2("6.1 建议设置"))
    story.extend(
        [
            bullet("模型规模：50M-300M active parameters。"),
            bullet("experts：8 或 16；top-k 优先采用 top-2。"),
            bullet("latent class 数量：4 或 8。"),
            bullet("数据：混合语料，覆盖 code、math、wiki、web、story 等类型。"),
            bullet("训练量：1B-10B tokens，按实际资源调整。"),
        ]
    )
    story.append(h2("6.2 必须比较的模型"))
    story.extend(
        numbered(
            [
                "Vanilla MoE。",
                "MoE + global expert bias。",
                "MoE + random class bias。",
                "MoE + latent class bias。",
                "MoE + latent class bias + fallback。",
                "MoE + latent class bias + fallback + temporal smoothing。",
            ]
        )
    )
    story.append(
        p(
            "若资源允许，可进一步加入 hard document expert pool baseline 与 expert-level temporal persistence baseline。"
        )
    )

    story.append(h1("7. 评估指标"))
    rows = [
        ("质量指标", "validation loss；per-domain validation loss。"),
        ("路由行为", "expert switch rate；class prior switch rate；average class prior duration；unique experts per 32-token window。"),
        ("专家分工", "class-to-expert mutual information；class-expert affinity heatmap；per-class expert usage distribution。"),
        ("负载安全", "dead expert ratio；capacity overflow rate；长期过载 expert 数量；expert load variance。"),
    ]
    story.append(key_value_table(rows, [3.7 * cm, 13 * cm]))
    story.append(
        p(
            "其中 expert load variance 主要用于识别危险过载，不作为追求平均主义的直接目标。"
            "对该指标的解释需结合 specialization 与 overflow 情况共同判断。",
            "note",
        )
    )


def add_success_risks_contributions(story):
    story.append(h1("8. 成功标准"))
    story.extend(
        numbered(
            [
                "validation loss 不明显变差，或在部分 domain 上出现稳定改善。",
                "expert switch rate 明显下降。",
                "class prior 能够持续多个 token 或多个连续片段。",
                "class-expert affinity heatmap 呈现清晰结构。",
                "不存在严重 dead expert、持续过载或 capacity overflow。",
                "相较 random class bias 具有稳定优势。",
            ]
        )
    )

    story.append(h1("9. 主要风险与缓解策略"))
    rows = [
        (
            "风险一：退化为普通条件路由",
            "主方法应使用 latent class；人工 domain label 仅作为分析工具或 oracle baseline，避免将贡献限定为手工标签条件路由。",
        ),
        (
            "风险二：class bias 未学习到有效结构",
            "通过 class-expert mutual information、affinity heatmap 与 routing signature 分析确认结构；必要时尝试 K-means 初始化或 routing signature 初始化。",
        ),
        (
            "风险三：bias 过强导致质量下降",
            "使用较小 beta、beta warmup 与 global fallback，逐步提升 class prior 的影响。",
        ),
        (
            "风险四：temporal smoothing 降低响应速度",
            "仅平滑 class prior，不锁定具体 expert；允许在高置信度变化时快速切换。",
        ),
        (
            "风险五：balance loss 破坏 specialization",
            "将 balance loss 作为安全约束，主要防止 collapse 与 overflow，不强迫所有 experts 均匀使用。",
        ),
    ]
    story.append(key_value_table(rows, [5.0 * cm, 11.7 * cm]))

    story.append(h1("10. 预期贡献"))
    story.extend(
        numbered(
            [
                "Latent class-conditioned router prior：使 MoE router 能利用文档或片段级上下文，而不仅依赖当前 token。",
                "Temporal persistence over class prior：稳定上下文层面的 expert 偏好，而不是直接锁定 expert mask。",
                "Specialization-aware routing：不追求强制全局负载均衡，而是在允许有信息量不均衡的同时避免 collapse 与容量风险。",
            ]
        )
    )


def build_pdf():
    portrait = A4
    land = landscape(A4)
    margin_x = 18 * mm
    bottom_margin = 22 * mm
    top_margin = 18 * mm

    doc = BaseDocTemplate(
        str(OUTPUT_PATH),
        pagesize=portrait,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title="基于潜在数据类的持久化 MoE 路由研究计划",
        author="",
    )

    portrait_frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        portrait[0] - doc.leftMargin - doc.rightMargin,
        portrait[1] - doc.topMargin - doc.bottomMargin,
        id="portrait_frame",
    )
    landscape_frame = Frame(
        16 * mm,
        19 * mm,
        land[0] - 32 * mm,
        land[1] - 35 * mm,
        id="landscape_frame",
    )

    doc.addPageTemplates(
        [
            PageTemplate(id="Portrait", pagesize=portrait, frames=[portrait_frame], onPage=header_footer),
            PageTemplate(id="Landscape", pagesize=land, frames=[landscape_frame], onPage=header_footer),
        ]
    )

    story = []
    add_intro(story)
    add_figure_page(story)
    add_method(story)
    add_balance_training(story)
    add_experiments(story)
    add_success_risks_contributions(story)
    doc.build(story)


if __name__ == "__main__":
    build_pdf()
    print(OUTPUT_PATH)
