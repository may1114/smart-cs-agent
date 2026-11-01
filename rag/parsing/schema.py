"""
文档解析的标准化输出 Schema。
无论走快车道还是慢车道，最终都输出这个格式，下游无需感知差异。
"""

from dataclasses import asdict, dataclass, field


@dataclass
class ParsedBlock:
    """解析后的单个内容块。"""

    block_type: str  # text | table | formula | image | title
    content: str  # 文本内容（表格为 HTML，公式为 LaTeX）
    page_num: int  # 所在页码（从 1 开始）
    bbox: list[float] | None = None  # 边界框 [x0, y0, x1, y1]
    confidence: float = 1.0  # 解析置信度
    source: str = ""  # 来源：pymupdf | paddleocr | vlm


@dataclass
class ParseResult:
    """
    文档解析的统一输出。
    这是快车道和慢车道的共同契约。
    """

    # 核心内容：按阅读顺序排列的内容块
    blocks: list[ParsedBlock] = field(default_factory=list)

    # 文档级元数据
    total_pages: int = 0
    file_name: str = ""
    file_path: str = ""

    # 路由决策信息（用于审计和调试）
    complexity: str = "simple"  # simple | hard
    route_reason: str = ""  # 为什么做出这个路由决策
    channel: str = "digital"  # digital | scanned | mixed

    # 特征指标（用于监控和调参）
    text_layer_coverage: float = 0.0  # 数字文本层覆盖率
    table_density: float = 0.0  # 表格密度
    image_ratio: float = 0.0  # 图像占比

    # 状态
    parse_time_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_markdown(self) -> str:
        """
        转换为 Markdown 文本，供下游 chunking 和索引使用。
        表格保留 HTML 格式，公式保留 LaTeX 格式。
        """
        lines = []
        for block in self.blocks:
            if block.block_type == "title":
                lines.append(f"## {block.content}")
            elif block.block_type == "table":
                # 表格已经是 HTML，直接嵌入
                lines.append(block.content)
            elif block.block_type == "formula":
                # 公式包裹在 $$ 中
                lines.append(f"$$\n{block.content}\n$$")
            elif block.block_type == "image":
                # 图片保留占位和描述
                lines.append(f"[图片: {block.content}]")
            else:
                lines.append(block.content)
            lines.append("")  # 块之间空行
        return "\n".join(lines)
