import re


class QualityChecker:
    """
    文档解析质量检查工具类。
    所有方法均为静态方法，直接通过 QualityChecker.xxx() 调用。
    """

    @staticmethod
    def check_text_completeness(
        text: str, expected_length: int | None = None
    ) -> tuple[bool, float, str]:
        """
        1. 文本完整度：提取文本长度与页面预估字数的比值
        :param text: 提取出的文本
        :param expected_length: 预估字数
        :return: (是否合格, 完整度得分, 错误信息)
        """
        if not text or not text.strip():
            return False, 0.0, "文本为空"

        # 如果没有提供预期长度，默认放行（因为没有参照物）
        if expected_length is None:
            return True, 1.0, ""

        actual_length = len(text.strip())
        completeness_ratio = actual_length / max(expected_length, 1)

        if completeness_ratio < 0.7:
            return (
                False,
                completeness_ratio,
                f"文本完整度过低: {completeness_ratio:.1%} < 70%",
            )
        return True, completeness_ratio, ""

    @staticmethod
    def check_garbled_rate(text: str) -> tuple[bool, float, str]:
        """
        2. 乱码率：乱码、特殊字符占比（替换字符、不可见字符）
        :return: (是否合格, 乱码率, 错误信息)
        """
        if not text:
            return False, 1.0, "文本为空"

        # 统计常见的乱码字符：Unicode替换字符、各种不可见控制字符
        garbage_chars = len(re.findall(r"[\ufffd\x00-\x08\x0b-\x0c\x0e-\x1f]", text))
        # 有些OCR错误会产出大量孤立的问号
        garbage_chars += len(re.findall(r"\?{3,}", text))

        garbled_rate = garbage_chars / len(text)
        if garbled_rate > 0.05:
            return False, garbled_rate, f"乱码率过高: {garbled_rate:.1%} > 5%"
        return True, garbled_rate, ""

    @staticmethod
    def check_heading_hierarchy(
        text: str, min_levels: int = 2
    ) -> tuple[bool, int, str]:
        """
        3. 标题层级识别率：是否能识别出至少 min_levels 级标题结构
        针对 Markdown 格式进行检查（如 # 和 ##）
        :return: (是否合格, 识别出的最高层级数, 错误信息)
        """
        # 查找所有 Markdown 标题
        headings = re.findall(r"^(#{1,6})\s+", text, re.MULTILINE)
        if not headings:
            return False, 0, "未识别到任何标题层级"

        max_level = max(len(h) for h in headings)
        if max_level < min_levels:
            return (
                False,
                max_level,
                f"标题层级单一，最高仅 {max_level} 级（要求至少 {min_levels} 级）",
            )
        return True, max_level, ""

    @staticmethod
    def check_table_accuracy(text: str) -> tuple[bool, str]:
        """
        4. 表格准确率：无大量空单元格 / 合并错误
        通过对 Markdown 表格的简单特征进行校验
        :return: (是否合格, 错误信息)
        """
        # 提取所有 Markdown 表格行
        table_rows = re.findall(r"^\|.*\|$", text, re.MULTILINE)
        if not table_rows:
            return True, ""  # 没有表格，默认不扣分

        empty_cell_count = 0
        total_cell_count = 0

        for row in table_rows:
            # 跳过表头分隔行 |---|---|
            if re.match(r"^\|[\s:-]+\|$", row):
                continue
            cells = row.split("|")[1:-1]  # 去掉首尾的空字符串
            total_cell_count += len(cells)
            # 统计空单元格或纯空格的单元格
            empty_cell_count += sum(1 for c in cells if not c.strip())

        # 如果空单元格比例超过 40%，说明表格大概率解析错位了
        if total_cell_count > 0 and (empty_cell_count / total_cell_count) > 0.4:
            return (
                False,
                f"表格疑似错位，空单元格占比过高 ({empty_cell_count}/{total_cell_count})",
            )

        return True, ""

    @staticmethod
    def check_reading_order(text: str) -> tuple[bool, str]:
        """
        5. 阅读顺序合理性：多栏文档是否按正确阅读顺序拼接
        难点：纯代码很难 100% 判定。这里采用启发式规则：
        检测“硬断裂”。比如：上一句以逗号结束，下一句直接新起一行。
        或者，检测段落中是否突然插入了不相干的短句（这在多栏错乱时常见）。
        """
        # 检查一种常见的错乱：一句话被从中间硬生生切断成两行
        # 规则：上一行没有句号/问号/感叹号，下一行开头是汉字
        bad_breaks = re.findall(r"[，、]\n[\u4e00-\u9fa5]", text)
        if len(bad_breaks) > 3:  # 允许偶尔出现，超过 3 次认为排版极度错乱
            return False, "检测到多处异常硬断裂（疑似多栏排版错乱）"

        # 检测孤立的超短行（比如多栏排版中，侧边栏的文字被单独抽出来）
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        short_lines = sum(1 for line in lines if 0 < len(line) < 5)
        if len(lines) > 0 and (short_lines / len(lines)) > 0.3:
            return False, "文本中存在大量孤立短行，疑似多栏结构被打散"

        return True, ""

    @staticmethod
    def check_all(
        text: str, hint_type: str = "unknown", expected_length: int | None = None
    ) -> dict:
        """
        检查所有质量指标
        """

        _is_pass, _, desc = QualityChecker.check_text_completeness(
            text, expected_length
        )
        if not _is_pass:
            return {"is_passed": False, "failed_reasons": [desc]}
        _is_pass, _, desc = QualityChecker.check_garbled_rate(text)
        if not _is_pass:
            return {"is_passed": False, "failed_reasons": [desc]}
        _is_pass, desc = QualityChecker.check_table_accuracy(text)
        if not _is_pass:
            return {"is_passed": False, "failed_reasons": [desc]}
        _is_pass, desc = QualityChecker.check_reading_order(text)
        if not _is_pass:
            return {"is_passed": False, "failed_reasons": [desc]}
        _is_pass, _, desc = QualityChecker.check_heading_hierarchy(text)
        if hint_type in ["sop", "policy", "manual"] and not _is_pass:
            return {"is_passed": False, "failed_reasons": [desc]}
        return {"is_passed": True, "failed_reasons": []}
