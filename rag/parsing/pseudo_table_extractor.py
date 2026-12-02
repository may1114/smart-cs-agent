import re


class PseudoTableExtractor:
    """
    空格对齐伪表格抽取器
    适用场景：纯文本空格对齐的表格，第一行为表头，支持合并单元格、√标记
    """

    def __init__(self):
        # 布尔值标记符号，可扩展
        self.boolean_marks = {"√", "✓", "是", "Y", "y"}
        # 表头字段名标准化映射（可选，把表头别名统一成标准字段名）
        self.field_mapping = {"价格一": "价格", "重量": "规格重量", "品种": "品牌"}

    def extract(self, text: str, category: str = "") -> list[dict]:
        """
        抽取伪表格结构化数据
        :param text: 完整表格文本（含表头行）
        :param category: 所属分类
        :return: 结构化结果列表
        """
        lines = [line.rstrip() for line in text.split("\n") if line.strip()]
        if len(lines) < 2:
            return []

        # 1. 提取表头行，计算每列的起始位置
        header_line = lines[0]
        col_positions = self._get_column_positions(header_line)
        headers = self._split_row_by_positions(header_line, col_positions)
        # 字段名标准化
        standard_headers = [
            self.field_mapping.get(h.strip(), h.strip()) for h in headers
        ]

        results = []
        last_brand = ""  # 记录上一行的品牌，用于合并单元格继承

        # 2. 遍历数据行
        for line in lines[1:]:
            # 按列坐标切分单元格
            cells = self._split_row_by_positions(line, col_positions)
            if len(cells) != len(standard_headers):
                # 列数不匹配时补空对齐
                cells += [""] * (len(standard_headers) - len(cells))

            # 3. 组装行数据
            row = dict(zip(standard_headers, cells))
            # 去除每个单元格的多余空格
            row = {k: v.strip() for k, v in row.items()}

            # 4. 处理合并单元格：品牌列为空则继承上一行
            brand_key = "品牌" if "品牌" in row else standard_headers[0]
            if not row[brand_key] and last_brand:
                row[brand_key] = last_brand
            elif row[brand_key]:
                last_brand = row[brand_key]

            # 5. 处理布尔字段：成犬/幼犬的√转换
            row["适用成犬"] = row.get("成犬", "") in self.boolean_marks
            row["适用幼犬"] = row.get("幼犬", "") in self.boolean_marks
            # 保留原始标记，方便溯源
            row["成犬原始标记"] = row.get("成犬", "")
            row["幼犬原始标记"] = row.get("幼犬", "")

            # 补充分类
            row["category"] = category
            row["extract_mode"] = "rule_pseudo_table"
            row["confidence"] = 0.9

            results.append(row)

        return results

    @staticmethod
    def _get_column_positions(header_line: str) -> list[int]:
        """
        计算表头中每个字段的起始字符位置，作为列分割基准
        核心：匹配每个非空格连续片段的起始索引
        """
        positions = []
        # 匹配每个连续的非空单词，记录起始位置
        for match in re.finditer(r"\S+", header_line):
            positions.append(match.start())
        return positions

    @staticmethod
    def _split_row_by_positions(line: str, col_positions: list[int]) -> list[str]:
        """
        按列起始位置切分一行文本，得到每个单元格的内容
        """
        cells = []
        for i, start in enumerate(col_positions):
            # 结束位置是下一列的起始，最后一列到行尾
            end = col_positions[i + 1] if i + 1 < len(col_positions) else len(line)
            cell = line[start:end].strip()
            cells.append(cell)
        return cells

    @staticmethod
    def is_pseudo_table(text: str) -> bool:
        """自动判断是不是空格对齐的伪表格"""

        header = text
        # 特征1：表头包含典型表格字段
        table_keywords = {
            "品种",
            "规格",
            "价格",
            "重量",
            "成犬",
            "幼犬",
            "名称",
            "厂家",
        }
        header_words = set(re.findall(r"\S+", header))

        if len(header_words & table_keywords) < 2:
            return False
        return True
        # 特征2：至少有一行包含√标记
        # has_check = any("√" in line for line in lines)

        # 特征3：每行的列数相对稳定
        # col_counts = [len(re.findall(r"\S+", line)) for line in lines]
        # avg_cols = sum(col_counts) / len(col_counts)
        # stable = all(abs(c - avg_cols) <= 2 for c in col_counts)

        # return stable
