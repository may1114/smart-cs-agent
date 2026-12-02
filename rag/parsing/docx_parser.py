import json
import logging
import re
from collections import Counter
from pathlib import Path

from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from .cleaner import Cleaner
from .configurable_rule_extractor import ConfigurableRuleExtractor
from .file_parse import BaseFileParse
from .pseudo_table_extractor import PseudoTableExtractor
from .quality_checker import QualityChecker
from .vlm_parser import VLMParser

logger = logging.getLogger(__name__)


class DocxParser(BaseFileParse):
    _ENUM = {
        A.LEFT: "left",
        A.CENTER: "center",
        A.RIGHT: "right",
        A.JUSTIFY: "justify",
        A.DISTRIBUTE: "distribute",
    }

    # ---------- 工具：样式继承链 ----------
    def _style_chain(self, style):
        seen, out, cur = set(), [], style
        while cur is not None and cur.style_id not in seen:
            seen.add(cur.style_id)
            out.append(cur)
            cur = cur.base_style
        return out

    # ---------- 加粗判断（兼顾 cs_bold + 继承）----------
    def effective_bold(self, run, doc):
        rPr = run._r.find(qn("w:rPr"))
        if rPr is not None:
            for tag in ("w:b", "w:bCs"):
                el = rPr.find(qn(tag))
                if el is not None and el.get(qn("w:val")) not in ("0", "false"):
                    return True
        # 字符样式
        if rPr is not None:
            rs = rPr.find(qn("w:rStyle"))
            if rs is not None:
                try:
                    for s in self._style_chain(doc.styles[rs.get(qn("w:val"))]):
                        if s.font.bold is True or s.font.cs_bold is True:
                            return True
                except KeyError:
                    pass
        # 段落样式链
        p = run._r.getparent()
        while p is not None and p.tag != qn("w:p"):
            p = p.getparent()
        if p is not None:
            pPr = p.find(qn("w:pPr"))
            if pPr is not None:
                ps = pPr.find(qn("w:pStyle"))
                if ps is not None:
                    try:
                        for s in self._style_chain(doc.styles[ps.get(qn("w:val"))]):
                            if s.font.bold is True or s.font.cs_bold is True:
                                return True
                    except KeyError:
                        pass
        return False

    def para_is_bold(self, p, doc):
        """整段是否加粗：以第一个非空 run 为准（标题通常整段同格式）"""
        for r in p.runs:
            if r.text.strip():
                return self.effective_bold(r, doc)
        return False

    # ---------- 字号判断（继承回退）----------
    def effective_size_pt(self, run, doc):
        if run.font.size is not None:
            return run.font.size.pt
        p = run._r.getparent()
        while p is not None and p.tag != qn("w:p"):
            p = p.getparent()
        if p is not None:
            pPr = p.find(qn("w:pPr"))
            if pPr is not None:
                ps = pPr.find(qn("w:pStyle"))
                if ps is not None:
                    try:
                        for s in self._style_chain(doc.styles[ps.get(qn("w:val"))]):
                            if s.font.size is not None:
                                return s.font.size.pt
                    except KeyError:
                        pass
        n = doc.styles["Normal"].font.size
        return n.pt if n else None

    def para_size_pt(self, p, doc):
        for r in p.runs:
            if r.text.strip():
                return self.effective_size_pt(r, doc)
        return None

    # ---------- 缩进判断 ----------
    def indent_info(self, p):
        """返回 (first_line_pt, left_pt,first_line_chars)"""
        pPr = p._p.find(qn("w:pPr"))
        if pPr is None:
            return 0.0, 0.0, 0.0
        ind = pPr.find(qn("w:ind"))
        if ind is None:
            return 0.0, 0.0, 0.0
        fl = ind.get(qn("w:firstLine"))
        flc = ind.get(qn("w:firstLineChars"))
        left = ind.get(qn("w:left"))
        first_line_pt = int(fl) / 20 if fl else 0.0  # twips -> pt
        first_line_chars = int(flc) / 100 if flc else 0.0  # 百分之一字符
        left_pt = int(left) / 20 if left else 0.0
        return first_line_pt, left_pt, first_line_chars

    # ---------- 对齐判断（含样式继承）----------

    def effective_alignment(self, p, doc):
        if p.alignment is not None:
            return self._ENUM.get(p.alignment, "left")
        for s in self._style_chain(p.style):
            a = s.paragraph_format.alignment
            if a is not None:
                return self._ENUM.get(a, "left")
        return "left"

    def is_centered_by_alignment(self, p, doc):
        return self.effective_alignment(p, doc) == "center"

    CHARS_LIMIT = 10  # 字数阈值
    INDENT_CHARS_MIN = 4.0  # "空出一大段"的缩进下限（字符数）

    def size_to_level(self, size, body_size):
        """用字号定级别：比正文越大级别越高"""
        if size is None or body_size is None:
            return 3
        diff = size - body_size
        if diff >= 6:
            return 1  # 18pt vs 12pt
        if diff >= 4:
            return 2  # 16pt vs 12pt
        if diff >= 1:
            return 3  # 14pt vs 12pt
        return 4  # 和正文一样大 -> 不算标题

    def classify_heading(self, p, doc, body_size=None):
        """
        返回 (is_heading, level, reason)
        level: 1/2/3/0（0=正文）
        """
        text = p.text.strip()
        if not text:
            return False, 0, "空段落"

        n_chars = len(text)
        bold = self.para_is_bold(p, doc)
        size = self.para_size_pt(p, doc)
        fl_pt, left_pt, fl_chars = self.indent_info(p)
        centered = self.is_centered_by_alignment(p, doc)

        # 条件一：加粗 + 少于10字
        cond_bold = bold and n_chars < self.CHARS_LIMIT
        # 条件二：未加粗 + 少于10字 + 左边空出一大段（缩进大 或 真居中）
        cond_indent = (
            (not bold)
            and n_chars < self.CHARS_LIMIT
            and (fl_chars >= self.INDENT_CHARS_MIN or left_pt >= 40 or centered)
        )
        if not (cond_bold or cond_indent):
            return False, 0, "正文"

        # 由字号决定级别
        level = self.size_to_level(size, body_size)
        reason = "加粗短句" if cond_bold else "缩进/居中短句"
        return True, level, f"{reason}, size={size}, lvl={level}"

    def detect_body_size(self, doc):
        cnt = Counter()
        for p in doc.paragraphs:
            if len(p.text.strip()) >= 20:  # 长段落才可能是正文
                s = self.para_size_pt(p, doc)
                if s:
                    cnt[s] += 1
        return cnt.most_common(1)[0][0] if cnt else None

    def _is_pseudo_table(self, texts: list) -> bool:
        """伪表格嗅探器"""
        print(f"=======len(texts):{len(texts)}======")
        if len(texts) < 3:
            return False  # 连成不了表

        # 特征1：包含大量的价格/容量/剂量单位
        units_pattern = r"(ml|mg|kg|元|/次|片/盒|支)"
        unit_hits = sum(1 for t in texts if re.search(units_pattern, t))
        print(f"unit_hits:{unit_hits}")
        # 特征2：包含大量的分隔符（比如图2的冒号）
        colon_hits = sum(1 for t in texts if "：" in t or ":" in t)
        print(f"colon_hits:{colon_hits}")

        # 如果超过 60% 的段落都包含这些特征，判定为伪表格
        ratio_units = unit_hits / len(texts)
        ratio_colons = colon_hits / len(texts)
        print(f"ratio_units:{ratio_units}, ratio_colons:{ratio_colons}")

        if ratio_units > 0.55 or ratio_colons > 0.55:
            return True

        return False

    def _iter_block_items(self, parent):
        """
        按文档真实顺序，依次生成 Paragraph 或 Table 对象。
        """
        parent_elm = parent.element.body
        for child in parent_elm.iterchildren():
            if child.tag == qn("w:p"):
                yield Paragraph(child, parent)
            elif child.tag == qn("w:tbl"):
                yield Table(child, parent)

    def parse(self) -> str:
        doc = DocxDocument(self.file_path)
        hint_type = self._guess_hint_type(self.file_path)
        is_pseudo_table = False
        heads = []
        if hint_type == "product":
            texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            is_pseudo_table = self._is_pseudo_table(texts)
        print(f"======该文本是伪表格: {is_pseudo_table}======")
        body_size = self.detect_body_size(doc)
        print(f"正文字号基准: {body_size} pt\n")
        markdown_parts = []

        md_text = ""
        for block in self._iter_block_items(doc):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                logger.debug(f"段落文字：{text}, 段落样式：{block.style.name}")
                if not text:
                    continue
                # 识别标题层级
                if block.style.name:
                    style_name = block.style.name.lower()
                    if style_name.startswith("heading"):
                        # 提取层级数字，例如 'Heading 2' -> 2
                        try:
                            level = int(style_name.split(" ")[-1])
                        except ValueError:
                            level = 1
                        if level not in heads:
                            heads.append(level)
                        md_text = f"{'#' * level} {text}\n"
                        md_text = Cleaner.basic_clean(md_text)

                    elif style_name == "title":
                        if 1 not in heads:
                            heads.append(1)
                        md_text = Cleaner.basic_clean(f"# {text}\n")
                    else:
                        # 普通段落
                        is_h, level, _ = self.classify_heading(block, doc, body_size)
                        if level not in heads:
                            heads.append(level)
                        md_text = text
                        # print(f"is_h:{is_h}, level:{level},reason:{reason}")
                        if is_h:
                            md_text = f"{'#' * level} {md_text}\n"
                            # print(f"添加head标题，md_text:{md_text}")
                        if is_pseudo_table and PseudoTableExtractor.is_pseudo_table(
                            text
                        ):
                            last_text = markdown_parts.pop()
                            if last_text.startswith("#"):
                                # 是一段是标题，是表的分类,应该跟下面的表在一起
                                markdown_parts.append(
                                    f"**pseudo table start** {last_text}"
                                )
                            else:
                                #  上一段不是标题，则不需要跟表在一起。
                                md_text = f"**pseudo table start** \n{md_text}"

                        md_text = Cleaner.basic_clean(f"{md_text}\n")
                        # print(f"cleaner后的文本：{md_text}")
                # 质检
                check_result = QualityChecker.check_all(
                    md_text, hint_type=hint_type, expected_length=1
                )
                # print(f"质检后，is_passed:{check_result}")
                if check_result.get("is_passed", False):
                    markdown_parts.append(md_text)
                # else:
                #     md_text = self.vlm_parser.rebuild_structure(md_text)
                #     md_text = Cleaner.basic_clean(md_text)
                #     check_result = QualityChecker.check_all(
                #         md_text, hint_type=hint_type, expected_length=50
                #     )
                #     if check_result.get("is_passed", False):
                #         markdown_parts.append(md_text)
                #     else:
                #         print(f"[质检失败] {md_text}, 源文：{text}")
            elif isinstance(block, Table):
                # 表格转换
                print("====表格转换====")
                md_table = self._table_to_markdown(block)
                print(f"表格转换后的文本：{md_table}")
                md_text = Cleaner.basic_clean(f"\n{md_table}\n")
                print(f"clean后的文本：{md_text}")
                check_result = QualityChecker.check_all(md_text, hint_type=hint_type)
                print(f"质检：{check_result}")
                if check_result.get("is_passed", False):
                    markdown_parts.append(md_text)
                # else:
                # md_text = self.vlm_parser.rebuild_structure(md_text)
                # md_text = Cleaner.basic_clean(md_text)
                # check_result = QualityChecker.check_all(
                #     md_text, hint_type=hint_type, expected_length=50
                # )
                # if check_result.get("is_passed", False):
                #     markdown_parts.append(md_text)
                # else:
                #     print(f"[质检失败] {md_text}, 源文：{text}")
        print(f"====最终有:{len(markdown_parts)}个段落")
        total_str = "\n".join(markdown_parts)
        if is_pseudo_table:
            config_rule = ConfigurableRuleExtractor()
            items: list[dict] = []
            parts = total_str.split("**pseudo table start**")
            print(f"{parts[2]}")
            parts_len = len(parts)
            if parts_len > 1:
                md_parts = [
                    line.strip() for line in parts[0].split("\n") if line.strip()
                ]
                items = config_rule.extract(md_parts)
                pseudo_extractor = PseudoTableExtractor()
                pseudo_tables: list[dict] = []
                for i in range(1, parts_len):
                    pseudo_tables += pseudo_extractor.extract(parts[i])
                items += pseudo_tables
            else:
                items = config_rule.extract(markdown_parts)

            print(f"items:len:{len(items)}, table: {len(pseudo_tables)}")
            return "\n".join([json.dumps(item, ensure_ascii=False) for item in items])
        return total_str

    def _table_to_markdown(self, table: Table) -> str:
        """
        将 Word 表格转换为 Markdown 管道表格。
        """
        md_lines = []
        for row_idx, row in enumerate(table.rows):
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            # 构建行文本
            row_text = "| " + " | ".join(cells) + " |"
            md_lines.append(row_text)

            # 如果是第一行，添加 Markdown 表头分隔符
            if row_idx == 0:
                separator = "| " + " | ".join(["---"] * len(cells)) + " |"
                md_lines.append(separator)

        return "\n".join(md_lines)


# ===================== 使用示例 =====================
KNOWLEDGE_BASE_DIR = Path(__file__).parent.parent / "knowledge_base"
if __name__ == "__main__":
    vlm_parser = VLMParser()
    docx_parser = DocxParser(
        f"{KNOWLEDGE_BASE_DIR}/宠物-药品篇.docx", vlm_parser=vlm_parser
    )
    text = docx_parser.parse()

    Path(f"{KNOWLEDGE_BASE_DIR}/宠物-药品篇5-cx.txt").write_text(text, encoding="utf-8")
