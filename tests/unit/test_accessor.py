import pytest

"""
测试PDF的复杂度
"""
from pathlib import Path

from rag.parsing.assessor import assess_document

KB_DIR = Path(__file__).parent.parent.parent / "rag" / "knowledge_base"


@pytest.mark.integration
@pytest.mark.skipif(not list(KB_DIR.glob("*.pdf")), reason="知识库中无 PDF 文件")
class TestAccessor:
    """用真实松下空调文档测试研判器"""

    def test_研判返回合法结构(self):
        """研判结果必须包含 complexity 和 reason 字段"""
        pdf = next(KB_DIR.glob("*.pdf"))
        result = assess_document(pdf)

        assert result["complexity"] in ("simple", "hard")
        assert isinstance(result["reason"], str)
        assert "features" in result
        assert "text_coverage" in result["features"]

    def test_研判耗时在可接受范围(self):
        """研判应该快，单文档应在 5 秒内完成"""
        import time

        pdf = next(KB_DIR.glob("*.pdf"))

        start = time.time()
        assess_document(pdf)
        elapsed = time.time() - start

        assert elapsed < 5.0, f"研判耗时 {elapsed:.2f}s，超过 5s 阈值"
