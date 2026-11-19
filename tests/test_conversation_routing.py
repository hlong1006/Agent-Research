import pytest

from services.conversation_routing import context_decision


@pytest.mark.parametrize("query,reuse",[
    ("cho tôi tổng quát lý thuyết về transformer và các paper ứng dụng transformer",False),
    ("multi-agent là gì?",False),
    ("vậy multi-agent thì sao?",False),
    ("tổng quan lý thuyết về multi-agent",False),
    ("Giải thích kỹ hơn về multi-agent",False),
    ("cho tôi các paper multi-agent",False),
    ("So sánh các bài trên",True),
    ("Giải thích phương pháp của bài thứ hai",True),
    ("Giải thích kỹ hơn",True),
    ("Explain the reported method",True),
    ("Compare these papers",True),
])
def test_context_requires_reference_and_new_subject_is_not_silently_reused(query,reuse):
    result=context_decision(query,"transformer và ứng dụng",["Vision Transformer","Transformer Compression"])
    assert result.reuse is reuse
