import pytest

pytest.importorskip("yaml")

from agentic_eda.config import GuardrailConfig
from agentic_eda.guardrails import GuardrailViolation, extract_code_block, validate_generated_code


def test_extract_code_block_from_markdown() -> None:
    text = "```python\nprint('ok')\n```"
    assert extract_code_block(text) == "print('ok')"


def test_rejects_blocked_import() -> None:
    cfg = GuardrailConfig(
        blocked_call_tokens=["open"],
        blocked_module_tokens=["os"],
        allowed_import_roots=["pandas"],
    )
    code = """
import os

def run_eda(df, output_dir):
    return None
"""
    try:
        validate_generated_code(code, cfg)
        assert False, "Expected GuardrailViolation"
    except GuardrailViolation as exc:
        assert "Blocked import" in str(exc)
