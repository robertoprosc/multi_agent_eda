from pathlib import Path

import pytest

pytest.importorskip("yaml")

from agentic_eda.config import AppConfig
from agentic_eda.providers import BaseProvider

pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")
pytest.importorskip("pandas")

from agentic_eda.pipeline import run_agentic_eda


class FakeProvider(BaseProvider):
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return """
def run_eda(df, output_dir):
    summary = df.describe(include="all")
    summary.to_csv(output_dir / "summary_statistics.csv")
"""
        return "## Key patterns\nTest insight."


def test_pipeline_with_fake_provider(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    output_dir = tmp_path / "out"
    cfg = AppConfig()
    cfg.guardrails.allowed_import_roots = ["pandas", "numpy", "matplotlib", "seaborn"]
    cfg.guardrails.blocked_call_tokens = ["open", "eval", "exec"]
    cfg.guardrails.blocked_module_tokens = ["os", "subprocess", "pathlib"]
    result = run_agentic_eda(
        dataset_path=csv_path,
        output_dir=output_dir,
        config=cfg,
        provider=FakeProvider(),
    )

    assert Path(result["generated_code_path"]).exists()
    assert Path(result["insights_path"]).exists()
    assert (output_dir / "summary_statistics.csv").exists()
