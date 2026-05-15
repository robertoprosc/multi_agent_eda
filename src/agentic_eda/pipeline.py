from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import AppConfig
from .guardrails import GuardrailViolation, validate_generated_code, validate_prompt_size
from .prompts import build_analyst_prompt, build_coder_prompt
from .providers import BaseProvider, create_provider

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
}


class PipelineError(RuntimeError):
    pass


def _build_schema_info(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(value) for col, value in df.isnull().sum().items()},
    }


def _build_quality_notes(df: pd.DataFrame) -> str:
    missing = df.isnull().mean().sort_values(ascending=False)
    duplicates = int(df.duplicated().sum())
    numeric = df.select_dtypes(include=[np.number])

    lines = [
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Duplicate rows: {duplicates}",
        "Top missing ratio columns:",
    ]
    top_missing = missing.head(10)
    if top_missing.empty:
        lines.append("- None")
    else:
        for col, ratio in top_missing.items():
            lines.append(f"- {col}: {ratio:.2%}")

    if not numeric.empty and numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        if not upper.empty:
            strongest = upper.abs().sort_values(ascending=False).head(5)
            lines.append("Strongest absolute correlations:")
            for (left, right), value in strongest.items():
                lines.append(f"- {left} vs {right}: {value:.3f}")
    return "\n".join(lines)


def _execute_generated_code(
    code: str, df: pd.DataFrame, output_dir: Path, timeout_seconds: int
) -> None:
    namespace: dict[str, Any] = {}
    globals_map = {
        "__builtins__": SAFE_BUILTINS,
        "pd": pd,
        "np": np,
        "plt": plt,
        "sns": sns,
    }

    exec(code, globals_map, namespace)
    run_fn = namespace.get("run_eda") or globals_map.get("run_eda")
    if not callable(run_fn):
        raise PipelineError("Generated code did not expose callable run_eda(df, output_dir).")

    def runner() -> None:
        run_fn(df.copy(deep=True), output_dir)
        plt.close("all")

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(runner)
        try:
            future.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            future.cancel()
            raise PipelineError(
                f"Generated EDA code timed out after {timeout_seconds} seconds."
            ) from exc


def _run_fallback_eda(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = df.describe(include="all")
    summary.to_csv(output_dir / "summary_statistics.csv")

    numeric = df.select_dtypes(include=[np.number])
    if not numeric.empty:
        for col in numeric.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution: {col}")
            fig.tight_layout()
            fig.savefig(output_dir / f"distribution_{col}.png", dpi=150)
            plt.close(fig)

        if numeric.shape[1] > 1:
            corr = numeric.corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
            ax.set_title("Correlation Heatmap")
            fig.tight_layout()
            fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, ax=ax)
    ax.set_title("Missing Values Overview")
    fig.tight_layout()
    fig.savefig(output_dir / "missing_values_heatmap.png", dpi=150)
    plt.close(fig)


def run_agentic_eda(
    dataset_path: str | Path,
    output_dir: str | Path,
    config: AppConfig,
    provider: BaseProvider | None = None,
) -> dict[str, Any]:
    dataset = Path(dataset_path)
    if not dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    if dataset.suffix.lower() != ".csv":
        raise PipelineError("Only CSV datasets are supported.")

    df = pd.read_csv(dataset)
    if df.empty:
        raise PipelineError("Dataset is empty.")
    if df.shape[0] > config.guardrails.max_rows:
        raise PipelineError(f"Dataset has too many rows: {df.shape[0]}")
    if df.shape[1] > config.guardrails.max_columns:
        raise PipelineError(f"Dataset has too many columns: {df.shape[1]}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    schema_info = _build_schema_info(df)
    (out / "schema_info.json").write_text(
        json.dumps(schema_info, indent=2), encoding="utf-8"
    )

    llm = provider or create_provider(config.provider)

    coder_prompt = build_coder_prompt(config.prompts.coder_system_role, schema_info)
    validate_prompt_size(coder_prompt, config.guardrails.max_prompt_chars)
    code_path = out / "generated_eda.py"
    validation_warnings: list[str] = []

    used_fallback = False
    execution_error = None
    try:
        raw_code = llm.invoke(coder_prompt)
        validation = validate_generated_code(raw_code, config.guardrails)
        validation_warnings = validation.warnings
        code_path.write_text(validation.normalized_code, encoding="utf-8")
        _execute_generated_code(
            validation.normalized_code,
            df=df,
            output_dir=out,
            timeout_seconds=config.guardrails.execution_timeout_seconds,
        )
    except (GuardrailViolation, PipelineError, Exception) as exc:
        execution_error = str(exc)
        if not config.guardrails.allow_fallback_on_failure:
            raise
        code_path.write_text("# Fallback used because generated code failed guardrails or execution.\n", encoding="utf-8")
        _run_fallback_eda(df, out)
        used_fallback = True

    summary_text = df.describe(include="all").to_string()
    quality_notes = _build_quality_notes(df)

    analyst_prompt = build_analyst_prompt(
        config.prompts.analyst_system_role,
        summary_text=summary_text,
        quality_notes=quality_notes,
    )
    validate_prompt_size(analyst_prompt, config.guardrails.max_prompt_chars)

    insights_text: str
    try:
        insights_text = llm.invoke(analyst_prompt).strip()
    except Exception as exc:
        insights_text = (
            "Analyst agent failed. Fallback deterministic notes:\n\n" + quality_notes
        )
        execution_error = execution_error or f"Analyst provider error: {exc}"

    if not insights_text:
        insights_text = "No insights returned by Analyst agent."

    insights_path = out / "insights.md"
    insights_path.write_text(insights_text, encoding="utf-8")

    generated_files = [p for p in out.rglob("*") if p.is_file()]
    if len(generated_files) > config.guardrails.max_output_files:
        raise PipelineError(
            f"Too many generated files ({len(generated_files)}), max is {config.guardrails.max_output_files}."
        )

    result = {
        "dataset_path": str(dataset.resolve()),
        "output_dir": str(out.resolve()),
        "schema_path": str((out / "schema_info.json").resolve()),
        "generated_code_path": str(code_path.resolve()),
        "insights_path": str(insights_path.resolve()),
        "used_fallback": used_fallback,
        "execution_error": execution_error,
        "validation_warnings": validation_warnings,
        "generated_file_count": len(generated_files),
    }
    (out / "run_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
