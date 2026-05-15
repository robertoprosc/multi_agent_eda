from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .config import GuardrailConfig


class GuardrailViolation(ValueError):
    pass


@dataclass
class CodeValidationResult:
    normalized_code: str
    warnings: list[str]


def extract_code_block(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[0].strip()
    return text.strip()


def validate_prompt_size(prompt: str, max_chars: int) -> None:
    if len(prompt) > max_chars:
        raise GuardrailViolation(
            f"Prompt too large ({len(prompt)} chars). Max allowed: {max_chars}."
        )


def _attribute_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_attribute_name(node.value)}.{node.attr}"
    return ""


def validate_generated_code(raw_code: str, cfg: GuardrailConfig) -> CodeValidationResult:
    code = extract_code_block(raw_code)
    if not code:
        raise GuardrailViolation("LLM returned empty code.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise GuardrailViolation(f"Generated code is not valid Python: {exc}") from exc

    has_entrypoint = False
    warnings: list[str] = []

    blocked_calls = {token.lower() for token in cfg.blocked_call_tokens}
    blocked_modules = {token.lower() for token in cfg.blocked_module_tokens}
    allowed_import_roots = {token.lower() for token in cfg.allowed_import_roots}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_eda":
            has_entrypoint = True

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in blocked_modules:
                    raise GuardrailViolation(f"Blocked import: {alias.name}")
                if allowed_import_roots and root not in allowed_import_roots:
                    warnings.append(f"Unexpected import root: {alias.name}")

        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0].lower()
            if module in blocked_modules:
                raise GuardrailViolation(f"Blocked from-import: {node.module}")
            if allowed_import_roots and module and module not in allowed_import_roots:
                warnings.append(f"Unexpected from-import root: {node.module}")

        if isinstance(node, ast.Call):
            called_name = _attribute_name(node.func).lower()
            for token in blocked_calls:
                if token and token in called_name:
                    raise GuardrailViolation(f"Blocked function token in call: {called_name}")

        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise GuardrailViolation("Dunder attribute access is blocked in generated code.")

    if not has_entrypoint:
        raise GuardrailViolation("Generated code must define run_eda(df, output_dir).")

    return CodeValidationResult(normalized_code=code, warnings=warnings)
