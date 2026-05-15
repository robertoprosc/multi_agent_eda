from __future__ import annotations

import json


def build_coder_prompt(system_role: str, schema_info: dict) -> str:
    schema_as_json = json.dumps(schema_info, indent=2)
    return f"""
{system_role}

You are acting as the Coder Agent.
Here is the dataset metadata:
{schema_as_json}

Return ONLY executable Python code.
Rules:
1. Define a function named run_eda(df, output_dir).
2. Use pandas, matplotlib, seaborn, and numpy only.
3. Inside run_eda:
   - Generate summary statistics and save to output_dir / "summary_statistics.csv"
   - Plot distributions for numerical columns (save each figure)
   - Plot a correlation heatmap
   - Plot missing values visually
4. Ensure all figures are saved and then closed.
5. Do not read files, write outside output_dir, or use network/system commands.
""".strip()


def build_analyst_prompt(system_role: str, summary_text: str, quality_notes: str) -> str:
    return f"""
{system_role}

You are acting as the Analyst Agent.
You are given a statistical summary and deterministic data-quality notes.

Summary statistics:
{summary_text}

Data quality notes:
{quality_notes}

Provide concise sections:
1. Key patterns
2. Potential data quality issues
3. Interesting correlations
4. Recommendations for modeling
""".strip()
