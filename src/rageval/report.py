from __future__ import annotations

from pathlib import Path

from jinja2 import Template

from .models import EvalSummary

REPORT_TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>rageval report</title>
  <style>
    body { font-family: Inter, Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2933; }
    .metrics { display: grid; grid-template-columns: repeat(3, minmax(160px, 1fr)); gap: 12px; }
    .metric { border: 1px solid #d9e2ec; border-radius: 8px; padding: 16px; background: #f8fafc; }
    .metric strong { display: block; font-size: 28px; margin-top: 8px; }
    table { border-collapse: collapse; margin-top: 24px; width: 100%; }
    th, td { border-bottom: 1px solid #d9e2ec; padding: 10px; text-align: left; vertical-align: top; }
    th { background: #eef2f7; }
    code { background: #eef2f7; border-radius: 4px; padding: 2px 4px; }
  </style>
</head>
<body>
  <h1>rageval report</h1>
  <section class="metrics">
    <div class="metric">Faithfulness<strong>{{ "%.2f"|format(summary.faithfulness) }}</strong></div>
    <div class="metric">Answer relevancy<strong>{{ "%.2f"|format(summary.relevancy) }}</strong></div>
    <div class="metric">MRR@{{ top_k }}<strong>{{ "%.2f"|format(summary.mrr_at_k) }}</strong></div>
  </section>
  <table>
    <thead>
      <tr><th>Question</th><th>Answer</th><th>Sources</th><th>Scores</th></tr>
    </thead>
    <tbody>
    {% for row in summary.rows %}
      <tr>
        <td>{{ row.question }}</td>
        <td>{{ row.answer }}</td>
        <td>{% for source in row.top_sources[:3] %}<code>{{ source }}</code> {% endfor %}</td>
        <td>F {{ "%.2f"|format(row.faithfulness) }} / R {{ "%.2f"|format(row.relevancy) }} / RR {{ "%.2f"|format(row.reciprocal_rank) }}</td>
      </tr>
    {% endfor %}
    </tbody>
  </table>
</body>
</html>"""
)


def write_report(summary: EvalSummary, output: Path, top_k: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(REPORT_TEMPLATE.render(summary=summary, top_k=top_k), encoding="utf-8")
    return output
