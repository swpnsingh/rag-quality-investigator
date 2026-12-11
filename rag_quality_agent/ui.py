"""Small local web UI for asking questions and browsing saved benchmarks."""

from __future__ import annotations

import html
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agent import run_agent
from .config import Settings
from .models import OpenAIModel
from .retriever import PaperRetriever
from .tracing import build_tracer


def _e(value) -> str:
    return html.escape(str(value or ""), quote=True)


def _page(content: str, active: str) -> bytes:
    query_class = "active" if active == "ask" else ""
    benchmark_class = "active" if active == "benchmarks" else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Quality Investigator</title><style>
:root{{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#17231f;background:#f4f6f3}}
*{{box-sizing:border-box}}body{{margin:0}}header{{background:#fff;border-bottom:1px solid #dce4dd;padding:20px max(24px,calc((100vw - 1040px)/2))}}
h1{{font-size:20px;margin:0 0 14px}}nav{{display:flex;gap:8px}}nav a{{padding:9px 13px;border-radius:8px;text-decoration:none;color:#50625a;font-size:14px}}
nav a.active{{background:#e9f2ec;color:#155c3e;font-weight:650}}main{{max-width:1040px;margin:36px auto;padding:0 24px}}h2{{font-size:26px;margin:0 0 8px}}
.muted{{color:#65746c;font-size:14px;line-height:1.5}}.card{{background:#fff;border:1px solid #dce4dd;border-radius:14px;padding:22px;margin:18px 0;box-shadow:0 4px 16px #23352b08}}
textarea{{width:100%;min-height:110px;border:1px solid #cbd6ce;border-radius:9px;padding:13px;font:inherit;resize:vertical}}button,.button{{border:0;border-radius:8px;padding:11px 16px;background:#176b49;color:#fff;font:inherit;font-weight:650;cursor:pointer;text-decoration:none;display:inline-block}}
button:disabled{{opacity:.55}}.status{{display:inline-flex;border-radius:999px;padding:6px 11px;font-size:13px;font-weight:700}}.answered{{background:#e4f4e9;color:#176b3b}}.escalated{{background:#fff0d8;color:#855300}}
.source{{border-left:3px solid #8eb59b;padding:12px 16px;margin:12px 0;background:#f7faf7;border-radius:0 8px 8px 0}}.source h3{{font-size:16px;margin:0 0 7px}}.passage{{white-space:pre-wrap;line-height:1.55;color:#35453d;font-size:14px}}
.trace{{font-size:14px}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:11px 9px;border-bottom:1px solid #e5ebe6;vertical-align:top}}th{{color:#596a60;font-weight:650}}td.num{{font-variant-numeric:tabular-nums}}.delta{{font-weight:650}}.error{{color:#9f2d21;background:#fff0ed;padding:12px;border-radius:8px}}
details{{margin-top:16px}}summary{{cursor:pointer;font-weight:650}}.runlink{{color:#176b49}}@media(max-width:650px){{main{{margin:24px auto}}.card{{padding:16px;overflow:auto}}table{{min-width:560px}}}}
</style></head><body><header><h1>RAG Quality Investigator</h1><nav><a class="{query_class}" href="/">Ask</a><a class="{benchmark_class}" href="/benchmarks">Benchmarks</a></nav></header><main>{content}</main></body></html>""".encode()


def _ask_view(result: dict | None = None, error: str = "") -> bytes:
    body = '<h2>Ask a research question</h2><p class="muted">Search the approved papers and get an answer with its supporting passages, or an explanation of what the papers cannot establish.</p>'
    if error:
        body += f'<p class="error">{_e(error)}</p>'
    body += '''<section class="card"><form method="post" action="/ask"><label for="question"><strong>Your question</strong></label><p><textarea id="question" name="question" required placeholder="Could a relevant passage’s position in the prompt affect the answer?"></textarea></p><button type="submit">Ask</button></form></section>'''
    if result:
        outcome = result.get("outcome", "escalated")
        status = "Answered" if outcome == "answered" else "Escalated"
        cls = "answered" if outcome == "answered" else "escalated"
        body += f'<section class="card"><span class="status {cls}">{status}</span><p class="muted">{_e(result.get("query"))}</p>'
        if outcome == "answered":
            body += f'<p style="line-height:1.65">{_e(result.get("answer"))}</p>'
            for citation in result.get("citations", []):
                body += '<div class="source"><h3>' + _e(citation.get("title")) + f' <span class="muted">· PDF page {_e(citation.get("page"))}</span></h3><div class="passage">{_e(citation.get("text"))}</div></div>'
        else:
            escalation = result.get("escalation") or {}
            body += f'<p><strong>Why:</strong> {_e(escalation.get("reason"))}</p><p><strong>What is missing:</strong> {_e(escalation.get("missing_information"))}</p>'
        trace_url = result.get("trace_url")
        if trace_url and str(trace_url).startswith(("https://", "http://")):
            body += f'<p class="trace"><a href="{_e(trace_url)}" target="_blank" rel="noopener">Open trace</a></p>'
        elif result.get("trace_id"):
            body += f'<p class="trace"><a href="/trace?id={_e(result.get("trace_id"))}">View local trace</a></p>'
        body += '</section>'
    return _page(body, "ask")


def _benchmark_view(settings: Settings, selected: str = "") -> bytes:
    root = settings.runtime_dir / "benchmarks"
    runs = sorted((p for p in root.iterdir() if p.is_dir() and (p / "summary.json").is_file()), reverse=True) if root.exists() else []
    body = '<h2>Saved benchmark results</h2><p class="muted">Browse completed comparisons from disk. Opening this view never runs a benchmark.</p>'
    if not runs:
        return _page(body + '<section class="card"><p>No saved benchmark runs found.</p></section>', "benchmarks")
    run_ids = {p.name for p in runs}
    if selected not in run_ids:
        selected = runs[0].name
    options = "".join(f'<option value="{_e(p.name)}"{" selected" if p.name == selected else ""}>{_e(p.name)}</option>' for p in runs)
    body += f'<section class="card"><form method="get" action="/benchmarks"><label for="run"><strong>Benchmark run</strong></label> <select id="run" name="id" onchange="this.form.submit()" style="padding:9px;border:1px solid #cbd6ce;border-radius:8px">{options}</select></form>'
    try:
        summary = json.loads((root / selected / "summary.json").read_text(encoding="utf-8"))
        runs_data = json.loads((root / selected / "raw-runs.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _page(body + '<p class="error">Could not read this run’s saved summary or raw results.</p></section>', "benchmarks")
    body += f'<p class="muted">{_e(selected)} · {_e(summary.get("cases"))} cases · model {_e(summary.get("model"))} · judge {"enabled" if summary.get("judge_enabled") else "off"}</p></section>'
    for approach, label in (("agent", "Agent"), ("vanilla_rag", "Vanilla RAG")):
        item = summary.get("approaches", {}).get(approach)
        if not item:
            continue
        perf = item.get("performance", {})
        body += f'<section class="card"><h3>{label}</h3><p class="muted">p95 {_e(perf.get("p95_latency_ms"))} ms · {_e(perf.get("total_tokens"))} tokens</p><table><thead><tr><th>Metric</th><th>Pass rate</th><th>Cases checked</th></tr></thead><tbody>'
        for metric, score in item.get("metrics", {}).items():
            rate = score.get("pass_rate")
            shown = "n/a" if rate is None else f'{rate:.0%}'
            body += f'<tr><td>{_e(metric.replace("_", " "))}</td><td class="num">{shown}</td><td class="num">{_e(score.get("checked"))}</td></tr>'
        body += '</tbody></table></section>'
    body += '<section class="card"><h3>Paired change <span class="muted">(agent − Vanilla RAG)</span></h3><table><thead><tr><th>Metric</th><th>Change</th><th>Paired cases</th></tr></thead><tbody>'
    for metric, data in summary.get("paired_comparison", {}).items():
        delta = data.get("delta_percentage_points")
        shown = "n/a" if delta is None else f'{delta:+.1f} pp'
        body += f'<tr><td>{_e(metric.replace("_", " "))}</td><td class="delta">{shown}</td><td>{_e(data.get("paired_cases"))}</td></tr>'
    body += '</tbody></table></section>'
    body += '<section class="card"><h3>Cases</h3>'
    for entry in runs_data:
        case = entry.get("case", {})
        body += f'<details><summary>{_e(case.get("case_id"))} · {_e(case.get("query"))}</summary>'
        for approach, label in (("agent", "Agent"), ("vanilla_rag", "Vanilla RAG")):
            result = entry.get("runs", {}).get(approach, {}).get("result", {})
            body += f'<p><strong>{label} — {_e(result.get("outcome", "n/a"))}</strong></p>'
            if result.get("answer"):
                body += f'<p>{_e(result["answer"])}</p>'
            for citation in result.get("citations", []):
                body += f'<div class="source"><h3>{_e(citation.get("title"))} · PDF page {_e(citation.get("page"))}</h3><div class="passage">{_e(citation.get("text"))}</div></div>'
        body += '</details>'
    body += '</section>'
    return _page(body, "benchmarks")


def serve(settings: Settings, host: str = "127.0.0.1", port: int = 8501) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _respond(self, payload: bytes) -> None:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                # The browser may cancel a slow request or navigate away before
                # the answer is ready. The socket is already gone, so there is
                # no useful response (or error page) left to send.
                return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/benchmarks":
                self._respond(_benchmark_view(settings, parse_qs(parsed.query).get("id", [""])[0]))
            elif parsed.path == "/trace":
                trace_id = parse_qs(parsed.query).get("id", [""])[0]
                trace_path = (settings.runtime_dir / "traces" / f"{Path(trace_id).name}.json")
                try:
                    trace = json.loads(trace_path.read_text(encoding="utf-8"))
                    content = f'<h2>Trace</h2><p class="muted">{_e(trace_id)}</p><section class="card"><pre style="white-space:pre-wrap;overflow-wrap:anywhere">{_e(json.dumps(trace, indent=2))}</pre></section>'
                except (OSError, json.JSONDecodeError):
                    content = '<h2>Trace</h2><p class="error">Trace record not found.</p>'
                self._respond(_page(content, "ask"))
            else:
                self._respond(_ask_view())

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/ask":
                self.send_error(404)
                return
            length = min(int(self.headers.get("Content-Length", "0")), 10000)
            form = parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
            question = form.get("question", [""])[0].strip()
            if not question:
                self._respond(_ask_view(error="Enter a question first."))
                return
            if not os.getenv("OPENAI_API_KEY"):
                self._respond(_ask_view(error="Set OPENAI_API_KEY in .env before asking a question."))
                return
            retriever = None
            try:
                model = OpenAIModel(settings.openai_model)
                retriever = PaperRetriever(settings)
                tracer = build_tracer()
                result = run_agent(question, model, retriever, settings, tracer).to_dict()
                trace_dir = settings.runtime_dir / "traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace_path = trace_dir / f'{tracer.trace_id}.json'
                trace_path.write_text(json.dumps(tracer.to_dict(), indent=2), encoding="utf-8")
                result["trace_record"] = str(trace_path)
                self._respond(_ask_view(result))
            except Exception as error:  # present operational/API failures in the UI
                self._respond(_ask_view(error=f"Question failed: {error}"))
            finally:
                if retriever is not None:
                    retriever.close()

        def log_message(self, format: str, *args) -> None:
            print(f"{self.log_date_time_string()} {format % args}")

    print(f"RAG Quality Investigator UI: http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
