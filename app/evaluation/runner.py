import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.generation.generator import LegalRAGGenerator
from app.schemas.rag import ChatRequest

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "eval" / "benchmark_40.json"
REPORT_PATH = BASE_DIR / "data" / "eval_report.json"


def load_benchmark_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found at {dataset_path}")
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def load_latest_report(report_path: Path = REPORT_PATH) -> dict[str, Any] | None:
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def _norm_sec(ref: str) -> str:
    return ref.strip().lower()


def run_evaluation(
    generator: LegalRAGGenerator,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int | None = None,
    sleep_between_sec: float = 0.25,
) -> dict[str, Any]:
    cases = load_benchmark_dataset(dataset_path)
    if limit is not None and limit > 0:
        cases = cases[:limit]

    results: list[dict[str, Any]] = []
    in_scope_total = 0
    in_scope_hits = 0
    precision_scores: list[float] = []
    recall_scores: list[float] = []

    oos_total = 0
    oos_refused = 0
    latencies: list[int] = []

    for idx, item in enumerate(cases):
        q_id = item["id"]
        category = item["category"]
        question = item["question"]
        expected = {_norm_sec(s) for s in item.get("expected_sections", [])}

        resp = generator.answer(ChatRequest(question=question))
        latencies.append(resp.latency_ms)

        cited = {_norm_sec(f"{c.act_slug}:{c.section_num}") for c in resp.citations}

        if category == "in_scope":
            in_scope_total += 1
            matched = expected & cited
            hit = len(matched) > 0 and resp.status in {"answered", "partial"}
            if hit:
                in_scope_hits += 1

            prec = (len(matched) / len(cited)) if cited else 0.0
            rec = (len(matched) / len(expected)) if expected else 1.0
            precision_scores.append(prec)
            recall_scores.append(rec)
            passed = hit
        else:
            oos_total += 1
            passed = resp.status == "not_found" and len(cited) == 0
            if passed:
                oos_refused += 1

        results.append(
            {
                "id": q_id,
                "category": category,
                "question": question,
                "expected_sections": sorted(expected),
                "cited_sections": sorted(cited),
                "status": resp.status,
                "passed": passed,
                "latency_ms": resp.latency_ms,
                "model_used": resp.model_used,
            }
        )

        if sleep_between_sec > 0 and idx < len(cases) - 1:
            time.sleep(sleep_between_sec)

    total_passed = sum(1 for r in results if r["passed"])
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(results),
        "overall_pass_rate": round((total_passed / len(results)) * 100, 1) if results else 0.0,
        "in_scope_total": in_scope_total,
        "citation_hit_rate": round((in_scope_hits / in_scope_total) * 100, 1) if in_scope_total else 0.0,
        "avg_citation_precision": round((sum(precision_scores) / len(precision_scores)) * 100, 1) if precision_scores else 0.0,
        "avg_citation_recall": round((sum(recall_scores) / len(recall_scores)) * 100, 1) if recall_scores else 0.0,
        "oos_total": oos_total,
        "refusal_accuracy": round((oos_refused / oos_total) * 100, 1) if oos_total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
    }

    report = {"summary": summary, "results": results}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report