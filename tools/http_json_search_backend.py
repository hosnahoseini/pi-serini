#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PI_SERINI_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PI_SERINI_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SEARCHER_ROOT = REPO_ROOT / "searcher"
if str(SEARCHER_ROOT) not in sys.path:
    sys.path.insert(0, str(SEARCHER_ROOT))

SEARCHER_CLASS_SPECS = {
    "bm25": ("searchers.bm25_searcher", "BM25Searcher"),
}
RERANKER_CHOICES = [
    "batch_listwise_vllm",
    "batch_relevance_assessor_vllm",
    "batch_summarizer_vllm",
    "batch_relevance_assessor_summarizer_vllm",
]
RERANKER_CLASS_SPECS = {
    "batch_listwise_vllm": ("rerankers.batch_listwise_reranker_vllm", "BatchListwiseRerankerVLLM"),
    "batch_relevance_assessor_vllm": (
        "rerankers.batch_relevance_assessor",
        "BatchRelevanceAssessorVLLM",
    ),
    "batch_summarizer_vllm": ("rerankers.batch_summarizer_vllm", "BatchSummarizerVLLM"),
    "batch_relevance_assessor_summarizer_vllm": (
        "rerankers.batch_relevance_assessor_summarizer",
        "BatchRelevanceAssessorSummarizerVLLM",
    ),
}


def _resolve_class(module_name: str, class_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _resolve_searcher_class(searcher_type: str):
    module_name, class_name = SEARCHER_CLASS_SPECS[searcher_type]
    return _resolve_class(module_name, class_name)


def _resolve_reranker_class(reranker_type: str):
    module_name, class_name = RERANKER_CLASS_SPECS[reranker_type]
    return _resolve_class(module_name, class_name)


def _extract_title_and_text(raw_text: str) -> tuple[str | None, str]:
    if raw_text.startswith("---\ntitle:"):
        lines = raw_text.splitlines()
        title = lines[1].strip()
        if title.startswith("title:"):
            title = title[len("title:") :].strip().strip('"')
        return title or None, "\n".join(lines[2:])
    return None, raw_text


@dataclass
class BackendState:
    searcher: Any
    started_at: float
    backend_id: str


class PiSeriniBackendHandler(BaseHTTPRequestHandler):
    server_version = "PiSeriniHttpJson/0.1"

    @property
    def state(self) -> BackendState:
        return self.server.state  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if not raw_length:
            raise ValueError("Missing Content-Length header.")
        length = int(raw_length)
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), format % args)
        )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._send_json(
                200,
                {
                    "ok": True,
                    "backendId": self.state.backend_id,
                    "uptimeSeconds": round(time.time() - self.state.started_at, 3),
                },
            )
            return
        self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        started = time.perf_counter()
        try:
            body = self._read_json_body()
            if parsed.path == "/search":
                payload = self._handle_search(body, started)
                self._send_json(200, payload)
                return
            if parsed.path == "/read-document":
                payload = self._handle_read_document(body, started)
                self._send_json(200, payload)
                return
            self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
        except Exception as exc:  # pragma: no cover - defensive error surface
            traceback.print_exc()
            self._send_json(500, {"error": str(exc)})

    def _handle_search(self, body: dict[str, Any], started: float) -> dict[str, Any]:
        query = str(body.get("query", "")).strip()
        if not query:
            raise ValueError("search request requires non-empty 'query'.")
        limit = int(body.get("limit", 10))
        offset = max(1, int(body.get("offset", 1)))
        reasoning = body.get("reasoning")
        query_id = body.get("queryId")

        requested_k = max(limit, offset + limit - 1)
        hits = self.state.searcher.search(
            query,
            query_id=str(query_id) if query_id else None,
            k=requested_k,
            reasoning=str(reasoning) if reasoning else None,
        )
        selected_hits = hits[offset - 1 : offset - 1 + limit]
        response_hits: list[dict[str, Any]] = []
        for hit in selected_hits:
            raw_text = str(hit.get("text", ""))
            title, snippet = _extract_title_and_text(raw_text)
            response_hit: dict[str, Any] = {
                "docid": str(hit["docid"]),
                "title": title,
                "snippet": snippet,
            }
            if hit.get("score") is not None:
                response_hit["score"] = float(hit["score"])
            response_hits.append(response_hit)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        has_more = len(hits) > offset - 1 + len(selected_hits)
        next_offset = offset + len(selected_hits) if has_more else None
        response: dict[str, Any] = {
            "hits": response_hits,
            "totalHits": len(hits),
            "hasMore": has_more,
            "timingMs": {
                "request": elapsed_ms,
                "backendUptime": round((time.time() - self.state.started_at) * 1000, 3),
            },
        }
        if next_offset is not None:
            response["nextOffset"] = next_offset
        return response

    def _handle_read_document(
        self, body: dict[str, Any], started: float
    ) -> dict[str, Any]:
        docid = str(body.get("docid", "")).strip()
        if not docid:
            raise ValueError("read-document request requires non-empty 'docid'.")
        offset = max(1, int(body.get("offset", 1)))
        limit = max(1, int(body.get("limit", 200)))
        document = self.state.searcher.get_document(docid)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        if document is None:
            return {
                "found": False,
                "docid": docid,
                "timingMs": {
                    "request": elapsed_ms,
                    "backendUptime": round((time.time() - self.state.started_at) * 1000, 3),
                },
            }

        raw_text = str(document.get("text", ""))
        title, text = _extract_title_and_text(raw_text)
        lines = text.splitlines() or [text]
        total_units = len(lines)
        start_index = min(offset - 1, max(total_units - 1, 0))
        end_index = min(start_index + limit, total_units)
        page_lines = lines[start_index:end_index]
        truncated = end_index < total_units
        next_offset = end_index + 1 if truncated else None
        returned_start = start_index + 1 if total_units > 0 else 1
        returned_end = end_index if total_units > 0 else 1
        response: dict[str, Any] = {
            "found": True,
            "docid": docid,
            "title": title,
            "text": "\n".join(page_lines),
            "offset": offset,
            "limit": limit,
            "totalUnits": total_units,
            "returnedOffsetStart": returned_start,
            "returnedOffsetEnd": returned_end,
            "truncated": truncated,
            "timingMs": {
                "request": elapsed_ms,
                "backendUptime": round((time.time() - self.state.started_at) * 1000, 3),
            },
        }
        if next_offset is not None:
            response["nextOffset"] = next_offset
        return response


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HTTP JSON bridge exposing BrowseComp-Plus searchers to pi-serini."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50565)
    parser.add_argument("--port-file", default=None)
    parser.add_argument("--backend-id", default="pi-serini-http-json")
    parser.add_argument(
        "--searcher-type",
        choices=sorted(SEARCHER_CLASS_SPECS),
        required=True,
        help=f"Type of searcher to use: {', '.join(sorted(SEARCHER_CLASS_SPECS))}",
    )
    parser.add_argument(
        "--reranker-type",
        choices=RERANKER_CHOICES,
        default=None,
        help=f"Optional reranker/refiner: {', '.join(RERANKER_CHOICES)}",
    )

    temp_args, _ = parser.parse_known_args()
    reranker = None
    if temp_args.reranker_type:
        reranker_class = _resolve_reranker_class(temp_args.reranker_type)
        reranker_class.parse_args(parser)
        rerank_args, _ = parser.parse_known_args()
        reranker = reranker_class

    searcher_class = _resolve_searcher_class(temp_args.searcher_type)
    searcher_class.parse_args(parser)
    parser.set_defaults(_resolved_reranker_class=reranker, _resolved_searcher_class=searcher_class)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    reranker = None
    reranker_class = getattr(args, "_resolved_reranker_class", None)
    if reranker_class is not None:
        reranker = reranker_class(args)

    searcher_class = getattr(args, "_resolved_searcher_class")
    searcher = searcher_class(reranker, args)

    server = ThreadingHTTPServer((args.host, args.port), PiSeriniBackendHandler)
    server.state = BackendState(  # type: ignore[attr-defined]
        searcher=searcher,
        started_at=time.time(),
        backend_id=args.backend_id,
    )
    actual_port = int(server.server_address[1])
    if args.port_file:
        Path(args.port_file).write_text(f"{actual_port}\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "backendId": args.backend_id,
                "host": args.host,
                "port": actual_port,
                "searcherType": args.searcher_type,
                "rerankerType": args.reranker_type,
                "searchUrl": f"http://{args.host}:{actual_port}/search",
                "readDocumentUrl": f"http://{args.host}:{actual_port}/read-document",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        shutdown = getattr(reranker, "shutdown", None)
        if callable(shutdown):
            shutdown()


if __name__ == "__main__":
    main()
