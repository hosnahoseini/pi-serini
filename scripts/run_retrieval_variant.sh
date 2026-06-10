#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PI_SERINI_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(cd -- "$PI_SERINI_ROOT/.." && pwd)

usage() {
  cat <<'EOF'
Reproduce the June 9, 2026 BM25 benchmark runs.

Usage:
  bash scripts/run_retrieval_variant.sh --postprocess <none|reranker|refiner> [options]

Options:
  --postprocess <mode>   none, reranker, or refiner
  --refiner <kind>       relevance, summarize, or relevance_summarize
  --output-dir <dir>     Override the generated sharded run directory
  --dry-run              Print the resolved configuration without starting servers
  --help                 Show this message

Defaults match the archived runs:
  browsecomp-plus/qfull, 8 shards, plain_minimal, medium thinking,
  2400-second timeout, BM25 k1=25 and b=1, GPT-OSS-20B.
EOF
}

find_free_port() {
  "${PYTHON_BIN:-python}" - <<'PY'
import socket

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
print(sock.getsockname()[1])
sock.close()
PY
}

wait_for_url() {
  local url="$1"
  local max_seconds="$2"
  local log_path="$3"
  local elapsed=0
  until curl -fsS "$url" >/dev/null 2>&1; do
    if ((elapsed >= max_seconds)); then
      echo "Timed out waiting for $url. Last log lines:" >&2
      tail -n 50 "$log_path" >&2 || true
      return 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
}

POSTPROCESS="${POSTPROCESS:-none}"
REFINER_KIND="${REFINER_KIND:-relevance_summarize}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
DRY_RUN=0
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --postprocess)
      POSTPROCESS="$2"
      shift 2
      ;;
    --refiner)
      REFINER_KIND="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      PASSTHROUGH=("$@")
      break
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

case "$POSTPROCESS" in
  none|reranker|refiner) ;;
  *)
    echo "Unsupported --postprocess=$POSTPROCESS" >&2
    exit 1
    ;;
esac

case "$REFINER_KIND" in
  relevance|summarize|relevance_summarize) ;;
  *)
    echo "Unsupported --refiner=$REFINER_KIND" >&2
    exit 1
    ;;
esac

export BENCHMARK="${BENCHMARK:-browsecomp-plus}"
export QUERY_SET="${QUERY_SET:-qfull}"
export SHARD_COUNT="${SHARD_COUNT:-8}"
export THINKING="${THINKING:-medium}"
export TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-2400}"
export PROMPT_VARIANT="${PROMPT_VARIANT:-plain_minimal}"
export PI_BM25_INDEX_PATH="${PI_BM25_INDEX_PATH:-$PI_SERINI_ROOT/indexes/browsecomp-plus-bm25-tevatron}"
export PI_SERINI_INDEX_PATH="${PI_SERINI_INDEX_PATH:-$PI_BM25_INDEX_PATH}"
export PI_BM25_K1="${PI_BM25_K1:-25}"
export PI_BM25_B="${PI_BM25_B:-1}"
export PI_BM25_THREADS="${PI_BM25_THREADS:-1}"
export MAX_SHARD_ATTEMPTS="${MAX_SHARD_ATTEMPTS:-2}"
export SHARD_RETRY_MODE="${SHARD_RETRY_MODE:-auto}"

RANK_MODEL_ID="${RANK_MODEL_ID:-openai/gpt-oss-20b}"
AGENT_PROVIDER_ID="${AGENT_PROVIDER_ID:-local-openai}"
AGENT_MODEL_ID="${AGENT_MODEL_ID:-openai/gpt-oss-20b}"
export MODEL="${MODEL:-${AGENT_PROVIDER_ID}/${AGENT_MODEL_ID}}"
DEFAULT_ENV_ROOT="$REPO_ROOT/browsecomp_cloned"
if [[ -x "$DEFAULT_ENV_ROOT/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_ROOT/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi
if [[ -x "$DEFAULT_ENV_ROOT/bin/vllm" ]]; then
  VLLM_BIN="${VLLM_BIN:-$DEFAULT_ENV_ROOT/bin/vllm}"
else
  VLLM_BIN="${VLLM_BIN:-vllm}"
fi
RANK_PORT="${RANK_PORT:-auto}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-600}"
RUN_LOG_ROOT="${PI_SERINI_REPRO_LOG_DIR:-$PI_SERINI_ROOT/runs/reproduction-servers}"
RUN_STAMP=$(date -u +%Y%m%d_%H%M%S)
SERVER_LOG_DIR="$RUN_LOG_ROOT/${POSTPROCESS}_${RUN_STAMP}"
VLLM_LOG="$SERVER_LOG_DIR/vllm.log"
HTTP_LOG="$SERVER_LOG_DIR/http-backend.log"
HTTP_PORT_FILE="$SERVER_LOG_DIR/http-backend.port"
if [[ -n "${AGENT_MODELS_DIR:-}" ]]; then
  AGENT_MODELS_DIR_OWNED=0
else
  AGENT_MODELS_DIR=$(mktemp -d "${TMPDIR:-/tmp}/pi-agent-models-XXXXXX")
  AGENT_MODELS_DIR_OWNED=1
fi

if [[ -n "$OUTPUT_DIR" ]]; then
  export OUTPUT_DIR
fi

echo "POSTPROCESS=$POSTPROCESS"
echo "BENCHMARK=$BENCHMARK"
echo "QUERY_SET=$QUERY_SET"
echo "SHARD_COUNT=$SHARD_COUNT"
echo "MODEL=$MODEL"
echo "THINKING=$THINKING"
echo "TIMEOUT_SECONDS=$TIMEOUT_SECONDS"
echo "PROMPT_VARIANT=$PROMPT_VARIANT"
echo "INDEX_PATH=$PI_BM25_INDEX_PATH"
echo "BM25_K1=$PI_BM25_K1"
echo "BM25_B=$PI_BM25_B"
echo "RANK_MODEL_ID=$RANK_MODEL_ID"
echo "RANK_PORT=$RANK_PORT"

if [[ "$DRY_RUN" == "1" ]]; then
  printf 'COMMAND='
  printf '%q ' npm run run:benchmark:query-set:sharded-shared-bm25 -- "${PASSTHROUGH[@]}"
  printf '\n'
  exit 0
fi

if [[ "$RANK_PORT" == "auto" ]]; then
  RANK_PORT=$(find_free_port)
fi
echo "Resolved RANK_PORT=$RANK_PORT"

mkdir -p "$SERVER_LOG_DIR" "$AGENT_MODELS_DIR"

cat >"$AGENT_MODELS_DIR/models.json" <<EOF
{
  "providers": {
    "${AGENT_PROVIDER_ID}": {
      "baseUrl": "http://127.0.0.1:${RANK_PORT}/v1",
      "api": "openai-completions",
      "apiKey": "local-openai",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "requiresToolResultName": true,
        "requiresReasoningContentOnAssistantMessages": true
      },
      "models": [
        {
          "id": "${AGENT_MODEL_ID}",
          "name": "${AGENT_MODEL_ID}",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 16384,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
EOF
export PI_CODING_AGENT_DIR="$AGENT_MODELS_DIR"

"$VLLM_BIN" serve "$RANK_MODEL_ID" \
  --port "$RANK_PORT" \
  --dtype auto \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}" \
  --max-model-len 32768 \
  --enable-auto-tool-choice \
  --tool-call-parser openai \
  >"$VLLM_LOG" 2>&1 &
VLLM_PID=$!
HTTP_PID=""

cleanup() {
  if [[ -n "$HTTP_PID" ]] && kill -0 "$HTTP_PID" >/dev/null 2>&1; then
    kill "$HTTP_PID" >/dev/null 2>&1 || true
    wait "$HTTP_PID" >/dev/null 2>&1 || true
  fi
  if kill -0 "$VLLM_PID" >/dev/null 2>&1; then
    kill "$VLLM_PID" >/dev/null 2>&1 || true
    wait "$VLLM_PID" >/dev/null 2>&1 || true
  fi
  if [[ "$AGENT_MODELS_DIR_OWNED" == "1" ]]; then
    rm -rf "$AGENT_MODELS_DIR"
  fi
}
trap cleanup EXIT

wait_for_url "http://127.0.0.1:${RANK_PORT}/v1/models" "$MAX_WAIT_SECONDS" "$VLLM_LOG"

if [[ "$POSTPROCESS" == "none" ]]; then
  unset \
    PI_SERINI_SEARCH_BACKEND_KIND \
    PI_SERINI_HTTP_SEARCH_URL \
    PI_SERINI_HTTP_READ_URL \
    PI_SERINI_REFINER_MODE \
    PI_SERINI_RERANKER_TYPE
else
  export PI_SERINI_RERANKER_MODEL="$RANK_MODEL_ID"
  export PI_SERINI_RERANKER_BASE_URL="http://127.0.0.1:${RANK_PORT}/v1"
  export PI_SERINI_SEARCHER_TYPE=bm25
  export PI_SERINI_SELECT_REFINER="$REFINER_KIND"

  if [[ "$POSTPROCESS" == "reranker" ]]; then
    export PI_SERINI_REFINER_MODE=reranking_only
    RERANKER_TYPE=batch_listwise_vllm
    FIRST_STAGE_K="${PI_SERINI_FIRST_STAGE_K:-50}"
  else
    export PI_SERINI_REFINER_MODE=select_and_refine
    FIRST_STAGE_K="${PI_SERINI_FIRST_STAGE_K:-20}"
    case "$REFINER_KIND" in
      relevance) RERANKER_TYPE=batch_relevance_assessor_vllm ;;
      summarize) RERANKER_TYPE=batch_summarizer_vllm ;;
      relevance_summarize) RERANKER_TYPE=batch_relevance_assessor_summarizer_vllm ;;
    esac
  fi
  export PI_SERINI_FIRST_STAGE_K="$FIRST_STAGE_K"

  RERANKER_QUERIES_TSV="${PI_SERINI_RERANKER_QUERIES_TSV:-$PI_SERINI_ROOT/data/$BENCHMARK/queries/$QUERY_SET.tsv}"
  HTTP_ARGS=(
    "$PI_SERINI_ROOT/tools/http_json_search_backend.py"
    --host 127.0.0.1
    --port 0
    --port-file "$HTTP_PORT_FILE"
    --backend-id pi-serini-http-json
    --searcher-type bm25
    --index-path "$PI_SERINI_INDEX_PATH"
    --bm25-k1 "$PI_BM25_K1"
    --bm25-b "$PI_BM25_B"
    --reranker-type "$RERANKER_TYPE"
    --reranker-model "$PI_SERINI_RERANKER_MODEL"
    --reranker-base-url "$PI_SERINI_RERANKER_BASE_URL"
    --first-stage-k "$FIRST_STAGE_K"
    --window-size "${PI_SERINI_WINDOW_SIZE:-20}"
    --candidate-max-tokens "${PI_SERINI_CANDIDATE_MAX_TOKENS:-512}"
    --reasoning-token-budget "${PI_SERINI_REASONING_TOKEN_BUDGET:-8192}"
    --reranker-queries-tsv "$RERANKER_QUERIES_TSV"
  )

  if [[ "$POSTPROCESS" == "reranker" ]]; then
    HTTP_ARGS+=(--reranker-prompt-mode "${PI_SERINI_RERANKER_PROMPT_MODE:-all_three}")
  else
    HTTP_ARGS+=(
      --reranker-reasoning-effort "${PI_SERINI_RERANKER_REASONING_EFFORT:-medium}"
      --reranker-prompt-mode "${PI_SERINI_RERANKER_PROMPT_MODE:-all_three}"
    )
  fi

  "$PYTHON_BIN" "${HTTP_ARGS[@]}" >"$HTTP_LOG" 2>&1 &
  HTTP_PID=$!

  HTTP_PORT=""
  for ((elapsed=0; elapsed<120; elapsed++)); do
    if [[ -s "$HTTP_PORT_FILE" ]]; then
      HTTP_PORT=$(tr -d '[:space:]' <"$HTTP_PORT_FILE")
      if curl -fsS "http://127.0.0.1:${HTTP_PORT}/healthz" >/dev/null 2>&1; then
        break
      fi
    fi
    sleep 1
  done
  if [[ -z "$HTTP_PORT" ]] || ! curl -fsS "http://127.0.0.1:${HTTP_PORT}/healthz" >/dev/null 2>&1; then
    echo "HTTP backend failed to start. Last log lines:" >&2
    tail -n 50 "$HTTP_LOG" >&2 || true
    exit 1
  fi

  export PI_SERINI_SEARCH_BACKEND_KIND=http-json
  export PI_SERINI_HTTP_SEARCH_URL="http://127.0.0.1:${HTTP_PORT}/search"
  export PI_SERINI_HTTP_READ_URL="http://127.0.0.1:${HTTP_PORT}/read-document"
  export PI_SERINI_HTTP_BACKEND_ID=pi-serini-http-json
  export PI_SERINI_HTTP_SUPPORTS_SCORE=1
  export PI_SERINI_HTTP_SUPPORTS_SNIPPETS=1
  export PI_SERINI_HTTP_SUPPORTS_EXACT_TOTAL_HITS=1
  export PI_SERINI_HTTP_MAX_PAGE_SIZE="${PI_SERINI_HTTP_MAX_PAGE_SIZE:-1000}"
  export PI_SERINI_HTTP_MAX_READ_LIMIT="${PI_SERINI_HTTP_MAX_READ_LIMIT:-400}"
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
fi

cd "$PI_SERINI_ROOT"
npm run run:benchmark:query-set:sharded-shared-bm25 -- "${PASSTHROUGH[@]}"
