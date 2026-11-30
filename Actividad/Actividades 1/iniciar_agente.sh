#!/usr/bin/env bash
# Starts everything the "Agentes y RAG" page needs, locally:
#   1. Ollama (only if it is not already running) allowing the page's origins,
#   2. the qwen2.5:1.5b chat model (downloaded once, about 1 GB),
#   3. the repository's docs/ folder on http://localhost:8000,
#   4. the browser at http://localhost:8000/mnist/agentes.html.
# Stop with Ctrl+C: only the processes started here are stopped.
# Optional environment: PORT (default 8000), MODEL (default qwen2.5:1.5b), NO_BROWSER=1 (do not open the browser).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCS="$HERE/../../docs"
PORT="${PORT:-8000}"
MODEL="${MODEL:-qwen2.5:1.5b}"
OLLAMA_URL="http://localhost:11434"
ORIGINS="https://jmontoyaor.github.io,http://localhost:*,http://127.0.0.1:*"
PAGE="http://localhost:$PORT/mnist/agentes.html"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama no está instalado. Descárgalo en https://ollama.com/download y vuelve a ejecutar este script." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "Falta Python 3 (se usa para servir la página). Instálalo y vuelve a ejecutar este script." >&2
  exit 1
fi
if [ ! -f "$DOCS/mnist/agentes.html" ]; then
  echo "No se encuentra $DOCS/mnist/agentes.html. Ejecuta este script desde una copia completa del repositorio." >&2
  exit 1
fi

OLLAMA_PID=""
SERVER_PID=""
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
  [ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

# 1. Ollama: reuse a running one only if it already accepts the page's origin.
if curl -s -o /dev/null --max-time 2 "$OLLAMA_URL/api/tags"; then
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -H 'Origin: https://jmontoyaor.github.io' "$OLLAMA_URL/api/tags")"
  if [ "$code" = "200" ]; then
    echo "Ollama ya está corriendo y acepta la página: se reutiliza (no se detendrá al salir)."
  else
    cat >&2 <<MSG
Ollama ya está corriendo, pero rechaza el origen de la página (HTTP $code).
No lo detengo porque no lo inicié yo. Ciérralo tú y vuelve a ejecutar este script:
  - Linux con servicio:  sudo systemctl stop ollama
  - Otras formas:        pkill ollama   (o sal de la app de la bandeja)
Si prefieres iniciarlo a mano:
  OLLAMA_ORIGINS="$ORIGINS" ollama serve
MSG
    exit 1
  fi
else
  echo "Iniciando Ollama con OLLAMA_ORIGINS permitiendo la página…"
  OLLAMA_ORIGINS="$ORIGINS" ollama serve >/tmp/ollama-agente.log 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do
    curl -s -o /dev/null --max-time 1 "$OLLAMA_URL/api/tags" && break
    if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
      echo "Ollama no pudo iniciar (¿el puerto 11434 está ocupado?). Revisa /tmp/ollama-agente.log" >&2
      OLLAMA_PID=""
      exit 1
    fi
    sleep 1
  done
fi

# 2. Chat model.
if ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$MODEL"; then
  echo "Modelo $MODEL ya instalado."
else
  echo "Descargando $MODEL (una sola vez, cerca de 1 GB)…"
  ollama pull "$MODEL" || { echo "No se pudo descargar $MODEL." >&2; exit 1; }
fi

# 3. Static server for docs/.
if curl -s -o /dev/null --max-time 1 "http://localhost:$PORT/"; then
  echo "El puerto $PORT ya está en uso. Libéralo o usa otro: PORT=8001 ./iniciar_agente.sh" >&2
  exit 1
fi
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$DOCS" >/dev/null 2>&1 &
SERVER_PID=$!
sleep 1
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
  echo "No se pudo iniciar el servidor en el puerto $PORT." >&2
  SERVER_PID=""
  exit 1
fi

# 4. Browser.
echo "Página: $PAGE   (Ctrl+C para salir)"
if [ "${NO_BROWSER:-}" != "1" ]; then
  if command -v xdg-open >/dev/null 2>&1; then xdg-open "$PAGE" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then open "$PAGE" &
  else echo "Abre $PAGE en tu navegador."; fi
fi
wait "$SERVER_PID"
