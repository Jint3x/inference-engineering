#!/bin/bash
# try.sh LABEL TOKENS [server args]: starts our server, asks the five prompts, prints the time per draft
cd "$(dirname "$0")"; label=$1; tokens=$2; shift 2; B=${BIN:-../llama.cpp/build/bin/llama-server}; M=${MODEL:-../models/Q4_K_M.gguf}; port=${PORT:-8140}
$B -m $M -t 4 -c 16384 -np 1 --port $port --jinja "$@" > try.log 2>&1 & pid=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; kill -0 $pid 2>/dev/null || { tail -5 try.log; exit 1; }; sleep 1; done
python3 ask.py $port "$label" $tokens ${TEMPERATURE:-0}
kill $pid; wait $pid 2>/dev/null
grep -E "statistics" try.log | tail -1 | cut -c1-260
