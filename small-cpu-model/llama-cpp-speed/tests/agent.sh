# agent.sh LABEL TOKENS [server args]: the four recorded agent conversations
cd "$(dirname "$0")"; label=$1; tokens=$2; shift 2; B=${BIN:-../llama.cpp/build/bin/llama-server}; port=${PORT:-8180}
$B -m ${MODEL:-../models/Q4_K_M.gguf} -t 4 -c 16384 -np 1 --port $port --jinja "$@" > agent-$port.log 2>&1 & pid=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; sleep 1; done
python3 agent.py $port "$label" $tokens $TALKS; kill $pid; wait $pid 2>/dev/null
