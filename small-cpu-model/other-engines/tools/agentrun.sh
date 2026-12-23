#!/bin/bash
# agentrun.sh LABEL [server args]: start ik's server and measure speed in recorded agent conversations
W=/home/user/work; label=$1; shift
$W/tools/serve.sh 8112 $W/runs/agent.log ${BIN:-/home/user/src/ik_llama.cpp/build/bin/llama-server} ${MODEL:-/home/user/models/ik-iq4ks.gguf} "$@" > /dev/null || { tail -5 $W/runs/agent.log; exit 1; }
python3 $W/tools/agent.py 8112 "$label" ${NEW:-200}
kill $(cat /tmp/server.pid); while kill -0 $(cat /tmp/server.pid) 2>/dev/null; do sleep 0.2; done
grep "^statistics" $W/runs/agent.log | tail -${LAST:-1} | sed -E 's/.*statistics ([a-z0-9-]*): #calls\(b,g,a\) = [0-9]+ ([0-9]+) .*#gen drafts = ([0-9]+).*#gen tokens = ([0-9]+), #acc tokens = ([0-9]+).*dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), ([0-9.]+).*/\1 \2 \7 \3 \4 \5/' | awk '{printf "    %s: %.1f ms per call, %d calls, %d drafts, %d tokens, %d accepted\n", $1, $3/$2, $2, $4, $5, $6}'
