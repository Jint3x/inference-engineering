#!/bin/bash
# try.sh LABEL TOKENS TEMPERATURE [server args]: start ik's server with the current drafter, ask the five prompts, print the time per draft
W=/home/user/work; label=$1; tokens=$2; temp=$3; shift 3
$W/tools/serve.sh 8112 $W/runs/try.log ${BIN:-/home/user/src/ik_llama.cpp/build/bin/llama-server} ${MODEL:-/home/user/models/ik-iq4ks.gguf} "$@" > /dev/null || { tail -5 $W/runs/try.log; exit 1; }
python3 $W/tools/ask.py 8112 "$label" $tokens $temp
kill $(cat /tmp/server.pid); while kill -0 $(cat /tmp/server.pid) 2>/dev/null; do sleep 0.2; done
grep "^statistics" $W/runs/try.log | tail -${LAST:-1} | sed -E 's/.*statistics ([a-z0-9-]*): #calls\(b,g,a\) = [0-9]+ ([0-9]+) .*dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), ([0-9.]+).*/\1 \2 \4/' | awk '{printf "    %s: %.1f ms per draft\n", $1, $3/$2}'
