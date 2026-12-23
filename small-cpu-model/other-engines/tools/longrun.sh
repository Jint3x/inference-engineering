#!/bin/bash
# longrun.sh LABEL [server args]: start ik's server and measure speed at growing lengths (env NEW, CHARS, BIN, MODEL)
W=/home/user/work; label=$1; shift
$W/tools/serve.sh 8112 $W/runs/long.log ${BIN:-/home/user/src/ik_llama.cpp/build/bin/llama-server} ${MODEL:-/home/user/models/ik-iq4ks.gguf} "$@" > /dev/null || { tail -5 $W/runs/long.log; exit 1; }
python3 $W/tools/long.py 8112 "$label" ${NEW:-64} ${CHARS:-1500,7000,14000,28000,45000}
kill $(cat /tmp/server.pid); while kill -0 $(cat /tmp/server.pid) 2>/dev/null; do sleep 0.2; done
