#!/bin/bash
# sglang.sh LOG MODEL [args]: start SGLang's CPU server on port 8200 and wait for it
log=$1; model=$2; shift 2; cd /home/user/work
SGLANG_USE_CPU_ENGINE=1 SGLANG_CPU_OMP_THREADS_BIND=0-3 tools/sglpy.sh -m sglang.launch_server --model-path $model --device cpu --disable-overlap-schedule --host 127.0.0.1 --port 8200 --context-length 4096 --max-total-tokens 4096 --max-running-requests 1 --skip-server-warmup "$@" > $log 2>&1 &
echo $! > /tmp/sgl.pid
for i in $(seq 1 100); do [ "$(curl -s -m 5 http://127.0.0.1:8200/health -o /dev/null -w '%{http_code}')" = 200 ] && { echo ready after $i; exit 0; }; kill -0 $(cat /tmp/sgl.pid) 2>/dev/null || { echo died; exit 1; }; sleep 1; done; echo timeout
