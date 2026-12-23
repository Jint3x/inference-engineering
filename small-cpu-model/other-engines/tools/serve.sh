# serve.sh PORT LOG BINARY MODEL [args]: start a server in the background and wait until it answers
port=$1; log=$2; bin=$3; model=$4; shift 4
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $bin -m $model -t 4 -c 16384 -np 1 --host 127.0.0.1 --port $port --jinja "$@" > $log 2>&1 &
echo $! > /tmp/server.pid
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && { echo "ready after ${i}s"; exit 0; }; kill -0 $(cat /tmp/server.pid) 2>/dev/null || { echo died; tail -5 $log; exit 1; }; sleep 1; done; echo timeout; exit 1
