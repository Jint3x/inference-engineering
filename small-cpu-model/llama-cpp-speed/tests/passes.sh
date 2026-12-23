# passes.sh LABEL [server args]: time per pass with drafting, split into draft, target and the rest, on a story and on code
cd "$(dirname "$0")"; label=$1; shift; B=${BIN:-../llama.cpp/build/bin/llama-server}
$B -m ${MODEL:-../models/Q4_K_M.gguf} -t 4 -c 16384 -np 1 --port 8160 --jinja -lv ${LV:-4} "$@" > prof.log 2>&1 & pid=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8160/health | grep -q ok && break; sleep 1; done
for p in "Once upon a time in a small village by the sea, there lived" "def quicksort(items):"; do
curl -s http://127.0.0.1:8160/completion -d "{\"prompt\":\"$p\",\"n_predict\":${N:-200},\"temperature\":0}" | python3 -c "
import json,sys; t=json.load(sys.stdin)['timings']; a=t.get('draft_n_accepted',0); passes=t['predicted_n']-a; print('$label: %.1f tokens/s, %d passes of %.2f tokens, %.1f ms per pass' % (t['predicted_per_second'], passes, 1+t.get('draft_n',0)/passes, t['predicted_ms']/passes))"; done
kill $pid; wait $pid 2>/dev/null; grep "dur(b" prof.log | tail -1 | grep -o "#calls.*#gen drafts\|dur.*"
