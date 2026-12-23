#!/bin/sh
# Run this in a folder with llama-server, the model and the drafter (small-cpu-model/llama-cpp-speed).
exec ./llama-server -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf -t 4 -c 32768 -np 1 --jinja --cache-ram 0 --metrics --host 127.0.0.1 --port 8100 --temp 1.0 --top-p 0.95 --min-p 0 \
 -md dspark-40k-words-q4.gguf --spec-type ngram-simple,draft-dspark --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 10 --spec-draft-n-max 7 --spec-draft-p-min 0.45
