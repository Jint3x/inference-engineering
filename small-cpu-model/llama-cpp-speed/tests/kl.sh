# kl.sh MODEL: distance from the unquantized model, 18 x 512 tokens. -b 512, so that the grouped attention is used
../llama.cpp/build/bin/llama-perplexity -m $1 -t 4 -c 512 -b 512 --kl-divergence --kl-divergence-base ../models/eval-bf16.kld 2>&1 | grep -E "Mean|Same top|KLD|top" | head -${2:-6}
