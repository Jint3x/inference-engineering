# pt.sh BUILD OUT
B=$1; S=$(dirname $B); g++ -O2 -w -std=c++17 -I$S/include -I$S/ggml/include pass_times.cpp -o $2 $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl
