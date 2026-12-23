#!/bin/sh
# Builds the engine. The quantizer needs MKL (pip install mkl mkl-include), its folder goes in $MKL.
F="-O3 -g -march=icelake-server -mtune=sapphirerapids -ffast-math -fno-finite-math-only -std=c++20 -pthread"
Q="-O3 -march=native -ffast-math -fopenmp -std=c++20"
for x in ${*:-bench serve}; do
  case $x in
    prep|head|ref|draft_prep) g++ $Q $x.cpp -I$MKL/include -L$MKL/lib -lmkl_rt -Wl,-rpath,$MKL/lib -o $x ;;
    *) g++ $F $x.cpp -o $x ;;
  esac || exit 1
done
