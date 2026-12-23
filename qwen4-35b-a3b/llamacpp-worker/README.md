# GPU session for the llama.cpp experiments

Part 1's own copy of the [GPU worker](../gpu-worker/): one Kaggle session that runs the lines of `queue.txt` in order
and picks up new lines from this branch while it runs. `make_kernel.sh` writes the Kaggle script from
`gpu-worker/worker.py`, changing only the branch and the queue file.
