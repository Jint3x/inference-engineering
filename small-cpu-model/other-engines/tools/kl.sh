# kl.sh PERPLEXITY_BINARY MODEL [extra args]: distance from the full-precision model's predictions
bin=$1; model=$2; shift 2
$bin -m $model -t 4 -c 512 -b 2048 -ub 512 --kl-divergence --kl-divergence-base /home/user/work/kl/bf16.kld "$@" 2>&1 | tee kl/$(basename $model).log | grep -E "Mean PPL|Mean +KLD|Median +KLD|Maximum KLD|99.0% +KLD|Same top|prompt eval time"
