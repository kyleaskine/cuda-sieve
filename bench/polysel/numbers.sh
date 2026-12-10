# source me: NUM[cNNN] = our own generated number (numbers.tsv; c110 = oracle/c110.job's N, the one the RUNBOOK tables use)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
R=$REPO
declare -A NUM
for c in c100 c120 c135 c150; do NUM[$c]=$(awk -F'\t' -v c=$c '$1==c{print $3}' $R/bench/nfsdriver_tests/numbers.tsv); done
NUM[c110]=$(awk '/^n:/{print $2}' $R/oracle/c110.job)
