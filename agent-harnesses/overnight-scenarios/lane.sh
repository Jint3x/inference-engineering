#!/bin/sh
# Plays a list of scenarios one after another: lane.sh LANE LIST. A line of LIST is "SCENARIO TRY [--control]".
# Stops before the next one if the file LIST.stop exists.
cd "$(dirname "$0")" || exit 1
while read -r scenario try control; do
  [ -e "$2.stop" ] && break
  python3 run.py "$scenario" --try "$try" --lane "$1" $control </dev/null 2>&1 || echo "FAILED: $scenario $try $control"
done < "$2"
