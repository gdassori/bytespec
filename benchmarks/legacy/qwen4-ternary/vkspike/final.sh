#!/bin/bash
# serial CPU / GPU measurements; every model run goes through /tmp/tq-model.lock
cd "$(dirname "$0")/.."
echo "AC online: $(cat /sys/class/power_supply/AC*/online)  battery: $(cat /sys/class/power_supply/BAT0/capacity)%"
for w in cpu gpu; do echo "== llama-bench $w"; vkspike/bench.sh $w 6 -p 64,512 -n 64 -r 3 | grep "^|" | tail -3; done
for i in 1 2 3; do for w in cpu gpu; do
  vkspike/comp.sh $w 6 64 > vkspike/tmp/comp_${w}_$i.log
  echo "$w run $i: $(grep -E 'eval time' vkspike/tmp/comp_${w}_$i.log | grep -oE '[0-9.]+ tokens per second' | tr '\n' ' ')"
done; done
echo "== greedy text"; for w in cpu gpu; do echo "-- $w"; grep -E "^ ?The capital" vkspike/tmp/comp_${w}_1.log; done
echo "== tq-gpu.sh chat"; scripts/tq-gpu.sh -cnv -st -p "Spiega in due frasi perche il cielo e blu." -n 400 --temp 0 < /dev/null 2>&1 | grep -v -E "^[0-9]+\.[0-9]+\.|^repack" | tail -15
echo "AC online: $(cat /sys/class/power_supply/AC*/online)  battery: $(cat /sys/class/power_supply/BAT0/capacity)%"
echo FINAL-DONE
