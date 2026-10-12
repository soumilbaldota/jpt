# Pilot sensor check (A6000, job 13360703, 2026-10-12)

Moved here unmodified from results/sensor/a6000/. The trace sampler read the NVML energy
counter every 100 ms in this run. The counter then reported ~255 W while both power fields
read ~299 W at the 300 W cap (steady trace/counter diff 14.6%, idle 183%). During the 1 ms
counter-polling test it advanced at only ~30 W under the same load. This motivated
src/jpt/counter_test.py and `measurement.trace_counter: false` (counter read at window edges only).
