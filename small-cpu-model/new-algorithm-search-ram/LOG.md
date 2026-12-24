# Searcher 1: weights from RAM to the CPU

Log of the thread "Discover new streaming algorithm, searcher 1", started 2026-12-24 05:49 UTC. Newest entries at the bottom. Times in UTC.
Rule: no ready techniques, ideas only from measured numbers. The checker thread does all literature search.

## What I saw that I should not have
- 05:50: my session loaded four project memory notes on earlier speedup searches by itself (cpu-engine-own-speedups, cpu-engine-second-searcher,
  library-techniques-status, cpu-streaming), before I could avoid it. I read the text that came with them, not the files behind them. They name dead ends
  (3 bits first, leaving out weak experts, stand-ins for experts) and say that two starts of the same program differ by up to 25 %.
- I read the engine's source (tape.h, engine.h, model.h) as the baseline.

## Machine
Intel Xeon 2.30 GHz (model 167), 4 cores, 15 GB RAM, L3 504 MB according to lscpu. That is not the machine of the brief (260 MB), so all baselines are measured again here.
The four processors are threads on the host (Firecracker). L3 for us is much smaller than 504 MB: one core reads 30 GB/s up to about 64 MB, 18.5 GB/s from 128 MB on,
the same as RAM (17 to 19). So here almost no cache can be counted on. L2 is 2 MB per core, 104 GB/s.
One core gets 15 to 18 GB/s from RAM, whatever instruction asks (T0, T1, T2 and plain loads 14 to 17, NTA 6, prefetch for writing 8 to 12). T2 does not
bring lines only to the L3, so the 48 entries of the core's queue stay the limit.

## Idea 1: re-roll the placement (06:02)
**Fact found first (pairs.cpp, watch.cpp).** The host sometimes puts two of our four processors on one physical core. They then share the queue of
outstanding lines and get 8 GB/s each instead of 16. All apart 58 to 63 GB/s, one pair 45, two pairs 30 to 34. That is very likely the cause of the "slow hours".
Pairs appear mostly right after a wake-up: 163 of 10,064 wake-ups after 1 ms of sleep, 133 of 649 after 20 ms, 20 of 95 after 200 ms.
About half of the pairs are still there after 50 ms of spinning (26 of 163, 71 of 133, 4 of 20), because a spinning thread gives the host no reason to choose again.
**Idea.** Notice a pair by the threads' own reading speed, let one of the two sleep for some microseconds, keep the new place if it is faster, else try again.
**First test (place.cpp).** One sleep of 20 to 2,000 us puts all four apart in 13 to 73 % of the tries, 20 us works about as well as 2 ms. Most pairs are gone after one to three tries.
**Checker, 06:06.** Finding pairs from inside the guest is published (with another signal), measuring threads and moving work too. Not found: sleeping on purpose to be placed
again and keeping the better place, the program's own stream as the signal, use for model weights. It recovers lost speed, it does not go beyond a good placement.
**Mistake to avoid.** Benchmarks whose threads sleep between runs roll the dice each time: that is a good part of the "two starts differ by up to 25 %".

## Idea 2: put the most-read weights into the fastest pieces of memory (06:12), dropped before asking the checker
If 2 MB pieces of RAM differed in speed (far or near memory, busy channels), the 6 GB of spare RAM would allow choosing the best pieces.
Test (pages.cpp): 3,072 pieces, 7 rounds. Speed 17.7 to 18.6 GB/s between the 10 % and 90 % points, and rounds 1 to 3 don't predict rounds 4 to 6 (correlation -0.05).
Latency 135 to 145 ns, correlation between rounds -0.01. All pieces are the same, so there is nothing to choose on this machine.

## Idea 3: drop used lines from the L2 before they are pushed out (06:16), failed, checker not asked
Thought: a line leaving the L2 for the L3 may hold a place in the core's queue of 48, and we see only 37 to 40 lines under way. Test (victim.cpp), 1 GB, three rounds:
plain 15.3 to 16.7 GB/s with one core and 40 to 46 with four; clearing each line after use 9.5 to 10.2 and 35 to 39; pushing it down on purpose 9.6 to 10.3 and 35 to 38;
non-temporal 8.8 to 9.1 and 32 to 33. The extra instruction needs a place in the queue itself. A 48 MB hot set was not kept in the L3 by any of them (16 to 19 GB/s with one core
afterwards, the speed of RAM).

## Idea 4: the instruction side as a second road for data (06:20), failed, checker not asked
Thought: this processor can prefetch code (prefetchit0/1), and code misses might not share the data side's limits. The instruction only takes an address relative to itself, so
code.cpp maps one physical page of prefetches again and again every 32 KB: the same instructions then walk along the data.
Result: 35 to 39 GB/s were asked for by one core, but 98 to 99 % of the lines never arrived, also when the pages had been executed before. The instruction does nothing here.
**Mistake to avoid.** The first version showed "39 GB/s from one core" and looked like a breakthrough. Always check where the lines are afterwards (line_ns in code.cpp).

## Observation: computing and fetching add up inside a pass (06:14 to 06:22)
phases.cpp (engine copy with a clock at every phase), 7 to 8 GB/s per thread, agent text from word 1,000. Time per 209 KB piece of an expert, by the number of words that use it:
1: 14.2 us, 2: 15.1, 3: 15.6, 4: 17.5, 5: 19.0, 6: 21.0, 8: 22.8 (pass with 8 words). Reading alone needs 12.8 us. Computing alone (kern.cpp, piece already in the L2):
3.8, 5.2, 6.8, 8.2, 9.8, 11.5, 14.9 us. So computing for up to 6 words should be hidden behind the reading, but the time is close to 12.8 + 1.1 per word.
Pass with 8 words: 68 to 76 ms, its bytes at full reading speed would take about 50. That gap is worth more than any trick found so far.
**Mistakes.** (1) pace.cpp first gave nonsense (12.9 GB/s from the L2 with 4 cores): the threads wrote their counters into one shared cache line. (2) A run that was cut off after 120 s kept
going in the background and spoilt the next measurement; check `ps` first. Loading the model for every setting is slow, so switch settings inside one program.

## Idea 5: weave single fetches evenly between the loads (06:28), failed in the engine
weave.cpp: a stream with some computing per line runs at 16.4 GB/s per core when every line loaded is followed by one prefetch, and at 9.8 to 12.7 when loads and
prefetches come in rows of 4 to 64. The engine uses rows of 8. Built in (WEAVE in the engine copy), measured inside one program: 1 word 2.7 % slower, 2 words 3.6 %, 4 words 2.0 %.
So the small test did not contain what limits the engine.
**My model of the limit now.** A far fetch that finds the queue of 48 full waits in one of the 16 places between L1 and L2. The loads of lines that already arrived need the same places, so they wait
behind it. The core can look ahead only 512 instructions: with 1 word per piece that is about 64 lines, with 8 words about 15. 15 lines per 100 ns of waiting gives 22 us
per piece, and 22.8 was measured. If that is right, fetches must be held back so that the queue is never quite full.

## Idea 6: fetch by the clock, never fill the queue (06:36), failed
Like traffic control in a network: lines are asked for at a fixed pace just under what the memory gives, so that no fetch blocks the places between L1 and L2.
stream.cpp (real expert pieces from RAM, 4 cores, settings in turns, 13 rounds), us per 209 KB piece for 1 / 2 / 4 / 8 words, and a mix like a pass with 8 words:
as it is 13.7 / 14.4 / 16.5 / 20.8, mix 14.6. Paced at 80 to 140 lines per 1,024 ticks (12 to 20 GB/s): 17.4 to 17.6 / 17.4 to 17.6 / 18.5 to 19.8 / 24.7 to 26.9, mix 17.8 to 18.6.
Fetch tape switched off: 13.8 / 14.5 / 16.5 / 20.7, mix 14.5, so in this test the tape brings nothing over the hardware's own fetching. Reading the clock every 8 lines costs more than it saves, or my model is wrong.
What is left to win by perfect overlap is only 14.6 -> 13 us (11 % of the expert time with 8 words, nearly nothing with 1 word). Not worth more time.

## Idea 7: read deeper where more depends on it (06:33)
Every expert would be stored in layers of bits. How deep it is read follows from its squared weight, added up over the words of the pass and multiplied with the chance that a guess is kept.
Measured on 2,048 words (gates.cpp): the 16 weights of a word run from 0.46 down to 0.10 (literature) and 0.48 to 0.12 (agent text). For the same expected error, whole
bits from 2 to 6 save 0.22 to 0.28 of 4 bits with 1 word, 0.45 to 0.52 with 5 words, 0.54 to 0.64 with 8. Bits in layers lose about 0.1 to 0.25 of that again. That leaves only 3 to 5 % of a pass.
Not sent to the checker, because it is too small alone. It led to idea 8.

## Idea 8: the gate says how deep to read (06:35)
**Idea.** An expert is down x (silu(gate x) * (up x)). Read all gate rows first, exactly. Store up rows and down columns in layers of bits, one copy. Read each unit's up row to a depth of 0 to 6 layers that
follows from its exact gate and the expert's weight, summed over the words of the pass, and its down column to a depth that follows from the finished product. Hold the total error at the level of 4 bits everywhere.
**First numbers** (units.cpp, units.py: 64 words after 1,024, 9 layers, table of ideal quantizers). 27 to 30 % of the gates are above 0, 3 to 5 % above 1. Same calculated error with 1.95 to 2.01 bits (literature)
and 2.08 to 2.15 (agent text) per weight of up and down, nearly the same with 1, 2, 5 or 8 words per pass. That would be a third of the expert bytes, 19 to 27 % of a pass.
**Checker (06:37).** Parts exist: exact gate first, then loading only the vectors that matter (yes or no); layers of bits with a depth per channel from the real activation; squared expert weight summed over a pass.
Not found: joining them with a calculated error level. Not a completely new algorithm. The test with real weights decides whether it is worth going on.
Searcher 2 had nearly the same (S2-1) and got 3.07 bits for up and 2.14 for down with one budget per matrix. Mine is lower because the budget is shared over all experts of a layer, both matrices and the expert weights.
**Doubt before the test.** Our 4-bit file is rounded so that errors cancel along the input (GPTQ). Up rows can keep that at every depth, because a row has one depth. Down columns can't: the canceling runs across columns
that would now have different depths. That loss is not in the numbers above.
**Real weights (06:48, emu/nested.py, layer 3, 6 experts, 24,576 calibration words, 4,096 test words of general text).** Error of the expert's output as a share of its power:
| | bits up / down | all | from gate | from up | from down |
|---|---|---|---|---|---|
| our 4-bit file (4.25 with scales) | 4 / 4 | 0.0101 | 0.0022 | 0.0023 | 0.0057 |
| layers of bits, plain rounding | 2.54 / 2.40 | 0.0115 | 0.0022 | 0.0072 | 0.0048 |
| layers of bits, plain rounding | 2.03 / 1.93 | 0.0194 | 0.0022 | 0.0137 | 0.0094 |
| layers, errors cancelled at every depth | 2.54 / 2.42 | 0.0180 | | 0.0138 | 0.0049 |
Error cancelling helps at depth 1 and 2 (0.25 and 0.093 of the signal against 0.38 and 0.124) and harms from depth 3 on (0.041 against 0.037), because a finer code may only choose inside the coarse cell.
The 4-bit file has 0.0038 for up alone, plain layers at depth 4 have 0.0105: scales per 32 weights and cancelling are worth 0.7 bits, and layers of bits lose that.
**Estimate:** the same error needs about 2.6 to 2.85 bits instead of 4.25 for up and down. That is 20 % of the expert bytes, 12 to 16 % of a pass, before the extra work of putting bit layers together and before many small reads.
Parked: useful but not new in its parts. It would need a new quantizer and new kernels.
**Mistake.** My first run had the triangular matrix of the error cancelling the wrong way round, so nothing was cancelled. It showed because both rows of numbers were identical to four digits.

## Idea 1, second test (06:52): how long does a shared core stay shared? (stay.cpp, 45 s, all threads reading RAM, 20 ms sleep before each round)
| | wake-ups | shared after waking | stays shared: mean / median / 90 % | longer than 400 ms |
|---|---|---|---|---|
| nothing done | 654 | 142 (22 %) | 99 / 28 / 400 ms | 15 |
| repair: slowest thread naps 30 us, tries at 2, 4, 8 ... 32 ms | 653 | 137 (21 %) | 35 / 7 / 97 ms | 1 |
The repair works, but in a good hour the host repairs most pairs itself. Gain per answer now: 22 % x 64 ms x about 40 % speed = 6 ms, so nothing you would notice.
It only pays in hours when pairs stay for long. Open: what such an hour looks like. I repeat stay.cpp now and then.

## Idea 9: doubt sets the reading depth (06:50)
**Idea.** An error in the weights matters only where the next word is in doubt. Read words that the drafter is sure of with only the upper bits of every weight, doubtful words with all bits, both in one pass.
**Measured first (sens.py, original model).** Doubt = how far the output rows spread under the next word's distribution. Agent answers: 77 % of the words have a top word above 0.9, 65 % above 0.99. The same
expected KL needs 1.16 bits less per weight if no word goes more than 2 bits down, 0.60 with at most 1 bit down. Literature 0.40 and 0.19, general text 0.56 and 0.29.
**Checker (06:52).** Parts exist: codes split in upper and lower bits, coarse first and again in full when in doubt, errors matter most in doubt. Not found: choosing the big model's
precision before the pass from the drafter's confidence, and doubt as a factor in the sum per expert. "A new control for a known method."
**Quality test (doubt.cpp, real 4-bit codes with their lowest bit left out, layers 0 to 26, 300 words of agent answers, true doubt known in advance, coarse keys and values stay):**
| words read with 3 bits | bits per weight | KL | same first word |
|---|---|---|---|
| none | 4.00 | 0.0196 ± 0.0033 | 96.3 % |
| doubt below 0.001 of the mean | 3.58 | 0.0421 ± 0.0091 | 96.3 % |
| doubt below 0.01 | 3.47 | 0.0490 ± 0.0100 | 95.3 % |
| the same, read again if the top word is below 0.95 | 3.59 | 0.0452 ± 0.0071 | 94.3 % |
| all | 3.00 | 0.3317 ± 0.0514 | 87.3 % |
With 2 bits for all words the text falls apart (KL 6 to 16 on the first dozen words).
**Failed**, even with perfect knowledge of the doubt: 10 % fewer bits double the loss.
Where idea 9's loss comes from: with rereading, the easy words themselves add only 0.0011, but the doubtful words, although read with 4 bits, lose 0.0245 more, because the past they look at was written coarsely.

## Idea 10: let the hardware fetch on its own beyond the core's limit (07:03), failed
touch.cpp: touch the first 1 to 32 lines of each 4 KB page and look where the untouched lines are. After 1 to 4 lines only 5 to 9 % came by themselves, after 16 a third, after 32 half, all into the
core's own cache, none into the L3. Touched and extra lines together stay under the 16 GB/s of one core. The hardware's fetches use the same queue.

## Idea 11: keep hot weights in the memory lines that lie nearest (07:08), failed
Thought: with 12 memory channels on several chips, some lines could always be near (80 ns) and others far (140 ns). 2 MB pieces would hide that, because they mix all channels.
lines.cpp, 60,000 single lines, 8 rounds, 4 cores: 120 to 150 ns for nearly all, one group. Correlation of a line's latency between rounds 0.11, medians of three rounds 0.23. Nothing to choose from.

## Idea 12: let the machine search for its own best reading order (07:17), failed
Thought: the order of the lines in the file is free, so store the weights in whatever order this memory system reads fastest, found by a search instead of by theory.
walk.cpp gave the hint: one early touch of the next 4 KB page made a stream 5 to 7 % faster (63 -> 67 GB/s), touching pages 4 to 16 ahead 15 % slower (54). So order does matter.
orders.cpp: 256 random orders (1 to 16 pages at once, runs of 1 to 64 lines, own fetches 0 to 512 lines ahead, early page touches, up or down), the best 14 again in turns with the plain ones, 11 rounds:
plain sequential 66.4 GB/s, best found 69.9 (also sequential, fetches 40 lines ahead into the first cache), median of all orders 53, worst 38. The engine fetches 32 lines ahead in the same way.
**Plain order is already the best.** Many orders are 20 to 40 % slower, so a new layout must keep long sequential runs (idea 8 would have broken them).

## Idea 13: two roads at once (07:01), failed
Thought: some lines go straight into the first cache (non-temporal), the rest through the second one, so that the first kind takes no place in the second road. mix.cpp, 1 of 8 to 1 of 2 lines on the
direct road, 8 to 128 lines ahead: at best 64.9 GB/s with four cores against 71.4 with everything through the L2 (fetched 48 lines ahead) and 61.3 without own fetches. Both roads end in the same queue.
**Correction to idea 12:** the early touch of the next page (+5 to 7 % in walk.cpp) did not repeat in orders.cpp (64.9 against 66.4). Searcher 3 found the same (S3-10). There is no gain in it.

## Idea 8, one more variant (06:58), dropped
Rows stored in the main directions of the layer's inputs, so that any beginning of a row is usable: the coding gain is 0.41 bits in layer 3 and 0.38 in layer 5 (klt.py), but turning the inputs costs
about 4 MB per layer, 9 % more bytes with one word. Nothing left.

## Dropped by thinking only
Several passes shifted against each other; experts that are nearly as good and already loaded; a second, coarser copy in spare RAM; a small sketch of the rounding error; codebooks made by a hash; choosing guesses by
the experts they share (sums over 28 layers make all words cost nearly the same); hot weights in the shared cache (idea 3 and searcher 3's S3-12 show that nothing stays in it); reading a part from the SSD at the same time (3 against 60 GB/s, and it must be known in advance).

## Idea 1, third test (07:05 to 07:28): it works much better than I thought
**My mistake.** At 06:52 I called the gain "6 ms per answer". That test let one thread nap 30 us, had threads that slept 20 ms, and was made in a good minute. In the engine a shared core lasts for seconds.

**Procedure now (unshare.h).**
1. After every wait, and every 16 passes, all threads do 25 us of arithmetic at the same moment. Two or more below 72 % of the best speed ever seen, twice in a row, means a shared physical core. Costs 40 to 60 us.
2. The two slowest threads take turns: one sleeps 300 us while the others keep spinning, so the host has to place exactly that one again while it sees which cores are busy. Then test again.
   Up to 12 tries before an answer, 4 after a pass, with longer and longer pauses if it does not help.
3. Stop when all are apart. No rights, no host help, no pinning by the host needed. Not a bit of the answer changes.

**Which nap is best** (policy.cpp: all sleep 20 ms, wake up; only wake-ups with a shared core count; ways in turns; time shared in the following 300 ms of reading):
| way | 07:10, good minute (60 of 3,051 shared) | 07:13 (112 of 2,512) | 07:25, bad minute (248 of 288) |
|---|---|---|---|
| nothing | 42 ms | 178 | 278 |
| slowest naps 30 us | 23 | 59 | |
| two slowest in turns, 30 us | 49 | | |
| in turns, 100 us | | 26 | |
| **in turns, 300 us** | **0.7** | **5** | **175** |
| in turns, 1 ms | 6 | 8 | |
| both at once, 100 us | 51 | | |
| all at once, 100 us | 91 | | |
| control: the two fastest in turns, 300 us | | | 294 |
| control: both slow ones at once, 300 us | | | 291 |
| control: all at once, 300 us | | | 288 |
8 to 9 cases per way in the first column, 22 to 23 in the second, 49 to 50 in the third.

**In the engine, passes of 5 words** (answer.cpp, waits of 10 ms, only answers that start on a shared core, in turns; +- is the standard error):
| time | starts shared | passes | nothing | repair | undisturbed | cases |
|---|---|---|---|---|---|---|
| 07:15 (6 tries) | 4.9 % | 6 | 405 +- 11 ms | 354 +- 8 | 320 | 44 + 44 |
| 07:18 (12 tries) | 20.5 % | 6 | 448 +- 3 | 353 +- 4 | 325 to 329 | 78 + 77 |
| 07:20 | 5.7 % | 24 | 1,740 +- 41 | 1,369 +- 27 | 1,334 to 1,346 | 19 + 18 |
| 07:27, bad minute | 36.3 % | 6 | 452 +- 3 | 343 +- 4 | 341 | 63 + 63 |

**Real answers** (shared.cpp, drafter included, 5 short prompts, 64 words, 12.7 % of the starts shared): 47.2 tokens/s without and 61.7 with the repair (24 + 23 answers), reading the prompt 365 and 323 ms.

**The slow hours are explained, at least here.** At 07:26 a program that never sleeps read 40.8 GB/s for 1.5 s with two of its threads on one core 97 % of the time; at 06:59 it was 58.7.
**Checker, 07:22** (15 searches, also HPC, databases, games, patents): finding a shared core from inside is known, and so is avoiding or idling the slow processor. **Not found, for any kind of program:** sleeping on purpose and in
turns while the others spin, so that the host places that processor again, then testing and trying again. Forums, source code and patents were hard to search, so this is not proof.
**What it is not.** It recovers speed that a bad placement takes away. It does not go beyond a good placement.

## Idea 1 on other machines, and the average (07:31 to 07:42)
**Average over every answer, affected or not** (this container, real answers of 64 words, 50 ms pause before each, same prompt with and without): 48 +- 29 ms of 1,390 at 07:31 (17.6 % of the starts shared) and
8 +- 16 ms of 1,280 at 07:33 (8.3 %). At 07:38 and 07:41 only 1 of 1,800 waits ended on a shared core: no difference. So the average gain is 0 to 3.5 %, tests and naps included, and it is not clearly above the noise.
**Two other containers** (searchers 2 and 3, Xeon 2.10 GHz, model 207; mine is a newer Xeon at 2.30 GHz). First run with policy.cpp: every kind of nap helped a little on one, none on the other. Searcher 2 found the reason:
my test only saw that threads are slow, not why. Busy neighbours on the host look the same.
policy2.cpp therefore lets each thread run once more while our others are quiet. Fast then = two of ours share a core ("own"), still slow = "foreign". It counts GB/s from RAM in the following 300 ms:
| container | slow wake-ups: own / foreign | own: nothing | own: in turns | foreign: nothing | foreign: in turns | not slow |
|---|---|---|---|---|---|---|
| mine, 07:35 | 100 / 9 of 1,338 | 49.2 +- 1.4 (20) | **61.5 +- 0.4 (20)** | 48.6 (1) | 62.3 (2) | 62.2 |
| searcher 2, 07:37 | 21 / 177 of 208 | 44.7 +- 2.8 (4) | 49.7 +- 1.0 (5) | 52.1 +- 0.3 (35) | 48.5 +- 0.3 (36) | |
| searcher 2, 07:38 | 25 / 172 of 207 | 45.0 +- 3.4 (5) | 50.4 +- 0.6 (5) | 51.6 +- 0.4 (34) | 48.7 +- 0.4 (35) | 53.7 |
| searcher 3, 07:37 | 36 / 116 of 885 | 54.6 +- 1.0 (7) | 55.4 +- 0.5 (8) | 55.4 +- 0.3 (23) | 55.0 +- 0.5 (24) | 56.0 |
| searcher 3, 07:38 | 21 / 173 of 396 | 57.2 +- 0.4 (4) | 52.6 +- 1.0 (5) | 57.0 +- 0.3 (34) | 51.8 +- 0.4 (35) | 56.6 |
Controls on my container: two fastest in turns 48.1, all at once 49.8, both slow at once 56.6 (20 cases each). On the other two they were as good as or worse than "in turns".
**Result.** On my container the repair brings back all of the lost speed. On searcher 2's it seems to help in the few real cases (+5 GB/s, 9 and 10 cases), on searcher 3's it does nothing or costs 8 %, because useless naps take time.
**Changed after that:** unshare.h naps only when the cause is "own", waits longer after every failure and rests for a minute after five failures in a row. That limits the cost to about 15 ms per minute (calculated, not measured on those containers).
**Mistakes.** (1) "Slow" is not "shared": check the cause, not the sign. (2) One container is no proof: the first numbers looked like +30 % everywhere. (3) How often it happens changes from 0.1 % to 86 % of the wake-ups within minutes, so never compare runs, only switch within one.

## Where the ideas could work better than on our processors (07:45, thought through, not tested)
The user: an idea that is new counts, even if it brings nothing here.
| idea | why it failed or stayed small here | where it could pay |
|---|---|---|
| 1 nap in turns to be placed again (not found elsewhere) | works, but only while two of our threads share a core | any program limited by memory on rented machines without fixed cores: databases, builds, benchmarks. Not on GPUs, and not on machines that always give both halves of a core |
| 8 the gate says how deep to read (combination not found) | the core reads long runs only, scattered rows are 20 to 40 % slower; 12 to 16 % fewer bytes per pass | **probably the most useful one on GPUs, but its core is published (see below).** Experts that don't fit into the GPU and come over PCIe: the gate part stays on the GPU, up and down are sent only as deep as needed, about 33 to 39 % fewer bytes for those two. A GPU also reads scattered rows from its own memory with little loss. Needs a new quantizer; the gate must be finished before the rest is asked for |
| 7 depth by the squared router weight | saves 0.2 to 0.6 of 4 bits, a pass here is only half experts | the same PCIe case, where nearly all the time goes into experts: 5 to 16 % |
| 9 doubt sets the depth (new control for a known method) | easy words leave coarse keys and values behind, that doubles the loss | nowhere as it is, the loss does not depend on the hardware. If the easy words are computed again in the next full pass (cheap on a GPU) it turns into the known coarse guess with exact check |
| 5, 6 weave fetches in, fetch by the clock | the extra instructions cost more than the smoother queue brings | processors with weak automatic fetching (small ARM cores). Not on GPUs, where thousands of threads hide the waiting |
| 12 let the machine search its best order | plain order is already best | memory with a visible structure: several sockets, SSDs, GPU memory with scattered reads |
| 2, 11 hot weights in the nearest memory | all memory is equally far here | several sockets or memory of two kinds, where it is known |
| 3, 4, 10, 13 other roads around the core's queue | every road ends in the same queue of 48 lines | only processors with another queue design. Nothing on GPUs |

**Checker, 07:48, on idea 8 in the GPU form:** the core exists. Published: weights in the computer's RAM, sent to the GPU for each word, where the size of the real activation decides for each piece whether it comes in full, coarsely or not at all.
Not found: the same for experts, with the gate part of every expert staying on the GPU and a depth that follows from the exact gate and the squared router weight together, at a calculated error level.
So it is a new combination for mixtures of experts, not a new algorithm. A test would have to beat the published form, not plain loading of whole experts. Idea 1 stays the only one whose core was not found.
