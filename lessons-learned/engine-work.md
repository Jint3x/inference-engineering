# Changing an engine or writing one

From the work on MiniCPM5-15B-A2.5B in our containers since 2026-12-23: the [llama.cpp patch][lspeed],
[our own engine][engine], [40 published techniques][lib] tried on that engine, and two searches for a new algorithm, one around
[the weights][search] and one around [guessing][guess].
Newer notes are in project storage under `small-cpu-model/own-speedups/` and `custom-engine/`.

## Include an identical variant in every comparison

When two builds took turns, a second copy of the same build looked 2.6 to 7.9% faster than itself. Seven of the 20 library
techniques stayed within that range, so they count as no gain.

- **Do:** add the unchanged build as a control, and don't believe a gain smaller than the control's.
- **Do:** reset every setting before each variant. The first "no gain" results were void, because each variant had kept
  settings of the one before.
- **Do:** switch between the variants inside one running program. Two starts of the same program differ by up to 25%, and a gain
  that looked like 6% over 11 rounds was 0% this way.
  In llama.cpp, half-size router weights looked 3 to 7% faster in three of four pairs of runs, and gained nothing when both versions
  took turns within one process.
- **Do:** measure again against the newest version before handing a change over. Two gains measured at 19:30 were gone at 22:30, because
  another change had already taken them.
- **Do:** test on the machine it will run on. The same lighter drafter was 3 to 6% faster on one container and 2% slower over 40
  requests on another, where memory was slower. Asking for 8 lines at once in the fetch list was up to 2.5% faster on one and
  7 to 11% slower on another with the same processor model. Neither was taken in. Test such settings on two machines.
- **Do:** read a long prompt only once: after each answer, cut the stored tokens back to the prompt and start the next setting. Tool:
  `tools/look.cpp` in project storage, `small-cpu-model/custom-engine/`.
- **Do:** don't compile anything during a measurement. Speed fell to a fifth.
- **Confirmed.** More: [40 techniques][lib].

## Look at the time per part, at a realistic length

The engine as a whole waits for memory, but at long context one part didn't: attention over earlier text took 17 ms per token
after 7,000 tokens, for about 1 ms of arithmetic. In both engines, fixing that and the output layer brought more than most of the
planned techniques: 14 to 15% at 2,400 tokens and 25 to 53% at 5,600 in the library work (two rounds, so rough).

- **Do:** time each part at 5,000 to 8,000 tokens before choosing what to improve.
- **Do:** to find slow arithmetic that hides behind waiting for memory, run the same pass with all weights replaced by one block that
  stays in the cache. That showed sines and cosines being computed again for every head, which no normal profile had shown.
- **Confirmed.** More: [search for a new algorithm][search].

## A part timed alone looks faster than it is in the engine

A new layout for the small drafter (180 MB) took 4.7 ms instead of 8.5 in a loop of its own. In the whole engine there was no gain,
because the big model pushes the drafter's weights out of the cache between two drafts.

- **Do:** empty the cache before every timed call, by reading 160 MB of something else, and switch settings inside one program.
- **Confirmed.** Notes: project storage, `small-cpu-model/own-speedups/NOTES.md`.

## Different answers are not proof of a bug

Several harmless things change the last digits, and MiniCPM5 then picks other experts:

| Cause | What helped |
|---|---|
| threads add numbers in a changing order | adding whole numbers, which costs about 1% speed, or comparing with the spread of two unchanged runs (KL 0.02 to 0.19). Every path must do it: with AMX a second path still differed, so our engine left it out |
| one token and several tokens at once take different code paths | the same order of additions everywhere. Drafting then never changes an answer |
| a different cached beginning cuts the prompt elsewhere | compare answers from freshly started servers |

- **Do:** judge quality on fixed evaluation texts, not on whether two answers match. **Confirmed.** More: [llama.cpp patch][lspeed].

## Bad luck or a quality loss?

The task `parse-duration` failed four times in a row on the faster llama.cpp build, after it had been solved twice. It looked like damage from
the speedups. Unmodified llama.cpp then scored the 8,999 tokens of one failed answer and found them just as likely (mean log probability
-0.4513 against -0.4515). The model had thought in circles by itself.

- **Do:** let the unmodified build score a text that the changed build wrote. It takes 8 minutes and says more than repeating tasks.
- **Confirmed.** Tool: `tests/faithful.cpp` in the [llama.cpp patch][lspeed].

## Quality tests can miss the change

- `llama-perplexity` with its default batch doesn't use the new grouped attention. Test with `-b 512 -c 512`, and with `-ub 8`
  for the path that writes answers. **Confirmed.**
- Bits chosen on one kind of text cost quality on another. A mix of 3 to 6 bits kept agent and general text but lost on
  literature (KL 0.049 against 0.041). Test on text far from the calibration text. **Measured once.**
- Testing one matrix at a time says little: any tiny change flips a few experts, which alone costs KL 0.002 to 0.005. Swap about 7
  layers together. **Confirmed.**
- Calibrated rounding (GPTQ) can fit its sample too closely. For matrices with many columns the usual small damping gave an error of
  0.0024 on the sample and 0.0113 on new text. Damping of 0.4 to 2 gave 0.0080. Check on text it hasn't seen. **Confirmed.** In a smaller test 64 main directions plus a
  diagonal were better than the full statistics, which is a hint for our quantizer. **Measured once.**
- **Where the loss of our 4-bit file comes from:** about half through the keys and values of earlier words, and 29% through a different choice of
  experts. **Measured once**, on one text.
- **Check a "more accurate" copy on its own first.** Plain rounding to 6 bits had a KL of 0.024 and hardly helped as a reference. In keys and values its
  error was larger than that of our calibrated 4-bit file (-36.9 against -45.7 dB). With 8 bits outside the experts it was 0.006. **Confirmed** in the
  [cleaner test][clean].
- Make reference values in one piece. Ours were made in pieces of 4,096 tokens, which looked like a bug and cost an hour.

- **Any tiny change moves MiniCPM5's KL by about 0.001**, up or down. Equal variants gave 0.0405, 0.0408 and 0.0417 on the same text.
  One test can't show a loss of that size, so use several texts. On answers in agent conversations (480 places), even differences
  below 0.002 can't be told from chance. **Confirmed.**
- **The usual error margin is too small here.** Flipped experts carry on through the text, so neighbouring places aren't
  independent. Measure a harmless change, such as rounding to 12 bits, and use its effect as the yardstick. **Confirmed.**
- **Say which places count.** On tool results and user text the KL was 20 times higher than on answers (0.62 against 0.027), and it
  jumped with every change. Leave those places out. **Confirmed**, again in the [cleaner test][clean], where they hid a gain of 0.056 to 0.034.

## Reading memory faster

- **The CPU's own fetching ahead stops at every 4 KB.** Old keys and values, read in order from many places, came at 21 to 28 GB/s, and
  a plain read got 40 and more. Fetching 2 KB ahead by hand, one line at a time next to the work, made it 35% faster. Fetching
  4 KB in one burst brought almost nothing.
- **Reading four places at once depends on the pass.** In our engine it is 4 to 6% faster for one token per pass, and 3 to 6% slower
  from 3 tokens on.
- **Bigger prompt batches help only some engines.** 1,024 tokens instead of 512 gave our engine about 12%, and llama.cpp nothing.
- **Old keys in 8 bits with one scale per token lose quality**, because a few columns are much larger than the rest. Values in 8
  bits are fine but brought no speed. **Measured once.**
- **Tell the CPU early what it will read next.** Each core of our engine now keeps a list of the addresses it will read, across experts,
  layers and waits, and one cursor fetches along it, also while the core computes. That made whole answers 11 to 14% faster with
  guesses and 15 to 29% one token at a time, with identical results. On another container it was only 0 to 5%, so the gain depends
  on the machine.
- **Order the loops so that many sums advance in turns.** One long chain of dependent `vpdpbusd` steps ran at a third of the possible
  speed. Working on two rows of weights at once made attention 8% faster with 4 tokens per pass.
- **Predicting which experts come next doesn't help.** 73.5% of the guesses were right, and it was still 3 to 24% slower, because
  every core already waits for as many reads as it can.
- **The core is the limit, not the memory.** On two containers one core got 14 to 15.5 GB/s, because it can wait for only 30 to 40 lines of 64
  bytes at once and each takes 126 to 190 ns. Four cores add up almost fully, to 52 to 62 GB/s. Another order, several places at
  once, scattered blocks or other page sizes brought nothing or cost speed. Fewer bytes, more cores or a machine that answers
  faster would help. More: [streaming from memory][ram].
- **Nothing useful stays in the shared cache.** It is about 200 MB and twice as fast, but one pass reads 1.25 to 3 GB and pushes
  everything out.
- **Hours with only about 30 GB/s** have at least two causes: two of our processors on one core, or busy neighbours on the host. See [measuring](measuring.md#two-of-our-four-processors-can-share-one-core).
- The rest is **confirmed**, measured in turns.

## Loading a model from disk

Our engine now needs about 3 seconds instead of 16 to load 9 GB, with a file that holds the weights exactly as they lie in memory and 16
readers that fetch 4 MB pieces straight to their place. Most of the old time was copying and rearranging in one thread, not the disk.

- **Several big direct reads at once** give 3.4 to 4.0 GB/s, one ordinary reader 1.1. From 128 KB per read on, the order on the disk doesn't matter.
- **The first read after a container wakes up is very slow**, 0.04 to 0.16 GB/s, whatever the format. A speed test right then measures that.
  **Do:** read the files once before timing anything, and allow 1 to 2 minutes for the first load. A test with a limit of 100 seconds died there.
- **A program can look frozen after a wake-up.** One skipped through a 5 GB file with small reads and got 20 reads per second, 20 minutes without
  progress. Reading the whole file with 64 reads of 1 MB at once took 5 to 14 seconds.
- **Files from before the sleep stay slow.** After one full read they came at 0.67 GB/s, also the fourth time, and a fresh copy of the same file at
  3.0. **Do:** if a model is loaded again and again, write it once more after the wake-up:
  `dd if=F of=F.new bs=4M iflag=direct oflag=direct && mv F.new F`. Don't compare loading times without knowing when a file was written.
- **Copy a model out of project storage with 16 streams.** One stream got 21 MB/s, 8 got 107, 16 got 151 and 48 got 112. **Measured once.**
- **A disk format of our own isn't worth it.** Our reads are big, so the file system costs a few percent at most. The layout inside the file is what
  counts. On a real drive, write the whole model in one go with free space left. **Estimate** from published numbers.
- **Read into 2 MB pages.** The same reads gave 0.9 to 1.2 GB/s into normal pages and 2.8 to 3.2 into huge ones (`madvise` with `MADV_HUGEPAGE`).
- **A replay through `mmap` looked 6 times too fast**, because the file cache kept the pages. Throw them out after each read.
- **Half of the experts in memory would be enough** for agent text at about 1 ms per word, by a replay on two similar texts. Useful for a machine
  with 8 GB or a bigger model. **Guess** until it is built in.
- The rest is **confirmed**. It is in the engine's main version. A file from an engine with another layout is refused, so write it again after a
  layout change. More: [streaming from the SSD][ssd].

## Reading fewer weights costs quality

Tried on MiniCPM5 in our engine, with the KL to the original as the loss:

| Idea | Result |
|---|---|
| leave out the weakest experts of a token | dropping about 2.4 of 16 already costs KL 0.0075 |
| the same only where the model is sure of the word | no better: about 90% of the harm comes from later words that read back what was left out |
| add the left-out experts when another word loads them anyway | still KL 0.029 instead of 0.020 |
| skip quiet hidden units | saves at most 7% of all reading at a loss of 0.0017 to 0.011 |
| replace an expert by its average or a small linear map | explains only 2 to 6% of its output |
| keys and values in 4 bits | KL 0.038 to 0.066 instead of 0.026 |
| keys and values in 8 bits | 2 to 4% faster at 14,000 tokens, for a loss of about 0.001. Not taken |

- ik_llama.cpp's rule of leaving out up to 5% of the expert weight cost less there (0.0016), see [other engines][other].
- **Packing the 4-bit weights without loss saves 4.5% at most**, because the codes already hold 3.9 bits of information.
- **Do:** test with the damage carried on through a longer text. Tests of single words looked harmless.
- **Measured** on one or two texts each. More: [search for a new algorithm][search], [40 techniques][lib].

## Check early whether an idea already exists

Two threads searched for a new algorithm for a night. Every idea that worked turned out to be published in its main parts, one of them
in the same month. Carrying rounding errors through attention weights, for example, is known as systematic sampling. All ideas
and why they failed: [algorithm-ideas.md](algorithm-ideas.md).

- **Do:** search for the principle and not for your own name of it. **Confirmed.** Notes: project storage,
  `small-cpu-model/novelty-checks/`.

## Server habits that agents notice

- **Keep more than one conversation in memory.** A server that remembers only the last one makes two agents that take turns wait 9 to 20
  seconds per request. Parking the other conversation cuts that to 1.6 seconds, and to 0.5 with AMX, for 20 to 36 MB per 1,000 tokens.
- **Several conversations in one pass replace drafting.** Four requests together gave 40 to 41 tokens/s, one after another with drafting
  32 to 35, and both at once only 37 to 38.
- **Confirmed** for our engine. More: [40 techniques][lib].

## MiniCPM5 can't read or write `<s>` without a fix

`<s>` and `</s>` are its start and end tokens, but also an HTML tag and part of regular expressions such as `(?P<s>...)`. The tokenizer
turns them into the special tokens, so the model loses track, and an answer ends at `</s>`. Unmodified llama.cpp does it too.

| Seven small tasks, 28 answers | Right |
|---|---|
| as before | 5 |
| read as plain characters, writing the two tokens forbidden | 27 |
| read as plain characters, and written out when the model wants them | 28 |

- **Do:** use our newest builds, which have the fix. With any other llama.cpp build, `--logit-bias 0-1000 --logit-bias 1-1000` helps
  a little (9 of 14 right).
- The 25 office runs used a build without it. None of them contains these characters, so their results stand.
- **Confirmed.** Test: `tests/plain_s.py` in the [llama.cpp patch][lspeed].

## Drafting: check it against another engine

- **Give a drafter the block size it was trained with.** DSpark was trained on 7 tokens. Asked for 6, it gave 4.6 accepted tokens
  per pass on code instead of 5.3 to 5.5. It was noticed because llama.cpp gained far more from the same drafter.
- **Drafting pays less on models with experts.** Neighbouring tokens use other experts, so each extra token to check costs 16 to
  18 ms of about 60.
- **Most of a small drafter's cost was the full word list.** Cutting it to 40,960 of 130,560 words was the biggest part of going
  from 47 to 15 ms per draft.
- **A better estimate of how sure the drafter is pays off.** Its own confidence output is worse than the share of its best word (log loss
  0.42 against 0.30). In llama.cpp, using the share gave 1.7 to 4.4%. In our engine, combining its own confidence with how far its best word leads the other
  candidates gave 7.5% more speed in four rounds on requests that were not used for tuning.
- **Let the drafter look back over the newest part only.** In agent conversations of 4,000 to 16,000 tokens it guessed better with the
  newest 6,144 tokens (2.56 right in a row) than with everything (2.33), and answers came 6 to 10% faster on 6
  conversations. A second container got 16% on average on 8 others of 13,000 to 15,000 tokens (between -5 and +44%). **Confirmed.**
- **What is left to gain is small.** Knowing in advance which guesses are right would add 12 to 16%. More signals, using left-over guesses, and
  trees of guesses brought nothing in replays, and everything the engine already knows adds 1 to 2%. A better trained drafter would be the next step.
- **Replay a drafting rule from pass to pass.** An average over all places promised 3 to 6% for one rule, and the exact replay gave 1.5%.
- **Long copies are rare in agent work.** In the 25 office runs only 21% of the 82,498 written words stood in copies of earlier text,
  and 4% in long ones.
- **A rule that switches drafting off must be patient.** One bad guess or one slow moment had switched it off for too long.
- The rest is **confirmed**. More: [llama.cpp patch][lspeed], [search around guessing][guess].

## Traps that cost time

- A patch must be made against the version it was built on. One made from an older copy would have removed newer changes.
- A port number that a script had put together was above 65535, and the server ended without a visible message. Print its log.
- Two models at once don't fit in 15 GB, and a forgotten background run kills the next one. Look with `pgrep` first. Our engine holds
  10 GB, so even a numpy script next to it was enough to get a run killed at 01:05 on 2026-12-24.
- A full disk cut off a model file without an error. Check its size or read it back.
- A buffer sized for the experts was too small for the first, dense layer. It gave wrong results only with 1,024 tokens at a
  time. Test every layer type with the largest batch, and compare the model's inner states, not only the speed.
- `llama-quantize` picks Q5_K for some tensors by itself, and that has no fast kernel in our builds. Use a tensor type file.
- An environment variable that is set but empty still counts as set. Leave it out to switch something off.
- A fingerprint over the first 32 numbers of a block missed changes in the others, and an old copy was used. Mark data as changed where
  it is written. Asking the same question three times without drafting showed it.
- Don't name a setting `TEMP`: other programs read that variable as a folder.
- `--special` in llama-server breaks chat answers.
- Programs copied from project storage are no longer executable. Run `chmod +x`, or a script waits for a server that never starts.
- Look into a file before describing it. Notes said that our 4-bit model uses trellis codes, but only its last layer does.
- **Confirmed.** More: [our own engine][engine].

[lspeed]: https://github.com/Jint3x/inference-engineering/blob/f56c817/small-cpu-model/llama-cpp-speed/README.md
[engine]: https://github.com/Jint3x/inference-engineering/blob/92842db/small-cpu-model/custom-engine/README.md
[other]: https://github.com/Jint3x/inference-engineering/blob/affc83a/small-cpu-model/other-engines/README.md
[lib]: https://github.com/Jint3x/inference-engineering/blob/4794d9e/small-cpu-model/library-techniques/README.md
[search]: https://github.com/Jint3x/inference-engineering/blob/1047ab9/small-cpu-model/new-algorithm-search-weights/README.md
[guess]: https://github.com/Jint3x/inference-engineering/blob/9dca414/small-cpu-model/new-algorithm-search-guessing/README.md
[ram]: https://github.com/Jint3x/inference-engineering/blob/f1932d3/small-cpu-model/streaming-from-ram/README.md
[ssd]: https://github.com/Jint3x/inference-engineering/blob/42a1945/small-cpu-model/streaming-from-ssd/README.md
[clean]: https://github.com/Jint3x/inference-engineering/blob/15a8d77/small-cpu-model/cleaner-test/README.md
