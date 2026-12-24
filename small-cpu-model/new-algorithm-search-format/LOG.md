# Searcher 3: a storage format that streams faster from RAM and SSD

Started 2026-12-24 05:49 UTC. Thread "Discover new streaming algorithm, searcher 3". Newest entries at the bottom of each part.
Rule from the user: no ready techniques. Every idea goes to the checker thread before much work goes into it.

## Honest note on influence

Two short memory notes about earlier searches were shown to me automatically at the start (I did not open them). I saw one line on
dead ends there: leaving out weak experts, stand-ins for experts, and "3 bits first" had failed. I opened none of the listed files.

## Starting point, from the numbers

- One core can wait for only 30 to 40 lines of 64 bytes at once, and each takes 126 to 190 ns. So speed = lines under way / waiting time.
  Order and placement in RAM can't change either number. What a storage format can change is **how many lines a pass needs**.
- The weights can't be packed losslessly (4.5 %), so fewer lines means: read only what this token needs, at the accuracy it needs.
- Space is not scarce: 9 of 15 to 16 GB of RAM are used and the SSD has 60 GB free. Bytes read per pass are scarce.

## Ideas

All numbers below: MiniCPM5 layers 5, 14 and 22, an agent conversation of 4,608 words (`eval_c`), original weights, unless noted.

### S3-1 Priced lines (dropped 06:04 UTC, exists)

- **Idea:** store every matrix in layers of accuracy. Each line of 64 bytes has a price (time) and a value (error it removes for this
  word: router weight, size of the hidden unit, size of the weight column). A pass buys only lines above one common price.
- **Why it should work:** the 16 x 512 hidden units a word uses in a layer are very unequal. The top 10 % hold 84 to 91 % of the energy.
- **Computed, not built:** at the error of 4 bits everywhere, a free choice needs on average 1.5 to 1.9 bits for the last expert
  matrix, 2.0 to 2.4 for the first two (2.2 to 2.5 if every row is first read with 1 bit), 1.9 to 2.2 for all together. It stays
  that good for 2 and 4 words per pass.
- **Checker:** accuracy per expert from the router weight and per column from the size of the input are both published. Dropped,
  although it has the biggest saving of all so far (about half of the expert bytes, on paper, without the cost of finding out).

### S3-2 The prompt teaches the correction (dropped 06:08 UTC, exists)

- **Idea:** coarse weights in RAM, full weights on the SSD. While the prompt is read, each matrix passes by once anyway; keep the product of
  its coarse error with a small basis of the inputs seen in this conversation. The answer reads only coarse weights and that product.
- **Measured:** 128 directions from the last 1,000 words hold 65 to 72 % of the energy of later expert inputs, 256 hold 72 to 83 %.
  128 fixed directions from other text hold only 22 to 28 %. Per word the new part is 10 to 60 % (256 directions, layer 5).
  For the attention inputs one fixed direction holds nearly everything, so there is no gain there.
- **Checker:** a stored product with a basis of recent inputs, with the rest deciding what is read, is published. Searcher 2 sent
  the same idea a minute later. **Lesson:** two searchers with the same numbers arrive at the same ideas; send ideas early.

### S3-3 Spare RAM as bandwidth (dropped 06:08 UTC, exists)

- **Idea:** also store ready-made mixtures w1 cos(a) + w2 sin(a) of column pairs for 8 to 16 angles, and read one instead of two columns.
- **Computed:** half the bytes for 4 to 8 times the space, with a leftover error of 0.3 % (16 angles). Only useful with 1 or 2 words per pass.
- **Checker:** nearest stored direction plus ready-made product is published. Dropped.

### Mistakes so far

- The weight files are numbered from 0, not from 1. I fetched "6" (15 bytes, an error page) and lost 2 minutes.
- A quantizer in numpy for 4 experts x 3 widths did not end within 110 s in two processes at once. Use the C++ one (`gptq.h`).

### S3-4 Accurate past, coarse present (sent to the checker 06:17 UTC)

- **Idea:** write with coarse weights. Every 16 to 64 words, go over the newest words once more in bulk with accurate weights and overwrite
  their keys and values. In bulk many words share each weight they read, so cleaning costs few bytes per word. No word is checked or taken back.
- **Why it should work:** measured with the real 4-bit weights on `eval_a`, 4 x 512 words, 596 places (`code/clean.cpp`):

  | Past of each word | KL | Same first word |
  |---|---|---|
  | as coarse as the present (today) | 0.0453 ± 0.0030 | 88.9 % |
  | accurate up to the last multiple of 64 | 0.0362 ± 0.0020 | 89.8 % |
  | accurate, all earlier words | 0.0215 ± 0.0012 | 92.6 % |

  So half of the loss comes through the past, and mostly through the nearest words.
- **Checker:** cleaning the past between the turns of an agent is published. Cleaning it on a schedule inside an answer was **not found**. That form does not pay on one machine, see S3-14.

### S3-5 The conversation re-encodes the weights (sent to the checker 06:17 UTC)

- **Idea:** accurate master copy on the SSD, working copy in RAM. The experts a conversation uses most are rounded again, with fewer bits,
  so that the error is small on the inputs of this conversation. The SSD delivers them in big sequential reads while the prompt is read or the agent waits.
- **Measured** (`code/ctx.cpp`, layer 14, the 3 experts used 1st, 4th and 7th most, statistics from words 8 to 4,000, error on words 4,000 to 4,608):

  | Matrix | Bits | Rounded for general text | Rounded for this conversation |
  |---|---|---|---|
  | first two (gate, up) | 4 / 3 / 2 | -24.1 / -17.9 / -11.9 dB | -28.4 / -22.2 / -16.1 dB |
  | last (down) | 4 / 3 / 2 | -19.8 / -13.7 / -7.7 dB | -23.5 / -17.3 / -11.4 dB |

  About 4 dB, worth 0.65 bits per weight. 3 bits for the conversation stay 2 to 2.5 dB worse than 4 bits for general text.
- **Weak point:** the general rounding here had only 52 to 141 words per expert to learn from, so its numbers may be too bad. To check against the real 4-bit file.
- **Checker (06:20 UTC):** S3-4 exists between the turns of an agent; only the schedule inside an answer would be new. S3-5 exists, and searcher 2 had it
  minutes earlier. Both dropped. The real 4-bit file has -24.8 dB (first two) and -21.5 dB (last) on the same experts, so against it the
  conversation is worth 3.6 and 2.0 dB at 4 bits, about 0.5 bits, not 0.65. **Lesson:** compare with the real file from the start.
- **Later result for S3-4:** accurate past up to the last multiple of 16: KL 0.0312 ± 0.0019 (the same run gave 0.0453 for the coarse past).

### S3-6 Two coarse copies with opposite errors, in turns (dropped by me 06:27 UTC, too small)

- **Idea:** store two coarse copies A = W + E and B = W - E. One word reads A, the next reads B. The prompt reads both, whose mean is accurate. Errors in
  the keys and values of neighbouring words then point in opposite directions and should cancel when attention averages over them. Costs space, not reads.
- **Measured** (`eval_a`, 4 x 512 words, 4-bit errors): always A 0.0453, always B 0.0509, in turns 0.0422 ± 0.0027. That is 12 % below the mean of both, worth 0.09 bits.
- **Why it fails:** attention mostly takes from few near words and averages little, so little cancels.
- Not sent to the checker.

### Change of direction (06:30 UTC)

The checker pointed out that both searchers keep ending at "use the conversation to get by with fewer bits". New starting point: a pass takes longer
than a plain read of its bytes (25.4 against 21.4 ms with 1 word, 78.9 against 51.3 ms with 8). Where do these 4 to 28 ms go, and can the order remove them without touching a single bit of the answer?

### S3-7 Counter-rhythm: alternate reading-heavy and computing-heavy pieces (sent to the checker 06:31 UTC)

- **Starting numbers** (`code/cm.cpp`, one piece = 32 hidden units of an expert = 104 KB, four cores busy, microseconds per piece and core):

  | Words that share the expert | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | real, weights in RAM | 9.1 | 9.7 | 10.1 | 11.5 | 12.7 | 13.7 | 14.6 | 15.2 |
  | computing only, weights in L2 | 3.5 | 4.9 | 5.8 | 6.9 | 9.2 | 9.4 | 10.7 | 12.0 |
  | reading only | 7.9 | 7.9 | 7.9 | 7.9 | 7.9 | 7.9 | 7.9 | 7.9 |

- **Idea:** pieces with 1 to 4 words wait for the RAM, pieces with 5 to 8 words keep the RAM waiting. Order them so that they alternate, and let the fetching
  run ahead by a planned amount, up to what the L2 cache holds. Then a pass costs the longer of both sums, not the sum of the longer ones. Exact to the bit.
- **On paper** (recorded expert choices, agent / mixed text): expert time with 8 words 48.3 to 35.7 / 45.6 to 33.0 ms, with 4 words 32.7 to 26.4 / 31.2 to 24.9, with 2 words 22.5 to 19.1.
- Today's fetch list looks at most 256 lines (16 KB) ahead, so it can't use this.
- Baseline passes on this container after 2,000 words: 27.2, 36.8, 52.5 and 87.1 ms for 1, 2, 4 and 8 words.
- **Checker (06:29 UTC):** ordering experts at run time by how many words share them, pairing heavy and light ones, is published. Only the place (L2 of a core) and
  the planned fetch distance were not found. Searcher 1 saw the same gap and handed it to me.
- **Tested anyway** (`code/rhythm.cpp`, recorded choices, 40 rounds in turns, expert pieces only, against today's order): alternating 9.8 to 13 % **slower** with 8 and 4 words, 8 to 10 %
  slower with 1 word, for 4,096 to 12,000 lines ahead. A plain read is only 13 % (8 words), 6 % (4) and 0 % (1) faster than today. **Dropped.**
- **Why it fails:** running far ahead costs more than it wins, and every thread reading a quarter of every expert is 6 to 7 % slower than each thread taking its own experts.
- **Mistake:** my paper estimate (20 to 25 %) added up times of an artificial run where all pieces had the same number of words. The real mix loses only 6 to 13 %.
- **Side result** (`code/phases.cpp`, clock at every step, 8 words, 76.9 ms, 56 experts per layer): expert pieces 51.9 ms, router 1.2, shared expert 1.5, layer 0 0.8, choosing 0.3, waiting 0.5, adding up 0.15.
  So nothing is hidden outside the expert pieces and the attention (about 20 ms).

### S3-8 Guessed words leave the pass half-way (sent to the checker 06:45 UTC)

- **Idea:** each guessed word brings its own experts, about 200 MB per word. After the first wrong guess the rest of the pass is worthless, but is still read through all
  layers. After some layers, a small readout of the big model's unfinished states says whether the next guess still looks right. Words that can hardly be reached any more leave
  the pass, and the experts only they needed are never fetched. The answer stays exact, a wrong decision only costs speed.
- **To measure:** how many places lie after a wrong guess, how early the unfinished states show it, and how many bytes that saves.
- **Checker (06:43 UTC):** exists, also tested with mixture of experts. A measurement of our own model from an earlier round: the big model's state tells right from wrong guesses no better than
  the drafter's own confidence until layer 21 (0.82 to 0.85), and well only after layer 25 (0.915). **Dropped** without a test. **Learned:** this model decides in its last five layers.

### S3-9 Store what experts have in common only once (dropped by me 06:55 UTC, nothing in common)

- **Idea:** if rows of different experts resemble each other, keep reference rows in the shared cache and only the difference in RAM.
- **Measured** (`code/red.py`, 512 random rows against all 81,920 of a layer, original weights): the most similar other row has a cosine of 0.10 to 0.12 in layer 3 and 0.12 to 0.15 in layer 14.
  Chance alone gives about 0.10. The best 16 rows together explain 12 to 17 % of a row's energy, worth at most 0.1 bits per weight, for 16 extra row numbers. **Fails.**
  The run was cut off at 110 s before layer 25.

### S3-10 Look up page addresses ahead of the stream (dropped by me 07:00 UTC, no gap there)

- **Idea:** every 4 KB the stream enters a new page. If the host backs our memory with small pages, all fetches to a new page wait for one address look-up. A format could
  spread the page changes evenly, or ask for one line of a later page early.
- **Measured** (`code/walk.cpp`, 9 rounds in turns, 192 MB per core): lines in a row 14.6 GB/s with one core and 54.5 with four; looking up 3 or 8 pages ahead 12.7 to 12.9 and 48 to 49;
  16 pages in turn 13.7 to 14.0 and 52. **Fails:** nothing waits for page look-ups, and extra look-ups cost speed.

### S3-11 Take the loss out of the choice of experts (dropped by me 07:12 UTC, does not pay)

- **Question:** rounded weights lead to a few other experts. If much loss comes from there, repairing only the choice would allow fewer bits everywhere.
- **Measured** (`code/route.cpp`, `eval_a`, 4 x 512 words, 596 places, real 4-bit weights). 94.9 % of the experts are the same as in the exact model.

  | Choice of experts | KL | Same first word |
  |---|---|---|
  | own (today) | 0.0453 ± 0.0030 | 88.9 % |
  | choices and shares of the exact model | 0.0321 ± 0.0019 | 90.3 % |
  | own, but experts near the border count partly (18.3 instead of 16 read) | 0.0431 ± 0.0026 | 89.3 % |

- So 29 % of the loss goes through the router, worth about 0.25 bits per weight. But the only cheap repair I found reads 14 % more to win 5 %. **Fails.**
- **Warning for others:** after the pause at 06:27 the container's disk was cold again. One program that skips through a file with small reads got 20 reads per second and looked
  frozen for 20 minutes. Reading the whole files first with 64 reads of 1 MB at once took 5 to 14 s each (0.5 to 0.8 GB/s). `code/load.py` does it.

### Where a gain can come from at all (07:15 UTC)

Time per word = weights touched x bits per weight / words per pass / bytes per second. All four are covered by published families: which weights matter for this word (S3-1), bits
(the rounding here is within about 0.3 to 0.5 bits of the theoretical limit), words per pass (guessing), and bytes per second (fixed by the core's queue). What is left is a fifth factor: using a line twice while it is
still in a cache. The shared cache is twice as fast as the RAM, but a pass pushes everything through it.

### S3-12 Coloured lines: keep the stream out of a part of the shared cache

- **Idea:** where a line may lie in the cache is fixed by its address (bits 6 to 16). If in every 4 KB page the lines 0 to 47 hold weights that stream through and the lines 48 to 63 hold weights
  that every pass needs, the stream can never push out the second kind, because it never touches their places. The format interleaves both kinds inside every page, so it needs no rights and no large pages.
- **On paper:** a quarter of a 260 MB cache is 65 MB per pass at 100 instead of 55 GB/s, 0.5 to 0.9 ms of 25. Small, but it would be the first way to keep anything in the shared cache.
- **Measured** (`code/colour.cpp`, 5 rounds, 4 cores; the hot part is read 3 times, then 1.2 GB stream by, then it is read again). After the stream the hot part comes back at 36 to 49 GB/s, with
  or without colours, which is the speed of the RAM. Tried: lines 48 to 63 or 32 to 63 of each 4 KB page, and the last quarter or half of each 128 KB. **Fails:** the place in this cache does not follow the
  address bits we control. Two more drawbacks: reading only 16 of 64 lines of a page drops to 16 to 19 GB/s, and even an immediate second read reached only 40 to 81 GB/s in this hour,
  not the 95 to 109 from the brief. Not sent to the checker.

### S3-13 Second look: read everything coarsely, then finer only where it matters (checker 07:04 UTC: the core exists)

- **Idea:** S3-1 with a real first step. Every row of a chosen expert is read with 1 or 2 bits. The result says how large each hidden unit gets. Then more layers of bits are bought, each line only
  if it lowers the error of the output enough. The score uses the slope of the unit, its partner row and the size of its column in the last matrix. One threshold holds for all experts, words and matrices.
- **Checker:** a first coarse look followed by finer reading by effect is published. Not found: the full score, one common threshold over experts, words and matrices, and an own price for the SSD.
  Those are details, so it is **closed as a discovery**.
- **Measured anyway, because the saving was the largest of all ideas** (`code/look2.cpp`, `eval_a`, 4 x 512 words, 596 places, one word per pass; attention and the shared expert stay at 4 bits):

  | Setting | Bits, first two matrices | Bits, last matrix | KL | Same first word |
  |---|---|---|---|---|
  | today, 4 bits everywhere | 4 | 4 | 0.0453 ± 0.0030 | 88.9 % |
  | first look 2 bits | 2.54 | 1.88 | 0.0447 ± 0.0026 | 89.3 % |
  | first look 1 bit | 2.24 | 2.03 | 0.0543 ± 0.0031 | 88.1 % |
  | first look 1 bit, twice the error allowed | 1.87 | 1.60 | 0.0749 ± 0.0041 | 85.2 % |

- **Reading:** with a 2-bit first look about 2.3 bits per expert weight lose nothing measurable. That is 42 % fewer expert bytes.
- **Why this is too good:** it is a simulation. The error of b bits is the real 4-bit error times 2^(4-b), and nobody has a file whose layers are that good. Searcher 1 found that layers cost about 0.7 bits more, which
  leaves 2.6 to 2.85 instead of 4.25 bits, or 12 to 16 % of a pass. Unpacking layers and reading short runs of lines (20 to 40 % slower) come on top. One text, one run, never built.

### S3-14 Doubtful words coarse, cleaned up in bulk (dropped by me 07:10 UTC, computed only)

- **Idea:** S3-4 with a better schedule. Read coarsely when the next word is clear, and redo the past accurately every 16 words in one pass, so coarse words don't pile up.
- **Computed:** 16 words at once touch so many experts that the clean-up reads about 3.7 GB, or 0.23 GB per word. Reading coarsely saves about 0.24 GB per word. **Does not pay.**

### S3-15 Lower bits times what is new in the input (sent to the checker 07:13 UTC, not found for weights, but worth only about 1 %)

- **Where it comes from:** S3-13 suffers from the loss in layers. Rounding with cancelling (each column makes up for the errors of earlier ones) is made for one depth. More bits on top don't fit it.
- **Idea:** the visible error of a row is $e = U^{-1} r$, where $r$ are the small local rounding errors and $U$ comes only from the statistics of the input, $H = L L^T$, $U = \mathrm{diag}(L)^{-1} L^T$. So store $r$ in the
  further layers instead of the weights, and compute $y = W_{base}\,x + r\,x'$ with $x' = U^{-T} x$, the part of each input value that the others can't predict. Every depth should then be nearly as good
  as a rounding made for exactly that depth, in any pattern of rows and columns.
- **Checker (07:14 UTC, short check):** a base times $x$ plus local errors times a decorrelated $x'$ was **not found for weights**. The principle exists in audio coding, and codes that are good at several depths
  exist with all bits in the domain of the weights. Its hint that $x'$ of the last matrix needs a table per expert was right.
- **Checker (07:22 UTC, deep check, 10 searches):** still not found for weights, neither with the full triangle nor with the small table below. The formula for $e$ is published too, but used only while rounding, not at run time.
  Patent claims were not read, and "not found" is no proof. A fair wording: a known principle from audio coding, not found for model weights.
- **Second step, a small table:** $x'$ first needed a triangle of 2048 x 2048 numbers per layer, 59 MB per pass at 8 bits, more than the idea saves with one word. If $H$ is replaced by its 64 strongest directions plus a
  diagonal, $x'_i = x_i - v_i \cdot s$ with a running sum $s$ of 64 numbers. The table shrinks to 2 x 64 x 2048 numbers per layer, 7 MB per pass.
- **Measured** (`code/inno3.cpp`, two experts each in layers 5 and 14, statistics from 24,576 words of calibration texts, tested on the agent conversation, error of the output in dB, lower is better; one bit is 6 dB):

  | First matrix | Layer 5: 2 bits | 3 bits | 4 bits | Layer 14: 2 bits | 3 bits | 4 bits |
  |---|---|---|---|---|---|---|
  | made for this depth, 64 directions | -11.1 | -16.7 | -22.6 | -12.5 | -18.2 | -24.1 |
  | plain rounding in layers | -9.5 | -15.6 | -21.9 | -10.9 | -17.1 | -23.3 |
  | cancelling at 4 bits, upper bits read first | -9.6 | -15.8 | -22.3 | -10.9 | -17.2 | -23.8 |
  | new, full triangle | -9.8 | -16.0 | -22.2 | -11.3 | -17.3 | -23.6 |
  | **new, 64 directions** | -10.2 | -16.3 | -22.5 | -11.8 | -17.9 | -24.0 |

- **What works:** the small table is even better than the full one, because it learns less by heart. The new format beats plain layers at every depth, by 0.6 to 0.9 dB. A different depth per column, chosen for every word, works too:
  -17.7 dB with 2.5 bits on average, against -16.9 for plain layers with the same choice.
- **Why it does not pay:** 0.6 to 0.9 dB are only 0.10 to 0.15 bits. That saves 12 to 18 MB per pass with one word and 40 to 60 MB with eight, minus 7 MB for the table, so about 1 % of 1.25 to 3 GB. The second product costs extra
  computing, which I did not measure. In the last matrix the format is 0.1 to 0.3 dB worse than plain layers even at its best.
- **The deeper reason:** the format can only keep what cancelling brings, and with statistics from other texts that is 1.6 dB at 2 bits and 0.7 to 0.8 dB at 4 bits here. In a model where the inputs depend on each other more strongly
  the same format would bring more.
- **Side result for the quantizer:** 64 directions plus a diagonal gave a better 4-bit rounding than the full statistics (first matrix 0.3 dB, last matrix with 4 directions 1.3 to 1.5 dB).
  In the last matrix plain rounding was another 0.1 to 0.3 dB better. So there the usual cancelling learned its texts by heart, with 1,250 to 3,700 words per expert. Four experts, damping 0.03 of the mean, one test conversation.
  Worth a check in the real quantizer, because it costs nothing at run time.
- **Mistakes:** (1) the first version (not kept here) made the layers with bell-curve levels and took its statistics from two short texts. There even normal cancelling lost to plain rounding, so the test could not show
  anything. Check first that the known method wins in the test. (2) The second version (not kept here) used the first half of the same conversation for the statistics and showed 1.2 to 1.8 dB. With other texts half of that was left.
  (3) At 07:20 UTC I had already written this idea off because of the large table. The checker's "not found" made me look again, and the table could be 8 times smaller.

## Conclusion (07:30 UTC)

**No new algorithm that makes streaming clearly faster.** Fifteen ideas:

- **Published, at least in their core:** S3-1, 2, 3, 5, 7, 8 and 13, and one of the two forms of S3-4. The other form did not pay (S3-14).
- **Failed on numbers before I asked the checker:** S3-6, 9, 10, 11, 12 and 14. It looked at them later, see the table in the last part.
- **Known principle from audio coding, not found for model weights, works, but too small:** S3-15, about 1 % of a pass.

What the failures have in common:

1. **Order and placement can't help.** The core's queue sets the speed, and plain order already reaches it (S3-7, 10, 12). Nothing stays in the shared cache while a pass streams through.
2. **Fewer bytes is the only lever, and it is worth less than it looks.** Searcher 2 found that a piece takes the longer of reading alone and computing alone plus about 2.5 ns per line. So bits help much only
   while reading is the longer one, with one or two words per pass.
3. **Every repair has to be read too.** S3-11, 14 and 15 all work, and all cost a large part of what they save. A repair pays only if it is small and shared by many experts or many words.
4. **What is unequal is the use, not the weights.** Experts have nothing in common (S3-9), but 10 % of the hidden units hold 84 to 91 % of the energy (S3-1). Every large saving came from there, and that is where the published methods are too.

**Best lead for the engine, though not new:** S3-13. Before building it, make a real file in layers and repeat the KL test with it, because the simulation leaves out the loss from layers.

**Honest note:** the ideas and this conclusion were finished before I opened any earlier notes. When I prepared the GitHub folder afterwards, I read the first 40 lines of `streaming-from-ram/README.md` for its layout. They hold measurements of the RAM.

## Where these ideas might work better (07:45 UTC, reasoning only, nothing tested)

The user said that a new idea counts even if it brings nothing on our CPUs, because it may work on GPUs or elsewhere. Two ideas have a form that the checker did not find: S3-4/S3-14 (cleaning the past inside an answer)
and S3-15. S3-6, 9, 10, 11 and 12 had failed before I asked, so they went to the checker now.

**Checker (07:45 UTC, one to three searches each, so "not found" is weak, except for the first):**

| Idea | Verdict |
|---|---|
| S3-4 with a second device that keeps repairing the newest words during the same answer, while no word is checked, taken back or waited for (18 searches in all, most of them here) | **not found as a whole**, its parts exist: a new combination, not a completely new algorithm |
| S3-6 two copies with opposite errors, in turns from word to word | **not found**. Cancelling errors inside one copy is known |
| S3-9 common parts of experts | exists |
| S3-10 page look-ups | asking early exists, a file order that spreads the page changes evenly was **not found** (least well searched) |
| S3-11 choice of experts | training only the router exists, extra experts near the border with partial weight as a repair for rounding were **not found** |
| S3-12 coloured lines | exists, doing it inside every page is only a variant |

So five of the fifteen ideas (4 with its schedule in 14, 6, 10, 11 and 15) have a form that was not found, and none of these forms pays on our CPUs.

What is different on a GPU: it has far more arithmetic per byte read (a T4 reads about 320 GB/s), and it often sits beside a much slower memory (about 12 GB/s to the computer's RAM). Extra computing is nearly free, irregular reading is
expensive, and with two GPUs one of them is often idle while a single conversation is written.

### S3-4/S3-14 Clean the past in bulk: a second GPU as the cleaner

- **Here** it fails because the clean-up shares the memory with the writing: 0.23 GB per word against 0.24 GB saved.
- **With two GPUs** the clean-up costs the writer nothing. The first GPU writes with 4-bit weights. The second holds a more accurate copy (6 bits, about 12 GB, fits a T4), goes over the newest 16 words in one pass and sends back their keys
  and values, which are small. At 4 bits such a pass reads 3.7 GB, at 6 bits about 5.5 GB, or 17 ms at 320 GB/s. Sixteen words of writing take about 40 to 60 ms. So the cleaner keeps up.
- **What it could bring:** at the same speed KL 0.0312 instead of 0.0453, about 30 % less loss. That was measured with an exact past, so 6 bits will give a little less.
- **Against it:** the second GPU could also check guessed words with the accurate copy, which gives the full quality and more speed. The cleaner is better only where guessing works badly or the second device is slow or far away,
  because the writer never waits for it and never takes a word back.
- **Models without experts:** there 64 words share every weight, so a clean-up costs only 2 to 3 % of the reading, and the loss it removes is worth about 4 % (0.16 bits). A small gain even on one device.

### S3-15 Lower bits times what is new in the input: two kinds of memory

- **The gain is a property of the model, not of the machine:** 0.10 to 0.15 bits in the first two matrices, which is about 2 % of the expert bytes at 4 bits and about 4 % at 2 bits. A GPU does not change that, but three costs shrink:
  the second product is nearly free, the table for $x'$ is shared by all words of a batch, and the running sum can go in blocks of 64 columns.
- **Better places:**
  1. *Upper bits in fast memory, lower bits in slow memory* (GPU and RAM, or RAM and SSD). The upper bits alone are a good model, 0.7 to 0.9 dB better than those of plain layers. The lower bits come if there is time, in any order, and
     a missing block never spoils the others. The same file could guess with the upper bits and check with all of them.
  2. *Very few bits.* The advantage is largest at 2 bits and nearly gone at 4 bits against a file that was cancelled at 4 bits.
  3. *Models whose inputs depend on each other more.* The format keeps what cancelling brings. Here that is only 1.6 dB. A quick test for another model: compare plain and cancelling rounding on texts that were not in the statistics.
  4. *Chips that compute bit by bit,* where a further bit is a second product anyway.

### The others

| Idea | Where it might work better | Against it |
|---|---|---|
| S3-13 coarse look, then finer (core published) | A model that does not fit the GPU: 2 bits of everything in the GPU, finer bits in the RAM. A model with 35 billion weights needs 19 GB at 4.25 bits, but 10 GB at 2.25, so one T4 would do | Roughly 100 to 200 MB of finer bits per word take 9 to 16 ms over the bus, more than the rest of the pass |
| S3-11 choice of experts | Repair the choice while preparing the file, by training only the router against the exact model on a GPU. Costs nothing at run time, at most 0.25 bits to win | Needs training. Nobody knows how much of the 29 % can be won back |
| S3-9 common parts of experts | Models whose experts began as copies of one part, or several fine-tuned versions of one model on one machine | Not in this model |
| S3-12 coloured lines | The private L2 cache, where the place follows the address directly if pages are large, or simple chips whose shared cache does not mix addresses | Useless on GPUs, whose fast memory is managed by the program anyway |
| S3-10 page look-ups ahead | Machines without large pages, or a model read directly from a mapped file | With large pages nothing waits |
| S3-6 opposite errors in turns | Nowhere that I can see: twice the space for 0.09 bits, and space is scarcer on a GPU | |

**If one test should follow on GPUs:** the cleaner on the second T4. It needs no new weight format, uses a GPU that is otherwise idle, and its effect on quality is already measured. It must be compared with the accurate copy checking guessed words, otherwise nobody can tell if it is useful. The next one would be S3-15 at 2 bits on another model.
