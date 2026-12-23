# Changing an engine or writing one

From three pieces of work on MiniCPM5-15B-A2.5B in our containers on 2026-12-23: the llama.cpp patch,
[our own engine][engine], and known techniques from a library tried on that engine. The last one is not on GitHub yet, its
notes are in project storage under `small-cpu-model/library-techniques/`.

## Include an identical variant in every comparison

When two builds took turns, a second copy of the same build looked 2.6 to 7.9% faster than itself. Seven of the 20 library
techniques stayed within that range, so they count as no gain.

- **Do:** add the unchanged build as a control, and don't believe a gain smaller than the control's.
- **Do:** reset every setting before each variant. The first "no gain" results were void, because each variant had kept
  settings of the one before.
- **Confirmed.** Notes: `library-techniques/NOTES.md`.

## Look at the time per part, at a realistic length

The engine as a whole waits for memory, but at long context one part didn't: attention over earlier text took 17 ms per token
after 7,000 tokens, for about 1 ms of arithmetic. In both engines, fixing that and the output layer brought more than most of the
planned techniques: 14 to 15% at 2,400 tokens and 25 to 53% at 5,600 in the library work (two rounds, so rough).

- **Do:** time each part at 5,000 to 8,000 tokens before choosing what to improve. **Confirmed.**

## Different answers are not proof of a bug

Several harmless things change the last digits, and MiniCPM5 then picks other experts:

| Cause | What helped |
|---|---|
| threads add numbers in a changing order | adding whole numbers, or comparing with the spread of two unchanged runs (KL 0.02 to 0.19) |
| one token and several tokens at once take different code paths | the same order of additions everywhere. Drafting then never changes an answer |
| a different cached beginning cuts the prompt elsewhere | compare answers from freshly started servers |

- **Do:** judge quality on fixed evaluation texts, not on whether two answers match. **Confirmed.** More: [llama.cpp patch][lspeed].

## Quality tests can miss the change

- `llama-perplexity` with its default batch doesn't use the new grouped attention. Test with `-b 512 -c 512`, and with `-ub 8`
  for the path that writes answers. **Confirmed.**
- Bits chosen on one kind of text cost quality on another. A mix of 3 to 6 bits kept agent and general text but lost on
  literature (KL 0.049 against 0.041). Test on text far from the calibration text. **Measured once.**
- Testing one matrix at a time says little: any tiny change flips a few experts, which alone costs KL 0.002 to 0.005. Swap about 7
  layers together. **Confirmed.**
- Make reference values in one piece. Ours were made in pieces of 4,096 tokens, which looked like a bug and cost an hour.

- **Any tiny change moves MiniCPM5's KL by about 0.001**, up or down. Equal variants gave 0.0405, 0.0408 and 0.0417 on the same text.
  One test can't show a loss of that size, so use several texts. On answers in agent conversations (480 places), even differences
  below 0.002 can't be told from chance. **Confirmed.**
- **The usual error margin is too small here.** Flipped experts carry on through the text, so neighbouring places aren't
  independent. Measure a harmless change, such as rounding to 12 bits, and use its effect as the yardstick. **Confirmed.**
- **Say which places count.** On tool results and user text the KL was 20 times higher than on answers (0.62 against 0.027), and it
  jumped with every change. Leave those places out. **Confirmed.**

## Reading memory faster

- **The CPU's own fetching ahead stops at every 4 KB.** Old keys and values, read in order from many places, came at 21 to 28 GB/s, and
  a plain read got 40 and more. Fetching 2 KB ahead by hand, one line at a time next to the work, made it 35% faster. Fetching
  4 KB in one burst brought almost nothing.
- **Reading four places at once depends on the pass.** In our engine it is 4 to 6% faster for one token per pass, and 3 to 6% slower
  from 3 tokens on.
- **Bigger prompt batches help only some engines.** 1,024 tokens instead of 512 gave our engine about 12%, and llama.cpp nothing.
- **Old keys in 8 bits with one scale per token lose quality**, because a few columns are much larger than the rest. Values in 8
  bits are fine but brought no speed. **Measured once.**
- The rest is **confirmed**, measured in turns.

## Check early whether an idea already exists

Five ideas for a new algorithm were looked up before much was built, and the main parts of all five had been published.
One was carrying rounding errors through attention weights, which is known under
another name, systematic sampling.

- **Do:** search for the principle and not for your own name of it. **Confirmed.** Notes: project storage,
  `small-cpu-model/novelty-checks/`.

## Drafting: check it against another engine

- **Give a drafter the block size it was trained with.** DSpark was trained on 7 tokens. Asked for 6, it gave 4.6 accepted tokens
  per pass on code instead of 5.3 to 5.5. It was noticed because llama.cpp gained far more from the same drafter.
- **Drafting pays less on models with experts.** Neighbouring tokens use other experts, so each extra token to check costs 16 to
  18 ms of about 60.
- **Most of a small drafter's cost was the full word list.** Cutting it to 40,960 of 130,560 words was the biggest part of going
  from 47 to 15 ms per draft.
- **A rule that switches drafting off must be patient.** One bad guess or one slow moment had switched it off for too long.
- **Confirmed.** More: [llama.cpp patch][lspeed].

## Traps that cost time

- Two models at once don't fit in 15 GB, and a forgotten background run kills the next one. Look with `pgrep` first.
- A full disk cut off a model file without an error. Check its size or read it back.
- A buffer sized for the experts was too small for the first, dense layer. It gave wrong results only with 1,024 tokens at a
  time. Test every layer type with the largest batch, and compare the model's inner states, not only the speed.
- `llama-quantize` picks Q5_K for some tensors by itself, and that has no fast kernel in our builds. Use a tensor type file.
- An environment variable that is set but empty still counts as set. Leave it out to switch something off.
- Don't name a setting `TEMP`: other programs read that variable as a folder.
- `--special` in llama-server breaks chat answers.
- Programs copied from project storage are no longer executable. Run `chmod +x`, or a script waits for a server that never starts.
- Look into a file before describing it. Notes said that our 4-bit model uses trellis codes, but only its last layer does.
- **Confirmed.** More: [our own engine][engine].

[lspeed]: https://github.com/Jint3x/inference-engineering/blob/dd503e0/small-cpu-model/llama-cpp-speed/README.md
[engine]: https://github.com/Jint3x/inference-engineering/blob/9037595/small-cpu-model/custom-engine/README.md
