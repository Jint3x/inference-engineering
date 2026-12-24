# MiniCPM5-15B-A2.5B as fast as possible in llama.cpp

Goal: 50 tokens per second on the CPUs of our cloud containers without losing quality, or a measured reason why not.
`llama-cpp-b13368.patch` applies to llama.cpp b13368 (commit 7b923e6) and contains everything below. It replaces the
patch in `../avx512-kernels/`, on which it builds.

**Result.** With openbmb's own Q4_K_M file, answers come 1.3 to 1.7 times as fast as before without drafting and up to
4 times as fast with it. File edits reach 50 tokens per second, other text doesn't. The limit is memory: a token reads
1.43 GB (1.58 before step 7), and this machine delivered 26 to 53 GB/s, changing from minute to minute because other machines share it.

Machine: 4 virtual cores of an Intel Ice Lake Xeon at 2.6 GHz, AVX-512 with VNNI, no AMX, 15 GB of memory. The other
engine experiments ran on faster machines, so compare numbers only within one table.

## Speeds

Official Q4_K_M, temperature 0, tokens per second. "Unmodified" is llama.cpp b13368.

| | Unmodified | Patched | Patched, with drafting |
|---|---|---|---|
| Short prompts | 13 | 14 to 22 | file edits 45 to 53, thinking 24 to 30, code 22 to 30, chat 19 to 23, stories 16 to 22 |
| After 8,192 tokens | 6.0 | 12.7 to 14 | not measured |
| Coding-agent conversations, 2,500 to 7,300 tokens | not measured | 15 to 17 | 16 to 21 |
| Reading short prompts | 31 to 38 | up to 170 | the same |
| Reading the agent conversations | not measured | 101 to 161 | the same |

The runs behind the drafting column happened while memory was slow, with 14 to 19 tokens per second undrafted. The final
build, two rounds in turns, 100 tokens per answer: undrafted 14 to 20 on every text, drafted file edits 45 and 49,
thinking 24 and 25, code 22 and 24, chat 19 and 20, stories 16 and 17.

The custom engine in `../custom-engine/` is faster. Its thread ran both in one container, in two rounds of turns while memory was
slow, with drafting, temperature 0 and this build as of 19:20 UTC, before the better stopping rule:

| Tokens per second | Custom engine | This build |
|---|---|---|
| Code, thinking, chat, story, file edit | 43, 32, 24, 20, 43 | 30, 28, 20, 16, 30 |
| Agent conversations of 2,495 to 15,230 tokens | 33, 28, 28, 32, 21, 26 | 28, 19, 18, 14, 15, 19 |
| Reading those conversations | 206, 201, 180, 194, 193, 178 | 148, 122, 116, 106, 89, 83 |

## What helped

1. **Kernels for the weights** (`repack-avx512.h`). Q4_K, Q4_0 and Q6_K, 8 rows at a time in two pairs, with fetching
   ahead spread over the loop. Separate versions for 1 to 2, 3 to 15 and 16 or more tokens at once. For 5 to 8 tokens
   from memory: 37 to 47 ms per GB instead of 54 to 65.
2. **Fewer waits between threads** (`fused-products.h`). The three matrices of an expert run as one step, and threads
   take pieces of work instead of meeting after every matrix. Checking 4 guessed tokens went from 119 to 88 ms.
3. **Attention for two key/value heads** (`flash-attn-gqa.h`). MiniCPM5 has 32 query heads but only 2 key/value heads.
   llama.cpp reads the cache once per query head. The new code reads it once for the 16 heads that share it, and counts
   in 8-bit integers. This is what fixed long conversations.
4. **Drafting that never changes an answer.** The scores of a token are now identical to the last bit however many
   tokens are computed together. Before, one token took another path through the code than two or more, which moved a
   score by up to 1.37. All five short answers and all four agent answers are the same with and without drafting.
5. **Cheap drafts** (`dspark.cpp`, `speculative.cpp`). openbmb's DSpark drafter took 47 ms per draft. Now 15 ms:
   40,960 instead of 130,560 words, no work over the full word list, 4-bit weights, the new kernels.
6. **Knowing when to stop guessing.** Drafting stops when the chance that a guess is reached falls below 45%. If the last 6
   or more tokens appeared before, the text after them is copied as the draft. That helps file edits most. The rule was
   picked by replaying 18 rules on recorded drafts (`tests/simulate.py`). The chance first came from the drafter's own confidence
   output. Now it comes from the guess's probability among the drafter's words, an idea from `../custom-engine/`. Fitted on 20
   answers (`tests/fit_confidence.py`), it predicts better: a log loss of 0.30 instead of 0.42 on 9 other answers. With both rules
   in one server, in turns, five short prompts came 4.4% faster and three agent conversations 1.7%.
7. **Scoring the words in two steps** (`rough-scores.h`). The output layer is 219 MB, read for every token. Now a copy
   with 2 bits per weight, and 8 bits for the 64 columns that matter most, gives a rough score for all 130,560 words. Only
   the words that hold 99% of the probability get exact scores, usually about 140, at most 4,096. One token takes 8% less
   time, eight at once 4% less. `GGML_ROUGH_SCORES=0` switches it off.
8. **Keeping converted old tokens** (`flash-attn-gqa.h`). Converting the keys and values of old tokens to integers took
   longer than using them, so the converted form is kept until a fingerprint of the keys changes. After 8,192 tokens one
   token takes 71 to 79 ms instead of 80 to 83. The scores are identical to the last bit. It needs as much memory again as
   the keys and values, about 29 MB per 1,000 tokens. `GGML_ATTN_KEEP=0` switches it off.
   The first version (19:20 UTC) had a mistake: when tokens were written again with almost the same keys, as when a question is
   asked twice, the fingerprint sometimes missed it and the old copy was used. Now writing a row makes its block invalid.
9. **Lists in Python notation** in tool calls are parsed correctly (`['a', 'b']`). Before, some arrived empty.
10. **`<s>` and `</s>` in a text are plain characters.** This is about right answers, not speed, see below.
    `LLAMA_PLAIN_S=0` switches it off.

## Quality

Distance to the unquantized model, 18 chunks of 512 tokens (`tests/kl.sh`, run with `-b 512`, otherwise the new attention
isn't used):

| Model file and build | Mean KL divergence |
|---|---|
| official Q4_K_M, normal attention | 0.0426 |
| official Q4_K_M, this patch, 512 tokens at once | 0.0434 ± 0.0013 |
| the same, 8 at once as in answers (`-ub 8`), without step 7 | 0.0424 ± 0.0013 |
| the same, with step 7 | 0.0440 ± 0.0013 |
| Q4_K_M made by others with an importance matrix | 0.0661 ± 0.0018 |
| `../avx512-kernels/` fast file | 0.079 |

- Step 7 adds 0.0016, all of it from very unlikely words: the most likely word was the same for every token. Greedy answers
  don't change, and the usual sampling settings cut those words off anyway.
- The official file stays. Quantizing it again from the original weights with llama.cpp's tools would lose more.
- After 7,680 tokens the patched build differs from the unmodified one by a KL of 0.0092. Two unmodified builds, with and
  without repacked weights, differ by 0.0093.

## The model could not read or write `<s>`

`<s>` and `</s>` are special tokens of MiniCPM5: the start and the end of a text. The same characters also appear inside
texts, as HTML tags or in a regular expression with a group named s, `(?P<s>...)`. There the tokenizer still turned them into the
special tokens, and the model lost track of what they were. When it wrote them itself, the server left out `<s>` and
ended the answer at `</s>`.

Unmodified llama.cpp does the same: at two such places, both builds expect the same next tokens. Other engines
that follow the model's tokenizer probably do it too, but that is not tested.

Two changes fix it. In a prompt, these characters no longer become tokens 0 and 1. And when the model wants one of those tokens,
the token with the first characters, `<s` or `</`, gets its probability, so the model writes them out. In chats, answers
end with `<|im_end|>`, which still works. Without a chat template, `</s>` still ends the text.

`tests/plain_s.py` has seven small tasks, such as copying a pattern or replacing a tag, each answered once at temperature 0 and
three times at 1.0:

| | Right, of 28 |
|---|---|
| as before | 5 |
| reading fixed, the two tokens forbidden | 27 |
| reading fixed, the two tokens written out | 28 |

In a first round with 14 answers, fixing only the reading gave 11, and only forbidding the tokens 9
(`--logit-bias 0-1000 --logit-bias 1-1000`, which works with any build). Forbidding alone is a little worse because the model then
sometimes picks something else, once `<old>old</old>`.

A raw prompt for `/completion` that begins with a written-out `<s>` now gets it as plain characters. Leave it out: the server adds
the start token itself.

## Agent tasks

The 20 tasks of `../agent-check/`, with drafting, temperature 1.0 and top_p 0.95, in this container and before the `<s>` fix
(`results/agent-check/`):

| | Solved, of 20 | Minutes | Tokens per second | New tokens per task |
|---|---|---|---|---|
| This build, two passes | 19 and 16 | 23 and 17 | 20.8 and 21.9 | 1,368 and 1,040 |
| `../avx512-kernels/` with its fast file, two other containers | 18 and 18 | 32 and 21 | 12.6 and 16.4 | 1,148 and 972 |

Together 35 of 40 against 36 of 40, a difference that means nothing with so few tasks. One coding task, `parse-duration`, failed in
both passes and had been solved twice before. That looked like damage from the speedups, so it got a closer look:

- With the `<s>` fix it failed twice more: the model thought in circles until its limit of 9,000 tokens.
- `tests/faithful.cpp` had unmodified llama.cpp score all 8,999 tokens of one of these answers. It finds them as likely as this build
  does: a mean log probability of -0.4513 against -0.4515, and 9 tokens against 14 outside of the 95% that sampling may choose
  from. So unmodified llama.cpp could have written the same text, and the circles are the model's own.

Memory use peaked at
14.0 GB, so nothing else big fits next to it in a 15 GB container.

## Run it

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 7b923e6
    git apply ../llama-cpp-b13368.patch
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
    ninja -C build llama llama-server llama-perplexity llama-quantize

    build/bin/llama-server -m ../models/Q4_K_M.gguf -t 4 -c 32768 -np 1 --jinja --cache-ram 0 \
        -md ../models/drafter.gguf --spec-type ngram-simple,draft-dspark --spec-ngram-simple-size-n 6 \
        --spec-ngram-simple-size-m 10 --spec-draft-n-max 7 --spec-draft-p-min 0.45

- `-np 1` is needed: the new attention handles one conversation per batch.
- The drafter: convert openbmb's DSpark drafter to GGUF, then `tests/small_vocab_drafter.py` cuts the word list, then
  `llama-quantize --tensor-type-file tests/types-drafter.txt --output-tensor-type q4_K IN OUT q4_K_M`.

## Tests

In `tests/`, expecting llama.cpp in `../llama.cpp` and the models in `../models`.

| Script | Checks | Last result |
|---|---|---|
| `tk.sh` | kernels against plain versions, 1 to many rows, same bits as one row at a time | 1,040 of 1,040 |
| `test_attn.cpp` | attention against exact arithmetic | 14 of 14 |
| `sb.sh` | same scores for 1 to 15 tokens at once, after wrong guesses were removed, and when a text is written again | 24 of 24 and 200 of 200, at depths 700 and 4,500 |
| `kl.sh` | distance to the unquantized model | above |
| `rs.sh`, `rough.py`, `hidden.cpp` | rough scores against exact ones | same best word for 384 of 384 tokens, KL 0.0008 |
| `plain_s.py` | reading and writing `<s>` and `</s>`, against a running server | 28 of 28 |
| `faithful.cpp`, `compare_faithful.py` | would another build have written the same text? | above |
| `logits.cpp` | scores after a long text, compared between builds | above |

Speed: `try.sh` (five short prompts), `agent.sh` (four coding-agent conversations, cut with
`../other-engines/tools/cut_conversations.py`), `passes.sh` and `pass_times.cpp` (time per pass), `bf.sh` (kernels alone),
`bwt.c` (memory speed). `SWITCH=NAME ./pass_times ...` compares two versions within one process, by setting an environment variable to
0 and 1 in turns, and `ab.py` does it for a server that switches with every request. On this machine that is the only way to
see differences below about 5%. All runs of `try.sh` and `agent.sh` are in `results/`.

## What didn't help

- Pausing the drafter on text that is hard to guess: no gain in the replay.
- Q5_K weights: no fast kernel here, so a drafter with a few of them was slower.
- Drafts gain little on stories and chat, because each extra token costs 16 to 18 ms: neighbouring tokens mostly use
  other experts, and those have to be read too.
- A rough copy with 1 bit per weight: the right word was sometimes only 223rd, so too many words would need exact scores.
- 256-bit instead of 512-bit instructions: no gain, the kernels wait for memory. Timers inside the expert layers: 96% of the
  time is multiplying, that is waiting for weights, at 31 GB/s while a plain read got 43 to 45. The kernel test alone
  (24.6 to 33.8 ms per GB) is as fast as a plain read in the same minute (29 to 40 GB/s).
- Old keys and values in 8 bits (step 8 keeps them in 16). Values in 8 bits don't change the scores beyond rounding noise, but
  are no faster. Keys in 8 bits save 8% per token after 8,192 tokens, but the scores drift: KL 0.0449 instead of 0.0440 to the
  unquantized model, and 0.0112 instead of 0.0093 to the unmodified build after 7,680 tokens. 10 bits would be enough for them.
- The router weights as BF16. They are stored as 32-bit numbers whose lower half is always zero, so half the bytes give identical scores.
  But that is only 1.2% of the reading, and switching between both versions within one process showed no gain (65.4 and 65.1 ms
  per token, 74.0 and 76.1 in another run). Comparing separate runs had suggested 3 to 7%, which was only the machine changing speed.
- Reading prompts in batches of 1,024 or 2,048 instead of 512: 87 and 84 tokens per second against 88, measured after 4,096
  tokens in a slow phase.

## Open ideas

- Keys in 8 bits with a scale per column, because a few columns hold much larger numbers than the rest.
- Leaving out the weakest experts up to 5% of the weight: about 12% less to read, KL up by 0.0016 in `../other-engines/`.
