# The 10 most interesting techniques of the second 20

Written in the night to 2026-12-24 for the custom MiniCPM5 engine. All tests ran on one cloud container (4 threads, Ice Lake, no AMX), and
the memory speed there changes by the minute, so the versions always took turns. "Word" means a token. "Pass" means one run of
the model over its 1.25 GB of weights per word. "Guessing" is what the engine already does: a small drafter model, or a copy
from earlier text, proposes the next words, and one pass checks several of them together.

**In one line:** two of the ten work well (1 and 2, and 2 is now in the engine), one depends on how you use the engine (3), and the other seven don't pay,
because the engine already does the same job in another way, or because memory is the limit.

| | technique | result | with what we have |
|---|---|---|---|
| 1 | Same answer every time | works, costs about 1%, not in the engine | helps the guessing and our tests |
| 2 | Keep other conversations in memory | waits of 9 to 13 s become 1.6 s, now in the engine | adds up |
| 3 | Several conversations in one pass | 4 at once: 40 words/s, not 34 | replaces guessing |
| 4 | Read a prompt and answer in the same pass | the answer's word is almost free | cancels with the fast prompt reader |
| 5 | Load the next experts early | right 73.5% of the time, still 3 to 24% slower | competes for the same memory |
| 6 | Measure what a pass costs | the table was wrong, yet a right one changes nothing | overlaps with the new confidence rule |
| 7 | Store earlier text in 4 bits | quality loss up by half or more | dropped, breaks your quality rule |
| 8 | Smarter copying from earlier text | no gain on 40 agent conversations | drafter already covers it |
| 9 | Guess with the same dice as the model | 80% accepted instead of 77 to 78% | small, only with randomness |
| 10 | Keep popular experts in the fast cache | 76% are popular, but they don't fit | the cache is far too small |

## 1. Same answer every time
**What it does.** Threads take work as they become free, so sums were added in a different order in each run, and rounding differs
with the order. A tiny difference can choose another expert, and then another word. The new version adds whole numbers instead
of fractions. Their sum does not depend on the order.

**What we measured.** Before, 0 of 48 internal states were equal between two ways of running the same text. Now 48 of 48 are
identical, bit for bit, whether the engine handles 1 or 24 words per pass. It costs about 1% speed. Quality is the same.

**With what we have.** Checking guesses used to change the answer slightly compared with writing one word at a time. Now the answer
is the same with and without guesses. Speed comparisons also become fairer, because both versions write the same words.

**Why it is interesting.** Big providers often can't promise this. A failed agent run could be repeated exactly.

**State.** Not taken into the main version: on processors with AMX the fast path for attention and prompts still differs between runs, so
there it would cost 1% without giving the sameness.

## 2. Keep other conversations in memory
**What it does.** The engine remembered only the last conversation. If a second agent asked something, the first one had to be
read again. Now the older conversation is moved aside and copied back when it returns.

**What we measured.** Two conversations of 600 to 700 words, taking turns: a return took 0.4 s instead of 5 to 6 s, with the same
answers. It needs about 20 MB per 1,000 words. In the server, with two agents whose
conversations grow from 800 to 1,250 words, the wait for the first word fell from 9 to 13 s to 1.5 to 1.7 s.

**With what we have.** It adds up fully with everything else, because prompt reading is the slow part of agent work. It relies on
the existing memory of a common beginning, and extends it to several conversations.

**State.** In the main version since the night to 2026-12-24. On the engine thread's processor with AMX, two agents with 4,500 words each wait
0.5 s instead of about 20 s. It takes 36 MB per 1,000 words there.

**Why it is interesting.** It is the simplest of all 20 and saves the most waiting, if you run more than one agent, or an agent
with helpers.

## 3. Several conversations in one pass
**What it does.** The engine reads every expert once and uses it for the words of several conversations.

**What we measured.** Four short requests: 40 to 41 words/s together, against 26 to 27 one after another without guesses and
32 to 35 one after another with guesses. Two requests: 33 against 22 to 25. The answers are the same words.

**With what we have.** This is the clearest collision. Guessing and sharing both live from checking more words per pass. With both
at once, four conversations fell to 37 to 38 words/s. So with one conversation guess, with four share.

**Why it is interesting.** Each conversation alone becomes slower (10 words/s each with four), but all are finished earlier. It is a
test program so far, not part of the server. Building it in makes sense only if you run several agents at once.

## 4. Read a prompt and answer in the same pass
**What it does.** While one agent's long prompt is read, another agent's answer rides along, so it does not stand still.

**What we measured.** 16 prompt words take 249 ms. 16 prompt words plus 1 answer word take 247 ms. The answer's word costs nothing
measurable, against 38 ms alone.

**With what we have.** It cancels out. The answer gets one word per 0.25 s, which is slow, and small pieces read a prompt at about
65 words/s, against 98 with pieces of 128. On processors with AMX the special prompt reader is faster still, and it can't be
mixed with answers.

**Why it is interesting.** It is the standard trick on GPU servers, and here the engine's own fast reader makes it pointless.

## 5. Load the next experts early
**What it does.** The model picks 16 of 160 experts per layer. Before the choice is final, a rough look guesses them and starts
loading.

**What we measured.** The guess is right for 73.5% of the experts. Still it is slower: 3% for guessing alone, and 5%, 11% and 24%
when it loads a little, more and a lot. An unchanged copy differed by 1%.

**With what we have.** The engine already keeps the memory busy almost all the time. Loading early does not add bandwidth, it only
adds wrong loads.

**Why it is interesting.** A good prediction is worthless when nobody was waiting. On GPUs that fetch experts from normal memory the
same trick helps.

## 6. Measure what a pass costs
**What it does.** The engine decides how many guesses are worth checking from a table of pass times. The new tool measures that table
on the machine.

**What we measured.** The table is off on this processor: a pass with 8 words costs 3.5 to 4.6 times a pass with one, not 3.3 times. With
the engine as it was at 19:30, a replay of recorded answers promised 5 to 11% on agent requests, and real answers became 3 to 6% faster, with an
uncertainty of about 3%. With the newest engine, in a sharper test on six requests, the right table gave between 5% less and 4%
more speed, 0% on average.

**With what we have.** It overlaps with the rule that another thread added the same night, which judges better how sure the drafter is.
Both stop the engine from checking hopeless guesses, and once one of them does, the other has little left to do.

**Why it is interesting.** A technique that helped at 19:30 was worthless at 22:30. A gain is only valid for the version it was
measured on.

## 7. Store earlier text in 4 bits
**What it does.** The engine keeps notes about all earlier words in 8 bits. Half the size would mean less to read in long
conversations. A rotation (Hadamard) spreads outliers first, so that 4 bits lose less.

**What we measured.** Error against the original model: 0.026 today, 0.038 with 4 bits for half of the notes, 0.066 for all, and
0.099 for all without the rotation.

**With what we have.** The rotation does help, by a third, but the loss on top of our 4-bit weights is far too big for your rule of no
quality loss. Dropped.

**Why it is interesting.** A likely reason for the big loss: this model has only 2 sets of notes per layer for 32 readers, so each one matters more.

## 8. Smarter copying from earlier text
**What it does.** The engine copies when the last 4 words appeared before. Variants: take the longest match instead of the latest, copy
longer pieces, and also search earlier conversations.

**What we measured.** On 40 real MiniCPM5 agent conversations (42,689 words written), only 5% of the words can be copied, which saves
about 2%. Every variant ended between 2.2 and 2.6%, including one that had seen the same task before.

**With what we have.** The estimate assumes that the drafter speeds up the other words by 1.2 times, as in our agent requests. Only for a file edit, where most text repeats, is copying
strong, and there it is in the engine already.

**Why it is interesting.** Reports of large gains come from tasks that rewrite long files. Our tasks are short, so this can change with
long coding sessions.

## 9. Guess with the same dice as the model
**What it does.** With randomness (temperature) the model rolls dice for each word. The drafter always proposed its best word. With the
same dice for both, or with a correction step, more guesses are accepted, and the model's behaviour stays exactly the same.

**What we measured.** From recorded scores, for the first guess: at temperature 0.8, 77.4% are accepted today, 79.6% with the same
dice, 80.3% with the correction step. At 1.0: 76.1, 79.0 and 80.1%.

**With what we have.** The present way is already close, because the drafter is usually very sure. It would bring a few percent more accepted
words, and nothing without randomness. Not built.

**Why it is interesting.** Same dice only work if the engine gives the same scores every time, so technique 1 is its foundation.

## 10. Keep popular experts in the fast cache
**What it does.** If the same experts come back often, keep them in the processor's cache instead of fetching them.

**What we measured.** 44% of the experts were also used by the word before, and 76% by one of the 8 words before.

**With what we have.** They would be worth keeping, but one word needs 1.25 GB and the cache holds 54 MB, so each is pushed out long
before it returns. Checking several guesses per pass is how the engine already uses this overlap: an expert is read once
for all of them.

**Why it is interesting.** It explains why guessing works at all on this model, and where its limit is.

## What this says about the engine
Almost everything runs into the same wall: the memory. Techniques that read less per word (guessing, sharing) help, but
they use up the same reserve, so they don't add up. Techniques that avoid work completely (keeping conversations) add up with everything.

All 40 techniques with their numbers are in [README.md](README.md).
