# Recording the drafter's scores

`evf.cpp` needs two additions to the engine's `draft.h`. Before `struct Draft`:

```cpp
struct Scores { int ids[7][48]; float sc[7][48], own[7]; }; inline Scores SCORES;
```

In `guess()`, just before `int prev = last;`:

```cpp
        if (M == BLOCK) { memcpy(SCORES.ids, ids, sizeof ids); memcpy(SCORES.sc, sc, sizeof sc); for (int m = 0; m < M; m++) { float c = conf_b; for (int i = 0; i < D; i++) c += conf[i] * e.hidden[(size_t) m * D + i]; SCORES.own[m] = c; } }
```
