# Which models, and why

Measured in December 2026 on a 16 GB RTX 5060 Ti with Ollama 0.40.22. All notes were the invented people in `tests/made_up.py`, with about 26,000 notes each.

| Job | Model | Why |
|---|---|---|
| Searching, for `ask` | `gpt-oss:20b` | Fast, and as accurate as the others |
| Sorting and picking notes | Qwen3.8 27B, 3-bit | Cleanest sorting by far |
| Writing the answer to a sweep | Qwen3.8 27B, 3-bit, thinking on low | Fewest mistakes |

The full name of the 3-bit version is `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL`. Before this, `gemma4:26b` did the sorting, picking and writing.

## Fit and speed

| Model | Size | On the GPU | Writing speed |
|---|---|---|---|
| `gpt-oss:20b` | 13 GB | 100% | 83–94 tokens/s |
| `gemma4:26b` | 18 GB | 77% | 63–73 tokens/s |
| Qwen3.8 27B, 3-bit | 14 GB | 100% | 27–30 tokens/s |
| `qwen4:35b-a3b` | 36 GB | 50% | 38–48 tokens/s |

`qwen4:35b-a3b` needs Ollama 0.40.21 or newer, and runs half from system RAM.

## Sorting personal notes from routine ones

The second person is the one kept apart for checking.

| Model | Person | Personal notes found | Routine notes let through | Time |
|---|---|---|---|---|
| `gemma4:26b` | first | 31 of 31 | 1,338 | 279 s |
| `gpt-oss:20b` | first | 31 of 31 | 244 | 681 s |
| Qwen3.8 27B | first | 31 of 31 | 18 | 336 s |
| Qwen3.8 27B | second | 18 of 18 | 12 | 338 s |
| `qwen4:35b-a3b` | first | 31 of 31 | 41 | 322 s |
| `qwen4:35b-a3b` | second | 18 of 18 | 62 | 340 s |

Routine notes that get through end up in the answers. With Gemma's sorting, answers blamed repeated "book the dentist" lines for the person's unmet goals.

## Picking notes by question

This only happens when there are too many notes for one prompt. The result depends on how clean the notes are:

| Notes to pick from | `gemma4:26b` kept | Qwen3.8 27B kept |
|---|---|---|
| Only notes that matter, first person, three questions | 27, 28 and 24 of 28 | 28, 28 and 28 of 28 |
| Only notes that matter, second person, three questions | 14, 12 and 11 of 17 | 17, 17 and 17 of 17 |
| Gemma's sorting, mostly routine, two questions | 25 and 21 of 28 | 21 and 15 of 28 |
| Every note, as with `--everything`, one question | 18 of 28 | 9 of 28 |

- **Normal sweeps:** Qwen3.8 does its own sorting, so it picks from clean notes, where it is the better of the two.
- **`--everything`:** there is no sorting, and Qwen3.8 is too strict. `--reader gemma4:26b` keeps more, but still misses a lot. Both did far worse than a normal sweep, so don't use `--everything` for personal questions. This was measured with a personal question, not one about work or reading.
- **Thinking on low** took about a minute per part, and can't improve on a perfect score.

## Writing

Each model answered the same three broad questions about the first person. The two Qwen models also did a full sweep on the second. The mistakes were counted by reading the answers, so treat this as a rough guide.

| Model | Time per answer | What went wrong |
|---|---|---|
| `gpt-oss:20b` | 22–32 s | Invented events and wrong dates. Used tables when told not to |
| `gemma4:26b`, thinking off | 67–119 s | Few invented facts, but built conclusions on routine notes |
| Qwen3.8 27B, thinking off | 45–55 s | Put two events in the wrong order |
| Qwen3.8 27B, thinking on low | 61–95 s | Small slips in how long things took. Left out one goal |
| `qwen4:35b-a3b`, thinking on low | 22–40 s | More wrong dates and overreach, but good at saying what the notes can't show |

For faster answers that need closer checking, use `--writer qwen4:35b-a3b`.

## Factual questions

All four models got 7 of 7 in `tests/questions.jsonl`. The questions are too easy to separate them, so there was no reason to change the model for `ask`.

## Considered but not tested

- **Muse Glimmer 30B**, Meta's small open model: scores poorly for [making things up](https://artificialanalysis.ai/articles/muse-glimmer), and at 18 GB it doesn't fit on the GPU.
- **[Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb)**, a heavily compressed Qwen3.8 27B: needs a patched llama.cpp, and its scores are the company's own.

## What this doesn't show

- Real journals are messier, and have more notes that are partly personal.
- Picking was tested on at most 28 clean notes at once. A real journal could have thousands.
- Each writing test was run once.

## Measuring another model

```bash
python3 -m tests.sweep_quality --reader some-model
python3 -m tests.sweep_quality --reader some-model --other-person
```

This covers sorting only. Nothing in `tests/` measures picking or writing yet.
