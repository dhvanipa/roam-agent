# Working on roam-agent

Answers questions about a person's Roam notes using only models on their own machine. See `README.md` for how it is used.

## Never read the notes

`data/` and any Roam export (`.json`, `.zip`, `.msgpack`, `.edn`) hold someone's private journal. If you are a cloud model, opening them sends them off the machine, which is the one thing this project exists to prevent.

- Do not open, search, print or query anything in `data/`, including `notes.db` and `data/answers`.
- Do not run `ask`, `sweep`, `search` or `check` on real notes, because you would see the output. Ask the person to run them.
- Test with the invented people in `tests/made_up.py`, in a separate folder:

```bash
python3 -m tests.made_up /tmp/made-up.json 200
python3 -m src --data /tmp/made-up import /tmp/made-up.json
python3 -m src --data /tmp/made-up ask "When did I first try pottery?"
```

Never put real notes, names, hostnames or answers in code, tests, docs or commit messages. This repo is public.

## Layout

| File | What it does |
|---|---|
| `src/roam.py` | Reads a Roam export into a flat list of blocks |
| `src/store.py` | SQLite index: keyword search and reading by page, block or date |
| `src/render.py` | Lays notes out for the model, and reads its citations back |
| `src/ollama.py` | Talks to Ollama. The only file that uses the network |
| `src/sweep.py` | Reads every note: sorts personal from routine, then picks by question |
| `src/agent.py` | The prompts, the tools, and the loop that answers questions |
| `src/cli.py` | Commands, progress, and checks on citations and quotes |
| `MODELS.md` | Which models were tried, how they did, and why these were chosen |

## Rules

- Python standard library only. Nothing else gets to run near the notes.
- Only `src/ollama.py` may open a connection, and only to this machine. A test checks this.
- The models get no tool that reaches the web, runs commands or writes files.
- Sweep models return note numbers, never text. The code copies the text, so quotes can't be made up.
- If something was skipped or failed, say so in the output. A confident answer built on missing notes is the worst outcome.

## Tests

```bash
python3 -m unittest
```

These use a stand-in model, so they don't show whether a prompt works. After changing a prompt, a model or a part size, measure it with Ollama running:

```bash
python3 -m tests.sweep_quality
python3 -m src --data /tmp/made-up check tests/questions.jsonl
```

Tune on the default person only. `--other-person` is kept apart to show whether a change really helped.

## Learned by measuring

- Asking a small model "is this note personal?" finds far more than asking "is this relevant to the question?"
- Told "at most 12", models return 12 and pad the list. Given labels to choose from, they pick the first. Read the raw output before changing a prompt.
- gpt-oss:20b is good at searching but invents details when it writes about a person. Qwen3.8 27B writes better, with thinking on low. gemma4:26b needs thinking off: with it on, it can use up its whole output without answering.
- Clean sorting matters more than the writer. gemma4:26b let through 1,338 routine notes and they ended up in the answers. Qwen3.8 let through 18.
- A picker that does well on clean notes can do badly on noisy ones, so test picking on what the sorter really passes on. `MODELS.md` has the numbers.
- `ask` shouldn't be able to choose a sweep of everything. It picked that for personal questions, which can take hours.
