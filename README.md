# roam-agent

Ask questions about your Roam graph using models on your own machine. Your notes never leave it.

It needs Python 3.10 or newer and [Ollama](https://ollama.com). There is nothing else to install.

## Set up

```bash
ollama pull gpt-oss:20b
ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL
```

Both fit on a 16 GB GPU. [MODELS.md](MODELS.md) has the measurements behind these choices.

In Roam, choose **Export All** and pick **JSON**. Then, on the machine with the GPU:

```bash
python3 -m src import your-export.json
python3 -m src prepare
```

`import` says roughly how long `prepare` will take. You can stop `prepare` with Ctrl-C and run it again to carry on.

## Ask

```bash
python3 -m src ask "When did I first try pottery?"
python3 -m src ask "How might I want to have grown, based on what you know about me?"
```

| Command | What it does |
|---|---|
| `ask "…"` | Picks the right way to answer: searching for facts, or a sweep for broad questions. |
| `sweep "…"` | Goes straight to a sweep. Add `--since` and `--until` for a period. |
| `sweep "…" --everything` | Includes routine notes, for questions about your work or reading. Much slower, and it misses more, so don't use it for personal questions. Adding `--reader gemma4:26b` helps ([why](MODELS.md#picking-notes-by-question)). |
| `search "…"` | Plain keyword search, with no model. |
| `check questions.jsonl` | Asks a file of questions you know the answers to. See `tests/questions.jsonl`. |

Every answer cites its notes by their Roam ids, like `[((AbC123xyz))]`, lists them at the end, and is saved in `data/answers`. Paste a `((id))` into Roam to see the note.

Each question starts fresh. It does not remember the one before.

## How it works

- **Search** is for facts. `gpt-oss:20b` runs keyword searches over a SQLite index and opens notes to check them.
- **A sweep** is for broad questions, where you can't guess the keywords. Qwen3.8 27B reads everything once and marks which notes are personal rather than routine (`prepare`). For each question it writes an answer from those, picking the most useful ones first if there are too many to read at once.

The sorting is saved. After a new export, only months that changed are read again. Changing the model means sorting everything again.

## Privacy

- It only talks to Ollama, and only at an address on this machine. It refuses any other address, ignores proxy settings, and refuses Ollama's cloud models. All of that is in `src/ollama.py`, the only file that uses the network.
- The models can search and read your notes. They have no web access and can't run commands.
- The index is one SQLite file, `data/notes.db`, inside this folder. Like your saved answers, it holds your notes in plain text. Only your user can read `data/`, and Git ignores it. Use `--data` to keep it somewhere else.
- Coding agents such as Claude Code usually send what they read to a cloud model, so don't let one open `data/`. `AGENTS.md` tells them not to.

Set `OLLAMA_NO_CLOUD=true` for Ollama as well.

## How far to trust it

- **Use `sweep` when in doubt.** `ask` decides for itself between searching and sweeping. If it answers an open question by searching, it will miss things. The answer ends with "Read … notes" when it did a sweep.
- **It can miss things.** On notes from two invented people, sorting found all 49 personal notes among more than 52,000. Picking by question then dropped none of them, but that was a small test. Your notes will be messier.
- **Citations are checked, conclusions aren't.** It warns you about quotes that aren't in the cited note, and about notes the model was never shown. Whether a note supports the claim is for you to judge.
- **It can't count.** Use a script for questions like "how many hours did I spend coding?"

Before switching models, measure them. A sweep that misses things still sounds sure of itself.

```bash
python3 -m tests.sweep_quality --reader some-model
python3 -m unittest
```
