import argparse
import contextlib
import io
import json
import os
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from src import cli, sweep
from src.agent import Agent, Answer
from src.ollama import NotPrivate, Ollama, PromptTooLong, Reply
from src.render import cited_ids, outline, roam_refs, trim_citations
from src.roam import ExportError, clean, daily_date, flatten, load_export
from src.store import Store
from tests import made_up


def store_of(export) -> Store:
    store = Store(":memory:")
    store.replace_notes(*flatten(export))
    return store


def page(title, *children, **extra):
    return {"title": title, "children": list(children), **extra}


def bullet(text, *children, **extra):
    return {"string": text, "children": list(children), **extra}


class FakeModel:
    """Stands in for Ollama: replies with whatever the script says."""

    model, context = "fake", 65536

    def __init__(self, *script):
        self.script, self.prompts = list(script), []

    def chat(self, messages, tools=None, schema=None, effort=None, max_tokens=None, temperature=None):
        self.prompts.append(json.loads(json.dumps(messages)))
        step = self.script.pop(0)
        if callable(step):
            step = step(messages, tools)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            step = {"role": "assistant", "content": step}
        return Reply(step, 100, 10)


def call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class ReadingTheExport(unittest.TestCase):
    def test_daily_titles(self):
        self.assertEqual(daily_date("January 1st, 2025"), "2025-01-01")
        self.assertEqual(daily_date("December 10th 2018"), "2018-12-10")
        for title in ("May", "2025", "10", "February 30th, 2024", "January 1st, 2025 plans"):
            self.assertIsNone(daily_date(title), title)

    def test_only_required_keys(self):
        pages, blocks = flatten([{"title": "Empty"}, page("Ideas", {"string": "a"})])
        self.assertEqual([(b.text, b.uid, b.date) for b in blocks], [("a", "", None)])
        self.assertEqual(len(pages), 2)

    def test_nesting_order_and_subtrees(self):
        _, blocks = flatten([page("P", bullet("a", bullet("b", bullet("c")), bullet("d")), bullet("e"))])
        self.assertEqual([(b.text, b.depth, b.last_id) for b in blocks],
                         [("a", 0, 4), ("b", 1, 3), ("c", 2, 3), ("d", 1, 4), ("e", 0, 5)])
        self.assertEqual(blocks[2].path, "P > a > b")

    def test_very_deep_nesting(self):
        node = bullet("bottom")
        for _ in range(5000):
            node = bullet("x", node)
        self.assertEqual(len(flatten([page("Deep", node)])[1]), 5001)

    def test_markup(self):
        by_uid = {"abc": "the original", "loop": "see ((loop))"}
        self.assertEqual(clean("so ((abc)) and ((gone))", by_uid), 'so "the original" and (linked block)')
        self.assertEqual(clean("{{[[embed]]: ((abc))}}", by_uid), '"the original"')
        self.assertEqual(clean("[this](((abc)))", by_uid), "this")
        self.assertEqual(clean("{{[[TODO]]}} call", by_uid), "[ ] call")
        self.assertEqual(clean("![](https://firebasestorage.googleapis.com/x?a=b)", by_uid), "[image]")
        self.assertIn("see", clean("((loop))", by_uid))

    def test_emails_are_not_kept(self):
        store = store_of([page("P", bullet("hi", **{"edit-email": "someone@example.com"}))])
        self.assertNotIn("example.com", "\n".join(store.db.iterdump()))

    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("a.msgpack", "x"), ("a.json", "{"), ("b.json", '{"title": 1}')):
                path = Path(folder, name)
                path.write_text(text)
                with self.assertRaises(ExportError):
                    load_export(path)


class Searching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = store_of(made_up.build())

    def test_finds_word_forms_and_counts(self):
        rows, total, all_words = self.store.search("recording voices")
        self.assertIn("four recordings of her voice", rows[0]["text"])
        self.assertEqual((total, all_words), (1, True))

    def test_falls_back_to_any_word(self):
        rows, _, all_words = self.store.search("pottery submarine")
        self.assertFalse(all_words)
        self.assertIn("pottery", rows[0]["text"])

    def test_matches_parent_names(self):
        rows, _, _ = self.store.search("goals marathon")
        self.assertEqual(rows[0]["text"], "run a half marathon")

    def test_dates_and_earliest(self):
        self.assertEqual(self.store.first_match("pottery")["date"], "2023-03-09")
        rows, _, _ = self.store.search("pottery", since="2024-01-01")
        self.assertTrue(rows and all(r["date"] >= "2024" for r in rows))

    def test_odd_queries_do_not_break_it(self):
        for query in ('"unclosed', "a AND OR", "c++ (x) -y *", "don't", "", "NEAR(a b)", 'say "no to" run*'):
            self.store.search(query)

    def test_failed_import_keeps_old_notes(self):
        store = store_of([page("P", bullet("keep me"))])
        pages, blocks = flatten([page("Q", bullet("new"))])
        blocks[0].text = None  # breaks NOT NULL partway through
        with self.assertRaises(Exception):
            store.replace_notes(pages, blocks)
        self.assertEqual(store.search("keep")[1], 1)


class Outlines(unittest.TestCase):
    def test_names_a_hidden_parent_once(self):
        store = store_of([page("P", bullet("Was it worth it?", bullet("Yes"), bullet("Mostly")))])
        text = outline(store.between(None, None)[1:], 1000).text
        self.assertEqual(text.count("(under: Was it worth it?)"), 1)

    def test_stops_at_the_limit_and_says_so(self):
        store = store_of([page("P", *(bullet("word " * 20) for _ in range(50)))])
        view = outline(store.between(None, None), 1000)
        self.assertLessEqual(len(view.text), 1000)
        self.assertEqual(len(view.ids) + view.left_over, 50)

    def test_citations(self):
        self.assertEqual(cited_ids("Yes [b12, b4]. Also 【b7】 and [b12], not b99."), [12, 4, 7])


    def test_long_citations_are_trimmed(self):
        self.assertEqual(trim_citations("So [b1, b2, b3, b4, b5, b6]."), "So [b1, b2, b3, b4 and 2 more].")
        self.assertEqual(trim_citations("So [b1, b2] (see below)."), "So [b1, b2] (see below).")

    def test_citations_become_roam_ids(self):
        uids = {1: "AbC-1", 2: "dEf_2", 3: ""}
        for text, expected in (
            ("So [b1, b2 and 5 more].", "So [((AbC-1)), ((dEf_2)) and 5 more]."),
            ("Yes 【b1】 and (b2).", "Yes [((AbC-1))] and [((dEf_2))]."),
            ("Unknown [b9], no id (b3), plain (in May), b1.", "Unknown [b9], no id (b3), plain (in May), b1."),
        ):
            self.assertEqual(roam_refs(text, uids), expected)

    def test_misquotes_are_flagged(self):
        store = store_of([page("P", bullet("I don’t want to rush"), bullet("milk"))])
        text = 'You wrote "I don\'t want to rush" [b1], then "I love rushing" in May [b1, b2]. "Unsourced" words.'
        self.assertEqual(cli.misquotes(store, text), ['- "I love rushing" (b1, b2)'])


class Sweeping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = store_of(made_up.build())

    def test_parts_cover_every_note_once(self):
        rows = [row for part in sweep.all_parts(self.store, None, None, sweep.SORT) for row in part.rows]
        self.assertEqual(len(rows), len({row["id"] for row in rows}))
        self.assertEqual(sum(row["repeats"] for row in rows), len(self.store.between(None, None)))

    def test_repeats_are_merged_within_a_month(self):
        may, june = sweep.all_parts(store_of([
            page("May 1st, 2024", bullet("08:30 - 09:10: breakfast"), bullet("Sam", bullet("tired"))),
            page("May 2nd, 2024", bullet("8:15 - 9:00: Breakfast"), bullet("Lena", bullet("tired"))),
            page("June 1st, 2024", bullet("08:30 - 09:10: breakfast")),
        ]), None, None, sweep.SORT)
        self.assertIn("breakfast (×2 this month)", may.text)
        self.assertEqual(may.text.count("tired"), 2)  # under different people, so not the same note
        self.assertIn("breakfast", june.text)

    def test_long_note_is_read_in_full(self):
        text = " ".join(f"word{n}" for n in range(3000))
        parts = sweep.all_parts(store_of([page("P", bullet(text))]), None, None, sweep.SORT)
        self.assertEqual("".join(r["text"] for p in parts for r in p.rows), text)
        self.assertTrue(all("(cut)" not in p.text for p in parts))

    def read(self, store, model, task=sweep.SORT, question=""):
        return sweep.read(store, model, task, sweep.all_parts(store, None, None, task), question)

    def test_notes_are_copied_from_the_index(self):
        store = store_of([page("January 1st, 2024", bullet("Goals", bullet("slow down")), bullet("milk"))])
        result = self.read(store, FakeModel('{"personal": ["b2", "b999", "b0"]}'))
        self.assertEqual([str(n) for n in result.notes], ['[b2] 2024-01-01, under "Goals": "slow down"'])

    def test_choose_keeps_every_month(self):
        def note(number, month, importance):
            return sweep.Note(number, f"2024-{month:02d}-01", "P", "", "q" * 80, importance)

        busy = [note(n, 1, 5) for n in range(100)]
        quiet = [note(100 + m, m, 1) for m in range(2, 13)]
        chosen = sweep.choose(busy + quiet, 2500)
        self.assertEqual(len({n.date for n in chosen}), 12)
        self.assertLessEqual(sum(len(str(n)) + 1 for n in chosen), 2500)

    def test_saved_work_survives_a_new_export(self):
        january = page("January 1st, 2024", bullet("I want to slow down"))
        store = store_of([january])
        self.read(store, FakeModel('{"personal": ["b1"]}'))
        # An older page arrives, which renumbers every note. Only that page should be read.
        store.replace_notes(*flatten([january, page("May 1st, 2020", bullet("milk"), bullet("eggs"))]))
        model = FakeModel('{"personal": []}')
        result = self.read(store, model)
        self.assertEqual([n.text for n in result.notes], ["I want to slow down"])
        self.assertIn("milk", model.prompts[0][1]["content"])

    def test_estimates_count_only_what_is_left(self):
        store = store_of([page("January 1st, 2024", bullet("hello"))])
        model, parts = FakeModel('{"notes": []}'), sweep.all_parts(store, None, None, sweep.PICK)
        sweep.read(store, model, sweep.PICK, parts, "q")
        self.assertEqual(sweep.estimate_seconds(store, model, sweep.PICK, parts, "q"), 0)
        self.assertGreater(sweep.estimate_seconds(store, model, sweep.PICK, parts, "another"), 0)

    def test_estimates_follow_the_latest_model(self):
        store = store_of([page("January 1st, 2024", bullet("hello"))])
        parts = sweep.all_parts(store, None, None, sweep.SORT)
        rows = [(f"old{n}", "sorting", "[]", 1) for n in range(500)] + [(f"new{n}", "sorting", "[]", 9) for n in range(50)]
        store.db.executemany("INSERT INTO reading VALUES (?, ?, ?, ?)", rows)
        self.assertEqual(sweep.estimate_seconds(store, FakeModel(), sweep.SORT, parts), 9)

    def test_picking_gets_its_own_estimate(self):
        store = store_of([page(f"May {n}th, 2024", bullet(f"I felt {n} " + "x" * 250)) for n in range(4, 20)])
        everyone, asked = json.dumps({"personal": [f"b{n}" for n in range(1, 17)]}), []
        pick = '{"notes": [{"id": "b2", "importance": 5}]}'

        def sweep_with(*replies, answer=True):
            asked.clear()
            writer = FakeModel("An answer.")
            writer.context = 2000
            agent = Agent(store, FakeModel(), FakeModel(*replies), writer,
                          approve_sweep=lambda what, seconds: asked.append((what.split()[0], seconds > 0)) or answer)
            return agent.run_tool("sweep", {}, "How did I feel?")

        sweep_with(everyone, pick)
        self.assertEqual(asked, [("Sorting", True), ("Picking", True)])
        sweep_with()  # all of it is saved, so there is nothing to wait for
        self.assertEqual(asked, [])
        store.db.execute("DELETE FROM reading WHERE task = 'picking'")
        self.assertIn("decided not to", sweep_with(answer=False))  # already sorted, so only picking is left
        self.assertEqual(asked, [("Picking", True)])

    def test_splits_a_part_that_is_too_long(self):
        store = store_of([page("January 1st, 2024", *(bullet(f"some words here {n}") for n in range(8)))])
        # Both halves pick their own first note, which must not be confused with each other.
        result = self.read(store, FakeModel(PromptTooLong("x"), *['{"personal": ["b1"]}'] * 4))
        self.assertEqual(result.unread, [])
        self.assertGreater(len({n.id for n in result.notes}), 1)

    def test_unreadable_part_is_reported_not_saved(self):
        store = store_of([page("January 1st, 2024", bullet("hello"))])
        self.assertEqual(self.read(store, FakeModel("oops", "{")).unread, ["2024-01"])
        self.assertEqual(self.read(store, FakeModel('{"personal": ["b1"]}')).unread, [])

    def test_picks_by_question_only_when_there_is_too_much(self):
        store = store_of([page(f"May {n}th, 2024", bullet(f"I felt {n} " + "x" * 250)) for n in range(4, 20)])
        everything = json.dumps({"personal": [f"b{n}" for n in range(1, 17)]})
        for context, reader_replies in ((65536, [everything]), (2000, [everything, '{"notes": [{"id": "b2", "importance": 5}]}'])):
            reader, writer = FakeModel(*reader_replies), FakeModel("An answer.")
            store.db.execute("DELETE FROM reading")
            writer.context = context
            answer = Agent(store, FakeModel(), reader, writer).sweep("How did I feel?")
            self.assertEqual(reader.script, [])
            self.assertEqual(len(answer.seen), 16 if context == 65536 else 1)


class Asking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = store_of(made_up.build())

    def agent(self, *script, **options):
        return Agent(self.store, FakeModel(*script), FakeModel(), FakeModel(), **options)

    def test_search_then_answer(self):
        def answer(messages, tools):
            self.assertIn("Earliest: [b", messages[-1]["content"])
            return "In March 2023."

        agent = self.agent(call("search", query="pottery"), answer)
        result = agent.ask("When did I first try pottery?")
        self.assertIn(self.store.first_match("pottery")["id"], result.seen)

    def test_bad_calls_get_a_useful_message(self):
        agent = self.agent()
        for name, arguments, expected in (
            ("search", {}, "needs query"),
            ("search", {"query": "x", "since": "last year"}, "real date"),
            ("read", {}, "give a page"),
            ("read", {"page": "Overstory"}, "Similar titles: The Overstory"),
            ("read", {"id": "soon"}, "not a note id"),
            ("browse", {}, "no tool called browse"),
        ):
            self.assertIn(expected, agent.run_tool(name, arguments, "q"))

    def test_read_pages_through_a_long_range(self):
        agent = self.agent()
        first = agent.run_tool("read", {"since": "2022-01-01", "until": "2022-12-31"}, "q")
        self.assertIn("more notes. To go on", first)
        last = first.rsplit("after b", 1)[1].split(".")[0]
        second = agent.run_tool("read", {"since": "2022-01-01", "until": "2022-12-31", "after": last}, "q")
        self.assertNotIn(f"[b{last}]", second)
        self.assertIn(f"[b{int(last) + 1}]", second)

    def test_read_accepts_a_day_in_any_form(self):
        agent = self.agent()
        for title in ("March 9th, 2023", "[[March 9th, 2023]]", "2023-03-09"):
            self.assertIn("pottery", agent.run_tool("read", {"page": title}, "q"))

    def test_runs_out_of_room(self):
        agent = self.agent(
            call("read", since="2022-01-01"), PromptTooLong("x"),
            lambda messages, tools: "ok" if tools is None and "removed" in messages[-1]["content"] else "bad",
        )
        self.assertEqual(agent.ask("q").text, "ok")

    def test_always_stops(self):
        def keep_searching(messages, tools):
            return call("search", query="work") if tools else "done"

        self.assertEqual(self.agent(*[keep_searching] * 30).ask("q").text, "done")

    def test_declined_sweep(self):
        agent = self.agent(approve_sweep=lambda what, seconds: False)
        self.assertIn("decided not to", agent.run_tool("sweep", {}, "q"))

    def test_answers_show_roam_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            store = store_of([page("May 1st, 2024", bullet("I felt calm", uid="AbC123xyz"), bullet("milk"))])
            agent = Agent(store, FakeModel(), FakeModel(), FakeModel())
            out, args = io.StringIO(), argparse.Namespace(data=Path(folder))
            with contextlib.redirect_stdout(out):
                cli.finish(args, agent, "q", Answer('You felt "calm" [b1], or "wild" [b1]. Milk [b2].', {1, 2}))
            shown = out.getvalue()
            self.assertIn('You felt "calm" [((AbC123xyz))], or "wild" [((AbC123xyz))]. Milk [b2].', shown)
            self.assertIn("- ((AbC123xyz)): 2024-05-01, May 1st, 2024\n    I felt calm", shown)
            self.assertIn('- "wild" [((AbC123xyz))]', shown)
            self.assertNotIn("b1", shown)

    def test_sweep_hands_over_to_the_writer(self):
        store = store_of([page("May 1st, 2024", bullet("I felt calm"))])
        agent = Agent(store, FakeModel(call("sweep", notes="all")), FakeModel('{"personal": ["b1"]}'),
                      FakeModel("You felt calm [b1]."))
        answer = agent.ask("How did I feel?")
        self.assertIn("You felt calm [b1].", answer.text)
        self.assertEqual(answer.seen, {1})


class FakeOllama(BaseHTTPRequestHandler):
    replies, requests = {}, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        status, reply = self.replies[self.path]
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "http://example.com/")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


class StayingPrivate(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        FakeOllama.requests = []

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_refuses_other_machines(self):
        for url in ("http://192.168.1.5:11434", "https://api.example.com", "http://127.0.0.1.example.com", "http://[::]"):
            with self.assertRaises(NotPrivate):
                Ollama("m", url)
        Ollama("m", "http://localhost:11434")
        Ollama("m", "http://[::1]:11434")

    def test_refuses_cloud_models(self):
        for model, info in (("big:120b-cloud", {}), ("big:cloud", {}), ("plain", {"remote_host": "https://ollama.com"})):
            FakeOllama.replies = {"/api/show": (200, info)}
            with self.assertRaises(NotPrivate):
                Ollama(model, self.url).check_model()

    def test_ignores_proxies_and_redirects(self):
        os.environ["http_proxy"] = "http://127.0.0.1:9"
        self.addCleanup(os.environ.pop, "http_proxy")
        FakeOllama.replies = {"/api/chat": (200, {"message": {"content": "hi"}})}
        self.assertEqual(Ollama("m", self.url).chat([]).text, "hi")
        FakeOllama.replies = {"/api/chat": (302, {})}
        with self.assertRaisesRegex(Exception, "302"):
            Ollama("m", self.url).chat([])

    def test_long_prompts_fail_loudly(self):
        FakeOllama.replies = {"/api/chat": (400, {"error": "longer than the context length"})}
        with self.assertRaises(PromptTooLong):
            Ollama("m", self.url).chat([])
        self.assertIs(FakeOllama.requests[-1][1]["truncate"], False)

    def test_only_one_file_uses_the_network(self):
        source = Path(cli.__file__).parent
        users = [p.name for p in source.glob("*.py")
                 if any(w in p.read_text() for w in ("urllib.request", "socket", "http.client", "subprocess"))]
        self.assertEqual(users, ["ollama.py"])

    def test_command_line_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder, "export.json")
            export.write_text(json.dumps([page("May 1st, 2024", bullet("planted the fig tree"))]))
            FakeOllama.replies = {
                "/api/show": (200, {"capabilities": ["tools"]}),
                "/api/chat": (200, {"message": {"content": "You planted a fig tree [b1, b77]."}}),
            }
            out, data = io.StringIO(), f"{folder}/data"
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--data", data, "ask", "x"]), 1)
                self.assertEqual(cli.main(["--data", data, "import", str(export)]), 0)
                self.assertEqual(cli.main(["--data", data, "search", "fig"]), 0)
                self.assertEqual(cli.main(["--data", data, "ask", "what did I plant?", "--ollama", self.url]), 0)
            self.assertIn("never shown: b1, b77", out.getvalue())
            self.assertIn("fig tree [b1, b77].", out.getvalue())  # not turned into links that look checked
            saved = list(Path(data, "answers").iterdir())
            for path in (Path(data), Path(data, "notes.db"), *saved):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0, path)


if __name__ == "__main__":
    unittest.main()
