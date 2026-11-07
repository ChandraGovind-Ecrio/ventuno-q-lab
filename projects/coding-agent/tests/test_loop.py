import json
import tempfile
import unittest
from pathlib import Path

from agent.llm import LLMError
from agent.log import Transcript
from agent.loop import Agent
from tests.helpers import ScriptedLLM, WsCase, call, reply


class AgentCase(WsCase):
    def make(self, replies, confirm=None, **kw):
        self.llm = ScriptedLLM(replies)
        self.lines = []
        return Agent(self.llm, self.ws, None, confirm=confirm, out=self.lines.append, **kw)

    def tool_msgs(self, agent):
        return [m["content"] for m in agent.messages if m["role"] == "tool"]


class FullLoop(AgentCase):
    def test_create_then_edit_then_answer(self):
        a = self.make([
            reply(call("write_file", {"path": "index.html", "content": "<h1>Hi</h1>"})),
            reply(call("edit_file", {"path": "index.html", "old_string": "Hi", "new_string": "Hello"})),
            reply(content="Created and updated index.html"),
        ], confirm=lambda p: True)
        st = a.run_prompt("make a page")
        self.assertEqual((self.ws.root / "index.html").read_text(), "<h1>Hello</h1>")
        self.assertEqual((st.tool_calls, st.retries, st.steps, st.stop_reason), (2, 0, 3, "done"))
        self.assertEqual(st.answer, "Created and updated index.html")
        # the model sees the tool results on the next turn
        self.assertEqual(self.llm.seen[1][-1]["role"], "tool")
        self.assertIn("created index.html", self.llm.seen[1][-1]["content"])

    def test_history_is_valid_openai_shape(self):
        a = self.make([reply(call("list_dir", {})), reply(content="ok")])
        a.run_prompt("look")
        roles = [m["role"] for m in a.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(a.messages[2]["tool_calls"][0]["id"], a.messages[3]["tool_call_id"])
        json.dumps(a.messages)

    def test_conversation_persists_across_prompts(self):
        a = self.make([reply(content="one"), reply(content="two")])
        a.run_prompt("first")
        a.run_prompt("second")
        self.assertEqual([m["content"] for m in self.llm.seen[1] if m["role"] == "user"], ["first", "second"])

    def test_multiple_calls_in_one_reply(self):
        self.put("a.txt", "A")
        a = self.make([reply(call("read_file", {"path": "a.txt"}, "c1"), call("list_dir", {}, "c2")), reply(content="done")])
        st = a.run_prompt("x")
        self.assertEqual(st.tool_calls, 2)
        self.assertEqual(len(self.tool_msgs(a)), 2)


class Confirmation(AgentCase):
    def test_declined_write_does_not_happen(self):
        shown = []
        a = self.make([reply(call("write_file", {"path": "x.txt", "content": "hi"})), reply(content="ok")],
                      confirm=lambda p: shown.append(p) or False)
        a.run_prompt("write")
        self.assertFalse((self.ws.root / "x.txt").exists())
        self.assertIn("declined", self.tool_msgs(a)[0])
        self.assertIn("x.txt", shown[0])

    def test_read_only_tools_never_ask(self):
        self.put("a.txt", "x")
        asked = []
        a = self.make([reply(call("read_file", {"path": "a.txt"}, "1"), call("list_dir", {}, "2"),
                             call("search_text", {"pattern": "x"}, "3")), reply(content="ok")],
                      confirm=lambda p: asked.append(p) or True)
        a.run_prompt("look")
        self.assertEqual(asked, [])

    def test_delete_asks_and_trashes(self):
        self.put("old.bak", "x")
        asked = []
        a = self.make([reply(call("delete_file", {"path": "old.bak"})), reply(content="ok")],
                      confirm=lambda p: asked.append(p) or True)
        a.run_prompt("rm")
        self.assertEqual(len(asked), 1)
        self.assertFalse((self.ws.root / "old.bak").exists())
        self.assertEqual(len(self.trashed()), 1)

    def test_auto_mode_has_no_confirm(self):
        a = self.make([reply(call("write_file", {"path": "x.txt", "content": "hi"})), reply(content="ok")], confirm=None)
        a.run_prompt("w")
        self.assertTrue((self.ws.root / "x.txt").exists())

    def test_bad_edit_errors_before_asking(self):
        self.put("a.txt", "x x")
        asked = []
        a = self.make([reply(call("edit_file", {"path": "a.txt", "old_string": "x", "new_string": "y"})), reply(content="ok")],
                      confirm=lambda p: asked.append(p) or True)
        a.run_prompt("e")
        self.assertEqual(asked, [])
        self.assertIn("matches 2 places", self.tool_msgs(a)[0])


class MalformedCalls(AgentCase):
    def test_broken_json_gets_error_then_recovers(self):
        a = self.make([
            reply(call("write_file", None, raw='{"path": "a.txt", "content": "unterminated')),
            reply(call("write_file", {"path": "a.txt", "content": "fixed"})),
            reply(content="done"),
        ])
        st = a.run_prompt("w")
        self.assertIn("not valid JSON", self.tool_msgs(a)[0])
        self.assertEqual((self.ws.root / "a.txt").read_text(), "fixed")
        self.assertEqual((st.retries, st.tool_calls, st.stop_reason), (1, 1, "done"))
        # history stays valid JSON even though the model's arguments were not
        for m in a.messages:
            for tc in m.get("tool_calls", []):
                json.loads(tc["function"]["arguments"])

    def test_unknown_tool_lists_available(self):
        a = self.make([reply(call("run_shell", {"cmd": "ls"})), reply(content="ok")])
        st = a.run_prompt("x")
        self.assertIn("unknown tool 'run_shell'", self.tool_msgs(a)[0])
        self.assertIn("read_file", self.tool_msgs(a)[0])
        self.assertEqual(st.retries, 1)

    def test_wrong_argument_names(self):
        a = self.make([reply(call("read_file", {"file": "a.txt"})), reply(content="ok")])
        a.run_prompt("x")
        msg = self.tool_msgs(a)[0]
        self.assertIn("unknown argument 'file'", msg)
        self.assertIn("missing required argument 'path'", msg)

    def test_double_encoded_arguments_accepted(self):
        self.put("a.txt", "A")
        a = self.make([reply(call("read_file", None, raw=json.dumps(json.dumps({"path": "a.txt"})))), reply(content="ok")])
        st = a.run_prompt("x")
        self.assertEqual((st.tool_calls, st.retries), (1, 0))

    def test_empty_arguments_treated_as_empty_object(self):
        a = self.make([reply(call("list_dir", None, raw="")), reply(content="ok")])
        st = a.run_prompt("x")
        self.assertEqual((st.tool_calls, st.retries), (1, 0))

    def test_truncated_output_hint(self):
        a = self.make([reply(call("write_file", None, raw='{"path":"a'), finish="length"), reply(content="ok")])
        a.run_prompt("x")
        self.assertIn("cut off", self.tool_msgs(a)[0])

    def test_path_escape_is_a_tool_error_not_a_crash(self):
        a = self.make([reply(call("read_file", {"path": "../../etc/passwd"})), reply(content="ok")])
        st = a.run_prompt("x")
        self.assertIn("outside the workspace", self.tool_msgs(a)[0])
        self.assertEqual(st.retries, 1)


class Limits(AgentCase):
    def test_retry_cap_stops_a_hopeless_model(self):
        bad = [reply(call("nope", {}, f"c{i}")) for i in range(10)]
        a = self.make(bad, max_retries=3)
        st = a.run_prompt("x")
        self.assertEqual(st.stop_reason, "too_many_bad_calls")
        self.assertEqual(st.steps, 4)  # 3 retries allowed, the 4th bad call stops it
        self.assertEqual(len(self.llm.replies), 6)  # did not keep calling the model

    def test_good_call_resets_bad_streak(self):
        seq = [reply(call("nope", {}, "a")), reply(call("nope", {}, "b")), reply(call("list_dir", {}, "c")),
               reply(call("nope", {}, "d")), reply(call("nope", {}, "e")), reply(content="done")]
        st = self.make(seq, max_retries=2).run_prompt("x")
        self.assertEqual(st.stop_reason, "done")
        self.assertEqual(st.retries, 4)

    def test_repeated_identical_call_stops(self):
        self.put("a.txt", "A")
        a = self.make([reply(call("read_file", {"path": "a.txt"}, f"c{i}")) for i in range(10)], repeat_limit=3)
        st = a.run_prompt("x")
        self.assertEqual(st.stop_reason, "repeated_call")
        self.assertEqual(st.tool_calls, 2)
        self.assertEqual(st.steps, 3)

    def test_repeat_with_different_args_is_fine(self):
        self.put("a.txt", "A\nB\nC")
        seq = [reply(call("read_file", {"path": "a.txt", "start_line": i}, f"c{i}")) for i in (1, 2, 3)] + [reply(content="ok")]
        self.assertEqual(self.make(seq).run_prompt("x").stop_reason, "done")

    def test_step_limit(self):
        self.put("a.txt", "A\nB\nC\nD\nE")
        seq = [reply(call("read_file", {"path": "a.txt", "start_line": i}, f"c{i}")) for i in range(1, 6)]
        a = self.make(seq, max_steps=3)
        st = a.run_prompt("x")
        self.assertEqual((st.stop_reason, st.steps), ("step_limit", 3))
        self.assertEqual(len(self.llm.replies), 2)

    def test_stop_mid_batch_leaves_valid_history(self):
        a = self.make([reply(call("nope", {}, "1"), call("nope", {}, "2"), call("nope", {}, "3"), call("nope", {}, "4"),
                              call("nope", {}, "5"))], max_retries=1)
        a.run_prompt("x")
        ids = [tc["id"] for tc in a.messages[2]["tool_calls"]]
        self.assertEqual([m["tool_call_id"] for m in a.messages if m["role"] == "tool"], ids)

    def test_large_tool_output_is_truncated_and_says_so(self):
        self.put("big.txt", "line\n" * 30000)
        a = self.make([reply(call("search_text", {"pattern": "line"}, "1")), reply(content="ok")], max_tool_chars=500)
        a.run_prompt("x")
        out = self.tool_msgs(a)[0]
        self.assertLessEqual(len(out), 700)
        self.assertIn("output truncated", out)

    def test_interrupt_rolls_back_the_prompt(self):
        class Boom(ScriptedLLM):
            def chat(self, m, t):
                raise KeyboardInterrupt
        a = Agent(Boom([]), self.ws, None, out=lambda s: None)
        st = a.run_prompt("x")
        self.assertEqual(st.stop_reason, "interrupted")
        self.assertEqual(len(a.messages), 1)

    def test_server_error_is_reported_not_raised(self):
        class Down(ScriptedLLM):
            def chat(self, m, t):
                raise LLMError("cannot reach llama-server")
        lines = []
        a = Agent(Down([]), self.ws, None, out=lines.append)
        st = a.run_prompt("x")
        self.assertEqual(st.stop_reason, "llm_error")
        self.assertTrue(any("cannot reach" in l for l in lines))


class ContextBudget(AgentCase):
    def test_old_tool_output_is_dropped_when_nearly_full(self):
        a = self.make([reply(content="ok")], ctx_size=4000)
        a.messages += [{"role": "user", "content": "q"},
                       {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                       {"role": "tool", "tool_call_id": "1", "content": "z" * 8000}] + [{"role": "user", "content": "k"}] * 7
        self.assertTrue(a.manage_context())
        self.assertIn("old tool output dropped", a.messages[3]["content"])
        self.assertTrue(any("context" in l for l in self.lines))

    def test_oldest_turns_dropped_before_crashing(self):
        a = self.make([reply(content="ok")], ctx_size=3000)
        for i in range(6):
            a.messages += [{"role": "user", "content": f"q{i} " + "w" * 1500}, {"role": "assistant", "content": "a" * 1500}]
        self.assertTrue(a.manage_context())
        self.assertLess(a.estimate_tokens(), 0.95 * 3000)
        self.assertEqual(a.messages[0]["role"], "system")
        self.assertEqual(a.messages[1]["role"], "user")

    def test_single_giant_turn_reports_full(self):
        a = self.make([reply(content="never")], ctx_size=500)
        st = a.run_prompt("w" * 20000)
        self.assertEqual(st.stop_reason, "context_full")
        self.assertEqual(len(self.llm.seen), 0)

    def test_token_ratio_calibrates_from_server(self):
        a = self.make([reply(content="ok", prompt_tokens=50)], ctx_size=100000)
        a.run_prompt("hello")
        self.assertLess(a._tok_per_char, 0.2)


class Logging(AgentCase):
    def test_transcript_records_everything_outside_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            tr = Transcript(d, str(self.ws.root))
            llm = ScriptedLLM([reply(call("write_file", {"path": "a.txt", "content": "x"})), reply(content="done")])
            Agent(llm, self.ws, tr, out=lambda s: None).run_prompt("make a.txt")
            tr.close()
            ev = [json.loads(l) for l in Path(tr.path).read_text().splitlines()]
        kinds = [e["kind"] for e in ev]
        self.assertEqual(kinds, ["session_start", "prompt", "llm", "tool_call", "llm", "prompt_end", "session_end"])
        end = ev[5]
        self.assertEqual((end["tool_calls"], end["retries"]), (1, 0))
        self.assertIn("wall_s", end)
        self.assertIn("prompt_tokens", ev[2])
        self.assertIn("created a.txt", ev[3]["result"])


if __name__ == "__main__":
    unittest.main()


class EmptyReply(AgentCase):
    def test_empty_reply_is_retried_then_recovers(self):
        a = self.make([reply(content=""), reply(call("list_dir", {})), reply(content="done")])
        st = a.run_prompt("x")
        self.assertEqual((st.stop_reason, st.retries, st.tool_calls), ("done", 1, 1))
        self.assertIn("empty", [m for m in a.messages if m["role"] == "user"][1]["content"])

    def test_endless_empty_replies_stop(self):
        st = self.make([reply(content="") for _ in range(10)], max_retries=2).run_prompt("x")
        self.assertEqual(st.stop_reason, "too_many_bad_calls")
