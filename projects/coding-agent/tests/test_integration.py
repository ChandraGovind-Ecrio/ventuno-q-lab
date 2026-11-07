"""Real agent against a real llama-server. Skipped unless one answers on LLAMA_PORT (default 8080).

Start it with ./serve.sh, then:  .venv/bin/python -m unittest tests.test_integration -v
"""
import os
import tempfile
import unittest
from pathlib import Path

from agent.llm import LlamaClient
from agent.log import Transcript
from agent.loop import Agent
from agent.sandbox import Workspace

URL = f"http://127.0.0.1:{os.environ.get('LLAMA_PORT', '8080')}"


@unittest.skipUnless(LlamaClient(URL).health(), f"no llama-server at {URL} (run ./serve.sh)")
class RealServer(unittest.TestCase):
    def test_create_then_edit_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(Path(d) / "ws")
            tr = Transcript(Path(d) / "logs", str(ws.root))
            llm = LlamaClient(URL)
            agent = Agent(llm, ws, tr, confirm=None, ctx_size=llm.context_size() or 8192, out=print)
            s1 = agent.run_prompt("Create a file named hello.txt containing exactly the single line: Hello World")
            f = ws.root / "hello.txt"
            self.assertTrue(f.exists(), f"hello.txt not created; stop={s1.stop_reason}")
            self.assertIn("Hello World", f.read_text())
            s2 = agent.run_prompt("In hello.txt change the word World to Board using the edit tool.")
            self.assertIn("Hello Board", f.read_text(), f"edit failed; stop={s2.stop_reason}")
            tr.close()
            self.assertTrue(Path(tr.path).stat().st_size > 0)
            print(f"stats: prompt1={s1.tool_calls} calls/{s1.retries} retries/{s1.wall_s}s "
                  f"prompt2={s2.tool_calls} calls/{s2.retries} retries/{s2.wall_s}s")


if __name__ == "__main__":
    unittest.main()
