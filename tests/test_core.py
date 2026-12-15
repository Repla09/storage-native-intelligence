import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from storage_ai.calculator import calculate
from storage_ai.research import ask
from storage_ai.runtime import Client, NoRedirect, local_url
from storage_ai.setup import download
from storage_ai.store import Store, chunk_text
from storage_ai.web import create_server


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, max_tokens=256, schema=None):
        self.requests.append((messages, schema))
        return {"text": next(self.responses), "usage": {}, "timings": {},
                "elapsed_seconds": 0.01, "finish_reason": "stop"}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "index.sqlite3")

    def tearDown(self):
        self.store.db.close()
        self.temp.cleanup()

    def test_reindex_removes_old_text_and_preserves_citation_identity(self):
        self.store.ingest_text("Obsolete quartz schedule", "fixture:one", "Schedule")
        old_id = self.store.search("quartz")[0].id
        self.store.ingest_text("Current zircon schedule", "fixture:one", "Schedule")
        self.assertEqual([], self.store.search("quartz"))
        current = self.store.search("zircon")
        self.assertEqual(1, len(current))
        self.assertNotEqual(old_id, current[0].id)
        self.assertEqual(1, self.store.stats()["documents"])

    def test_unchanged_ingestion_and_fts_syntax_are_safe(self):
        self.store.ingest_text("A sapphire guide", "fixture:s", "Guide")
        result = self.store.ingest_text("A sapphire guide", "fixture:s", "Guide")
        self.assertEqual("unchanged", result["status"])
        self.assertTrue(self.store.search('sapphire" OR (NOT*)'))
        self.assertEqual([], self.store.search('" * ()'))

    def test_remove_drops_files_and_folders_but_not_similar_names(self):
        root = Path(self.temp.name)
        for name, word in [("notes/a.md", "sapphire"), ("notes/b c.md", "ruby"), ("notes-old/d.md", "zircon")]:
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(word + " specification")
        self.store.ingest([root / "notes", root / "notes-old"])
        (root / "notes/a.md").unlink()
        self.assertEqual(1, len(self.store.remove([root / "notes/a.md"])))
        self.assertEqual([], self.store.search("sapphire"))
        self.assertTrue(self.store.search("ruby"))
        self.assertEqual(1, len(self.store.remove([root / "notes"])))
        self.assertEqual([], self.store.search("ruby"))
        self.assertTrue(self.store.search("zircon"))
        self.assertEqual([], self.store.remove([root / "missing.md"]))
        self.assertTrue((root / "notes/b c.md").exists())
        self.assertEqual(1, self.store.stats()["documents"])

    def test_unicode_search_and_chunk_coverage(self):
        self.store.ingest_text("الهندسة الرياضيات", "fixture:arabic", "دليل")
        self.assertEqual(1, len(self.store.search("الرياضيات")))
        text = " ".join(f"token{i}" for i in range(1000))
        chunks = list(chunk_text(text))
        self.assertTrue(all(len(chunk) <= 1200 for _, chunk in chunks))
        self.assertTrue(all(any(word in chunk for _, chunk in chunks) for word in text.split()))

    def test_import_limits_and_incremental_update(self):
        file = Path(self.temp.name) / "notes.md"
        file.write_text("# Notes\nSapphire specification")
        self.assertEqual("added", self.store.ingest([file])[0]["status"])
        self.assertEqual("unchanged", self.store.ingest([file])[0]["status"])
        file.write_text("# Notes\nRuby specification")
        self.store.ingest([file])
        self.assertEqual([], self.store.search("Sapphire"))

    def test_byte_order_mark_is_not_part_of_the_title(self):
        file = Path(self.temp.name) / "windows.md"
        file.write_bytes(b"\xef\xbb\xbf# Field notes\nSapphire specification")
        self.store.ingest([file])
        passage = self.store.search("sapphire")[0]
        self.assertEqual("Field notes", passage.title)
        self.assertTrue(passage.text.startswith("# Field notes"))

    def test_section_metadata_keeps_budget_table_retrievable(self):
        text = "# Project\n\n## Memory budget\n\n| Model | 3 GiB |\n\n## Research\n\nSearch and evaluate."
        self.store.ingest_text(text, "fixture:architecture", "Project")
        passage = self.store.search("memory budget")[0]
        self.assertIn("Memory budget", passage.title)
        self.assertIn("3 GiB", passage.text)


class CalculatorTests(unittest.TestCase):
    def test_correct_numeric_results(self):
        self.assertEqual(3933, calculate("145 * 27 + 18"))
        self.assertEqual(5, calculate("sqrt(3**2 + 4**2)"))
        self.assertAlmostEqual(3.14159, calculate("round(pi, 5)"))

    def test_disallows_execution_and_unbounded_work(self):
        for expression in ["__import__('os').system('id')", "(1).__class__", "[1]*999999",
                           "2**1000000000", "1/0", "sqrt(-1)", "10**12**12", "True + 1",
                           "'x'", "[x for x in range(10)]", "round(2, 1e100)"]:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate(expression)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "db")

    def tearDown(self):
        self.store.db.close()
        self.temp.cleanup()

    def test_model_can_follow_a_reference_to_a_second_document(self):
        self.store.ingest_text("Tern's instrument is Selene.", "fixture:tern", "Tern")
        self.store.ingest_text("Selene's power supply is 24 volts.", "fixture:selene", "Selene")
        client = FakeClient(['{"action":"search","input":"Selene power supply"}',
                             '{"action":"answer","input":""}', 'It uses 24 volts [S2].'])
        result = ask(client, self.store, "What instrument does Tern use?", steps=2)
        self.assertEqual({"fixture:tern", "fixture:selene"}, {s["source"] for s in result["sources"]})
        self.assertTrue(result["citation_ids_valid"])
        self.assertFalse(result["citation_support_checked"])
        self.assertEqual(3, len(client.requests))

    def test_calculator_provenance_and_invented_citation_detection(self):
        client = FakeClient(['{"action":"calculate","input":"19*23"}', '437 [C1] [S999].'])
        result = ask(client, self.store, "Calculate 19 times 23", steps=1)
        self.assertEqual(437, result["calculations"][0]["result"])
        self.assertFalse(result["citation_ids_valid"])
        self.assertIn("S999", result["citation_warnings"][0])

    def test_grouped_citations_are_checked(self):
        self.store.ingest_text("Selene's power supply is 24 volts.", "fixture:selene", "Selene")
        valid = ask(FakeClient(["It uses 24 volts [S1, S1]."]), self.store, "Selene power supply", steps=0)
        self.assertEqual([], valid["citation_warnings"])
        invented = ask(FakeClient(["It uses 24 volts [S1; S999]."]), self.store, "Selene power supply", steps=0)
        self.assertFalse(invented["citation_ids_valid"])
        self.assertIn("S999", invented["citation_warnings"][0])
        ignored = ask(FakeClient(["See [S1 and more]."]), self.store, "Selene power supply", steps=0)
        self.assertIn("no document citations", ignored["citation_warnings"][0])

    def test_unknown_tool_cannot_execute_and_baseline_does_not_retrieve(self):
        client = FakeClient(['{"action":"shell","input":"touch unwanted"}', 'Cannot run that tool.'])
        result = ask(client, self.store, "Run a command", steps=3)
        self.assertEqual("tool_error", result["trace"][-1]["action"])
        baseline = ask(FakeClient(["Hello"]), self.store, "Hello", retrieve=False)
        self.assertEqual([], baseline["trace"])
        self.assertEqual([], baseline["sources"])


class TransportTests(unittest.TestCase):
    def test_context_budget_rejects_oversized_prompt_before_inference(self):
        client = Client("http://127.0.0.1:8080", context=1024)
        with patch.object(client, "request", side_effect=[{"prompt": "large"}, {"tokens": [1] * 1000}]) as request:
            with self.assertRaisesRegex(ValueError, "context budget"):
                client.complete([{"role": "user", "content": "large"}], max_tokens=128)
            self.assertEqual(2, request.call_count)

    def test_no_external_endpoints_or_redirects(self):
        for url in ["https://example.com", "http://192.168.0.1", "http://127.0.0.1@example.com",
                    "http://localhost?token=secret"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                local_url(url)
        self.assertEqual("http://127.0.0.1:8080", local_url("http://127.0.0.1:8080/"))
        with self.assertRaises(ValueError):
            NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.com")

    def test_checksum_failure_never_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "model"
            destination.write_bytes(b"previous")
            response = io.BytesIO(b"corrupt")
            response.headers = {}
            with patch("urllib.request.urlopen", return_value=response), self.assertRaises(ValueError):
                download("https://example.com/file", destination, "0" * 64, progress=lambda _: None)
            self.assertEqual(b"previous", destination.read_bytes())
            self.assertFalse(destination.with_name("model.partial").exists())

    def test_web_rejects_cross_origin_and_renders_only_local_content(self):
        with tempfile.TemporaryDirectory() as temp:
            server = create_server(FakeClient([]), Path(temp) / "db", port=0)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(base) as response:
                    html = response.read().decode()
                    self.assertIn("Storage-Native Intelligence", html)
                    self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
                req = urllib.request.Request(base + "/api/ask", data=b'{"question":"test"}',
                                             headers={"Content-Type": "application/json", "Origin": "https://example.com"})
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(req)
                self.assertEqual(403, raised.exception.code)
                with urllib.request.urlopen(base + "/api/status") as response:
                    self.assertEqual("offline", json.load(response)["mode"])
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
