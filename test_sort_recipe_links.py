import csv
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class LinkHandler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.respond()

    def do_GET(self):
        self.respond()

    def respond(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/ok")
        elif self.path == "/missing":
            self.send_response(404)
        elif self.path == "/blocked":
            self.send_response(403)
        elif self.path == "/fallback" and self.command == "HEAD":
            self.send_response(405)
        else:
            self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        pass


class LinkSplitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), LinkHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_split_and_resume_without_overwriting(self):
        base_url = f"http://127.0.0.1:{self.server.server_port}"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recipes.csv"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["title", "link"])
                for path in ("/ok", "/redirect", "/fallback", "/missing", "/blocked", ""):
                    writer.writerow(["Recipe, one", base_url + path if path else ""])

            command = [sys.executable, str(Path(__file__).with_name("sort_recipe_links.py")), str(source), "--delay", "0"]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with (root / "recipes_active.csv").open(encoding="utf-8", newline="") as file:
                active = list(csv.DictReader(file))
            with (root / "recipes_broken.csv").open(encoding="utf-8", newline="") as file:
                broken = list(csv.DictReader(file))
            self.assertEqual(len(active), 3)
            self.assertTrue(all(row["title"] == "Recipe, one" for row in active))
            self.assertEqual([row["link_check_status"] for row in broken], ["broken", "unverified", "broken"])
            self.assertEqual([row["link_check_detail"] for row in broken], ["HTTP 404", "HTTP 403", "missing URL"])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(len(active) + len(broken), 6)

            resume = command + ["--start-row", "4", "--limit", "1", "--active", str(root / "a.csv"), "--broken", str(root / "b.csv")]
            subprocess.run(resume, check=True, capture_output=True, text=True)
            with (root / "b.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["link"], base_url + "/missing")


if __name__ == "__main__":
    unittest.main()