"""HTTP-level checks for local preview byte ranges and directory isolation."""
import http.client
import threading
import unittest
from functools import partial
from pathlib import Path
from preview import PreviewHandler, PreviewServer


class QuietHandler(PreviewHandler):
    def log_message(self, *args):
        pass


class PreviewHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1] / 'site'
        cls.payload = (cls.root / 'assets/favicon.svg').read_bytes()
        cls.server = PreviewServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(cls.root)))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, headers=None, method='GET', path='/assets/favicon.svg'):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def test_complete_resource_and_head(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(body, self.payload)
        self.assertEqual(headers['Accept-Ranges'], 'bytes')
        status, headers, body = self.request(method='HEAD')
        self.assertEqual(status, 200)
        self.assertEqual(body, b'')
        self.assertEqual(int(headers['Content-Length']), len(self.payload))

    def test_bounded_and_clamped_ranges(self):
        for end in [19, 99999]:
            status, headers, body = self.request({'Range': f'bytes=10-{end}'})
            actual_end = min(end, len(self.payload) - 1)
            self.assertEqual(status, 206)
            self.assertEqual(body, self.payload[10:actual_end + 1])
            self.assertEqual(headers['Content-Range'], f'bytes 10-{actual_end}/{len(self.payload)}')
            self.assertEqual(int(headers['Content-Length']), len(body))

    def test_open_and_suffix_ranges(self):
        for value, expected in [('bytes=10-', self.payload[10:]), ('bytes=-12', self.payload[-12:]), ('bytes=-99999', self.payload)]:
            status, _, body = self.request({'Range': value})
            self.assertEqual(status, 206)
            self.assertEqual(body, expected)

    def test_unsatisfiable_ranges(self):
        for value in ['bytes=99999-', 'bytes=20-10', 'bytes=-0', 'bytes=-', 'bytes=a-b']:
            status, headers, body = self.request({'Range': value})
            self.assertEqual(status, 416)
            self.assertEqual(headers['Content-Range'], f'bytes */{len(self.payload)}')
            self.assertEqual(body, b'')

    def test_partial_head_and_unknown_validator(self):
        status, headers, body = self.request({'Range': 'bytes=10-19'}, method='HEAD')
        self.assertEqual(status, 206)
        self.assertEqual(headers['Content-Length'], '10')
        self.assertEqual(body, b'')
        status, _, body = self.request({'Range': 'bytes=10-19', 'If-Range': 'unknown-validator'})
        self.assertEqual(status, 200)
        self.assertEqual(body, self.payload)

    def test_private_files_are_unreachable(self):
        for path in ['/materials/', '/notes/', '/PROJECT_BRIEF.md', '/.local-preview/', '/../PROJECT_BRIEF.md']:
            self.assertEqual(self.request(path=path)[0], 404)

    def test_port_is_exclusive(self):
        with self.assertRaises(OSError):
            duplicate = PreviewServer(('127.0.0.1', self.port), QuietHandler)
            duplicate.server_close()


if __name__ == '__main__':
    unittest.main()
