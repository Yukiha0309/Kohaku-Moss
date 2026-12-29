"""Offline tests. Every network opener is mocked, including retry and redirect cases."""

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

import downloads as dl

A = "https://primary.invalid/model?secret=do-not-log"
B = "https://mirror.invalid/file"
DATA = b"abcdefghijklmnopqrstuvwxyz"
SHA = hashlib.sha256(DATA).hexdigest()


class Response(io.BytesIO):
    def __init__(self, body=DATA, status=200, headers=None, url=A):
        super().__init__(body)
        self.status = status
        self.url = url
        self.headers = (
            {"Content-Length": str(len(body))} if headers is None else headers
        )

    def geturl(self):
        return self.url


def segment(start, end=len(DATA)):
    return Response(
        DATA[start:end],
        206,
        {
            "Content-Range": f"bytes {start}-{end - 1}/{len(DATA)}",
            "Content-Length": str(end - start),
        },
    )


class Stopped(OSError):
    pass


class Downloads(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "权重.bin"
        self.part = self.root / "权重.bin.part"
        self.lock = self.root / "权重.bin.part.lock"
        self.progress = Mock()
        self.stop = Mock()
        self.net = Mock(side_effect=AssertionError("unexpected request"))
        for target, value in (
            (
                "downloads.build_opener",
                Mock(return_value=SimpleNamespace(open=self.net)),
            ),
            ("downloads.time.sleep", Mock()),
            ("downloads._BLOCK", 7),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def ensure(self, urls=None, **kwargs):
        return dl.ensure(
            self.path,
            [A] if urls is None else urls,
            len(DATA),
            SHA,
            self.progress,
            self.stop,
            **kwargs,
        )

    def requests(self):
        return [
            (c.args[0].full_url, c.args[0].get_header("Range"))
            for c in self.net.call_args_list
        ]

    def assert_published(self):
        self.assertEqual(self.path.read_bytes(), DATA)
        self.assertFalse(self.part.exists())
        self.assertFalse(self.lock.exists())
        self.assertTrue(
            dl.verify(self.path, len(DATA), SHA.upper(), self.progress, lambda: None)
        )

    def test_download_then_full_verify_then_skip(self):
        self.assertFalse(dl.verify(self.path, len(DATA), SHA, self.progress, self.stop))
        self.net.side_effect = [Response()]
        self.assertEqual(self.ensure(), "downloaded")
        self.assertEqual(self.progress.call_args.args, (len(DATA), len(DATA)))
        self.assertEqual(self.requests(), [(A, None)])
        self.assert_published()
        previous = self.path.stat().st_mtime_ns
        self.progress.reset_mock()
        self.assertEqual(self.ensure(), "existing")
        self.assertEqual(self.progress.call_args_list[0].args, (0, len(DATA)))
        self.assertEqual(self.progress.call_args.args, (len(DATA), len(DATA)))
        self.assertEqual(self.net.call_count, 1)
        self.assertEqual(previous, self.path.stat().st_mtime_ns)

    def test_range_resume_and_chained_partial_responses(self):
        self.part.write_bytes(DATA[:5])
        self.net.side_effect = [segment(5, 11), segment(11, 25), segment(25)]
        self.assertEqual(self.ensure(), "downloaded")
        self.assertEqual(
            self.requests(), [(A, "bytes=5-"), (A, "bytes=11-"), (A, "bytes=25-")]
        )
        self.assert_published()

    def test_ignored_range_restarts_from_zero(self):
        self.part.write_bytes(DATA[:5])
        self.net.side_effect = [Response()]
        self.ensure()
        self.assertEqual(self.requests(), [(A, "bytes=5-")])
        self.assert_published()

    def test_incomplete_body_timeout_and_resume(self):
        self.net.side_effect = [
            Response(DATA[:8], headers={"Content-Length": str(len(DATA))}),
            TimeoutError(A),
            segment(8),
        ]
        self.ensure()
        self.assertEqual(self.requests(), [(A, None), (A, "bytes=8-"), (A, "bytes=8-")])
        self.assert_published()

    def test_bad_range_or_416_never_appends_blindly(self):
        self.part.write_bytes(DATA[:4])
        self.net.side_effect = [segment(3), Response()]
        self.ensure()
        self.assertEqual(self.requests(), [(A, "bytes=4-"), (A, None)])
        self.assert_published()
        self.path.unlink()
        self.part.write_bytes(DATA[:8])
        self.net.side_effect = [HTTPError(A, 416, "Range", {}, None), Response()]
        self.ensure()
        self.assertEqual(self.requests()[-2:], [(A, "bytes=8-"), (A, None)])
        self.assert_published()

    def test_invalid_mirror_falls_back_without_logging_url(self):
        self.net.side_effect = [
            HTTPError(A, 403, "token in " + A, {}, None),
            Response(url=B),
        ]
        self.ensure([A, B])
        self.assertEqual(self.requests(), [(A, None), (B, None)])
        self.assert_published()
        self.path.unlink()
        self.net.side_effect = [URLError(A) for _ in range(3)]
        with self.assertRaises(OSError) as ctx:
            self.ensure()
        self.assertNotIn("secret", str(ctx.exception))
        self.assertNotIn("primary.invalid", str(ctx.exception))
        self.assertFalse(self.path.exists())
        self.assertFalse(self.lock.exists())

    def test_bad_digest_first_mirror_and_corrupt_prefix(self):
        self.net.side_effect = [Response(DATA[::-1]), Response(url=B)]
        self.ensure([A, B])
        self.assertEqual(self.requests(), [(A, None), (B, None)])
        self.assert_published()
        self.path.unlink()
        self.part.write_bytes(b"bad")
        self.net.side_effect = [segment(3), Response()]
        self.ensure()
        self.assertEqual(self.requests()[-2:], [(A, "bytes=3-"), (A, None)])
        self.assert_published()

    def test_existing_bad_file_requires_permission_and_successful_backup(self):
        self.path.write_bytes(DATA[::-1])
        with self.assertRaisesRegex(ValueError, "保留"):
            self.ensure()
        self.net.assert_not_called()
        self.assertFalse(self.part.exists())
        self.net.side_effect = [Response(DATA[::-1])]
        with self.assertRaisesRegex(OSError, "SHA256"):
            self.ensure(repair=True)
        self.assertEqual(self.path.read_bytes(), DATA[::-1])
        self.assertFalse(list(self.root.glob("*.bak-*")))
        self.net.side_effect = [Response()]
        self.assertEqual(self.ensure(repair=True), "downloaded")
        self.assert_published()
        (backup,) = self.root.glob("*.bak-*")
        self.assertEqual(backup.read_bytes(), DATA[::-1])

    def test_cancel_is_not_retried_and_leaves_prefix(self):
        stopped = False

        def observe(done, total):
            nonlocal stopped
            stopped = done >= 7

        def check():
            if stopped:
                raise Stopped("stop")

        self.progress.side_effect = observe
        self.stop.side_effect = check
        self.net.side_effect = [Response(), segment(7)]
        with self.assertRaises(Stopped):
            self.ensure([A, B])
        self.assertFalse(self.path.exists())
        self.assertEqual(self.part.read_bytes(), DATA[:7])
        self.assertFalse(self.lock.exists())
        self.assertEqual(self.net.call_count, 1)
        self.progress.side_effect = self.stop.side_effect = None
        self.ensure()
        self.assert_published()

    def test_cancel_after_complete_download_and_repair_from_disk(self):
        self.path.write_bytes(b"old")
        self.net.side_effect = [Response()]

        def progress(done, total):
            if done == total:
                self.stop.side_effect = Stopped("shutdown")

        self.progress.side_effect = progress
        with self.assertRaises(Stopped):
            self.ensure(repair=True)
        self.assertEqual(self.path.read_bytes(), b"old")
        self.assertEqual(self.part.read_bytes(), DATA)
        self.assertFalse(list(self.root.glob("*.bak-*")))
        self.progress.side_effect = self.stop.side_effect = None
        with patch.object(dl.os, "link", side_effect=OSError("filesystem")):
            self.ensure(repair=True)
        self.assertEqual(self.net.call_count, 1)
        self.assert_published()
        (backup,) = self.root.glob("*.bak-*")
        self.assertEqual(backup.read_bytes(), b"old")

    def test_refuses_plaintext_credentials_and_redirect_downgrade(self):
        for url in (
            "http://host/a",
            "file:///x",
            "https://user:token@host/a",
            "https://host/\\x",
            "https://bad/\t",
            "https://host:65538/a",
        ):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "HTTPS"):
                self.ensure([url])
        self.net.assert_not_called()
        handler = dl._HTTPSOnly()
        with self.assertRaises(dl._SourceError):
            handler.redirect_request(
                Request(A), Response(), 302, "", {}, "http://bad.invalid"
            )
        forwarded = handler.redirect_request(
            Request(A, headers={"Range": "bytes=8-"}), Response(), 302, "", {}, B
        )
        self.assertEqual(forwarded.get_header("Range"), "bytes=8-")
        self.net.side_effect = [Response(url="http://downgrade.invalid")]
        with self.assertRaises(OSError):
            self.ensure()
        self.assertFalse(self.path.exists())

    def test_unexpected_content_rejected(self):
        for resp in (
            Response(DATA + b"x"),
            Response(DATA + b"x", headers={}),
            Response(headers={"Content-Encoding": "gzip"}),
            Response(status=206, headers={"Content-Range": "bytes 0-25/999"}),
        ):
            self.net.side_effect = [resp]
            with self.subTest(headers=resp.headers), self.assertRaises(OSError):
                self.ensure()
            self.assertFalse(self.path.exists())
            self.assertFalse(self.lock.exists())

    def test_partial_conflicts_and_missing_space(self):
        self.lock.write_bytes(b"busy")
        with self.assertRaises(ValueError):
            self.ensure()
        self.assertEqual(self.lock.read_bytes(), b"busy")
        self.lock.unlink()
        self.part.mkdir()
        with self.assertRaises(ValueError):
            self.ensure()
        self.part.rmdir()
        self.part.write_bytes(DATA + b"x")
        with self.assertRaises(ValueError):
            self.ensure()
        self.assertEqual(self.part.read_bytes(), DATA + b"x")
        self.part.write_bytes(DATA[:7])
        with patch.object(
            dl.shutil, "disk_usage", return_value=SimpleNamespace(free=3)
        ):
            with self.assertRaisesRegex(OSError, "空间"):
                self.ensure()
        self.net.assert_not_called()
        self.assertEqual(self.part.read_bytes(), DATA[:7])

    def test_destination_changed_while_downloading(self):
        def observe(done, total):
            if done == total:
                self.path.write_bytes(b"from another app")

        self.progress.side_effect = observe
        self.net.side_effect = [Response()]
        with self.assertRaisesRegex(ValueError, "修改"):
            self.ensure()
        self.assertEqual(self.path.read_bytes(), b"from another app")

    def test_cancel_during_backup_keeps_original_and_completed_temp(self):
        self.path.write_bytes(DATA[::-1])
        self.net.side_effect = [Response()]

        def cancel_during_copy():
            if list(self.root.glob("*.bak-*")):
                raise Stopped("stop")

        self.stop.side_effect = cancel_during_copy
        with (
            patch.object(dl.os, "link", side_effect=OSError("filesystem")),
            self.assertRaises(Stopped),
        ):
            self.ensure(repair=True)
        self.assertEqual(self.path.read_bytes(), DATA[::-1])
        self.assertEqual(self.part.read_bytes(), DATA)
        self.assertFalse(list(self.root.glob("*.bak-*")))
        self.assertFalse(self.lock.exists())

    def test_cancellation_while_hashing_original_is_not_a_repair(self):
        self.path.write_bytes(DATA)
        self.stop.side_effect = [None, None, None, Stopped("cancelled")]
        with self.assertRaises(Stopped):
            self.ensure(repair=True)
        self.net.assert_not_called()
        self.assertEqual(self.path.read_bytes(), DATA)
        self.assertFalse(self.part.exists())

    def test_connection_break_retry_and_partial_from_another_mirror(self):
        class DyingResponse(Response):
            def read(self, n=-1):
                if self.tell():
                    raise TimeoutError(A)
                return super().read(n)

        self.net.side_effect = [
            DyingResponse(),
            HTTPError(A, 404, "gone", {}, None),
            segment(7),
        ]
        self.ensure([A, B])
        self.assertEqual(self.requests(), [(A, None), (A, "bytes=7-"), (B, "bytes=7-")])
        self.assert_published()

    def test_concurrent_writer_cannot_touch_partial(self):
        self.part.write_bytes(DATA[:8])
        with dl._exclusive(self.part):
            with self.assertRaisesRegex(ValueError, "占用"):
                self.ensure()
            self.assertEqual(self.part.read_bytes(), DATA[:8])
            self.net.assert_not_called()

    def test_protect_links(self):
        other = self.root / "other"
        other.write_bytes(b"unchanged")
        os.link(other, self.part)
        with self.assertRaisesRegex(ValueError, "硬链接"):
            self.ensure()
        self.part.unlink()
        try:
            self.path.symlink_to(other)
        except OSError:
            # Creating symlinks may require privileges on Windows. Exercise the
            # same lstat branch via an explicitly mocked reparse flag.
            info = SimpleNamespace(
                st_mode=other.stat().st_mode, st_file_attributes=0x400
            )
            with (
                patch.object(Path, "lstat", return_value=info),
                self.assertRaises(ValueError),
            ):
                self.ensure(repair=True)
        else:
            with self.assertRaises(ValueError):
                self.ensure(repair=True)
            self.path.unlink()
            self.part.symlink_to(other)
            with self.assertRaises(ValueError):
                self.ensure()
        self.assertEqual(other.read_bytes(), b"unchanged")
        self.net.assert_not_called()

    def test_large_offset_is_never_truncated_to_32_bits(self):
        total = 2**34 + 123
        start = total - 4
        resp = Response(
            b"data",
            206,
            {
                "Content-Range": f"bytes {start}-{total - 1}/{total}",
                "Content-Length": "4",
            },
        )
        self.net.side_effect = [resp]
        self.assertEqual(dl._range(dl._open(A, start), start, total), (start, total))
        self.assertEqual(self.requests(), [(A, f"bytes={start}-")])

    def test_invalid_manifest(self):
        for size, digest in (
            (True, SHA),
            (0, SHA),
            (-20, SHA),
            (5, "abc"),
            (5, "x" * 64),
        ):
            with self.assertRaises(ValueError):
                dl.ensure(self.path, [A], size, digest, self.progress, self.stop)
        self.net.assert_not_called()


if __name__ == "__main__":
    unittest.main()
