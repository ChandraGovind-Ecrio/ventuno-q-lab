"""Credential masking must never let a secret through.  python -m unittest discover -s tests"""
import unittest

from object_finder.config import mask_url, with_credentials


class TestMask(unittest.TestCase):
    def test_userinfo(self):
        self.assertEqual(mask_url("rtsp://admin:s3cr3t@10.0.0.2:554/s0"), "rtsp://admin:***@10.0.0.2:554/s0")

    def test_query_password(self):
        m = mask_url("rtsp://10.0.0.2:554/stream0?username=admin&password=ABCDEF0123")
        self.assertEqual(m, "rtsp://10.0.0.2:554/stream0?username=admin&password=***")

    def test_both_and_encoded(self):
        u = with_credentials("rtsp://10.0.0.2/s?PWD=zz9&x=1", "u", "p@ss:/w")
        m = mask_url(u)
        for secret in ("zz9", "p@ss", "p%40ss"):
            self.assertNotIn(secret, m)
        self.assertIn("x=1", m)

    def test_no_secret_unchanged(self):
        self.assertEqual(mask_url("rtsp://10.0.0.2/s?channel=1"), "rtsp://10.0.0.2/s?channel=1")


if __name__ == "__main__":
    unittest.main()
