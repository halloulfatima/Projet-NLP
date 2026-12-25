import unittest

from access_control import access_code_matches


class AccessCodeTests(unittest.TestCase):
    def test_local_mode_allows_requests_without_a_configured_code(self):
        self.assertTrue(access_code_matches("", None))

    def test_configured_code_must_match(self):
        self.assertTrue(access_code_matches("a-long-shared-code", "a-long-shared-code"))
        self.assertFalse(access_code_matches("a-long-shared-code", None))
        self.assertFalse(access_code_matches("a-long-shared-code", "wrong-code"))


if __name__ == "__main__":
    unittest.main()
