"""Smoke test for the package entry point without launching experiments."""

import unittest
from tabpfn_pruner.__main__ import main


class PackageTests(unittest.TestCase):
    def test_entry_point_callable(self):
        self.assertTrue(callable(main))
