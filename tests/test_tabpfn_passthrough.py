"""Check TBP bypasses against actual v2.5/v2.6 block interfaces."""
import sys
from pathlib import Path

import unittest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from tabpfn.architectures.tabpfn_v2_5 import TabPFNBlock as Block25
from tabpfn.architectures.tabpfn_v2_6 import TabPFNBlock as Block26

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tabpfn_pruner"))

from pruner.passthrough_bock import PassthroughBlockTabPFN, PassthroughBlockTabPFN3


class TabPFNPassthroughTests(unittest.TestCase):
    def test_current_blocks_accept_list_input_and_return_pair(self):
        for block_type in (Block25, Block26):
            for cached in (False, True):
                with self.subTest(block=block_type.__module__, cached=cached):
                    template = block_type(emsize=8, nhead=2, dim_feedforward=16)
                    bypass = PassthroughBlockTabPFN(template)
                    hidden = torch.randn(1, 5, 3, 8)
                    container = [hidden]
                    options = {'cached_kv': None} if cached else {}
                    result, cache = bypass(container, 3, None, **options)
                    self.assertIs(result, hidden)
                    self.assertIsNone(cache)
                    self.assertEqual(container, [])
                    actual, actual_cache = template([hidden.clone()], 3, None)
                    self.assertEqual(actual.shape, hidden.shape)
                    self.assertIsNone(actual_cache)
                    keyword_result, _ = bypass(x_BRCE_container=[hidden], single_eval_pos=3,
                                               save_peak_memory_factor=None)
                    self.assertIs(keyword_result, hidden)

    def test_checkpoint_tensor_path_preserves_gradient(self):
        for block_type in (Block25, Block26):
            with self.subTest(block=block_type.__module__):
                bypass = PassthroughBlockTabPFN(block_type(emsize=8, nhead=2, dim_feedforward=16))
                hidden = torch.randn(1, 5, 3, 8, requires_grad=True)
                result = checkpoint(bypass, hidden, 3, None, use_reentrant=False)[0]
                self.assertIs(result, hidden)
                result.sum().backward()
                torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))

    def test_legacy_tensor_only_interface_and_v3_are_preserved(self):
        hidden = torch.randn(1, 5, 3, 8)
        legacy = PassthroughBlockTabPFN(nn.Identity())
        self.assertIs(legacy(hidden), hidden)
        self.assertIs(legacy(x=hidden), hidden)
        self.assertIs(PassthroughBlockTabPFN()(hidden), hidden)
        result, cache = PassthroughBlockTabPFN3()(hidden)
        self.assertIs(result, hidden)
        self.assertIsNone(cache)


if __name__ == '__main__':
    unittest.main()
