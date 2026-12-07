"""Tests for CUDA detection and the guided install command."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import julia


class CudaTests(unittest.TestCase):
    def test_missing_libraries_classifies_driver_and_runtime(self):
        with patch('julia.ctypes.CDLL', side_effect=[OSError, object(), OSError]):
            self.assertEqual(julia.missing_cuda_libraries(), [
                ('libcuda.so.1', 'libcuda1', False),
                ('libcublas.so.12', 'libcublas12', True),
            ])

    def test_install_argv_skips_driver_and_sorts_packages(self):
        missing = [
            ('libcuda.so.1', 'libcuda1', False),
            ('libcudart.so.12', 'libcudart12', True),
            ('libcublas.so.12', 'libcublas12', True),
        ]
        with patch('julia.shutil.which', return_value='/usr/bin/pkexec'):
            self.assertEqual(julia.cuda_install_argv(missing), [
                'pkexec', 'apt-get', 'install', '-y',
                'libcublas12', 'libcudart12',
            ])

    def test_install_argv_requires_pkexec(self):
        with patch('julia.shutil.which', return_value=None):
            self.assertIsNone(julia.cuda_install_argv([('libcudart.so.12', 'libcudart12', True)]))

    def test_install_argv_without_installable_packages(self):
        with patch('julia.shutil.which', return_value='/usr/bin/pkexec'):
            self.assertIsNone(julia.cuda_install_argv([('libcuda.so.1', 'libcuda1', False)]))

    def test_prompt_decline_flag_roundtrip(self):
        with tempfile.TemporaryDirectory() as d, patch.object(julia, 'HOME', Path(d)):
            self.assertFalse(julia.cuda_prompt_declined())
            julia.write_cuda_prompt('declined')
            self.assertTrue(julia.cuda_prompt_declined())
            self.assertEqual((Path(d) / 'cuda_prompt').read_text(), 'declined\n')


if __name__ == '__main__':
    unittest.main()
