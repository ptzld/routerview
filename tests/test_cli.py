from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from routerview.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_no_key_defaults_to_false(self) -> None:
        self.assertFalse(build_parser().parse_args([]).no_key)

    def test_no_key_is_passed_to_model_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("routerview.cli.RouterViewApp") as app_class:
                main(["--data-dir", directory, "--offline", "--no-key"])

        app_class.return_value.run.assert_called_once_with()
        store = app_class.call_args.kwargs["store"]
        self.assertEqual(store.base_dir, Path(directory).resolve())
        self.assertFalse(store.use_api_key)
        self.assertTrue(app_class.call_args.kwargs["offline"])


if __name__ == "__main__":
    unittest.main()
