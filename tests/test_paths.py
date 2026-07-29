from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from routerview.paths import ENV_DATA_DIR, default_data_dir


class DefaultDataDirTests(unittest.TestCase):
    def test_environment_override_is_expanded_and_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configured = Path(temporary) / ".." / Path(temporary).name
            with patch.dict("os.environ", {ENV_DATA_DIR: str(configured)}):
                self.assertEqual(default_data_dir(), Path(temporary).resolve())

    def test_platform_cache_directory_is_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with patch(
                "routerview.paths.user_cache_dir", return_value="/cache/routerview"
            ) as user_cache:
                self.assertEqual(default_data_dir(), Path("/cache/routerview"))
        user_cache.assert_called_once_with("routerview", appauthor=False)

    def test_empty_environment_override_uses_default(self) -> None:
        with patch.dict("os.environ", {ENV_DATA_DIR: ""}):
            with patch("routerview.paths.user_cache_dir", return_value="/cache/routerview"):
                self.assertEqual(default_data_dir(), Path("/cache/routerview"))


if __name__ == "__main__":
    unittest.main()
