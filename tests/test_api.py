from __future__ import annotations

import unittest
from unittest.mock import call, patch

import routerview
from routerview import (
    get_agent_model,
    get_coding_model,
    get_efficient_model,
    get_elo_model,
    get_intelligent_model,
)
from routerview.core import Model

from .test_core import record


class PublicApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.models = [
            Model.from_api(
                record(
                    "acme/smart",
                    intelligence=80,
                    coding=70,
                    agentic=40,
                    design_elo=1300,
                    prompt="0.000010",
                    completion="0.000030",
                )
            ),
            Model.from_api(
                record(
                    "acme/efficient",
                    intelligence=65,
                    coding=60,
                    agentic=75,
                    design_elo=1400,
                    prompt="0.000001",
                    completion="0.000002",
                )
            ),
        ]

    def test_public_surface_contains_exactly_five_functions(self) -> None:
        self.assertEqual(
            routerview.__all__,
            [
                "get_agent_model",
                "get_coding_model",
                "get_efficient_model",
                "get_elo_model",
                "get_intelligent_model",
            ],
        )

    def test_selectors_return_openrouter_ids(self) -> None:
        with patch("routerview.api._load_models", return_value=self.models):
            self.assertEqual(get_intelligent_model(), "acme/smart")
            self.assertEqual(get_efficient_model(), "acme/efficient")
            self.assertEqual(get_coding_model(), "acme/smart")
            self.assertEqual(get_agent_model(), "acme/efficient")
            self.assertEqual(get_elo_model(), "acme/efficient")

    def test_selectors_can_disable_api_key_lookup(self) -> None:
        with patch("routerview.api._load_models", return_value=self.models) as load_models:
            get_intelligent_model(use_api_key=False)
            get_efficient_model(use_api_key=False)
            get_coding_model(use_api_key=False)
            get_agent_model(use_api_key=False)
            get_elo_model(use_api_key=False)

        self.assertEqual(
            load_models.call_args_list,
            [call(use_api_key=False)] * 5,
        )

    def test_efficiency_ratios_are_configurable(self) -> None:
        input_heavy = Model.from_api(
            record(
                "acme/input-heavy",
                prompt="0.000001",
                completion="0.000009",
                intelligence=60,
            )
        )
        output_heavy = Model.from_api(
            record(
                "acme/output-heavy",
                prompt="0.000004",
                completion="0.000004",
                intelligence=60,
            )
        )
        with patch(
            "routerview.api._load_models",
            return_value=[input_heavy, output_heavy],
        ):
            self.assertEqual(get_efficient_model(9.0), "acme/input-heavy")
            self.assertEqual(get_efficient_model(1 / 9), "acme/output-heavy")

        cheap = Model.from_api(record("acme/cheap", prompt="0", completion="0", intelligence=20))
        smart = Model.from_api(
            record(
                "acme/smart",
                prompt="0.000010",
                completion="0.000030",
                intelligence=90,
            )
        )
        with patch("routerview.api._load_models", return_value=[cheap, smart]):
            self.assertEqual(get_efficient_model(cost_intelligence_ratio=1 / 100), "acme/smart")
            self.assertEqual(get_efficient_model(cost_intelligence_ratio=100.0), "acme/cheap")

    def test_efficiency_ratios_reject_invalid_floats(self) -> None:
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                get_efficient_model(value)

    def test_efficiency_selector_skips_free_models(self) -> None:
        free = Model.from_api(
            record(
                "acme/free", name="Acme: Free (free)", intelligence=100, prompt="0", completion="0"
            )
        )
        with patch("routerview.api._load_models", return_value=[free, *self.models]):
            self.assertEqual(get_efficient_model(), "acme/efficient")
        with patch("routerview.api._load_models", return_value=[free]):
            with self.assertRaises(LookupError):
                get_efficient_model()

    def test_selectors_ignore_non_finite_scores(self) -> None:
        invalid = Model.from_api(record("acme/invalid", intelligence="NaN"))
        valid = Model.from_api(record("acme/valid", intelligence=10))
        with patch("routerview.api._load_models", return_value=[invalid, valid]):
            self.assertEqual(get_intelligent_model(), "acme/valid")

    def test_selector_without_usable_data_raises_lookup_error(self) -> None:
        with patch("routerview.api._load_models", return_value=[]):
            with self.assertRaises(LookupError):
                get_intelligent_model()
            with self.assertRaises(LookupError):
                get_efficient_model()


if __name__ == "__main__":
    unittest.main()
