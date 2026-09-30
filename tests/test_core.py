from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch

from routerview.core import (
    API_URL,
    CACHE_FILENAME,
    CACHE_TTL,
    MAX_JSON_RESPONSE_BYTES,
    FilterError,
    FilterSpec,
    Model,
    ModelSnapshot,
    ModelStore,
    RouterViewError,
    SafeRedirectHandler,
    copy_to_system_clipboard,
    filter_and_sort_models,
    human_decimal,
    human_tokens,
    parse_created_since,
    parse_token_count,
    parse_weight_ratio,
)

NOW = datetime(2026, 7, 22, 12, 0, tzinfo=timezone.utc)


def record(
    model_id: str,
    *,
    context: Optional[int] = 128_000,
    prompt: Optional[str] = "0.000001",
    completion: Optional[str] = "0.000005",
    coding: Optional[float] = 40,
    agentic: Optional[float] = 20,
    intelligence: Optional[float] = 30,
    design_elo: Optional[float] = 1250,
    max_output: Optional[int] = 32_000,
    name: Optional[str] = None,
    created: int = 123,
    input_modalities: Optional[list[str]] = None,
    output_modalities: Optional[list[str]] = None,
) -> dict:
    return {
        "id": model_id,
        "canonical_slug": f"{model_id}-canonical",
        "name": name or f"Acme: {model_id.split('/')[-1]}",
        "created": created,
        "context_length": context,
        "architecture": {
            "input_modalities": ["text", "image"] if input_modalities is None else input_modalities,
            "output_modalities": ["text"] if output_modalities is None else output_modalities,
        },
        "top_provider": {"max_completion_tokens": max_output},
        "pricing": {"prompt": prompt, "completion": completion},
        "benchmarks": {
            "artificial_analysis": {
                "intelligence_index": intelligence,
                "coding_index": coding,
                "agentic_index": agentic,
            },
            "design_arena": [{"arena": "models", "category": "codecategories", "elo": design_elo}]
            if design_elo is not None
            else [],
        },
    }


class FakeStore(ModelStore):
    def __init__(
        self,
        base_dir: Path,
        pages: Optional[list[dict]] = None,
        error: Optional[Exception] = None,
    ):
        super().__init__(base_dir, clock=lambda: NOW)
        self.pages = list(pages or [])
        self.error = error
        self.requested_urls: list[str] = []

    def fetch_page(self, url: str) -> dict:
        self.requested_urls.append(url)
        if self.error:
            raise self.error
        return self.pages.pop(0)


class ClipboardTests(unittest.TestCase):
    def test_native_clipboard_uses_first_available_command(self) -> None:
        completed = Mock(returncode=0)

        def executable(command: str) -> Optional[str]:
            return "/usr/bin/wl-copy" if command == "wl-copy" else None

        with patch("routerview.core.os.name", "posix"):
            with patch("routerview.core.sys.platform", "linux"):
                with patch("routerview.core.shutil.which", side_effect=executable):
                    with patch("routerview.core.subprocess.run", return_value=completed) as run:
                        self.assertTrue(copy_to_system_clipboard("acme/model"))

        command = run.call_args.args[0]
        self.assertEqual(command, ["/usr/bin/wl-copy"])
        self.assertEqual(run.call_args.kwargs["input"], "acme/model")

    def test_native_clipboard_returns_false_without_a_backend(self) -> None:
        with patch("routerview.core.os.name", "posix"):
            with patch("routerview.core.sys.platform", "linux"):
                with patch("routerview.core.shutil.which", return_value=None):
                    self.assertFalse(copy_to_system_clipboard("acme/model"))


class ParsingTests(unittest.TestCase):
    def test_context_parser(self) -> None:
        self.assertEqual(parse_token_count("128k"), 128_000)
        self.assertEqual(parse_token_count("1.05m"), 1_050_000)
        self.assertEqual(parse_token_count("1,000,000"), 1_000_000)
        self.assertIsNone(parse_token_count(""))
        with self.assertRaises(FilterError):
            parse_token_count("lots")

    def test_ratio_and_date_parsers(self) -> None:
        self.assertEqual(parse_weight_ratio("3:1", "Blend"), (Decimal(3), Decimal(1)))
        self.assertEqual(parse_created_since("1970-01-02"), 86_400)
        with self.assertRaises(FilterError):
            parse_weight_ratio("0:0", "Blend")
        with self.assertRaises(FilterError):
            parse_created_since("tomorrow")
        with self.assertRaises(FilterError):
            parse_created_since("2026-7-02")
        with self.assertRaises(FilterError):
            parse_created_since("2026-02-29")

    def test_human_tokens(self) -> None:
        self.assertEqual(human_tokens(128_000), "128K")
        self.assertEqual(human_tokens(1_050_000), "1.05M")
        self.assertEqual(human_tokens(None), "—")

    def test_zero_place_decimal_preserves_integer_zeroes(self) -> None:
        self.assertEqual(human_decimal(Decimal("1400.1"), 0), "1400")

    def test_model_normalization(self) -> None:
        model = Model.from_api(record("acme/model"))
        self.assertEqual(model.provider, "Acme")
        self.assertEqual(model.name, "model")
        self.assertEqual(model.input_usd_per_million, Decimal("1.000000"))
        self.assertEqual(model.output_usd_per_million, Decimal("5.000000"))
        self.assertEqual(model.blended_usd_per_million, Decimal("4.000000"))
        self.assertEqual(model.coding_score, Decimal("40"))
        self.assertEqual(model.design_code_elo, Decimal("1250"))
        self.assertEqual(model.max_output_tokens, 32_000)
        self.assertEqual(model.input_modalities_text, "T/I")
        self.assertEqual(model.output_modalities_text, "T")
        self.assertAlmostEqual(float(model.cost_efficiency() or 0), 28.9143, places=3)

    def test_modalities_are_rendered_in_filter_order(self) -> None:
        model = Model.from_api(
            record(
                "acme/modalities",
                input_modalities=["video", "unknown", "FILE", "text", "audio", "image", "other"],
                output_modalities=["video", "text", "audio", "image"],
            )
        )
        self.assertEqual(
            model.input_modalities,
            ("text", "image", "audio", "video", "file", "unknown", "other"),
        )
        self.assertEqual(model.input_modalities_text, "T/I/A/V/F/U/O")
        self.assertEqual(model.output_modalities_text, "T/I/A/V")

    def test_free_models_have_no_cost_efficiency(self) -> None:
        for price in ("0", "0.000001"):
            with self.subTest(price=price):
                free = Model.from_api(
                    record("acme/free", name="Acme: Free (FREE) ", prompt=price, completion=price)
                )
                self.assertIsNone(free.cost_efficiency())
                self.assertIsNone(free.cost_efficiency(cost_weight=Decimal(0)))
                self.assertIsNone(free.cost_efficiency(intelligence_weight=Decimal(0)))

    def test_missing_optional_fields(self) -> None:
        model = Model.from_api({"id": "acme/empty", "name": "Empty"})
        self.assertIsNone(model.context_tokens)
        self.assertIsNone(model.input_usd_per_million)
        self.assertIsNone(model.coding_score)

    def test_non_finite_model_decimals_are_not_accepted(self) -> None:
        model = Model.from_api(
            record(
                "acme/non-finite",
                prompt="NaN",
                completion="Infinity",
                intelligence=float("nan"),
                coding=float("inf"),
            )
        )
        self.assertIsNone(model.input_usd_per_million)
        self.assertIsNone(model.output_usd_per_million)
        self.assertIsNone(model.intelligence_score)
        self.assertIsNone(model.coding_score)

    def test_model_id_must_be_a_nonempty_string(self) -> None:
        for model_id in (None, "", "   ", 123):
            with self.subTest(model_id=model_id), self.assertRaises(RouterViewError):
                Model.from_api({"id": model_id})

    def test_provider_prefix_requires_a_delimiter(self) -> None:
        model = Model.from_api(record("acme/model", name="AcmeModel"))
        self.assertEqual(model.name, "AcmeModel")

    def test_zero_weight_calculations_ignore_irrelevant_fields(self) -> None:
        missing_input = Model.from_api(record("acme/output", prompt=None))
        self.assertEqual(missing_input.blended_cost(Decimal(0), Decimal(1)), Decimal(5))
        no_prices = Model.from_api(record("acme/quality", prompt=None, completion=None))
        self.assertIsNotNone(
            no_prices.cost_efficiency(cost_weight=Decimal(0), intelligence_weight=Decimal(1))
        )
        no_intelligence = Model.from_api(record("acme/cheap", intelligence=None))
        self.assertIsNotNone(
            no_intelligence.cost_efficiency(cost_weight=Decimal(1), intelligence_weight=Decimal(0))
        )


class FilteringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.models = [
            Model.from_api(
                record("acme/strong", context=1_000_000, coding=70, agentic=60, design_elo=1300)
            ),
            Model.from_api(
                record(
                    "acme/cheap",
                    name="Acme: Cheap (free)",
                    prompt="0",
                    completion="0",
                    coding=30,
                    agentic=None,
                    design_elo=1100,
                    max_output=8_000,
                )
            ),
            Model.from_api(
                record("other/missing", coding=None, agentic=None, design_elo=None, max_output=None)
            ),
        ]

    def test_combined_filters(self) -> None:
        spec = FilterSpec(
            min_context=500_000,
            min_coding=Decimal("60"),
            max_output_price=Decimal("10"),
        )
        result = filter_and_sort_models(self.models, spec, "coding", True)
        self.assertEqual([model.router_id for model in result], ["acme/strong"])

    def test_free_filter_uses_name_suffix_not_token_prices(self) -> None:
        named_free = Model.from_api(
            record("acme/named-free", name="Acme: Named Free (FREE)", prompt="1", completion="2")
        )
        zero_price = Model.from_api(
            record("acme/zero-price", name="Acme: Zero Price", prompt="0", completion="0")
        )
        result = filter_and_sort_models(
            [named_free, zero_price], FilterSpec(free_only=True), "name", False
        )
        self.assertEqual([model.router_id for model in result], ["acme/named-free"])
        result = filter_and_sort_models([named_free, zero_price], FilterSpec(), "name", False)
        self.assertEqual([model.router_id for model in result], ["acme/named-free"])

    def test_hide_free_filter(self) -> None:
        result = filter_and_sort_models(self.models, FilterSpec(hide_free=True), "name", False)
        self.assertNotIn("acme/cheap", [model.router_id for model in result])

    def test_hide_batch_filter(self) -> None:
        regular = Model.from_api(record("acme/regular", name="Acme: Regular"))
        batch = Model.from_api(record("acme/batch", name="Acme: Bulk (BATCH)"))
        result = filter_and_sort_models(
            [regular, batch],
            FilterSpec(hide_batch=True),
            "name",
            False,
        )
        self.assertEqual([model.router_id for model in result], ["acme/regular"])
        result = filter_and_sort_models(
            [regular, batch],
            FilterSpec(batch_only=True),
            "name",
            False,
        )
        self.assertEqual([model.router_id for model in result], ["acme/batch"])

    def test_model_search_only_uses_displayed_name(self) -> None:
        model = Model.from_api(record("acme/visible-model", name="Acme: Visible Model"))
        by_name = filter_and_sort_models([model], FilterSpec(search="visible"), "name", False)
        by_provider = filter_and_sort_models([model], FilterSpec(search="acme"), "name", False)
        by_id = filter_and_sort_models([model], FilterSpec(search="acme/visible"), "name", False)
        self.assertEqual([item.router_id for item in by_name], ["acme/visible-model"])
        self.assertEqual(by_provider, [])
        self.assertEqual(by_id, [])

    def test_extra_column_filters(self) -> None:
        result = filter_and_sort_models(
            self.models,
            FilterSpec(
                min_design_code_elo=Decimal("1200"),
                max_blended_price=Decimal("5"),
                required_input_modalities=("image",),
            ),
            "design-code",
            True,
        )
        self.assertEqual([model.router_id for model in result], ["acme/strong"])

    def test_free_models_do_not_match_minimum_efficiency(self) -> None:
        free = Model.from_api(
            record("acme/free", name="Acme: Free (free)", prompt="0", completion="0")
        )
        result = filter_and_sort_models(
            [free],
            FilterSpec(min_cost_efficiency=Decimal("0")),
            "cost-efficiency",
            True,
        )
        self.assertEqual(result, [])
        self.assertEqual(
            filter_and_sort_models([free], FilterSpec(), "cost-efficiency", True), [free]
        )

    def test_free_efficiency_sorts_last_in_both_directions(self) -> None:
        for descending in (False, True):
            with self.subTest(descending=descending):
                result = filter_and_sort_models(
                    self.models, FilterSpec(), "cost-efficiency", descending
                )
                self.assertEqual(result[-1].router_id, "acme/cheap")

    def test_file_input_filters(self) -> None:
        file_model = Model.from_api(record("acme/file", input_modalities=["text", "file"]))
        text_model = Model.from_api(record("acme/text", input_modalities=["text"]))
        for spec, expected in (
            (FilterSpec(required_input_modalities=("file",)), file_model),
            (FilterSpec(excluded_input_modalities=("file",)), text_model),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(
                    filter_and_sort_models([file_model, text_model], spec, "name", False),
                    [expected],
                )

    def test_missing_sort_values_are_last(self) -> None:
        result = filter_and_sort_models(self.models, FilterSpec(), "coding", True)
        self.assertEqual(result[-1].router_id, "other/missing")

    def test_unknown_sort_field_raises(self) -> None:
        with self.assertRaises(ValueError):
            filter_and_sort_models(self.models, FilterSpec(), "typo", True)

    def test_require_benchmark(self) -> None:
        result = filter_and_sort_models(
            self.models, FilterSpec(require_benchmark=True), "coding", True
        )
        self.assertNotIn("other/missing", [model.router_id for model in result])

    def test_intelligence_filter(self) -> None:
        intelligent = Model.from_api(record("acme/intelligent"))
        no_intelligence = Model.from_api(record("acme/no-intel", intelligence=None))
        result = filter_and_sort_models(
            [intelligent, no_intelligence],
            FilterSpec(require_intelligence=True),
            "name",
            False,
        )
        self.assertEqual([model.router_id for model in result], ["acme/intelligent"])

    def test_creation_and_directional_modality_filters(self) -> None:
        old = Model.from_api(record("acme/old", created=86_400, output_modalities=["text"]))
        new = Model.from_api(
            record("acme/new", created=172_800, output_modalities=["text", "image"])
        )
        result = filter_and_sort_models(
            [old, new],
            FilterSpec(min_created=172_800, required_output_modalities=("image",)),
            "created",
            True,
        )
        self.assertEqual([model.router_id for model in result], ["acme/new"])

    def test_excluded_and_combined_modality_filters(self) -> None:
        text = Model.from_api(
            record(
                "acme/text",
                input_modalities=["text"],
                output_modalities=["text"],
            )
        )
        image_input = Model.from_api(
            record(
                "acme/image-input",
                input_modalities=["text", "image"],
                output_modalities=["text"],
            )
        )
        image_output = Model.from_api(
            record(
                "acme/image-output",
                input_modalities=["text"],
                output_modalities=["text", "image"],
            )
        )
        no_modalities = Model.from_api(
            record("acme/none", input_modalities=[], output_modalities=[])
        )

        result = filter_and_sort_models(
            [text, image_input, image_output, no_modalities],
            FilterSpec(
                required_input_modalities=("text",),
                excluded_input_modalities=("image",),
                excluded_output_modalities=("image",),
            ),
            "name",
            False,
        )

        self.assertEqual([model.router_id for model in result], ["acme/text"])

    def test_contradictory_modality_filters_match_nothing(self) -> None:
        model = Model.from_api(record("acme/image"))
        result = filter_and_sort_models(
            [model],
            FilterSpec(
                required_input_modalities=("image",),
                excluded_input_modalities=("image",),
            ),
            "name",
            False,
        )
        self.assertEqual(result, [])

    def test_configurable_blend_and_efficiency_sort(self) -> None:
        input_heavy = Model.from_api(
            record("acme/input-heavy", prompt="0.000001", completion="0.000009", intelligence=60)
        )
        output_heavy = Model.from_api(
            record("acme/output-heavy", prompt="0.000004", completion="0.000004", intelligence=60)
        )
        spec = FilterSpec(blend_input_weight=Decimal(9), blend_output_weight=Decimal(1))
        result = filter_and_sort_models([input_heavy, output_heavy], spec, "cost-efficiency", True)
        self.assertEqual(result[0].router_id, "acme/input-heavy")


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cache_path_uses_resolved_base_directory(self) -> None:
        store = ModelStore(self.base_dir, clock=lambda: NOW)
        self.assertEqual(store.cache_path, self.base_dir.resolve() / CACHE_FILENAME)

    def test_fresh_cache_avoids_network(self) -> None:
        store = FakeStore(self.base_dir, error=AssertionError("network used"))
        store.write_cache(ModelSnapshot([record("acme/one")], NOW, 1))
        result = store.load()
        self.assertFalse(result.refreshed)
        self.assertFalse(result.stale)

    def test_stale_cache_refreshes(self) -> None:
        page = {"data": [record("acme/new")], "total_count": 1}
        store = FakeStore(self.base_dir, pages=[page])
        old = NOW - CACHE_TTL - timedelta(seconds=1)
        store.write_cache(ModelSnapshot([record("acme/old")], old, 1))
        result = store.load()
        self.assertTrue(result.refreshed)
        self.assertEqual(result.snapshot.data[0]["id"], "acme/new")

    def test_non_object_cache_is_invalid(self) -> None:
        store = FakeStore(self.base_dir)
        for payload in (None, [], "cache"):
            store.cache_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(store.read_cache())

    def test_invalid_utf8_cache_and_state_are_ignored(self) -> None:
        store = FakeStore(self.base_dir)
        store.cache_path.write_bytes(b"\xff")
        store.state_path.write_bytes(b"\xff")
        self.assertIsNone(store.read_cache())
        self.assertEqual(store.read_state(), {})

    def test_cache_rejects_bad_counts_records_and_decimals(self) -> None:
        store = FakeStore(self.base_dir)
        bad_record = record("acme/bad", prompt="NaN")
        payloads = (
            {
                "schema_version": 0,
                "fetched_at": NOW.isoformat(),
                "total_count": 2,
                "data": [record("acme/one")],
            },
            {
                "schema_version": 0,
                "fetched_at": NOW.isoformat(),
                "total_count": 1,
                "data": ["not an object"],
            },
            {
                "schema_version": 0,
                "fetched_at": NOW.isoformat(),
                "total_count": 1,
                "data": [bad_record],
            },
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                store.cache_path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertIsNone(store.read_cache())

    def test_cache_write_failure_keeps_fresh_models(self) -> None:
        store = FakeStore(
            self.base_dir,
            pages=[{"data": [record("acme/new")], "total_count": 1}],
        )
        with patch.object(store, "write_cache", side_effect=OSError("read-only")):
            result = store.load(force=True)
        self.assertTrue(result.refreshed)
        self.assertFalse(result.stale)
        self.assertEqual(result.snapshot.data[0]["id"], "acme/new")
        self.assertIn("could not update the cache", result.warning or "")

    def test_refresh_failure_uses_stale_cache(self) -> None:
        store = FakeStore(self.base_dir, error=RouterViewError("offline"))
        old = NOW - CACHE_TTL
        store.write_cache(ModelSnapshot([record("acme/old")], old, 1))
        result = store.load()
        self.assertTrue(result.stale)
        self.assertIn("offline", result.warning or "")

    def test_no_cache_and_refresh_failure_is_fatal(self) -> None:
        store = FakeStore(self.base_dir, error=RouterViewError("offline"))
        with self.assertRaises(RouterViewError):
            store.load()

    def test_offline_without_cache_is_fatal(self) -> None:
        store = FakeStore(self.base_dir)
        with self.assertRaises(RouterViewError):
            store.load(offline=True)

    def test_fetches_requested_output_modalities_without_pagination(self) -> None:
        store = FakeStore(
            self.base_dir,
            pages=[
                {
                    "data": [
                        record("acme/one"),
                        record("acme/embeddings", output_modalities=["embeddings"]),
                    ],
                    "total_count": 2,
                }
            ],
        )
        snapshot = store.fetch_models()
        self.assertEqual(len(snapshot.data), 2)
        self.assertEqual(
            store.requested_urls,
            [f"{API_URL}?output_modalities=text,image,audio,video"],
        )
        self.assertEqual(snapshot.data[1]["architecture"]["output_modalities"], ["embeddings"])
        self.assertEqual(
            [model.router_id for model in snapshot.models], ["acme/one", "acme/embeddings"]
        )

    def test_fetch_models_rejects_incomplete_or_malformed_responses(self) -> None:
        incomplete = FakeStore(
            self.base_dir,
            pages=[{"data": [record("acme/one")], "total_count": 2}],
        )
        with self.assertRaises(RouterViewError):
            incomplete.fetch_models()

        malformed = FakeStore(
            self.base_dir,
            pages=[{"data": [record("acme/one")], "total_count": "1"}],
        )
        with self.assertRaises(RouterViewError):
            malformed.fetch_models()

    def test_fetch_models_rejects_duplicate_model_ids(self) -> None:
        store = FakeStore(
            self.base_dir,
            pages=[
                {"data": [record("acme/one"), record("acme/one")], "total_count": 2},
            ],
        )
        with self.assertRaises(RouterViewError):
            store.fetch_models()

    def test_programming_errors_do_not_fall_back_to_cache(self) -> None:
        store = FakeStore(self.base_dir, error=AssertionError("bug"))
        store.write_cache(ModelSnapshot([record("acme/old")], NOW - CACHE_TTL, 1))
        with self.assertRaises(AssertionError):
            store.load()

    def test_cache_file_is_valid_json(self) -> None:
        store = FakeStore(self.base_dir)
        store.write_cache(ModelSnapshot([record("acme/one")], NOW, 1))
        with store.cache_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["source"], "https://openrouter.ai/api/v1/models")
        self.assertEqual(payload["data"][0]["id"], "acme/one")

    def test_snapshot_excludes_meta_and_auto_router_models(self) -> None:
        concrete = record("acme/one")
        meta = record("~acme/latest")
        auto = record("openrouter/auto")
        snapshot = ModelSnapshot([concrete, meta, auto], NOW, 3)
        self.assertEqual([model.router_id for model in snapshot.models], ["acme/one"])

    def test_auto_prefix_is_not_overbroad(self) -> None:
        snapshot = ModelSnapshot([record("openrouter/autonomous")], NOW, 1)
        self.assertEqual([model.router_id for model in snapshot.models], ["openrouter/autonomous"])

    def test_snapshot_excludes_negative_openrouter_prices(self) -> None:
        negative = record("openrouter/fusion", prompt="-1", completion="-1")
        snapshot = ModelSnapshot([record("acme/one"), negative], NOW, 2)
        self.assertEqual([model.router_id for model in snapshot.models], ["acme/one"])

    def test_cross_origin_redirect_strips_authorization(self) -> None:
        request = urllib.request.Request(
            API_URL,
            headers={"Authorization": "Bearer secret"},
        )
        handler = SafeRedirectHandler()
        same_origin = handler.redirect_request(
            request,
            None,
            302,
            "Found",
            {},
            "https://openrouter.ai/redirected",
        )
        cross_origin = handler.redirect_request(
            request,
            None,
            302,
            "Found",
            {},
            "https://example.com/redirected",
        )
        self.assertEqual(same_origin.get_header("Authorization"), "Bearer secret")
        self.assertIsNone(cross_origin.get_header("Authorization"))

    def test_api_key_is_only_attached_to_openrouter_origin(self) -> None:
        store = ModelStore(self.base_dir)
        opener = Mock()
        opener.open.side_effect = [BytesIO(b"{}"), BytesIO(b"{}")]
        with patch.dict("routerview.core.os.environ", {"OPENROUTER_API_KEY": "secret"}):
            with patch("routerview.core.urllib.request.build_opener", return_value=opener):
                store.fetch_json("https://example.com/models")
                store.fetch_json(API_URL)
        external_request = opener.open.call_args_list[0].args[0]
        api_request = opener.open.call_args_list[1].args[0]
        self.assertIsNone(external_request.get_header("Authorization"))
        self.assertEqual(api_request.get_header("Authorization"), "Bearer secret")

    def test_disabled_api_key_does_not_read_environment(self) -> None:
        store = ModelStore(self.base_dir, use_api_key=False)
        opener = Mock()
        opener.open.return_value = BytesIO(b"{}")
        with patch.object(
            os.environ,
            "get",
            side_effect=AssertionError("environment was read"),
        ):
            with patch("routerview.core.urllib.request.build_opener", return_value=opener):
                store.fetch_json(API_URL)
        request = opener.open.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))

    def test_oversized_json_response_is_rejected(self) -> None:
        store = ModelStore(self.base_dir)
        opener = Mock()
        opener.open.return_value = BytesIO(b" " * (MAX_JSON_RESPONSE_BYTES + 1))
        with patch("routerview.core.urllib.request.build_opener", return_value=opener):
            with self.assertRaisesRegex(RouterViewError, "oversized"):
                store.fetch_json(API_URL)


if __name__ == "__main__":
    unittest.main()
