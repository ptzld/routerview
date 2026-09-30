from __future__ import annotations

import threading
import unittest
from datetime import datetime, timezone
from typing import Optional
from unittest.mock import patch

from textual.widgets import Checkbox, DataTable, Header, Input, Label, Static

from routerview.app import RouterViewApp
from routerview.core import FilterError, LoadResult, ModelSnapshot

from .test_core import record


class FakeUiStore:
    def __init__(
        self,
        rows: Optional[list[dict]] = None,
        state: Optional[dict] = None,
    ) -> None:
        self.saved_states: list[dict] = []
        self.load_calls: list[tuple[bool, bool]] = []
        self.state = state or {}
        self.snapshot = ModelSnapshot(
            rows
            if rows is not None
            else [
                record("acme/strong", coding=70, agentic=60),
                record(
                    "acme/economy",
                    name="Acme: Economy (free)",
                    prompt="0",
                    completion="0",
                    coding=30,
                    agentic=10,
                ),
            ],
            datetime(2026, 7, 22, 12, 0, tzinfo=timezone.utc),
            2,
        )

    def read_state(self) -> dict:
        return self.state

    def write_state(self, state: dict) -> None:
        self.saved_states.append(state)

    def load(self, *, force: bool = False, offline: bool = False) -> LoadResult:
        self.load_calls.append((force, offline))
        return LoadResult(self.snapshot, refreshed=force, stale=False)


class RouterViewAppTests(unittest.IsolatedAsyncioTestCase):
    async def wait_for(self, pilot, predicate, message: str) -> None:
        for _ in range(500):
            if predicate():
                return
            await pilot.pause(0.01)
        self.fail(message)

    async def test_live_filtering_and_status(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore(state={"sort-field": "provider", "sort-descending": False})  # type: ignore[assignment]
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.row_count, 1)
            self.assertEqual(app.theme, "flexoki")
            self.assertEqual(app.sort_field, "cost-efficiency")
            self.assertTrue(app.sort_descending)
            self.assertEqual(table.columns["cost-efficiency"].label.plain, "↓ Efficiency")

            await pilot.click("#hide-free")
            await self.wait_for(pilot, lambda: table.row_count == 2, "Free model was not shown")

            app.query_one("#search", Input).value = "strong"
            await self.wait_for(pilot, lambda: table.row_count == 1, "Search was not applied")
            self.assertIn("1 of 2 models", str(app.query_one("#status", Static).render()))

    async def test_clear_filters(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            coding = app.query_one("#min-coding", Input)
            with coding.prevent(Input.Changed):
                coding.value = "80"
            app.refresh_table()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.row_count, 0)
            app.sort_field = "provider"
            app.sort_descending = False
            with patch.object(app, "refresh_table", wraps=app.refresh_table) as refresh_table:
                app.action_clear_filters()
                await pilot.pause()
                self.assertEqual(refresh_table.call_count, 1)
            self.assertEqual(table.row_count, 1)
            self.assertTrue(app.query_one("#require-intelligence", Checkbox).value)
            self.assertFalse(app.query_one("#require-benchmark", Checkbox).value)
            self.assertEqual(app.sort_field, "cost-efficiency")
            self.assertTrue(app.sort_descending)

    async def test_empty_model_result_clears_existing_rows(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/one")])  # type: ignore[assignment]
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.row_count, 1)

            snapshot = ModelSnapshot(
                [record("openrouter/auto")],
                datetime(2026, 7, 23, 12, 0, tzinfo=timezone.utc),
                1,
            )
            app.models_loaded(
                app._load_generation,
                LoadResult(snapshot, refreshed=True, stale=False),
            )
            await pilot.pause()

            self.assertEqual(table.row_count, 0)
            self.assertEqual(app.models, [])
            self.assertIn("0 of 0 models", app.query_one("#status", Static).render().plain)

    async def test_stale_load_result_is_ignored(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/current")])  # type: ignore[assignment]
        async with app.run_test(size=(160, 50)):
            await app.workers.wait_for_complete()
            current_generation = app._load_generation
            stale_snapshot = ModelSnapshot(
                [record("acme/stale")],
                datetime(2026, 7, 21, 12, 0, tzinfo=timezone.utc),
                1,
            )

            app.models_loaded(
                current_generation - 1,
                LoadResult(stale_snapshot, refreshed=True, stale=False),
            )

            self.assertEqual([model.router_id for model in app.models], ["acme/current"])

    async def test_model_loads_are_serialized_and_newest_wins(self) -> None:
        class SequencedStore(FakeUiStore):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0
                self.first_started = threading.Event()
                self.release_first = threading.Event()

            def load(self, *, force: bool = False, offline: bool = False) -> LoadResult:
                self.calls += 1
                model_id = "acme/old" if self.calls == 1 else "acme/new"
                if self.calls == 1:
                    self.first_started.set()
                    self.release_first.wait(5)
                snapshot = ModelSnapshot(
                    [record(model_id)],
                    datetime(2026, 7, 23, 12, self.calls, tzinfo=timezone.utc),
                    1,
                )
                return LoadResult(snapshot, refreshed=force, stale=False)

        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/initial")])  # type: ignore[assignment]
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            store = SequencedStore()
            app.store = store  # type: ignore[assignment]

            app.load_models(force=True)
            try:
                await self.wait_for(
                    pilot, store.first_started.is_set, "First model load did not start"
                )
                app.load_models(force=True)
                self.assertEqual(store.calls, 1)
            finally:
                store.release_first.set()
            await app.workers.wait_for_complete()

            self.assertEqual(store.calls, 2)
            self.assertEqual([model.router_id for model in app.models], ["acme/new"])

    async def test_saved_defaults_are_overwritten_persisted_and_recalled(self) -> None:
        store = FakeUiStore()
        app = RouterViewApp()
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)) as pilot:
            await app.workers.wait_for_complete()
            for widget_id, value in (
                ("min-coding", "50"),
                ("blend-weights", "2:5"),
                ("refresh-interval", "15"),
            ):
                widget = app.query_one(f"#{widget_id}", Input)
                with widget.prevent(Input.Changed):
                    widget.value = value
            for widget_id, value in (
                ("hide-free", False),
                ("hide-batch", False),
                ("batch-only", True),
                ("input-excluded-image", True),
                ("auto-refresh", False),
            ):
                widget = app.query_one(f"#{widget_id}", Checkbox)
                with widget.prevent(Checkbox.Changed):
                    widget.value = value
            app.sort_field = "provider"
            app.sort_descending = False
            app.refresh_table()

            await pilot.click("#save-button")
            await app.workers.wait_for_complete()
            self.assertIn("Saved current settings", app.query_one("#status", Static).render().plain)
            self.assertEqual(
                store.saved_states[-1]["saved-defaults"]["input-excluded-image"],
                True,
            )
            self.assertTrue(store.saved_states[-1]["saved-defaults"]["batch-only"])

            coding = app.query_one("#min-coding", Input)
            with coding.prevent(Input.Changed):
                coding.value = "55"
            await pilot.press("s")
            await app.workers.wait_for_complete()
            self.assertEqual(
                store.saved_states[-1]["saved-defaults"]["min-coding"],
                "55",
            )

            app.query_one("#min-coding", Input).value = "80"
            app.query_one("#blend-weights", Input).value = "1:1"
            app.query_one("#refresh-interval", Input).value = "30"
            app.query_one("#hide-free", Checkbox).value = True
            app.query_one("#hide-batch", Checkbox).value = True
            app.query_one("#input-required-image", Checkbox).value = True
            app.query_one("#auto-refresh", Checkbox).value = True
            app.sort_field = "context"
            app.sort_descending = True
            await self.wait_for(
                pilot,
                lambda: (
                    bool(store.saved_states)
                    and store.saved_states[-1].get("min-coding") == "80"
                    and store.saved_states[-1].get("blend-weights") == "1:1"
                    and store.saved_states[-1].get("refresh-interval") == "30"
                    and store.saved_states[-1].get("hide-batch") is True
                    and store.saved_states[-1].get("batch-only") is False
                    and store.saved_states[-1].get("input-required-image") is True
                    and store.saved_states[-1].get("input-excluded-image") is False
                    and store.saved_states[-1].get("auto-refresh") is True
                ),
                "Debounced state was not persisted",
            )
            await app.workers.wait_for_complete()
            persisted_state = store.saved_states[-1]
            self.assertEqual(persisted_state["min-coding"], "80")
            self.assertTrue(persisted_state["hide-batch"])
            self.assertFalse(persisted_state["batch-only"])
            self.assertTrue(persisted_state["input-required-image"])
            self.assertFalse(persisted_state["input-excluded-image"])
            self.assertEqual(persisted_state["saved-defaults"]["min-coding"], "55")
            self.assertNotIn("sort-field", persisted_state)
            self.assertNotIn("sort-descending", persisted_state)

        restored_app = RouterViewApp()
        restored_app.store = FakeUiStore(state=persisted_state)  # type: ignore[assignment]
        async with restored_app.run_test(size=(250, 50)) as pilot:
            await restored_app.workers.wait_for_complete()
            self.assertEqual(restored_app.query_one("#min-coding", Input).value, "80")
            self.assertTrue(restored_app.query_one("#input-required-image", Checkbox).value)

            restored_app.action_clear_filters()
            await pilot.pause()
            self.assertEqual(restored_app.query_one("#min-coding", Input).value, "55")
            self.assertEqual(restored_app.query_one("#blend-weights", Input).value, "2:5")
            self.assertEqual(restored_app.query_one("#refresh-interval", Input).value, "15")
            self.assertFalse(restored_app.query_one("#hide-free", Checkbox).value)
            self.assertFalse(restored_app.query_one("#hide-batch", Checkbox).value)
            self.assertTrue(restored_app.query_one("#batch-only", Checkbox).value)
            self.assertFalse(restored_app.query_one("#input-required-image", Checkbox).value)
            self.assertTrue(restored_app.query_one("#input-excluded-image", Checkbox).value)
            self.assertFalse(restored_app.query_one("#auto-refresh", Checkbox).value)
            self.assertEqual(restored_app.sort_field, "provider")
            self.assertFalse(restored_app.sort_descending)

    async def test_invalid_settings_cannot_be_saved_as_defaults(self) -> None:
        store = FakeUiStore()
        app = RouterViewApp()
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)):
            await app.workers.wait_for_complete()
            coding = app.query_one("#min-coding", Input)
            with coding.prevent(Input.Changed):
                coding.value = "invalid"

            app.action_save_defaults()

            self.assertIn("Cannot save defaults", app.query_one("#status", Static).render().plain)
            self.assertFalse(any("saved-defaults" in state for state in store.saved_states))

    async def test_restored_checkbox_conflicts_are_normalized(self) -> None:
        state = {
            "require-benchmark": True,
            "hide-free": True,
            "free-only": True,
            "input-required-image": True,
            "input-excluded-image": True,
            "saved-defaults": {
                "hide-batch": True,
                "batch-only": True,
                "output-required-text": True,
                "output-excluded-text": True,
            },
        }
        app = RouterViewApp()
        app.store = FakeUiStore(state=state)  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertFalse(app.query_one("#hide-free", Checkbox).value)
            self.assertTrue(app.query_one("#free-only", Checkbox).value)
            self.assertTrue(app.query_one("#require-benchmark", Checkbox).value)
            self.assertTrue(app.query_one("#input-required-image", Checkbox).value)
            self.assertFalse(app.query_one("#input-excluded-image", Checkbox).value)

            app.action_clear_filters()
            await pilot.pause()
            self.assertFalse(app.query_one("#hide-batch", Checkbox).value)
            self.assertFalse(app.query_one("#require-benchmark", Checkbox).value)
            self.assertTrue(app.query_one("#batch-only", Checkbox).value)
            self.assertTrue(app.query_one("#output-required-text", Checkbox).value)
            self.assertFalse(app.query_one("#output-excluded-text", Checkbox).value)

    async def test_state_write_does_not_block_ui(self) -> None:
        class BlockingStore(FakeUiStore):
            def __init__(self) -> None:
                super().__init__()
                self.write_started = threading.Event()
                self.allow_write = threading.Event()

            def write_state(self, state: dict) -> None:
                self.write_started.set()
                self.allow_write.wait(5)
                super().write_state(state)

        store = BlockingStore()
        app = RouterViewApp()
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            self.assertTrue(app.save_state())
            try:
                await self.wait_for(pilot, store.write_started.is_set, "State write did not start")
                app.action_toggle_filters()
                self.assertFalse(app.query_one("#filters").display)
            finally:
                store.allow_write.set()
            await app.workers.wait_for_complete()

    async def test_filter_visibility_is_restored_and_saved(self) -> None:
        store = FakeUiStore(state={"filters-visible": False})
        app = RouterViewApp()
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            filters = app.query_one("#filters")
            self.assertFalse(filters.display)
            app.action_toggle_filters()
            await self.wait_for(
                pilot,
                lambda: (
                    bool(store.saved_states)
                    and store.saved_states[-1].get("filters-visible") is True
                ),
                "Filter visibility was not persisted",
            )
            await app.workers.wait_for_complete()
            self.assertTrue(filters.display)
            self.assertTrue(any(state["filters-visible"] for state in store.saved_states))

    async def test_clicking_header_toggles_filters_without_expanding(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            header = app.query_one(Header)
            filters = app.query_one("#filters")

            self.assertTrue(filters.display)
            await pilot.click(Header)
            await self.wait_for(pilot, lambda: not filters.display, "Header did not hide filters")
            self.assertEqual(header.region.height, 1)
            self.assertFalse(header.has_class("-tall"))

    async def test_free_options_are_mutually_exclusive(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            hide = app.query_one("#hide-free", Checkbox)
            exclusive = app.query_one("#free-only", Checkbox)
            self.assertTrue(hide.value)
            table = app.query_one("#model-table", DataTable)
            await pilot.click("#free-only")
            await self.wait_for(
                pilot,
                lambda: not hide.value and exclusive.value and table.row_count == 1,
                "Free Exclusive was not applied",
            )
            await pilot.click("#free-only")
            await self.wait_for(
                pilot,
                lambda: not hide.value and not exclusive.value and table.row_count == 2,
                "Free Exclusive was not cleared",
            )

    async def test_batch_models_are_hidden_by_default(self) -> None:
        rows = [
            record("acme/regular", name="Acme: Regular"),
            record("acme/batch", name="Acme: Bulk (batch)"),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            hide_batch = app.query_one("#hide-batch", Checkbox)
            self.assertTrue(hide_batch.value)
            self.assertTrue(app.build_filter_spec().hide_batch)
            self.assertEqual(table.row_count, 1)

            await pilot.click("#hide-batch")
            await self.wait_for(pilot, lambda: table.row_count == 2, "Batch Hide was not cleared")

            batch_only = app.query_one("#batch-only", Checkbox)
            await pilot.click("#batch-only")
            await self.wait_for(
                pilot,
                lambda: not hide_batch.value and batch_only.value and table.row_count == 1,
                "Batch Exclusive was not applied",
            )
            self.assertEqual(table.get_cell("acme/batch", "name"), "Bulk (batch)")

    async def test_header_sort_toggles_direction(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            column_key = next(key for key in table.columns if key == "context")
            column = table.columns[column_key]
            app.header_selected(DataTable.HeaderSelected(table, column_key, 2, column.label))
            await pilot.pause()
            self.assertEqual(app.sort_field, "context")
            self.assertTrue(app.sort_descending)
            app.header_selected(DataTable.HeaderSelected(table, column_key, 2, column.label))
            await pilot.pause()
            self.assertFalse(app.sort_descending)

    async def test_escape_deselects_the_model_row(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            await pilot.click("#model-table", offset=(5, 2))
            await pilot.pause()
            self.assertTrue(table.show_cursor)
            await pilot.press("escape")
            await pilot.pause()
            self.assertTrue(table.show_cursor)
            self.assertIsNone(app.screen.focused)

    async def test_modality_and_intelligence_filters(self) -> None:
        rows = [
            record(
                "acme/text", intelligence=50, coding=None, agentic=None, output_modalities=["text"]
            ),
            record("acme/image", intelligence=60, output_modalities=["text", "image"]),
            record("acme/no-intel", intelligence=None, output_modalities=["text", "image"]),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.row_count, 2)
            self.assertTrue(app.query_one("#require-intelligence", Checkbox).value)
            self.assertFalse(app.query_one("#require-benchmark", Checkbox).value)
            output_required = app.query_one("#output-required-image", Checkbox)
            output_excluded = app.query_one("#output-excluded-image", Checkbox)
            output_required.value = True
            await self.wait_for(
                pilot, lambda: table.row_count == 1, "Required modality was not applied"
            )
            output_excluded.value = True
            await self.wait_for(
                pilot,
                lambda: table.row_count == 1 and not output_required.value,
                "Excluded modality was not applied",
            )
            output_excluded.value = False
            await self.wait_for(
                pilot, lambda: table.row_count == 2, "Excluded modality was not cleared"
            )

    async def test_native_modality_checkboxes_are_colored_and_mutually_exclusive(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)) as pilot:
            await app.workers.wait_for_complete()
            required = app.query_one("#input-required-image", Checkbox)
            excluded = app.query_one("#input-excluded-image", Checkbox)

            await pilot.click("#input-required-image")
            await self.wait_for(
                pilot,
                lambda: required.value and not excluded.value,
                "Required modality did not activate",
            )
            self.assertEqual(
                required.get_visual_style("toggle--button").foreground.hex,
                "#FFAF00",
            )

            await pilot.click("#input-excluded-image")
            await self.wait_for(
                pilot,
                lambda: not required.value and excluded.value,
                "Excluded modality did not activate",
            )
            self.assertEqual(
                excluded.get_visual_style("toggle--button").foreground.hex,
                "#D75F87",
            )

            await pilot.press("space")
            await self.wait_for(
                pilot, lambda: not excluded.value, "Excluded modality did not clear"
            )

    async def test_checkbox_state_class_updates_while_focused(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            hide = app.query_one("#hide-free", Checkbox)
            hide.focus()
            self.assertTrue(hide.has_class("-on"))
            await pilot.press("space")
            await self.wait_for(
                pilot, lambda: not hide.has_class("-on"), "Checkbox class did not update"
            )

    async def test_weight_controls_are_visible_and_recompute_values(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            blend = app.query_one("#blend-weights", Input)
            efficiency = app.query_one("#efficiency-weights", Input)
            self.assertEqual(blend.region.width, 5)
            self.assertEqual(efficiency.region.width, 5)
            self.assertGreaterEqual(efficiency.region.width, 5)
            self.assertEqual(blend.value, "1:3")
            self.assertEqual(efficiency.value, "1:10")
            spec = app.build_filter_spec()
            self.assertEqual(spec.blend_input_weight, 1)
            self.assertEqual(spec.blend_output_weight, 3)
            self.assertEqual(spec.efficiency_cost_weight, 1)
            self.assertEqual(spec.efficiency_intelligence_weight, 10)
            self.assertEqual(table.get_cell("acme/strong", "blended-price").plain, "4")
            before = table.get_cell("acme/strong", "cost-efficiency").plain
            blend.value = "0:1"
            efficiency.value = "3:1"
            await self.wait_for(
                pilot,
                lambda: table.get_cell("acme/strong", "blended-price").plain == "5",
                "Weight changes were not applied",
            )
            self.assertEqual(table.get_cell("acme/strong", "blended-price").plain, "5")
            self.assertNotEqual(table.get_cell("acme/strong", "cost-efficiency").plain, before)

    async def test_visible_numeric_extrema_are_highlighted(self) -> None:
        rows = [
            record(
                "acme/low",
                context=64_000,
                created=100,
                prompt="0.000001",
                completion="0.000004",
                intelligence=30,
                coding=40,
                agentic=20,
                design_elo=1100,
            ),
            record(
                "acme/high",
                context=256_000,
                created=200,
                prompt="0.000003",
                completion="0.000012",
                intelligence=70,
                coding=80,
                agentic=60,
                design_elo=1400,
            ),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)):
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.cursor_foreground_priority, "renderable")
            self.assertEqual(table.cursor_background_priority, "renderable")
            for column in RouterViewApp.NUMERIC_COLUMNS:
                low = table.get_cell("acme/low", column)
                high = table.get_cell("acme/high", column)
                if column == "created":
                    self.assertEqual(low.plain, high.plain)
                    self.assertFalse(low.style)
                    self.assertFalse(high.style)
                    continue
                self.assertTrue(low.style)
                self.assertTrue(high.style)
                self.assertIn("black", str(low.style))
                self.assertIn("black", str(high.style))

    async def test_equal_free_prices_are_not_highlighted(self) -> None:
        rows = [
            record("acme/free-a", name="Acme: Free A (free)", prompt="0", completion="0"),
            record("acme/free-b", name="Acme: Free B (free)", prompt="0", completion="0"),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            await pilot.click("#free-only")
            await self.wait_for(
                pilot, lambda: table.row_count == 2, "Free Exclusive was not applied"
            )
            for row_id in ("acme/free-a", "acme/free-b"):
                for column in ("input-price", "output-price", "blended-price"):
                    self.assertNotIn("yellow", str(table.get_cell(row_id, column).style))
                efficiency = table.get_cell(row_id, "cost-efficiency")
                self.assertEqual(efficiency.plain, "—")
                self.assertFalse(efficiency.style)

    async def test_displayed_extrema_ties_are_highlighted_consistently(self) -> None:
        rows = [
            record("acme/exact-max", context=1_050_000, intelligence=70.04, design_elo=1400.1),
            record("acme/rounded-max", context=1_048_576, intelligence=70.03, design_elo=1400.2),
            record("acme/low", context=1_000_000, intelligence=30, design_elo=1400.3),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)):
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)

            for row_id in ("acme/exact-max", "acme/rounded-max"):
                context = table.get_cell(row_id, "context")
                intelligence = table.get_cell(row_id, "intelligence")
                self.assertEqual(context.plain, "1.05M")
                self.assertEqual(intelligence.plain, "70")
                self.assertIn("#87AFD7", str(context.style))
                self.assertIn("#87AFD7", str(intelligence.style))

            for row_id in ("acme/exact-max", "acme/rounded-max", "acme/low"):
                elo = table.get_cell(row_id, "design-code")
                self.assertEqual(elo.plain, "1400")
                self.assertFalse(elo.style)

    async def test_auto_refresh_defaults_and_can_be_disabled(self) -> None:
        store = FakeUiStore()
        app = RouterViewApp()
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)) as pilot:
            await app.workers.wait_for_complete()
            auto = app.query_one("#auto-refresh", Checkbox)
            interval = app.query_one("#refresh-interval", Input)
            self.assertTrue(auto.value)
            self.assertEqual(auto.label.plain, "On")
            self.assertEqual(
                auto.parent.parent.query_one(".option-group-title").render().plain,
                "Auto Refresh",
            )
            self.assertEqual(interval.value, "60")
            self.assertEqual(app.auto_refresh_seconds(), 3600)
            self.assertIsNotNone(app._refresh_timer)
            await pilot.click("#refresh-interval")
            await pilot.press("end", "0")
            await self.wait_for(
                pilot,
                lambda: app.screen.focused is interval and interval.value == "600",
                "Refresh interval edit was not applied",
            )
            with interval.prevent(Input.Changed):
                interval.value = "60"
            app.auto_refresh_tick()
            await app.workers.wait_for_complete()
            self.assertIn((True, False), store.load_calls)
            await pilot.click("#auto-refresh")
            await self.wait_for(
                pilot,
                lambda: not auto.value and app._refresh_timer is None,
                "Auto Refresh was not disabled",
            )
            with interval.prevent(Input.Changed):
                interval.value = "1e-10000"
            with self.assertRaises(FilterError):
                app.auto_refresh_seconds()
            with interval.prevent(Input.Changed):
                interval.value = "1e10000"
            with self.assertRaises(FilterError):
                app.auto_refresh_seconds()

    async def test_copy_selected_model_id(self) -> None:
        rows = [
            record("acme/first"),
            record("acme/second"),
        ]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.click("#model-table", offset=(5, 2))
            await self.wait_for(
                pilot,
                lambda: app.selected_model_id == "acme/first",
                "First table row was not selected",
            )
            with patch(
                "routerview.app.copy_to_system_clipboard", return_value=True
            ) as system_clipboard:
                await pilot.press("m")
                await app.workers.wait_for_complete()
                self.assertEqual(app.clipboard, "acme/first")
                system_clipboard.assert_called_once_with("acme/first")
                await pilot.click("#model-table", offset=(5, 3))
                await self.wait_for(
                    pilot,
                    lambda: app.selected_model_id == "acme/second",
                    "Second table row was not selected",
                )
                await pilot.press("m")
                await app.workers.wait_for_complete()
            self.assertEqual(app.clipboard, "acme/second")
            self.assertEqual(system_clipboard.call_args_list[-1].args, ("acme/second",))
            self.assertIn(
                "Copied model ID acme/second",
                str(app.query_one("#status", Static).render()),
            )
            app.action_clear_focus()
            self.assertIsNone(app.selected_model_id)

    async def test_copy_reports_terminal_fallback(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/first")])  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.click("#model-table", offset=(5, 2))
            await self.wait_for(
                pilot,
                lambda: app.selected_model_id == "acme/first",
                "Table row was not selected",
            )
            with patch("routerview.app.copy_to_system_clipboard", return_value=False):
                app.action_copy_model_id()
                await app.workers.wait_for_complete()
            self.assertIn(
                "Sent model ID acme/first to the terminal clipboard",
                app.query_one("#status", Static).render().plain,
            )

    async def test_native_clipboard_writes_are_serialized(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/first"), record("acme/second")])  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            started = threading.Event()
            release = threading.Event()
            copied: list[str] = []

            def copy(model_id: str) -> bool:
                copied.append(model_id)
                if len(copied) == 1:
                    started.set()
                    release.wait(5)
                return True

            with patch("routerview.app.copy_to_system_clipboard", side_effect=copy):
                app.select_model("acme/first")
                app.action_copy_model_id()
                try:
                    await self.wait_for(
                        pilot, started.is_set, "First clipboard write did not start"
                    )
                    app.select_model("acme/second")
                    app.action_copy_model_id()
                    self.assertEqual(copied, ["acme/first"])
                finally:
                    release.set()
                await app.workers.wait_for_complete()

            self.assertEqual(copied, ["acme/first", "acme/second"])
            self.assertIn(
                "Copied model ID acme/second",
                app.query_one("#status", Static).render().plain,
            )

    async def test_openrouter_link_tracks_selected_model(self) -> None:
        rows = [record("acme/first"), record("acme/second")]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            link = app.query_one("#openrouter-link", Static)
            self.assertEqual(link.render().plain, "")
            await pilot.click("#model-table", offset=(5, 2))
            await self.wait_for(
                pilot,
                lambda: link.render().plain == "https://openrouter.ai/acme/first",
                "OpenRouter link was not updated",
            )
            app.action_clear_focus()
            self.assertEqual(app.query_one("#openrouter-link", Static).render().plain, "")

    async def test_hover_updates_model_link_without_table_focus(self) -> None:
        rows = [record("acme/first"), record("acme/second")]
        app = RouterViewApp()
        app.store = FakeUiStore(rows)  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            self.assertEqual(table.cursor_coordinate.row, 0)
            self.assertFalse(table.has_focus)
            await pilot.hover("#model-table", offset=(8, 3))
            await self.wait_for(
                pilot,
                lambda: app.selected_model_id == "acme/second",
                "Hover did not select a model while the table was unfocused",
            )
            self.assertFalse(table.has_focus)
            self.assertEqual(
                app.query_one("#openrouter-link", Static).render().plain,
                f"https://openrouter.ai/{app.selected_model_id}",
            )
            await pilot.hover("#model-table", offset=(8, 1))
            await self.wait_for(
                pilot, lambda: app.selected_model_id is None, "Header hover retained a model URL"
            )
            await pilot.hover("#model-table", offset=(8, 3))
            await pilot.hover("#model-table", offset=(8, 8))
            await self.wait_for(
                pilot, lambda: app.selected_model_id is None, "Empty table space retained a URL"
            )
            await pilot.hover("#model-table", offset=(8, 3))
            await pilot.hover("#search")
            await self.wait_for(
                pilot, lambda: app.selected_model_id is None, "Leaving the table retained a URL"
            )

    async def test_model_link_clears_when_table_blurs(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/first")])  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.click("#model-table", offset=(5, 2))
            link = app.query_one("#openrouter-link", Static)
            await self.wait_for(
                pilot,
                lambda: link.render().plain == "https://openrouter.ai/acme/first",
                "Model link was not set",
            )
            app.query_one("#search", Input).focus()
            await self.wait_for(pilot, lambda: not link.render().plain, "Model link was stale")
            await pilot.press("shift+tab")
            self.assertEqual(link.render().plain, "")

    async def test_cursor_selection_survives_refresh_and_tracks_keyboard_focus(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore([record("acme/first"), record("acme/second")])  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            link = app.query_one("#openrouter-link", Static)
            await pilot.click("#model-table", offset=(5, 2))
            await pilot.press("down")
            self.assertEqual(app.selected_model_id, "acme/second")

            app.sort_field = "name"
            app.sort_descending = True
            app.refresh_table()
            await self.wait_for(
                pilot,
                lambda: table.cursor_row == 0 and app.selected_model_id == "acme/second",
                "Refresh did not restore the selected model by ID",
            )
            await pilot.hover("#search")
            self.assertEqual(link.render().plain, "https://openrouter.ai/acme/second")
            await pilot.press("/")
            self.assertEqual(link.render().plain, "")
            table.focus()
            await self.wait_for(
                pilot,
                lambda: app.selected_model_id == "acme/second",
                "Refocusing an unchanged cursor did not restore the model URL",
            )

            search = app.query_one("#search", Input)
            with search.prevent(Input.Changed):
                search.value = "first"
            app.refresh_table()
            await self.wait_for(
                pilot,
                lambda: app.selected_model_id == "acme/first",
                "Removing the selected row did not select the remaining row",
            )
            with search.prevent(Input.Changed):
                search.value = "no-match"
            app.refresh_table()
            await pilot.pause(0.05)
            self.assertEqual(table.row_count, 0)
            self.assertIsNone(app.selected_model_id)
            self.assertEqual(link.render().plain, "")

    async def test_file_modality_filter_is_applied(self) -> None:
        rows = [
            record("acme/file", input_modalities=["text", "file"]),
            record("acme/text", input_modalities=["text"]),
        ]
        app = RouterViewApp()
        store = FakeUiStore(rows)
        app.store = store  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            required = app.query_one("#input-required-file", Checkbox)
            filters = app.query_one("#filters")
            self.assertTrue(filters.show_horizontal_scrollbar)
            video = app.query_one("#input-required-video", Checkbox)
            video.focus()
            await self.wait_for(
                pilot,
                lambda: (
                    video.has_focus
                    and filters.scrollable_content_region.contains_region(video.region)
                ),
                "Video filter was not revealed before tabbing to File",
            )
            await pilot.press("tab")
            await self.wait_for(
                pilot,
                lambda: (
                    required.has_focus
                    and filters.scrollable_content_region.contains_region(required.region)
                ),
                "Tab did not bring the File filter fully into view",
            )
            await pilot.press("space")
            await self.wait_for(
                pilot, lambda: table.row_count == 1, "File modality filter was not applied"
            )
            self.assertEqual(table.get_row_at(0)[1], "file")
            await pilot.click("#input-excluded-file")
            await self.wait_for(
                pilot,
                lambda: not required.value and table.get_row_at(0)[1] == "text",
                "Excluding File did not clear its requirement",
            )
            await self.wait_for(
                pilot,
                lambda: bool(store.saved_states) and store.saved_states[-1]["input-excluded-file"],
                "File filter was not persisted",
            )
            if app._state_timer is not None:
                app._state_timer.stop()
                app._state_timer = None
            app.save_state()
            await app.workers.wait_for_complete()
            state = dict(store.saved_states[-1])
            self.assertTrue(state["input-excluded-file"])
            self.assertFalse(state["input-required-file"])

        restored = RouterViewApp()
        restored.store = FakeUiStore(rows, state=state)  # type: ignore[assignment]
        async with restored.run_test(size=(180, 50)) as pilot:
            await restored.workers.wait_for_complete()
            restored.refresh_table()
            await self.wait_for(
                pilot,
                lambda: (
                    restored.query_one("#input-excluded-file", Checkbox).value
                    and not restored.query_one("#input-required-file", Checkbox).value
                ),
                "Restored File modality settings did not match saved state",
            )
            self.assertEqual(restored.query_one(DataTable).get_row_at(0)[1], "text")

    async def test_only_table_scrollbar_uses_space_when_needed(self) -> None:
        app = RouterViewApp(store=FakeUiStore())
        async with app.run_test(size=(320, 50)) as pilot:
            await app.workers.wait_for_complete()
            filters = app.query_one("#filters")
            table = app.query_one(DataTable)
            for width in (320, 180, 320):
                await pilot.resize_terminal(width, 50)
                await self.wait_for(
                    pilot,
                    lambda narrow=width == 180: (
                        filters.region.height == 5 and table.show_horizontal_scrollbar == narrow
                    ),
                    "The shared table scrollbar did not adapt to terminal width",
                )
                self.assertEqual(filters.scrollbar_size_horizontal, 0)
                self.assertEqual(table.region.y, filters.region.bottom)
                content_bottom = app.query_one("#column-filters").region.bottom
                self.assertEqual(table.region.y, content_bottom)

            # At this width the data fits, but the wider filter controls do not.
            await pilot.resize_terminal(250, 50)
            app.action_toggle_filters()
            await self.wait_for(
                pilot,
                lambda: not filters.display and not table.show_horizontal_scrollbar,
                "Hidden filters left unnecessary horizontal scrolling in the table",
            )
            app.action_toggle_filters()
            await self.wait_for(
                pilot,
                lambda: (
                    filters.display
                    and filters.show_horizontal_scrollbar
                    and table.show_horizontal_scrollbar
                ),
                "Showing the filters did not restore the shared scrolling range",
            )

    async def test_filter_and_table_horizontal_scrolling_stay_aligned(self) -> None:
        rows = [record(f"acme/model-{i}") for i in range(60)]
        app = RouterViewApp(store=FakeUiStore(rows))
        async with app.run_test(size=(180, 30)) as pilot:
            await app.workers.wait_for_complete()
            filters = app.query_one("#filters")
            table = app.query_one(DataTable)
            await self.wait_for(
                pilot,
                lambda: (
                    table.show_vertical_scrollbar and filters.max_scroll_x == table.max_scroll_x
                ),
                "Filter and table scroll ranges differ",
            )

            def assert_alignment() -> None:
                self.assertEqual(filters.scroll_offset.x, table.scroll_offset.x)
                for index, control in enumerate(app.query(".column-field, .filter-gap")):
                    self.assertEqual(
                        control.region.x,
                        table.content_region.x
                        + table._get_column_region(index).x
                        - table.scroll_offset.x,
                    )
                self.assertEqual(
                    app.query_one("#modality-filters").region.x,
                    table.content_region.x
                    + table._get_column_region(16).x
                    + 1
                    - table.scroll_offset.x,
                )

            for source, x in ((filters, filters.max_scroll_x), (table, 30), (filters, 0)):
                source.scroll_to(x=x, animate=False)
                await self.wait_for(
                    pilot,
                    lambda expected=x: (
                        filters.scroll_offset.x == expected and table.scroll_offset.x == expected
                    ),
                    "Scrolling did not synchronize the filters and table",
                )
                await pilot.pause(0.05)
                assert_alignment()

            # Changing the row count removes the vertical scrollbar and changes
            # the viewport widths; the shared horizontal range must adapt.
            search = app.query_one("#search", Input)
            with search.prevent(Input.Changed):
                search.value = "model-59"
            app.refresh_table()
            await self.wait_for(
                pilot,
                lambda: (
                    not table.show_vertical_scrollbar and filters.max_scroll_x == table.max_scroll_x
                ),
                "Scroll ranges diverged when the vertical scrollbar disappeared",
            )
            filters.scroll_to(x=filters.max_scroll_x, animate=False)
            await pilot.pause(0.05)
            assert_alignment()
            app.action_focus_search()
            await self.wait_for(
                pilot,
                lambda: filters.scrollable_content_region.contains_region(search.region),
                "Search shortcut did not reveal its control after scrolling right",
            )
            await pilot.pause(0.05)
            assert_alignment()

            await pilot.resize_terminal(320, 50)
            await self.wait_for(
                pilot,
                lambda: filters.scroll_x == table.scroll_x == 0,
                "Widening the terminal did not reset the horizontal offset",
            )
            await pilot.pause(0.05)
            assert_alignment()

    async def test_hover_is_enabled_before_table_focus(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(180, 50)) as pilot:
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            self.assertTrue(table.show_cursor)
            self.assertFalse(table.has_focus)
            self.assertEqual(table.cursor_row, 0)
            self.assertEqual(app.query_one("#openrouter-link", Static).render().plain, "")
            x = table.content_region.x + 2
            y = table.content_region.y + 1
            hover_background = table.get_component_rich_style("datatable--hover").bgcolor
            await pilot.hover("#model-table", offset=(8, 2))
            await self.wait_for(
                pilot,
                lambda: app.screen.get_style_at(x, y).bgcolor == hover_background,
                "The row-zero cursor masked the hover highlight",
            )
            self.assertEqual(app.selected_model_id, "acme/strong")
            await pilot.click("#model-table", offset=(8, 2))
            await pilot.press("escape")
            await self.wait_for(
                pilot, lambda: app.selected_model_id is None, "Escape did not deselect the model"
            )
            self.assertNotEqual(app.screen.get_style_at(x, y).bgcolor, hover_background)
            await pilot.hover("#model-table", offset=(9, 2))
            await self.wait_for(
                pilot,
                lambda: app.screen.get_style_at(x, y).bgcolor == hover_background,
                "The previous cursor masked the hover highlight after deselecting",
            )
            self.assertEqual(app.selected_model_id, "acme/strong")

    async def test_compact_layout_alignment_and_sort_header_widths(self) -> None:
        app = RouterViewApp()
        app.store = FakeUiStore()  # type: ignore[assignment]
        async with app.run_test(size=(250, 50)):
            await app.workers.wait_for_complete()
            table = app.query_one("#model-table", DataTable)
            expected_widths = {
                "created": 12,
                "context": 10,
                "input-price": 12,
                "output-price": 13,
                "blended-price": 12,
                "cost-efficiency": 13,
                "intelligence": 14,
                "coding": 9,
                "agentic": 10,
                "input-modalities": 14,
                "output-modalities": 15,
            }
            for column, width in expected_widths.items():
                self.assertEqual(table.columns[column].width, width)
                app.sort_field = column
                app.sort_descending = True
                app.update_sort_headers()
                self.assertTrue(table.columns[column].label.plain.startswith("↓ "))
                self.assertLessEqual(len(table.columns[column].label.plain), width)
            filter_cells = list(app.query(".column-field, .filter-gap"))
            self.assertEqual(len(filter_cells), 16)
            for index, filter_cell in enumerate(filter_cells):
                table_region = table._get_column_region(index)
                self.assertEqual(
                    filter_cell.region.x,
                    table.content_region.x + table_region.x,
                )
                self.assertEqual(filter_cell.region.width, table_region.width)
            self.assertGreater(
                app.query_one("#column-filters").region.y,
                app.query_one(Header).region.bottom,
            )
            modalities = app.query_one("#modality-filters")
            self.assertEqual(
                modalities.region.x,
                table.content_region.x + table._get_column_region(16).x + 1,
            )
            self.assertEqual(
                app.query_one("#input-required-text", Checkbox).region.y,
                modalities.region.y,
            )
            self.assertEqual(
                app.query_one("#input-excluded-text", Checkbox).region.y,
                modalities.region.y + 1,
            )
            self.assertEqual(
                app.query_one("#output-required-text", Checkbox).region.y,
                modalities.region.y + 2,
            )
            self.assertEqual(
                app.query_one("#output-excluded-text", Checkbox).region.y,
                modalities.region.y + 3,
            )
            self.assertEqual(
                app.query_one("#input-required-text", Checkbox).region.x,
                app.query_one("#input-excluded-text", Checkbox).region.x,
            )
            self.assertEqual(
                app.query_one("#input-required-text", Checkbox).region.x,
                app.query_one("#output-excluded-text", Checkbox).region.x,
            )
            modality_labels = list(app.query(".modality-label"))
            self.assertEqual(
                [label.render().plain for label in modality_labels],
                [
                    "Input modalities required",
                    "Input modalities excluded",
                    "Output modalities required",
                    "Output modalities excluded",
                ],
            )
            self.assertEqual(RouterViewApp.COLUMN_LABELS["input-modalities"], "Input modal.")
            self.assertEqual(RouterViewApp.COLUMN_LABELS["output-modalities"], "Output modal.")
            self.assertEqual(RouterViewApp.COLUMN_LABELS["intelligence"], "Intelligence")
            self.assertEqual(len(app.query(".column-note")), 0)
            for field_input in app.query("#column-filters Input"):
                self.assertEqual(field_input.region.height, 1)
            self.assertEqual(app.query_one("#provider", Input).placeholder, "search")
            self.assertEqual(app.query_one("#search", Input).placeholder, "search")
            expected_filter_labels = {
                "created-since": "Created since",
                "min-context": "Min Context",
                "max-input-price": "Max Input",
                "max-output-price": "Max Output",
                "max-blended-price": "Max Blend",
                "min-efficiency": "Min Efficiency",
                "min-intelligence": "Min Intel.",
                "min-coding": "Min Coding",
                "min-agentic": "Min Agentic",
                "min-design-code": "Min Elo",
            }
            for field_id, expected_label in expected_filter_labels.items():
                self.assertEqual(
                    app.query_one(f"#{field_id}", Input).parent.query_one(Label).render().plain,
                    expected_label,
                )
            settings = app.query_one("#settings-options")
            self.assertEqual(
                settings.region.bottom,
                app.query_one("#column-filters").region.y,
            )
            self.assertEqual(settings.region.y + 1, modalities.region.y)
            self.assertEqual(
                app.query_one("#column-filters").region.y,
                modalities.region.y + 2,
            )
            filters = app.query_one("#filters")
            self.assertEqual(filters.region.height, 5)
            self.assertGreaterEqual(app.query_one("#refresh-button").region.width, 9)
            self.assertGreaterEqual(app.query_one("#clear-button").region.width, 7)
            self.assertGreaterEqual(app.query_one("#save-button").region.width, 7)
            self.assertEqual(
                [button.id for button in app.query("#formula-actions Button")],
                ["refresh-button", "clear-button", "save-button"],
            )
            self.assertEqual(
                [button.label.plain for button in app.query("#formula-actions Button")],
                ["Refresh", "Clear", "Save"],
            )
            action_bindings = {
                binding.key: binding.description
                for binding in RouterViewApp.BINDINGS
                if binding.key in {"r", "c", "s", "m"}
            }
            self.assertEqual(
                action_bindings,
                {
                    "r": "Refresh",
                    "c": "Clear",
                    "s": "Save",
                    "m": "Copy Model ID",
                },
            )
            self.assertEqual(
                app.query_one("#refresh-button").region.y,
                settings.region.y,
            )
            self.assertEqual(app.query_one("#refresh-button").region.height, 3)
            blend = app.query_one("#blend-weights", Input)
            efficiency = app.query_one("#efficiency-weights", Input)
            formula_actions = app.query_one("#formula-actions")
            formula_separator = app.query_one("#formula-separator")
            self.assertEqual(formula_actions.region.x, settings.content_region.x)
            self.assertEqual(formula_actions.region.right, blend.parent.parent.region.x)
            self.assertEqual(
                formula_separator.region.x,
                app.query_one("#save-button").region.right + 1,
            )
            self.assertEqual(
                formula_separator.region.right + 1,
                blend.parent.parent.region.x,
            )
            self.assertEqual(
                blend.parent.parent.query_one(Label).render().plain,
                "Blend",
            )
            self.assertEqual(
                efficiency.parent.parent.query_one(Label).render().plain,
                "Efficiency",
            )
            self.assertEqual(
                blend.parent.query_one(".ratio-description").render().plain,
                "Input:Output",
            )
            self.assertEqual(
                efficiency.parent.query_one(".ratio-description").render().plain,
                "Cost:Intelligence",
            )
            self.assertEqual(
                blend.parent.query_one(".ratio-description").region.y,
                blend.region.y,
            )
            self.assertEqual(
                efficiency.parent.query_one(".ratio-description").region.y,
                efficiency.region.y,
            )
            self.assertEqual(
                blend.region.x,
                blend.parent.query_one(".ratio-description").region.right + 2,
            )
            self.assertEqual(
                efficiency.region.x,
                efficiency.parent.query_one(".ratio-description").region.right + 1,
            )
            intelligence = app.query_one("#require-intelligence", Checkbox)
            self.assertEqual(intelligence.label.plain, "Intelligence")
            self.assertGreaterEqual(intelligence.region.width, 17)
            self.assertEqual(
                app.query_one("#require-benchmark", Checkbox).label.plain,
                "Coding/Agentic",
            )
            self.assertFalse(app.query_one("#require-benchmark", Checkbox).value)
            self.assertEqual(
                app.query_one("#free-options .option-group-title").render().plain,
                "Free Models",
            )
            self.assertEqual(
                app.query_one("#batch-options .option-group-title").render().plain,
                "Batch Models",
            )
            for group_id in ("free-options", "batch-options"):
                checkboxes = list(app.query(f"#{group_id} Checkbox"))
                self.assertEqual(
                    [checkbox.label.plain for checkbox in checkboxes],
                    ["Exclusive", "Hide"],
                )
                self.assertTrue(checkboxes[1].has_class("hide-check"))
            auto = app.query_one("#auto-refresh", Checkbox)
            interval = app.query_one("#refresh-interval", Input)
            self.assertEqual(interval.region.y, auto.region.y)
            self.assertEqual(interval.region.x, auto.region.right)
            self.assertEqual(blend.placeholder, "1:3")
            self.assertEqual(efficiency.placeholder, "1:10")
            for field in app.query(".column-field"):
                label = field.query_one(Label)
                self.assertLessEqual(len(label.render().plain), label.content_region.width)
            with blend.prevent(Input.Changed):
                blend.value = ""
            with efficiency.prevent(Input.Changed):
                efficiency.value = ""
            spec = app.build_filter_spec()
            self.assertEqual((spec.blend_input_weight, spec.blend_output_weight), (1, 3))
            self.assertEqual(
                (spec.efficiency_cost_weight, spec.efficiency_intelligence_weight),
                (1, 10),
            )
            for gap in app.query(".filter-gap"):
                self.assertEqual(str(gap.render()), "")
                self.assertEqual(gap.styles.border_bottom[0], "solid")


if __name__ == "__main__":
    unittest.main()
