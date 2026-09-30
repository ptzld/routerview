#!/usr/bin/env python3
from __future__ import annotations

import math
import threading
from dataclasses import replace
from typing import Any, Optional

try:
    from rich.text import Text
    from textual import events, on, work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical
    from textual.coordinate import Coordinate
    from textual.css.query import NoMatches
    from textual.geometry import Size
    from textual.message import Message
    from textual.theme import BUILTIN_THEMES
    from textual.widget import Widget
    from textual.widgets import (
        Button,
        Checkbox,
        DataTable,
        Footer,
        Header,
        Input,
        Label,
        Static,
    )
except ModuleNotFoundError as exc:
    if exc.name in {"textual", "rich"}:
        raise SystemExit("Textual is required. Install the package with: pip install .") from exc
    raise

from .core import (
    MODALITIES,
    FilterError,
    FilterSpec,
    LoadResult,
    Model,
    ModelStore,
    RouterViewError,
    copy_to_system_clipboard,
    filter_and_sort_models,
    human_created,
    human_decimal,
    human_tokens,
    parse_created_since,
    parse_filter_decimal,
    parse_token_count,
    parse_weight_ratio,
)
from .paths import default_data_dir

ROUTERVIEW_THEME = replace(
    BUILTIN_THEMES["flexoki"],
    primary="#5F5F87",
    accent="#5F5F87",
    success="#FFAF00",
    variables={
        **BUILTIN_THEMES["flexoki"].variables,
        "routerview-best": "#87AFD7",
        "routerview-worst": "#D75F87",
        "routerview-table-border": "#FFAF00",
        "routerview-selected": "#FFAF00",
        "footer-key-foreground": "#FFAF00",
        "scrollbar": "#6C6C6C",
        "scrollbar-hover": "#808080",
        "scrollbar-active": "#A9A9A9",
        "scrollbar-background": "#262626",
        "scrollbar-background-hover": "#262626",
        "scrollbar-background-active": "#262626",
        "scrollbar-corner-color": "#262626",
    },
)


class RouterViewHeader(Header):
    def _on_click(self, event: events.Click) -> None:
        event.prevent_default()
        self.app.action_toggle_filters()


class FilterPanel(Vertical):
    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        self.call_after_refresh(self.reveal_control, event.widget)

    def reveal_control(self, widget: Widget) -> None:
        # Textual's automatic reveal uses virtual regions, which omit the
        # absolute modality panel's offset. Use the laid-out screen regions.
        if not self.display or not widget.has_focus:
            return
        viewport = self.scrollable_content_region
        region = widget.region
        delta = min(0, region.x - viewport.x) or max(0, region.right - viewport.right)
        if delta:
            self.scroll_to(x=self.scroll_x + delta, animate=False, immediate=True)


class ModelTable(DataTable):
    """Keep the remembered keyboard cursor separate from the visible highlight."""

    minimum_virtual_width = 0

    class HighlightChanged(Message):
        """The visible model highlight may have changed."""

    def validate_virtual_size(self, size: Size) -> Size:
        # The filter controls extend past the last model column. Allow the
        # same horizontal travel without adding a fake data column.
        return Size(max(size.width, self.minimum_virtual_width), size.height)

    @property
    def highlighted_model_id(self) -> Optional[str]:
        if not self.show_cursor:
            return None
        if self.has_focus:
            row = self.cursor_row
        elif self._show_hover_cursor:
            row = self.hover_row
        else:
            return None
        if 0 <= row < self.row_count:
            return str(self.ordered_rows[row].key.value)
        return None

    def update_highlight(self) -> None:
        # Textual paints the cursor over hover, even while unfocused. Give the
        # remembered cursor row the hover style only when it is actually hovered.
        self.set_class(
            not self.has_focus and self._show_hover_cursor and self.hover_row == self.cursor_row,
            "hovered-cursor",
        )
        self.post_message(self.HighlightChanged())

    def _set_hover_cursor(self, active: bool) -> None:
        super()._set_hover_cursor(active)
        self.update_highlight()

    def watch_hover_coordinate(self, old: Coordinate, value: Coordinate) -> None:
        super().watch_hover_coordinate(old, value)
        self.update_highlight()

    def on_focus(self) -> None:
        self.update_highlight()

    def on_blur(self) -> None:
        self.clear_hover()

    def clear_hover(self) -> None:
        self._set_hover_cursor(False)


class RouterViewApp(App[None]):
    TITLE = "RouterView"
    SUB_TITLE = "OpenRouter pricing, capabilities and benchmark scores"

    SEPARATOR_KEYS = {"cost-start", "efficiency-start", "score-start", "score-end"}
    COLUMNS = (
        ("provider", "Provider", 14),
        ("name", "Model", 30),
        ("created", "Created", 12),
        ("context", "Context", 10),
        ("cost-start", "│", 1),
        ("input-price", "Input $/M", 12),
        ("output-price", "Output $/M", 13),
        ("blended-price", "Blend $/M", 12),
        ("efficiency-start", "│", 1),
        ("cost-efficiency", "Efficiency", 13),
        ("score-start", "│", 1),
        ("intelligence", "Intelligence", 14),
        ("coding", "Coding", 9),
        ("agentic", "Agentic", 10),
        ("design-code", "Elo", 7),
        ("score-end", "│", 1),
        ("input-modalities", "Input modal.", 14),
        ("output-modalities", "Output modal.", 15),
    )
    COLUMN_LABELS = {
        key: label
        for key, label, _ in COLUMNS
        if key not in {"cost-start", "efficiency-start", "score-start", "score-end"}
    }
    NUMERIC_COLUMNS = {
        "created",
        "context",
        "input-price",
        "output-price",
        "blended-price",
        "cost-efficiency",
        "intelligence",
        "coding",
        "agentic",
        "design-code",
    }
    LOWER_IS_BETTER = {"input-price", "output-price", "blended-price"}
    DEFAULT_DESCENDING = {
        "provider": False,
        "name": False,
        "created": True,
        "context": True,
        "input-price": False,
        "output-price": False,
        "blended-price": False,
        "cost-efficiency": True,
        "intelligence": True,
        "coding": True,
        "agentic": True,
        "design-code": True,
        "input-modalities": False,
        "output-modalities": False,
    }
    DEFAULT_INPUT_VALUES = {
        "provider": "",
        "search": "",
        "created-since": "",
        "min-context": "",
        "max-input-price": "",
        "max-output-price": "",
        "max-blended-price": "",
        "min-efficiency": "",
        "min-intelligence": "",
        "min-coding": "",
        "min-agentic": "",
        "min-design-code": "",
        "blend-weights": "1:3",
        "efficiency-weights": "1:10",
    }
    GENERAL_CHECKBOX_DEFAULTS = {
        "hide-free": True,
        "hide-batch": True,
        "free-only": False,
        "batch-only": False,
        "require-benchmark": False,
        "require-intelligence": True,
        "auto-refresh": True,
    }
    SETTINGS_INPUT_DEFAULTS = {"refresh-interval": "60"}
    FILTERS_VISIBLE_STATE_KEY = "filters-visible"
    SAVED_DEFAULTS_STATE_KEY = "saved-defaults"
    MODALITY_CHECKBOX_IDS = {
        f"{direction}-{mode}-{modality}": (direction, mode, modality)
        for direction in ("input", "output")
        for mode in ("required", "excluded")
        for modality in MODALITIES
    }

    CSS = """
    Screen { layout: vertical; }
    Header { dock: top; }
    HeaderIcon { display: none; }
    Footer { dock: bottom; }
    #status-row {
        width: 100%;
        height: 1;
    }
    #status {
        width: 1fr;
        height: 1;
        color: $text-muted;
        padding-left: 1;
    }
    #openrouter-link {
        width: auto;
        height: 1;
        margin-right: 1;
        padding: 0 1;
        color: $routerview-selected;
    }
    #filters, #column-filters, #settings-options, #model-table {
        scrollbar-color: $scrollbar;
        scrollbar-color-hover: $scrollbar-hover;
        scrollbar-color-active: $scrollbar-active;
        scrollbar-background: $scrollbar-background;
        scrollbar-background-hover: $scrollbar-background-hover;
        scrollbar-background-active: $scrollbar-background-active;
        scrollbar-corner-color: $scrollbar-corner-color;
    }
    #main { height: 1fr; padding: 0 1; }
    #refresh-button, #clear-button, #save-button {
        height: 3;
        min-height: 3;
        margin-left: 1;
        padding: 0;
        border: none;
        background: $surface-lighten-1;
        color: $text;
        content-align: center middle;
    }

    #refresh-button { width: 9; min-width: 9; }
    #clear-button, #save-button { width: 7; min-width: 7; }
    #refresh-button:focus, #clear-button:focus, #save-button:focus,
    #refresh-button:hover, #clear-button:hover, #save-button:hover {
        background: $surface-lighten-1;
        color: $text;
        text-style: none;
    }

    #filters {
        height: auto;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
        layers: base modalities;
        margin-top: 1;
        margin-bottom: 0;
        padding: 0;
        background: $surface;
    }

    #column-filters {
        min-width: 271;
        layer: base;
        height: 2;
        padding-left: 1;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
    }

    .column-field {
        height: 2;
        margin: 0;
        padding: 0;
        background: $surface;
    }
    .score-filter { background-tint: $accent 5%; }
    .column-field Label { height: 1; color: $text-muted; padding-left: 1; }
    .column-field Input {
        height: 1;
        border: none;
        background: $surface-lighten-1;
        padding: 0 1;
    }

    Input:focus {
        border: none;
        background: $surface-lighten-1;
    }
    Input > .input--selection { background: transparent; color: $text; }

    .provider-column { width: 16; }
    .name-column { width: 32; }
    .created-column { width: 14; }
    .context-column { width: 12; }
    .input-price-column { width: 14; }
    .output-price-column { width: 15; }
    .blended-price-column { width: 14; }
    .efficiency-column { width: 15; }
    .score-column { width: 10; }
    .intelligence-column { width: 16; }
    .coding-column { width: 11; }
    .agentic-column { width: 12; }
    .elo-column { width: 9; }
    .filter-gap {
        width: 3;
        height: 2;
        background: $surface;
        border-bottom: solid $surface-lighten-2;
    }

    .weight-field {
        width: 18;
        height: 2;
        padding-right: 1;
        border-right: solid $surface-lighten-2;
    }
    .weight-field Label {
        width: 1fr;
        height: 1;
        color: $text-muted;
        padding-left: 0;
    }
    .weight-field Input {
        width: 5;
        height: 1;
        margin-left: 1;
        border: none;
        background: $surface-lighten-1;
        padding: 0;
    }
    .weight-field Input:focus {
        border: none;
        background: $surface-lighten-1;
    }
    .ratio-control { width: 1fr; height: 1; }
    .ratio-description { width: 12; height: 1; color: $text-muted; }
    .blend-weight-field { width: 21; }
    #blend-weights { width: 5; min-width: 5; margin-left: 2; }
    .efficiency-weight-field { width: 27; margin-left: 1; }
    .efficiency-weight-field .ratio-description { width: 19; }
    #require-options, #free-options, #batch-options, #auto-refresh-options {
        margin-left: 1;
    }
    #formula-actions { width: 29; min-width: 29; height: 3; align-horizontal: left; }
    #formula-separator {
        width: 1;
        min-width: 1;
        height: 2;
        margin: 0 1;
        border-left: solid $surface-lighten-2;
    }

    #settings-options {
        min-width: 271;
        layer: base;
        height: 3;
        padding: 0 0 0 1;
        background: $surface;
        border-bottom: solid $surface-lighten-2;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
    }
    .option-group {
        width: auto;
        height: 2;
        min-width: 0;
        margin-right: 1;
        padding-right: 1;
        border-right: solid $surface-lighten-2;
        background-tint: $foreground 3%;
    }
    .option-group-title {
        width: auto;
        height: 1;
        color: $text-muted;
        text-style: bold;
    }
    .option-choices { width: auto; height: 1; }

    #modality-filters {
        position: absolute;
        layer: modalities;
        offset: 194 1;
        width: 77;
        min-width: 77;
        height: 4;
        background: $surface;
    }
    .modality-placeholder { width: 77; min-width: 77; height: 2; }
    #column-filters .modality-placeholder {
        border-bottom: solid $surface-lighten-2;
    }
    .modality-row { width: 77; height: 1; }
    .modality-label { width: 27; height: 1; color: $text-muted; }
    .filter-check.modality-check { width: 10; min-width: 10; }
    .filter-check.modality-required.-on > .toggle--button { color: $routerview-selected; }
    .filter-check.modality-excluded.-on > .toggle--button { color: $routerview-worst; }

    .filter-check {
        width: auto;
        height: 1;
        min-width: 7;
        margin-right: 0;
        padding: 0;
        border: none;
        background: transparent;
    }
    .filter-check:focus, .filter-check:hover {
        border: none;
        background: transparent;
        background-tint: transparent;
        color: $text;
        text-style: none;
    }
    .filter-check > .toggle--button {
        color: $panel-darken-2;
        background: $panel;
        text-style: none;
    }
    .filter-check.-on > .toggle--button {
        color: $text-success;
        background: $panel;
        text-style: bold;
    }
    .filter-check.hide-check.-on > .toggle--button {
        color: $routerview-worst;
    }
    .filter-check:focus > .toggle--label,
    .filter-check:hover > .toggle--label {
        color: $text;
        background: transparent;
        text-style: none;
    }
    #free-options { width: 26; min-width: 26; }
    #hide-free { width: 9; min-width: 9; }
    #free-only { width: 15; min-width: 15; }
    #batch-options { width: 26; min-width: 26; }
    #hide-batch { width: 9; min-width: 9; }
    #batch-only { width: 15; min-width: 15; }
    #require-options { width: 37; min-width: 37; }
    #require-intelligence { width: 17; min-width: 17; }
    #require-benchmark { width: 19; min-width: 19; }
    #auto-refresh-options {
        width: 20;
        min-width: 20;
    }
    #auto-refresh {
        width: 8;
        min-width: 8;
    }
    #refresh-control {
        width: 18;
        height: 1;
    }
    #refresh-interval {
        width: 6;
        height: 1;
        border: none;
        padding: 0;
        background: $surface-lighten-1;
    }
    #refresh-interval:focus {
        border: none;
        background: $surface-lighten-1;
    }
    #refresh-unit { width: 4; height: 1; color: $text-muted; }

    #model-table { height: 1fr; border: round $routerview-table-border; }
    #model-table:focus { border: round $routerview-table-border; }
    #model-table > .datatable--cursor { background: transparent; }
    #model-table.hovered-cursor > .datatable--cursor { background: $surface-lighten-2; }
    #model-table:focus > .datatable--cursor { background: $accent; }
    #model-table > .datatable--hover { background: $surface-lighten-2; }
    #model-table > .datatable--header-cursor { background: $surface; color: $text; }
    #model-table > .datatable--header-hover { background: $surface-lighten-1; color: $text; }

    .filter-error { color: $error; }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search"),
        Binding("f", "toggle_filters", "Filters"),
        Binding("r", "refresh", "Refresh"),
        Binding("c", "clear_filters", "Clear"),
        Binding("s", "save_defaults", "Save"),
        Binding("m", "copy_model_id", "Copy Model ID"),
        Binding("escape", "clear_focus", "Deselect", show=False, priority=True),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        store: Optional[ModelStore] = None,
        *,
        offline: bool = False,
    ) -> None:
        super().__init__()
        self.register_theme(ROUTERVIEW_THEME)
        self.theme = "flexoki"
        self.store = store or ModelStore(default_data_dir())
        self.offline = offline
        self.models: list[Model] = []
        self.load_result: Optional[LoadResult] = None
        self.sort_field = "cost-efficiency"
        self.sort_descending = True
        self._restoring_state = False
        self._state_timer: Any = None
        self._refresh_timer: Any = None
        self._load_generation = 0
        self._clipboard_generation = 0
        self._state_save_generation = 0
        self._load_lock = threading.Lock()
        self._clipboard_lock = threading.Lock()
        self._state_write_lock = threading.Lock()
        self._shutting_down = False
        self._defaults_save_pending = False
        self._pending_defaults_rollback: Optional[dict[str, Any]] = None
        self._pending_defaults_message: Optional[str] = None
        self.selected_model_id: Optional[str] = None
        self._models_by_id: dict[str, Model] = {}
        self._saved_defaults: Optional[dict[str, Any]] = None
        self._syncing_horizontal_scroll = False

    @staticmethod
    def filter_checkbox(
        label: str, widget_id: str, *, value: bool = False, extra_classes: str = ""
    ) -> Checkbox:
        return Checkbox(
            label,
            value=value,
            id=widget_id,
            classes=f"filter-check {extra_classes}".strip(),
            compact=True,
        )

    def compose(self) -> ComposeResult:
        yield RouterViewHeader()
        with Vertical(id="main"):
            with FilterPanel(id="filters"):
                with Horizontal(id="settings-options"):
                    with Horizontal(id="formula-actions"):
                        yield Button("Refresh", id="refresh-button")
                        yield Button("Clear", id="clear-button")
                        yield Button("Save", id="save-button")
                        yield Static("", id="formula-separator")
                    with Vertical(classes="weight-field blend-weight-field"):
                        yield Label("Blend")
                        with Horizontal(classes="ratio-control"):
                            yield Static("Input:Output", classes="ratio-description")
                            yield Input(
                                "1:3",
                                placeholder="1:3",
                                id="blend-weights",
                                select_on_focus=True,
                            )
                    with Vertical(classes="weight-field efficiency-weight-field"):
                        yield Label("Efficiency")
                        with Horizontal(classes="ratio-control"):
                            yield Static("Cost:Intelligence", classes="ratio-description")
                            yield Input(
                                "1:10",
                                placeholder="1:10",
                                id="efficiency-weights",
                                select_on_focus=True,
                            )
                    with Vertical(id="require-options", classes="option-group"):
                        yield Static("Require", classes="option-group-title")
                        with Horizontal(classes="option-choices"):
                            yield self.filter_checkbox(
                                "Intelligence",
                                "require-intelligence",
                                value=True,
                            )
                            yield self.filter_checkbox(
                                "Coding/Agentic",
                                "require-benchmark",
                                value=False,
                            )
                    with Vertical(id="free-options", classes="option-group"):
                        yield Static("Free Models", classes="option-group-title")
                        with Horizontal(classes="option-choices"):
                            yield self.filter_checkbox("Exclusive", "free-only")
                            yield self.filter_checkbox(
                                "Hide",
                                "hide-free",
                                value=True,
                                extra_classes="hide-check",
                            )
                    with Vertical(id="batch-options", classes="option-group"):
                        yield Static("Batch Models", classes="option-group-title")
                        with Horizontal(classes="option-choices"):
                            yield self.filter_checkbox("Exclusive", "batch-only")
                            yield self.filter_checkbox(
                                "Hide",
                                "hide-batch",
                                value=True,
                                extra_classes="hide-check",
                            )
                    with Vertical(id="auto-refresh-options", classes="option-group"):
                        yield Static("Auto Refresh", classes="option-group-title")
                        with Horizontal(id="refresh-control"):
                            yield self.filter_checkbox("On", "auto-refresh", value=True)
                            yield Input(
                                "60",
                                placeholder="60",
                                id="refresh-interval",
                                select_on_focus=True,
                            )
                            yield Static("min", id="refresh-unit")
                    yield Static("", classes="modality-placeholder")
                with Horizontal(id="column-filters"):
                    with Vertical(classes="column-field provider-column"):
                        yield Label("Provider")
                        yield Input(placeholder="search", id="provider")
                    with Vertical(classes="column-field name-column"):
                        yield Label("Model")
                        yield Input(placeholder="search", id="search")
                    with Vertical(classes="column-field created-column"):
                        yield Label("Created since")
                        yield Input(placeholder="YYYY-MM-DD", id="created-since")
                    with Vertical(classes="column-field context-column"):
                        yield Label("Min Context")
                        yield Input(placeholder="128k", id="min-context")
                    yield Static("", classes="filter-gap")
                    with Vertical(classes="column-field input-price-column"):
                        yield Label("Max Input")
                        yield Input(placeholder="$/M", id="max-input-price")
                    with Vertical(classes="column-field output-price-column"):
                        yield Label("Max Output")
                        yield Input(placeholder="$/M", id="max-output-price")
                    with Vertical(classes="column-field blended-price-column"):
                        yield Label("Max Blend")
                        yield Input(placeholder="$/M", id="max-blended-price")
                    yield Static("", classes="filter-gap")
                    with Vertical(classes="column-field efficiency-column"):
                        yield Label("Min Efficiency")
                        yield Input(placeholder="0-100", id="min-efficiency")
                    yield Static("", classes="filter-gap")
                    with Vertical(
                        classes="column-field score-column intelligence-column score-filter"
                    ):
                        yield Label("Min Intel.")
                        yield Input(placeholder="score", id="min-intelligence")
                    with Vertical(classes="column-field score-column coding-column score-filter"):
                        yield Label("Min Coding")
                        yield Input(placeholder="score", id="min-coding")
                    with Vertical(classes="column-field score-column agentic-column score-filter"):
                        yield Label("Min Agentic")
                        yield Input(placeholder="score", id="min-agentic")
                    with Vertical(classes="column-field elo-column score-filter"):
                        yield Label("Min Elo")
                        yield Input(placeholder="Elo", id="min-design-code")
                    yield Static("", classes="filter-gap")
                    yield Static("", classes="modality-placeholder")
                with Vertical(id="modality-filters"):
                    for direction, mode in (
                        ("input", "required"),
                        ("input", "excluded"),
                        ("output", "required"),
                        ("output", "excluded"),
                    ):
                        with Horizontal(classes="modality-row"):
                            yield Static(
                                f"{direction.title()} modalities {mode}",
                                classes="modality-label",
                            )
                            for modality in MODALITIES:
                                yield self.filter_checkbox(
                                    modality.title(),
                                    f"{direction}-{mode}-{modality}",
                                    extra_classes=f"modality-check modality-{mode}",
                                )
            yield ModelTable(
                id="model-table",
                zebra_stripes=True,
                cursor_type="row",
                show_cursor=True,
                cursor_foreground_priority="renderable",
                cursor_background_priority="renderable",
            )
            with Horizontal(id="status-row"):
                yield Static("Starting…", id="status")
                yield Static("", id="openrouter-link", markup=False)
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        table = self.query_one("#model-table", DataTable)
        for key, label, width in self.COLUMNS:
            table.add_column(label, key=key, width=width)
        filters = self.query_one("#filters", FilterPanel)
        self.watch(table, "show_vertical_scrollbar", self.align_filter_viewport)
        self.watch(filters, "scroll_x", lambda x: self.sync_horizontal_scroll(table, x))
        self.watch(table, "scroll_x", lambda x: self.sync_horizontal_scroll(filters, x))
        self.restore_state()
        self.update_horizontal_extent()
        self.update_sort_headers()
        self.set_status("Loading models…")
        self.load_models()
        self.schedule_auto_refresh()

    def align_filter_viewport(self) -> None:
        table = self.query_one("#model-table", DataTable)
        filters = self.query_one("#filters", FilterPanel)
        filters.styles.padding = (
            0,
            table.styles.gutter.right + table.scrollbar_size_vertical,
            0,
            0,
        )

    def update_horizontal_extent(self) -> None:
        table = self.query_one("#model-table", ModelTable)
        filters = self.query_one("#filters", FilterPanel)
        # Filter content is 271 cells wide with one leading cell before the
        # first column. The table already has that cell in its left border.
        table.minimum_virtual_width = 270 if filters.display else 0
        table.virtual_size = Size(
            sum(column.get_render_width(table) for column in table.columns.values()),
            table.virtual_size.height,
        )
        self.sync_horizontal_scroll(filters, table.scroll_x)

    def sync_horizontal_scroll(self, target: Widget, x: float) -> None:
        if self._syncing_horizontal_scroll:
            return
        self._syncing_horizontal_scroll = True
        try:
            target.scroll_to(x=x, animate=False, immediate=True, force=True)
        finally:
            self._syncing_horizontal_scroll = False

    def restore_state(self) -> None:
        state = self.store.read_state()
        saved_defaults = state.get(self.SAVED_DEFAULTS_STATE_KEY)
        self._saved_defaults = dict(saved_defaults) if isinstance(saved_defaults, dict) else None
        self._restoring_state = True
        try:
            self.query_one("#filters", Vertical).display = bool(
                state.get(self.FILTERS_VISIBLE_STATE_KEY, True)
            )
            for widget_id, default in self.DEFAULT_INPUT_VALUES.items():
                value = state.get(widget_id, default)
                input_widget = self.query_one(f"#{widget_id}", Input)
                with input_widget.prevent(Input.Changed):
                    input_widget.value = value if isinstance(value, str) else default
            for widget_id, default in self.SETTINGS_INPUT_DEFAULTS.items():
                value = state.get(widget_id, default)
                input_widget = self.query_one(f"#{widget_id}", Input)
                with input_widget.prevent(Input.Changed):
                    input_widget.value = value if isinstance(value, str) else default

            self.sort_field = "cost-efficiency"
            self.sort_descending = True

            checkbox_values = self.normalized_checkbox_values(state)
            for widget_id, value in checkbox_values.items():
                checkbox = self.query_one(f"#{widget_id}", Checkbox)
                with checkbox.prevent(Checkbox.Changed):
                    checkbox.value = value
        finally:
            self._restoring_state = False

    def normalized_checkbox_values(self, source: dict[str, Any]) -> dict[str, bool]:
        values: dict[str, bool] = {}
        for widget_id, default in self.GENERAL_CHECKBOX_DEFAULTS.items():
            value = source.get(widget_id, default)
            values[widget_id] = value if isinstance(value, bool) else default
        for widget_id in self.MODALITY_CHECKBOX_IDS:
            value = source.get(widget_id, False)
            values[widget_id] = value if isinstance(value, bool) else False
        if values["free-only"]:
            values["hide-free"] = False
        if values["batch-only"]:
            values["hide-batch"] = False
        for direction in ("input", "output"):
            for modality in MODALITIES:
                required_id = f"{direction}-required-{modality}"
                excluded_id = f"{direction}-excluded-{modality}"
                if values[required_id] and values[excluded_id]:
                    values[excluded_id] = False
        return values

    def collect_settings(self, *, include_sort: bool = True) -> dict[str, Any]:
        settings: dict[str, Any] = {
            widget_id: self.query_one(f"#{widget_id}", Input).value
            for widget_id in (*self.DEFAULT_INPUT_VALUES, *self.SETTINGS_INPUT_DEFAULTS)
        }
        if include_sort:
            settings["sort-field"] = self.sort_field
            settings["sort-descending"] = self.sort_descending
        for widget_id in self.GENERAL_CHECKBOX_DEFAULTS:
            settings[widget_id] = self.query_one(f"#{widget_id}", Checkbox).value
        for widget_id in self.MODALITY_CHECKBOX_IDS:
            settings[widget_id] = self.query_one(f"#{widget_id}", Checkbox).value
        return settings

    def collect_state(self) -> dict[str, Any]:
        state = self.collect_settings(include_sort=False)
        state[self.FILTERS_VISIBLE_STATE_KEY] = self.query_one("#filters", Vertical).display
        if self._saved_defaults is not None:
            state[self.SAVED_DEFAULTS_STATE_KEY] = self._saved_defaults
        return state

    def save_state(
        self,
        *,
        success_message: Optional[str] = None,
        rollback_defaults: Optional[dict[str, Any]] = None,
        rollback_on_failure: bool = False,
    ) -> bool:
        try:
            state = self.collect_state()
        except NoMatches:
            return False
        if rollback_on_failure:
            self._defaults_save_pending = True
            self._pending_defaults_rollback = rollback_defaults
            self._pending_defaults_message = success_message
        elif self._defaults_save_pending:
            rollback_defaults = self._pending_defaults_rollback
            rollback_on_failure = True
            success_message = self._pending_defaults_message
        self._state_save_generation += 1
        self._write_state(
            self._state_save_generation,
            state,
            success_message,
            rollback_defaults,
            rollback_on_failure,
        )
        return True

    @work(thread=True, group="state-save")
    def _write_state(
        self,
        generation: int,
        state: dict[str, Any],
        success_message: Optional[str],
        rollback_defaults: Optional[dict[str, Any]],
        rollback_on_failure: bool,
    ) -> None:
        error: Optional[str] = None
        with self._state_write_lock:
            if generation != self._state_save_generation:
                return
            try:
                self.store.write_state(state)
            except (OSError, RuntimeError) as exc:
                error = str(exc)
        if error is not None:
            self.call_from_worker(
                self.state_save_failed,
                generation,
                error,
                rollback_defaults,
                rollback_on_failure,
            )
            return
        if success_message is not None:
            self.call_from_worker(self.state_saved, generation, success_message)

    def state_saved(self, generation: int, message: str) -> None:
        if generation == self._state_save_generation:
            self._defaults_save_pending = False
            self._pending_defaults_rollback = None
            self._pending_defaults_message = None
            self.set_status(message)

    def state_save_failed(
        self,
        generation: int,
        message: str,
        rollback_defaults: Optional[dict[str, Any]],
        rollback_on_failure: bool,
    ) -> None:
        if generation != self._state_save_generation:
            return
        if rollback_on_failure:
            self._saved_defaults = rollback_defaults
        self._defaults_save_pending = False
        self._pending_defaults_rollback = None
        self._pending_defaults_message = None
        self.notify(f"Could not save UI state: {message}", severity="warning")

    def call_from_worker(self, callback, *args: Any) -> None:
        if self._shutting_down:
            return
        try:
            self.call_from_thread(callback, *args)
        except RuntimeError:
            pass

    def schedule_state_save(self) -> None:
        if self._state_timer is not None:
            self._state_timer.stop()
        self._state_timer = self.set_timer(0.5, self.save_state)

    def auto_refresh_seconds(self) -> float:
        value = self.query_one("#refresh-interval", Input).value.strip()
        parsed = parse_filter_decimal(
            value or self.SETTINGS_INPUT_DEFAULTS["refresh-interval"],
            "Auto-refresh interval",
        )
        if parsed is None or parsed <= 0:
            raise FilterError("Auto-refresh interval must be greater than zero")
        seconds = float(parsed * 60)
        if not math.isfinite(seconds) or seconds <= 0:
            raise FilterError("Auto-refresh interval must be a finite positive number")
        return seconds

    def schedule_auto_refresh(self) -> None:
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
            self._refresh_timer = None
        if self.offline or not self.query_one("#auto-refresh", Checkbox).value:
            return
        try:
            interval = self.auto_refresh_seconds()
        except FilterError as exc:
            self.set_status(str(exc), error=True)
            return
        self._refresh_timer = self.set_interval(interval, self.auto_refresh_tick)

    def auto_refresh_tick(self) -> None:
        if self.query_one("#auto-refresh", Checkbox).value:
            self.set_status("Auto-refreshing models…")
            self.load_models(force=True)

    def selected_modalities(self, direction: str, mode: str) -> tuple[str, ...]:
        return tuple(
            modality
            for modality in MODALITIES
            if self.query_one(f"#{direction}-{mode}-{modality}", Checkbox).value
        )

    def build_filter_spec(self) -> FilterSpec:
        def value(widget_id: str) -> str:
            return self.query_one(f"#{widget_id}", Input).value

        blend_input, blend_output = parse_weight_ratio(
            value("blend-weights") or self.DEFAULT_INPUT_VALUES["blend-weights"],
            "Blend",
        )
        efficiency_cost, efficiency_intelligence = parse_weight_ratio(
            value("efficiency-weights") or self.DEFAULT_INPUT_VALUES["efficiency-weights"],
            "Efficiency",
        )
        return FilterSpec(
            search=value("search"),
            provider=value("provider"),
            min_created=parse_created_since(value("created-since")),
            min_context=parse_token_count(value("min-context"), "Minimum context"),
            max_input_price=parse_filter_decimal(value("max-input-price"), "Maximum input price"),
            max_output_price=parse_filter_decimal(
                value("max-output-price"), "Maximum output price"
            ),
            max_blended_price=parse_filter_decimal(
                value("max-blended-price"), "Maximum blended price"
            ),
            min_cost_efficiency=parse_filter_decimal(value("min-efficiency"), "Minimum efficiency"),
            min_intelligence=parse_filter_decimal(
                value("min-intelligence"), "Minimum intelligence"
            ),
            min_coding=parse_filter_decimal(value("min-coding"), "Minimum coding score"),
            min_agentic=parse_filter_decimal(value("min-agentic"), "Minimum agentic score"),
            min_design_code_elo=parse_filter_decimal(
                value("min-design-code"), "Minimum Design Arena Elo"
            ),
            required_input_modalities=self.selected_modalities("input", "required"),
            required_output_modalities=self.selected_modalities("output", "required"),
            excluded_input_modalities=self.selected_modalities("input", "excluded"),
            excluded_output_modalities=self.selected_modalities("output", "excluded"),
            blend_input_weight=blend_input,
            blend_output_weight=blend_output,
            efficiency_intelligence_weight=efficiency_intelligence,
            efficiency_cost_weight=efficiency_cost,
            hide_free=self.query_one("#hide-free", Checkbox).value,
            hide_batch=self.query_one("#hide-batch", Checkbox).value,
            free_only=self.query_one("#free-only", Checkbox).value,
            batch_only=self.query_one("#batch-only", Checkbox).value,
            require_benchmark=self.query_one("#require-benchmark", Checkbox).value,
            require_intelligence=self.query_one("#require-intelligence", Checkbox).value,
        )

    @staticmethod
    def numeric_values(model: Model, spec: FilterSpec) -> dict[str, Any]:
        blended = model.blended_cost(spec.blend_input_weight, spec.blend_output_weight)
        efficiency = model.cost_efficiency(
            spec.blend_input_weight,
            spec.blend_output_weight,
            spec.efficiency_intelligence_weight,
            spec.efficiency_cost_weight,
        )
        return {
            "created": model.created,
            "context": model.context_tokens,
            "input-price": model.input_usd_per_million,
            "output-price": model.output_usd_per_million,
            "blended-price": blended,
            "cost-efficiency": efficiency,
            "intelligence": model.intelligence_score,
            "coding": model.coding_score,
            "agentic": model.agentic_score,
            "design-code": model.design_code_elo,
        }

    def highlighted_number(self, rendered: str, best: str, worst: str) -> Text:
        if best == worst:
            return Text(rendered)
        if rendered == best:
            return Text(
                rendered,
                style=f"bold black on {self.current_theme.variables['routerview-best']}",
            )
        if rendered == worst:
            return Text(
                rendered,
                style=f"bold black on {self.current_theme.variables['routerview-worst']}",
            )
        return Text(rendered)

    def refresh_table(self) -> None:
        try:
            spec = self.build_filter_spec()
        except FilterError as exc:
            self.set_status(str(exc), error=True)
            return
        selected = filter_and_sort_models(self.models, spec, self.sort_field, self.sort_descending)
        table = self.query_one("#model-table", ModelTable)
        previous_scroll_x = table.scroll_x
        previous_selection = (
            table.ordered_rows[table.cursor_row].key.value
            if 0 <= table.cursor_row < table.row_count
            else None
        )
        table.clear_hover()
        self.clear_model_selection()
        table.clear(columns=False)
        self._models_by_id = {model.router_id: model for model in selected}
        row_values = {model: self.numeric_values(model, spec) for model in selected}

        def render_number(column_key: str, value: Any) -> str:
            if column_key == "created":
                return human_created(value)
            if column_key == "context":
                return human_tokens(value)
            places = (
                0
                if column_key == "design-code"
                else 1
                if column_key
                in {
                    "cost-efficiency",
                    "intelligence",
                    "coding",
                    "agentic",
                }
                else 2
            )
            return human_decimal(value, places)

        numeric_bounds: dict[str, tuple[str, str]] = {}
        for column_key in self.NUMERIC_COLUMNS:
            values = [
                values[column_key]
                for model, values in row_values.items()
                if values[column_key] is not None
            ]
            if values:
                minimum, maximum = min(values), max(values)
                best, worst = (
                    (minimum, maximum) if column_key in self.LOWER_IS_BETTER else (maximum, minimum)
                )
                numeric_bounds[column_key] = (
                    render_number(column_key, best),
                    render_number(column_key, worst),
                )

        def number(model: Model, column_key: str) -> Text:
            value = row_values[model][column_key]
            rendered = render_number(column_key, value)
            bounds = numeric_bounds.get(column_key)
            return (
                self.highlighted_number(rendered, *bounds) if bounds is not None else Text(rendered)
            )

        for model in selected:
            table.add_row(
                model.provider,
                model.name,
                number(model, "created"),
                number(model, "context"),
                Text("│", style="dim"),
                number(model, "input-price"),
                number(model, "output-price"),
                number(model, "blended-price"),
                Text("│", style="dim"),
                number(model, "cost-efficiency"),
                Text("│", style="dim"),
                number(model, "intelligence"),
                number(model, "coding"),
                number(model, "agentic"),
                number(model, "design-code"),
                Text("│", style="dim"),
                model.input_modalities_text,
                model.output_modalities_text,
                key=model.router_id,
            )
        if selected:
            selected_index = next(
                (
                    index
                    for index, model in enumerate(selected)
                    if model.router_id == previous_selection
                ),
                0,
            )
            table.cursor_coordinate = Coordinate(selected_index, 0)
        table.scroll_to(x=previous_scroll_x, animate=False, immediate=True)
        table.update_highlight()
        self.sync_model_selection()
        fetched = (
            self.load_result.snapshot.fetched_at.strftime("%Y-%m-%d %H:%M UTC")
            if self.load_result
            else "unknown"
        )
        suffix = " · stale cache" if self.load_result and self.load_result.stale else ""
        excluded = len(self.load_result.snapshot.data) - len(self.models) if self.load_result else 0
        sort_arrow = "↓" if self.sort_descending else "↑"
        self.set_status(
            f"{len(selected)} of {len(self.models)} models · {excluded} aliases/routers excluded · "
            f"sort: {self.COLUMN_LABELS[self.sort_field]} {sort_arrow} · fetched {fetched}{suffix}"
        )

    def update_sort_headers(self) -> None:
        table = self.query_one("#model-table", DataTable)
        for column_key, label, _ in self.COLUMNS:
            arrow = (
                "↓"
                if column_key == self.sort_field and self.sort_descending
                else "↑"
                if column_key == self.sort_field
                else ""
            )
            header = Text()
            if arrow:
                header.append(
                    f"{arrow} ", style=self.current_theme.variables["routerview-selected"]
                )
            header.append(label)
            table.columns[column_key].label = header
        table.refresh()

    def set_status(self, message: str, *, error: bool = False) -> None:
        status = self.query_one("#status", Static)
        status.update(message)
        status.set_class(error, "filter-error")

    def load_models(self, *, force: bool = False) -> None:
        self._load_generation += 1
        self._load_models(self._load_generation, force)

    @work(thread=True, group="model-load")
    def _load_models(self, generation: int, force: bool) -> None:
        with self._load_lock:
            if generation != self._load_generation or self._shutting_down:
                return
            try:
                result = self.store.load(force=force, offline=self.offline)
            except RouterViewError as exc:
                self.call_from_worker(self.models_failed, generation, str(exc))
                return
        self.call_from_worker(self.models_loaded, generation, result)

    def models_loaded(self, generation: int, result: LoadResult) -> None:
        if generation != self._load_generation:
            return
        self.load_result = result
        self.models = result.snapshot.models
        if result.warning:
            self.notify(result.warning, severity="warning", timeout=8)
        self.refresh_table()

    def models_failed(self, generation: int, message: str) -> None:
        if generation != self._load_generation:
            return
        self.set_status(message, error=True)
        self.notify(message, severity="error", timeout=10)

    @on(Input.Changed)
    def input_changed(self, event: Input.Changed) -> None:
        if event.input.id in self.SETTINGS_INPUT_DEFAULTS and not self._restoring_state:
            self.schedule_auto_refresh()
            self.schedule_state_save()
            return
        if event.input.id in self.DEFAULT_INPUT_VALUES and not self._restoring_state:
            self.refresh_table()
            self.schedule_state_save()

    @on(Checkbox.Changed)
    def option_changed(self, event: Checkbox.Changed) -> None:
        if self._restoring_state:
            return
        if event.checkbox.id == "auto-refresh":
            self.schedule_auto_refresh()
            self.schedule_state_save()
            return
        mutually_exclusive_pairs = {
            "hide-free": "free-only",
            "free-only": "hide-free",
            "hide-batch": "batch-only",
            "batch-only": "hide-batch",
        }
        if event.checkbox.id in mutually_exclusive_pairs and event.value:
            other_id = mutually_exclusive_pairs[event.checkbox.id]
            other = self.query_one(f"#{other_id}", Checkbox)
            with other.prevent(Checkbox.Changed):
                other.value = False
        if event.checkbox.id in self.MODALITY_CHECKBOX_IDS and event.value:
            direction, mode, modality = self.MODALITY_CHECKBOX_IDS[event.checkbox.id]
            other_mode = "excluded" if mode == "required" else "required"
            other = self.query_one(f"#{direction}-{other_mode}-{modality}", Checkbox)
            with other.prevent(Checkbox.Changed):
                other.value = False
        self.refresh_table()
        self.schedule_state_save()

    @on(DataTable.HeaderSelected, "#model-table")
    def header_selected(self, event: DataTable.HeaderSelected) -> None:
        column_key = event.column_key.value
        if column_key not in self.COLUMN_LABELS:
            return
        if column_key == self.sort_field:
            self.sort_descending = not self.sort_descending
        else:
            self.sort_field = column_key
            self.sort_descending = self.DEFAULT_DESCENDING[column_key]
        self.screen.set_focus(None)
        self.update_sort_headers()
        self.refresh_table()
        self.schedule_state_save()

    @on(DataTable.RowSelected, "#model-table")
    def row_selected(self, event: DataTable.RowSelected) -> None:
        self.select_model(str(event.row_key.value))
        event.data_table.focus()

    @on(DataTable.RowHighlighted, "#model-table")
    def row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Read the current cursor, since rebuilding rows can queue old events.
        self.sync_model_selection()

    @on(ModelTable.HighlightChanged)
    def sync_model_selection(self) -> None:
        try:
            table = self.query_one("#model-table", ModelTable)
        except NoMatches:
            return
        model_id = table.highlighted_model_id
        if model_id is None:
            self.clear_model_selection()
        else:
            self.select_model(model_id)

    def select_model(self, model_id: str) -> None:
        model = self._models_by_id.get(model_id)
        if model is not None:
            self.selected_model_id = model.router_id
            self.query_one("#openrouter-link", Static).update(
                f"https://openrouter.ai/{model.router_id}"
            )

    @on(Button.Pressed, "#refresh-button")
    def refresh_pressed(self) -> None:
        self.action_refresh()

    @on(Button.Pressed, "#clear-button")
    def clear_pressed(self) -> None:
        self.action_clear_filters()

    @on(Button.Pressed, "#save-button")
    def save_pressed(self) -> None:
        self.action_save_defaults()

    def on_click(self, event: events.Click) -> None:
        if isinstance(event.widget, DataTable):
            meta = event.style.meta
            row = meta.get("row")
            column = meta.get("column")
            if isinstance(row, int) and isinstance(column, int) and row >= 0 and column >= 0:
                event.widget.cursor_coordinate = Coordinate(row, column)
                event.widget.focus()
            elif row == -1:
                self.screen.set_focus(None)
        elif not isinstance(event.widget, (Input, Checkbox, Button, Static)):
            self.action_clear_focus()

    def action_focus_search(self) -> None:
        filters = self.query_one("#filters", Vertical)
        filters.display = True
        self.update_horizontal_extent()
        self.query_one("#search", Input).focus()
        self.schedule_state_save()

    def action_toggle_filters(self) -> None:
        filters = self.query_one("#filters", Vertical)
        filters.display = not filters.display
        self.update_horizontal_extent()
        self.schedule_state_save()

    def action_refresh(self) -> None:
        self.set_status("Refreshing models…")
        self.load_models(force=True)

    def action_copy_model_id(self) -> None:
        if self.selected_model_id is None:
            return
        model_id = self.selected_model_id
        self.copy_to_clipboard(model_id)
        self._clipboard_generation += 1
        self.set_status(f"Copying model ID {model_id}…")
        self._copy_model_id(self._clipboard_generation, model_id)

    @work(thread=True, group="clipboard")
    def _copy_model_id(self, generation: int, model_id: str) -> None:
        with self._clipboard_lock:
            if generation != self._clipboard_generation or self._shutting_down:
                return
            copied = copy_to_system_clipboard(model_id)
        self.call_from_worker(self.model_id_copied, generation, model_id, copied)

    def model_id_copied(self, generation: int, model_id: str, copied: bool) -> None:
        if generation != self._clipboard_generation:
            return
        if copied:
            self.set_status(f"Copied model ID {model_id} to clipboard")
        else:
            self.set_status(f"Sent model ID {model_id} to the terminal clipboard")

    def action_save_defaults(self) -> None:
        try:
            self.build_filter_spec()
            self.auto_refresh_seconds()
        except FilterError as exc:
            self.set_status(f"Cannot save defaults: {exc}", error=True)
            return
        if self._state_timer is not None:
            self._state_timer.stop()
            self._state_timer = None
        previous_defaults = self._saved_defaults
        self._saved_defaults = self.collect_settings()
        if not self.save_state(
            success_message="Saved current settings as defaults",
            rollback_defaults=previous_defaults,
            rollback_on_failure=True,
        ):
            self._saved_defaults = previous_defaults

    def action_clear_filters(self) -> None:
        saved_defaults = self._saved_defaults or {}
        self._restoring_state = True
        try:
            for widget_id, default in self.DEFAULT_INPUT_VALUES.items():
                value = saved_defaults.get(widget_id, default)
                input_widget = self.query_one(f"#{widget_id}", Input)
                with input_widget.prevent(Input.Changed):
                    input_widget.value = value if isinstance(value, str) else default
            for widget_id, default in self.SETTINGS_INPUT_DEFAULTS.items():
                value = saved_defaults.get(widget_id, default)
                input_widget = self.query_one(f"#{widget_id}", Input)
                with input_widget.prevent(Input.Changed):
                    input_widget.value = value if isinstance(value, str) else default
            checkbox_values = self.normalized_checkbox_values(saved_defaults)
            for widget_id, value in checkbox_values.items():
                checkbox = self.query_one(f"#{widget_id}", Checkbox)
                with checkbox.prevent(Checkbox.Changed):
                    checkbox.value = value
        finally:
            self._restoring_state = False
        sort_field = saved_defaults.get("sort-field", "cost-efficiency")
        self.sort_field = (
            sort_field
            if isinstance(sort_field, str) and sort_field in self.COLUMN_LABELS
            else "cost-efficiency"
        )
        sort_descending = saved_defaults.get("sort-descending", True)
        self.sort_descending = sort_descending if isinstance(sort_descending, bool) else True
        self.update_sort_headers()
        self.action_clear_focus()
        self.refresh_table()
        self.schedule_auto_refresh()
        self.schedule_state_save()

    def action_clear_focus(self) -> None:
        self.screen.set_focus(None)
        self.query_one("#model-table", ModelTable).clear_hover()
        self.clear_model_selection()

    def clear_model_selection(self) -> None:
        self.selected_model_id = None
        try:
            self.query_one("#openrouter-link", Static).update("")
        except NoMatches:
            pass

    def action_quit(self) -> None:
        self._shutting_down = True
        try:
            state = self.collect_state()
            self._state_save_generation += 1
            with self._state_write_lock:
                self.store.write_state(state)
        except (NoMatches, OSError, RuntimeError):
            pass
        self.exit()

    def on_unmount(self) -> None:
        self._shutting_down = True
