from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Optional

API_URL = "https://openrouter.ai/api/v1/models"
CACHE_FILENAME = "routerview_models.json"
STATE_FILENAME = "routerview_state.json"
CACHE_SCHEMA_VERSION = 0
CACHE_TTL = timedelta(hours=2)
MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MODALITIES = ("text", "image", "audio", "video", "file")


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and same_origin(req.full_url, newurl) is False:
            redirected.remove_header("Authorization")
        return redirected


def same_origin(first: str, second: str) -> bool:
    def origin(url: str) -> tuple[str, Optional[str], Optional[int]]:
        parsed = urllib.parse.urlsplit(url)
        default_port = 443 if parsed.scheme.casefold() == "https" else 80
        return parsed.scheme.casefold(), parsed.hostname, parsed.port or default_port

    return origin(first) == origin(second)


class RouterViewError(RuntimeError):
    pass


class FilterError(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def copy_to_system_clipboard(text: str) -> bool:
    if os.name == "nt":
        commands = [(["clip.exe"], text)]
    elif sys.platform == "darwin":
        commands = [(["pbcopy"], text)]
    else:
        commands = [
            (["wl-copy"], text),
            (["xclip", "-selection", "clipboard"], text),
            (["xsel", "--clipboard", "--input"], text),
            (
                [
                    "qdbus6",
                    "org.kde.klipper",
                    "/klipper",
                    "org.kde.klipper.klipper.setClipboardContents",
                    text,
                ],
                None,
            ),
            (
                [
                    "qdbus",
                    "org.kde.klipper",
                    "/klipper",
                    "org.kde.klipper.klipper.setClipboardContents",
                    text,
                ],
                None,
            ),
            (
                [
                    "dbus-send",
                    "--session",
                    "--type=method_call",
                    "--print-reply",
                    "--dest=org.kde.klipper",
                    "/klipper",
                    "org.kde.klipper.klipper.setClipboardContents",
                    f"string:{text}",
                ],
                None,
            ),
        ]

    for command, input_text in commands:
        executable = shutil.which(command[0])
        if executable is None:
            continue
        command[0] = executable
        try:
            result = subprocess.run(
                command,
                input=input_text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            continue
        if result.returncode == 0:
            return True
    return False


def format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_decimal(value: Any) -> Optional[Decimal]:
    if value is None or value == "":
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return parsed if parsed.is_finite() else None


def parse_filter_decimal(value: str, label: str) -> Optional[Decimal]:
    value = value.strip()
    if not value:
        return None
    parsed = parse_decimal(value)
    if parsed is None or not parsed.is_finite() or parsed < 0:
        raise FilterError(f"{label} must be a non-negative number")
    return parsed


def parse_weight_ratio(value: str, label: str) -> tuple[Decimal, Decimal]:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise FilterError(f"{label} must be a ratio such as 3:1")
    left = parse_decimal(parts[0].strip())
    right = parse_decimal(parts[1].strip())
    if (
        left is None
        or right is None
        or not left.is_finite()
        or not right.is_finite()
        or left < 0
        or right < 0
        or left + right == 0
    ):
        raise FilterError(f"{label} weights must be non-negative and not both zero")
    return left, right


def parse_created_since(value: str) -> Optional[int]:
    value = value.strip()
    if not value:
        return None
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
    try:
        if match is None:
            raise ValueError
        parsed = datetime(*(int(part) for part in match.groups()), tzinfo=timezone.utc)
    except ValueError as exc:
        raise FilterError("Created since must use YYYY-MM-DD") from exc
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return int((parsed - epoch).total_seconds())


def parse_token_count(value: str, label: str = "Token count") -> Optional[int]:
    value = value.strip().lower().replace(",", "").replace("_", "")
    if not value:
        return None
    multiplier = Decimal(1)
    if value.endswith("k"):
        multiplier = Decimal(1000)
        value = value[:-1]
    elif value.endswith("m"):
        multiplier = Decimal(1_000_000)
        value = value[:-1]
    elif value.endswith("b"):
        multiplier = Decimal(1_000_000_000)
        value = value[:-1]
    try:
        parsed = Decimal(value) * multiplier
    except InvalidOperation as exc:
        raise FilterError(f"{label} must be a token count such as 128k or 1m") from exc
    if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
        raise FilterError(f"{label} must resolve to a non-negative integer")
    return int(parsed)


def human_tokens(value: Optional[int]) -> str:
    if value is None:
        return "—"
    for suffix, divisor in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if value >= divisor:
            scaled = Decimal(value) / Decimal(divisor)
            if scaled == scaled.to_integral_value():
                rendered = f"{scaled:.0f}"
            else:
                places = 0 if scaled >= 100 else 1 if scaled >= 10 else 2
                rendered = f"{scaled:.{places}f}".rstrip("0").rstrip(".")
            return f"{rendered}{suffix}"
    return str(value)


def human_decimal(value: Optional[Decimal], places: int = 2) -> str:
    if value is None:
        return "—"
    if value == value.to_integral_value():
        return f"{value:.0f}"
    rendered = f"{value:.{places}f}"
    return rendered if places == 0 else rendered.rstrip("0").rstrip(".")


def human_created(value: Optional[int]) -> str:
    if value is None:
        return "—"
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return "—"


@dataclass(frozen=True)
class Model:
    router_id: str
    canonical_slug: str
    name: str
    provider: str
    created: Optional[int]
    context_tokens: Optional[int]
    max_output_tokens: Optional[int]
    input_usd_per_million: Optional[Decimal]
    output_usd_per_million: Optional[Decimal]
    intelligence_score: Optional[Decimal]
    coding_score: Optional[Decimal]
    agentic_score: Optional[Decimal]
    design_code_elo: Optional[Decimal]
    input_modalities: tuple[str, ...]
    output_modalities: tuple[str, ...]

    def blended_cost(
        self, input_weight: Decimal = Decimal(1), output_weight: Decimal = Decimal(3)
    ) -> Optional[Decimal]:
        total_weight = input_weight + output_weight
        if total_weight <= 0:
            return None
        if input_weight and self.input_usd_per_million is None:
            return None
        if output_weight and self.output_usd_per_million is None:
            return None
        input_cost = self.input_usd_per_million or Decimal(0)
        output_cost = self.output_usd_per_million or Decimal(0)
        return (input_cost * input_weight + output_cost * output_weight) / total_weight

    @property
    def blended_usd_per_million(self) -> Optional[Decimal]:
        return self.blended_cost()

    def cost_efficiency(
        self,
        input_weight: Decimal = Decimal(1),
        output_weight: Decimal = Decimal(3),
        intelligence_weight: Decimal = Decimal(10),
        cost_weight: Decimal = Decimal(1),
    ) -> Optional[Decimal]:
        if self.is_free:
            return None
        total_weight = intelligence_weight + cost_weight
        if total_weight <= 0:
            return None
        if intelligence_weight:
            if self.intelligence_score is None:
                return None
            quality = max(0.0, min(1.0, float(self.intelligence_score / Decimal(100))))
        else:
            quality = 1.0
        if cost_weight:
            blended = self.blended_cost(input_weight, output_weight)
            if blended is None or blended < 0:
                return None
            affordability = 1.0 / (1.0 + float(blended))
        else:
            affordability = 1.0
        intelligence_exponent = float(intelligence_weight / total_weight)
        cost_exponent = float(cost_weight / total_weight)
        score = (
            100.0
            * math.pow(quality, intelligence_exponent)
            * math.pow(affordability, cost_exponent)
        )
        return Decimal(str(score))

    @property
    def is_free(self) -> bool:
        return self.name.rstrip().casefold().endswith("(free)")

    @staticmethod
    def render_modalities(values: tuple[str, ...]) -> str:
        abbreviations = {
            "text": "T",
            "image": "I",
            "audio": "A",
            "video": "V",
            "file": "F",
        }

        return "/".join(abbreviations.get(value, value[:1].upper()) for value in values) or "—"

    @property
    def input_modalities_text(self) -> str:
        return self.render_modalities(self.input_modalities)

    @property
    def output_modalities_text(self) -> str:
        return self.render_modalities(self.output_modalities)

    @classmethod
    def from_api(cls, record: dict[str, Any]) -> Model:
        router_id = model_router_id(record)
        raw_canonical_slug = record.get("canonical_slug")
        canonical_slug = (
            raw_canonical_slug.strip()
            if isinstance(raw_canonical_slug, str) and raw_canonical_slug.strip()
            else router_id
        )
        raw_name = str(record.get("name") or router_id).strip()
        slug_provider = router_id.split("/", 1)[0] if "/" in router_id else "unknown"
        provider = raw_name.partition(":")[0].strip() if ":" in raw_name else slug_provider
        if ":" in raw_name:
            stripped_name = raw_name.partition(":")[2].strip()
        elif (
            raw_name.casefold().startswith(provider.casefold())
            and len(raw_name) > len(provider)
            and raw_name[len(provider)] in " :-"
        ):
            stripped_name = raw_name[len(provider) :].lstrip(" :-")
        else:
            stripped_name = raw_name
        name = stripped_name or raw_name

        pricing = record.get("pricing") if isinstance(record.get("pricing"), dict) else {}
        prompt = parse_decimal(pricing.get("prompt"))
        completion = parse_decimal(pricing.get("completion"))
        per_million = Decimal(1_000_000)

        benchmarks = record.get("benchmarks") if isinstance(record.get("benchmarks"), dict) else {}
        aa = (
            benchmarks.get("artificial_analysis")
            if isinstance(benchmarks.get("artificial_analysis"), dict)
            else {}
        )
        design_arena = benchmarks.get("design_arena")
        design_code_elo = None
        if isinstance(design_arena, list):
            for score in design_arena:
                if isinstance(score, dict) and score.get("category") == "codecategories":
                    design_code_elo = parse_decimal(score.get("elo"))
                    break

        architecture = (
            record.get("architecture") if isinstance(record.get("architecture"), dict) else {}
        )

        def modalities(key: str) -> tuple[str, ...]:
            values = architecture.get(key)
            if not isinstance(values, list):
                return ()
            normalized = tuple(str(value).casefold() for value in values if value)
            known = tuple(modality for modality in MODALITIES if modality in normalized)
            unknown = tuple(modality for modality in normalized if modality not in MODALITIES)
            return known + unknown

        top_provider = (
            record.get("top_provider") if isinstance(record.get("top_provider"), dict) else {}
        )

        context = record.get("context_length")
        try:
            context_tokens = int(context) if context is not None else None
        except (TypeError, ValueError):
            context_tokens = None

        maximum_output = top_provider.get("max_completion_tokens")
        try:
            max_output_tokens = int(maximum_output) if maximum_output is not None else None
        except (TypeError, ValueError):
            max_output_tokens = None

        created = record.get("created")
        try:
            created_value = int(created) if created is not None else None
        except (TypeError, ValueError):
            created_value = None

        return cls(
            router_id=router_id,
            canonical_slug=canonical_slug,
            name=name,
            provider=provider,
            created=created_value,
            context_tokens=context_tokens,
            max_output_tokens=max_output_tokens,
            input_usd_per_million=prompt * per_million if prompt is not None else None,
            output_usd_per_million=completion * per_million if completion is not None else None,
            intelligence_score=parse_decimal(aa.get("intelligence_index")),
            coding_score=parse_decimal(aa.get("coding_index")),
            agentic_score=parse_decimal(aa.get("agentic_index")),
            design_code_elo=design_code_elo,
            input_modalities=modalities("input_modalities"),
            output_modalities=modalities("output_modalities"),
        )


@dataclass(frozen=True)
class FilterSpec:
    search: str = ""
    provider: str = ""
    min_context: Optional[int] = None
    min_created: Optional[int] = None
    min_intelligence: Optional[Decimal] = None
    min_coding: Optional[Decimal] = None
    min_agentic: Optional[Decimal] = None
    min_design_code_elo: Optional[Decimal] = None
    min_cost_efficiency: Optional[Decimal] = None
    max_input_price: Optional[Decimal] = None
    max_output_price: Optional[Decimal] = None
    max_blended_price: Optional[Decimal] = None
    required_input_modalities: tuple[str, ...] = ()
    required_output_modalities: tuple[str, ...] = ()
    excluded_input_modalities: tuple[str, ...] = ()
    excluded_output_modalities: tuple[str, ...] = ()
    blend_input_weight: Decimal = Decimal(1)
    blend_output_weight: Decimal = Decimal(3)
    efficiency_intelligence_weight: Decimal = Decimal(10)
    efficiency_cost_weight: Decimal = Decimal(1)
    hide_free: bool = False
    hide_batch: bool = False
    free_only: bool = False
    batch_only: bool = False
    require_benchmark: bool = False
    require_intelligence: bool = False


SORT_FIELDS: dict[str, Callable[[Model], Any]] = {
    "name": lambda model: model.name.casefold(),
    "provider": lambda model: model.provider.casefold(),
    "context": lambda model: model.context_tokens,
    "input-price": lambda model: model.input_usd_per_million,
    "output-price": lambda model: model.output_usd_per_million,
    "intelligence": lambda model: model.intelligence_score,
    "coding": lambda model: model.coding_score,
    "agentic": lambda model: model.agentic_score,
    "design-code": lambda model: model.design_code_elo,
    "created": lambda model: model.created,
    "input-modalities": lambda model: model.input_modalities_text.casefold(),
    "output-modalities": lambda model: model.output_modalities_text.casefold(),
}


def model_matches(model: Model, spec: FilterSpec) -> bool:
    search = spec.search.strip().casefold()
    if search and search not in model.name.casefold():
        return False
    providers = [part.strip().casefold() for part in spec.provider.split(",") if part.strip()]
    if providers and not any(part in model.provider.casefold() for part in providers):
        return False
    if not set(spec.required_input_modalities).issubset(model.input_modalities):
        return False
    if not set(spec.required_output_modalities).issubset(model.output_modalities):
        return False
    if not set(spec.excluded_input_modalities).isdisjoint(model.input_modalities):
        return False
    if not set(spec.excluded_output_modalities).isdisjoint(model.output_modalities):
        return False
    if model.blended_usd_per_million == 0 and not model.is_free:
        return False
    minimums = (
        (spec.min_context, model.context_tokens),
        (spec.min_created, model.created),
        (spec.min_intelligence, model.intelligence_score),
        (spec.min_coding, model.coding_score),
        (spec.min_agentic, model.agentic_score),
        (spec.min_design_code_elo, model.design_code_elo),
        (
            spec.min_cost_efficiency,
            model.cost_efficiency(
                spec.blend_input_weight,
                spec.blend_output_weight,
                spec.efficiency_intelligence_weight,
                spec.efficiency_cost_weight,
            ),
        ),
    )
    if any(
        required is not None and (actual is None or actual < required)
        for required, actual in minimums
    ):
        return False
    maximums = (
        (spec.max_input_price, model.input_usd_per_million),
        (spec.max_output_price, model.output_usd_per_million),
        (
            spec.max_blended_price,
            model.blended_cost(spec.blend_input_weight, spec.blend_output_weight),
        ),
    )
    if any(
        required is not None and (actual is None or actual > required)
        for required, actual in maximums
    ):
        return False
    if spec.hide_free and model.is_free:
        return False
    is_batch = model.name.rstrip().casefold().endswith("(batch)")
    if spec.hide_batch and is_batch:
        return False
    if spec.free_only and not model.is_free:
        return False
    if spec.batch_only and not is_batch:
        return False
    if spec.require_benchmark and model.coding_score is None and model.agentic_score is None:
        return False
    if spec.require_intelligence and model.intelligence_score is None:
        return False
    return True


def filter_and_sort_models(
    models: Iterable[Model], spec: FilterSpec, sort_field: str, descending: bool
) -> list[Model]:
    selected = [model for model in models if model_matches(model, spec)]
    if sort_field == "blended-price":

        def key(model: Model) -> Optional[Decimal]:
            return model.blended_cost(spec.blend_input_weight, spec.blend_output_weight)

    elif sort_field == "cost-efficiency":

        def key(model: Model) -> Optional[Decimal]:
            return model.cost_efficiency(
                spec.blend_input_weight,
                spec.blend_output_weight,
                spec.efficiency_intelligence_weight,
                spec.efficiency_cost_weight,
            )

    else:
        try:
            key = SORT_FIELDS[sort_field]
        except KeyError as exc:
            raise ValueError(f"Unknown sort field: {sort_field}") from exc
    present = [model for model in selected if key(model) is not None]
    missing = [model for model in selected if key(model) is None]
    present.sort(key=key, reverse=descending)
    missing.sort(key=lambda model: model.name.casefold())
    return present + missing


@dataclass(frozen=True)
class ModelSnapshot:
    data: list[dict[str, Any]]
    fetched_at: datetime
    total_count: int

    @property
    def models(self) -> list[Model]:
        return [
            Model.from_api(record)
            for record in self.data
            if isinstance(record, dict) and not is_excluded_record(record)
        ]


def is_excluded_record(record: dict[str, Any]) -> bool:
    """Exclude OpenRouter aliases/meta-routes that do not identify a concrete model."""
    router_id = str(record.get("id") or record.get("canonical_slug") or "").strip()
    slug_provider = router_id.partition("/")[0]
    name_provider = str(record.get("name") or "").partition(":")[0].strip()
    if slug_provider.startswith("~") or name_provider.startswith("~"):
        return True
    if slug_provider.casefold() == "openrouter":
        pricing = record.get("pricing") if isinstance(record.get("pricing"), dict) else {}
        prompt = parse_decimal(pricing.get("prompt"))
        completion = parse_decimal(pricing.get("completion"))
        if (prompt is not None and prompt < 0) or (completion is not None and completion < 0):
            return True
    if router_id.casefold() == "openrouter/auto":
        return True
    return False


def model_router_id(record: dict[str, Any]) -> str:
    router_id = record.get("id")
    if not isinstance(router_id, str) or not router_id.strip():
        raise RouterViewError("OpenRouter returned a model without a valid string ID")
    return router_id.strip()


def validate_model_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise RouterViewError("OpenRouter returned a non-object model record")
    model_router_id(record)
    pricing = record.get("pricing")
    if isinstance(pricing, dict):
        decimal_values = (pricing.get("prompt"), pricing.get("completion"))
        if any(
            value not in (None, "") and parse_decimal(value) is None for value in decimal_values
        ):
            raise RouterViewError("OpenRouter returned a model with invalid pricing")
    benchmarks = record.get("benchmarks")
    if isinstance(benchmarks, dict):
        artificial_analysis = benchmarks.get("artificial_analysis")
        if isinstance(artificial_analysis, dict):
            values = (
                artificial_analysis.get("intelligence_index"),
                artificial_analysis.get("coding_index"),
                artificial_analysis.get("agentic_index"),
            )
            if any(value not in (None, "") and parse_decimal(value) is None for value in values):
                raise RouterViewError("OpenRouter returned a model with invalid benchmark score")
        design_arena = benchmarks.get("design_arena")
        if isinstance(design_arena, list):
            for score in design_arena:
                if not isinstance(score, dict) or score.get("category") != "codecategories":
                    continue
                elo = score.get("elo")
                if elo not in (None, "") and parse_decimal(elo) is None:
                    raise RouterViewError("OpenRouter returned a model with an invalid Elo score")
    return record


@dataclass(frozen=True)
class LoadResult:
    snapshot: ModelSnapshot
    refreshed: bool
    stale: bool
    warning: Optional[str] = None


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


class ModelStore:
    def __init__(
        self,
        base_dir: Path,
        *,
        clock: Callable[[], datetime] = utc_now,
        timeout: float = 30.0,
        use_api_key: bool = True,
    ) -> None:
        self.base_dir = base_dir.resolve()
        self.cache_path = self.base_dir / CACHE_FILENAME
        self.state_path = self.base_dir / STATE_FILENAME
        self.clock = clock
        self.timeout = timeout
        self.use_api_key = use_api_key

    def read_cache(self) -> Optional[ModelSnapshot]:
        try:
            with self.cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                return None
            if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
                return None
            data = payload.get("data")
            if not isinstance(data, list) or not data:
                return None
            records = [validate_model_record(record) for record in data]
            router_ids = [model_router_id(record) for record in records]
            if len(set(router_ids)) != len(router_ids):
                return None
            fetched_at = parse_utc(str(payload["fetched_at"]))
            total_count = payload.get("total_count")
            if isinstance(total_count, bool) or not isinstance(total_count, int):
                return None
            if total_count != len(records):
                return None
            return ModelSnapshot(data=records, fetched_at=fetched_at, total_count=total_count)
        except (
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
            RouterViewError,
        ):
            return None

    def is_fresh(self, snapshot: ModelSnapshot) -> bool:
        age = self.clock().astimezone(timezone.utc) - snapshot.fetched_at
        return timedelta(0) <= age < CACHE_TTL

    def write_cache(self, snapshot: ModelSnapshot) -> None:
        write_json_atomic(
            self.cache_path,
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "source": API_URL,
                "fetched_at": format_utc(snapshot.fetched_at),
                "total_count": snapshot.total_count,
                "data": snapshot.data,
            },
        )

    def load(self, *, force: bool = False, offline: bool = False) -> LoadResult:
        cached = self.read_cache()
        if cached is not None and not force and self.is_fresh(cached):
            return LoadResult(cached, refreshed=False, stale=False)
        if offline:
            if cached is None:
                raise RouterViewError(
                    f"Offline mode requested, but {self.cache_path.name} is unavailable or invalid"
                )
            return LoadResult(
                cached, refreshed=False, stale=True, warning="Using stale cache in offline mode"
            )
        try:
            fresh = self.fetch_models()
        except (RouterViewError, OSError) as exc:
            if cached is not None:
                return LoadResult(
                    cached,
                    refreshed=False,
                    stale=True,
                    warning=f"Refresh failed; using cached data: {exc}",
                )
            if isinstance(exc, RouterViewError):
                raise
            raise RouterViewError(f"Unable to download the OpenRouter models: {exc}") from exc
        try:
            self.write_cache(fresh)
        except OSError as exc:
            return LoadResult(
                fresh,
                refreshed=True,
                stale=False,
                warning=f"Models refreshed but could not update the cache: {exc}",
            )
        return LoadResult(fresh, refreshed=True, stale=False)

    def fetch_models(self) -> ModelSnapshot:
        page = self.fetch_page(f"{API_URL}?output_modalities=text,image,audio,video")
        if not isinstance(page, dict):
            raise RouterViewError("OpenRouter returned an invalid response")
        page_records = page.get("data")
        if not isinstance(page_records, list):
            raise RouterViewError("OpenRouter returned a response without a data array")
        total_count = page.get("total_count")
        if isinstance(total_count, bool) or not isinstance(total_count, int) or total_count < 0:
            raise RouterViewError("OpenRouter returned an invalid total_count")
        if len(page_records) != total_count:
            raise RouterViewError("OpenRouter returned an incomplete model list")
        records = [validate_model_record(record) for record in page_records]
        if not records:
            raise RouterViewError("OpenRouter returned an empty model list")
        router_ids = [model_router_id(record) for record in records]
        if len(set(router_ids)) != len(router_ids):
            raise RouterViewError("OpenRouter returned duplicate model IDs")
        return ModelSnapshot(data=records, fetched_at=self.clock(), total_count=total_count)

    def fetch_page(self, url: str) -> dict[str, Any]:
        return self.fetch_json(url)

    def fetch_json(self, url: str) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "routerview/1.0.0",
        }
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() if self.use_api_key else ""
        if api_key and same_origin(url, API_URL):
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, headers=headers)
        try:
            opener = urllib.request.build_opener(SafeRedirectHandler())
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read(MAX_JSON_RESPONSE_BYTES + 1)
            if len(body) > MAX_JSON_RESPONSE_BYTES:
                raise RouterViewError("OpenRouter returned an oversized JSON response")
            payload = json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            hint = (
                " Set OPENROUTER_API_KEY if the models endpoint requires authentication."
                if exc.code == 401
                else ""
            )
            raise RouterViewError(f"OpenRouter returned HTTP {exc.code}.{hint}") from exc
        except urllib.error.URLError as exc:
            raise RouterViewError(f"Network error: {exc.reason}") from exc
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RouterViewError("OpenRouter returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise RouterViewError("OpenRouter returned an invalid JSON object")
        return payload

    def read_state(self) -> dict[str, Any]:
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return payload if isinstance(payload, dict) else {}
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}

    def write_state(self, state: dict[str, Any]) -> None:
        write_json_atomic(self.state_path, state)
