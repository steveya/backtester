"""Account-scoped listed-futures positions, order exposure and settlement replay."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from types import MappingProxyType
from typing import Literal, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_ZERO = Decimal(0)
_ACTIVE = {"submitted", "working", "pending_cancel", "awaiting_fills"}
_TERMINAL = {"cancelled", "expired", "rejected", "filled"}
Terminal = Literal["cancelled", "expired", "rejected", "filled"]
Status = Literal[
    "submitted",
    "working",
    "pending_cancel",
    "awaiting_fills",
    "cancelled",
    "expired",
    "rejected",
    "filled",
]
Update = Literal[
    "acknowledged",
    "cancel_pending",
    "cancel_rejected",
    "cancelled",
    "expired",
    "rejected",
    "filled",
]


@dataclass(frozen=True)
class ContractTerms:
    """Value factor for a resolved expiry and optional normal futures rounding."""

    contract_id: str
    currency: str
    multiplier: Decimal
    exchange_timezone: str
    settlement_decimals: int | None = None

    def __post_init__(self) -> None:
        _label(self.contract_id, "contract ID")
        _currency(self.currency)
        try:
            ZoneInfo(_label(self.exchange_timezone, "exchange timezone"))
        except ZoneInfoNotFoundError as exc:
            raise ValueError("Contract terms require a known exchange timezone") from exc
        if _decimal(self.multiplier, "contract multiplier") <= 0:
            raise ValueError("Contract multiplier must be positive")
        if self.settlement_decimals is not None and _integer(self.settlement_decimals) < 0:
            raise ValueError("Settlement decimals must be nonnegative")

    def _money(self, price: Decimal) -> Decimal:
        amount = price * self.multiplier
        if self.settlement_decimals is not None:
            return amount.quantize(
                Decimal(1).scaleb(-self.settlement_decimals), rounding=ROUND_HALF_UP
            )
        return amount

    def _local_date(self, clock: datetime) -> date:
        return clock.astimezone(ZoneInfo(self.exchange_timezone)).date()


@dataclass(frozen=True)
class Position:
    contract_id: str
    quantity: int


@dataclass(frozen=True)
class OpeningPosition:
    contract_id: str
    quantity: int
    settlement_price: Decimal
    settlement_date: date


@dataclass(frozen=True)
class OpeningAccount:
    """Opening cash and carried lots already marked at their prior settlements."""

    account_id: str
    reporting_currency: str
    as_of: datetime
    cash: Mapping[str, Decimal] = field(default_factory=dict)
    positions: tuple[OpeningPosition, ...] = ()


@dataclass(frozen=True)
class Order:
    """Register an outstanding signed order before its broker acknowledgment."""

    order_id: str
    contract_id: str
    quantity: int
    replaces_order_id: str | None = None


@dataclass(frozen=True)
class OrderUpdate:
    order_id: str
    status: Update
    filled_quantity: int | None = None


@dataclass(frozen=True)
class Fill:
    """Confirmed execution. Quantity is absolute and inherits the order's side."""

    order_id: str
    execution_id: str
    clearing_date: date
    quantity: int
    price: Decimal
    fee: Decimal = _ZERO
    fee_currency: str | None = None


@dataclass(frozen=True)
class Settlement:
    contract_id: str
    clearing_date: date
    price: Decimal


@dataclass(frozen=True)
class FXRate:
    currency: str
    reporting_per_unit: Decimal


@dataclass(frozen=True)
class MarginRequirement:
    """Supplied account-level initial and maintenance requirements in one currency."""

    currency: str
    initial: Decimal
    maintenance: Decimal


@dataclass(frozen=True)
class FuturesEvent:
    """An account journal event with separate effective and knowledge clocks."""

    account_id: str
    sequence: int
    occurred_at: datetime
    available_at: datetime
    payload: Order | OrderUpdate | Fill | Settlement | FXRate | MarginRequirement


@dataclass(frozen=True)
class TerminalReport:
    status: Terminal
    filled_quantity: int
    occurred_at: datetime


@dataclass(frozen=True)
class WorkingOrder:
    order_id: str
    contract_id: str
    quantity: int
    submitted_at: datetime
    status: Status = "submitted"
    filled_quantity: int = 0
    replaces_order_id: str | None = None
    latest_fill_at: datetime | None = None
    terminal_at: datetime | None = None
    broker_filled_quantity: int = 0
    pending_terminal: TerminalReport | None = None
    acknowledged_at: datetime | None = None
    latest_cancel_at: datetime | None = None

    @property
    def unconfirmed_quantity(self) -> int:
        return max(0, self.broker_filled_quantity - self.filled_quantity)

    @property
    def remaining_quantity(self) -> int:
        """Return signed live leaves, including submitted and pending-cancel orders."""
        if self.status not in _ACTIVE:
            return 0
        sign = 1 if self.quantity > 0 else -1
        return sign * (abs(self.quantity) - self.filled_quantity)


@dataclass(frozen=True)
class WorkingExposure:
    contract_id: str
    confirmed: int
    buy_leaves: int
    sell_leaves: int

    @property
    def minimum(self) -> int:
        return self.confirmed - self.sell_leaves

    @property
    def maximum(self) -> int:
        return self.confirmed + self.buy_leaves

    @property
    def if_all_fill(self) -> int:
        return self.confirmed + self.buy_leaves - self.sell_leaves


@dataclass(frozen=True)
class CashMovement:
    sequence: int
    contract_id: str
    clearing_date: date
    kind: Literal["fee", "variation"]
    currency: str
    amount: Decimal
    occurred_at: datetime
    available_at: datetime
    reporting_amount: Decimal | None


@dataclass(frozen=True)
class MarginObservation:
    currency: str
    initial: Decimal
    maintenance: Decimal
    observed_at: datetime
    available_at: datetime
    sequence: int


@dataclass(frozen=True)
class FXObservation:
    currency: str
    reporting_per_unit: Decimal
    observed_at: datetime
    available_at: datetime
    sequence: int


@dataclass(frozen=True)
class FuturesAccountSnapshot:
    account_id: str
    reporting_currency: str
    as_of: datetime
    last_sequence: int
    latest_position_at: datetime
    positions: tuple[Position, ...]
    orders: tuple[WorkingOrder, ...]
    exposures: tuple[WorkingExposure, ...]
    cash: Mapping[str, Decimal]
    cash_reporting: Decimal | None
    cash_movements: tuple[CashMovement, ...]
    margin: tuple[MarginObservation, ...]
    initial_margin_reporting: Decimal | None
    maintenance_margin_reporting: Decimal | None
    unpriced_currencies: tuple[str, ...]
    fx_rates: tuple[FXObservation, ...] = ()

    def reporting_rate(self, currency: str) -> Decimal | None:
        """Return the fresh replay-cutoff conversion, including native currency parity."""
        if currency == self.reporting_currency:
            return Decimal(1)
        return next(
            (mark.reporting_per_unit for mark in self.fx_rates if mark.currency == currency), None
        )

    def to_record(self) -> dict[str, object]:
        """Return a deterministic JSON-ready snapshot with exact decimal strings."""
        row = asdict(replace(self, cash=dict(self.cash)))
        return {key: _record_value(value) for key, value in row.items()}


@dataclass(frozen=True)
class ExternalPositions:
    account_id: str
    observed_at: datetime
    available_at: datetime
    positions: tuple[Position, ...]


@dataclass(frozen=True)
class PositionDifference:
    contract_id: str
    ledger_quantity: int
    broker_quantity: int


@dataclass(frozen=True)
class PositionReconciliation:
    issues: tuple[str, ...]
    differences: tuple[PositionDifference, ...]

    @property
    def ready(self) -> bool:
        return not self.issues and not self.differences


def _label(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} requires a nonempty identifier with no surrounding whitespace")
    return value


def _record_value(value: object) -> object:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value:
            return "0"
        fixed = format(value, "f")
        return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed
    if isinstance(value, dict):
        return {key: _record_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_record_value(item) for item in value]
    return value


def _currency(value: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 3
        or not value.isascii()
        or not value.isalpha()
        or not value.isupper()
    ):
        raise ValueError("Currency must be a three-letter uppercase code")


def _integer(value: int) -> int:
    if type(value) is not int:
        raise ValueError("Sequences and contract quantities require integers")
    return value


def _decimal(value: Decimal, field: str) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{field} requires a finite Decimal")
    return value


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Journal and snapshot timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def _clear_date(value: date) -> None:
    if type(value) is not date:
        raise ValueError("Clearing date requires a date without a time")


def _require_age(value: timedelta) -> None:
    if not isinstance(value, timedelta) or value < timedelta(0):
        raise ValueError("Maximum age must be a nonnegative timedelta")


def _position_map(positions: Iterable[Position | OpeningPosition]) -> dict[str, int]:
    quantities = {}
    for row in positions:
        _label(row.contract_id, "contract ID")
        if row.contract_id in quantities:
            raise ValueError(f"Duplicate position for {row.contract_id}")
        quantities[row.contract_id] = _integer(row.quantity)
    return quantities


def _validate_event_payload(
    payload: Order | OrderUpdate | Fill | Settlement | FXRate | MarginRequirement,
) -> None:
    if isinstance(payload, Order):
        _label(payload.order_id, "order ID")
        _label(payload.contract_id, "contract ID")
        if not _integer(payload.quantity):
            raise ValueError("Order quantity must be nonzero")
        if payload.replaces_order_id is not None:
            _label(payload.replaces_order_id, "replacement order ID")
    elif isinstance(payload, OrderUpdate):
        _label(payload.order_id, "order ID")
        if payload.status not in _TERMINAL | {"acknowledged", "cancel_pending", "cancel_rejected"}:
            raise ValueError("Invalid order update status")
        if payload.filled_quantity is not None:
            _integer(payload.filled_quantity)
    elif isinstance(payload, Fill):
        _label(payload.order_id, "order ID")
        _label(payload.execution_id, "execution ID")
        _clear_date(payload.clearing_date)
        _decimal(payload.price, "fill price")
        if _integer(payload.quantity) <= 0 or _decimal(payload.fee, "fill fee") < 0:
            raise ValueError("Fill quantities must be positive and fees must be nonnegative")
        if payload.fee_currency is not None:
            _currency(payload.fee_currency)
    elif isinstance(payload, Settlement):
        _label(payload.contract_id, "contract ID")
        _clear_date(payload.clearing_date)
        _decimal(payload.price, "settlement price")
    elif isinstance(payload, FXRate):
        _currency(payload.currency)
        if _decimal(payload.reporting_per_unit, "FX rate") <= 0:
            raise ValueError("FX rates must be positive")
    elif isinstance(payload, MarginRequirement):
        _currency(payload.currency)
        if (
            min(
                _decimal(payload.initial, "initial margin"),
                _decimal(payload.maintenance, "maintenance margin"),
            )
            < 0
        ):
            raise ValueError("Margin requirements must be nonnegative")
    else:
        raise ValueError("Unsupported futures journal payload")


def _visible_events(
    events: Iterable[FuturesEvent], account_id: str, opens_at: datetime, cutoff: datetime
) -> list[FuturesEvent]:
    known: dict[int, FuturesEvent] = {}
    for raw in events:
        available = _utc(raw.available_at)
        if available > cutoff:
            continue
        occurred = _utc(raw.occurred_at)
        if raw.account_id != account_id or not opens_at <= occurred <= available:
            raise ValueError("Journal events require the correct account and consistent clocks")
        if _integer(raw.sequence) < 1:
            raise ValueError("Journal sequence must be positive")
        _validate_event_payload(raw.payload)
        event = replace(raw, occurred_at=occurred, available_at=available)
        if known.setdefault(event.sequence, event) != event:
            raise ValueError(f"Conflicting journal sequence {event.sequence}")
    result = sorted(known.values(), key=lambda event: event.sequence)
    prior = opens_at
    for expected, event in enumerate(result, start=1):
        if event.sequence != expected or event.available_at < prior:
            raise ValueError(
                "Visible journal sequence must be contiguous and ordered by availability"
            )
        prior = event.available_at
    return result


@dataclass(frozen=True)
class _BookedFill:
    event: FuturesEvent
    fill: Fill
    contract_id: str
    signed_quantity: int


@dataclass(frozen=True)
class _Mark:
    event: FuturesEvent
    settlement: Settlement


def _submit_order(
    order: Order, event_at: datetime, orders: dict[str, WorkingOrder], replaced: set[str]
) -> None:
    if existing := orders.get(order.order_id):
        if (
            existing.contract_id,
            existing.quantity,
            existing.replaces_order_id,
            existing.submitted_at,
        ) != (order.contract_id, order.quantity, order.replaces_order_id, event_at):
            raise ValueError(f"Conflicting order ID {order.order_id}")
        return
    if order.replaces_order_id is not None:
        prior = orders.get(order.replaces_order_id)
        if (
            prior is None
            or prior.status != "cancelled"
            or prior.order_id in replaced
            or prior.terminal_at is None
            or event_at < prior.terminal_at
        ):
            raise ValueError("Replacement requires a cancelled and previously unreplaced order")
        if prior.contract_id != order.contract_id or (prior.quantity > 0) != (order.quantity > 0):
            raise ValueError("Replacement must retain the original contract and side")
        replaced.add(prior.order_id)
    orders[order.order_id] = WorkingOrder(
        order.order_id,
        order.contract_id,
        order.quantity,
        event_at,
        replaces_order_id=order.replaces_order_id,
    )


def _finish_order(order: WorkingOrder, report: TerminalReport) -> WorkingOrder:
    return replace(
        order,
        status=report.status,
        terminal_at=report.occurred_at,
        pending_terminal=None,
    )


def _terminal_report(
    order: WorkingOrder, status: Terminal, quantity: int | None, occurred_at: datetime
) -> WorkingOrder:
    if quantity is None or not max(
        order.filled_quantity, order.broker_filled_quantity
    ) <= quantity <= abs(order.quantity):
        raise ValueError(
            "Terminal acknowledgment has an inconsistent broker cumulative fill quantity"
        )
    if status == "filled" and quantity != abs(order.quantity):
        raise ValueError("Filled acknowledgment must report the full order quantity")
    if order.latest_fill_at is not None and occurred_at < order.latest_fill_at:
        raise ValueError("Terminal order update precedes a confirmed fill")
    if order.status == status:
        return order
    if order.status in _TERMINAL:
        raise ValueError("Conflicting terminal order status")
    if status == "rejected" and (order.acknowledged_at is not None or quantity):
        raise ValueError("Only an unfilled submitted order may be rejected")
    report = TerminalReport(status, quantity, occurred_at)
    if order.pending_terminal is not None:
        if order.pending_terminal != report:
            raise ValueError("Conflicting deferred terminal reports")
        return order
    order = replace(order, broker_filled_quantity=quantity)
    if order.unconfirmed_quantity:
        return replace(order, status="awaiting_fills", pending_terminal=report)
    return _finish_order(order, report)


def _update_order(order: WorkingOrder, update: OrderUpdate, occurred_at: datetime) -> WorkingOrder:
    status = update.status
    confirmed = update.filled_quantity
    if status in _TERMINAL:
        return _terminal_report(order, cast(Terminal, status), confirmed, occurred_at)
    if confirmed is not None and not 0 <= confirmed <= abs(order.quantity):
        raise ValueError("Order update has an invalid broker cumulative fill quantity")
    if status == "acknowledged":
        if order.status == "rejected":
            raise ValueError("Working update conflicts with a terminal report")
        accepted_at = min(occurred_at, order.acknowledged_at or occurred_at)
        order = replace(order, acknowledged_at=accepted_at)
    terminal_at = (
        order.pending_terminal.occurred_at if order.pending_terminal else order.terminal_at
    )
    if terminal_at is not None:
        known_fills = max(order.filled_quantity, order.broker_filled_quantity)
        if occurred_at <= terminal_at and (confirmed is None or confirmed <= known_fills):
            return order
        raise ValueError("Working update conflicts with a terminal report")
    if confirmed is not None:
        if confirmed < order.filled_quantity and (
            order.latest_fill_at is None or occurred_at > order.latest_fill_at
        ):
            raise ValueError("Order update conflicts with confirmed cumulative fill quantity")
        order = replace(order, broker_filled_quantity=max(order.broker_filled_quantity, confirmed))
    if status == "acknowledged":
        return replace(order, status="working") if order.status == "submitted" else order
    # A cancel response supersedes a request when the broker timestamps tie.
    if order.latest_cancel_at is not None and (
        occurred_at < order.latest_cancel_at
        or (occurred_at == order.latest_cancel_at and status == "cancel_pending")
    ):
        return order
    if status == "cancel_pending":
        return replace(order, status="pending_cancel", latest_cancel_at=occurred_at)
    active_status: Status = (
        "working" if order.acknowledged_at or order.filled_quantity else "submitted"
    )
    return replace(order, status=active_status, latest_cancel_at=occurred_at)


def _apply_fill(
    order: WorkingOrder, fill: Fill, event: FuturesEvent
) -> tuple[WorkingOrder, _BookedFill]:
    quantity = fill.quantity
    if order.status not in _ACTIVE or quantity > abs(order.remaining_quantity):
        raise ValueError("Fill requires an active order and a quantity within the remaining lots")
    filled = order.filled_quantity + quantity
    booked = _BookedFill(
        event, fill, order.contract_id, quantity if order.quantity > 0 else -quantity
    )
    latest_fill = max(event.occurred_at, order.latest_fill_at or event.occurred_at)
    order = replace(order, filled_quantity=filled, latest_fill_at=latest_fill)
    if pending := order.pending_terminal:
        if event.occurred_at > pending.occurred_at or filled > pending.filled_quantity:
            raise ValueError("Execution conflicts with the deferred terminal report")
        if filled == pending.filled_quantity:
            return _finish_order(order, pending), booked
    elif filled == abs(order.quantity):
        return _finish_order(order, TerminalReport("filled", filled, latest_fill)), booked
    elif order.status == "submitted":
        order = replace(order, status="working")
    return order, booked


@dataclass(frozen=True)
class _NativeMovement:
    event: FuturesEvent
    contract_id: str
    clearing_date: date
    kind: Literal["fee", "variation"]
    currency: str
    amount: Decimal
    available_at: datetime


def _settle(
    spec: ContractTerms,
    carry: OpeningPosition | None,
    marks: dict[date, _Mark],
    fills: dict[date, list[_BookedFill]],
    opens_at: datetime,
) -> Iterable[_NativeMovement]:
    if not marks:
        return
    quantity = carry.quantity if carry is not None else 0
    basis = quantity * spec._money(carry.settlement_price) if carry is not None else _ZERO
    if carry is not None and min(marks) <= carry.settlement_date:
        raise ValueError(f"Settlement predates the opening position mark for {spec.contract_id}")
    latest_day = max(marks)
    if any(day < latest_day and day not in marks for day in fills):
        raise ValueError(
            f"Earlier clearing date with fills is missing a settlement for {spec.contract_id}"
        )
    knowledge = prior_mark_at = opens_at
    for day, mark in sorted(marks.items()):
        if mark.event.occurred_at <= prior_mark_at:
            raise ValueError("Settlement timestamps must advance in clearing date order")
        prior_mark_at = mark.event.occurred_at
        knowledge = max(knowledge, mark.event.available_at)
        trades = fills.get(day, ())
        for trade in trades:
            quantity += trade.signed_quantity
            basis += trade.signed_quantity * spec._money(trade.fill.price)
            knowledge = max(knowledge, trade.event.available_at)
        new_basis = quantity * spec._money(mark.settlement.price)
        if quantity or trades:
            yield _NativeMovement(
                mark.event,
                spec.contract_id,
                day,
                "variation",
                spec.currency,
                new_basis - basis,
                knowledge,
            )
        basis = new_basis


@dataclass(frozen=True)
class _FX:
    reporting_currency: str
    rates: dict[str, list[tuple[FuturesEvent, FXRate]]]
    max_age: timedelta | None

    def lookup(self, currency: str, when: datetime, known_at: datetime) -> FXObservation | None:
        latest = max(
            (
                (event, rate)
                for event, rate in self.rates.get(currency, ())
                if event.occurred_at <= when and event.available_at <= known_at
            ),
            key=lambda pair: (pair[0].occurred_at, pair[0].sequence),
            default=None,
        )
        if latest is None or (
            self.max_age is not None and when - latest[0].occurred_at > self.max_age
        ):
            return None
        event, rate = latest
        return FXObservation(
            currency, rate.reporting_per_unit, event.occurred_at, event.available_at, event.sequence
        )

    def value(
        self, amount: Decimal, currency: str, when: datetime, known_at: datetime
    ) -> Decimal | None:
        if currency == self.reporting_currency or not amount:
            return amount
        mark = self.lookup(currency, when, known_at)
        return amount * mark.reporting_per_unit if mark is not None else None

    def movement(self, native: _NativeMovement) -> CashMovement:
        event = native.event
        return CashMovement(
            event.sequence,
            native.contract_id,
            native.clearing_date,
            native.kind,
            native.currency,
            native.amount,
            event.occurred_at,
            native.available_at,
            self.value(native.amount, native.currency, event.occurred_at, native.available_at),
        )


def _reporting_total(
    amounts: Iterable[tuple[str, Decimal]], fx: _FX, cutoff: datetime, missing: set[str]
) -> Decimal | None:
    total = _ZERO
    complete = True
    for currency, amount in amounts:
        value = fx.value(amount, currency, cutoff, cutoff)
        if value is None:
            missing.add(currency)
            complete = False
        else:
            total += value
    return total if complete else None


def _working_exposure(
    holdings: dict[str, int], orders: Iterable[WorkingOrder]
) -> tuple[WorkingExposure, ...]:
    buys: dict[str, int] = defaultdict(int)
    sells: dict[str, int] = defaultdict(int)
    for order in orders:
        if (quantity := order.remaining_quantity) > 0:
            buys[order.contract_id] += quantity
        elif quantity < 0:
            sells[order.contract_id] -= quantity
    contracts = sorted(
        buys.keys() | sells.keys() | {key for key, value in holdings.items() if value}
    )
    return tuple(
        WorkingExposure(key, holdings.get(key, 0), buys.get(key, 0), sells.get(key, 0))
        for key in contracts
    )


def replay_futures_account(
    opening: OpeningAccount,
    contracts: Iterable[ContractTerms],
    events: Iterable[FuturesEvent],
    *,
    as_of: datetime,
    fx_max_age: timedelta | None = None,
) -> FuturesAccountSnapshot:
    """Replay the visible account journal and reconstruct clearing cash and exposure.

    The opening snapshot and scoped exchange terms are fixed inputs to a replay.
    Fills and settlements are allocated by the stated clearing date. FX valuation
    uses economic and availability clocks. Replay starts at sequence one, with
    no working orders carried into the opening snapshot.
    """
    with localcontext(Context(prec=50, rounding=ROUND_HALF_UP)):
        return _replay(opening, contracts, events, as_of, fx_max_age)


def _replay(
    opening: OpeningAccount,
    contracts: Iterable[ContractTerms],
    events: Iterable[FuturesEvent],
    as_of: datetime,
    fx_max_age: timedelta | None,
) -> FuturesAccountSnapshot:
    _label(opening.account_id, "account ID")
    _currency(opening.reporting_currency)
    if fx_max_age is not None:
        _require_age(fx_max_age)
    cutoff, opens_at = _utc(as_of), _utc(opening.as_of)
    if cutoff < opens_at:
        raise ValueError("Account replay cutoff precedes the opening snapshot")
    specs: dict[str, ContractTerms] = {}
    for spec in contracts:
        if spec.contract_id in specs:
            raise ValueError(f"Duplicate contract terms for {spec.contract_id}")
        specs[spec.contract_id] = spec
    carried = {row.contract_id: row for row in opening.positions}
    positions = _position_map(opening.positions)
    for carry in carried.values():
        if carry.contract_id not in specs or not carry.quantity:
            raise ValueError("Opening positions require known terms and nonzero quantities")
        _decimal(carry.settlement_price, "opening settlement price")
        _clear_date(carry.settlement_date)
        if carry.settlement_date > specs[carry.contract_id]._local_date(opens_at):
            raise ValueError("Opening settlement date is after the exchange-local checkpoint date")
    cash: dict[str, Decimal] = defaultdict(Decimal)
    for currency, amount in opening.cash.items():
        _currency(currency)
        cash[currency] = _decimal(amount, "opening cash")
    orders: dict[str, WorkingOrder] = {}
    replaced: set[str] = set()
    executions: dict[str, _BookedFill] = {}
    marks: dict[str, dict[date, _Mark]] = defaultdict(dict)
    rates: dict[str, list[tuple[FuturesEvent, FXRate]]] = defaultdict(list)
    allowances: dict[str, MarginObservation] = {}
    latest_position = opens_at
    journal = _visible_events(events, opening.account_id, opens_at, cutoff)
    for event in journal:
        payload = event.payload
        if isinstance(payload, Order):
            if payload.contract_id not in specs:
                raise ValueError(f"Unknown order contract {payload.contract_id}")
            _submit_order(payload, event.occurred_at, orders, replaced)
        elif isinstance(payload, (Fill, OrderUpdate)):
            order_id = payload.order_id
            if order_id not in orders or event.occurred_at < orders[order_id].submitted_at:
                raise ValueError(
                    f"Order activity requires a previously submitted order: {order_id}"
                )
            order = orders[order_id]
            if isinstance(payload, OrderUpdate):
                orders[order_id] = _update_order(order, payload, event.occurred_at)
                continue
            local_date = specs[order.contract_id]._local_date(event.occurred_at)
            if (payload.clearing_date - local_date).days not in (0, 1):
                raise ValueError(
                    "Fill clearing date must be the exchange-local trade day or its following day"
                )
            if prior := executions.get(payload.execution_id):
                if (prior.fill, prior.event.occurred_at) != (payload, event.occurred_at):
                    raise ValueError(f"Conflicting execution ID {payload.execution_id}")
                continue
            orders[order_id], booked = _apply_fill(order, payload, event)
            if (
                order.contract_id in carried
                and payload.clearing_date <= carried[order.contract_id].settlement_date
            ):
                raise ValueError("Fill clearing date was already included in the opening position")
            executions[payload.execution_id] = booked
            positions[order.contract_id] = (
                positions.get(order.contract_id, 0) + booked.signed_quantity
            )
            latest_position = max(latest_position, event.occurred_at)
        elif isinstance(payload, Settlement):
            if payload.contract_id not in specs:
                raise ValueError(f"Unknown settlement contract {payload.contract_id}")
            if payload.clearing_date != specs[payload.contract_id]._local_date(event.occurred_at):
                raise ValueError(
                    "Settlement clearing date must match its exchange-local fixing date"
                )
            prior_mark = marks[payload.contract_id].setdefault(
                payload.clearing_date, _Mark(event, payload)
            )
            if (prior_mark.settlement, prior_mark.event.occurred_at) != (
                payload,
                event.occurred_at,
            ):
                raise ValueError(
                    f"Conflicting settlement for {payload.contract_id} on {payload.clearing_date}"
                )
        elif isinstance(payload, FXRate):
            if payload.currency == opening.reporting_currency:
                raise ValueError("FX rate requires a non-reporting currency")
            rates[payload.currency].append((event, payload))
        elif isinstance(payload, MarginRequirement):
            current = allowances.get(payload.currency)
            if current is None or event.occurred_at >= current.observed_at:
                allowances[payload.currency] = MarginObservation(
                    payload.currency,
                    payload.initial,
                    payload.maintenance,
                    event.occurred_at,
                    event.available_at,
                    event.sequence,
                )

    native: list[_NativeMovement] = []
    fills: dict[str, dict[date, list[_BookedFill]]] = defaultdict(lambda: defaultdict(list))
    for trade in executions.values():
        fill, event = trade.fill, trade.event
        fills[trade.contract_id][fill.clearing_date].append(trade)
        if fill.fee:
            currency = fill.fee_currency or specs[trade.contract_id].currency
            native.append(
                _NativeMovement(
                    event,
                    trade.contract_id,
                    fill.clearing_date,
                    "fee",
                    currency,
                    -fill.fee,
                    event.available_at,
                )
            )
    for contract_id, contract_marks in marks.items():
        native.extend(
            _settle(
                specs[contract_id],
                carried.get(contract_id),
                contract_marks,
                fills.get(contract_id, {}),
                opens_at,
            )
        )
    fx = _FX(opening.reporting_currency, rates, fx_max_age)
    movements = tuple(
        fx.movement(row)
        for row in sorted(native, key=lambda row: (row.available_at, row.event.sequence))
    )
    for movement in movements:
        cash[movement.currency] += movement.amount
    ordered = tuple(orders[key] for key in sorted(orders))
    margin = tuple(allowances[key] for key in sorted(allowances))
    missing: set[str] = set()
    return FuturesAccountSnapshot(
        account_id=opening.account_id,
        reporting_currency=opening.reporting_currency,
        as_of=cutoff,
        last_sequence=len(journal),
        latest_position_at=latest_position,
        positions=tuple(
            Position(key, quantity) for key, quantity in sorted(positions.items()) if quantity
        ),
        orders=ordered,
        exposures=_working_exposure(positions, ordered),
        cash=MappingProxyType(dict(sorted(cash.items()))),
        cash_reporting=_reporting_total(cash.items(), fx, cutoff, missing),
        cash_movements=movements,
        margin=margin,
        initial_margin_reporting=_reporting_total(
            ((row.currency, row.initial) for row in margin),
            fx,
            cutoff,
            missing,
        )
        if margin
        else None,
        maintenance_margin_reporting=_reporting_total(
            ((row.currency, row.maintenance) for row in margin),
            fx,
            cutoff,
            missing,
        )
        if margin
        else None,
        unpriced_currencies=tuple(sorted(missing)),
        fx_rates=tuple(
            mark
            for currency in sorted(rates)
            if (mark := fx.lookup(currency, cutoff, cutoff)) is not None
        ),
    )


def reconcile_positions(
    state: FuturesAccountSnapshot, external: ExternalPositions, *, max_age: timedelta
) -> PositionReconciliation:
    """Gate order planning on a recent, known, matching external position snapshot."""
    _require_age(max_age)
    observed, available = _utc(external.observed_at), _utc(external.available_at)
    if available < observed:
        raise ValueError("External availability must follow its observation")
    issues = []
    if external.account_id != state.account_id:
        issues.append("account_mismatch")
    if available > state.as_of:
        issues.append("snapshot_not_known")
    if state.as_of - observed > max_age:
        issues.append("stale_snapshot")
    if observed < state.latest_position_at:
        issues.append("snapshot_precedes_fill")
    if any(order.unconfirmed_quantity for order in state.orders):
        issues.append("unconfirmed_order_fills")
    if external.account_id != state.account_id or available > state.as_of:
        return PositionReconciliation(tuple(issues), ())
    broker, ledger = _position_map(external.positions), _position_map(state.positions)
    differences = []
    for key in sorted(broker.keys() | ledger.keys()):
        local, reported = ledger.get(key, 0), broker.get(key, 0)
        if local != reported:
            differences.append(PositionDifference(key, local, reported))
    return PositionReconciliation(tuple(issues), tuple(differences))
