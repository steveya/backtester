import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from backtester.futures_positions import (
    ContractTerms,
    ExternalPositions,
    Fill,
    FuturesEvent,
    FXRate,
    MarginRequirement,
    OpeningAccount,
    OpeningPosition,
    Order,
    OrderUpdate,
    Position,
    Settlement,
    reconcile_positions,
    replay_futures_account,
)

D = Decimal
ES = "CME/ES/2026-06"
ES_NEXT = "CME/ES/2026-09"
FESX = "EUREX/FESX/2026-06"
CL = "NYMEX/CL/2026-06"
ZN = "CBOT/ZN/2026-06"
ACCOUNT = "paper"
TERMS = (
    ContractTerms(ES, "USD", D("50"), "America/Chicago", 2),
    ContractTerms(ES_NEXT, "USD", D("50"), "America/Chicago", 2),
    ContractTerms(FESX, "EUR", D("10"), "Europe/Berlin", 2),
    ContractTerms(CL, "USD", D("1000"), "America/Chicago", 2),
    ContractTerms(ZN, "USD", D("1000"), "America/Chicago", 2),
)


def at(day, hour=0, minute=0):
    return datetime(2026, 6, day, hour, minute, tzinfo=timezone.utc)


def event(sequence, day, payload, *, at_hour=12, available=None):
    occurred = at(day, at_hour, sequence % 60)
    return FuturesEvent(ACCOUNT, sequence, occurred, available or occurred, payload)


def fill(order_id, execution_id, day, lots, price, fee="0", currency=None):
    return Fill(order_id, execution_id, date(2026, 6, day), lots, D(price), D(fee), currency)


def settle(contract, day, price):
    return Settlement(contract, date(2026, 6, day), D(price))


def replay(events, as_of=None, opening=None, fx_max_age=None):
    opening = opening or OpeningAccount(ACCOUNT, "USD", at(1), {"USD": D("10000")})
    return replay_futures_account(
        opening, TERMS, events, as_of=as_of or at(10), fx_max_age=fx_max_age
    )


def test_partial_fill_restart_and_cancel_replace_keep_confirmed_and_pending_separate():
    ordered = [
        event(1, 2, Order("first", ES, 4)),
        event(2, 2, OrderUpdate("first", "acknowledged")),
        event(3, 2, fill("first", "exec-1", 2, 2, "100", "1", "USD")),
        event(4, 2, OrderUpdate("first", "cancel_pending")),
        event(5, 2, OrderUpdate("first", "cancelled", filled_quantity=2)),
        event(6, 2, Order("replacement", ES, 2, replaces_order_id="first")),
        event(7, 2, OrderUpdate("replacement", "acknowledged")),
    ]
    # Delivery of an already-known immutable execution under another journal sequence.
    ordered.append(replace(ordered[2], sequence=8, available_at=at(2, 13)))
    pending = replay(ordered, as_of=at(2, 12, 4))
    assert pending.positions == (Position(ES, 2),)
    assert pending.orders[0].status == "pending_cancel"
    assert pending.orders[0].remaining_quantity == 2
    assert pending.exposures[0].minimum == 2
    assert pending.exposures[0].maximum == 4
    result = replay(ordered)
    assert result == replay(reversed(ordered))
    assert result.positions == pending.positions
    assert result.cash["USD"] == D("9999")
    assert [o.remaining_quantity for o in result.orders] == [0, 2]
    assert len(result.cash_movements) == 1
    assert result.last_sequence == 8


def test_reversal_uses_settlement_variation_not_purchase_notional():
    events = [
        event(1, 2, Order("open", ES, 3)),
        event(2, 2, fill("open", "a", 2, 2, "100", "1", "USD")),
        event(3, 2, fill("open", "b", 2, 1, "101", "1", "USD")),
        event(4, 2, settle(ES, 2, "103"), at_hour=18),
        event(5, 3, Order("flip", ES, -5)),
        event(6, 3, fill("flip", "c", 3, 5, "101")),
        event(7, 3, settle(ES, 3, "99"), at_hour=18),
        event(8, 4, settle(ES, 4, "95"), at_hour=18),
    ]
    assert replay(events, as_of=at(2, 13)).cash["USD"] == D("9998")
    result = replay(events)
    assert result.positions == (Position(ES, -2),)
    assert [m.amount for m in result.cash_movements if m.kind == "variation"] == [
        D("400"),
        D("-100"),
        D("400"),
    ]
    assert result.cash["USD"] == D("10698")


def test_dated_roll_legs_reconcile_separately():
    opening = OpeningAccount(
        ACCOUNT,
        "USD",
        at(1),
        {"USD": D("10000")},
        (OpeningPosition(ES, 2, D("100"), date(2026, 5, 29)),),
    )
    events = [
        event(1, 2, Order("out", ES, -2)),
        event(2, 2, Order("in", ES_NEXT, 2)),
        event(3, 2, fill("out", "a", 2, 1, "105")),
        event(4, 2, fill("in", "b", 2, 2, "110")),
        event(5, 2, settle(ES, 2, "106"), at_hour=18),
        event(6, 2, settle(ES_NEXT, 2, "108"), at_hour=18),
    ]
    result = replay(events, opening=opening)
    assert result.positions == (Position(ES, 1), Position(ES_NEXT, 2))
    assert [m.amount for m in result.cash_movements] == [D("550"), D("-200")]
    assert result.exposures[0].minimum == 0
    assert result.exposures[0].maximum == 1


def test_clearing_date_and_late_availability_control_settlement_and_replay():
    events = [
        event(1, 2, Order("buy", ZN, 2)),
        event(2, 2, settle(ZN, 2, "112.015625"), at_hour=18),
        # Same clearing date despite execution after the exchange's fixing time.
        event(3, 2, fill("buy", "a", 2, 2, "112"), at_hour=19, available=at(3, 7)),
        event(4, 3, settle(ZN, 3, "112.03125"), at_hour=18),
    ]
    before = replay(events, as_of=at(3, 6, 59))
    assert before.positions == ()
    assert before.cash["USD"] == D("10000")
    after = replay(events)
    assert [(m.amount, m.available_at) for m in after.cash_movements] == [
        (D("31.26"), at(3, 7)),
        (D("31.24"), at(3, 18, 4)),
    ]


def test_negative_price_round_trip_still_posts_settlement_when_flat():
    events = [
        event(1, 2, Order("open", CL, 1)),
        event(2, 2, fill("open", "a", 2, 1, "-1.50")),
        event(3, 2, Order("close", CL, -1)),
        event(4, 2, fill("close", "b", 2, 1, "0")),
        event(5, 2, settle(CL, 2, "0"), at_hour=18),
    ]
    result = replay(events)
    assert result.positions == ()
    assert result.cash["USD"] == D("11500")


def test_native_cash_historical_fx_and_current_margin_are_separate():
    events = [
        event(1, 2, FXRate("EUR", D("1.20")), at_hour=11),
        event(2, 2, Order("buy", FESX, 1)),
        event(3, 2, fill("buy", "a", 2, 1, "100", "2", "EUR")),
        event(4, 2, settle(FESX, 2, "105"), at_hour=17),
        event(5, 2, MarginRequirement("EUR", D("100"), D("70")), at_hour=18),
        event(6, 3, FXRate("EUR", D("1.30")), at_hour=11),
    ]
    result = replay(events)
    assert result.cash["EUR"] == D("48")
    assert result.cash["USD"] == D("10000")
    assert [m.reporting_amount for m in result.cash_movements] == [D("-2.40"), D("60")]
    assert result.cash_reporting == D("10062.40")
    assert result.initial_margin_reporting == D("130")
    assert result.reporting_rate("USD") == D("1")
    assert result.reporting_rate("EUR") == D("1.30")
    assert result.fx_rates[0].observed_at == at(3, 11, 6)
    assert replay(events, as_of=at(2, 20)).reporting_rate("EUR") == D("1.20")
    assert result.maintenance_margin_reporting == D("91")
    assert result.margin[0].observed_at == at(2, 18, 5)
    assert result.margin[0].available_at == at(2, 18, 5)
    assert json.loads(json.dumps(result.to_record()))["cash"] == {"EUR": "48", "USD": "10000"}
    stale = replay(events, fx_max_age=timedelta(days=1))
    assert stale.cash_reporting is None and stale.initial_margin_reporting is None
    assert stale.unpriced_currencies == ("EUR",)
    assert stale.reporting_rate("EUR") is None


def test_external_positions_gate_rejects_stale_future_and_mismatched_data():
    events = [event(1, 2, Order("a", ES, 2)), event(2, 2, fill("a", "x", 2, 1, "100"))]
    actual = replay(events, as_of=at(2, 13))
    fresh = ExternalPositions(ACCOUNT, at(2, 12, 50), at(2, 12, 51), (Position(ES, 1),))

    def check(external):
        return reconcile_positions(actual, external, max_age=timedelta(minutes=15))

    assert check(fresh).ready
    assert "stale_snapshot" in check(replace(fresh, observed_at=at(2, 12, 39))).issues
    assert "snapshot_precedes_fill" in check(replace(fresh, observed_at=at(2, 12, 1))).issues
    assert "snapshot_not_known" in check(replace(fresh, available_at=at(2, 13, 1))).issues
    for external in (
        replace(fresh, available_at=at(2, 13, 1), positions=(Position(ES, 100),)),
        replace(fresh, account_id="other", positions=(Position(ES, 100),)),
    ):
        withheld = check(external)
        assert not withheld.ready and withheld.differences == ()
    mismatch = check(replace(fresh, positions=(Position(ES, 2),)))
    assert not mismatch.ready and mismatch.differences[0].broker_quantity == 2


def test_cancel_ack_and_replacements_fail_closed_if_unreconciled():
    events = [event(1, 2, Order("o", ES, 3)), event(2, 2, fill("o", "x", 2, 1, "100"))]
    with pytest.raises(ValueError, match="cumulative fill"):
        replay([*events, event(3, 2, OrderUpdate("o", "cancelled", filled_quantity=4))])
    with pytest.raises(ValueError, match="cancelled"):
        replay([*events, event(3, 2, Order("r", ES, 2, replaces_order_id="o"))])
    with pytest.raises(ValueError, match="execution ID"):
        replay([*events, event(3, 2, fill("o", "x", 2, 1, "101"))])
    with pytest.raises(ValueError, match="sequence"):
        replay([*events, event(4, 2, OrderUpdate("o", "cancel_pending"))])


def test_opposing_working_orders_keep_both_sides_in_exposure_bounds():
    result = replay([event(1, 2, Order("buy", ES, 5)), event(2, 2, Order("sell", ES, -5))])
    exposure = result.exposures[0]
    assert exposure.if_all_fill == 0
    assert exposure.minimum == -5
    assert exposure.maximum == 5


def test_terminal_update_and_replacement_respect_economic_event_clocks():
    entries = [event(1, 2, Order("a", ES, 3)), event(2, 2, fill("a", "x", 2, 1, "100"))]
    premature_ack = replace(
        event(3, 2, OrderUpdate("a", "cancelled", filled_quantity=1)),
        occurred_at=at(2, 12, 1),
    )
    with pytest.raises(ValueError, match="precedes a confirmed fill"):
        replay([*entries, premature_ack])
    cancelled = event(3, 2, OrderUpdate("a", "cancelled", filled_quantity=1))
    premature_replacement = replace(
        event(4, 2, Order("b", ES, 2, replaces_order_id="a")),
        occurred_at=at(2, 12, 2),
    )
    with pytest.raises(ValueError, match="Replacement requires"):
        replay([*entries, cancelled, premature_replacement])


def test_late_fill_reconciles_early_cancellation_without_reopening_order():
    cancelled = event(2, 2, OrderUpdate("a", "cancelled", filled_quantity=1), at_hour=13)
    execution = event(3, 2, fill("a", "x", 2, 1, "100"), available=at(2, 14))
    acknowledgment = event(
        4, 2, OrderUpdate("a", "acknowledged", filled_quantity=0), available=at(2, 14, 1)
    )
    replacement = event(5, 2, Order("b", ES, 2, replaces_order_id="a"), at_hour=15)
    repeated = replace(replacement, sequence=6, available_at=at(2, 16))
    events = [
        event(1, 2, Order("a", ES, 3)),
        cancelled,
        execution,
        acknowledgment,
        replacement,
        repeated,
    ]
    pending = replay(events, as_of=at(2, 13, 30))
    assert pending.positions == ()
    assert pending.orders[0].status == "awaiting_fills"
    assert pending.orders[0].unconfirmed_quantity == 1
    assert pending.orders[0].remaining_quantity == 3
    assert pending.exposures[0].maximum == 3
    broker = ExternalPositions(ACCOUNT, at(2, 13, 25), at(2, 13, 26), ())
    reconciliation = reconcile_positions(pending, broker, max_age=timedelta(minutes=10))
    assert reconciliation.issues == ("unconfirmed_order_fills",)
    assert not reconciliation.ready
    with pytest.raises(ValueError, match="Replacement requires"):
        replay([*events[:2], replace(replacement, sequence=3)])

    caught_up = replay(events, as_of=at(2, 16))
    assert caught_up.positions == (Position(ES, 1),)
    assert [(order.status, order.remaining_quantity) for order in caught_up.orders] == [
        ("cancelled", 0),
        ("submitted", 2),
    ]
    broker = ExternalPositions(ACCOUNT, at(2, 15, 55), at(2, 15, 56), (Position(ES, 1),))
    assert reconcile_positions(caught_up, broker, max_age=timedelta(minutes=10)).ready
    assert caught_up.to_record() == replay(reversed(events), as_of=at(2, 16)).to_record()


def test_early_filled_acknowledgment_waits_for_all_executions():
    events = [
        event(1, 2, Order("a", ES, -2)),
        event(2, 2, OrderUpdate("a", "acknowledged", filled_quantity=1), at_hour=13),
        event(3, 2, OrderUpdate("a", "filled", filled_quantity=2), at_hour=13),
        event(4, 2, fill("a", "x", 2, 1, "100"), available=at(2, 14)),
        event(5, 2, fill("a", "y", 2, 1, "102"), available=at(2, 15)),
    ]
    assert replay(events, as_of=at(2, 13, 2)).orders[0].unconfirmed_quantity == 1
    partial = replay(events, as_of=at(2, 14))
    assert partial.positions == (Position(ES, -1),)
    assert partial.orders[0].status == "awaiting_fills"
    assert partial.orders[0].unconfirmed_quantity == 1
    assert partial.exposures[0].minimum == -2
    settled = replay(events)
    assert settled.positions == (Position(ES, -2),)
    assert settled.orders[0].status == "filled"
    assert settled.orders[0].unconfirmed_quantity == 0
    with pytest.raises(ValueError, match="deferred terminal report"):
        replay([*events[:4], replace(events[4], occurred_at=at(2, 14))])


def test_order_rejection_cannot_remove_acknowledged_pending_cancel_exposure():
    submitted = event(1, 2, Order("a", ES, 3))
    accepted = event(2, 2, OrderUpdate("a", "acknowledged", filled_quantity=0))
    pending = event(3, 2, OrderUpdate("a", "cancel_pending", filled_quantity=0))
    rejected = event(4, 2, OrderUpdate("a", "rejected", filled_quantity=0))
    with pytest.raises(ValueError, match="Only an unfilled submitted order"):
        replay([submitted, accepted, pending, rejected])
    rejected_before_acceptance = replay(
        [submitted, replace(pending, sequence=2), replace(rejected, sequence=3)]
    )
    assert rejected_before_acceptance.orders[0].status == "rejected"
    with pytest.raises(ValueError, match="conflicts with a terminal report"):
        replay(
            [
                submitted,
                replace(pending, sequence=2),
                replace(rejected, sequence=3),
                replace(accepted, sequence=4, available_at=at(2, 13)),
            ]
        )


def test_cancel_rejections_and_requests_replay_in_economic_time():
    submitted = event(1, 2, Order("a", ES, 3))
    accepted = event(2, 2, OrderUpdate("a", "acknowledged", filled_quantity=0))
    request = event(3, 2, OrderUpdate("a", "cancel_pending", filled_quantity=0))
    refusal = event(4, 2, OrderUpdate("a", "cancel_rejected", filled_quantity=0))
    duplicate_refusal = replace(refusal, sequence=5, available_at=at(2, 13))
    duplicate_request = replace(request, sequence=6, available_at=at(2, 14))
    normal = replay([submitted, accepted, request, refusal, duplicate_refusal, duplicate_request])
    out_of_order = replay(
        [
            submitted,
            accepted,
            replace(refusal, sequence=3),
            replace(request, sequence=4, available_at=at(2, 12, 5)),
        ]
    )
    assert normal.orders == out_of_order.orders
    assert normal.orders[0].status == "working"
    assert normal.exposures[0].maximum == 3
    retry = event(5, 2, OrderUpdate("a", "cancel_pending"), at_hour=13)
    stale_rejection = replace(refusal, sequence=6, available_at=at(2, 14))
    assert (
        replay([submitted, accepted, request, refusal, retry, stale_rejection]).orders[0].status
        == "pending_cancel"
    )


def test_exchange_local_clearing_dates_bound_cash_and_allow_overnight_fills():
    with pytest.raises(ValueError, match="Opening settlement date"):
        replay(
            [],
            opening=OpeningAccount(
                ACCOUNT,
                "USD",
                at(2, 23),
                {},
                (OpeningPosition(ES, 1, D("100"), date(2026, 6, 3)),),
            ),
        )
    order = event(1, 2, Order("a", ES, 1))
    overnight = event(2, 3, fill("a", "x", 3, 1, "100"), at_hour=0)
    with pytest.raises(ValueError, match="Fill clearing date"):
        replay([order, replace(overnight, payload=fill("a", "x", 9, 1, "100"))])
    with pytest.raises(ValueError, match="Settlement clearing date"):
        replay([order, overnight, event(3, 3, settle(ES, 4, "103"), at_hour=18)])
    before_mark = replay([order, overnight], as_of=at(3, 1))
    assert before_mark.positions == (Position(ES, 1),)
    assert before_mark.cash["USD"] == D("10000")
    result = replay([order, overnight, event(3, 3, settle(ES, 3, "103"), at_hour=18)])
    assert result.cash["USD"] == D("10150")
    assert result.cash_movements[0].clearing_date == date(2026, 6, 3)


def test_malformed_journal_duplicates_are_rejected_before_deduplication():
    order = event(1, 2, Order("a", ES, 2))
    trade = event(2, 2, fill("a", "x", 2, 1, "100"))
    malformed = replace(trade, payload=replace(trade.payload, quantity=True))
    for events in ([trade, malformed], [malformed, trade], [trade, replace(malformed, sequence=3)]):
        with pytest.raises(ValueError, match="integer"):
            replay([order, *events])


def test_margin_receipt_preserves_the_observation_clock_and_decimal_values():
    current = event(1, 2, MarginRequirement("USD", D("100.00"), D("85.00")), at_hour=18)
    late = event(2, 2, MarginRequirement("USD", D("200"), D("150")), available=at(3))
    account = replay([late, current])
    assert account.initial_margin_reporting == D("100")
    assert account.to_record()["margin"] == [
        {
            "currency": "USD",
            "initial": "100",
            "maintenance": "85",
            "observed_at": "2026-06-02T18:01:00+00:00",
            "available_at": "2026-06-02T18:01:00+00:00",
            "sequence": 1,
        },
    ]


def test_missing_prior_settlement_cannot_post_to_a_later_clearing_date():
    events = [
        event(1, 2, Order("a", ES, 1)),
        event(2, 2, fill("a", "x", 2, 1, "100")),
        event(3, 3, settle(ES, 3, "102"), at_hour=18),
    ]
    with pytest.raises(ValueError, match="Earlier clearing date"):
        replay(events)
