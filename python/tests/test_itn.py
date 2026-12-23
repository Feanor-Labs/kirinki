"""Unit tests for deterministic Offline ITN v2 formatter."""
from __future__ import annotations

from kirinki.itn import format_offline_itn


def test_percentages_decimals_and_currency() -> None:
    assert format_offline_itn("Conversion is eighty five percent.") == "Conversion is 85%."
    assert format_offline_itn("Up two point five percent.") == "Up 2.5%."
    assert format_offline_itn("The ratio is two point four.") == "The ratio is 2.4."
    assert format_offline_itn("It costs four dollars and ninety nine cents.") == "It costs $4.99."
    assert format_offline_itn("Budget is twenty five thousand dollars.") == "Budget is $25,000."
    assert format_offline_itn("Raised two point five million dollars.") == "Raised $2.5 million."


def test_times_dates_versions_and_prose_guards() -> None:
    assert format_offline_itn("Meet at seven fifteen pm on November twenty second.") == "Meet at 7:15 PM on November 22nd."
    assert format_offline_itn("Call at six am.") == "Call at 6 AM."
    assert format_offline_itn("Shipping v four point two today.") == "Shipping v4.2 today."
    assert format_offline_itn("Released in twenty twenty six.") == "Released in 2026."
    assert format_offline_itn("Email john at gmail dot com please.") == "Email john@gmail.com please."
    assert format_offline_itn("One of us will look at this point tomorrow.") == "One of us will look at this point tomorrow."
    assert format_offline_itn("Give me one or two minutes.") == "Give me one or two minutes."
    assert format_offline_itn("Thanks a million for helping over the last two weeks.") == "Thanks a million for helping over the last two weeks."


def test_phones_ids_addresses_and_domains() -> None:
    assert format_offline_itn("Her number is three one two, five five five, zero one four seven.") == "Her number is (312) 555-0147."
    assert format_offline_itn("Check invoice hash forty four twenty and pin four eight one nine.") == "Check invoice #4420 and pin 4819."
    assert format_offline_itn("Return a four twenty nine from Q four version three at Terminal three.") == "Return a 429 from Q4 version 3 at Terminal 3."
    assert format_offline_itn("In billing dot ts check benefits dot acme dot co under budget slash twenty twenty six.") == "In billing.ts check benefits.acme.co under budget/2026."
    assert format_offline_itn("We need yes slash no answers.") == "We need yes slash no answers."
