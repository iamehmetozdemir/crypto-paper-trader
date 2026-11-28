"""İnternet gerektirmeyen testler; tüm veriler burada uydurulur."""
import gzip
import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

import download_history as history
import record_orderbook as recorder

START = 1_760_000_040_000  # dakika başına denk gelen bir milisaniye damgası


def row(minute, open_=10, high=11, low=9, close=10, stamp_scale=1):
    stamp = (START + minute * 60_000) * stamp_scale
    return f"{stamp},{open_},{high},{low},{close},5,0,50,3,2,20,0"


def zipped(lines):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("x.csv", "\n".join(lines) + "\n")
    return buffer.getvalue()


def test_months_include_both_ends():
    assert history.months("2025-11", "2026-01") == ["2025-11", "2025-12", "2026-01"]


@pytest.mark.parametrize("header", [[], ["open_time," + ",".join(history.COLUMNS[1:])]])
def test_parse_with_and_without_header(header):
    frame = history.parse_zip(zipped(header + [row(0), row(1)]))
    assert len(frame) == 2
    assert frame["open_time"].iloc[1] - frame["open_time"].iloc[0] == history.MINUTE


def test_millisecond_and_microsecond_stamps_agree():
    ms = history.parse_zip(zipped([row(0)]))
    us = history.parse_zip(zipped([row(0, stamp_scale=1000)]))
    assert ms["open_time"].iloc[0] == us["open_time"].iloc[0]


def test_clean_reports_duplicates_bad_rows_and_gaps():
    lines = [row(3), row(0), row(0), row(1, high=8), row(6)]
    frame, report = history.clean(history.parse_zip(zipped(lines)))
    assert report["tekrar"] == 1
    assert report["bozuk"] == 1
    assert report["eksik_dakika"] == 4  # 1, 2, 4, 5
    assert frame["open_time"].is_monotonic_increasing
    assert len(frame) == 3


def test_checksum():
    good = hashlib.sha256(b"abc").hexdigest()
    history.verify_checksum(b"abc", f"{good}  file.zip")
    with pytest.raises(ValueError):
        history.verify_checksum(b"abd", f"{good}  file.zip")


def test_book_is_trimmed_and_numeric():
    side = [{"px": str(i), "sz": "2", "n": 1} for i in range(1, 30)]
    message = {"channel": "l2Book",
               "data": {"coin": "ADA", "time": 1, "levels": [side, side]}}
    [record] = recorder.to_records(message, 2)
    assert len(record["bids"]) == 5 and record["asks"][0] == [1.0, 2.0]


def test_every_coin_gets_fast_book_and_trades():
    requests = [r["subscription"] for r in recorder.subscriptions(["ADA", "TRX"])]
    assert len(requests) == 4
    assert all(r["fast"] for r in requests if r["type"] == "l2Book")
    assert {r["coin"] for r in requests if r["type"] == "trades"} == {"ADA", "TRX"}


def test_trades_drop_wallet_addresses():
    trade = {"coin": "ADA", "side": "B", "px": "0.5", "sz": "10", "time": 1,
             "tid": 7, "hash": "0x0", "users": ["0xa", "0xb"]}
    [record] = recorder.to_records({"channel": "trades", "data": [trade]}, 2)
    assert record["id"] == 7 and "users" not in record


def test_control_messages_are_ignored():
    assert recorder.to_records({"channel": "pong"}, 1) == []
    assert recorder.to_records({"channel": "subscriptionResponse", "data": {}}, 1) == []


def test_writer_appends_readable_blocks(tmp_path):
    writer = recorder.Writer(tmp_path)
    for number in (1, 2):
        writer.add({"received": START, "n": number})
        writer.flush()
    [path] = tmp_path.glob("*.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert [json.loads(line)["n"] for line in handle] == [1, 2]
