"""Regression cases for table parsing, repair provenance and cleanup ordering."""

from datetime import date, timedelta

from crg_climate.noaa import parse_delimited_text


def test_shifted_rows_follow_station_and_sorted_index():
    text = """STATION,NAME,DATE,TMAX
A,West,2024-01-03,6
1/2/2024,7,,
B,East,2024-01-01,8
1/2/2024,9,,
1/2/2024,10,,
1/3/2024,11,,overflow,extra
"""
    result = parse_delimited_text(text, "input.csv")
    a, b = result["stations"]
    assert [a["stationCode"], b["stationCode"]] == ["A", "B"]
    assert a["rows"][0] == {"DATE": "2024-01-02", "STATION": None, "NAME": None, "TMAX": 7.0}
    assert a["repairs"][0]["index"] == 0
    assert a["repairs"][0]["reason"].endswith("Station ID inherited from preceding row (A).")
    assert [(r["row_id"], r["index"], r["applied"]) for r in b["repairs"]] == [
        (5, 1, True), (6, None, True), (7, None, False)
    ]
    assert b["repairs"][-1]["repaired_row"] is None
    assert b["repairs"][-1]["original_row"]["TMAX"] == "overflow"
    assert b["repairs"][-1]["reason"].endswith("Station ID inherited from preceding row (B).")
    assert result["warnings"][0] == "1 row(s) had extra non-empty fields that were ignored."
    reverted = parse_delimited_text(text, "input.csv", repair_shifted_rows=False)["stations"][0]
    assert len(reverted["rows"]) == 1
    assert reverted["repairs"][0]["applied"] is False
    assert reverted["repairs"][0]["repaired_row"]["TMAX"] == "7"


def test_many_repaired_rows_keep_original_line_numbers():
    start = date(2000, 1, 1)
    text = "STATION,DATE,TMAX\nA,2000-01-01,1\n# comment\n"
    text += "".join(f"{start + timedelta(days=i)},2,\n" for i in range(1, 3001))
    station = parse_delimited_text(text, "input.csv")["stations"][0]
    assert len(station["rows"]) == 3001
    assert [(r["row_id"], r["index"]) for r in station["repairs"]] == [
        (i + 3, i) for i in range(1, 3001)
    ]


def test_cleanup_order_and_dropped_rows_in_type_detection():
    text = '''DATE,TMIN,TMAX,SNOW,PRCP,TMAX_ATTRIBUTES,other
2024-02-29,-9999,999.9000000001,T,t,",X,W",bad
20240228,-9,NA,1,0,",,W",1
28/02/2024,999,1,T,T,",Q,W",2
2023-02-29,3,4,1,2,,3
２０２４-０３-０１,4,5,2,3,,4
'''
    st = parse_delimited_text(text, "input.csv", date_order="dmy")["stations"][0]
    assert [r["DATE"] for r in st["rows"]] == ["2024-02-28", "2024-02-29", "2024-03-01"]
    assert st["rows"][0]["TMIN"] == -9.0
    assert st["rows"][1]["SNOW"] == st["rows"][1]["PRCP"] == 0.0
    assert st["rows"][1]["other"] is None
    assert st["cleanups"] == {
        "sentinels_scrubbed": {"TMIN": 1, "TMAX": 1},
        "trace_values": {"SNOW": 1, "PRCP": 1},
        "missing_text": {"TMAX": 1},
        "unparseable_dates": 1,
        "duplicate_dates": 1,
        "non_numeric_values": {"other": 1},
        "quality_flagged": {"TMAX": 1},
    }
    assert list(st["cleanups"]["sentinels_scrubbed"]) == ["TMIN", "TMAX"]
    assert list(st["cleanups"]["trace_values"]) == ["SNOW", "PRCP"]
    assert st["warnings"][0] == "Rows were not in date order and have been sorted."
    assert [c["observed"] for c in st["columns"]] == [3, 2, 1, 3, 3, 2, 2]


def test_generic_text_and_numeric_sentinels():
    st = parse_delimited_text("Label;value\nabc;999\nNA;-9999\ndef;nan\n", "data.csv")["stations"][0]
    assert st["kind"] == "generic"
    assert st["rows"] == [
        {"Label": "abc", "value": 999.0},
        {"Label": None, "value": None},
        {"Label": "def", "value": None},
    ]
    assert st["cleanups"]["missing_text"] == {"value": 1}


def test_annual_text_series():
    st = parse_delimited_text("Year Value\n2002 4\n2000 -9\n2001 -9999\n", "days.txt")["stations"][0]
    assert st["layout"] == "year_value"
    assert st["rows"] == [
        {"YEAR": 2000, "VALUE": -9.0},
        {"YEAR": 2001, "VALUE": None},
        {"YEAR": 2002, "VALUE": 4.0},
    ]


def test_inferred_text_wins_when_generated_and_literal_headers_collide():
    text = "X,X,X_1,date\n1,abc,1000,2024-01-01\n2,def,NA,2024-01-02\n"
    st = parse_delimited_text(text, "mixed.csv")["stations"][0]
    assert st["rows"][0]["X_1"] == "1000"
    assert all(not c["numeric"] for c in st["columns"] if c["name"] == "X_1")


def test_iso_fast_path_falls_back_on_malformed_quote():
    text = 'DATE,TMAX\n2024-12-1",55\n'
    st = parse_delimited_text(text, "quoted.csv")["stations"][0]
    assert [r["DATE"] for r in st["rows"]] == ["2024-12-01"]
