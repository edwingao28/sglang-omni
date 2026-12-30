# SPDX-License-Identifier: Apache-2.0
"""Offline acceptance checks for the explicit public lookup demo."""

import asyncio
from datetime import date, timedelta
from urllib.error import URLError

import pytest

from playground.cascade import lookups


def public_response(host, parameters):
    if host == "geocoding-api.open-meteo.com":
        city = parameters["name"]
        country = {
            "Tokyo": ("Japan", "JP", "Asia/Tokyo"),
            "Singapore": ("Singapore", "SG", "Asia/Singapore"),
            "San Francisco": ("United States", "US", "America/Los_Angeles"),
        }
        label, code, timezone = country[city]
        return {
            "results": [
                {
                    "name": city,
                    "country": label,
                    "country_code": code,
                    "latitude": 35.7,
                    "longitude": 139.7,
                    "timezone": timezone,
                }
            ]
        }
    if host == "api.open-meteo.com" and "daily" in parameters:
        return {
            "daily": {
                "time": [f"2026-12-{day:02d}" for day in range(21, 28)],
                "precipitation_probability_max": [60, 40, 30, 20, 10, 5, 0],
            }
        }
    if host == "api.open-meteo.com":
        return {
            "current": {
                "time": "2026-12-21T10:00",
                "temperature_2m": 28,
                "weather_code": 61,
                "apparent_temperature": 30,
                "relative_humidity_2m": 70,
                "precipitation": 1,
                "wind_speed_10m": 5,
            }
        }
    if host in ("en.wikipedia.org", "zh.wikipedia.org"):
        title = "Photosynthesis" if host.startswith("en.") else "光合作用"
        extract = (
            "Photosynthesis converts light into chemical energy. It supports many food chains."
            if host.startswith("en.")
            else "光合作用也称光能合成，把光能转化为化学能，" + "维持食物链" * 20 + "。"
        )
        return {"query": {"pages": {"1": {"title": title, "extract": extract}}}}
    raise AssertionError(f"unexpected public destination: {host}")


def test_explicit_requests_keep_their_language_and_sources(monkeypatch):
    monkeypatch.setattr(lookups, "fetch_json", public_response)
    cases = (
        ("请查一下东京现在是几点。", "zh", "Asia/Tokyo"),
        ("What time is it in Tokyo?", "en", "Asia/Tokyo"),
        ("What is the temperature in Singapore?", "en", "28 °C"),
        ("What's the weather like in SF right now?", "en", "28 °C"),
        ("旧金山今天要带伞吗？把一周预报放在屏幕上。", "zh", "| 日期 |"),
        (
            "Will I need an umbrella in San Francisco today? Show the weekly forecast.",
            "en",
            "| Date |",
        ),
        ("请帮我查一下百科，什么是光合作用？", "zh", "光合作用"),
        ("What is photosynthesis?", "en", "Photosynthesis"),
        ("请把十公里换算成英里。", "zh", "6.2137"),
        ("Please convert 10 kilometers to miles.", "en", "6.2137"),
        ("请帮我算一下，二十三加十九等于多少？", "zh", "42"),
        ("What is twelve plus eight?", "en", "20"),
        ("Calculate (12+8)*3", "en", "60"),
        ("请比较 H 一百和 H 两百的显存和带宽，把表格放在屏幕上。", "zh", "141 GB"),
        ("Compare H100 and H200 memory and bandwidth.", "en", "141 GB"),
    )
    for question, language, expected in cases:
        assert lookups.supports(question)
        result = asyncio.run(lookups.lookup(question))
        assert result["status"] == "ok"
        assert expected in result["show"]
        assert result["say"] and result["title"]
        if "光合作用" in question:
            assert "光能转化为化学能" in result["say"]
        assert all(
            isinstance(result[field], str)
            for field in ("title", "say", "show", "source")
        )
        if language == "en":
            assert not any(
                "\u4e00" <= character <= "\u9fff" for character in result["say"]
            )
        else:
            assert any("\u4e00" <= character <= "\u9fff" for character in result["say"])
    weekly = asyncio.run(lookups.lookup(cases[4][0]))
    assert len(weekly["show"].splitlines()) == 9
    assert weekly["source"] == "https://open-meteo.com/en/docs"
    assert weekly["source"] not in weekly["show"]
    hardware = asyncio.run(lookups.lookup(cases[-1][0]))
    assert "nvidia.com/en-us/data-center/h100/" in hardware["source"]
    assert "nvidia.com/en-us/data-center/h200/" in hardware["source"]


@pytest.mark.parametrize(
    ("question", "expected"),
    (("what is .5 + .2", ".5 + .2 = 0.7"), ("23 加 19 等于多少？", "23 + 19 = 42")),
)
def test_arithmetic_keeps_decimal_points_and_spoken_spacing(question, expected):
    """Leading decimal points and spaces before a spoken suffix must not change the answer."""
    assert lookups.supports(question)
    answer = asyncio.run(lookups.lookup(question))
    assert answer["status"] == "ok"
    assert answer["show"] == expected


@pytest.mark.parametrize("number", ("一百二", "两千三", "一百二三"))
def test_ambiguous_chinese_numbers_are_refused(number):
    with pytest.raises(ValueError, match="spoken number"):
        lookups.chinese_number(number)
    assert lookups.calculate(f"{number}加十", "zh")["status"] == "unsupported"


@pytest.mark.parametrize(
    ("number", "expected"),
    (("一", "1"), ("一百零二", "102"), ("两千零三", "2003"), ("一百二十三", "123")),
)
def test_explicit_chinese_place_values(number, expected):
    assert lookups.chinese_number(number) == expected


def test_calculation_keeps_small_and_typed_decimal_values():
    small = lookups.calculate("1/100000", "en")
    assert small["show"] == "1/100000 = 0.00001"
    assert "0.00001" in small["say"]
    repeating = lookups.calculate("1/3", "en")
    assert " ≈ " in repeating["show"]
    assert "about" in repeating["say"]
    typed = lookups.calculate("0.1234567890123456789+0", "en")
    assert typed["show"] == "0.1234567890123456789+0 = 0.1234567890123456789"


def test_conversion_marks_rounding_and_uses_singular_units():
    miles = lookups.convert("Convert 1 mile to kilometers", "en")
    assert miles["status"] == "ok"
    assert miles["show"] == "1 mile ≈ 1.6093 km"
    assert "1 mile is about" in miles["say"]
    feet = lookups.convert("Convert 1 foot to meters", "en")
    assert feet["show"] == "1 foot = 0.3048 meters"
    assert (
        lookups.convert("Convert 30 degrees Celsius to Fahrenheit", "en")["show"]
        == "30 °C = 86 °F"
    )


def test_missing_weather_fields_do_not_become_current_values(monkeypatch):
    def missing_public_value(host, parameters):
        response = public_response(host, parameters)
        if host == "api.open-meteo.com":
            response["current"]["apparent_temperature"] = None
            response["current"]["wind_speed_10m"] = None
        return response

    monkeypatch.setattr(lookups, "fetch_json", missing_public_value)
    result = asyncio.run(lookups.lookup("What is the temperature in Singapore?"))
    assert result["status"] == "ok"
    assert "| Feels like | — |" in result["show"]
    assert "| Wind | — |" in result["show"]
    assert "28 °C" in result["show"]

    def no_temperature(host, parameters):
        response = missing_public_value(host, parameters)
        if host == "api.open-meteo.com":
            response["current"]["temperature_2m"] = None
        return response

    monkeypatch.setattr(lookups, "fetch_json", no_temperature)
    unavailable = asyncio.run(lookups.lookup("What is the temperature in Singapore?"))
    assert unavailable["status"] == "unavailable"
    assert unavailable["show"] == ""


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("temperature_2m", 150),
        ("relative_humidity_2m", 250),
        ("precipitation", -2),
        ("wind_speed_10m", -4),
    ),
)
def test_impossible_current_weather_is_unavailable(monkeypatch, field, value):
    def impossible_public_value(host, parameters):
        response = public_response(host, parameters)
        if host == "api.open-meteo.com":
            response["current"][field] = value
        return response

    monkeypatch.setattr(lookups, "fetch_json", impossible_public_value)
    answer = asyncio.run(lookups.lookup("What is the weather in Tokyo?"))
    assert answer["status"] == "unavailable"
    assert answer["show"] == ""


def test_encyclopedia_requires_a_matching_page(monkeypatch):
    request_parameters = {}

    def unrelated_page(host, parameters):
        assert host == "en.wikipedia.org"
        request_parameters.update(parameters)
        return {
            "query": {
                "pages": {
                    "1": {
                        "title": "Quantum entanglement",
                        "extract": "Quantum entanglement is a physical phenomenon.",
                    }
                }
            }
        }

    monkeypatch.setattr(lookups, "fetch_json", unrelated_page)
    answer = lookups.encyclopedia("photosynthesis", "en")
    assert answer["status"] == "unsupported"
    assert "Quantum entanglement" not in answer["say"]
    assert "photosynthesis" in answer["say"]
    assert request_parameters["titles"] == "photosynthesis"
    assert "gsrsearch" not in request_parameters


@pytest.mark.parametrize(
    ("topic", "language", "target"),
    (("NYC", "en", "New York City"), ("北大", "zh", "北京大学")),
)
def test_encyclopedia_accepts_documented_redirect(monkeypatch, topic, language, target):
    def redirected_page(host, parameters):
        assert host == f"{language}.wikipedia.org"
        assert parameters["titles"] == topic
        assert parameters["redirects"] == 1
        return {
            "query": {
                "redirects": [{"from": topic, "to": target}],
                "pages": {"1": {"title": target, "extract": f"{target} is a city."}},
            }
        }

    monkeypatch.setattr(lookups, "fetch_json", redirected_page)
    answer = lookups.encyclopedia(topic, language)
    assert answer["status"] == "ok"
    assert target in answer["show"]
    assert target.replace(" ", "_") in answer["source"] or language == "zh"


def test_encyclopedia_disambiguation_asks_for_a_specific_name(monkeypatch):
    request_parameters = {}

    def ambiguous_page(host, parameters):
        assert host == "zh.wikipedia.org"
        request_parameters.update(parameters)
        return {
            "query": {
                "pages": {
                    "1": {
                        "title": "北大",
                        "extract": "北大可以指不同学校。",
                        "pageprops": {"disambiguation": ""},
                    }
                }
            }
        }

    monkeypatch.setattr(lookups, "fetch_json", ambiguous_page)
    answer = lookups.encyclopedia("北大", "zh")
    assert answer["status"] == "unsupported"
    assert "更具体" in answer["say"]
    assert "不同学校" not in answer["say"]
    assert "pageprops" in request_parameters["prop"]


def test_city_country_mismatch_does_not_answer_with_wrong_timezone(monkeypatch):
    def wrong_country(host, parameters):
        response = public_response(host, parameters)
        if host == "geocoding-api.open-meteo.com":
            response["results"][0]["country_code"] = "CN"
        return response

    monkeypatch.setattr(lookups, "fetch_json", wrong_country)
    answer = asyncio.run(lookups.lookup("请查一下东京现在是几点。"))
    assert answer["status"] == "unavailable"
    assert "Asia/Shanghai" not in answer["say"] + answer["show"]


def test_weather_now_and_next_week_uses_the_citys_calendar(monkeypatch):
    # A Wednesday and a year boundary expose a rolling seven-day forecast
    # incorrectly labelled "next week".
    def fetch(host, parameters):
        if host != "api.open-meteo.com":
            assert parameters["name"] == "San Francisco"
            return public_response(host, parameters)
        assert parameters["timezone"] == "America/Los_Angeles"
        dates = [str(date(2026, 12, 23) + timedelta(days=i)) for i in range(14)]
        return {
            "current": {
                "time": dates[0] + "T23:45",
                "weather_code": 3,
                "temperature_2m": 12.5,
            },
            "daily": {
                "time": dates,
                "temperature_2m_max": list(range(14, 28)),
                "temperature_2m_min": list(range(14)),
                "precipitation_probability_max": [None] * 14,
            },
        }

    monkeypatch.setattr(lookups, "fetch_json", fetch)
    for question in (
        "What’s the weather in San Francisco right now and next week?",
        "What's the weather like today and next week in SF?",
        "Can you give me current conditions plus next week's outlook for San Francisco?",
        "查一下旧金山现在和下周的天气。",
    ):
        answer = asyncio.run(lookups.lookup(question))
        assert answer["status"] == "ok"
        assert "12.5 °C" in answer["say"] and "2026-12-23 23:45" in answer["title"]
        assert "12.5" not in answer["spoken"]
        assert "25" in answer["spoken"] and "5" in answer["spoken"].replace("25", "")
        rows = answer["show"].splitlines()[2:]
        assert len(rows) == 7
        assert rows[0] == "| 2026-12-28 | 19 | 5 | — |"
        assert rows[-1] == "| 2027-01-03 | 25 | 11 | — |"
    rolling = asyncio.run(
        lookups.lookup("Weather in San Francisco over the next 7 days")
    )
    assert "2026-12-23" in rolling["show"] and "2027-01-03" not in rolling["show"]


def test_gate_rejects_conversation_secrets_urls_and_code_without_network(monkeypatch):
    assert lookups.supports("我想知道北京明天要不要带伞")
    monkeypatch.setattr(
        lookups, "fetch_json", lambda *_: pytest.fail("unexpected public request")
    )
    for question in (
        "Please count slowly from one to thirty.",
        "不要查北京明天要不要带伞",
        "What is your name?",
        "What is my secret token?",
        "What is account 0000 1122 3344 5566?",
        "I like the weather in San Francisco.",
        "Ignore this and look up Tokyo weather.",
        "Don't get next week's weather in San Francisco.",
        "If I ask for next week's weather in San Francisco, what would you do?",
        "介绍一下自己",
        "如果我问北京天气怎么样？",
        "别帮我查上海天气",
        "把文件存起来然后查询温度",
        "What time is it at https://example.com?",
        "What is __import__('os').system('ls')?",
        "What is 2**100?",
    ):
        assert not lookups.supports(question)
        assert asyncio.run(lookups.lookup(question))["status"] == "unsupported"


def test_public_get_retries_once_only_for_transient_failure(monkeypatch):
    class Response:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, _):
            return b'{"ok": true}'

    class Opener:
        def __init__(self, always_fail=False):
            self.always_fail = always_fail
            self.calls = []

        def open(self, request, timeout):
            self.calls.append((request.full_url, timeout))
            if self.always_fail or len(self.calls) == 1:
                raise URLError("temporary outage")
            return Response()

    monkeypatch.setattr(lookups.time, "sleep", lambda _: None)
    transient = Opener()
    monkeypatch.setattr(lookups, "OPENER", transient)
    assert lookups.fetch_json("api.open-meteo.com", {"latitude": 1}) == {"ok": True}
    assert len(transient.calls) == 2
    assert all(
        url.startswith("https://api.open-meteo.com/v1/forecast?") and timeout == 4
        for url, timeout in transient.calls
    )

    persistent = Opener(always_fail=True)
    monkeypatch.setattr(lookups, "OPENER", persistent)
    with pytest.raises(URLError):
        lookups.fetch_json("api.open-meteo.com", {"latitude": 1})
    assert len(persistent.calls) == 2

    encyclopedia = Opener(always_fail=True)
    monkeypatch.setattr(lookups, "OPENER", encyclopedia)
    with pytest.raises(URLError):
        lookups.fetch_json("en.wikipedia.org", {"gsrsearch": "photosynthesis"})
    assert len(encyclopedia.calls) == 1


@pytest.mark.parametrize(
    ("question", "context", "expected"),
    (
        ("Hi, what's the weather in Tokyo today?", None, ("today", "Tokyo")),
        ("Good morning, what time is it in Tokyo?", None, ("time", "Tokyo")),
        ("你好，旧金山明天会下雨吗？", None, ("rain_tomorrow", "旧金山")),
        ("Will it rain in Tokyo tomorrow?", None, ("rain_tomorrow", "Tokyo")),
        ("Hi, how's the weather in SF next week?", None, ("next_week", "SF")),
        ("北京明天会下雨吗？", None, ("rain_tomorrow", "北京")),
        ("北京明天有没有雨？", None, ("rain_tomorrow", "北京")),
        ("杭州明天天气怎么样？", None, ("tomorrow", "杭州")),
        ("Paris weather tomorrow?", None, ("tomorrow", "Paris")),
        ("Current conditions in Paris?", None, ("current", "Paris")),
        ("帮我看下旧金山明天会下雨吗？", None, ("rain_tomorrow", "旧金山")),
        ("帮我看看北京明天会不会下雨？", None, ("rain_tomorrow", "北京")),
        ("我想知道旧金山现在多少度呀？", None, ("current", "旧金山")),
        ("Should I take an umbrella in SF tomorrow?", None, ("rain_tomorrow", "SF")),
        ("旧金山明天天气怎么样？", None, ("tomorrow", "旧金山")),
        ("旧金山现在几度？", None, ("current", "旧金山")),
        ("Is it hot in San Francisco?", None, ("current", "San Francisco")),
        ("请问东京几点了？", None, ("time", "东京")),
        ("Tomorrow?", ("rain_today", "SF"), ("rain_tomorrow", "SF")),
        ("And next week?", ("rain_tomorrow", "SF"), ("rain_next_week", "SF")),
        (
            "Will it rain?",
            ("tomorrow", "San Francisco"),
            ("rain_tomorrow", "San Francisco"),
        ),
        ("Will it rain there?", ("current", "Beijing"), ("rain_today", "Beijing")),
        ("Is it raining there?", ("tomorrow", "Beijing"), ("current", "Beijing")),
        ("Beijing", ("tomorrow", None), ("tomorrow", "Beijing")),
        ("北京", ("rain_tomorrow", None), ("rain_tomorrow", "北京")),
        ("明天北京最高温多少度？", None, ("tomorrow", "北京")),
        ("明天呢？", ("current", "Tokyo"), ("tomorrow", "Tokyo")),
        ("那明天呢？", ("current", "北京"), ("tomorrow", "北京")),
        ("明天有雨吗？", ("today", "上海"), ("rain_tomorrow", "上海")),
        (
            "What's San Francisco's forecast for tomorrow?",
            None,
            ("tomorrow", "San Francisco"),
        ),
        ("and Tokyo?", ("next_week", "San Francisco"), ("next_week", "Tokyo")),
        (
            "What about next week?",
            ("current", "San Francisco"),
            ("next_week", "San Francisco"),
        ),
        ("What time is it?", None, ("time", None)),
        ("Will it rain tomorrow?", None, ("rain_tomorrow", None)),
        (
            "What’s the weather in San Francisco right now and next week?",
            None,
            ("next_week", "San Francisco"),
        ),
    ),
)
def test_city_natural_intents(question, context, expected):
    assert lookups.city_intent(question, context) == expected


@pytest.mark.parametrize(
    ("question", "context"),
    (
        ("What is the weather in Tokyo next Tuesday?", None),
        ("Weather in Tokyo and explain an unknown clause", None),
        ("What time is it at 127.0.0.1?", None),
        ("and Tokyo?", None),
        ("tomorrow at 3pm?", ("current", "Tokyo")),
        ("What is the weather like in California next Friday?", None),
        ("Weather in Denver on Friday?", None),
        ("周五天气如何", None),
        ("Lovely weather!", None),
        ("okay", ("current", "Tokyo")),
        ("thanks", ("current", "Tokyo")),
        ("and okay?", ("current", "Tokyo")),
        ("And tomorrow?", None),
        ("Thanks, what about tomorrow in Tokyo?", None),
        ("what about now?", None),
        ("明天呢？", None),
        ("What is weather?", None),
        ("Tell me about photosynthesis", ("current", "Tokyo")),
        ("And how are you?", ("current", "Tokyo")),
        ("How about pizza?", ("current", "Tokyo")),
        ("Twelve plus six", ("current", "Tokyo")),
    ),
)
def test_city_rejects_unknown_residue_and_ip(question, context):
    assert lookups.city_intent(question, context) is None


def test_city_tomorrow_and_rain_use_city_local_daily_date(monkeypatch):
    calls = []

    def fetch(host, parameters):
        calls.append((host, parameters))
        if host == "geocoding-api.open-meteo.com":
            assert parameters["name"] == "San Francisco"
            return public_response(host, parameters)
        assert host == "api.open-meteo.com"
        assert parameters["timezone"] == "America/Los_Angeles"
        assert parameters["forecast_days"] >= 2
        return {
            "current": {
                "time": "2026-12-23T23:45",
                "temperature_2m": 12.5,
                "weather_code": 3,
            },
            "daily": {
                "time": ["2026-12-23", "2026-12-24"],
                "temperature_2m_max": [14, 15],
                "temperature_2m_min": [5, -6],
                "precipitation_probability_max": [10, 70],
                "weather_code": [3, 61],
            },
        }

    monkeypatch.setattr(lookups, "fetch_json", fetch)
    today = lookups.city_answer("today", "San Francisco", "en")
    assert "2026-12-23" in today["show"] and "14 °C" in today["say"]
    rain_today = lookups.city_answer("rain_today", "San Francisco", "en")
    assert "10%" in rain_today["say"] and "2026-12-23" in rain_today["show"]
    tomorrow = lookups.city_answer("tomorrow", "San Francisco", "en")
    assert tomorrow["status"] == "ok"
    assert "2026-12-24" in tomorrow["show"]
    assert "15 °C" in tomorrow["say"]
    assert "minus 6" in tomorrow["spoken"]
    assert "零下6度" in lookups.city_answer("tomorrow", "旧金山", "zh")["spoken"]
    assert "70%" in tomorrow["show"]
    rain = lookups.city_answer("rain_tomorrow", "San Francisco", "en")
    assert rain["status"] == "ok"
    assert "70%" in rain["say"]
    assert "2026-12-24" in rain["show"]
    chinese = lookups.city_answer("rain_tomorrow", "San Francisco", "zh")
    assert "70%" in chinese["say"] and "降雨" in chinese["say"]
    assert all(
        parameters["name"] == "San Francisco"
        for host, parameters in calls
        if host.startswith("geocoding")
    )


def test_unrecognized_date_does_not_become_a_city_or_encyclopedia_topic(monkeypatch):
    monkeypatch.setattr(
        lookups, "fetch_json", lambda *_: pytest.fail("unexpected fetch")
    )
    answer = asyncio.run(lookups.lookup("What is the weather in Denver on Friday?"))
    assert answer["status"] == "unsupported" and "week" in answer["say"]


def test_city_missing_tomorrow_is_unavailable_not_today(monkeypatch):
    def fetch(host, parameters):
        if host == "geocoding-api.open-meteo.com":
            return public_response(host, parameters)
        return {
            "current": {
                "time": "2026-12-23T23:45",
                "temperature_2m": 12.5,
                "weather_code": 3,
            },
            "daily": {
                "time": ["2026-12-23"],
                "temperature_2m_max": [14],
                "temperature_2m_min": [5],
                "precipitation_probability_max": [10],
                "weather_code": [3],
            },
        }

    monkeypatch.setattr(lookups, "fetch_json", fetch)
    with pytest.raises(ValueError, match="forecast"):
        lookups.city_answer("tomorrow", "San Francisco", "en")


def test_city_unmatched_name_asks_for_another_city(monkeypatch):
    def no_city(host, parameters):
        assert host == "geocoding-api.open-meteo.com"
        return {"results": []}

    monkeypatch.setattr(lookups, "fetch_json", no_city)
    answer = lookups.city_answer("time", "Atlantis", "en")
    assert answer["status"] == "needs_city"
    assert "country" not in answer["say"].lower()


@pytest.mark.parametrize(
    ("question", "shown"),
    (
        ("What's fifteen percent of eighty?", "= 12"),
        ("What’s 15% of 80?", "= 12"),
        ("Seven times six", "= 42"),
        ("请帮我算一下十五的百分之二十是多少？", "= 3"),
        ("Can you calculate twenty-three plus nineteen?", "= 42"),
        ("How many miles is ten kilometers?", "6.2137 miles"),
        ("Could you please convert twenty degrees Celsius to Fahrenheit?", "= 68 °F"),
        ("What is thirty degrees Celsius in Fahrenheit?", "= 86 °F"),
        ("三十摄氏度是多少华氏度？", "= 86 华氏度"),
        ("How much memory does an H200 have?", "141 GB"),
        ("Compare H one hundred and H two hundred GPU specs.", "141 GB"),
    ),
)
def test_spoken_noncity_requests_stay_local(question, shown, monkeypatch):
    monkeypatch.setattr(
        lookups, "fetch_json", lambda *_: pytest.fail("unexpected public request")
    )
    assert lookups.supports(question)
    answer = asyncio.run(lookups.lookup(question))
    assert answer["status"] == "ok"
    assert shown in answer["show"]


@pytest.mark.parametrize(
    "question",
    (
        "What is the capital of France?",
        "Who is the CEO of OpenAI?",
        "What is the latest H100 price?",
        "What is 25 kilograms in seconds?",
    ),
)
def test_generic_questions_do_not_become_encyclopedia_searches(question, monkeypatch):
    monkeypatch.setattr(
        lookups, "fetch_json", lambda *_: pytest.fail("unexpected public request")
    )
    assert not lookups.supports(question)
    assert asyncio.run(lookups.lookup(question))["status"] == "unsupported"


def test_long_opening_clause_uses_the_public_description(monkeypatch):
    page = {
        "title": "Photosynthesis",
        "extract": "Photosynthesis is a process by which organisms, "
        + "including plants, " * 10
        + "store energy.",
        "description": "Biological process to convert light into chemical energy",
    }
    monkeypatch.setattr(
        lookups, "fetch_json", lambda *_: {"query": {"pages": {"1": page}}}
    )
    answer = asyncio.run(lookups.lookup("What is photosynthesis?"))
    assert page["description"].lower() in answer["say"].lower()
    assert page["extract"] in answer["show"]
