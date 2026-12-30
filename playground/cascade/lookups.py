# SPDX-License-Identifier: Apache-2.0
"""Small, explicit read-only lookups for the opt-in cascade demo."""

from __future__ import annotations

import ast
import asyncio
import json
import math
import operator
import re
import time
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from urllib import error, parse, request
from zoneinfo import ZoneInfo

# Only these fixed public endpoints can be requested. URL text from the user is rejected.
PATHS = {
    "geocoding-api.open-meteo.com": "/v1/search",
    "api.open-meteo.com": "/v1/forecast",
    "en.wikipedia.org": "/w/api.php",
    "zh.wikipedia.org": "/w/api.php",
}
ALIASES = {}
for name, country, spellings in (
    ("Tokyo", "JP", "东京 東京 tokyo"),
    ("San Francisco", "US", "旧金山|san francisco|sf"),
    ("Seattle", "US", "西雅图 seattle"),
    ("Singapore", "SG", "新加坡 singapore"),
    ("Los Angeles", "US", "洛杉矶|los angeles"),
    ("Beijing", "CN", "北京 beijing"),
    ("New York", "US", "纽约|new york"),
    ("London", "GB", "伦敦 london"),
    ("Paris", "FR", "巴黎 paris"),
    ("Shanghai", "CN", "上海 shanghai"),
    ("Hangzhou", "CN", "杭州 hangzhou"),
):
    for spelling in spellings.split("|") if "|" in spellings else spellings.split():
        ALIASES[spelling] = (name, country)
CONDITIONS = {}
for codes, zh, en in (
    ("0", "晴", "clear"),
    ("1 2", "晴间多云", "partly cloudy"),
    ("3", "阴天", "overcast"),
    ("45 48", "雾", "foggy"),
    ("51 53 55", "毛毛雨", "drizzle"),
    ("61 63 65", "雨", "rain"),
    ("71 73 75", "雪", "snow"),
    ("80 81 82", "阵雨", "showers"),
    ("95 96 99", "雷雨", "thunderstorms"),
):
    CONDITIONS.update({int(code): (zh, en) for code in codes.split()})
UNITS = {
    "km": ("公里", "km", "km kilometer kilometers 公里"),
    "mi": ("英里", "miles", "mi mile miles 英里"),
    "m": ("米", "meters", "m meter meters 米"),
    "ft": ("英尺", "feet", "ft foot feet 英尺"),
    "kg": ("千克", "kg", "kg kilogram kilograms 千克"),
    "lb": ("磅", "pounds", "lb lbs pound pounds 磅"),
    "c": ("摄氏度", "°C", "c °c celsius 摄氏度"),
    "f": ("华氏度", "°F", "f °f fahrenheit 华氏度"),
}
UNIT_NAMES = {
    alias: unit for unit, (_, _, words) in UNITS.items() for alias in words.split()
}
FACTORS = {
    ("km", "mi"): "0.6213711922",
    ("mi", "km"): "1.609344",
    ("m", "ft"): "3.280839895",
    ("ft", "m"): "0.3048",
    ("kg", "lb"): "2.204622622",
    ("lb", "kg"): "0.45359237",
}
HARDWARE = {"H100": (80, "3.35"), "H200": (141, "4.8")}


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(
        self, request_object, file_pointer, code, message, headers, url
    ):
        return None


OPENER = request.build_opener(request.ProxyHandler({}), NoRedirect())


def tr(language, zh, en):
    return zh if language == "zh" else en


def result(language, title, say, show="", source="", status="ok"):
    return {
        "status": status,
        "title": tr(language, *title),
        "say": tr(language, *say),
        "show": show,
        "source": source,
    }


def refusal(language):
    return result(
        language,
        ("需要更明确的问题", "Please ask a specific question"),
        (
            "我没查到结果。可以换个说法，告诉我具体要查什么吗？",
            "I couldn't look that up. Could you be more specific?",
        ),
        status="unsupported",
    )


def fetch_json(host, parameters):
    """Fetch a fixed endpoint with one bounded retry for transient weather failures."""
    url = f"https://{host}{PATHS[host]}?{parse.urlencode(parameters)}"
    public_request = request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "SGLangOmniPublicLookup/1.0",
        },
    )
    attempts = 2 if host.endswith("open-meteo.com") else 1
    for attempt in range(attempts):
        try:
            with OPENER.open(public_request, timeout=4) as response:
                if (
                    response.status != 200
                    or "json" not in response.headers.get("Content-Type", "").lower()
                ):
                    raise ValueError("unexpected public API response")
                body = response.read(256_001)
            break
        except error.HTTPError as failure:
            if attempt + 1 == attempts or not (
                failure.code == 429 or 500 <= failure.code < 600
            ):
                raise
        except (error.URLError, TimeoutError, OSError):
            if attempt + 1 == attempts:
                raise
        time.sleep(0.25)
    if len(body) > 256_000:
        raise ValueError("public API response too large")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("public API response is not an object")
    return value


CITY_KINDS = frozenset(
    "time current today tomorrow rain_today rain_tomorrow rain_next_week weekly next_week seven_days".split()
)
CITY_EN_WORDS = frozenset(
    "what how is are it there the a an i you me can could please tell give show "
    "display check look up do will should need bring take carry in for at of like weather "
    "temperature temperatures time now today tomorrow current currently conditions "
    "forecast outlook rain raining umbrella precipitation probability chance high highs "
    "low lows weekly over next calendar seven days right about does to be going and "
    "plus week looking warm hot cold outside local".split()
)
CITY_WORD_STOP = CITY_EN_WORDS | set(
    "secret password key file no yes not on by this last when okay thanks sure".split()
)
OTHER_DATE = re.compile(
    r"(?i)\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|"
    r"tonight|yesterday|month|year|later|morning|afternoon|evening)\b|"
    r"(?:周|星期)[一二三四五六日天末]|昨天|后天|前天|今晚|早上|晚上|下午|上午"
)
CITY_ZH_PHRASES = (
    "请帮我查一下 请告诉我 请查一下 查一下 查查 查询 告诉我 请问 帮我 看一下 看下 "
    "放在屏幕上 显示在屏幕上 显示出来 给我看看 最高降雨概率 降雨概率 天气预报 最高温 "
    "最低温 有没有雨 会有雨 有雨 未来七天 未来7天 下星期 会不会 怎么样 怎样 多少度 几度 "
    "带伞 带雨伞 下雨 咋样 一周 七天 7天 现在 当前 今天 明天 下周 气温 温度 天气 时间 几点了 "
    "几点 降雨 预报 需要 以及 还有 请把 如何 那么 把 要 会 吗 么 呢 的 是 和 在"
).split()
CITY_ZH_WORDS = re.compile("|".join(sorted(CITY_ZH_PHRASES, key=len, reverse=True)))
KNOWN_CITY = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(s) for s in ALIASES) + r")(?![a-z])",
    re.IGNORECASE,
)
WEATHER = re.compile(
    r"(?i)\b(?:weather|temperatures?|conditions|forecast|outlook|highs|lows|"
    r"(?:how|is it) (?:warm|hot|cold))\b|天气|气温|温度|多少度|几度|最高温|最低温|预报"
)
RAIN = re.compile(
    r"(?i)\b(?:rain|raining|umbrella|precipitation)\b|下雨|带雨?伞|降雨|有雨"
)


def city_name(raw: str) -> str | None:
    if not 2 <= len(raw) <= 48 or OTHER_DATE.search(raw) or _private_or_quoted(raw):
        return None
    if re.fullmatch(r"[A-Za-z]+(?:[ .'-][A-Za-z]+){0,3}", raw):
        words = re.findall(r"[A-Za-z]+", raw.casefold())
        return raw if CITY_WORD_STOP.isdisjoint(words) else None
    if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", raw) and not (
        re.search(r"[我你他她别把请帮问查不想要]|未来|天气|时间", raw)
        or CITY_ZH_WORDS.match(raw)
    ):
        return raw
    return None


def split_city(question):
    """Recognize known places anywhere. Other names need a location phrase."""
    match = KNOWN_CITY.search(question)
    if match:
        rest = (
            question[: match.start()] + " " + question[match.end() :].removeprefix("'s")
        )
        return match.group(), rest
    if (
        WEATHER.search(question)
        or RAIN.search(question)
        or re.search(r"(?i)\btime\b|时间|几点", question)
    ):
        for match in re.finditer(r"(?i)\b(?:in|for)\s+", question):
            start = end = match.end()
            for word in re.finditer(r"[A-Za-z]+(?:['-][A-Za-z]+)*", question[start:]):
                if word.group().casefold() in CITY_WORD_STOP:
                    break
                end = start + word.end()
            if name := city_name(question[start:end]):
                return name, question[:start] + question[end:]
        pattern = (
            r"^(?:(?:今天|明天|现在|下周|下星期)?在?)"
            r"([\u4e00-\u9fff]{2,4}?)(?=今天|明天|现在|下周|下星期|天气|"
            r"气温|温度|时间|几点|会|要)"
        )
        if (match := re.search(pattern, question)) and (name := city_name(match[1])):
            return name, question[: match.start(1)] + question[match.end(1) :]
    return None, question


def city_intent(text, context=None):
    """Match an explicit request or update just the city or period on a follow-up."""
    prior_kind, prior_city = context or (None, None)
    question = re.sub(
        r"(?i)^(?:(?:hi|hello|hey|thanks|thank you|good morning|good afternoon|good evening)[,! ]+|"
        r"(?:你好|您好|早上好|下午好|晚上好|谢谢)[，,!！ ]*)",
        "",
        text.replace("’", "'").strip(),
    )
    question = re.sub(
        r"^(?:请问|请?帮我|给我|请?告诉我|我想知道|我想|我要|查一下|查查|看一下|看下|看看|查询|那)+",
        "",
        question,
    )
    question = re.sub(r"[呀啊吧][?？。!！]*$", "", question)
    if OTHER_DATE.search(question) or re.search(r"[\r\n@:/\\<>]", question):
        return None
    if re.match(r"(?i)(?:i|it is|you|the weather is)\b", question):
        return None
    if re.fullmatch(r"(?i)what is (?:weather|temperature|rain|time)[?.]?", question):
        return None
    city, words = split_city(question)
    words = (
        words.casefold()
        .replace("what's", "what is")
        .replace("how's", "how is")
        .replace("week's", "week")
        .replace("next-week", "next week")
    )
    words = re.sub(r"\b(?:7|seven)[ -]days?\b", "seven days", words)
    # Never ignore an unmatched clause, another location, or an unsupported date.
    rest = re.sub(r"[,.?!，。？！、]", " ", CITY_ZH_WORDS.sub(" ", words))
    if not CITY_EN_WORDS.issuperset(rest.split()):
        return None
    weather = WEATHER.search(words)
    rain = RAIN.search(words)
    next_week = re.search(r"\bnext(?: calendar)? week\b|下周|下星期", words)
    weekly = re.search(r"\b(?:seven days|weekly)\b|一周|七天|7天", words)
    today = re.search(r"\btoday\b|今天", words)
    tomorrow = re.search(r"\btomorrow\b|明天", words)
    now = re.search(r"\b(?:now|current|currently|is it raining)\b|现在|当前", words)
    if re.search(r"几点|时间|\btime\b", words):
        if weather or rain or next_week or weekly or tomorrow:
            return None
        if not city and not re.search(
            r"几点|时间|what.*\btime\b|\btime (?:there|now)", words
        ):
            return None
        return "time", city or prior_city
    if not (weather or rain or next_week or weekly or tomorrow or today or now):
        if (
            city
            and prior_kind
            and re.fullmatch(r"(?:and|(?:how|what) about|in)?", rest.strip())
        ):
            return prior_kind, city
        return None
    if not (weather or rain or (prior_kind and prior_kind != "time")):
        return None
    if (tomorrow and (today or next_week or weekly)) or (next_week and weekly):
        return None
    ask_rain = rain or (
        not weather
        and prior_kind in ("rain_today", "rain_tomorrow", "rain_next_week", "weekly")
    )
    if next_week:
        kind = "rain_next_week" if ask_rain else "next_week"
    elif weekly:
        kind = "weekly" if ask_rain else "seven_days"
    elif now and not (today or tomorrow):
        kind = "current"
    elif today or tomorrow or rain:
        if rain and not (today or tomorrow or city):
            if prior_kind in ("next_week", "rain_next_week"):
                return "rain_next_week", prior_city
            tomorrow = prior_kind in ("tomorrow", "rain_tomorrow")
        day = "tomorrow" if tomorrow else "today"
        kind = "rain_" + day if ask_rain else day
    else:
        kind = "current"
    return kind, city or prior_city


def place(city, language):
    query, country_code = ALIASES.get(city.casefold(), (city, None))
    parameters = {"name": query, "count": 3, "language": language, "format": "json"}
    if country_code:
        parameters["countryCode"] = country_code
    rows = fetch_json("geocoding-api.open-meteo.com", parameters).get("results") or []
    if not rows:
        return None
    first = rows[0]
    if country_code and first.get("country_code") != country_code:
        raise ValueError("geocoder returned a different country")
    if not country_code and any(
        row.get("name") == first.get("name")
        and row.get("country_code") != first.get("country_code")
        for row in rows[1:]
    ):
        return None
    latitude, longitude = float(first["latitude"]), float(first["longitude"])
    timezone = str(first["timezone"])
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("invalid public coordinate")
    if not re.fullmatch(r"[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+){0,3}", timezone):
        raise ValueError("invalid public timezone")
    name = re.sub(r"[\r\n|<>]", " ", str(first.get("name", city))[:48])
    country = re.sub(r"[\r\n|<>]", " ", str(first.get("country", ""))[:40])
    if country and name.casefold() != country.casefold():
        name += tr(language, f"，{country}", f", {country}")
    return name, latitude, longitude, timezone


def weather_value(current, field, unit):
    value = current.get(field)
    if value is None:
        return "—"
    number = float(value)
    lower, upper = {
        "temperature_2m": (-100, 100),
        "apparent_temperature": (-100, 100),
        "relative_humidity_2m": (0, 100),
        "precipitation": (0, 1000),
        "wind_speed_10m": (0, 1000),
    }[field]
    if not math.isfinite(number) or not lower <= number <= upper:
        raise ValueError("invalid public weather value")
    return f"{number:g} {unit}"


def forecast_rows(daily, start, language):
    dates = daily["time"]
    highs, lows = daily["temperature_2m_max"], daily["temperature_2m_min"]
    rain = daily.get("precipitation_probability_max") or [None] * len(dates)
    if not len(dates) == len(highs) == len(lows) == len(rain):
        raise ValueError("forecast fields do not share a calendar")
    rows = [
        tr(
            language,
            "| 日期 | 最高 °C | 最低 °C | 降雨 |",
            "| Date | High °C | Low °C | Rain |",
        ),
        "|---|---:|---:|---:|",
    ]
    offset = dates.index(start.isoformat())
    week_highs, week_lows = [], []
    for day in range(7):
        stamp = (start + timedelta(days=day)).isoformat()
        i = offset + day
        if i >= len(dates) or dates[i] != stamp:
            raise ValueError("incomplete forecast")
        high, low = float(highs[i]), float(lows[i])
        if not -100 <= low <= high <= 100:
            raise ValueError("invalid forecast temperatures")
        chance = rain[i]
        if chance is not None and not 0 <= chance <= 100:
            raise ValueError("invalid rain probability")
        chance_text = "—" if chance is None else f"{chance:g}%"
        week_highs.append(high)
        week_lows.append(low)
        rows.append(f"| {stamp} | {high:g} | {low:g} | {chance_text} |")
    return "\n".join(rows), week_highs, week_lows, rain[offset : offset + 7]


def spoken_degrees(value, language):
    n = round(value)
    if n < 0:
        return tr(language, f"零下{abs(n)}", f"minus {abs(n)}")
    return str(n)


def sky_description(condition):
    return {
        "clear": "clear skies",
        "overcast": "overcast skies",
        "partly cloudy": "partly cloudy skies",
        "foggy": "fog",
        "condition unavailable": "",
    }.get(condition, condition)


def city_answer(kind, city, language):
    if kind not in CITY_KINDS:
        raise ValueError("unsupported city intent")
    if city is None:
        return result(
            language,
            ("请说出城市", "Which city?"),
            ("请告诉我你想查哪个城市。", "Which city should I check?"),
            status="needs_city",
        )
    if not isinstance(city, str) or city_name(city) is None:
        raise ValueError("invalid city name")
    located = place(city, language)
    if located is None:
        return result(
            language,
            ("请确认城市", "Which city?"),
            (
                "找不到唯一的城市。能换个城市名吗？",
                "Which city did you mean? I could not match that name.",
            ),
            status="needs_city",
        )
    name, latitude, longitude, timezone = located
    city_label = name.split("，" if language == "zh" else ",")[0]
    if kind == "time":
        now = datetime.now(ZoneInfo(timezone))
        stamp, clock = now.strftime("%Y-%m-%d %H:%M"), now.strftime("%H:%M")
        show = tr(
            language,
            f"{name}当地时间：{stamp}（{timezone}）",
            f"Local time in {name}: {stamp} ({timezone})",
        )
        answer = result(
            language,
            (f"{name}当地时间", f"Local time in {name}"),
            (f"{name}现在是{clock}。", f"It is {clock} in {name}."),
            show,
            "https://open-meteo.com/en/docs/geocoding-api",
        )
        answer["spoken"] = tr(
            language,
            f"{city_label}现在是{now.hour}点{now.minute}分。",
            f"It's {now.strftime('%I:%M %p').lstrip('0')} in {city_label}.",
        )
        return answer
    parameters = {"latitude": latitude, "longitude": longitude, "timezone": timezone}
    if kind == "weekly":
        parameters.update(daily="precipitation_probability_max", forecast_days=7)
        daily = fetch_json("api.open-meteo.com", parameters)["daily"]
        dates, chances = daily["time"], daily["precipitation_probability_max"]
        if len(dates) != 7 or len(chances) != 7:
            raise ValueError("weekly forecast must have seven days")
        rows = [
            tr(
                language,
                "| 日期 | 最高降雨概率 |",
                "| Date | Highest rain probability |",
            ),
            "|---|---:|",
        ]
        for stamp, chance in zip(dates, chances, strict=True):
            value = float(chance)
            if (
                not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(stamp))
                or not 0 <= value <= 100
            ):
                raise ValueError("invalid public forecast")
            rows.append(f"| {stamp} | {value:g}% |")
        today = float(chances[0])
        advice = tr(
            language,
            "带伞更稳妥" if today >= 40 else "降雨可能性较低，按行程决定是否带伞",
            (
                "bringing an umbrella is sensible"
                if today >= 40
                else "an umbrella may not be needed"
            ),
        )
        return result(
            language,
            (f"{name}一周降雨预报", f"Seven-day rain forecast for {name}"),
            (
                f"{name}今天最高降雨概率{today:g}%，{advice}。",
                f"The chance of rain in {city_label} today peaks at {today:g}%, so {advice}.",
            ),
            "\n".join(rows),
            "https://open-meteo.com/en/docs",
        )
    if kind in ("today", "tomorrow", "rain_today", "rain_tomorrow"):
        parameters.update(
            current="temperature_2m,weather_code",
            daily="weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max",
            forecast_days=2,
        )
        data = fetch_json("api.open-meteo.com", parameters)
        observed = str(data["current"]["time"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?", observed):
            raise ValueError("invalid public observation time")
        local_day = date.fromisoformat(observed[:10])
        target_day = local_day + timedelta(days=kind.endswith("tomorrow"))
        daily = data["daily"]
        dates = daily["time"]
        if dates.count(target_day.isoformat()) != 1:
            raise ValueError("missing city-local forecast date")
        index = dates.index(target_day.isoformat())
        high = float(daily["temperature_2m_max"][index])
        low = float(daily["temperature_2m_min"][index])
        if (
            not math.isfinite(high)
            or not math.isfinite(low)
            or not -100 <= low <= high <= 100
        ):
            raise ValueError("invalid public forecast temperature")
        probability = daily["precipitation_probability_max"][index]
        if probability is not None:
            probability = float(probability)
            if not math.isfinite(probability) or not 0 <= probability <= 100:
                raise ValueError("invalid public rain probability")
        weather_code = daily["weather_code"][index]
        condition_pair = (
            CONDITIONS.get(
                int(weather_code), ("天气状况待确认", "condition unavailable")
            )
            if weather_code is not None
            else ("天气状况待确认", "condition unavailable")
        )
        condition = tr(language, *condition_pair)
        if kind.startswith("rain_") and probability is None:
            raise ValueError("missing public rain probability")
        chance = "—" if probability is None else f"{probability:g}%"
        day_label = tr(
            language,
            "明天" if kind.endswith("tomorrow") else "今天",
            "Tomorrow" if kind.endswith("tomorrow") else "Today",
        )
        if kind.startswith("rain_"):
            zh_advice, en_advice = (
                ("建议带伞", "I'd take an umbrella")
                if probability >= 40
                else ("一般不用带伞", "You probably won't need an umbrella")
            )
            say = (
                f"{city_label}{day_label}降雨概率最高是{chance}，{zh_advice}。",
                f"{en_advice} in {city_label} {day_label.lower()}. "
                f"The chance of rain peaks at {chance}.",
            )
            spoken = tr(language, *say)
        else:
            say = (
                f"{city_label}{day_label}{condition}，最高 {high:g} °C，最低 {low:g} °C。",
                f"{day_label} in {city_label}: {condition}, high {high:g} °C, low {low:g} °C.",
            )
            spoken_low = spoken_degrees(low, language)
            spoken_high = spoken_degrees(high, language)
            sky = sky_description(condition)
            outlook = f"{sky} and " if sky else ""
            spoken = tr(
                language,
                f"{city_label}{day_label}{condition}，最低{spoken_low}度，最高{spoken_high}度。",
                f"{day_label} in {city_label}, expect {outlook}a high of "
                f"{spoken_high} and a low of {spoken_low} degrees Celsius.",
            )
        rows = [
            tr(
                language,
                "| 日期 | 天气 | 最高 °C | 最低 °C | 降雨概率 |",
                "| Date | Condition | High °C | Low °C | Rain probability |",
            ),
            "|---|---|---:|---:|---:|",
            f"| {target_day.isoformat()} | {condition} | {high:g} | {low:g} | {chance} |",
        ]
        answer = result(
            language,
            (f"{name}{day_label}天气", f"{day_label} in {name}"),
            say,
            "\n".join(rows),
            "https://open-meteo.com/en/docs",
        )
        answer["spoken"] = spoken
        return answer
    parameters.update(
        current="temperature_2m,apparent_temperature,relative_humidity_2m,"
        "precipitation,weather_code,wind_speed_10m",
        forecast_days=1,
    )
    calendar_week = kind in ("next_week", "rain_next_week")
    outlook = calendar_week or kind == "seven_days"
    if outlook:
        parameters.update(
            daily="temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            forecast_days=14 if calendar_week else 7,
        )
    data = fetch_json("api.open-meteo.com", parameters)
    current = data["current"]
    temperature = weather_value(current, "temperature_2m", "°C")
    if temperature == "—":
        raise ValueError("missing public temperature")
    observed = str(current["time"])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?", observed):
        raise ValueError("invalid public observation time")
    code = int(current["weather_code"])
    condition = tr(
        language, *CONDITIONS.get(code, ("天气状况待确认", "condition unavailable"))
    )
    sky = sky_description(condition)
    sky_text = f", with {sky}" if sky else ""
    if outlook:
        start = date.fromisoformat(observed[:10])
        if calendar_week:
            start += timedelta(days=7 - start.weekday())
        table, week_highs, week_lows, chances = forecast_rows(
            data["daily"], start, language
        )
        if kind == "rain_next_week":
            if None in chances:
                say = (
                    f"{city_label}下周有些天还没有降雨预报。",
                    f"The rain forecast for {city_label} next week is incomplete.",
                )
            else:
                peak = max(chances)
                day = chances.index(peak)
                weekday = (
                    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()[
                        day
                    ]
                )
                say = (
                    f"{city_label}下周降雨概率最高是{peak:g}%，出现在周{'一二三四五六日'[day]}。",
                    f"In {city_label} next week, the chance of rain peaks at {peak:g}% on {weekday}.",
                )
            return result(
                language,
                (f"{name}下周", f"Next week in {name}"),
                say,
                table,
                "https://open-meteo.com/en/docs",
            )
        highs = f"{min(week_highs):g}–{max(week_highs):g} °C"
        lows = f"{min(week_lows):g}–{max(week_lows):g} °C"
        label = (
            tr(language, "下周", "next week")
            if kind == "next_week"
            else tr(language, "未来七天", "the next seven days")
        )
        title = f"{name} · {observed.replace('T', ' ')}"
        answer = result(
            language,
            (title, title),
            (
                f"{name}现在{condition}，{temperature}。{label}预计最高温 {highs}，最低温 {lows}。",
                f"It is {condition}, {temperature} in {name}. Forecast for {label}: highs {highs}, lows {lows}.",
            ),
            table,
            "https://open-meteo.com/en/docs",
        )
        now = spoken_degrees(float(current["temperature_2m"]), language)
        high = spoken_degrees(max(week_highs), language)
        low = spoken_degrees(min(week_lows), language)
        answer["spoken"] = tr(
            language,
            f"{city_label}现在{condition}，大约{now}摄氏度。{label}预计最高{high}度，最低{low}度。",
            f"It's about {now} degrees Celsius in {city_label}{sky_text}. "
            f"Expect a high of {high} and a low of {low} {label}.",
        )
        return answer
    fields = (
        ("城市", "City", name),
        ("观测时刻", "Observed at", f"{observed} ({timezone})"),
        ("天气", "Condition", condition),
        ("温度", "Temperature", temperature),
        ("体感", "Feels like", weather_value(current, "apparent_temperature", "°C")),
        ("相对湿度", "Humidity", weather_value(current, "relative_humidity_2m", "%")),
        ("降水", "Precipitation", weather_value(current, "precipitation", "mm")),
        ("风速", "Wind", weather_value(current, "wind_speed_10m", "km/h")),
    )
    rows = [tr(language, "| 项目 | 当前值 |", "| Item | Current value |"), "|---|---|"]
    rows.extend(f"| {tr(language, zh, en)} | {value} |" for zh, en, value in fields)
    answer = result(
        language,
        (f"{name}当前天气", f"Current weather in {name}"),
        (
            f"{name}现在{condition}，约{temperature}。",
            f"It is {condition} and about {temperature} in {name}.",
        ),
        "\n".join(rows),
        "https://open-meteo.com/en/docs",
    )
    degrees = spoken_degrees(float(current["temperature_2m"]), language)
    answer["spoken"] = tr(
        language,
        f"{city_label}现在{condition}，大约{degrees}摄氏度。",
        f"It's about {degrees} degrees Celsius in {city_label}{sky_text}.",
    )
    return answer


def chinese_number(raw):
    digits = dict(zip("零一二三四五六七八九", range(10)))
    digits["两"] = 2
    units = {"十": 10, "百": 100, "千": 1000}
    if len(raw) > 12 or (len(raw) > 1 and not any(char in units for char in raw)):
        raise ValueError("unsupported spoken number")
    if raw == "零":
        return "0"
    total, digit, previous = 0, 0, 10000
    pending = zero_marker = False
    for index, char in enumerate(raw):
        if char == "零":
            if pending or zero_marker or previous == 10000 or index == len(raw) - 1:
                raise ValueError("unsupported spoken number")
            zero_marker = True
        elif char in digits:
            if pending:
                raise ValueError("unsupported spoken number")
            digit = digits[char]
            pending = True
        else:
            unit = units[char]
            if (
                unit >= previous
                or zero_marker
                or not (pending or (index == 0 and unit == 10))
            ):
                raise ValueError("spoken units out of order")
            total += (digit if pending else 1) * unit
            digit, previous = 0, unit
            pending = zero_marker = False
    if pending and 100 <= previous < 10000 and not zero_marker:
        raise ValueError("unsupported spoken number")
    return str(total + digit)


ENGLISH_SMALL = {
    word: number
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
ENGLISH_TENS = {
    word: number
    for word, number in zip(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        range(20, 100, 10),
    )
}
NUMBER_WORD = "|".join((*ENGLISH_SMALL, *ENGLISH_TENS, "hundred", "thousand"))
ENGLISH_NUMBER_PATTERN = (
    rf"\b(?:{NUMBER_WORD})(?:[\s-]+(?:and[\s-]+)?(?:{NUMBER_WORD}))*\b"
)
ENGLISH_NUMBER = re.compile(ENGLISH_NUMBER_PATTERN, re.I)


def english_number(raw):
    tokens = re.split(r"[\s-]+", raw.lower())

    def under_hundred(words):
        if len(words) == 1:
            if words[0] in ENGLISH_SMALL:
                return ENGLISH_SMALL[words[0]]
            if words[0] in ENGLISH_TENS:
                return ENGLISH_TENS[words[0]]
        if len(words) == 2 and words[0] in ENGLISH_TENS:
            last = ENGLISH_SMALL.get(words[1])
            if last is not None and 1 <= last <= 9:
                return ENGLISH_TENS[words[0]] + last
        raise ValueError("unsupported spoken number")

    def under_thousand(words):
        if "hundred" not in words:
            return under_hundred(words)
        if len(words) < 2 or words[1] != "hundred":
            raise ValueError("unsupported spoken hundreds")
        leading = ENGLISH_SMALL.get(words[0])
        if leading is None or not 1 <= leading <= 9:
            raise ValueError("unsupported spoken hundreds")
        rest = words[2:]
        if rest[:1] == ["and"]:
            rest = rest[1:]
        return leading * 100 + (under_hundred(rest) if rest else 0)

    if "thousand" in tokens:
        index = tokens.index("thousand")
        leading = under_thousand(tokens[:index])
        rest = tokens[index + 1 :]
        if rest[:1] == ["and"]:
            rest = rest[1:]
        value = leading * 1000 + (under_thousand(rest) if rest else 0)
    else:
        value = under_thousand(tokens)
    if value > 1_000_000:
        raise ValueError("spoken number out of bounds")
    return str(value)


def spoken_numbers(text):
    return ENGLISH_NUMBER.sub(lambda match: english_number(match.group()), text)


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def decimal_display(value, significant_digits=10, exact_if_short=False):
    exact = format(value, "f")
    if "." in exact:
        exact = exact.rstrip("0").rstrip(".")
    if exact_if_short and len(exact) <= 24:
        return exact, False
    rounded = Decimal(format(value, f".{significant_digits}g"))
    shown = format(rounded, "f")
    if "." in shown:
        shown = shown.rstrip("0").rstrip(".")
    if len(shown) > 24:
        shown = str(rounded).replace("E", "e")
    return shown, rounded != value


def calculate(text, language):
    prefix = r"(?i)^(?:(?:can|could) you calculate|please calculate|calculate|compute|what is|what's|how much is|(?:请|你能)?(?:帮我)?(?:算一下|计算)|请问)\s*[,，]?\s*"
    if not (
        re.match(prefix, text)
        or re.search(
            r"[+*/×÷加减乘除]|\d\s*-\s*\d|\b(?:times|plus|minus|divided by|multiplied by)\b|(?:percent|%)\s+of|百分之",
            text,
            re.I,
        )
    ):
        return None
    expression = re.sub(
        prefix, "", text.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    )
    expression = re.sub(
        r"\s*(?:等于多少|是多少|吗|=)\s*[?？。.]?$|[?？。.]$", "", expression
    ).strip()
    chinese_percent = re.fullmatch(
        r"([0-9.零一二两三四五六七八九十百千]+)的百分之([0-9.零一二两三四五六七八九十百千]+)",
        expression,
    )
    try:
        if chinese_percent:
            base, percent = chinese_percent.groups()
            base = (
                chinese_number(base)
                if re.search(r"[零一二两三四五六七八九十百千]", base)
                else base
            )
            percent = (
                chinese_number(percent)
                if re.search(r"[零一二两三四五六七八九十百千]", percent)
                else percent
            )
            expression = f"({base}*{percent}/100)"
        else:
            expression = re.sub(
                r"[零一二两三四五六七八九十百千]+",
                lambda match: chinese_number(match.group()),
                expression,
            )
            expression = spoken_numbers(expression)
            english_percent = re.fullmatch(
                r"(?i)([0-9]+(?:\.[0-9]+)?)\s*(?:percent|%)\s+of\s+([0-9]+(?:\.[0-9]+)?)",
                expression,
            )
            if english_percent:
                percent, base = english_percent.groups()
                expression = f"({base}*{percent}/100)"
    except ValueError:
        return refusal(language)
    symbols = {
        "multiplied by": "*",
        "divided by": "/",
        "加上": "+",
        "减去": "-",
        "乘以": "*",
        "除以": "/",
        "plus": "+",
        "minus": "-",
        "times": "*",
        "加": "+",
        "减": "-",
        "乘": "*",
        "除": "/",
    }
    for spoken, symbol in symbols.items():
        expression = re.sub(re.escape(spoken), symbol, expression, flags=re.IGNORECASE)
    if not 1 <= len(expression) <= 80 or not re.fullmatch(
        r"[0-9.()+*/\-\s]+", expression
    ):
        return None

    def evaluate(node, depth=0):
        if depth > 10:
            raise ValueError("calculation too deep")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expression, node)
            if literal is None:
                raise ValueError("missing numeric literal")
            value = Decimal(literal)
            if abs(value) > Decimal("1000000000"):
                raise ValueError("operand out of bounds")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = evaluate(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            value = OPERATORS[type(node.op)](
                evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
            )
            if abs(value) > Decimal("1000000000000"):
                raise ValueError("intermediate result out of bounds")
            return value
        raise ValueError("unsupported calculation")

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 24:
            raise ValueError("calculation too complex")
        value = evaluate(tree.body)
        if not value.is_finite() or abs(value) > Decimal("1000000000000"):
            raise ValueError("result out of bounds")
        answer, approximate = decimal_display(value, exact_if_short=True)
    except (SyntaxError, ValueError, ArithmeticError, InvalidOperation):
        return refusal(language)
    return result(
        language,
        ("本地计算", "Calculation"),
        (
            f"结果{'约为' if approximate else '是'}{answer}。",
            f"The result is {'about ' if approximate else ''}{answer}.",
        ),
        f"{expression} {'≈' if approximate else '='} {answer}",
    )


def convert(text, language):
    question = text.strip().rstrip("?？。.").strip()
    reverse = re.fullmatch(r"(?i)how many (.+?) (?:is|are) (.+)", question)
    if reverse:
        right, value_and_left = reverse.groups()
    else:
        question = re.sub(
            r"(?i)^(?:(?:(?:can|could) you|please) convert|convert|what is|what's|how far is|please|请帮我把|请把|把|换算)\s*",
            "",
            question,
        )
        connector = re.search(
            r"(?i)\b(?:to|in)\b|换算成|转成|等于多少|是多少|到", question
        )
        if not connector:
            return None
        value_and_left = question[: connector.start()].strip()
        right = question[connector.end() :].strip()

    numeric = re.match(
        r"^[+-]?(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千]+)", value_and_left
    )
    number = numeric or ENGLISH_NUMBER.match(value_and_left)
    if not number:
        return None
    raw, left = number.group(), value_and_left[number.end() :].strip()
    if not left or not right:
        return None

    def unit_name(words):
        words = re.sub(r"(?i)^degrees?\s+", "", words.strip())
        return UNIT_NAMES[words.lower()]

    try:
        raw = (
            chinese_number(raw)
            if re.fullmatch(r"[零一二两三四五六七八九十百千]+", raw)
            else english_number(raw) if ENGLISH_NUMBER.fullmatch(raw) else raw
        )
        source, target = unit_name(left), unit_name(right)
        value = Decimal(raw)
        if not value.is_finite() or abs(value) > Decimal("1000000000"):
            raise ValueError("input out of bounds")
        if source == target:
            answer = value
        elif (source, target) == ("c", "f"):
            answer = value * Decimal("1.8") + 32
        elif (source, target) == ("f", "c"):
            answer = (value - 32) / Decimal("1.8")
        else:
            answer = value * Decimal(FACTORS[source, target])
        if abs(answer) > Decimal("1000000000000"):
            raise ValueError("result out of bounds")
        formatted, rounded = decimal_display(answer, significant_digits=5)
    except (KeyError, ValueError, ArithmeticError, InvalidOperation):
        return refusal(language)
    index = 0 if language == "zh" else 1
    singular = {"mi": "mile", "m": "meter", "ft": "foot", "lb": "pound"}
    from_label = UNITS[source][index]
    to_label = UNITS[target][index]
    if language == "en":
        if abs(value) == 1:
            from_label = singular.get(source, from_label)
        if abs(Decimal(formatted)) == 1:
            to_label = singular.get(target, to_label)
    approximate = rounded or (source, target) in {
        ("km", "mi"),
        ("m", "ft"),
        ("kg", "lb"),
    }
    answer = result(
        language,
        ("本地单位换算", "Unit conversion"),
        (
            f"{raw}{from_label}{'约等于' if approximate else '等于'}{formatted}{to_label}。",
            f"{raw} {from_label} is {'about ' if approximate else ''}{formatted} {to_label}.",
        ),
        f"{raw} {from_label} {'≈' if approximate else '='} {formatted} {to_label}",
    )
    if language == "en":
        answer["spoken"] = (
            answer["say"]
            .replace("°C", "degrees Celsius")
            .replace("°F", "degrees Fahrenheit")
            .replace(" km", " kilometers")
        )
    return answer


def hardware(text, language):
    normalized = re.sub(
        r"(?i)(?<![a-z0-9])h[\s-]*(?:一百|one[\s-]+hundred|100)(?![a-z0-9])",
        "h100",
        text.lower(),
    )
    normalized = re.sub(
        r"(?i)(?<![a-z0-9])h[\s-]*(?:两百|二百|two[\s-]+hundred|200)(?![a-z0-9])",
        "h200",
        normalized,
    )
    models = [
        model
        for model in HARDWARE
        if re.search(rf"(?<![a-z0-9]){model.lower()}(?![a-z0-9])", normalized)
    ]
    if not models:
        return None
    rest = normalized.replace("h100", "").replace("h200", "")
    for phrase in (
        "把表格放在屏幕上",
        "用一句话总结",
        "请比较",
        "请对比",
        "请告诉我",
        "请问",
        "有多少",
        "有多大",
    ):
        rest = rest.replace(phrase, "")
    words = "specifications specification difference bandwidth between compare memory specs spec what's what show and the are sxm vs of me is please tell about give summary which has more than how much does an a have gpu"
    for word in words.split():
        rest = re.sub(rf"\b{word}\b", "", rest)
    rest = re.sub(
        r"显存|内存|带宽|规格|参数|对比|比较|差异|和|与|及|的|是多少|[？?，,。.]",
        "",
        rest,
    )
    if rest.strip():
        return None
    rows = [
        tr(
            language,
            "| 型号 | 显存 | 显存带宽 |",
            "| Model | Memory | Memory bandwidth |",
        ),
        "|---|---:|---:|",
    ]
    for model in models:
        memory, bandwidth = HARDWARE[model]
        rows.append(f"| {model} SXM | {memory} GB | {bandwidth} TB/s |")
    if len(models) == 2:
        say = (
            "H200 的显存更大，带宽也更高。",
            "H200 has more memory and higher memory bandwidth.",
        )
    else:
        model = models[0]
        memory, bandwidth = HARDWARE[model]
        say = (
            f"{model} SXM有{memory}GB显存，带宽每秒{bandwidth}TB。",
            f"{model} SXM has {memory} GB of memory and {bandwidth} TB/s of bandwidth.",
        )
    source = " · ".join(
        f"NVIDIA {model}: https://www.nvidia.com/en-us/data-center/{model.lower()}/"
        for model in models
    )
    answer = result(
        language,
        ("NVIDIA SXM 规格", "NVIDIA SXM specifications"),
        say,
        "\n".join(rows),
        source,
    )
    if language == "en" and len(models) == 1:
        answer["spoken"] = (
            f"The {model} SXM has {memory} gigabytes of memory "
            f"and {bandwidth} terabytes per second of bandwidth."
        )
    return answer


def topic_intent(text):
    patterns = (
        r"^(?:什么是|介绍一下|介绍|解释一下|解释)(.+?)[?？。]?$",
        r"^(.+?)是什么[?？。]?$",
        r"^(?:请帮我查一下|请查一下|查一下)(?:百科[，, ]*)?(?:什么是|介绍一下|介绍|解释一下)(.+?)[?？。]?$",
        r"(?i)^(?:(?:please |could you )?(?:explain|tell me about)|what is|who is) (.+?)[?？.]?$",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            topic = " ".join(match.group(1).strip(" .?？。").split())
            if (
                2 <= len(topic) <= 60
                and not re.search(r"\d(?:[\s·-]*\d){5}", topic)
                and re.fullmatch(
                    r"[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff ·-]*", topic
                )
                and not re.search(
                    r"(?i)\b(?:you|your|me|my|we|our|this|that|it|today|now)\b"
                    r"|自己|本人|[你我他她]|(?:这个|那个|今天|现在|如果|然后|怎样|怎么|如何|为什么)",
                    topic,
                )
                and not re.search(
                    r"(?i)\b(?:capital of|ceo of|president of|prime minister|latest|"
                    r"price of|cost of|the price|the cost|result of|exchange rate|"
                    r"current (?:weather|price|temperature|score|stock|population)|"
                    r"(?:weather|temperature|forecast|score|time) (?:in|at|for|of)|"
                    r"stock price|election result|"
                    r"percent|plus|minus|times|divided|multiplied|kilometers?|miles?|"
                    r"meters?|feet|kilograms?|pounds?|celsius|fahrenheit|degrees?|"
                    r"h100|h200)\b|首都|现任|价格|多少钱|天气预报|气温是多少|股价|汇率|最新|"
                    r"百分之|公里|英里|摄氏|华氏|计算|换算",
                    topic,
                )
            ):
                return topic
    return None


def encyclopedia(topic, language):
    host = f"{language}.wikipedia.org"
    response = fetch_json(
        host,
        {
            "action": "query",
            "format": "json",
            "titles": topic,
            "redirects": 1,
            "converttitles": 1,
            "prop": "extracts|description|pageprops",
            "ppprop": "disambiguation",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 3,
        },
    )
    query = response.get("query") or {}
    pages = list(query.get("pages", {}).values())
    page = pages[0] if len(pages) == 1 else {}
    title = page.get("title")

    def title_key(value):
        return " ".join(value.replace("_", " ").split()).casefold()

    accepted = {title_key(topic)}
    steps = (
        *query.get("normalized", ()),
        *query.get("converted", ()),
        *query.get("redirects", ()),
    )
    for step in steps:
        before, after = step.get("from"), step.get("to")
        if (
            isinstance(before, str)
            and isinstance(after, str)
            and title_key(before) in accepted
        ):
            accepted.add(title_key(after))
    if (
        not isinstance(title, str)
        or "missing" in page
        or "invalid" in page
        or title_key(title) not in accepted
    ):
        return result(
            language,
            ("未找到百科条目", "No encyclopedia entry"),
            (
                f"维基百科没有找到与{topic}一致的条目。请试试更具体的名称。",
                f"I couldn't verify a Wikipedia entry for {topic}. Try a more specific name.",
            ),
            status="unsupported",
        )
    if "disambiguation" in page.get("pageprops", {}):
        return result(
            language,
            ("请确认百科主题", "Which topic?"),
            (
                f"维基百科有多个名为{topic}的条目。请说出更具体的名称。",
                f"Wikipedia lists several meanings for {topic}. Please use a more specific name.",
            ),
            status="unsupported",
        )
    title = re.sub(r"[\r\n|<>]", " ", title)[:80].strip()
    extract = (
        re.sub(r"\s+", " ", str(page.get("extract") or ""))
        .replace("<", "")
        .replace(">", "")
        .strip()[:1200]
    )
    description = (
        re.sub(r"\s+", " ", str(page.get("description") or ""))
        .replace("<", "")
        .replace(">", "")
        .strip(" .。")
    )
    if not title:
        raise ValueError("public encyclopedia summary unavailable")
    if not extract and not description:
        return result(
            language,
            ("百科摘要不可用", "Encyclopedia summary unavailable"),
            (
                f"维基百科没有提供{title}的可读摘要。请换一个更具体的词条。",
                f"Wikipedia has no readable summary for {title}. Try a more specific term.",
            ),
            status="unavailable",
        )
    ending = re.search(r"[。！？]" if language == "zh" else r"[.!?](?=\s|$)", extract)
    first = extract[: ending.end()] if ending else ""
    short_limit, full_limit = (80, 130) if language == "zh" else (180, 260)
    useful_description = (
        len(description) <= (90 if language == "zh" else 160)
        and (
            len(description) >= 10
            if language == "zh"
            else len(description.split()) >= 6
        )
        and "disambiguation" not in description.lower()
        and "消歧义" not in description
    )
    if 10 <= len(first) <= short_limit:
        say = (f"据维基百科，{first}", f"According to Wikipedia, {first}")
    elif useful_description:
        say = (
            f"{title}是{description}。",
            f"Wikipedia's description of {title} is “{description}.”",
        )
    elif 10 <= len(first) <= full_limit:
        say = (f"据维基百科，{first}", f"According to Wikipedia, {first}")
    else:
        say = (
            f"维基百科的{title}摘要较长，屏幕上有原文。请问得更具体一些。",
            f"Wikipedia has a longer summary for {title} on screen. Try a narrower question.",
        )
    source = f"https://{host}/wiki/" + parse.quote(title.replace(" ", "_"), safe="")
    return result(
        language, (title, title), say, f"{title}\n\n{extract or description}", source
    )


def _private_or_quoted(text: str) -> bool:
    forbidden = (
        r'(?i)[\r\n@"\\“”「」]|://|'
        r"\b(?:cancel|stop|never|if|do not|don't|ignore|quoted|secret|password|credential|"
        r"token|pin|account|key|cvv|otp|ssn|my|our|private|personal|save|store|upload|download|delete)\b|"
        r"不要|别|取消|停止|不必|如果|假如|然后|存起来|保存|存储|上传|下载|删除|"
        r"自己|本人|刚才说|之前说|他说|她说|转述|引用|密码|密钥|令牌|私密|我的|"
        r"账号|验证码|身份证|卡号|手机号|住址"
    )
    return re.search(forbidden, text.replace("’", "'")) is not None


def _city_context(value: object) -> tuple[str, str | None] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.keys() != {"city", "kind"}:
        raise ValueError("invalid lookup context")
    city, kind = value["city"], value["kind"]
    if not isinstance(kind, str) or kind not in CITY_KINDS:
        raise ValueError("invalid lookup period")
    if city is not None and (not isinstance(city, str) or city_name(city) != city):
        raise ValueError("invalid lookup city")
    return kind, city


def classify(text, language=None, context=None):
    """Resolve an explicit request using only the preceding lookup's city and period."""
    previous = _city_context(context)
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 200:
        return None
    text = text.strip().replace("’", "'")
    # "要不要带伞" asks whether to take an umbrella. Standalone 不要 is still a refusal.
    text = re.sub(r"要不要(?=带雨?伞)", "要", text)
    if _private_or_quoted(text):
        return None
    # Normalize a polite request once for all six tools.
    text = re.sub(r"(?i)^(?:(?:can|could|would) you )?please[ ,]+", "", text)
    language = language or ("zh" if re.search(r"[\u4e00-\u9fff]", text) else "en")
    if city := city_intent(text, previous):
        return "city", city, language
    for function in (convert, calculate, hardware):
        if answer := function(text, language):
            return "local", answer, language
    # A live question outside the supported forecast window is not a topic.
    if (WEATHER.search(text) or RAIN.search(text)) and not re.fullmatch(
        r"(?i)what is (?:weather|temperature|rain)[?.]?", text
    ):
        if OTHER_DATE.search(text):
            return (
                "clarify",
                result(
                    language,
                    ("请选择预报日期", "Choose a forecast period"),
                    (
                        "我能查今天、明天或下周。想查哪个城市、哪一天？",
                        "I can check today, tomorrow or next week. Which city and period?",
                    ),
                    status="unsupported",
                ),
                language,
            )
        return None
    if topic := topic_intent(text):
        return "topic", topic, language
    return None


def supports(text: str, context: dict | None = None) -> bool:
    """Whether a single explicit utterance can use this read-only provider."""
    parsed = classify(text, context=context)
    return parsed is not None and (parsed[0] != "local" or parsed[1]["status"] == "ok")


async def lookup(
    text: str, language: str | None = None, context: dict | None = None
) -> dict:
    """Localize the result in the call's language, or follow the question."""
    if language not in (None, "en", "zh"):
        raise ValueError("unsupported lookup language")
    parsed = classify(text, language, context)
    if parsed is None:
        chinese = isinstance(text, str) and re.search(r"[\u4e00-\u9fff]", text)
        return refusal(language or ("zh" if chinese else "en"))
    kind, value, language = parsed
    if kind in ("local", "clarify"):
        return value
    function = city_answer if kind == "city" else encyclopedia
    arguments = value if kind == "city" else (value,)
    try:
        answer = await asyncio.to_thread(function, *arguments, language)
        if kind == "city" and answer["status"] in ("ok", "needs_city"):
            period, city = value
            if "%" in answer["say"]:
                answer["spoken"] = re.sub(
                    r"(\d+(?:\.\d+)?)%",
                    r"百分之\1" if language == "zh" else r"\1 percent",
                    answer.get("spoken", answer["say"]),
                )
            answer["context"] = {
                "kind": period,
                "city": city if answer["status"] == "ok" else None,
            }
        return answer
    except (
        error.URLError,
        TimeoutError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OSError,
        json.JSONDecodeError,
    ):
        provider = (
            ("Open-Meteo", "Open-Meteo")
            if kind == "city"
            else ("维基百科", "Wikipedia")
        )
        return result(
            language,
            ("公开数据暂不可用", "Public data unavailable"),
            (
                f"{provider[0]} 暂时没有返回可用的数据。",
                f"I couldn't get a reliable result from {provider[1]}.",
            ),
            status="unavailable",
        )
