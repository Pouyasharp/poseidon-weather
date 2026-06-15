"""
weather.py — fetch historical daily weather from Open-Meteo.

Open-Meteo's historical archive API is free, no auth, no rate-limit
headaches (well-behaved clients get unlimited access; the docs ask for
a User-Agent and a 1 req/sec cadence for batch jobs).

Reference: https://open-meteo.com/en/docs/historical-weather-api
"""
from __future__ import annotations
import json
import time
import urllib.request
import urllib.parse
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


# Default daily variables we pull — covers the main weather→ad-performance
# hypotheses.  Open-Meteo is in metric by default; we override to imperial
# to match the US ad-account conventions.
DEFAULT_DAILY_VARS: list[str] = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "wind_speed_10m_max", "wind_gusts_10m_max", "weather_code",
    "sunrise", "sunset", "sunshine_duration",
    "shortwave_radiation_sum", "cloud_cover_mean",
    "relative_humidity_2m_mean", "apparent_temperature_mean",
]


@dataclass
class CityRequest:
    """A single city to fetch weather for."""
    city_slug: str
    latitude: float
    longitude: float


def fetch_historical(
    city: CityRequest,
    start_date: str,
    end_date: str,
    daily_vars: list[str] | None = None,
    cache_dir: Path | None = None,
    cache_filename: str | None = None,
    timeout: int = 60,
) -> list[dict]:
    """
    Fetch one city's historical daily weather from Open-Meteo.

    Parameters
    ----------
    city : CityRequest
        The city to fetch (slug + lat/lon).
    start_date, end_date : str
        ISO date strings (e.g. "2024-06-01").
    daily_vars : list[str], optional
        Daily variables to request.  Defaults to `DEFAULT_DAILY_VARS`.
    cache_dir : Path, optional
        If given, JSON response is cached here keyed by
        `{cache_filename or city.city_slug}.json`.  Subsequent calls return
        the cached file without hitting the network.
    timeout : int
        HTTP timeout (seconds).

    Returns
    -------
    list[dict]
        The `daily` block of the Open-Meteo response, with a `time` key
        (date strings) plus one key per requested variable.

    Raises
    ------
    RuntimeError
        If the API call fails after 4 retries (handles 429 backoff).
    """
    daily_vars = daily_vars or DEFAULT_DAILY_VARS
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cache_filename or city.city_slug}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text())["daily"]

    params = {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(daily_vars),
        "timezone": "auto",
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "poseidon-weather/0.1"})

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            if "daily" not in data:
                raise RuntimeError(f"Open-Meteo response missing 'daily' block: {data}")
            if cache_path is not None:
                cache_path.write_text(json.dumps(data))
            return data["daily"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 15 * (attempt + 1)
                time.sleep(wait)
                continue
            last_err = e
            break
        except Exception as e:
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"Open-Meteo fetch failed for {city.city_slug}: {last_err}")


def fetch_many(
    cities: Iterable[CityRequest],
    start_date: str,
    end_date: str,
    cache_dir: Path | None = None,
    sleep_between: float = 7.0,
    daily_vars: list[str] | None = None,
) -> dict[str, list[dict]]:
    """
    Fetch weather for many cities sequentially with a polite delay.

    Returns
    -------
    dict[str, list[dict]]
        Map of `city_slug -> daily records`.
    """
    out: dict[str, list[dict]] = {}
    for c in cities:
        out[c.city_slug] = fetch_historical(
            c, start_date, end_date,
            daily_vars=daily_vars,
            cache_dir=cache_dir,
        )
        if sleep_between:
            time.sleep(sleep_between)
    return out


def daily_records_to_dataframe(records: list[dict]) -> "pd.DataFrame":
    """
    Convert Open-Meteo's `daily` block (dict of lists keyed by var name)
    into a long-form DataFrame with one row per day.
    """
    import pandas as pd
    df = pd.DataFrame(records)
    if "time" in df.columns:
        df = df.rename(columns={"time": "date"})
        df["date"] = pd.to_datetime(df["date"])
    return df


def add_severe_flag(df: "pd.DataFrame", weather_code_col: str = "weather_code") -> "pd.DataFrame":
    """
    Add a `severe_flag` column: 1 when WMO weather_code >= 95 (thunderstorm +
    heavier).  Open-Meteo's `weather_code` follows the WMO code table.
    """
    df = df.copy()
    df["severe_flag"] = (df[weather_code_col] >= 95).astype(int)
    return df


def add_daylight_hours(df: "pd.DataFrame", sunrise_col: str = "sunrise", sunset_col: str = "sunset") -> "pd.DataFrame":
    """
    Add a `daylight_hours` column derived from sunrise/sunset (in hours).
    Sun times from Open-Meteo are ISO 8601 in the city's local timezone.
    """
    import pandas as pd
    df = df.copy()
    sr = pd.to_datetime(df[sunrise_col], errors="coerce", utc=True)
    ss = pd.to_datetime(df[sunset_col], errors="coerce", utc=True)
    df["daylight_hours"] = (ss - sr).dt.total_seconds() / 3600
    return df
