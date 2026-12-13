"""Аналитика кормового окна: астрономия (astral), погода (Open-Meteo) и демо-данные."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from astral import LocationInfo
from astral.sun import sun

from config import VISITS_COLUMNS
from db import fetch_visits_df, fetch_weather_df, upsert_weather_rows


def time_to_hours(hhmmss: str) -> float:
    parts = [int(p) for p in str(hhmmss).split(":")]
    h = parts[0]
    m = parts[1] if len(parts) > 1 else 0
    s = parts[2] if len(parts) > 2 else 0
    return h + m / 60.0 + s / 3600.0


def hours_to_hhmm(hours: float) -> str:
    if pd.isna(hours):
        return "—"
    total_min = int(round(hours * 60))
    h, m = divmod(total_min, 60)
    return f"{h:02d}:{m:02d}"


def load_visits(mode: str = "bird") -> pd.DataFrame:
    return fetch_visits_df(mode)


def compute_sun_table(dates: list[str], cfg: dict[str, Any]) -> pd.DataFrame:
    tz = ZoneInfo(cfg["timezone"])
    loc = LocationInfo(
        cfg["city"],
        cfg["region"],
        cfg["timezone"],
        float(cfg["latitude"]),
        float(cfg["longitude"]),
    )
    rows = []
    for d_str in sorted(set(dates)):
        d = date.fromisoformat(d_str)
        s = sun(loc.observer, date=d, tzinfo=tz)
        dawn_h = s["dawn"].hour + s["dawn"].minute / 60.0 + s["dawn"].second / 3600.0
        sunrise_h = s["sunrise"].hour + s["sunrise"].minute / 60.0 + s["sunrise"].second / 3600.0
        sunset_h = s["sunset"].hour + s["sunset"].minute / 60.0 + s["sunset"].second / 3600.0
        dusk_h = s["dusk"].hour + s["dusk"].minute / 60.0 + s["dusk"].second / 3600.0
        rows.append(
            {
                "date": d_str,
                "dawn_h": dawn_h,
                "sunrise_h": sunrise_h,
                "sunset_h": sunset_h,
                "dusk_h": dusk_h,
                "daylight_min": round((sunset_h - sunrise_h) * 60, 1),
            }
        )
    return pd.DataFrame(rows)


def load_weather() -> pd.DataFrame:
    return fetch_weather_df()


def sync_weather_open_meteo(start_date: str, end_date: str, cfg: dict[str, Any]) -> tuple[bool, str]:
    """Загружает дневную погоду из бесплатного API Open-Meteo и сохраняет в SQLite."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": cfg["latitude"],
        "longitude": cfg["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_min,temperature_2m_mean,precipitation_sum",
        "timezone": cfg["timezone"],
    }
    try:
        resp = requests.get(url, params=params, timeout=12)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        if not daily.get("time"):
            return False, "Архив Open-Meteo пока не содержит эти даты."
        rows = [
            {
                "date": str(d),
                "temp_min": tmin,
                "temp_mean": tmean,
                "precip_mm": prec,
            }
            for d, tmin, tmean, prec in zip(
                daily["time"],
                daily["temperature_2m_min"],
                daily["temperature_2m_mean"],
                daily["precipitation_sum"],
            )
        ]
        upsert_weather_rows(rows)
        total = len(load_weather())
        return True, f"Обновлено дней погоды в БД: {total}"
    except Exception as exc:
        return False, f"Не удалось загрузить погоду (офлайн или ошибка сети): {exc}"


def build_daily_summary(visits_df: pd.DataFrame, cfg: dict[str, Any], weather_df: pd.DataFrame | None = None,
                        observed_dates: list[str] | None = None) -> pd.DataFrame:
    if visits_df.empty and not observed_dates:
        return pd.DataFrame()

    daily = (
        visits_df.groupby("date", as_index=False)
        .agg(
            visits_count=("visit_id", "count"),
            first_hour=("start_hour", "min"),
            last_hour=("end_hour", "max"),
            total_sec=("duration_sec", "sum"),
            avg_duration_sec=("duration_sec", "mean"),
            avg_brightness=("brightness", "mean"),
            max_birds_day=("max_birds", "max"),
        )
        .sort_values("date")
    )
    if observed_dates:
        daily = daily.set_index("date").reindex(observed_dates).reset_index()
        daily["visits_count"] = daily.visits_count.fillna(0).astype(int)
        daily["total_sec"] = daily.total_sec.fillna(0)
    daily["total_min"] = daily.total_sec / 60
    sun_df = compute_sun_table(daily["date"].tolist(), cfg)
    daily = daily.merge(sun_df, on="date", how="left")

    daily["window_min"] = ((daily["last_hour"] - daily["first_hour"]) * 60).round(1)
    daily["start_vs_sunrise_min"] = ((daily["first_hour"] - daily["sunrise_h"]) * 60).round(1)
    daily["end_vs_sunset_min"] = ((daily["last_hour"] - daily["sunset_h"]) * 60).round(1)
    daily["first_time_str"] = daily["first_hour"].map(hours_to_hhmm)
    daily["last_time_str"] = daily["last_hour"].map(hours_to_hhmm)

    wdf = weather_df if weather_df is not None else load_weather()
    if not wdf.empty:
        daily = daily.merge(wdf, on="date", how="left")
    else:
        daily["temp_min"] = np.nan
        daily["temp_mean"] = np.nan
        daily["precip_mm"] = np.nan

    return daily


def generate_demo_dataset(cfg: dict[str, Any], days: int = 35) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Генерирует реалистичный зимний демо-набор (15 дек – 18 янв) для предпросмотра интерфейса."""
    rng = np.random.default_rng(42)
    start_d = date(2026, 12, 15)
    dates = [(start_d + timedelta(days=i)).isoformat() for i in range(days)]
    sun_df = compute_sun_table(dates, cfg).set_index("date")

    visit_rows = []
    weather_rows = []
    vid = 1

    for idx, d_str in enumerate(dates):
        # Реалистичная зимняя температура Беларуси: от +1 до -14 C
        temp_mean = round(float(-4.5 - 5.5 * np.sin(idx / 5.2) + rng.normal(0, 1.4)), 1)
        temp_min = round(temp_mean - abs(float(rng.normal(2.5, 0.8))), 1)
        is_cloudy = bool(rng.random() < 0.45)
        precip = round(float(rng.uniform(0.5, 4.5) if is_cloudy and rng.random() < 0.6 else 0.0), 1)
        brightness_base = float(rng.uniform(82, 118) if is_cloudy else rng.uniform(145, 195))

        weather_rows.append(
            {"date": d_str, "temp_min": temp_min, "temp_mean": temp_mean, "precip_mm": precip}
        )

        s = sun_df.loc[d_str]
        # Пасмурность сдвигает старт чуть позже, мороз — чуть раньше и повышает число визитов
        cloud_delay_h = (12.0 if is_cloudy else -10.0) / 60.0
        cold_shift_h = (min(0.0, temp_mean) * 0.6) / 60.0
        first_h = float(s["sunrise_h"] + cloud_delay_h + cold_shift_h + rng.normal(0, 5 / 60))
        last_h = float(s["sunset_h"] - (14.0 if is_cloudy else -5.0) / 60.0 + rng.normal(0, 6 / 60))

        # Чем холоднее, тем больше визитов
        n_visits = int(np.clip(round(48 - temp_mean * 3.2 + rng.normal(0, 7)), 18, 130))

        # Двухпиковый суточный профиль (утро + предвечерний пик)
        n_morn = int(n_visits * 0.42)
        n_eve = int(n_visits * 0.33)
        n_mid = n_visits - n_morn - n_eve
        hours = np.concatenate(
            [
                rng.normal(first_h + 1.1, 0.7, size=n_morn),
                rng.uniform(first_h + 0.3, last_h - 0.3, size=n_mid),
                rng.normal(last_h - 1.0, 0.65, size=n_eve),
            ]
        )
        hours = np.clip(hours, first_h, last_h)
        hours[0] = first_h
        hours[-1] = last_h
        hours.sort()

        for h in hours:
            dur = round(float(rng.uniform(4.0, 26.0)), 1)
            t0 = datetime.combine(date.fromisoformat(d_str), datetime.min.time()) + timedelta(hours=float(h))
            t1 = t0 + timedelta(seconds=dur)
            # Яркость чуть ниже на рассвете/закате
            mid_day = 0.5 * (first_h + last_h)
            day_factor = max(0.45, 1.0 - 0.35 * abs(h - mid_day) / max(1.0, (last_h - first_h) / 2))
            br = round(float(np.clip(brightness_base * day_factor + rng.normal(0, 6), 30, 235)), 1)
            visit_rows.append(
                {
                    "visit_id": vid,
                    "date": d_str,
                    "start_time": t0.strftime("%H:%M:%S"),
                    "end_time": t1.strftime("%H:%M:%S"),
                    "duration_sec": dur,
                    "max_conf": round(float(rng.uniform(0.62, 0.94)), 2),
                    "max_birds": int(rng.choice([1, 1, 1, 2, 2, 3])),
                    "brightness": br,
                    "image_path": "",
                    "start_hour": float(h),
                    "end_hour": float(h + dur / 3600.0),
                }
            )
            vid += 1

    return pd.DataFrame(visit_rows), pd.DataFrame(weather_rows)


BELARUS_CITIES: dict[str, tuple[float, float]] = {
    "Минск": (53.9006, 27.5590),
    "Брест": (52.0976, 23.7341),
    "Витебск": (55.1904, 30.2049),
    "Гомель": (52.4345, 30.9754),
    "Гродно": (53.6884, 23.8258),
    "Могилёв": (53.8981, 30.3325),
    "Барановичи": (53.1327, 26.0139),
    "Бобруйск": (53.1384, 29.2214),
    "Борисов": (54.2279, 28.5050),
    "Волковыск": (53.1561, 24.4513),
    "Дзержинск": (53.6832, 27.1380),
    "Жлобин": (52.8926, 30.0240),
    "Жодино": (54.0976, 28.3478),
    "Заславль": (54.0067, 27.2917),
    "Калинковичи": (52.1292, 29.3270),
    "Кобрин": (52.2138, 24.3564),
    "Лида": (53.8833, 25.2997),
    "Логойск": (54.2054, 27.8505),
    "Мозырь": (52.0495, 29.2456),
    "Молодечно": (54.3167, 26.8500),
    "Новогрудок": (53.5944, 25.8250),
    "Новополоцк": (55.5318, 28.5987),
    "Орша": (54.5081, 30.4172),
    "Пинск": (52.1114, 26.1025),
    "Полоцк": (55.4879, 28.7856),
    "Речица": (52.3617, 30.3916),
    "Рогачёв": (53.0934, 30.0495),
    "Светлогорск": (52.6329, 29.7389),
    "Слоним": (53.0869, 25.3163),
    "Слуцк": (53.0274, 27.5597),
    "Смолевичи": (54.0270, 28.0956),
    "Сморгонь": (54.4798, 26.3957),
    "Солигорск": (52.7876, 27.5415),
    "Фаниполь": (53.7510, 27.3340),
}


def geocode_city_open_meteo(query: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Ищет координаты любого города или деревни через бесплатный Open-Meteo Geocoding API."""
    q = query.strip()
    if len(q) < 2:
        return False, [], "Введите хотя бы 2 буквы названия населённого пункта."
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": 8, "language": "ru", "format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        return False, [], f"Не удалось выполнить поиск (нет сети или таймаут): {exc}"

    raw_items = payload.get("results") or []
    if not raw_items:
        return False, [], f"Ничего не найдено по запросу «{q}»."

    # Поднимаем Беларусь наверх списка
    raw_items.sort(key=lambda r: (0 if r.get("country_code") == "BY" else 1, -(r.get("population") or 0)))
    results: list[dict[str, Any]] = []
    for r in raw_items[:6]:
        name = str(r.get("name", q))
        admin1 = str(r.get("admin1", "") or "")
        country = str(r.get("country", "") or "")
        lat = round(float(r["latitude"]), 4)
        lon = round(float(r["longitude"]), 4)
        parts = [p for p in (name, admin1, country) if p]
        label = f"{', '.join(parts)} ({lat:.4f}, {lon:.4f})"
        results.append(
            {
                "name": name,
                "latitude": lat,
                "longitude": lon,
                "label": label,
            }
        )
    return True, results, f"Найдено вариантов: {len(results)}"
