"""Уютный и дружелюбный веб-дашборд проекта «Умная кормушка» (BirdFeederNPK).

Локальный режим (по умолчанию): управление камерой, рамкой кормушки, запуском и тестом ИИ прямо из браузера.
Серверный режим (BIRD_PUBLIC_MODE=1): чистая онлайн-витрина только для просмотра (для VPS / интернета).
Поддерживает мгновенное переключение Светлой и Тёмной темы прямо в боковой панели.
"""

from __future__ import annotations

import base64
import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    BELARUS_CITIES,
    build_daily_summary,
    compute_sun_table,
    generate_demo_dataset,
    geocode_city_open_meteo,
    hours_to_hhmm,
    load_visits,
    load_weather,
    sync_weather_open_meteo,
)
from benchmark import get_reference_benchmark_df, run_video_benchmark
from config import (
    BENCHMARK_DIR,
    LIVE_FRAME_PATH,
    LIVE_RAW_FRAME_PATH,
    LIVE_STATUS_PATH,
    ROOT_DIR,
    TARGET_PRESETS,
    ensure_dirs,
    load_config,
    save_config,
)
from controller import (
    capture_calibration_frame,
    clear_visits_data,
    is_cloud_sync_running,
    is_monitor_running,
    read_cloud_sync_status,
    read_monitor_log_tail,
    record_benchmark_clip,
    render_roi_preview,
    scan_cameras,
    start_cloud_sync,
    start_monitor,
    stop_cloud_sync,
    stop_monitor,
)
from food_meter import load_food_log, measure_food_level, render_tray_preview
from species_guide import (
    SPECIES_CATALOG,
    VIDEO_EXTS,
    delete_gallery_media,
    get_species_media,
    request_clip_capture,
    save_gallery_media,
    species_to_slug,
)
from trainer import (
    get_dataset_stats,
    label_inbox_crop,
    list_class_samples,
    list_inbox_crops,
    load_custom_model_meta,
    move_or_delete_sample,
    save_uploaded_samples,
    train_custom_classifier,
)

IS_PUBLIC_SERVER = os.environ.get("BIRD_PUBLIC_MODE", "0") == "1"
PUBLIC_STREAM_URL = os.environ.get("BIRD_PUBLIC_STREAM_URL", "").strip()
PUBLIC_RELAY_HEALTH_URL = os.environ.get("BIRD_PUBLIC_RELAY_HEALTH_URL", "http://127.0.0.1:8502/health")


@st.cache_data(ttl=5, show_spinner=False)
def cached_load_visits(mode: str) -> pd.DataFrame:
    return load_visits(mode)


@st.cache_data(ttl=30, show_spinner=False)
def cached_load_weather() -> pd.DataFrame:
    return load_weather()


@st.cache_data(ttl=10, show_spinner=False)
def cached_load_food_log() -> pd.DataFrame:
    return load_food_log()


@st.cache_data(ttl=300, show_spinner=False)
def _load_gallery_thumb(path_str: str, mtime_ns: int) -> bytes | None:
    """Готовит аккуратную 4:3 миниатюру фото для галереи «Наши гости» (с лёгким смещением вверх, чтобы голова птицы всегда была в кадре)."""
    try:
        raw = Path(path_str).read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        target_ratio = 4.0 / 3.0
        cur_ratio = w / max(1.0, float(h))
        if cur_ratio > target_ratio:
            new_w = int(round(h * target_ratio))
            x0 = max(0, (w - new_w) // 2)
            crop = img[:, x0 : x0 + new_w]
        else:
            new_h = int(round(w / target_ratio))
            y0 = max(0, int(round((h - new_h) * 0.35)))
            crop = img[y0 : y0 + new_h, :]
        ch, cw = crop.shape[:2]
        if cw > 720:
            crop = cv2.resize(crop, (720, int(round(ch * 720.0 / cw))), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        return enc.tobytes() if ok else None
    except Exception:
        return None

st.set_page_config(
    page_title="Умная кормушка за окном",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CITY_AC_HTML = """
<div class="city-ac-wrap">
  <div class="city-ac-input-row">
    <span class="city-ac-icon">🔎</span>
    <input class="city-ac-input" type="text" autocomplete="off"
           placeholder="Начните вводить город или деревню (например: Колодищи, Брест, Жодино)..." />
    <button class="city-ac-clear" type="button" title="Очистить" style="display:none;">✕</button>
  </div>
  <div class="city-ac-status"></div>
  <div class="city-ac-list" style="display:none;"></div>
</div>
"""

_CITY_AC_CSS = """
.city-ac-wrap {
  font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
  width: 100%;
  box-sizing: border-box;
  color: var(--ac-text, #1F2937);
}
.city-ac-wrap.dark {
  --ac-bg: #111827;
  --ac-border: #334155;
  --ac-border-focus: #22C55E;
  --ac-text: #F3F4F6;
  --ac-muted: #94A3B8;
  --ac-list-bg: #1A2233;
  --ac-hover: #25324B;
  --ac-badge-bg: rgba(34, 197, 94, 0.16);
  --ac-badge-text: #86EFAC;
}
.city-ac-wrap:not(.dark) {
  --ac-bg: #FFFFFF;
  --ac-border: #D9D2C5;
  --ac-border-focus: #15803D;
  --ac-text: #1F2937;
  --ac-muted: #64748B;
  --ac-list-bg: #FFFFFF;
  --ac-hover: #F2F7F3;
  --ac-badge-bg: #DCFCE7;
  --ac-badge-text: #166534;
}
.city-ac-input-row {
  display: flex;
  align-items: center;
  gap: 8px;
  background: var(--ac-bg);
  border: 1.5px solid var(--ac-border);
  border-radius: 12px;
  padding: 8px 12px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.city-ac-input-row:focus-within {
  border-color: var(--ac-border-focus);
  box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.15);
}
.city-ac-icon {
  font-size: 15px;
  opacity: 0.78;
  user-select: none;
}
.city-ac-input {
  flex: 1;
  border: none;
  outline: none;
  background: transparent;
  color: var(--ac-text);
  font-size: 14.5px;
  font-family: inherit;
  min-width: 0;
}
.city-ac-input::placeholder {
  color: var(--ac-muted);
}
.city-ac-clear {
  border: none;
  background: transparent;
  color: var(--ac-muted);
  cursor: pointer;
  font-size: 14px;
  padding: 2px 6px;
  border-radius: 6px;
}
.city-ac-clear:hover {
  color: var(--ac-text);
  background: var(--ac-hover);
}
.city-ac-status {
  font-size: 12px;
  color: var(--ac-muted);
  margin: 5px 4px 0 4px;
  min-height: 16px;
}
.city-ac-list {
  margin-top: 6px;
  background: var(--ac-list-bg);
  border: 1.5px solid var(--ac-border);
  border-radius: 12px;
  overflow: hidden;
  max-height: 270px;
  overflow-y: auto;
  box-shadow: 0 8px 22px rgba(15, 23, 42, 0.09);
}
.city-ac-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 9px 13px;
  cursor: pointer;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  transition: background 0.1s ease;
}
.city-ac-item:last-child {
  border-bottom: none;
}
.city-ac-item:hover,
.city-ac-item.active {
  background: var(--ac-hover);
}
.city-ac-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.city-ac-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--ac-text);
}
.city-ac-sub {
  font-size: 12px;
  color: var(--ac-muted);
}
.city-ac-coords {
  font-size: 11.5px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 999px;
  background: var(--ac-badge-bg);
  color: var(--ac-badge-text);
  white-space: nowrap;
}
"""

_CITY_AC_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const wrap = parentElement.querySelector('.city-ac-wrap');
  const input = parentElement.querySelector('.city-ac-input');
  const clearBtn = parentElement.querySelector('.city-ac-clear');
  const statusEl = parentElement.querySelector('.city-ac-status');
  const listEl = parentElement.querySelector('.city-ac-list');
  if (!wrap || !input || !listEl) return;

  const cfgData = data || {};
  wrap.classList.toggle('dark', Boolean(cfgData.dark));
  const offline = Array.isArray(cfgData.offline) ? cfgData.offline : [];

  if (!wrap._state) {
    wrap._state = { items: [], activeIdx: -1, timer: null, seq: 0, offline: offline };
  }
  wrap._state.offline = offline;

  const renderList = (items, note) => {
    const st = wrap._state;
    st.items = items;
    st.activeIdx = items.length ? 0 : -1;
    statusEl.textContent = note || '';
    listEl.innerHTML = '';
    if (!items.length) {
      listEl.style.display = 'none';
      return;
    }
    items.forEach((it, idx) => {
      const row = document.createElement('div');
      row.className = 'city-ac-item' + (idx === 0 ? ' active' : '');
      const main = document.createElement('div');
      main.className = 'city-ac-main';
      const nm = document.createElement('div');
      nm.className = 'city-ac-name';
      nm.textContent = it.name;
      const sub = document.createElement('div');
      sub.className = 'city-ac-sub';
      sub.textContent = it.sub || '';
      main.appendChild(nm);
      if (it.sub) main.appendChild(sub);

      const badge = document.createElement('span');
      badge.className = 'city-ac-coords';
      badge.textContent = `${Number(it.latitude).toFixed(3)}°, ${Number(it.longitude).toFixed(3)}°`;

      row.appendChild(main);
      row.appendChild(badge);
      row.addEventListener('mouseenter', () => {
        st.activeIdx = idx;
        updateActive();
      });
      row.addEventListener('mousedown', (e) => {
        e.preventDefault();
        pickItem(it);
      });
      listEl.appendChild(row);
    });
    listEl.style.display = 'block';
  };

  const updateActive = () => {
    const rows = listEl.querySelectorAll('.city-ac-item');
    rows.forEach((r, i) => r.classList.toggle('active', i === wrap._state.activeIdx));
  };

  const pickItem = (it) => {
    input.value = it.name;
    clearBtn.style.display = 'inline-block';
    listEl.style.display = 'none';
    statusEl.textContent = `Выбрано: ${it.name} — сохраняю координаты...`;
    setTriggerValue('picked', {
      name: it.name,
      latitude: Number(it.latitude),
      longitude: Number(it.longitude),
      ts: Date.now(),
    });
  };

  const matchOffline = (q) => {
    const ql = q.trim().toLowerCase();
    const list = wrap._state.offline || [];
    if (!ql) {
      return list.slice(0, 6).map((c) => ({
        name: c.name,
        sub: 'Беларусь (офлайн-список)',
        latitude: c.latitude,
        longitude: c.longitude,
      }));
    }
    const starts = [];
    const contains = [];
    for (const c of list) {
      const nl = c.name.toLowerCase();
      if (nl.startsWith(ql)) starts.push(c);
      else if (nl.includes(ql)) contains.push(c);
    }
    return [...starts, ...contains].slice(0, 6).map((c) => ({
      name: c.name,
      sub: 'Беларусь (офлайн-список)',
      latitude: c.latitude,
      longitude: c.longitude,
    }));
  };

  const doSearch = (q) => {
    const st = wrap._state;
    const trimmed = q.trim();
    clearBtn.style.display = trimmed ? 'inline-block' : 'none';
    const localHits = matchOffline(trimmed);

    if (!trimmed) {
      renderList(localHits, 'Популярные города Беларуси — или начните вводить любой населённый пункт:');
      return;
    }
    if (trimmed.length < 2) {
      renderList(localHits, localHits.length ? 'Подсказки из базы Беларуси — введите ещё букву для поиска по всем деревням:' : 'Введите хотя бы 2 буквы...');
      return;
    }

    renderList(localHits, 'Ищу все населённые пункты по мере ввода...');
    clearTimeout(st.timer);
    const mySeq = ++st.seq;
    st.timer = setTimeout(async () => {
      try {
        const url = `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(trimmed)}&count=8&language=ru&format=json`;
        const resp = await fetch(url);
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const payload = await resp.json();
        if (mySeq !== st.seq) return;
        const raw = Array.isArray(payload.results) ? payload.results : [];
        raw.sort((a, b) => {
          const aBy = a.country_code === 'BY' ? 0 : 1;
          const bBy = b.country_code === 'BY' ? 0 : 1;
          if (aBy !== bBy) return aBy - bBy;
          return (b.population || 0) - (a.population || 0);
        });
        const merged = [];
        const seen = new Set();
        for (const r of raw) {
          const lat = Math.round(Number(r.latitude) * 10000) / 10000;
          const lon = Math.round(Number(r.longitude) * 10000) / 10000;
          const key = `${r.name}_${lat.toFixed(2)}_${lon.toFixed(2)}`;
          if (seen.has(key)) continue;
          seen.add(key);
          const subParts = [r.admin1, r.country].filter(Boolean);
          merged.push({
            name: r.name,
            sub: subParts.join(', '),
            latitude: lat,
            longitude: lon,
          });
        }
        for (const loc of localHits) {
          const key = `${loc.name}_${Number(loc.latitude).toFixed(2)}_${Number(loc.longitude).toFixed(2)}`;
          if (!seen.has(key)) {
            seen.add(key);
            merged.push(loc);
          }
        }
        if (merged.length) {
          renderList(merged.slice(0, 7), 'Нажмите на нужный пункт (или ↑↓ и Enter) — координаты сохранятся сразу:');
        } else {
          renderList([], `По запросу «${trimmed}» ничего не найдено.`);
        }
      } catch (_err) {
        if (mySeq !== st.seq) return;
        renderList(localHits, localHits.length ? 'Офлайн-подсказки по Беларуси (нет связи с Open-Meteo):' : 'Нет сети для онлайн-поиска — выберите крупный город Беларуси.');
      }
    }, 220);
  };

  if (!wrap.dataset.bound) {
    wrap.dataset.bound = '1';
    input.addEventListener('focus', () => doSearch(input.value));
    input.addEventListener('input', () => doSearch(input.value));
    clearBtn.addEventListener('click', () => {
      input.value = '';
      input.focus();
      doSearch('');
    });
    input.addEventListener('keydown', (e) => {
      const st = wrap._state;
      if (!st.items.length) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        st.activeIdx = (st.activeIdx + 1) % st.items.length;
        updateActive();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        st.activeIdx = (st.activeIdx - 1 + st.items.length) % st.items.length;
        updateActive();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const chosen = st.items[st.activeIdx >= 0 ? st.activeIdx : 0];
        if (chosen) pickItem(chosen);
      } else if (e.key === 'Escape') {
        listEl.style.display = 'none';
      }
    });
  }
}
"""

_CITY_AUTOCOMPLETE = st.components.v2.component(
    "birdfeeder_city_autocomplete",
    html=_CITY_AC_HTML,
    css=_CITY_AC_CSS,
    js=_CITY_AC_JS,
)

_MJPEG_HTML = """
<div class="mjpeg-box">
  <div class="mjpeg-wait">📡 Подключаюсь к живому видеопотоку...</div>
  <img class="mjpeg-img" alt="" />
</div>
"""

_MJPEG_CSS = """
.mjpeg-box {
  position: relative;
  width: 100%;
  min-height: 190px;
  border-radius: 16px;
  overflow: hidden;
  background: #0F172A;
  border: 1.5px solid rgba(148, 163, 184, 0.28);
  display: flex;
  align-items: center;
  justify-content: center;
}
.mjpeg-wait {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #CBD5E1;
  font-family: "Segoe UI", system-ui, sans-serif;
  font-size: 14.5px;
  font-weight: 500;
  pointer-events: none;
}
.mjpeg-img {
  width: 100%;
  max-height: 70vh;
  object-fit: contain;
  display: block;
  opacity: 0;
  transition: opacity 0.2s ease;
}
.mjpeg-img.ready {
  opacity: 1;
}
"""

_MJPEG_JS = """
export default function(component) {
  const { data, parentElement } = component;
  const img = parentElement.querySelector('.mjpeg-img');
  const wait = parentElement.querySelector('.mjpeg-wait');
  if (!img || !wait) return;

  const baseUrl = (data && data.url) ? String(data.url) : '';
  const maxH = (data && data.maxHeight) ? String(data.maxHeight) : '70vh';
  img.style.maxHeight = maxH;
  if (!baseUrl) return;

  if (img._retryTimer) {
    clearTimeout(img._retryTimer);
    img._retryTimer = null;
  }

  const connect = () => {
    const sep = baseUrl.includes('?') ? '&' : '?';
    img.src = `${baseUrl}${sep}t=${Date.now()}`;
  };

  if (!img.dataset.bound) {
    img.dataset.bound = '1';
    img.addEventListener('load', () => {
      img.classList.add('ready');
      wait.style.display = 'none';
    });
    img.addEventListener('error', () => {
      img.classList.remove('ready');
      wait.style.display = 'flex';
      wait.textContent = '📡 Жду запуска видеопотока с камеры...';
      if (img._retryTimer) clearTimeout(img._retryTimer);
      img._retryTimer = setTimeout(connect, 1000);
    });
  }

  if (img.dataset.baseUrl !== baseUrl || !img.classList.contains('ready')) {
    img.dataset.baseUrl = baseUrl;
    connect();
  }
}
"""

_LIVE_MJPEG_VIEWER = st.components.v2.component(
    "birdfeeder_mjpeg_viewer",
    html=_MJPEG_HTML,
    css=_MJPEG_CSS,
    js=_MJPEG_JS,
)


def inject_theme_css(dark: bool) -> None:
    if dark:
        v = {
            "app_bg": "#0B0F17",
            "sidebar_bg": "#0F141F",
            "sidebar_border": "#1E293B",
            "card_bg": "#111827",
            "card_border": "#1F2937",
            "card_hover_border": "#334155",
            "card_shadow": "rgba(0, 0, 0, 0.32)",
            "text_main": "#F8FAFC",
            "text_sub": "#CBD5E1",
            "text_muted": "#94A3B8",
            "hero_bg": "#111827",
            "hero_border": "#1F2937",
            "kicker": "#4ADE80",
            "accent": "#22C55E",
            "tab_list_bg": "#0F141F",
            "tab_hover_bg": "#1E293B",
            "tab_active_bg": "#1B2638",
            "tab_active_text": "#F8FAFC",
            "tab_active_border": "#334155",
            "story_bg": "#111827",
            "story_border": "#1F2937",
            "solar_track": "#1E293B",
            "solar_dawn": "#334155",
            "solar_day": "rgba(245, 158, 11, 0.28)",
            "solar_now": "#F8FAFC",
            "welcome_bg": "#111827",
            "welcome_border": "#263449",
            "step_bg": "#0F141F",
            "step_border": "#1F2937",
            "guide_bg": "#111827",
            "guide_border": "#1F2937",
            "pill_gray_bg": "#182132",
            "pill_gray_text": "#94A3B8",
            "pill_gray_border": "#283548",
            "pill_green_bg": "rgba(34, 197, 94, 0.12)",
            "pill_green_text": "#4ADE80",
            "pill_green_border": "rgba(34, 197, 94, 0.35)",
            "pill_amber_bg": "rgba(245, 158, 11, 0.12)",
            "pill_amber_text": "#FBBF24",
            "pill_amber_border": "rgba(245, 158, 11, 0.35)",
            "input_bg": "#0F141F",
            "visit_accent": "#4ADE80",
        }
    else:
        v = {
            "app_bg": "#F7F8FA",
            "sidebar_bg": "#FFFFFF",
            "sidebar_border": "#E2E8F0",
            "card_bg": "#FFFFFF",
            "card_border": "#E2E8F0",
            "card_hover_border": "#CBD5E1",
            "card_shadow": "rgba(15, 23, 42, 0.04)",
            "text_main": "#0F172A",
            "text_sub": "#334155",
            "text_muted": "#64748B",
            "hero_bg": "#FFFFFF",
            "hero_border": "#E2E8F0",
            "kicker": "#15803D",
            "accent": "#15803D",
            "tab_list_bg": "#F1F5F9",
            "tab_hover_bg": "#E2E8F0",
            "tab_active_bg": "#FFFFFF",
            "tab_active_text": "#0F172A",
            "tab_active_border": "#CBD5E1",
            "story_bg": "#FFFFFF",
            "story_border": "#E2E8F0",
            "solar_track": "#E2E8F0",
            "solar_dawn": "#CBD5E1",
            "solar_day": "#FDE68A",
            "solar_now": "#0F172A",
            "welcome_bg": "#FFFFFF",
            "welcome_border": "#CBD5E1",
            "step_bg": "#F8FAFC",
            "step_border": "#E2E8F0",
            "guide_bg": "#FFFFFF",
            "guide_border": "#E2E8F0",
            "pill_gray_bg": "#F8FAFC",
            "pill_gray_text": "#475569",
            "pill_gray_border": "#CBD5E1",
            "pill_green_bg": "#F0FDF4",
            "pill_green_text": "#166534",
            "pill_green_border": "#BBF7D0",
            "pill_amber_bg": "#FFFBEB",
            "pill_amber_text": "#92400E",
            "pill_amber_border": "#FDE68A",
            "input_bg": "#FFFFFF",
            "visit_accent": "#15803D",
        }

    dark_native_overrides = (
        f"""
        .stApp {{ background-color: {v['app_bg']} !important; color: {v['text_main']} !important; }}
        .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp span[data-testid="stWidgetLabel"] {{ color: {v['text_main']} !important; }}
        .stApp small, .stApp [data-testid="stCaptionContainer"] p {{ color: {v['text_muted']} !important; }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
          background: {v['card_bg']} !important;
          border-color: {v['card_border']} !important;
          border-radius: 12px !important;
        }}
        div[data-testid="stExpander"],
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary:hover {{
          background-color: {v['card_bg']} !important;
          border-color: {v['card_border']} !important;
          border-radius: 10px !important;
          color: {v['text_main']} !important;
        }}
        div[data-testid="stExpander"] summary p,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary svg {{
          color: {v['text_main']} !important;
          fill: {v['text_main']} !important;
        }}
        input, textarea {{
          background-color: {v['input_bg']} !important;
          color: {v['text_main']} !important;
          border-color: {v['card_border']} !important;
          border-radius: 8px !important;
        }}
        div[data-baseweb="select"] {{
          background-color: {v['input_bg']} !important;
          border: 1px solid {v['card_border']} !important;
          border-radius: 8px !important;
          overflow: hidden !important;
          min-height: 40px !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        div[data-baseweb="select"] * {{
          background-color: transparent !important;
          border-color: transparent !important;
          box-shadow: none !important;
          color: {v['text_main']} !important;
        }}
        div[data-baseweb="select"] svg,
        [data-testid="stTooltipIcon"] svg {{
          fill: {v['text_muted']} !important;
          color: {v['text_muted']} !important;
          stroke: {v['text_muted']} !important;
        }}
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"],
        li[role="option"] {{
          background-color: {v['card_bg']} !important;
          color: {v['text_main']} !important;
        }}
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {{
          background-color: {v['tab_hover_bg']} !important;
          color: #4ADE80 !important;
        }}
        div.stButton > button[kind="secondary"] {{
          background: {v['card_bg']} !important;
          color: {v['text_main']} !important;
          border: 1px solid {v['card_border']} !important;
        }}
        div.stButton > button[kind="secondary"]:hover {{
          border-color: {v['card_hover_border']} !important;
          background: {v['tab_hover_bg']} !important;
        }}
        div[data-testid="stAlert"],
        div[data-testid="stAlertContainer"],
        div[data-testid="stAlert"] > div,
        div[role="alert"] {{
          background-color: #131E30 !important;
          color: {v['text_main']} !important;
          border: 1px solid #24344D !important;
          border-radius: 10px !important;
        }}
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] span,
        div[role="alert"] p,
        div[role="alert"] span {{
          color: {v['text_main']} !important;
        }}
        """
        if dark
        else f"""
        .stApp {{ background-color: {v['app_bg']} !important; color: {v['text_main']} !important; }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
          background: {v['card_bg']} !important;
          border-color: {v['card_border']} !important;
          border-radius: 12px !important;
        }}
        div[data-testid="stExpander"] {{
          background: {v['card_bg']} !important;
          border-color: {v['card_border']} !important;
          border-radius: 10px !important;
        }}
        """
    )

    css = f"""
    <style>
      @keyframes pulseWarm {{
        0%   {{ box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.42); }}
        70%  {{ box-shadow: 0 0 0 7px rgba(22, 163, 74, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }}
      }}
      @keyframes spinRefresh {{
        from {{ transform: rotate(0deg); }}
        to   {{ transform: rotate(360deg); }}
      }}
      .st-key-hero_refresh button span,
      .st-key-sidebar_refresh button span {{
        display: inline-flex !important;
        transition: transform 0.35s ease;
      }}
      .st-key-hero_refresh button:hover span,
      .st-key-sidebar_refresh button:hover span {{
        transform: rotate(180deg);
      }}
      .stApp:has([data-testid="stStatusWidget"]) .st-key-hero_refresh button span,
      .stApp:has([data-testid="stStatusWidget"]) .st-key-sidebar_refresh button span,
      .st-key-hero_refresh button:active span,
      .st-key-sidebar_refresh button:active span {{
        animation: spinRefresh 0.75s linear infinite !important;
      }}

      html, body, [class*="css"] {{
        font-family: "Inter", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif;
        -webkit-font-smoothing: antialiased;
      }}

      header[data-testid="stHeader"] {{
        background: transparent !important;
        overflow: visible !important;
        transform: none !important;
        pointer-events: none !important;
      }}
      .stAppDeployButton, [data-testid="stAppDeployButton"],
      [data-testid="stMainMenu"], #MainMenu, [data-testid="stDecoration"] {{ display: none !important; }}
      [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] {{
        position: fixed !important;
        left: 0 !important;
        top: 50% !important;
        transform: translateY(-50%) !important;
        z-index: 999995 !important;
        margin: 0 !important;
        padding: 0 !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
      }}
      button[data-testid="stExpandSidebarButton"],
      [data-testid="stExpandSidebarButton"] button,
      [data-testid="collapsedControl"] button {{
        width: 24px !important;
        min-width: 24px !important;
        height: 48px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        border-radius: 0 8px 8px 0 !important;
        background: {v['card_bg']} !important;
        border: 1px solid {v['sidebar_border']} !important;
        border-left: none !important;
        box-shadow: 2px 1px 6px {v['card_shadow']} !important;
        color: {v['text_muted']} !important;
        transition: width 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
      }}
      button[data-testid="stExpandSidebarButton"]:hover,
      [data-testid="stExpandSidebarButton"] button:hover,
      [data-testid="collapsedControl"] button:hover {{
        width: 28px !important;
        color: {v['text_main']} !important;
        border-color: {v['card_hover_border']} !important;
      }}

      .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem;
        max-width: 1320px;
      }}

      {dark_native_overrides}

      section[data-testid="stSidebar"] {{
        background: {v['sidebar_bg']} !important;
        border-right: 1px solid {v['sidebar_border']} !important;
        overflow: visible !important;
        z-index: 999990 !important;
      }}
      section[data-testid="stSidebar"] > div:first-child {{
        overflow: visible !important;
      }}
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        position: relative !important;
        overflow: visible !important;
      }}
      section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
        position: static !important;
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: visible !important;
      }}
      section[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarCollapseButton"],
      section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {{
        position: absolute !important;
        left: calc(100% - 1px) !important;
        right: auto !important;
        top: 50% !important;
        transform: translateY(-50%) !important;
        z-index: 999995 !important;
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        opacity: 1 !important;
        visibility: visible !important;
        pointer-events: auto !important;
      }}
      section[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarCollapseButton"] {{
        display: none !important;
      }}
      section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {{
        width: 22px !important;
        min-width: 22px !important;
        height: 48px !important;
        padding: 0 !important;
        opacity: 1 !important;
        visibility: visible !important;
        pointer-events: auto !important;
        border-radius: 0 8px 8px 0 !important;
        background: {v['card_bg']} !important;
        border: 1px solid {v['sidebar_border']} !important;
        border-left: none !important;
        box-shadow: 2px 1px 6px {v['card_shadow']} !important;
        color: {v['text_muted']} !important;
        transition: width 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
      }}
      section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {{
        width: 26px !important;
        color: {v['text_main']} !important;
        border-color: {v['card_hover_border']} !important;
      }}
      section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding-top: 0.9rem !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
      }}
      section[data-testid="stSidebar"] h3 {{
        padding-top: 0 !important;
        margin-top: 0 !important;
        font-size: 1.08rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.015em !important;
      }}
      section[data-testid="stSidebar"] hr {{
        margin: 0.55rem 0 0.8rem 0 !important;
        border-color: {v['sidebar_border']} !important;
      }}

      .hero-card {{
        position: relative;
        background: {v['hero_bg']};
        border: 1px solid {v['hero_border']};
        border-radius: 14px;
        padding: 15px 20px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        box-shadow: 0 1px 3px {v['card_shadow']};
      }}
      .hero-left {{
        display: flex;
        align-items: center;
        gap: 14px;
      }}
      .hero-bird {{
        flex-shrink: 0;
        display: flex;
        align-items: center;
      }}
      .hero-kicker {{
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {v['kicker']};
        margin-bottom: 2px;
      }}
      .hero-title {{
        font-size: 1.42rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {v['text_main']};
        line-height: 1.18;
      }}
      .hero-sub {{
        font-size: 0.88rem;
        color: {v['text_muted']};
        margin-top: 3px;
        max-width: 620px;
      }}

      .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 13px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
        letter-spacing: -0.005em;
      }}
      .status-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
      .pill-green {{ background: {v['pill_green_bg']}; color: {v['pill_green_text']}; border: 1px solid {v['pill_green_border']}; }}
      .pill-green .status-dot {{ background: #22C55E; animation: pulseWarm 2s infinite; }}
      .pill-amber {{ background: {v['pill_amber_bg']}; color: {v['pill_amber_text']}; border: 1px solid {v['pill_amber_border']}; }}
      .pill-amber .status-dot {{ background: #F59E0B; }}
      .pill-gray  {{ background: {v['pill_gray_bg']}; color: {v['pill_gray_text']}; border: 1px solid {v['pill_gray_border']}; }}
      .pill-gray .status-dot {{ background: #94A3B8; }}

      div[role="tablist"] {{
        width: fit-content !important;
        max-width: 100% !important;
        gap: 3px !important;
        background: {v['tab_list_bg']} !important;
        padding: 4px !important;
        border-radius: 11px !important;
        border: 1px solid {v['card_border']} !important;
        box-shadow: none !important;
        margin-bottom: 14px !important;
      }}
      div[role="tablist"]::after,
      div[role="tablist"]::before {{
        display: none !important;
        content: none !important;
      }}
      div[role="tab"][data-testid="stTab"],
      button[role="tab"] {{
        position: relative !important;
        height: auto !important;
        min-height: 34px !important;
        padding: 6px 13px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        color: {v['text_muted']} !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        cursor: pointer !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease !important;
      }}
      div[role="tab"][data-testid="stTab"]:hover,
      button[role="tab"]:hover {{
        background: {v['tab_hover_bg']} !important;
        color: {v['text_main']} !important;
      }}
      div[role="tab"][data-testid="stTab"][aria-selected="true"],
      div[role="tab"][data-testid="stTab"][data-selected="true"],
      button[role="tab"][aria-selected="true"] {{
        background: {v['tab_active_bg']} !important;
        color: {v['tab_active_text']} !important;
        border: 1px solid {v['tab_active_border']} !important;
        box-shadow: 0 1px 3px {v['card_shadow']} !important;
      }}
      div[role="tab"][data-testid="stTab"] p,
      button[role="tab"] p {{
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        line-height: 1.25 !important;
        padding: 0 !important;
        margin: 0 !important;
        color: inherit !important;
        white-space: nowrap !important;
      }}
      .react-aria-SelectionIndicator,
      div[data-baseweb="tab-highlight"],
      div[data-baseweb="tab-border"] {{
        display: none !important;
        height: 0 !important;
        opacity: 0 !important;
      }}

      .story-card {{
        background: {v['story_bg']};
        border: 1px solid {v['story_border']};
        border-left: 3px solid {v['accent']};
        border-radius: 10px;
        padding: 14px 18px;
        margin: 4px 0 14px 0;
        color: {v['text_sub']};
        font-size: 0.92rem;
        line-height: 1.55;
        box-shadow: 0 1px 2px {v['card_shadow']};
      }}
      .story-card b {{ color: {v['text_main']}; }}

      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin: 8px 0 16px 0;
      }}
      .kpi-grid-side {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin: 0 0 10px 0;
      }}
      .kpi-grid-side .kpi-card {{
        padding: 10px 11px;
        border-radius: 10px;
      }}
      .kpi-grid-side .kpi-head {{
        font-size: 0.69rem;
        gap: 4px;
      }}
      .kpi-grid-side .kpi-icon {{
        font-size: 0.80rem;
      }}
      .kpi-grid-side .kpi-value {{
        font-size: 1.24rem;
        margin-top: 4px;
      }}
      .kpi-grid-side .kpi-foot {{
        font-size: 0.70rem;
        line-height: 1.25;
        margin-top: 2px;
      }}
      @media (max-width: 900px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      .kpi-card {{
        background: {v['card_bg']};
        border: 1px solid {v['card_border']};
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px {v['card_shadow']};
        transition: border-color 0.15s ease;
      }}
      .kpi-card:hover {{
        border-color: {v['card_hover_border']};
      }}
      .kpi-head {{
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.74rem;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: {v['text_muted']};
        font-weight: 600;
      }}
      .kpi-icon {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.90rem;
        background: transparent;
      }}
      .kpi-value {{
        font-size: 1.68rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        font-variant-numeric: tabular-nums;
        color: {v['text_main']};
        margin-top: 6px;
        line-height: 1.15;
      }}
      .kpi-foot {{
        font-size: 0.80rem;
        color: {v['text_muted']};
        margin-top: 4px;
      }}

      .solar-box {{
        background: {v['card_bg']};
        border: 1px solid {v['card_border']};
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px {v['card_shadow']};
      }}
      .solar-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
        font-size: 0.87rem;
        color: {v['text_sub']};
        font-variant-numeric: tabular-nums;
      }}
      .solar-track {{
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: {v['solar_track']};
        overflow: hidden;
      }}
      .solar-seg {{ position: absolute; top: 0; bottom: 0; }}
      .solar-dawn-seg {{ background: {v['solar_dawn']}; }}
      .solar-day-seg {{ background: {v['solar_day']}; }}
      .solar-now-seg {{ background: {v['solar_now']}; }}
      .solar-labels {{
        display: flex;
        justify-content: space-between;
        margin-top: 7px;
        font-size: 0.75rem;
        color: {v['text_muted']};
        font-weight: 500;
        font-variant-numeric: tabular-nums;
      }}

      .welcome-cam {{
        background: {v['welcome_bg']};
        border: 1px dashed {v['welcome_border']};
        border-radius: 14px;
        padding: 28px 24px;
        text-align: center;
        min-height: 320px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
      }}
      .welcome-title {{
        font-size: 1.22rem;
        font-weight: 700;
        color: {v['text_main']};
        margin: 12px 0 6px 0;
      }}
      .welcome-sub {{
        font-size: 0.90rem;
        color: {v['text_muted']};
        max-width: 460px;
        margin-bottom: 18px;
        line-height: 1.5;
      }}
      .step-pills {{
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        justify-content: center;
      }}
      .step-pill {{
        background: {v['step_bg']};
        border: 1px solid {v['step_border']};
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 0.84rem;
        font-weight: 600;
        color: {v['text_sub']};
      }}

      .sp-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
      }}
      .sp-title {{
        font-size: 1.24rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: {v['text_main']};
        line-height: 1.2;
      }}
      .sp-sub {{
        font-size: 0.83rem;
        color: {v['text_muted']};
        margin-top: 2px;
      }}
      .sp-sub em {{
        font-style: italic;
      }}
      .sp-badge {{
        display: inline-flex;
        align-items: center;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: {v['pill_green_bg']};
        color: {v['pill_green_text']};
        border: 1px solid {v['pill_green_border']};
        white-space: nowrap;
      }}
      .sp-stats-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px;
        margin: 0 0 14px 0;
      }}
      .sp-stat {{
        background: {v['step_bg']};
        border: 1px solid {v['card_border']};
        border-radius: 9px;
        padding: 9px 11px;
      }}
      .sp-stat-lbl {{
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {v['text_muted']};
      }}
      .sp-stat-val {{
        font-size: 1.12rem;
        font-weight: 700;
        color: {v['text_main']};
        font-variant-numeric: tabular-nums;
        margin-top: 2px;
        line-height: 1.2;
      }}
      .sp-facts {{
        display: flex;
        flex-direction: column;
        gap: 8px;
        margin-bottom: 12px;
      }}
      .sp-fact-item {{
        font-size: 0.89rem;
        line-height: 1.5;
        color: {v['text_sub']};
      }}
      .sp-fact-k {{
        font-weight: 700;
        color: {v['text_main']};
      }}

      .visit-card {{
        background: {v['card_bg']};
        border: 1px solid {v['card_border']};
        border-left: 3px solid {v['accent']};
        border-radius: 10px;
        padding: 10px 13px;
        margin-bottom: 8px;
      }}
      .visit-top {{
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: {v['text_main']};
      }}
      .visit-birds {{ color: {v['visit_accent']}; }}
      .visit-meta {{
        font-size: 0.78rem;
        color: {v['text_muted']};
        margin-top: 3px;
      }}

      .guide-card {{
        background: {v['guide_bg']};
        border: 1px solid {v['guide_border']};
        border-left: 3px solid {v['accent']};
        border-radius: 10px;
        padding: 11px 13px;
        font-size: 0.82rem;
        color: {v['text_sub']};
        line-height: 1.5;
      }}
      .guide-card b {{ color: {v['text_main']}; }}
      .food-card {{
        background: {v['card_bg']};
        border: 1px solid {v['card_border']};
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 10px;
      }}
      .food-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.78rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: {v['text_main']};
        margin-bottom: 7px;
      }}
      .food-track {{
        height: 7px;
        border-radius: 999px;
        background: {v['solar_track']};
        overflow: hidden;
      }}
      .food-fill {{
        height: 100%;
        border-radius: 999px;
        transition: width 0.35s ease;
      }}
      .food-sub {{
        font-size: 0.73rem;
        color: {v['text_muted']};
        margin-top: 6px;
      }}

      div.stButton > button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        min-height: 38px !important;
        padding-top: 0.35rem !important;
        padding-bottom: 0.35rem !important;
      }}

      /* Мобильная полоска ключевых цифр под видео (на ПК скрыта — там открыт сайдбар) */
      .mobile-kpi-strip {{
        display: none;
      }}

      /* ── Адаптивная мобильная вёрстка (телефоны и узкие экраны <= 768px) ── */
      @media (max-width: 768px) {{
        header[data-testid="stHeader"] {{
          height: 0 !important;
          min-height: 0 !important;
        }}
        .block-container,
        [data-testid="stMainBlockContainer"] {{
          padding-top: 0.75rem !important;
          padding-left: 0.65rem !important;
          padding-right: 0.65rem !important;
          padding-bottom: 1.5rem !important;
        }}

        /* Компактная строгая шапка на мобильных (в 1 строку) */
        .hero-card {{
          padding: 10px 13px !important;
          border-radius: 12px !important;
          margin-bottom: 8px !important;
          gap: 8px !important;
          flex-direction: row !important;
          justify-content: space-between !important;
          align-items: center !important;
          flex-wrap: nowrap !important;
        }}
        .hero-left {{
          gap: 9px !important;
          min-width: 0 !important;
          flex: 1 1 auto !important;
          width: auto !important;
        }}
        .hero-bird svg {{
          width: 32px !important;
          height: 32px !important;
        }}
        .hero-kicker, .hero-sub {{
          display: none !important;
        }}
        .hero-title {{
          font-size: 1.04rem !important;
          line-height: 1.15 !important;
          margin: 0 !important;
        }}
        .status-pill {{
          font-size: 0.72rem !important;
          padding: 4px 9px !important;
          white-space: nowrap !important;
        }}

        /* Вкладки в одну прокручиваемую горизонтальную строку */
        div[role="tablist"] {{
          width: 100% !important;
          flex-wrap: nowrap !important;
          overflow-x: auto !important;
          gap: 4px !important;
          padding: 4px !important;
          margin-bottom: 10px !important;
          -webkit-overflow-scrolling: touch;
          scrollbar-width: none;
        }}
        div[role="tablist"]::-webkit-scrollbar {{
          display: none;
        }}
        div[role="tab"][data-testid="stTab"],
        button[role="tab"] {{
          min-height: 32px !important;
          padding: 6px 13px !important;
          white-space: nowrap !important;
          flex: 0 0 auto !important;
        }}
        div[role="tab"][data-testid="stTab"] p,
        button[role="tab"] p {{
          font-size: 0.83rem !important;
        }}

        /* Компактная мобильная панель метрик прямо под видео */
        .sp-stats-grid {{
          grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        }}
        .mobile-kpi-strip {{
          display: grid !important;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 6px;
          margin: 8px 0 10px 0;
        }}
        .m-kpi {{
          background: {v['card_bg']};
          border: 1.2px solid {v['card_border']};
          border-radius: 12px;
          padding: 7px 6px;
          text-align: center;
          box-shadow: 0 3px 10px {v['card_shadow']};
        }}
        .m-kpi-lbl {{
          font-size: 0.67rem;
          color: {v['text_muted']};
          font-weight: 700;
          white-space: nowrap;
        }}
        .m-kpi-val {{
          font-size: 1.02rem;
          font-weight: 800;
          color: {v['text_main']};
          margin-top: 2px;
        }}

        .solar-box {{
          padding: 10px 12px !important;
          border-radius: 14px !important;
          margin-bottom: 10px !important;
        }}
        .solar-header {{
          font-size: 0.80rem !important;
          gap: 4px !important;
        }}

        /* Возвращаем кнопку закрытия сайдбара внутрь шторки, чтобы на телефоне она не уезжала за край */
        section[data-testid="stSidebar"] {{
          overflow: hidden !important;
        }}
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
          overflow: auto !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
          position: relative !important;
          height: 2.8rem !important;
          min-height: 2.8rem !important;
          padding: 0.45rem 0.8rem !important;
          display: flex !important;
          justify-content: flex-end !important;
          align-items: center !important;
        }}
        section[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarCollapseButton"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {{
          position: static !important;
          left: auto !important;
          top: auto !important;
          transform: none !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {{
          width: 38px !important;
          min-width: 38px !important;
          height: 36px !important;
          border-radius: 10px !important;
          border: 1px solid {v['sidebar_border']} !important;
          box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
          padding-top: 0.2rem !important;
        }}
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def plotly_theme_kwargs(dark: bool) -> dict[str, Any]:
    if dark:
        return {
            "template": "plotly_dark",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "#111827",
            "font": dict(color="#E2E8F0", family="Inter, Segoe UI, sans-serif"),
        }
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#FFFFFF",
        "font": dict(color="#0F172A", family="Inter, Segoe UI, sans-serif"),
    }


BIRD_SVG_SMALL = (
    '<svg width="42" height="42" viewBox="0 0 42 42" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="42" height="42" rx="10" fill="#15803D"/>'
    '<path d="M12 27C15 27 21 25.5 25 21.5C27.5 19 28.5 16.5 29.5 15.5L32.5 15L30.2 17.6C29.4 22.8 25.2 28.5 17 29.5L11.5 30L14 27.8C13 27.6 12.4 27.3 12 27Z" fill="#FFFFFF"/>'
    '<path d="M13 24C14.5 18 19.5 14 25.5 14.5C23.5 17.8 19.5 21.8 13 24Z" fill="#BBF7D0"/>'
    '<circle cx="27.2" cy="16.2" r="1.15" fill="#0F172A"/>'
    "</svg>"
)
BIRD_SVG_BIG = BIRD_SVG_SMALL.replace('width="42" height="42"', 'width="64" height="64"')

CAT_SVG_SMALL = (
    '<svg width="42" height="42" viewBox="0 0 42 42" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="42" height="42" rx="10" fill="#334155"/>'
    '<path d="M13 18L11.5 11.5L17.5 15.2C19.6 14.5 22.4 14.5 24.5 15.2L30.5 11.5L29 18C30.3 19.8 31 22 31 24.2C31 28.8 26.5 31.5 21 31.5C15.5 31.5 11 28.8 11 24.2C11 22 11.7 19.8 13 18Z" fill="#FFFFFF"/>'
    '<circle cx="17.5" cy="22.5" r="1.4" fill="#0F172A"/>'
    '<circle cx="24.5" cy="22.5" r="1.4" fill="#0F172A"/>'
    '<path d="M19.5 25.8H22.5L21 27.3L19.5 25.8Z" fill="#64748B"/>'
    "</svg>"
)
CAT_SVG_BIG = CAT_SVG_SMALL.replace('width="42" height="42"', 'width="64" height="64"')


def get_greeting() -> str:
    h = datetime.now().hour
    if 5 <= h < 12:
        return "☀️ Доброе утро!"
    if 12 <= h < 18:
        return "🌤️ Добрый день!"
    if 18 <= h < 23:
        return "🌇 Добрый вечер!"
    return "🌙 Тихой зимней ночи!"


def kpi_cards(items: list[tuple[str, str, str, str, str]], compact: bool = False) -> None:
    cards_html = []
    for icon, label, value, foot, _bg in items:
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-head"><span class="kpi-icon">{icon}</span>{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot">{foot}</div>'
            f"</div>"
        )
    cls = "kpi-grid-side" if compact else "kpi-grid"
    st.markdown(f'<div class="{cls}">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_solar_bar(cfg: dict[str, Any], first_h: float | None, last_h: float | None, ref_date: str) -> None:
    sun_df = compute_sun_table([ref_date], cfg)
    s = sun_df.iloc[0]
    min_h, max_h = 6.0, 20.0

    def pct(h: float) -> float:
        return max(0.0, min(100.0, (h - min_h) / (max_h - min_h) * 100.0))

    dawn_l, dusk_r = pct(s["dawn_h"]), pct(s["dusk_h"])
    rise_l, set_r = pct(s["sunrise_h"]), pct(s["sunset_h"])

    bird_seg = ""
    bird_text = "Ждём первого пернатого гостя"
    if first_h is not None and last_h is not None:
        b_l, b_r = pct(first_h), pct(last_h)
        bird_seg = (
            f'<div class="solar-seg" style="left:{b_l:.2f}%;width:{max(1.5, b_r-b_l):.2f}%;'
            f'background:#15803D;top:2px;bottom:2px;border-radius:999px;"></div>'
        )
        bird_text = f"Гости кормились с <b>{hours_to_hhmm(first_h)}</b> до <b>{hours_to_hhmm(last_h)}</b> ({int(round((last_h-first_h)*60))} мин)"

    now = datetime.now()
    now_h = now.hour + now.minute / 60.0
    now_mark = ""
    if min_h <= now_h <= max_h:
        now_mark = f'<div class="solar-seg solar-now-seg" style="left:{pct(now_h):.2f}%;width:3px;border-radius:2px;"></div>'

    html = (
        '<div class="solar-box">'
        '<div class="solar-header">'
        f'<div>☀️ <b>Световой день ({cfg["city"]}, {ref_date})</b> · восход в <b>{hours_to_hhmm(s["sunrise_h"])}</b>, закат в <b>{hours_to_hhmm(s["sunset_h"])}</b></div>'
        f"<div>🐦 {bird_text}</div>"
        "</div>"
        '<div class="solar-track">'
        f'<div class="solar-seg solar-dawn-seg" style="left:{dawn_l:.2f}%;width:{max(0, dusk_r-dawn_l):.2f}%;"></div>'
        f'<div class="solar-seg solar-day-seg" style="left:{rise_l:.2f}%;width:{max(0, set_r-rise_l):.2f}%;"></div>'
        f"{bird_seg}{now_mark}"
        "</div>"
        '<div class="solar-labels">'
        "<span>06:00</span><span>08:00</span><span>10:00</span><span>12:00</span><span>14:00</span><span>16:00</span><span>18:00</span><span>20:00</span>"
        "</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def read_live_status() -> dict[str, Any]:
    if not LIVE_STATUS_PATH.exists():
        return {"state": "offline"}
    try:
        return json.loads(LIVE_STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "offline"}


def format_offset(minutes: float) -> str:
    if pd.isna(minutes):
        return "—"
    sign = "+" if minutes >= 0 else ""
    return f"{sign}{minutes:.0f} мин"


def _is_public_stream_live(status: dict[str, Any]) -> bool:
    """Проверяет на публичном VPS, поступает ли сейчас живой видеопоток с домашней камеры."""
    if not IS_PUBLIC_SERVER:
        return is_monitor_running()
    try:
        import requests as _req

        r = _req.get(PUBLIC_RELAY_HEALTH_URL, timeout=0.35)
        if r.status_code == 200 and r.json().get("live"):
            return True
    except Exception:
        pass
    upd = str(status.get("updated_at", "") or "")
    st_val = str(status.get("state", "offline") or "offline")
    if upd and st_val not in ("sleeping", "stopped", "offline"):
        try:
            dt = datetime.strptime(upd, "%Y-%m-%d %H:%M:%S")
            if abs((datetime.now() - dt).total_seconds()) <= 45:
                return True
        except Exception:
            pass
    return False


def get_status_badge(status: dict[str, Any], mode: str = "bird") -> tuple[str, str]:
    proc_alive = _is_public_stream_live(status) if IS_PUBLIC_SERVER else is_monitor_running()
    state = status.get("state", "offline")
    if not proc_alive and state not in ("offline", "stopped", "sleeping"):
        state = "stopped"
    if mode == "cat":
        badge_map = {
            "bird_detected": ("Кот прямо сейчас в кадре!", "pill-green"),
            "visit_active": ("Кот отдыхает на полке", "pill-green"),
            "motion": ("Движение — смотрю кто пришёл...", "pill-amber"),
            "idle": ("Камера на посту · На полках тихо", "pill-green"),
            "sleeping": ("Станция спит по расписанию", "pill-gray"),
            "stopped": ("Наблюдение на паузе", "pill-gray"),
            "offline": ("Готово к запуску", "pill-gray"),
        }
    else:
        badge_map = {
            "bird_detected": ("Гость на кормушке", "pill-green"),
            "visit_active": ("Птица на кормушке", "pill-green"),
            "motion": ("Движение в кадре", "pill-amber"),
            "idle": ("В эфире · тихо", "pill-green"),
            "sleeping": ("Ожидание рассвета", "pill-gray"),
            "stopped": ("На паузе", "pill-gray"),
            "offline": ("Офлайн", "pill-gray"),
        }
    return badge_map.get(state, ("Неизвестно", "pill-gray"))


def render_hero(cfg: dict[str, Any], status: dict[str, Any], is_demo: bool, mode: str = "bird") -> None:
    label, css_cls = get_status_badge(status, mode=mode)
    running = (not IS_PUBLIC_SERVER) and is_monitor_running()
    if mode == "cat":
        mascot = CAT_SVG_SMALL
        kicker = "Режим «Коты» · Мониторинг"
        title = "Умная полка для котов"
        cat_names = ", ".join(cfg.get("custom_classes", {}).get("cat", ["Васька", "Мини", "Печенька"]))
        sub = f"Автоматическая фиксация визитов ({cat_names}) и распознавание питомцев."
    else:
        mascot = BIRD_SVG_SMALL
        kicker = f'{cfg["city"]} · Онлайн-наблюдение'
        title = "Умная кормушка"
        sub = "Автоматический учёт прилётов, определение видов и суточная активность зимующих птиц."

    if IS_PUBLIC_SERVER:
        html = (
            '<div class="hero-card">'
            + '<div class="hero-left">'
            + f'<div class="hero-bird">{mascot}</div>'
            + "<div>"
            + f'<div class="hero-kicker">{kicker}</div>'
            + f'<div class="hero-title">{title}</div>'
            + f'<div class="hero-sub">{sub}</div>'
            + "</div></div>"
            + f'<div><span class="status-pill {css_cls}"><span class="status-dot"></span>{label}</span></div>'
            + "</div>"
        )
        st.markdown(html, unsafe_allow_html=True)
        return

    with st.container(border=True):
        hc_left, hc_right = st.columns([2.7, 1.3], gap="medium", vertical_alignment="center")
        with hc_left:
            html_left = (
                '<div class="hero-left">'
                + f'<div class="hero-bird">{mascot}</div>'
                + "<div>"
                + f'<div class="hero-kicker">{kicker}</div>'
                + f'<div class="hero-title">{title}</div>'
                + f'<div class="hero-sub">{sub}</div>'
                + "</div></div>"
            )
            st.markdown(html_left, unsafe_allow_html=True)
        with hc_right:
            st.markdown(
                f'<div style="display:flex;justify-content:flex-end;margin-bottom:8px;">'
                f'<span class="status-pill {css_cls}"><span class="status-dot"></span>{label}</span></div>',
                unsafe_allow_html=True,
            )
            hb1, hb2, hb3 = st.columns([1.2, 1.0, 0.55])
            with hb1:
                if st.button("▶ Запустить", type="primary", disabled=running, width="stretch", key="hero_start"):
                    ok, msg = start_monitor(ignore_schedule=True, preview=False)
                    if ok:
                        st.toast(msg, icon="✅")
                        st.rerun()
                    else:
                        st.error(msg)
            with hb2:
                if st.button("⏸ Пауза", disabled=not running, width="stretch", key="hero_stop"):
                    ok, msg = stop_monitor()
                    if ok:
                        st.toast(msg, icon="🛑")
                        st.rerun()
                    else:
                        st.error(msg)
            with hb3:
                if st.button("", icon=":material/sync:", help="Обновить все данные, графики и очередь обучения", width="stretch", key="hero_refresh"):
                    st.session_state["just_refreshed"] = True
                    st.rerun()


def render_camera_setup_panel(cfg: dict[str, Any]) -> None:
    """Настройка камеры, рамки ROI и запись тестового клипа (живёт во вкладке «Настройки и журнал»)."""
    running = is_monitor_running()
    st.markdown("#### 📷 Камера, зона кормушки (ROI) и тестовый ролик")
    with st.container(border=True):
        if running:
            st.info("Чтобы искать камеры, двигать рамку или записать ролик, сначала нажмите «⏸ Пауза» в шапке сверху.")
        cam_feedback: tuple[str, str] | None = None
        col_cam1, col_cam2, col_cam3 = st.columns([1.4, 1.4, 1.6], vertical_alignment="bottom")
        with col_cam1:
            if st.button("🔍 Найти камеры", disabled=running, width="stretch"):
                cams = scan_cameras()
                st.session_state["found_cams"] = cams
                if cams:
                    cam_feedback = ("success", f"Найдены камеры: {cams} (подключённая USB обычно последняя)")
                else:
                    cam_feedback = ("warning", "Камеры не найдены. Проверьте USB-провод.")
        with col_cam2:
            found_cams = st.session_state.get("found_cams", [0, 1, 2])
            if int(cfg["camera_index"]) not in found_cams:
                found_cams = sorted(set(found_cams + [int(cfg["camera_index"])]))
            sel_cam = st.selectbox(
                "Выбрать камеру",
                found_cams,
                index=found_cams.index(int(cfg["camera_index"])),
                disabled=running,
            )
            if sel_cam != int(cfg["camera_index"]):
                cfg["camera_index"] = int(sel_cam)
                save_config(cfg)
                st.toast(f"Выбрана камера #{sel_cam}")
        with col_cam3:
            if st.button("📸 Сделать пробный снимок", disabled=running, width="stretch"):
                ok, msg = capture_calibration_frame(int(cfg["camera_index"]))
                cam_feedback = ("success" if ok else "error", msg)

        if cam_feedback:
            level, text = cam_feedback
            getattr(st, level)(text)

        st.markdown("**Где находится кормушка / полка?** Подвиньте ползунки так, чтобы зона наблюдения была в светлом зелёном окошке.")
        rx1, ry1, rx2, ry2 = [float(v) for v in cfg["roi"]]
        s1, s2 = st.columns(2)
        x_range = s1.slider("Слева – справа", 0.0, 1.0, (rx1, rx2), 0.01)
        y_range = s2.slider("Сверху – снизу", 0.0, 1.0, (ry1, ry2), 0.01)
        new_roi = [round(x_range[0], 3), round(y_range[0], 3), round(x_range[1], 3), round(y_range[1], 3)]

        prev_img = render_roi_preview(new_roi)
        if prev_img is not None:
            st.image(prev_img, caption="Светлый прямоугольник — зона наблюдения", width="stretch")
        else:
            st.caption("Нажмите «📸 Сделать пробный снимок», чтобы увидеть кадр и легко выставить рамку.")

        b_save, b_clip = st.columns(2)
        with b_save:
            if st.button("💾 Сохранить рамку", type="primary", width="stretch"):
                cfg["roi"] = new_roi
                save_config(cfg)
                st.success("Рамка сохранена!")
        with b_clip:
            if st.button("🎬 Записать 20-сек видео для теста ИИ", disabled=running, width="stretch"):
                with st.spinner("Записываю 20 секунд видео в data/benchmark/..."):
                    ok, msg = record_benchmark_clip(int(cfg["camera_index"]), duration_sec=20)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        log_tail = read_monitor_log_tail(8)
        if log_tail:
            st.caption("Технический лог запуска:")
            st.code(log_tail, language="text")


def _get_browser_host() -> str:
    try:
        host_hdr = st.context.headers.get("Host", "localhost")
        return host_hdr.split(":")[0] or "localhost"
    except Exception:
        return "localhost"


@st.dialog("📡 Прямой эфир с камеры", width="large")
def open_fullscreen_stream_dialog(stream_url: str, fps_now: int) -> None:
    _LIVE_MJPEG_VIEWER(
        key="mjpeg_modal_stream",
        data={"url": stream_url, "maxHeight": "74vh"},
    )
    c1, c2 = st.columns([2.2, 1.0], vertical_alignment="center")
    c1.caption(f"🔴 Прямой эфир ({fps_now} FPS) · 🟩 цель · 🟦 отфильтровано · 🟨 движение OpenCV")
    c2.link_button("↗ На весь экран (новая вкладка)", stream_url, width="stretch")


def render_live_panel(auto_refresh: bool, cfg: dict[str, Any], visits_df: pd.DataFrame, is_demo: bool, mode: str = "bird") -> None:
    interval = (5 if IS_PUBLIC_SERVER else 3) if auto_refresh else None
    is_cat = mode == "cat"

    if IS_PUBLIC_SERVER:
        live_status_now = read_live_status()
        running = bool(PUBLIC_STREAM_URL) and _is_public_stream_live(live_status_now)
        fps_now = 12
        stream_base_url = PUBLIC_STREAM_URL
    else:
        running = is_monitor_running()
        host = _get_browser_host()
        port = int(cfg.get("stream_port", 8502))
        fps_now = int(round(float(cfg.get("target_fps", 12))))
        stream_base_url = f"http://{host}:{port}/stream"

    # Видеопоток сразу наверху — на телефоне видно на первом экране без скролла
    if running:
        _LIVE_MJPEG_VIEWER(
            key="mjpeg_main_stream",
            data={"url": stream_base_url, "maxHeight": "70vh"},
        )
        vc1, vc2, vc3 = st.columns([2.6, 1.2, 1.2], vertical_alignment="center")
        food_legend = " · 🌻 уровень корма" if not is_cat else ""
        guest_word = "кот" if is_cat else "птица"
        vc1.caption(f"🔴 Прямой эфир · 🟩 {guest_word} · 🟨 движение{food_legend}")
        if vc2.button("⛶ Крупно", width="stretch", key="open_big_cam"):
            open_fullscreen_stream_dialog(stream_base_url, fps_now)
        vc3.link_button("↗ В отд. вкладке", stream_base_url, width="stretch")
        if (not IS_PUBLIC_SERVER) and (not is_cat):
            cc1, cc2, cc3 = st.columns([2.4, 1.2, 1.4], vertical_alignment="center")
            cc1.caption("🎬 Увидели классный момент? Сохраните последние 8 секунд эфира в «Наши гости»:")
            sp_keys = [item["key"] for item in SPECIES_CATALOG]
            sel_clip_sp = cc2.selectbox(
                "Вид для клипа",
                sp_keys,
                index=0,
                label_visibility="collapsed",
                key="live_clip_species",
            )
            if cc3.button("🎬 Сохранить клип (8 сек)", width="stretch", key="btn_save_live_clip"):
                request_clip_capture(species_to_slug(sel_clip_sp), seconds=8)
                st.toast(f"Сохраняю 8-сек видеоклип для «{sel_clip_sp}» — скоро появится в «Наши гости»!", icon="🎬")
    else:
        frame_bytes = None
        if LIVE_FRAME_PATH.exists():
            try:
                frame_bytes = LIVE_FRAME_PATH.read_bytes()
            except Exception:
                frame_bytes = None
        if frame_bytes:
            offline_caption = (
                "Камера сейчас отдыхает — показываю последний кадр. Как только кормушка проснётся, прямой эфир включится сам!"
                if IS_PUBLIC_SERVER
                else "Последний кадр с камеры (нажмите «▶ Запустить» в шапке для живого видео)"
            )
            st.image(
                frame_bytes,
                caption=offline_caption,
                width="stretch",
            )
        else:
            mascot_big = CAT_SVG_BIG if is_cat else BIRD_SVG_BIG
            w_title = "Полка для котов готова к запуску!" if is_cat else "Кормушка готова принимать гостей!"
            w_sub = (
                "Направьте камеру на полки и нажмите «▶ Запустить» в шапке — здесь появится плавное живое видео с рамками вокруг котов."
                if is_cat
                else "Как только закрепите камеру у окна, здесь появится плавное живое видео с рамками вокруг прилетевших птиц."
            )
            welcome_html = (
                '<div class="welcome-cam">'
                + f'<div class="hero-bird">{mascot_big}</div>'
                + f'<div class="welcome-title">{w_title}</div>'
                + f'<div class="welcome-sub">{w_sub}</div>'
                + '<div class="step-pills">'
                + '<div class="step-pill">1️⃣ Подключи USB-камеру</div>'
                + '<div class="step-pill">2️⃣ Настрой рамку в «Настройках»</div>'
                + '<div class="step-pill">3️⃣ Нажми «▶ Запустить»</div>'
                + "</div></div>"
            )
            st.markdown(welcome_html, unsafe_allow_html=True)

    @st.fragment(run_every=interval)
    def _live_stats_bar() -> None:
        if is_cat:
            return
        cur_visits = visits_df if is_demo else cached_load_visits(mode)
        st_live = read_live_status()
        today_iso = date.today().isoformat()
        day_df = cur_visits[cur_visits["date"] == today_iso] if not cur_visits.empty else pd.DataFrame()

        # Компактные цифры прямо под видео для мобильных устройств (на ПК скрыты CSS)
        cnt_m = len(day_df)
        f_m = hours_to_hhmm(float(day_df["start_hour"].min())) if cnt_m else "—"
        l_m = hours_to_hhmm(float(day_df["end_hour"].max())) if cnt_m else "—"
        fp_m = st_live.get("food_pct")
        food_m = f"{float(fp_m):.0f}%" if fp_m is not None else "—"
        mobile_strip = (
            '<div class="mobile-kpi-strip">'
            f'<div class="m-kpi"><div class="m-kpi-lbl">🐦 Сегодня</div><div class="m-kpi-val">{cnt_m}</div></div>'
            f'<div class="m-kpi"><div class="m-kpi-lbl">🌅 Первый</div><div class="m-kpi-val">{f_m}</div></div>'
            f'<div class="m-kpi"><div class="m-kpi-lbl">🌇 Крайний</div><div class="m-kpi-val">{l_m}</div></div>'
            f'<div class="m-kpi"><div class="m-kpi-lbl">🌻 Корм</div><div class="m-kpi-val">{food_m}</div></div>'
            "</div>"
        )
        st.markdown(mobile_strip, unsafe_allow_html=True)

        if not day_df.empty:
            render_solar_bar(cfg, float(day_df["start_hour"].min()), float(day_df["end_hour"].max()), today_iso)
        else:
            render_solar_bar(cfg, None, None, today_iso)

    _live_stats_bar()

    @st.fragment(run_every=interval)
    def _live_feed_gallery() -> None:
        feed_df = visits_df if is_demo else cached_load_visits(mode)
        title_prefix = "🐾 Последние снимки котов" if is_cat else "🐦 Последние снимки гостей"
        total_n = len(feed_df)
        exp_label = f"{title_prefix} (всего в журнале: {total_n})" if total_n else title_prefix

        with st.expander(exp_label, expanded=False):
            if feed_df.empty:
                st.caption("Как только гость побудет в кадре и уйдёт (пауза 6 сек), его лучшее фото и время появятся здесь.")
                return

            gc1, gc2 = st.columns([3.0, 1.0], vertical_alignment="center")
            latest_date = str(feed_df["date"].max())
            day_df = feed_df[feed_df["date"] == latest_date]
            show_n = gc2.selectbox("Показать", [6, 12, 18], index=0, label_visibility="collapsed", key=f"gal_n_{mode}")
            gc1.caption(f"Снимки за **{latest_date}** (последние {min(int(show_n), len(day_df))} из {len(day_df)})")

            day_rows = day_df.tail(int(show_n)).iloc[::-1].reset_index(drop=True)
            icon_guest = "🐱" if is_cat else "🐦"

            for row_start in range(0, len(day_rows), 3):
                cols = st.columns(3, gap="medium")
                for col, idx in zip(cols, range(row_start, min(row_start + 3, len(day_rows)))):
                    row = day_rows.iloc[idx]
                    birds_n = int(row["max_birds"])
                    species_name = str(row.get("species", "") or "").strip()
                    if species_name:
                        birds_word = species_name
                    elif is_cat:
                        birds_word = "1 кот" if birds_n == 1 else f"{birds_n} кота"
                    else:
                        birds_word = "1 птичка" if birds_n == 1 else f"{birds_n} птички"
                    with col:
                        img_rel = str(row.get("image_path", "") or "")
                        if img_rel:
                            img_path = ROOT_DIR / img_rel
                            if img_path.exists():
                                st.image(str(img_path), width="stretch")
                        card = (
                            '<div class="visit-card">'
                            '<div class="visit-top">'
                            f'<span>{icon_guest} {row["start_time"][:5]}–{row["end_time"][:5]}</span>'
                            f'<span class="visit-birds">{birds_word}</span>'
                            "</div>"
                            '<div class="visit-meta">'
                            f'в кадре {row["duration_sec"]} с · точность {int(round(float(row["max_conf"])*100))}%'
                            "</div></div>"
                        )
                        st.markdown(card, unsafe_allow_html=True)

    _live_feed_gallery()


def _format_clip_caption(path: Path) -> str:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) >= 3 and len(parts[-2]) == 8 and len(parts[-1]) == 6 and parts[-2].isdigit() and parts[-1].isdigit():
        d, t = parts[-2], parts[-1]
        return f"Клип от {d[6:8]}.{d[4:6]} · {t[0:2]}:{t[2:4]}"
    return stem.replace("_", " ")


def render_guests_tab(visits_df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    today_iso = date.today().isoformat()
    has_species_col = (not visits_df.empty) and ("species" in visits_df.columns)

    visible_species: list[tuple[dict[str, Any], pd.DataFrame, list[Path], list[Path]]] = []
    total_photos_all = 0
    total_videos_all = 0
    for item in SPECIES_CATALOG:
        sp_df = visits_df[visits_df["species"] == item["key"]] if has_species_col else pd.DataFrame()
        photos, videos = get_species_media(item["slug"])
        if item.get("always_show") or (not sp_df.empty) or photos or videos:
            visible_species.append((item, sp_df, photos, videos))
            total_photos_all += len(photos)
            total_videos_all += len(videos)

    intro = (
        '<div class="story-card">'
        f'<b>🐦 Пернатые гости нашей кормушки ({cfg.get("city", "Смолевичи")}):</b> '
        f'сейчас в справочнике <b>{len(visible_species)}</b> вида, <b>{total_photos_all}</b> реальных фото '
        f'и <b>{total_videos_all}</b> коротких видео с нашей камеры. '
        'Статистика прилётов подтягивается из журнала в реальном времени.'
        "</div>"
    )
    st.markdown(intro, unsafe_allow_html=True)

    for item, sp_df, photos, videos in visible_species:
        slug = item["slug"]
        total_sp = len(sp_df)
        today_sp = int((sp_df["date"] == today_iso).sum()) if total_sp > 0 else 0
        avg_dur = f"{float(sp_df['duration_sec'].mean()):.0f} с" if total_sp > 0 else "—"
        fav_hour = f"{int(sp_df['start_hour'].astype(int).mode().iloc[0]):02d}:00" if total_sp > 0 else "—"
        total_label = f"{total_sp:,}".replace(",", " ") if total_sp > 0 else ("по фото" if photos else "0")

        with st.container(border=True):
            hdr_html = (
                '<div class="sp-header">'
                "<div>"
                f'<div class="sp-title">{item["title"]}</div>'
                f'<div class="sp-sub"><em>{item["latin"]}</em> · по-белорусски: {item["bel"]}</div>'
                "</div>"
                f'<span class="sp-badge">{item["badge"]}</span>'
                "</div>"
            )
            st.markdown(hdr_html, unsafe_allow_html=True)

            stats_html = (
                '<div class="sp-stats-grid">'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Всего прилётов</div><div class="sp-stat-val">{total_label}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Сегодня</div><div class="sp-stat-val">{today_sp}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Любимый час</div><div class="sp-stat-val">{fav_hour}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Средний визит</div><div class="sp-stat-val">{avg_dur}</div></div>'
                "</div>"
            )
            st.markdown(stats_html, unsafe_allow_html=True)

            facts_html = (
                '<div class="sp-facts">'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Как отличить:</span> {item["looks"]}</div>'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Чем питается:</span> {item["diet"]}</div>'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Интересный факт:</span> {item["fact"]}</div>'
                "</div>"
            )
            st.markdown(facts_html, unsafe_allow_html=True)

            if photos:
                st.caption(f"📸 Наши фото с кормушки ({len(photos)})")
                show_photos = photos[:6]
                for row_i in range(0, len(show_photos), 3):
                    p_cols = st.columns(3, gap="small")
                    for col, p_path in zip(p_cols, show_photos[row_i : row_i + 3]):
                        with col:
                            thumb = _load_gallery_thumb(str(p_path), p_path.stat().st_mtime_ns)
                            if thumb is not None:
                                st.image(thumb, width="stretch")
                            else:
                                st.image(str(p_path), width="stretch")
            else:
                st.caption("📸 Фото этого вида пока нет — появятся, как только гость заглянет в кадр.")

            if videos:
                st.caption(f"🎬 Короткие видео с кормушки ({len(videos)})")
                show_videos = videos[:4]
                v_cols = st.columns(min(len(show_videos), 2), gap="medium")
                for idx_v, v_path in enumerate(show_videos):
                    with v_cols[idx_v % len(v_cols)]:
                        st.video(str(v_path))
                        st.caption(_format_clip_caption(v_path))
            else:
                if IS_PUBLIC_SERVER:
                    st.caption("🎬 Короткие видео появятся здесь автоматически после следующих прилётов.")
                else:
                    st.caption("🎬 Видеоклипов пока нет — нажмите «🎬 Сохранить клип (8 сек)» под эфиром или дождитесь автозаписи.")

            if not IS_PUBLIC_SERVER:
                with st.expander("📁 Добавить или убрать фото и видео", expanded=False):
                    up_files = st.file_uploader(
                        "Загрузить свои фото (JPG/PNG) или короткие видео (MP4)",
                        type=["jpg", "jpeg", "png", "webp", "mp4", "webm"],
                        accept_multiple_files=True,
                        key=f"guest_up_{slug}",
                    )
                    if up_files and st.button("Сохранить в галерею", key=f"guest_save_{slug}", type="primary"):
                        saved_cnt = 0
                        for f in up_files:
                            ext = Path(f.name).suffix.lower()
                            kind = "videos" if ext in VIDEO_EXTS else "photos"
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in Path(f.name).stem)[:32] or "media"
                            save_gallery_media(slug, f"{stamp}_{safe_stem}{ext}", f.getvalue(), kind=kind)
                            saved_cnt += 1
                        st.toast(f"Добавлено файлов: {saved_cnt}", icon="✅")
                        st.rerun()

                    all_media = photos + videos
                    if all_media:
                        del_choice = st.selectbox(
                            "Удалить файл из карточки",
                            ["— выберите файл —"] + [p.name for p in all_media],
                            key=f"guest_del_sel_{slug}",
                        )
                        if del_choice != "— выберите файл —" and st.button("🗑️ Удалить выбранный", key=f"guest_del_btn_{slug}"):
                            for p in all_media:
                                if p.name == del_choice:
                                    delete_gallery_media(p)
                                    st.toast(f"Удалено: {del_choice}", icon="🗑️")
                                    st.rerun()


def render_analytics_tab(visits_df: pd.DataFrame, weather_df: pd.DataFrame, cfg: dict[str, Any], is_demo: bool, dark: bool) -> None:
    if visits_df.empty:
        st.info("Пока нет записанных визитов в этом разделе. Запустите наблюдение — графики появятся автоматически с первого визита.")
        return

    pt = plotly_theme_kwargs(dark)
    grid_color = "rgba(148,163,184,0.14)" if dark else "#E2E8F0"

    daily = build_daily_summary(visits_df, cfg, weather_df=weather_df)
    avg_start_off = daily["start_vs_sunrise_min"].mean()
    avg_end_off = daily["end_vs_sunset_min"].mean()
    avg_window = daily["window_min"].mean()

    start_phrase = f"на {abs(avg_start_off):.0f} мин {'позже' if avg_start_off >= 0 else 'раньше'} восхода"
    end_phrase = f"за {abs(avg_end_off):.0f} мин до заката" if avg_end_off < 0 else f"через {abs(avg_end_off):.0f} мин после заката"
    avg_h = int(avg_window // 60)
    avg_m = int(round(avg_window % 60))
    win_human = f"{avg_h} ч {avg_m:02d} мин" if avg_h > 0 else f"{avg_m} мин"
    insight = (
        '<div class="story-card">'
        f'💡 <b>Что мы узнали о птицах:</b> в среднем они прилетают <b>{start_phrase}</b> и заканчивают кормиться <b>{end_phrase}</b>. '
        f'Их «рабочий день» длится около <b>{win_human}</b> ({avg_window:.0f} мин) — почти точно по солнцу.'
        "</div>"
    )
    st.markdown(insight, unsafe_allow_html=True)

    kpi_cards(
        [
            ("📅", "Дней наблюдений", str(len(daily)), f"{daily['date'].min()} → {daily['date'].max()}", "#E0F2FE"),
            ("🐦", "Всего визитов", f"{len(visits_df):,}".replace(",", " "), f"в среднем {daily['visits_count'].mean():.0f} в день", "#DCFCE7"),
            ("🌅", "Старт от восхода", format_offset(avg_start_off), f"среднее окно: {avg_window:.0f} мин", "#FEF3C7"),
            ("🌇", "Финиш от заката", format_offset(avg_end_off), "относительно захода солнца", "#F3E8FF"),
        ]
    )

    # Сводная таблица по дням (удобно для сравнения и выгрузки в работу НПК)
    summary_rows: list[dict[str, Any]] = []
    for _, r in daily.sort_values("date", ascending=False).iterrows():
        dt_str = str(r["date"])
        dd = visits_df[visits_df["date"] == dt_str]
        pk_h = int(dd["start_hour"].astype(int).mode().iloc[0]) if not dd.empty else 0
        pk_cnt = int((dd["start_hour"].astype(int) == pk_h).sum()) if not dd.empty else 0
        sr_off = float(r["start_vs_sunrise_min"])
        ss_off = float(r["end_vs_sunset_min"])
        t_val = r.get("temp_mean")
        p_val = r.get("precip_mm")
        if pd.notna(t_val):
            w_str = f"{float(t_val):+.1f} °C" + (f", {float(p_val):.1f} мм" if pd.notna(p_val) else "")
        else:
            w_str = "—"
        sp_str = "—"
        if "species" in dd.columns:
            sp_vc = dd["species"].fillna("").astype(str).str.strip()
            sp_vc = sp_vc[sp_vc != ""].value_counts()
            if not sp_vc.empty:
                sp_str = ", ".join(f"{k}: {int(v)}" for k, v in sp_vc.items())
        summary_rows.append(
            {
                "Дата": dt_str,
                "Визитов": int(r["visits_count"]),
                "Первый прилёт": f"{r['first_time_str']} ({sr_off:+.0f} мин)",
                "Последний прилёт": f"{r['last_time_str']} ({ss_off:+.0f} мин)",
                "Окно (мин)": int(round(float(r["window_min"]))),
                "Ср. визит (с)": round(float(r["avg_duration_sec"]), 1),
                "Пиковый час": f"{pk_h:02d}:00 ({pk_cnt})",
                "Погода": w_str,
                "Виды (ИИ)": sp_str,
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    sh1, sh2 = st.columns([3.0, 1.2], vertical_alignment="center")
    sh1.markdown("#### 📋 Сводка по дням")
    sh2.download_button(
        "⬇ Скачать сводку (CSV)",
        data=sum_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="daily_summary.csv",
        mime="text/csv",
        width="stretch",
        key="dl_daily_summary_csv",
    )
    st.dataframe(sum_df, width="stretch", hide_index=True)

    # Статистика по распознанным видам птиц (если классификатор уже работал)
    if "species" in visits_df.columns:
        sp_df = visits_df.copy()
        sp_df["species_clean"] = sp_df["species"].fillna("").astype(str).str.strip()
        sp_known = sp_df[sp_df["species_clean"] != ""]
        if not sp_known.empty:
            st.markdown("#### 🐦 Кто прилетает чаще всего (по видам)")
            sp_stats_rows: list[dict[str, Any]] = []
            total_known = len(sp_known)
            for sp_name, grp_sp in sp_known.groupby("species_clean"):
                pk_h_sp = int(grp_sp["start_hour"].astype(int).mode().iloc[0])
                sp_stats_rows.append(
                    {
                        "Вид": str(sp_name),
                        "Визитов": int(len(grp_sp)),
                        "Доля (%)": round(len(grp_sp) / total_known * 100.0, 1),
                        "Ср. визит (с)": round(float(grp_sp["duration_sec"].mean()), 1),
                        "Пиковый час": f"{pk_h_sp:02d}:00–{pk_h_sp+1:02d}:00",
                    }
                )
            sp_stats_df = pd.DataFrame(sp_stats_rows).sort_values("Визитов", ascending=False).reset_index(drop=True)
            sp_c1, sp_c2 = st.columns([1.15, 1.55], gap="large", vertical_alignment="center")
            with sp_c1:
                fig_sp = px.pie(
                    sp_stats_df,
                    names="Вид",
                    values="Визитов",
                    hole=0.48,
                    color_discrete_sequence=["#22C55E", "#F59E0B", "#38BDF8", "#A855F7", "#EC4899"],
                )
                fig_sp.update_traces(textposition="inside", textinfo="label+percent")
                fig_sp.update_layout(**pt, height=280, margin=dict(l=10, r=10, t=10, b=10), showlegend=True)
                st.plotly_chart(fig_sp, width="stretch", theme=None)
            with sp_c2:
                st.dataframe(sp_stats_df, width="stretch", hide_index=True)
                unlabeled_n = len(visits_df) - total_known
                if unlabeled_n > 0:
                    st.caption(
                        f"Определено по видам: **{total_known}** из **{len(visits_df)}** визитов "
                        f"*(ещё {unlabeled_n} записано до обучения классификатора)*."
                    )

    st.markdown("#### 1. Когда птицы прилетают и улетают (на фоне рассвета и заката)")
    fig_win = go.Figure()
    fig_win.add_trace(go.Scatter(x=daily["date"], y=daily["sunrise_h"], mode="lines", name="Восход", line=dict(color="#F59E0B", width=2)))
    fig_win.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["sunset_h"],
            mode="lines",
            name="Закат",
            fill="tonexty",
            fillcolor="rgba(251, 191, 36, 0.14)" if dark else "rgba(251, 191, 36, 0.18)",
            line=dict(color="#FB923C", width=2),
        )
    )
    fig_win.add_trace(go.Scatter(x=daily["date"], y=daily["dawn_h"], mode="lines", name="Сумерки (утро)", line=dict(color="#94A3B8", width=1.2, dash="dot")))
    fig_win.add_trace(go.Scatter(x=daily["date"], y=daily["dusk_h"], mode="lines", name="Сумерки (вечер)", line=dict(color="#94A3B8", width=1.2, dash="dot")))
    fig_win.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["first_hour"],
            mode="lines+markers",
            name="Первый прилёт",
            text=daily["first_time_str"],
            hovertemplate="Дата: %{x}<br>Первый прилёт: %{text}<extra></extra>",
            line=dict(color="#22C55E", width=3),
            marker=dict(size=7, line=dict(width=1.5, color="#111622" if dark else "#FFFFFF")),
        )
    )
    fig_win.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["last_hour"],
            mode="lines+markers",
            name="Последний прилёт",
            text=daily["last_time_str"],
            hovertemplate="Дата: %{x}<br>Последний прилёт: %{text}<extra></extra>",
            line=dict(color="#38BDF8" if dark else "#0284C7", width=3),
            marker=dict(size=7, line=dict(width=1.5, color="#111622" if dark else "#FFFFFF")),
        )
    )
    fig_win.update_layout(
        **pt,
        yaxis_title="Время суток",
        yaxis=dict(tickmode="array", tickvals=list(range(7, 19)), ticktext=[f"{h:02d}:00" for h in range(7, 19)], gridcolor=grid_color),
        xaxis=dict(gridcolor=grid_color),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        height=400,
        margin=dict(l=40, r=20, t=35, b=25),
    )
    st.plotly_chart(fig_win, width="stretch", theme=None)

    st.markdown("#### 2. Календарь активности по часам (тепловая карта)")
    tmp_hm = visits_df.copy()
    tmp_hm["hour_bin"] = tmp_hm["start_hour"].astype(int)
    pivot = tmp_hm.pivot_table(index="hour_bin", columns="date", values="visit_id", aggfunc="count", fill_value=0)
    all_hours = list(range(max(6, int(pivot.index.min())), min(20, int(pivot.index.max()) + 1)))
    pivot = pivot.reindex(all_hours, fill_value=0)
    hm_scale = (
        [[0.0, "#151D2E"], [0.25, "#115E59"], [0.65, "#22C55E"], [1.0, "#FACC15"]]
        if dark
        else [[0.0, "#FAF6EE"], [0.25, "#BBF7D0"], [0.65, "#22C55E"], [1.0, "#EA580C"]]
    )
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=[f"{h:02d}:00" for h in pivot.index],
            colorscale=hm_scale,
            hovertemplate="Дата: %{x}<br>Час: %{y}<br>Визитов: %{z}<extra></extra>",
            colorbar=dict(title="Визиты"),
        )
    )
    fig_hm.update_layout(**pt, height=295, margin=dict(l=45, r=15, t=10, b=30), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_hm, width="stretch", theme=None)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### 3. Самые любимые часы для еды")
        bins = (visits_df["start_hour"] * 2).apply(np.floor) / 2.0
        prof = bins.value_counts().sort_index().reset_index()
        prof.columns = ["half_hour", "visits"]
        prof["label"] = prof["half_hour"].map(hours_to_hhmm)
        fig_prof = px.bar(
            prof,
            x="label",
            y="visits",
            labels={"label": "Время суток", "visits": "Число визитов"},
            color="visits",
            color_continuous_scale=["#38BDF8", "#22C55E", "#F59E0B"],
        )
        fig_prof.update_traces(
            marker_line_width=0,
            hovertemplate="Время: <b>%{x}</b><br>Визитов: <b>%{y}</b><extra></extra>",
        )
        fig_prof.update_layout(**pt, coloraxis_showscale=False, height=340, margin=dict(l=30, r=15, t=20, b=30))
        st.plotly_chart(fig_prof, width="stretch", theme=None)

    with col_b:
        st.markdown("#### 4. Чем холоднее — тем чаще в гости?")
        valid_t = daily.dropna(subset=["temp_mean"]).copy()
        if len(valid_t) >= 3:
            corr_t = float(valid_t["temp_mean"].corr(valid_t["visits_count"]))
            short_dates = valid_t["date"].astype(str).map(lambda s: f"{s[8:10]}.{s[5:7]}" if len(s) >= 10 else s)
            w_min = valid_t["window_min"].astype(float)
            w_span = max(1.0, float(w_min.max() - w_min.min()))
            sizes = (13.0 + (w_min - float(w_min.min())) / w_span * 9.0).tolist()
            custom_t = np.stack(
                [
                    valid_t["date"].astype(str),
                    valid_t["first_time_str"].astype(str),
                    valid_t["last_time_str"].astype(str),
                    valid_t["window_min"].astype(float),
                    valid_t["avg_brightness"].astype(float),
                ],
                axis=-1,
            )
            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(
                    x=valid_t["temp_mean"],
                    y=valid_t["visits_count"],
                    mode="markers+text" if len(valid_t) <= 12 else "markers",
                    name="Дни наблюдений",
                    text=short_dates,
                    textposition="top center",
                    textfont=dict(size=11, color="#CBD5E1" if dark else "#475569"),
                    customdata=custom_t,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Температура: <b>%{x:+.1f} °C</b><br>"
                        "Визитов за день: <b>%{y}</b><br>"
                        "Активность: %{customdata[1]}–%{customdata[2]} (%{customdata[3]:.0f} мин)<br>"
                        "Яркость неба: %{customdata[4]:.0f}<extra></extra>"
                    ),
                    marker=dict(
                        size=sizes,
                        color=valid_t["avg_brightness"],
                        colorscale=[[0.0, "#0284C7"], [0.5, "#15803D"], [1.0, "#D97706"]],
                        line=dict(width=1.5, color="#111827" if dark else "#FFFFFF"),
                        colorbar=dict(title="Яркость", thickness=12, len=0.78),
                    ),
                )
            )
            coef = np.polyfit(valid_t["temp_mean"], valid_t["visits_count"], 1)
            xs = np.linspace(valid_t["temp_mean"].min(), valid_t["temp_mean"].max(), 30)
            fig_t.add_trace(
                go.Scatter(
                    x=xs,
                    y=coef[0] * xs + coef[1],
                    mode="lines",
                    name=f"Тренд (r = {corr_t:.2f})",
                    line=dict(color="#22C55E" if dark else "#15803D", width=2.2, dash="dash"),
                    hovertemplate="Температура: %{x:+.1f} °C<br>По тренду: %{y:.0f} визитов<extra></extra>",
                )
            )
            fig_t.update_layout(
                **pt,
                xaxis_title="Средняя температура (°C)",
                yaxis_title="Визитов в день",
                xaxis=dict(gridcolor=grid_color),
                yaxis=dict(gridcolor=grid_color),
                legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
                height=340,
                margin=dict(l=35, r=15, t=40, b=30),
            )
            st.plotly_chart(fig_t, width="stretch", theme=None)
            st.caption(
                f"Связь с температурой (**r = {corr_t:.2f}**): чем холоднее на улице, тем больше энергии нужно птицам и тем чаще они прилетают."
            )
        else:
            st.info("График зависимости от температуры появится, как только соберётся минимум 3 дня наблюдений с погодой.")

    st.markdown("#### 5. Ясные дни против пасмурных (по яркости неба)")
    if len(daily) >= 4:
        med_br = float(daily["avg_brightness"].median())
        daily["sky"] = np.where(daily["avg_brightness"] < med_br, "☁️ Пасмурные дни", "☀️ Ясные дни")
        grp = (
            daily.groupby("sky", as_index=False)
            .agg(
                **{
                    "Дней": ("date", "count"),
                    "Старт от восхода (мин)": ("start_vs_sunrise_min", "mean"),
                    "Финиш от заката (мин)": ("end_vs_sunset_min", "mean"),
                    "Окно кормёжки (мин)": ("window_min", "mean"),
                    "Визитов в день": ("visits_count", "mean"),
                }
            )
            .round(1)
            .rename(columns={"sky": "Погода"})
        )
        st.dataframe(grp, width="stretch", hide_index=True)
    else:
        st.caption("Сравнение ясных и пасмурных дней откроется после 4 дней наблюдений.")

    food_df = cached_load_food_log()
    if not food_df.empty and len(food_df) >= 2:
        st.markdown("#### 6. Расход семечек в кормушке (%)")
        fig_food = px.area(
            food_df,
            x="timestamp",
            y="food_pct",
            labels={"timestamp": "Время", "food_pct": "Наполненность (%)"},
            color_discrete_sequence=["#D97706"],
        )
        fig_food.update_traces(hovertemplate="Время: <b>%{x}</b><br>Корм: <b>%{y:.0f}%</b><extra></extra>")
        fig_food.update_layout(**pt, yaxis=dict(range=[0, 105]), height=290, margin=dict(l=35, r=15, t=15, b=30))
        st.plotly_chart(fig_food, width="stretch", theme=None)


def render_benchmark_tab(dark: bool) -> None:
    pt = plotly_theme_kwargs(dark)
    bdf = get_reference_benchmark_df()
    cfg_now = load_config()
    v_all = cached_load_visits("bird")
    sp_list: list[str] = []
    if not v_all.empty and "species" in v_all.columns:
        sp_vals = v_all["species"].fillna("").astype(str).str.strip()
        sp_list = [k for k in sp_vals[sp_vals != ""].value_counts().index.tolist()[:4]]
    species_val = str(len(sp_list)) if sp_list else "ИИ"
    species_sub = ", ".join(sp_list) if sp_list else "обучается на реальных фото"

    st.markdown(
        '<div class="story-card">'
        '🧠 <b>Как это работает простыми словами:</b><br>'
        '1️⃣ <b>Ждём движения:</b> когда на кормушке тихо, программа не тратит силы впустую и пропускает около 90% пустых кадров.<br>'
        '2️⃣ <b>Ищем птицу:</b> как только что-то шевельнулось, включается нейросеть и отличает настоящую птицу от снега, теней и машин за окном.<br>'
        '3️⃣ <b>Узнаём вид и считаем корм:</b> наша модель сама определяет, кто прилетел, сохраняет лучшее фото в дневник, а датчик следит за уровнем семечек в лотке.'
        "</div>",
        unsafe_allow_html=True,
    )

    kpi_cards(
        [
            ("🛡️", "Экономия сил", "~90%", "тихих моментов пропускается без нагрузки", "#F3E8FF"),
            ("⚡", "Реакция ИИ", "< 0.2 с", "мгновенно замечает прилетевшую птицу", "#DCFCE7"),
            ("🐦", "Виды птиц", species_val, species_sub, "#E0F2FE"),
            ("☀️", "По солнцу", str(cfg_now.get("city", "Минск")), "точный восход и закат каждый день", "#FEF3C7"),
        ]
    )

    if not IS_PUBLIC_SERVER:
        videos = sorted(BENCHMARK_DIR.glob("*.mp4")) + sorted(BENCHMARK_DIR.glob("*.avi"))
        with st.expander("🎬 Запустить живой тест скорости на видеоролике", expanded=False):
            if not videos:
                st.info("Запишите 20-секундный клип в настройках камеры (или положите `.mp4` в `data/benchmark/`), чтобы сравнить скорость алгоритмов.")
            else:
                sel_vid = st.selectbox("Тестовый ролик", videos, format_func=lambda p: p.name)
                col_b1, col_b2, col_b3 = st.columns([1, 1, 2])
                max_fr = col_b1.number_input("Макс. кадров", min_value=30, max_value=600, value=120, step=30)
                stride = col_b2.number_input("Шаг кадров", min_value=1, max_value=15, value=3, step=1)
                with col_b3:
                    st.write("")
                    st.write("")
                    if st.button("▶ Запустить тест алгоритмов", type="primary", width="stretch"):
                        with st.spinner("Сравниваю скорость разных режимов работы..."):
                            res = run_video_benchmark(sel_vid, max_frames=int(max_fr), stride=int(stride))
                        st.success(f"Готово! Результаты обновлены ({len(res)} режимов).")

    with st.expander("🔬 Технические подробности и замеры скорости (для любознательных)", expanded=False):
        st.caption(
            "Здесь показано сравнение обычной проверки каждого кадра и нашего умного режима "
            "(сначала быстрый поиск движения OpenCV, и только потом нейросеть YOLO на видеокарте Intel Arc)."
        )
        st.dataframe(bdf, width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_ms = px.bar(
                bdf,
                x="Среднее время (мс/кадр)",
                y="Режим",
                orientation="h",
                text="Среднее время (мс/кадр)",
                color="Среднее время (мс/кадр)",
                color_continuous_scale="RdYlGn_r",
                title="Время на один кадр, мс (меньше — лучше)",
            )
            fig_ms.update_layout(**pt, coloraxis_showscale=False, yaxis=dict(autorange="reversed"), height=340, margin=dict(l=10, r=20, t=45, b=25))
            st.plotly_chart(fig_ms, width="stretch", theme=None)

        with c2:
            fig_hr = px.bar(
                bdf,
                x="Обработка 1ч @4FPS (сек)",
                y="Режим",
                orientation="h",
                text="Обработка 1ч @4FPS (сек)",
                color="Обработка 1ч @4FPS (сек)",
                color_continuous_scale="RdYlGn_r",
                title="Сколько секунд уходит на 1 час видео",
            )
            fig_hr.update_layout(**pt, coloraxis_showscale=False, yaxis=dict(autorange="reversed"), height=340, margin=dict(l=10, r=20, t=45, b=25))
            st.plotly_chart(fig_hr, width="stretch", theme=None)


def _render_fixed_crop(path: Any, height_px: int = 340) -> None:
    """Показывает вырезанный портрет в рамке строго фиксированной высоты, чтобы кнопки не прыгали."""
    try:
        raw = path.read_bytes()
        suffix = str(getattr(path, "suffix", ".jpg")).lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        html = (
            f'<div style="width:100%;height:{height_px}px;border-radius:14px;'
            'background:rgba(15,23,42,0.06);border:1px solid rgba(148,163,184,0.28);'
            'display:flex;align-items:center;justify-content:center;overflow:hidden;padding:6px;">'
            f'<img src="data:{mime};base64,{b64}" '
            'style="max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;border-radius:10px;display:block;" />'
            "</div>"
        )
        st.markdown(html, unsafe_allow_html=True)
    except Exception:
        st.caption("Не удалось прочитать фото")


@st.dialog("🗂 Пакетная разметка фото", width="large")
def open_batch_label_dialog(train_mode: str, classes: list[str]) -> None:
    crops = list_inbox_crops(train_mode)
    if not crops:
        st.success("Все фото из очереди размечены!")
        if st.button("Закрыть", type="primary"):
            st.rerun()
        return

    top1, top2, top3, top4 = st.columns([1.8, 1.1, 1.1, 1.1], vertical_alignment="center")
    top1.markdown(f"В очереди осталось: **{len(crops)}** фото")
    page_size = top2.selectbox("Показать", [12, 24, 36], index=1, label_visibility="collapsed", key=f"dlg_ps_{train_mode}")
    batch = crops[: int(page_size)]

    if top3.button("☑ Выбрать все", width="stretch", key=f"dlg_all_{train_mode}"):
        for p in batch:
            st.session_state[f"pick_{train_mode}_{p.name}"] = True
        st.rerun(scope="fragment")
    if top4.button("☐ Снять все", width="stretch", key=f"dlg_none_{train_mode}"):
        for p in batch:
            st.session_state[f"pick_{train_mode}_{p.name}"] = False
        st.rerun(scope="fragment")

    selected: list[Any] = []
    cols_per_row = 4
    for row_start in range(0, len(batch), cols_per_row):
        row_items = batch[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, p in zip(cols, row_items):
            with col:
                _render_fixed_crop(p, height_px=150)
                chk = st.checkbox(
                    p.stem[-6:],
                    key=f"pick_{train_mode}_{p.name}",
                )
                if chk:
                    selected.append(p)

    st.divider()
    st.markdown(f"**Выбрано фото: {len(selected)}** — присвоить всем выбранным:")
    act_cols = st.columns(len(classes) + 1)
    for idx, cname in enumerate(classes):
        with act_cols[idx]:
            if st.button(
                f"🏷 {cname} ({len(selected)})",
                type="primary" if idx == 0 else "secondary",
                disabled=len(selected) == 0,
                width="stretch",
                key=f"dlg_apply_{train_mode}_{idx}",
            ):
                for p in selected:
                    label_inbox_crop(p, train_mode, cname)
                    st.session_state.pop(f"pick_{train_mode}_{p.name}", None)
                st.toast(f"Перенесено {len(selected)} фото → «{cname}»", icon="✅")
                st.rerun()
    with act_cols[-1]:
        if st.button(
            f"🗑 Удалить ({len(selected)})",
            disabled=len(selected) == 0,
            width="stretch",
            key=f"dlg_del_{train_mode}",
        ):
            for p in selected:
                label_inbox_crop(p, train_mode, None)
                st.session_state.pop(f"pick_{train_mode}_{p.name}", None)
            st.toast(f"Удалено {len(selected)} фото", icon="🗑")
            st.rerun()


@st.dialog("✏️ Просмотр и правка собранного датасета", width="large")
def open_dataset_editor_dialog(train_mode: str, classes: list[str]) -> None:
    stats = get_dataset_stats(train_mode, classes)
    all_classes = list(stats.keys())
    if not all_classes:
        st.info("Датасет пока пуст.")
        return

    top1, top2, top3 = st.columns([2.0, 1.0, 1.0], vertical_alignment="center")
    cur_cls = top1.selectbox(
        "Папка класса",
        all_classes,
        format_func=lambda c: f"{c} ({stats.get(c, 0)} фото)",
        key=f"ed_cls_{train_mode}",
    )
    samples = list_class_samples(train_mode, cur_cls)
    page_size = 24
    total_pages = max(1, (len(samples) + page_size - 1) // page_size)
    page = top2.number_input("Страница", min_value=1, max_value=total_pages, value=1, step=1, key=f"ed_pg_{train_mode}_{cur_cls}")
    start_i = (int(page) - 1) * page_size
    batch = samples[start_i : start_i + page_size]

    if top3.button("☑ Выбрать стр.", width="stretch", key=f"ed_all_{train_mode}_{cur_cls}_{page}"):
        for p in batch:
            st.session_state[f"ed_pick_{train_mode}_{p.name}"] = True
        st.rerun(scope="fragment")

    if not batch:
        st.caption(f"В папке «{cur_cls}» пока нет фото.")
        return

    selected: list[Any] = []
    cols_per_row = 4
    for row_start in range(0, len(batch), cols_per_row):
        row_items = batch[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, p in zip(cols, row_items):
            with col:
                _render_fixed_crop(p, height_px=150)
                if st.checkbox(p.stem[-6:], key=f"ed_pick_{train_mode}_{p.name}"):
                    selected.append(p)

    st.divider()
    st.markdown(f"**Выбрано: {len(selected)}** — перенести в другой класс или удалить:")
    other_classes = [c for c in all_classes if c != cur_cls]
    act_cols = st.columns(len(other_classes) + 1)
    for idx, target_c in enumerate(other_classes):
        with act_cols[idx]:
            if st.button(
                f"↪ В «{target_c}» ({len(selected)})",
                disabled=len(selected) == 0,
                width="stretch",
                key=f"ed_mv_{train_mode}_{idx}",
            ):
                for p in selected:
                    move_or_delete_sample(p, train_mode, target_c)
                    st.session_state.pop(f"ed_pick_{train_mode}_{p.name}", None)
                st.toast(f"Перенесено {len(selected)} фото → «{target_c}»", icon="✅")
                st.rerun()
    with act_cols[-1]:
        if st.button(
            f"🗑 Удалить ({len(selected)})",
            disabled=len(selected) == 0,
            width="stretch",
            key=f"ed_del_{train_mode}",
        ):
            for p in selected:
                move_or_delete_sample(p, train_mode, None)
                st.session_state.pop(f"ed_pick_{train_mode}_{p.name}", None)
            st.toast(f"Удалено {len(selected)} фото", icon="🗑")
            st.rerun()


def render_trainer_tab(cfg: dict[str, Any]) -> None:
    """Вкладка интерактивного обучения (Human-in-the-Loop): разметка и обучение имён котов / видов птиц."""
    cur_mode = str(cfg.get("target_mode", "bird"))
    mode_labels = {"bird": "🐦 Птицы (виды на кормушке)", "cat": "🐱 Коты (имена питомцев)"}
    train_mode = st.radio(
        "Какую модель обучаем",
        ["cat", "bird"],
        index=0 if cur_mode == "cat" else 1,
        format_func=lambda k: mode_labels[k],
        horizontal=True,
    )

    custom_classes_map: dict[str, list[str]] = dict(cfg.get("custom_classes", {}))
    default_list = ["Васька", "Мини", "Третий кот"] if train_mode == "cat" else ["Синица", "Воробей", "Снегирь", "Другая птица"]
    classes = list(custom_classes_map.get(train_mode, default_list))

    meta = load_custom_model_meta(train_mode)
    if meta:
        cls_names = ", ".join(meta.get("classes", {}).values())
        acc = meta.get("accuracy_top1_pct", "—")
        st.markdown(
            f'<div class="story-card">'
            f'✅ <b>Своя модель обучена ({meta.get("trained_at", "")}):</b> точность на проверке <b>{acc}%</b> · '
            f'узнаёт: <b>{cls_names}</b>. '
            f'Перезапустите мониторинг («⏸ Пауза» → «▶ Запустить»), чтобы имена сразу появились на живом видео!'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="story-card">'
            '🎓 <b>Интерактивное обучение (Human-in-the-Loop):</b> впишите имена/виды ниже, разметьте пойманные '
            'камерой портреты (можно сразу пачкой по 24 шт.) и нажмите <b>«🚀 Обучить нейросеть»</b>. '
            'Через 1–2 минуты система начнёт подписывать каждого гостя прямо на видео!'
            "</div>",
            unsafe_allow_html=True,
        )

    if IS_PUBLIC_SERVER:
        st.info("Обучение доступно только в локальном режиме на домашнем ПК.")
        return

    # 1. Настройка имён классов
    with st.container(border=True):
        c1, c2 = st.columns([3.5, 1.2], vertical_alignment="bottom")
        names_input = c1.text_input(
            "Имена / виды через запятую",
            value=", ".join(classes),
            key=f"cls_input_{train_mode}",
            help="Например: Васька, Мини, Снежок — или Синица, Воробей, Снегирь",
        )
        if c2.button("💾 Сохранить имена", width="stretch", key=f"save_cls_{train_mode}"):
            parsed = [x.strip() for x in names_input.split(",") if x.strip()]
            if len(parsed) >= 2:
                custom_classes_map[train_mode] = parsed
                cfg["custom_classes"] = custom_classes_map
                save_config(cfg)
                st.success(f"Сохранено: {', '.join(parsed)}")
                st.rerun()
            else:
                st.warning("Укажите хотя бы 2 имени через запятую.")

    # 1. Разметка пойманных камерой портретов (на всю ширину)
    st.markdown("#### 📸 1. Разметка пойманных камерой кадров")
    crops = list_inbox_crops(train_mode)
    if not crops:
        st.info(
            "Очередь пойманных портретов пока пуста. Как только камера увидит гостя в этом режиме, "
            "его вырезанные портреты сами появятся здесь для разметки."
        )
    else:
        b_info, b_modal = st.columns([2.2, 1.4], vertical_alignment="center")
        b_info.caption(f"Ждут разметки: **{len(crops)}** фото (показываю самое свежее)")
        if b_modal.button(
            "🗂 Пакетная разметка (сразу кучей)",
            type="primary",
            width="stretch",
            key=f"open_batch_{train_mode}",
        ):
            open_batch_label_dialog(train_mode, classes)

        c_img, c_btns = st.columns([1.2, 2.0], gap="large", vertical_alignment="center")
        top_crop = crops[0]
        with c_img:
            _render_fixed_crop(top_crop, height_px=340)
        with c_btns:
            st.markdown("**Кто на фото? Нажми кнопку:**")
            btn_cols = st.columns(min(4, len(classes) + 1))
            for idx, cname in enumerate(classes):
                with btn_cols[idx % len(btn_cols)]:
                    if st.button(f"🏷 {cname}", key=f"lbl_{train_mode}_{top_crop.name}_{idx}", width="stretch"):
                        label_inbox_crop(top_crop, train_mode, cname)
                        st.toast(f"Добавлено в «{cname}»", icon="✅")
                        st.rerun()
            with btn_cols[len(classes) % len(btn_cols)]:
                if st.button("🗑 Пропустить", key=f"skip_{train_mode}_{top_crop.name}", width="stretch"):
                    label_inbox_crop(top_crop, train_mode, None)
                    st.rerun()

    # 2. Статистика датасета и кнопка обучения
    st.divider()
    dh1, dh2 = st.columns([2.6, 1.4], vertical_alignment="center")
    dh1.markdown("#### 🚀 2. Собранный датасет и обучение нейросети")
    if dh2.button("✏️ Проверить и поправить фото", width="stretch", key=f"open_ed_{train_mode}"):
        open_dataset_editor_dialog(train_mode, classes)
    stats = get_dataset_stats(train_mode, classes)
    stats_df = pd.DataFrame(
        [
            {
                "Имя / вид": k,
                "Собрано фото": v,
                "Статус": "✅ Готово к обучению" if v >= 10 else ("🟡 Минимум есть (лучше ≥ 10)" if v >= 3 else "⬜ Нужно ≥ 3 фото"),
            }
            for k, v in stats.items()
        ]
    )
    st.dataframe(stats_df, width="stretch", hide_index=True)

    ready_classes = sum(1 for v in stats.values() if v >= 3)
    c_ep, c_tog, c_go = st.columns([1.2, 1.3, 1.8], vertical_alignment="bottom")
    epochs = c_ep.slider("Эпохи обучения", 8, 30, 15, 1, key=f"ep_{train_mode}")
    use_cls = c_tog.checkbox(
        "Подписывать имена на видео",
        value=bool(cfg.get("use_custom_classifier", True)),
        key=f"use_cls_{train_mode}",
    )
    if use_cls != bool(cfg.get("use_custom_classifier", True)):
        cfg["use_custom_classifier"] = use_cls
        save_config(cfg)

    with c_go:
        if st.button(
            "🚀 Обучить нейросеть на моих фото",
            type="primary",
            disabled=ready_classes < 2,
            width="stretch",
            key=f"train_btn_{train_mode}",
        ):
            with st.spinner("Обучаю классификатор YOLO-cls на ваших фото (обычно 30–90 сек)..."):
                ok, msg, _ = train_custom_classifier(train_mode, epochs=int(epochs))
            if ok:
                st.success(msg)
                st.balloons()
            else:
                st.error(msg)


def render_log_and_settings_tab(visits_df: pd.DataFrame, cfg: dict[str, Any], is_demo: bool, mode: str = "bird") -> None:
    if not IS_PUBLIC_SERVER:
        running = is_monitor_running()
        st.markdown("#### Раздел станции и интерфейс")
        with st.container(border=True):
            ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.3], vertical_alignment="center")
            with ic1:
                section_mode = st.radio(
                    "Раздел станции",
                    ["bird", "cat"],
                    index=0 if mode == "bird" else 1,
                    format_func=lambda k: "🐦 Кормушка (Птицы)" if k == "bird" else "🐱 Полка (Коты)",
                    horizontal=True,
                    disabled=running,
                    help="Чтобы сменить раздел, сначала нажмите «⏸ Пауза» на главной",
                )
                if section_mode != mode and not running:
                    cfg["target_mode"] = section_mode
                    save_config(cfg)
                    st.rerun()
            with ic2:
                dark_default = cfg.get("ui_theme", "light") == "dark"
                dark_mode = st.toggle("🌙 Тёмная тема", value=dark_default, key="settings_dark_toggle")
                new_theme = "dark" if dark_mode else "light"
                if new_theme != cfg.get("ui_theme", "light"):
                    cfg["ui_theme"] = new_theme
                    save_config(cfg)
                    st.rerun()
            with ic3:
                ar_default = bool(cfg.get("auto_refresh", True))
                ar_now = st.toggle("Обновлять эфир (3 с)", value=ar_default, key="settings_ar_toggle")
                if ar_now != ar_default:
                    cfg["auto_refresh"] = ar_now
                    save_config(cfg)
                    st.rerun()
        st.divider()
        st.markdown("#### 🌐 Публичный сайт (прямой эфир в интернете)")
        with st.container(border=True):
            sync_on = is_cloud_sync_running()
            sync_st = read_cloud_sync_status()
            pub_url = str(sync_st.get("public_url") or "https://alexvm-de6b.dev.appwizzy.dev/birds/")
            sc1, sc2, sc3 = st.columns([2.2, 1.0, 1.0], vertical_alignment="center")
            if sync_on and sync_st.get("connected"):
                sc1.markdown(
                    f"🟢 **Онлайн-трансляция активна** · обновлено `{sync_st.get('updated_at', '')}` · "
                    f"[Открыть публичный сайт]({pub_url})"
                )
            elif sync_on:
                sc1.markdown(f"🟡 **Подключаюсь к серверу...** · [Публичный сайт]({pub_url})")
            else:
                sc1.markdown(f"⚪ **Трансляция выключена** *(данные пишутся только локально)* · [Публичный сайт]({pub_url})")
            if sc2.button("🌐 Включить", type="primary", disabled=sync_on, width="stretch", key="btn_cloud_start"):
                ok_c, msg_c = start_cloud_sync()
                st.toast(msg_c, icon="🌐" if ok_c else "⚠️")
                st.rerun()
            if sc3.button("⏹ Остановить", disabled=not sync_on, width="stretch", key="btn_cloud_stop"):
                ok_c, msg_c = stop_cloud_sync()
                st.toast(msg_c, icon="⏹" if ok_c else "⚠️")
                st.rerun()
        st.divider()
        render_camera_setup_panel(cfg)
        if mode == "bird":
            st.divider()
            st.markdown("#### 🌻 Датчик наполненности кормушки (настройка лотка и калибровка)")
            with st.container(border=True):
                show_food_ov = st.toggle(
                    "Подсвечивать слой семечек прямо на живом видео",
                    value=bool(cfg.get("show_food_overlay", True)),
                    key="settings_show_food_ov",
                )
                if show_food_ov != bool(cfg.get("show_food_overlay", True)):
                    cfg["show_food_overlay"] = show_food_ov
                    save_config(cfg)
                    st.info("Применится после перезапуска камеры («⏸ Пауза» → «▶ Запустить»).")

                src_path = (
                    LIVE_RAW_FRAME_PATH
                    if LIVE_RAW_FRAME_PATH.exists()
                    else (LIVE_FRAME_PATH if LIVE_FRAME_PATH.exists() else (ROOT_DIR / "data" / "live" / "calib_frame.jpg"))
                )
                frame_bgr = None
                if src_path.exists():
                    try:
                        buf = np.frombuffer(src_path.read_bytes(), dtype=np.uint8)
                        frame_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    except Exception:
                        frame_bgr = None

                tray_roi = list(cfg.get("tray_roi", [0.38, 0.55, 0.66, 0.81]))
                tc1, tc2 = st.columns(2)
                tx = tc1.slider("Лоток: слева – справа", 0.0, 1.0, (float(tray_roi[0]), float(tray_roi[2])), 0.01, key="tray_x")
                ty = tc2.slider("Лоток: сверху – снизу", 0.0, 1.0, (float(tray_roi[1]), float(tray_roi[3])), 0.01, key="tray_y")
                new_tray = [round(tx[0], 3), round(ty[0], 3), round(tx[1], 3), round(ty[1], 3)]

                cur_raw = None
                if frame_bgr is not None:
                    prev_rgb, prev_pct, cur_raw = render_tray_preview(frame_bgr, cfg, new_tray)
                    st.image(
                        prev_rgb,
                        caption=f"Золотистым выделен распознанный слой семечек · сейчас: {prev_pct:.0f}% (raw={cur_raw:.3f})",
                        width="stretch",
                    )
                else:
                    st.caption("Сделайте пробный снимок или запустите камеру, чтобы увидеть превью лотка.")

                fb1, fb2, fb3 = st.columns(3)
                if fb1.button("💾 Сохранить зону лотка", type="primary", width="stretch"):
                    cfg["tray_roi"] = new_tray
                    save_config(cfg)
                    st.success(f"Зона лотка сохранена: {new_tray}")
                if fb2.button("🌻 Это 100% (полная)", disabled=cur_raw is None, width="stretch"):
                    cfg["tray_roi"] = new_tray
                    cfg["food_cal_full"] = round(float(cur_raw), 4)
                    save_config(cfg)
                    st.success(f"Калибровка 100% сохранена (raw={cur_raw:.3f})!")
                    st.rerun()
                if fb3.button("⬜ Это 0% (пустая)", disabled=cur_raw is None, width="stretch"):
                    cfg["tray_roi"] = new_tray
                    cfg["food_cal_empty"] = round(float(cur_raw), 4)
                    save_config(cfg)
                    st.success(f"Калибровка 0% сохранена (raw={cur_raw:.3f})!")
                    st.rerun()
                st.caption(
                    f"Текущая калибровка: пустая = `{cfg.get('food_cal_empty', 0.10)}` · "
                    f"полная = `{cfg.get('food_cal_full', 0.82)}`"
                )
        st.divider()

    st.markdown("#### Журнал всех визитов")
    if visits_df.empty:
        st.caption("Записей пока нет.")
    else:
        dates = sorted(visits_df["date"].unique().tolist(), reverse=True)
        sel_date = st.selectbox("Показать дату", ["Все даты"] + dates)
        filtered = visits_df if sel_date == "Все даты" else visits_df[visits_df["date"] == sel_date]
        view_df = filtered.iloc[::-1].copy()
        view_df["Точность (%)"] = (view_df["max_conf"].astype(float) * 100.0).round(0).astype(int)
        if "species" not in view_df.columns:
            view_df["species"] = ""
        view_df["Вид"] = view_df["species"].fillna("").astype(str).replace("", "—")
        pretty_cols = {
            "visit_id": "№",
            "date": "Дата",
            "start_time": "Прилетела",
            "end_time": "Улетела",
            "duration_sec": "В кадре (с)",
            "max_birds": "Птиц",
            "Вид": "Вид",
            "Точность (%)": "Точность (%)",
        }
        show_cols = [c for c in pretty_cols if c in view_df.columns]
        st.dataframe(view_df[show_cols].rename(columns=pretty_cols), width="stretch", hide_index=True)
        st.download_button(
            "⬇ Скачать таблицу в Excel / CSV",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"visits_{sel_date}.csv",
            mime="text/csv",
        )

    if IS_PUBLIC_SERVER:
        return

    st.divider()
    st.markdown("#### 📍 Город и координаты (для расчёта восхода и заката)")
    with st.container(border=True):
        today_sun = compute_sun_table([date.today().strftime("%Y-%m-%d")], cfg).iloc[0]
        st.caption(
            f"Сейчас: **{cfg['city']}** (`{float(cfg['latitude']):.4f}°, {float(cfg['longitude']):.4f}°`) · "
            f"сегодня восход **{hours_to_hhmm(float(today_sun['sunrise_h']))}**, "
            f"закат **{hours_to_hhmm(float(today_sun['sunset_h']))}** (считается офлайн через `astral`)."
        )
        offline_payload = [
            {"name": name, "latitude": lat_c, "longitude": lon_c}
            for name, (lat_c, lon_c) in BELARUS_CITIES.items()
        ]
        ac_res = _CITY_AUTOCOMPLETE(
            key="city_live_autocomplete",
            data={"dark": cfg.get("ui_theme", "light") == "dark", "offline": offline_payload},
            on_picked_change=lambda: None,
        )
        picked = getattr(ac_res, "picked", None) if ac_res is not None else None
        if isinstance(picked, dict) and picked.get("name"):
            pick_ts = picked.get("ts")
            if pick_ts != st.session_state.get("_last_city_pick_ts"):
                st.session_state["_last_city_pick_ts"] = pick_ts
                cfg["city"] = str(picked["name"])
                cfg["latitude"] = round(float(picked["latitude"]), 4)
                cfg["longitude"] = round(float(picked["longitude"]), 4)
                save_config(cfg)
                st.toast(f"Город обновлён: {cfg['city']} ({cfg['latitude']:.4f}, {cfg['longitude']:.4f})", icon="📍")
                st.rerun()

    st.divider()
    st.markdown("#### Настройки станции")
    with st.form("settings_form"):
        col1, col2, col3 = st.columns(3)
        city = col1.text_input("Город", value=str(cfg["city"]))
        lat = col2.number_input("Широта", value=float(cfg["latitude"]), format="%.4f")
        lon = col3.number_input("Долгота", value=float(cfg["longitude"]), format="%.4f")

        col4, col5, col6 = st.columns(3)
        cam_idx = col4.number_input("Номер USB-камеры", min_value=0, max_value=10, value=int(cfg["camera_index"]))
        model_opts = ["yolo26x", "yolo26n"]
        cur_var = str(cfg.get("model_variant", "yolo26x"))
        if cur_var not in model_opts:
            cur_var = "yolo26x"
        model_var = col5.selectbox("Модель нейросети", model_opts, index=model_opts.index(cur_var))
        yolo_conf = col6.slider("Уверенность ИИ (порог)", 0.10, 0.85, float(cfg["yolo_conf"]), 0.02)

        col7, col8, col9 = st.columns(3)
        sched_start = col7.text_input("Утренний старт", value=str(cfg["schedule_start"]))
        sched_end = col8.text_input("Вечерний стоп", value=str(cfg["schedule_end"]))
        device = col9.selectbox("Ускоритель Intel OpenVINO", ["xpu", "cpu"], index=0 if cfg["inference_device"] == "xpu" else 1)

        col10, col11 = st.columns(2)
        target_fps = col10.slider("Частота видеопотока (FPS)", 4, 20, int(round(float(cfg.get("target_fps", 12)))), 1)
        visit_gap = col11.slider("Пауза склейки одного визита (сек)", 2.0, 30.0, float(cfg["visit_gap_sec"]), 1.0)

        if st.form_submit_button("💾 Сохранить настройки", type="primary"):
            cfg.update(
                {
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "camera_index": int(cam_idx),
                    "model_variant": model_var,
                    "inference_device": device,
                    "yolo_conf": float(yolo_conf),
                    "target_fps": float(target_fps),
                    "schedule_start": sched_start,
                    "schedule_end": sched_end,
                    "visit_gap_sec": float(visit_gap),
                }
            )
            save_config(cfg)
            st.success("Настройки сохранены!")

    st.divider()
    st.markdown("#### Архив погоды (Open-Meteo)")
    wdf = load_weather()
    st.caption(f"Сохранено локально дней погоды: **{len(wdf)}** (доступно даже без интернета).")
    if not is_demo and not visits_df.empty:
        if st.button("☁ Обновить погоду за дни наблюдений"):
            ok, msg = sync_weather_open_meteo(visits_df["date"].min(), visits_df["date"].max(), cfg)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()
    section_ru = "Коты" if mode == "cat" else "Птицы"
    st.markdown(f"#### Очистка журнала раздела «{section_ru}»")
    confirm_clear = st.checkbox(f"Подтверждаю удаление журнала и фото только в разделе «{section_ru}»")
    if st.button(f"🧹 Очистить журнал ({section_ru})", disabled=not confirm_clear):
        ok, msg = clear_visits_data(mode)
        if ok:
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    cur_mode = "bird" if IS_PUBLIC_SERVER else str(cfg.get("target_mode", "bird"))
    mode = "cat" if cur_mode == "cat" else "bird"
    if IS_PUBLIC_SERVER:
        dark_mode = bool(st.session_state.get("public_dark_theme", False))
    else:
        dark_mode = cfg.get("ui_theme", "light") == "dark"
    auto_refresh = bool(cfg.get("auto_refresh", True))
    is_demo = False
    real_visits = cached_load_visits(mode)

    with st.sidebar:
        sh1, sh2 = st.columns([3.4, 1.0], vertical_alignment="center")
        sh1.markdown("### 🐦 Умная кормушка" if mode == "bird" else "### 🐱 Умная полка котов")
        if sh2.button("", icon=":material/sync:", help="Обновить все данные и графики", width="stretch", key="sidebar_refresh"):
            st.cache_data.clear()
            st.session_state["just_refreshed"] = True
            st.rerun()
        st.caption(f"📍 {cfg['city']} · Онлайн-дневник кормушки")
        st.divider()

        if st.session_state.pop("just_refreshed", False):
            st.toast("Данные обновлены!", icon="✅")

        @st.fragment(run_every=(5 if IS_PUBLIC_SERVER else 3) if auto_refresh else None)
        def _sidebar_diary() -> None:
            status = read_live_status()
            cur_v = cached_load_visits(mode)
            skip_val = f"{status['hybrid_skip_pct']:.0f}%" if "hybrid_skip_pct" in status else "—"
            yolo_info = f"{status.get('yolo_last_ms', '—')} мс · {str(status.get('model', 'YOLO26x')).split()[0]}"

            today_iso = date.today().isoformat()
            f_str, l_str = "—", "—"
            cnt = 0
            pk_str = "—"
            total_all = len(cur_v)
            last_hist_date = str(cur_v["date"].max()) if not cur_v.empty else ""
            if not cur_v.empty:
                d_df = cur_v[cur_v["date"] == today_iso]
                if not d_df.empty:
                    cnt = len(d_df)
                    f_str = hours_to_hhmm(float(d_df["start_hour"].min()))
                    l_str = hours_to_hhmm(float(d_df["end_hour"].max()))
                    pk_h = int(d_df["start_hour"].astype(int).mode().iloc[0])
                    pk_str = f"{pk_h:02d}:00–{pk_h+1:02d}:00"

            visits_val = str(cnt)
            if mode == "cat":
                kpi_cards(
                    [
                        ("🐱", "Заходов", visits_val, "за сегодня", "#DCFCE7"),
                        ("⚡", "Экономия", skip_val, yolo_info, "#F3E8FF"),
                        ("⏰", "Первый", f_str, "первый визит", "#FEF3C7"),
                        ("🌙", "Последний", l_str, "крайний заход", "#E0F2FE"),
                    ],
                    compact=True,
                )
            else:
                days_total = int(cur_v["date"].nunique()) if not cur_v.empty else 0
                second_card = (
                    ("🌍", "Всего", f"{total_all:,}".replace(",", " "), f"за {days_total} дн.", "#F3E8FF")
                    if IS_PUBLIC_SERVER
                    else ("🌿", "Экономия", skip_val, yolo_info, "#F3E8FF")
                )
                kpi_cards(
                    [
                        ("🐦", "Прилётов", visits_val, "за сегодня", "#DCFCE7"),
                        second_card,
                        ("🌅", "Первый", f_str, "ранняя птица", "#FEF3C7"),
                        ("🌇", "Последний", l_str, "крайний визит", "#E0F2FE"),
                    ],
                    compact=True,
                )

                food_pct = status.get("food_pct")
                fb_frame = LIVE_RAW_FRAME_PATH if LIVE_RAW_FRAME_PATH.exists() else LIVE_FRAME_PATH
                if food_pct is None and fb_frame.exists():
                    try:
                        arr = np.frombuffer(fb_frame.read_bytes(), dtype=np.uint8)
                        f_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if f_img is not None:
                            food_pct, _ = measure_food_level(f_img, cfg)
                    except Exception:
                        food_pct = None
                if food_pct is not None:
                    fp = float(food_pct)
                    bar_col = "#22C55E" if fp >= 50 else ("#F59E0B" if fp >= 20 else "#EF4444")
                    hint = "Семечек достаточно" if fp >= 50 else ("Уровень снижается" if fp >= 20 else "⚠️ Пора подсыпать семечки!")
                    food_html = (
                        '<div class="food-card">'
                        f'<div class="food-top"><span>🌻 Корм в лотке</span><span style="color:{bar_col};">{fp:.0f}%</span></div>'
                        f'<div class="food-track"><div class="food-fill" style="width:{fp:.1f}%;background:{bar_col};"></div></div>'
                        f'<div class="food-sub">{hint}</div>'
                        "</div>"
                    )
                    st.markdown(food_html, unsafe_allow_html=True)

            if cnt == 0:
                empty_txt = (
                    "Сегодня пока тихо — ждём первого кота на полках!"
                    if mode == "cat"
                    else "Сегодня пока тихо — ждём первую птичку на кормушке!"
                )
                hist_note = (
                    f"<br><span style='opacity:0.8;font-size:0.85rem;'>Всего в журнале: <b>{total_all}</b> (посл. день: {last_hist_date})</span>"
                    if total_all > 0
                    else ""
                )
                st.markdown(
                    f'<div class="guide-card"><b>{"🐾 Дневник полки" if mode == "cat" else "📖 Дневник кормушки"} · {today_iso}</b><br>{empty_txt}{hist_note}</div>',
                    unsafe_allow_html=True,
                )
                return

            if mode == "cat":
                diary_html = (
                    '<div class="guide-card">'
                    f"<b>🐾 Дневник полки · {today_iso}</b><br><br>"
                    f"• Пик активности: <b>{pk_str}</b><br>"
                    f"• Заходов сегодня: <b>{cnt}</b>"
                    "</div>"
                )
            else:
                diary_html = (
                    '<div class="guide-card">'
                    f"<b>📖 Дневник кормушки · {today_iso}</b><br><br>"
                    f"• Самый активный час: <b>{pk_str}</b><br>"
                    f"• Визитов сегодня: <b>{cnt}</b>"
                    "</div>"
                )
            st.markdown(diary_html, unsafe_allow_html=True)

        _sidebar_diary()

        if IS_PUBLIC_SERVER:
            st.divider()
            st.toggle("🌙 Тёмная тема", key="public_dark_theme")

    if IS_PUBLIC_SERVER:
        dark_mode = bool(st.session_state.get("public_dark_theme", False))
    inject_theme_css(dark=dark_mode)

    if is_demo:
        visits_df, weather_df = generate_demo_dataset(cfg)
    else:
        visits_df, weather_df = real_visits, cached_load_weather()

    render_hero(cfg, read_live_status(), is_demo=is_demo, mode=mode)

    if IS_PUBLIC_SERVER:
        tab1, tab_guests, tab2, tab3, tab4 = st.tabs(
            [
                "🏡 Эфир",
                "🐦 Наши гости",
                "☀️ Ритмы и выводы",
                "⚡ Как работает ИИ",
                "📋 Журнал",
            ]
        )
        with tab1:
            render_live_panel(auto_refresh=auto_refresh, cfg=cfg, visits_df=visits_df, is_demo=is_demo, mode=mode)
        with tab_guests:
            render_guests_tab(visits_df, cfg)
        with tab2:
            render_analytics_tab(visits_df, weather_df, cfg, is_demo=is_demo, dark=dark_mode)
        with tab3:
            render_benchmark_tab(dark=dark_mode)
        with tab4:
            render_log_and_settings_tab(visits_df, cfg, is_demo=is_demo, mode=mode)
        return

    if mode == "cat":
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "🐾 Полка сейчас",
                "📊 Активность котов",
                "🎓 Обучить ИИ",
                "⚡ Как работает ИИ",
                "⚙️ Настройки",
            ]
        )
        with tab1:
            render_live_panel(auto_refresh=auto_refresh, cfg=cfg, visits_df=visits_df, is_demo=is_demo, mode=mode)
        with tab2:
            render_analytics_tab(visits_df, weather_df, cfg, is_demo=is_demo, dark=dark_mode)
        with tab3:
            render_trainer_tab(cfg)
        with tab4:
            render_benchmark_tab(dark=dark_mode)
        with tab5:
            render_log_and_settings_tab(visits_df, cfg, is_demo=is_demo, mode=mode)
        return

    tab1, tab_guests, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🏡 Эфир",
            "🐦 Наши гости",
            "☀️ Ритмы",
            "🎓 Обучить ИИ",
            "⚡ Как работает ИИ",
            "⚙️ Настройки",
        ]
    )
    with tab1:
        render_live_panel(auto_refresh=auto_refresh, cfg=cfg, visits_df=visits_df, is_demo=is_demo, mode=mode)
    with tab_guests:
        render_guests_tab(visits_df, cfg)
    with tab2:
        render_analytics_tab(visits_df, weather_df, cfg, is_demo=is_demo, dark=dark_mode)
    with tab3:
        render_trainer_tab(cfg)
    with tab4:
        render_benchmark_tab(dark=dark_mode)
    with tab5:
        render_log_and_settings_tab(visits_df, cfg, is_demo=is_demo, mode=mode)


if __name__ == "__main__":
    main()
