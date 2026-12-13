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

from db import fetch_visits_df
from research import with_review_fields
from research_ui import select_days, review_panel, backup_panel
from analytics import (
    BELARUS_CITIES,
    build_daily_summary,
    compute_sun_table,
    generate_demo_dataset,
    geocode_city_open_meteo,
    hours_to_hhmm,
    load_weather,
    sync_weather_open_meteo,
)
from benchmark import get_reference_benchmark_df, run_video_benchmark
from config import (
    BENCHMARK_DIR,
    DEFAULT_BIRD_CLASSES, REVIEW_BIRD_CLASSES,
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
from food_meter import load_food_log, render_tray_preview
from station_view import branding, daily_panel, daylight, portraits, cover, pause_scene, show_still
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
    return fetch_visits_df(mode)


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
    initial_sidebar_state="collapsed",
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
  --ac-border-focus: #779a7b;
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
  --ac-border-focus: #285c45;
  --ac-text: #1F2937;
  --ac-muted: #64748B;
  --ac-list-bg: #FFFFFF;
  --ac-hover: #F2F7F3;
  --ac-badge-bg: #e8f0e2;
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
<div class="player">
  <img alt="Эфир с камеры" />
  <div class="wait" role="status">Подключение к камере…</div>
  <div class="live"><i></i>В эфире</div>
  <div class="controls">
    <button class="layers" aria-pressed="false" title="Показать или скрыть рамки распознавания">
      <svg viewBox="0 0 24 24"><path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/><rect x="8" y="8" width="8" height="8" rx="1"/></svg>
      Разметка</button>
    <button class="expand" title="На весь экран" aria-label="На весь экран">
      <svg viewBox="0 0 24 24"><path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/></svg>
    </button>
  </div>
</div>
"""
_MJPEG_CSS = """
.player{position:relative;width:100%;aspect-ratio:16/9;overflow:hidden;border-radius:18px;
background:#243931;color:white;font:500 14px 'Segoe UI',sans-serif}
.player:fullscreen{border-radius:0;background:#111;width:100%;height:100%}
img{display:block;width:100%;height:100%;object-fit:contain;opacity:0}
.wait{position:absolute;inset:0;display:grid;place-items:center}
.ready img{opacity:1}.ready .wait,.player:not(.ready) .live,button[hidden]{display:none}
.live,.controls,button{display:flex;align-items:center;gap:8px}
.live,button{background:rgba(18,34,27,.73);color:#fff;border:0;border-radius:8px;padding:0 12px;height:36px;font:inherit;backdrop-filter:blur(8px)}
.live,.controls{position:absolute;z-index:2}
.live{top:16px;left:16px;font-size:13px;font-weight:600;letter-spacing:.015em;border-radius:20px}
.live i{width:7px;height:7px;background:#ff8573;border-radius:50%;box-shadow:0 0 0 4px #ff857324}
.controls{bottom:16px;right:16px}
button{cursor:pointer;min-width:36px;justify-content:center}
button:hover {background:#162e24}
button[aria-pressed=true]{background:#fafbf6;color:#184434}
button:focus-visible {outline:3px solid #ffd47c;outline-offset:2px}
.expand{padding:0}
svg{width:18px;height:18px;stroke:currentColor;stroke-width:1.75;fill:none;stroke-linecap:round;stroke-linejoin:round}
@media(max-width:500px){.live{top:10px;left:10px;height:29px;font-size:12px;padding:0 9px}
.controls{bottom:10px;right:10px}button{height:34px;font-size:12px}}
"""
_MJPEG_JS = """
export default function({data,parentElement}) {
  const box=parentElement.querySelector('.player');
  const img=box.querySelector('img'), wait=box.querySelector('.wait');
  const layers=box.querySelector('.layers'), expand=box.querySelector('.expand');
  layers.hidden=!data.clean;
  const connect=()=>{
    clearTimeout(box.retry);
    const raw=data.clean && layers.getAttribute('aria-pressed')!=='true';
    const url=raw ? data.clean : data.url;
    box.current=url;
    img.src=url+(url.includes('?')?'&':'?')+'t='+Date.now();
  };
  img.onload=()=>{box.classList.add('ready');clearTimeout(box.retry)};
  img.onerror=()=>{
    if(data.clean && box.current===data.clean) {
      layers.setAttribute('aria-pressed','true');connect();return;
    }
    box.classList.remove('ready');
    wait.textContent='Ожидаем видеопоток…';
    clearTimeout(box.retry);
    box.retry=setTimeout(()=>{if(box.isConnected) connect()},2000);
  };
  layers.onclick=()=>{
    layers.setAttribute('aria-pressed',String(layers.getAttribute('aria-pressed')!=='true'));
    connect();
  };
  expand.onclick=async()=>{
    try {
      if(document.fullscreenElement) await document.exitFullscreen();
      else await box.requestFullscreen();
    } catch {window.open(box.current,'_blank','noopener')}
  };
  box.onfullscreenchange=()=>{
    expand.title=document.fullscreenElement?'Свернуть':'На весь экран';
    expand.setAttribute('aria-label',expand.title);
  };
  if(!box.current || box.current!==(data.clean && layers.getAttribute('aria-pressed')!=='true' ? data.clean : data.url)) connect();
}
"""

_LIVE_MJPEG_VIEWER = st.components.v2.component(
    "birdfeeder_mjpeg_viewer",
    html=_MJPEG_HTML,
    css=_MJPEG_CSS,
    js=_MJPEG_JS,
)


def inject_theme_css(dark: bool) -> None:
    css = (ROOT_DIR / "src" / "station.css").read_text(encoding="utf-8")
    marker = '<span class="station-dark" hidden></span>' if dark else ""
    st.markdown(f"<style>{css}</style>{marker}", unsafe_allow_html=True)


def plotly_theme_kwargs(dark: bool) -> dict[str, Any]:
    if dark:
        return {
            "template": "plotly_dark",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "#1d3029",
            "font": dict(color="#e0e9dd", family="Inter, Segoe UI, sans-serif"),
        }
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#fffefa",
        "font": dict(color="#213b33", family="Segoe UI, sans-serif"),
    }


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
    if status.get("state") in ("sleeping", "stopped", "reconnecting"):
        return False
    try:
        import requests as _req

        r = _req.get(PUBLIC_RELAY_HEALTH_URL, timeout=0.35)
        if r.status_code == 200 and r.json().get("live"):
            return True
    except Exception:
        pass
    upd = str(status.get("updated_at", "") or "")
    st_val = str(status.get("state", "offline") or "offline")
    if upd and st_val not in ("sleeping", "stopped", "offline", "reconnecting"):
        try:
            dt = datetime.strptime(upd, "%Y-%m-%d %H:%M:%S")
            if abs((datetime.now() - dt).total_seconds()) <= 45:
                return True
        except Exception:
            pass
    return False


def render_hero(cfg, mode):
    running = not IS_PUBLIC_SERVER and is_monitor_running()
    with st.container(key="mast"):
        mark, refresh, control = st.columns([8,1,1], vertical_alignment="center")
        with mark:
            branding(cfg, mode == "cat")
        if refresh.button("", icon=":material/refresh:", help="Обновить данные", key="hero_refresh"):
            st.cache_data.clear()
            st.rerun()
        if IS_PUBLIC_SERVER:
            control.toggle("Тёмная тема", key="public_dark_theme")
        elif control.button("Пауза" if running else "Запустить", type="primary",
                            icon=":material/pause:" if running else ":material/play_arrow:",
                            help="Поставить наблюдение на паузу" if running else "Запустить наблюдение",
                            key="hero_stop" if running else "hero_start"):
            ok, msg = stop_monitor() if running else start_monitor(ignore_schedule=False, preview=False)
            if ok:
                st.rerun()
            st.error(msg)


def render_camera_setup_panel(cfg: dict[str, Any]) -> None:
    """Настройка камеры, рамки ROI и запись тестового клипа (живёт во вкладке «Настройки»)."""
    running = is_monitor_running()
    with st.expander("Камера, зона наблюдения и тестовая запись"):
        if running:
            st.info("Чтобы искать камеры, двигать рамку или записать ролик, сначала нажмите «Пауза» в шапке сверху.")
        cam_feedback: tuple[str, str] | None = None
        col_cam1, col_cam2, col_cam3 = st.columns([1.4, 1.4, 1.6], vertical_alignment="bottom")
        with col_cam1:
            if st.button("Найти камеры", disabled=running, width="stretch"):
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
            if st.button("Сделать пробный снимок", disabled=running, width="stretch"):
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
            st.caption("Нажмите «Сделать пробный снимок», чтобы увидеть кадр и легко выставить рамку.")

        b_save, b_clip = st.columns(2)
        with b_save:
            if st.button("Сохранить рамку", type="primary", width="stretch"):
                cfg["roi"] = new_roi
                save_config(cfg)
                st.success("Рамка сохранена!")
        with b_clip:
            if st.button("Записать 20-сек видео для теста ИИ", disabled=running, width="stretch"):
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


@st.dialog("Сохранить клип")
def save_clip_dialog():
    st.write("Последние 8 секунд эфира появятся в разделе «Наши гости».")
    selected = st.selectbox("Вид птицы", [item["key"] for item in SPECIES_CATALOG], key="live_clip_species")
    if st.button("Сохранить", type="primary", key="btn_save_live_clip"):
        request_clip_capture(species_to_slug(selected), seconds=8)
        st.session_state["clip_requested"] = True
        st.rerun()


def render_live_panel(auto_refresh: bool, cfg: dict[str, Any], visits_df: pd.DataFrame, is_demo: bool, mode: str = "bird") -> None:
    interval = (5 if IS_PUBLIC_SERVER else 3) if auto_refresh else None
    is_cat = mode == "cat"
    status = read_live_status()

    def available(current):
        if IS_PUBLIC_SERVER:
            return bool(PUBLIC_STREAM_URL) and _is_public_stream_live(current)
        return is_monitor_running() and current.get("state") not in ("sleeping", "reconnecting")

    running = available(status)
    host = _get_browser_host()
    url = PUBLIC_STREAM_URL if IS_PUBLIC_SERVER else f"http://{host}:{int(cfg.get('stream_port',8502))}/stream"
    clean = ""
    if not IS_PUBLIC_SERVER and not is_cat and status.get("clean_stream") and host in {"127.0.0.1","localhost"}:
        clean = url.removesuffix("stream") + "clean"

    @st.fragment(run_every=interval)
    def summary():
        live = read_live_status()
        if available(live) != running:
            st.rerun()
        data = visits_df if is_demo else cached_load_visits(mode)
        today = date.today().isoformat()
        dates = sorted({today, *(d for d in data.date.dropna().unique() if d <= today)})
        selected = st.session_state.get("view_date_" + mode)
        if selected not in dates:
            selected = today
        day = data[data.date == selected]
        last_food = None
        if not is_cat and not is_demo and (selected != today or live.get("food_pct") is None):
            measurements = cached_load_food_log()
            history = measurements[measurements.date == selected]
            if not history.empty:
                last_food = history.iloc[-1]
        daily_panel(day, live, selected, dates, is_cat, last_food)

    @st.fragment(run_every=60 if auto_refresh else None)
    def sun_clock():
        st.markdown(daylight(cfg), unsafe_allow_html=True)

    if st.session_state.pop("clip_requested", False):
        st.toast("Клип отправлен на сохранение")

    with st.container(key="observation"):
        left, right = st.columns([69,31],gap="medium")
        with left, st.container(key="camera"):
            still = None
            if running:
                _LIVE_MJPEG_VIEWER(key="mjpeg_main_stream", data={"url":url,"clean":clean})
            else:
                state = status.get("state")
                reason = "Эфир недоступен" if IS_PUBLIC_SERVER else "Эфир на паузе"
                if state == "sleeping":
                    reason = f"Камера отдыхает до {cfg['schedule_start']}"
                elif state == "reconnecting":
                    reason = "Подключаем камеру"
                still = LIVE_RAW_FRAME_PATH if not IS_PUBLIC_SERVER and LIVE_RAW_FRAME_PATH.is_file() else LIVE_FRAME_PATH
                if not is_cat:
                    @st.fragment(run_every=60 if auto_refresh else None)
                    def landscape():
                        pause_scene(reason, cfg)

                    landscape()
                elif still.is_file():
                    st.image(str(still),width="stretch")
                    updated = datetime.fromtimestamp(still.stat().st_mtime).strftime("%d.%m, %H:%M")
                    st.caption(f"{reason} · Последний кадр {updated}")
                else:
                    st.markdown(f'<div class="offline-note">{reason}</div>',unsafe_allow_html=True)
            with st.container(key="tools"):
                clip_available = running and not (IS_PUBLIC_SERVER or is_cat)
                controls = st.columns([5,2,1] if clip_available else [5,1],vertical_alignment="center")
                with controls[0]:
                    sun_clock()
                if running:
                    controls[-1].link_button("",clean or url,icon=":material/open_in_new:",help="Открыть видео в новой вкладке")
                elif not is_cat and still and still.is_file():
                    if controls[-1].button("Последний кадр", icon=":material/photo_camera:", help="Последний кадр с камеры", key="show_still"):
                        show_still(still)
                if clip_available and controls[1].button("Сохранить клип",icon=":material/videocam:",help="Сохранить последние 8 секунд"):
                    save_clip_dialog()
        with right:
            summary()

    if not is_cat:
        portraits(IS_PUBLIC_SERVER)

    @st.fragment(run_every=interval)
    def _live_feed_gallery() -> None:
        feed_df = visits_df if is_demo else cached_load_visits(mode)
        title_prefix = "Последние снимки котов" if is_cat else "Последние кадры с камеры"
        total_n = len(feed_df)
        exp_label = f"{title_prefix} (всего в журнале {total_n})" if total_n else title_prefix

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
                            f'в кадре {row["duration_sec"]} с · детектор {int(round(float(row["max_conf"])*100))}%'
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

    st.caption(f"Справочник птиц · {total_photos_all} фото · {total_videos_all} видео")
    options = [bird[0]["title"] for bird in visible_species]
    if not options:
        st.info("В справочнике пока нет фотографий.")
        return
    selected = st.selectbox("Птица", options, label_visibility="collapsed", width=340)
    for item, sp_df, photos, videos in visible_species:
        if item["title"] != selected:
            continue
        slug = item["slug"]
        total_sp = len(sp_df)
        today_sp = int((sp_df["date"] == today_iso).sum()) if total_sp > 0 else 0
        avg_dur = f"{float(sp_df['duration_sec'].mean()):.0f} с" if total_sp > 0 else "—"
        fav_hour = f"{int(sp_df['start_hour'].astype(int).mode().iloc[0]):02d}:00" if total_sp > 0 else "—"
        total_label = f"{total_sp:,}".replace(",", " ") if total_sp > 0 else ("по фото" if photos else "0")

        with st.container(key="bird-profile"):
            photo = cover(item, IS_PUBLIC_SERVER)
            if photo:
                photo_col, bio = st.columns([1, 2.3], gap="medium")
                photo_col.image(str(photo), width="stretch")
            else:
                bio = st.container()
            hdr_html = (
                '<div class="sp-header">'
                "<div>"
                f'<div class="sp-title">{item["title"]}</div>'
                f'<div class="sp-sub"><em>{item["latin"]}</em> · по-белорусски: {item["bel"]}</div>'
                "</div>"
                f'<span class="sp-badge">{item["badge"]}</span>'
                "</div>"
            )
            bio.markdown(hdr_html, unsafe_allow_html=True)

            stats_html = (
                '<div class="sp-stats-grid">'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Всего прилётов</div><div class="sp-stat-val">{total_label}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Сегодня</div><div class="sp-stat-val">{today_sp}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Любимый час</div><div class="sp-stat-val">{fav_hour}</div></div>'
                f'<div class="sp-stat"><div class="sp-stat-lbl">Средний визит</div><div class="sp-stat-val">{avg_dur}</div></div>'
                "</div>"
            )
            bio.markdown(stats_html, unsafe_allow_html=True)

            facts_html = (
                '<div class="sp-facts">'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Как отличить:</span> {item["looks"]}</div>'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Чем питается:</span> {item["diet"]}</div>'
                f'<div class="sp-fact-item"><span class="sp-fact-k">Интересный факт:</span> {item["fact"]}</div>'
                "</div>"
            )
            bio.markdown(facts_html, unsafe_allow_html=True)

            if photos:
                st.caption(f"Наши фото с кормушки ({len(photos)})")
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
                st.caption("Фото этого вида пока нет — появятся, как только гость заглянет в кадр.")

            if videos:
                st.caption(f"Короткие видео с кормушки ({len(videos)})")
                show_videos = videos[:4]
                v_cols = st.columns(min(len(show_videos), 2), gap="medium")
                for idx_v, v_path in enumerate(show_videos):
                    with v_cols[idx_v % len(v_cols)]:
                        st.video(str(v_path))
                        st.caption(_format_clip_caption(v_path))
            else:
                if IS_PUBLIC_SERVER:
                    st.caption("Короткие видео появятся здесь автоматически после следующих прилётов.")
                else:
                    st.caption("Видеоклипов пока нет — нажмите «Сохранить клип» под эфиром или дождитесь автозаписи.")

            if not IS_PUBLIC_SERVER:
                with st.expander("Добавить или убрать фото и видео", expanded=False):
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
                        if del_choice != "— выберите файл —" and st.button("Удалить выбранный", key=f"guest_del_btn_{slug}"):
                            for p in all_media:
                                if p.name == del_choice:
                                    delete_gallery_media(p)
                                    st.toast(f"Удалено: {del_choice}", icon="🗑️")
                                    st.rerun()


def render_analytics_tab(visits_df: pd.DataFrame, weather_df: pd.DataFrame, cfg: dict[str, Any], is_demo: bool, dark: bool) -> None:
    pt = plotly_theme_kwargs(dark)
    grid_color = "rgba(148,163,184,0.14)" if dark else "#E2E8F0"
    cat_mode = cfg.get("target_mode") == "cat" and not IS_PUBLIC_SERVER
    if cat_mode:
        if visits_df.empty:
            st.info("Нет записей.")
            return
        daily = build_daily_summary(visits_df, cfg, weather_df)
        results = st.container()
    else:
        selected = select_days(visits_df, weather_df, cached_load_food_log(), cfg, IS_PUBLIC_SERVER)
        if selected is None:
            return
        visits_df, daily, results = selected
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
        f'В среднем птицы прилетают <b>{start_phrase}</b> и последний раз появляются <b>{end_phrase}</b>. '
        f'Между первым и последним визитом проходит около <b>{win_human}</b> ({avg_window:.0f} мин).'
        "</div>"
    )
    with results:
        kpi_cards(
            [
                ("📅", "Дней наблюдений", str(len(daily)), f"{daily['date'].min()} → {daily['date'].max()}", "#E0F2FE"),
                ("🐦", "Всего визитов", f"{len(visits_df):,}".replace(",", " "), f"в среднем {daily['visits_count'].mean():.0f} в день", "#e8f0e2"),
                ("🌅", "Старт от восхода", format_offset(avg_start_off), f"среднее окно: {avg_window:.0f} мин", "#FEF3C7"),
                ("🌇", "Финиш от заката", format_offset(avg_end_off), "относительно захода солнца", "#F3E8FF"),
            ]
        )

        if not cat_mode:
            st.markdown(insight, unsafe_allow_html=True)
    results.caption(f"Суммарное присутствие — {daily.total_min.sum():.1f} мин. "
               f"В {int((visits_df.max_birds > 1).sum())} эпизодах камера заметила несколько {'котов' if cat_mode else 'птиц'}. "
               "Метка относится ко всему эпизоду. Длительность включает короткие перерывы.")
    # Сводная таблица по дням (удобно для сравнения и выгрузки в работу НПК)
    summary_rows: list[dict[str, Any]] = []
    for _, r in daily.sort_values("date", ascending=False).iterrows():
        dt_str = str(r["date"])
        dd = visits_df[visits_df["date"] == dt_str]
        if dd.empty:
            summary_rows.append({"Дата": dt_str, "Визитов": 0, "Суммарно (мин)": 0.0})
            continue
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
                "Суммарно (мин)": round(float(r["total_min"]), 1),
                "Ср. визит (с)": round(float(r["avg_duration_sec"]), 1),
                "Пиковый час": f"{pk_h:02d}:00 ({pk_cnt})",
                "Погода": w_str,
                "Метки видов": sp_str,
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    sh1, sh2 = st.columns([3.0, 1.2], vertical_alignment="center")
    sh1.markdown("#### Сводка по дням")
    sh2.download_button(
        "Скачать сводку (CSV)",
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
            st.markdown("#### Кто прилетает чаще всего (по видам)")
            sp_stats_rows: list[dict[str, Any]] = []
            total_known = len(sp_known)
            for sp_name, grp_sp in sp_known.groupby("species_clean"):
                pk_h_sp = int(grp_sp["start_hour"].astype(int).mode().iloc[0])
                sp_stats_rows.append(
                    {
                        "Вид": str(sp_name),
                        "Визитов": int(len(grp_sp)),
                        "Доля (%)": round(len(grp_sp) / total_known * 100.0, 1),
                        "Суммарно (мин)": round(float(grp_sp.duration_sec.sum()/60), 1),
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
                    color_discrete_sequence=["#779a7b", "#be9249", "#87a99f", "#756c59", "#b07468"],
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
                        f"*(ещё {unlabeled_n} без метки)*."
                    )

    st.markdown("#### Время прилётов и световой день")
    fig_win = go.Figure()
    fig_win.add_trace(go.Scatter(x=daily["date"], y=daily["sunrise_h"], mode="lines", name="Восход", line=dict(color="#be9249", width=2)))
    fig_win.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["sunset_h"],
            mode="lines",
            name="Закат",
            fill="tonexty",
            fillcolor="rgba(251, 191, 36, 0.14)" if dark else "rgba(251, 191, 36, 0.18)",
            line=dict(color="#bc7045", width=2),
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
            line=dict(color="#779a7b", width=3),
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
            line=dict(color="#87a99f" if dark else "#4c786d", width=3),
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

    st.markdown("#### Активность по часам")
    tmp_hm = visits_df.copy()
    tmp_hm["hour_bin"] = tmp_hm["start_hour"].astype(int)
    pivot = tmp_hm.pivot_table(index="hour_bin", columns="date", values="visit_id", aggfunc="count", fill_value=0)
    all_hours = list(range(max(6, int(pivot.index.min())), min(20, int(pivot.index.max()) + 1)))
    pivot = pivot.reindex(index=all_hours, columns=daily.date.tolist(), fill_value=0)
    hm_scale = (
        [[0.0, "#151D2E"], [0.25, "#115E59"], [0.65, "#779a7b"], [1.0, "#FACC15"]]
        if dark
        else [[0.0, "#FAF6EE"], [0.25, "#cddcc6"], [0.65, "#779a7b"], [1.0, "#ad722f"]]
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
        st.markdown("#### Распределение визитов")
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
            color_continuous_scale=["#87a99f", "#779a7b", "#be9249"],
        )
        fig_prof.update_traces(
            marker_line_width=0,
            hovertemplate="Время: <b>%{x}</b><br>Визитов: <b>%{y}</b><extra></extra>",
        )
        fig_prof.update_layout(**pt, coloraxis_showscale=False, height=340, margin=dict(l=30, r=15, t=20, b=30))
        st.plotly_chart(fig_prof, width="stretch", theme=None)

    with col_b:
        st.markdown("#### Погода и активность")
        from research import FACTORS, METRICS
        x1,x2 = st.columns(2)
        factor = x1.selectbox("Условие", list(FACTORS), format_func=FACTORS.get)
        metric = x2.selectbox("Показатель", list(METRICS), index=1, format_func=METRICS.get)
        valid = daily.dropna(subset=[factor, metric])
        if len(valid) >= 3 and valid[factor].nunique() > 1 and valid[metric].nunique() > 1:
            corr = valid[factor].corr(valid[metric])
            fig = px.scatter(valid, x=factor, y=metric, hover_name="date", labels={**FACTORS, **METRICS},
                             color_discrete_sequence=["#285c45"])
            coef = np.polyfit(valid[factor], valid[metric], 1)
            xs = np.array([valid[factor].min(), valid[factor].max()])
            fig.add_scatter(x=xs, y=np.polyval(coef, xs), mode="lines", line=dict(dash="dot", color="#64748B"))
            fig.update_layout(**pt, showlegend=False, height=265, margin=dict(l=20,r=15,t=10,b=30))
            st.plotly_chart(fig, width="stretch", theme=None)
            st.caption(f"Коэффициент Пирсона **r = {corr:+.3f}** · дней **{len(valid)}**. "
                       "Это наблюдаемая связь. Она не доказывает влияние одного фактора на другой.")
        else:
            st.caption("Для расчёта нужны минимум три дня с измерениями и изменяющиеся значения обоих показателей.")

    st.markdown("#### Яркость кадра во время визитов")
    if len(daily) >= 4:
        med_br = float(daily["avg_brightness"].median())
        daily["sky"] = np.where(daily["avg_brightness"] < med_br, "Ниже медианы", "Медиана и выше")
        daily.loc[daily.avg_brightness.isna(), "sky"] = None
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
            .rename(columns={"sky": "Яркость"})
        )
        st.dataframe(grp, width="stretch", hide_index=True)
    else:
        st.caption("Сравнение по яркости откроется после 4 дней наблюдений.")

    if cat_mode:
        return
    food_df = cached_load_food_log()
    food_df = food_df[food_df.date.isin(daily.date)]
    if not food_df.empty and len(food_df) >= 2:
        st.markdown("#### Заполненность лотка (%)")
        fig_food = px.area(
            food_df,
            x="timestamp",
            y="food_pct",
            labels={"timestamp": "Время", "food_pct": "Наполненность (%)"},
            color_discrete_sequence=["#b88e48"],
        )
        fig_food.update_traces(hovertemplate="Время: <b>%{x}</b><br>Корм: <b>%{y:.0f}%</b><extra></extra>")
        fig_food.update_layout(**pt, yaxis=dict(range=[0, 105]), height=290, margin=dict(l=35, r=15, t=15, b=30))
        st.plotly_chart(fig_food, width="stretch", theme=None)


def render_benchmark_tab(dark: bool) -> None:
    pt = plotly_theme_kwargs(dark)
    bdf = get_reference_benchmark_df()
    live = read_live_status()
    skip = live.get("hybrid_skip_pct")
    speed = live.get("yolo_last_ms")
    cfg_now = load_config()
    v_all = cached_load_visits("bird")
    sp_list: list[str] = []
    if not v_all.empty and "species" in v_all.columns:
        sp_vals = v_all["species"].fillna("").astype(str).str.strip()
        sp_list = [k for k in sp_vals.value_counts().index if k not in ("", "Несколько видов", "Другая птица")]
    species_val = str(len(sp_list)) if sp_list else "ИИ"
    species_sub = ", ".join(sp_list) if sp_list else "обучается на реальных фото"

    st.markdown(
        '<div class="story-card">'
        '<b>Как это работает простыми словами:</b><br>'
        '<b>Ждём движения:</b> когда на кормушке тихо, программа не тратит силы впустую и лишь периодически проверяет кадры нейросетью.<br>'
        '<b>Ищем птицу:</b> как только что-то шевельнулось, включается нейросеть и отличает настоящую птицу от снега, теней и машин за окном.<br>'
        '<b>Узнаём вид и считаем корм:</b> наша модель сама определяет, кто прилетел, сохраняет лучшее фото в дневник, а датчик следит за уровнем семечек в лотке.'
        "</div>",
        unsafe_allow_html=True,
    )

    kpi_cards(
        [
            ("🛡️", "Пропуск кадров", f"{skip:.1f}%" if skip is not None else "—", "без вызова YOLO за сеанс", "#F3E8FF"),
            ("⚡", "Время ИИ", f"{speed:.0f} мс" if speed else "—", "последняя обработка кадра", "#e8f0e2"),
            ("🐦", "Виды в журнале", species_val, species_sub, "#E0F2FE"),
            ("☀️", "По солнцу", str(cfg_now.get("city", "Минск")), "точный восход и закат каждый день", "#FEF3C7"),
        ]
    )

    if not IS_PUBLIC_SERVER:
        videos = sorted(BENCHMARK_DIR.glob("*.mp4")) + sorted(BENCHMARK_DIR.glob("*.avi"))
        with st.expander("Запустить живой тест скорости на видеоролике", expanded=False):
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
                    if st.button("Запустить тест алгоритмов", type="primary", width="stretch"):
                        with st.spinner("Сравниваю скорость разных режимов работы..."):
                            res = run_video_benchmark(sel_vid, max_frames=int(max_fr), stride=int(stride))
                        st.success(f"Готово! Результаты обновлены ({len(res)} режимов).")

    with st.expander("Технические подробности и замеры скорости (для любознательных)", expanded=False):
        st.caption(
            "Здесь показано сравнение обычной проверки каждого кадра и нашего умного режима "
            "(сначала быстрый поиск движения OpenCV, и только потом нейросеть YOLO на видеокарте Intel Arc)."
        )
        st.caption("Данные из сохранённого теста." if (BENCHMARK_DIR / "benchmark_results.csv").exists() else "Справочные значения. На станции ещё нет сохранённого теста.")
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


@st.dialog("Пакетная разметка фото", width="large")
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

    if top3.button("Выбрать все", width="stretch", key=f"dlg_all_{train_mode}"):
        for p in batch:
            st.session_state[f"pick_{train_mode}_{p.name}"] = True
        st.rerun(scope="fragment")
    if top4.button("Снять все", width="stretch", key=f"dlg_none_{train_mode}"):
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
                f"{cname} ({len(selected)})",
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
            f"Удалить ({len(selected)})",
            disabled=len(selected) == 0,
            width="stretch",
            key=f"dlg_del_{train_mode}",
        ):
            for p in selected:
                label_inbox_crop(p, train_mode, None)
                st.session_state.pop(f"pick_{train_mode}_{p.name}", None)
            st.toast(f"Удалено {len(selected)} фото", icon="🗑")
            st.rerun()


@st.dialog("Просмотр и правка собранного датасета", width="large")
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

    if top3.button("Выбрать стр.", width="stretch", key=f"ed_all_{train_mode}_{cur_cls}_{page}"):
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
            f"Удалить ({len(selected)})",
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
    mode_labels = {"bird": "Птицы (виды на кормушке)", "cat": "Коты (имена питомцев)"}
    train_mode = st.radio(
        "Какую модель обучаем",
        ["cat", "bird"],
        index=0 if cur_mode == "cat" else 1,
        format_func=lambda k: mode_labels[k],
        horizontal=True,
    )

    custom_classes_map: dict[str, list[str]] = dict(cfg.get("custom_classes", {}))
    default_list = ["Васька", "Мини", "Третий кот"] if train_mode == "cat" else DEFAULT_BIRD_CLASSES
    classes = list(custom_classes_map.get(train_mode, default_list))

    meta = load_custom_model_meta(train_mode)
    if meta:
        cls_names = ", ".join(meta.get("classes", {}).values())
        acc = meta.get("accuracy_top1_pct", "—")
        st.markdown(
            f'<div class="story-card">'
            f'<b>Своя модель обучена ({meta.get("trained_at", "")}):</b> доля верных ответов на проверочной выборке <b>{acc}%</b> · '
            f'узнаёт: <b>{cls_names}</b>. '
            f'После нового обучения перезапустите мониторинг.'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption("Оценка на проверочных фото не гарантирует такую же точность в эфире. "
                   "Соседние кадры могут быть похожи, а редкие виды представлены мало.")
        if train_mode == "bird":
            pending = [f"«{name}?»" for name in REVIEW_BIRD_CLASSES if name in meta.get("classes", {}).values()]
            if pending:
                st.info(f"Подтвердите подсказки {' и '.join(pending)} в журнале. До проверки эпизод остаётся без вида.")
        vc = meta.get("validation_counts", {})
        hits = meta.get("validation_correct", {})
        st.dataframe(pd.DataFrame([{"Метка": k, "Всего фото": n, "На проверке": vc.get(k),
                                    "Распознано верно": hits.get(k)} for k,n in meta.get("counts", {}).items()]),
                     width="stretch", hide_index=True)
    else:
        st.markdown(
            '<div class="story-card">'
            '<b>Интерактивное обучение (Human-in-the-Loop):</b> впишите имена/виды ниже, разметьте пойманные '
            'камерой портреты (можно сразу пачкой по 24 шт.) и нажмите <b>«Обучить нейросеть»</b>. '
            'После обучения перезапустите мониторинг, чтобы увидеть подписи на видео.'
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
        if c2.button("Сохранить имена", width="stretch", key=f"save_cls_{train_mode}"):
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
    st.markdown("#### Разметка снимков")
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
            "Пакетная разметка (сразу кучей)",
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
                    if st.button(f"{cname}", key=f"lbl_{train_mode}_{top_crop.name}_{idx}", width="stretch"):
                        label_inbox_crop(top_crop, train_mode, cname)
                        st.toast(f"Добавлено в «{cname}»", icon="✅")
                        st.rerun()
            with btn_cols[len(classes) % len(btn_cols)]:
                if st.button("Пропустить", key=f"skip_{train_mode}_{top_crop.name}", width="stretch"):
                    label_inbox_crop(top_crop, train_mode, None)
                    st.rerun()

    # 2. Статистика датасета и кнопка обучения
    st.divider()
    dh1, dh2 = st.columns([2.6, 1.4], vertical_alignment="center")
    dh1.markdown("#### 2. Собранный датасет и обучение нейросети")
    if dh2.button("Проверить и поправить фото", width="stretch", key=f"open_ed_{train_mode}"):
        open_dataset_editor_dialog(train_mode, classes)
    stats = get_dataset_stats(train_mode, classes)
    stats_df = pd.DataFrame(
        [
            {
                "Имя / вид": k,
                "Собрано фото": v,
                "Статус": "Готово к обучению" if v >= 10 else ("Минимум есть (лучше ≥ 10)" if v >= 3 else "⬜ Нужно ≥ 3 фото"),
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
            "Обучить нейросеть на моих фото",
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


def render_journal(visits_df, cfg, mode):
    st.markdown("#### Журнал визитов")
    if visits_df.empty:
        st.caption("Записей пока нет.")
    else:
        dates = sorted(visits_df["date"].unique().tolist(), reverse=True)
        sel_date = st.selectbox("Показать дату", ["Все даты"] + dates, width=320)
        filtered = visits_df if sel_date == "Все даты" else visits_df[visits_df["date"] == sel_date]
        if not IS_PUBLIC_SERVER and mode == "bird":
            review_panel(filtered, cfg, cached_load_visits)
        view_df = filtered.iloc[::-1].copy()
        view_df["Проверено"] = view_df["reviewed"].astype(bool)
        view_df["Подсказка"] = view_df["suggestion"].where(~view_df["Проверено"], "")
        view_df["Детектор (%)"] = (view_df["max_conf"].astype(float) * 100.0).round(0).astype(int)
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
            "Проверено": "Проверено",
            "Подсказка": "Подсказка",
            "Детектор (%)": "Детектор (%)",
        }
        show_cols = [c for c in pretty_cols if c in view_df.columns]
        st.dataframe(view_df[show_cols].rename(columns=pretty_cols), width="stretch", hide_index=True)
        st.download_button(
            "Скачать таблицу в Excel / CSV",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"visits_{sel_date}.csv",
            mime="text/csv",
        )


def render_log_and_settings_tab(visits_df: pd.DataFrame, cfg: dict[str, Any], is_demo: bool, mode: str = "bird") -> None:
    if not IS_PUBLIC_SERVER:
        running = is_monitor_running()
        st.markdown("#### Станция и интерфейс")
        with st.container(border=True):
            ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.3], vertical_alignment="center")
            with ic1:
                section_mode = st.radio(
                    "Раздел станции",
                    ["bird", "cat"],
                    index=0 if mode == "bird" else 1,
                    format_func=lambda k: "Кормушка (Птицы)" if k == "bird" else "Полка (Коты)",
                    horizontal=True,
                    disabled=running,
                    help="Чтобы сменить раздел, сначала нажмите «Пауза» на главной",
                )
                if section_mode != mode and not running:
                    cfg["target_mode"] = section_mode
                    save_config(cfg)
                    st.rerun()
            with ic2:
                dark_default = cfg.get("ui_theme", "light") == "dark"
                dark_mode = st.toggle("Тёмная тема", value=dark_default, key="settings_dark_toggle")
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
        with st.expander("Трансляция на публичный сайт"):
            sync_on = is_cloud_sync_running()
            sync_st = read_cloud_sync_status()
            pub_url = str(sync_st.get("public_url") or "https://alexvm-de6b.dev.appwizzy.dev/birds/")
            sc1, sc2, sc3 = st.columns([2.2, 1.0, 1.0], vertical_alignment="center")
            if sync_on and sync_st.get("connected"):
                sc1.markdown(
                    f"**Онлайн-трансляция активна** · обновлено `{sync_st.get('updated_at', '')}` · "
                    f"[Открыть публичный сайт]({pub_url})"
                )
            elif sync_on:
                sc1.markdown(f"**Подключаюсь к серверу...** · [Публичный сайт]({pub_url})")
            else:
                sc1.markdown(f"**Трансляция выключена** *(данные пишутся только локально)* · [Публичный сайт]({pub_url})")
            if sc2.button("Включить", type="primary", disabled=sync_on, width="stretch", key="btn_cloud_start"):
                ok_c, msg_c = start_cloud_sync()
                st.toast(msg_c, icon="🌐" if ok_c else "⚠️")
                st.rerun()
            if sc3.button("Остановить", disabled=not sync_on, width="stretch", key="btn_cloud_stop"):
                ok_c, msg_c = stop_cloud_sync()
                st.toast(msg_c, icon="⏹" if ok_c else "⚠️")
                st.rerun()
        render_camera_setup_panel(cfg)
        if mode == "bird":
            with st.expander("Лоток и калибровка датчика корма"):
                show_food_ov = st.toggle(
                    "Подсвечивать корм в режиме «Разметка»",
                    value=bool(cfg.get("show_food_overlay", True)),
                    key="settings_show_food_ov",
                )
                if show_food_ov != bool(cfg.get("show_food_overlay", True)):
                    cfg["show_food_overlay"] = show_food_ov
                    save_config(cfg)
                    st.info("Применится после перезапуска камеры («Пауза» → «Запустить»).")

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
                if fb1.button("Сохранить зону лотка", type="primary", width="stretch"):
                    cfg["tray_roi"] = new_tray
                    save_config(cfg)
                    st.success(f"Зона лотка сохранена: {new_tray}")
                if fb2.button("Это 100% (полная)", disabled=cur_raw is None, width="stretch"):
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

    if IS_PUBLIC_SERVER:
        return

    with st.expander("Город и координаты"):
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

    with st.expander("Расписание, распознавание и видеопоток"):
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

            track = st.checkbox("Экспериментальные траектории птиц", value=cfg.get("track_birds", True))
            st.caption("Расписание применяется в течение 15 секунд. Одинаковое время означает круглосуточную работу. "
                       "Остальные параметры вступят в силу при следующем запуске монитора.")
            if st.form_submit_button("Сохранить настройки", type="primary"):
                try:
                    for val in (sched_start, sched_end):
                        datetime.strptime(val, "%H:%M")
                except ValueError:
                    st.error("Проверьте время начала и конца. Используйте формат ЧЧ:ММ.")
                    return
                cfg["track_birds"] = track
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

    backup_panel()
    with st.expander("Архив погоды"):
        wdf = load_weather()
        st.caption(f"Сохранено локально дней погоды: **{len(wdf)}** (доступно даже без интернета).")
        if not is_demo and not visits_df.empty:
            if st.button("Обновить погоду за дни наблюдений"):
                ok, msg = sync_weather_open_meteo(visits_df["date"].min(), visits_df["date"].max(), cfg)
                if ok:
                    cached_load_weather.clear()
                    st.rerun()
                else:
                    st.error(msg)

    section_ru = "Коты" if mode == "cat" else "Птицы"
    with st.expander(f"Очистка журнала «{section_ru}»"):
        confirm_clear = st.checkbox(f"Подтверждаю удаление журнала и фото только в разделе «{section_ru}»")
        if st.button(f"Очистить журнал ({section_ru})", disabled=not confirm_clear):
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

    inject_theme_css(dark=dark_mode)

    if is_demo:
        visits_df, weather_df = generate_demo_dataset(cfg)
    else:
        visits_df, weather_df = real_visits, cached_load_weather()
    # Проверяем формат после чтения из кэша, включая данные старых сеансов.
    visits_df = with_review_fields(visits_df)

    render_hero(cfg, mode)

    labels = ["Эфир", "Наши гости", "Ритмы", "Журнал"] if mode == "bird" else ["Эфир", "Активность", "Журнал"]
    labels += ["Как работает ИИ"] if IS_PUBLIC_SERVER else ["Обучение ИИ", "Настройки"]
    icons = {"Эфир": "sensors", "Наши гости": "raven", "Ритмы": "bar_chart", "Журнал": "menu_book",
             "Активность": "bar_chart", "Обучение ИИ": "school", "Настройки": "tune", "Как работает ИИ": "school"}
    tabs = dict(zip(labels, st.tabs([f":material/{icons[name]}: {name}" for name in labels])))
    with tabs["Эфир"]:
        render_live_panel(auto_refresh, cfg, visits_df, is_demo, mode)
    if mode == "bird":
        with tabs["Наши гости"]:
            render_guests_tab(visits_df, cfg)
    with tabs["Ритмы" if mode == "bird" else "Активность"]:
        render_analytics_tab(visits_df, weather_df, cfg, is_demo, dark_mode)
    with tabs["Журнал"]:
        render_journal(visits_df, cfg, mode)
    if IS_PUBLIC_SERVER:
        with tabs["Как работает ИИ"]:
            render_benchmark_tab(dark_mode)
    else:
        with tabs["Обучение ИИ"]:
            with st.expander("Как работает ИИ и проверка скорости"):
                render_benchmark_tab(dark_mode)
            render_trainer_tab(cfg)
        with tabs["Настройки"]:
            render_log_and_settings_tab(visits_df, cfg, is_demo, mode)


if __name__ == "__main__":
    main()
