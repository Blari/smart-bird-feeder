"""Просмотр визитов выбранного дня и получасовых интервалов."""
from datetime import date
from html import escape

import streamlit as st

from analytics import hours_to_hhmm
from config import ROOT_DIR, VISITS_DIR


def period_label(slot):
    return f"{hours_to_hhmm(slot / 2)}–{hours_to_hhmm((slot + 1) / 2)}"


def album_rows(day, slot):
    rows = day if slot == -1 else day[(day.start_hour * 2).astype(int) == slot]
    return rows.sort_values(["start_time", "visit_id"]).reset_index(drop=True)


def visit_photo(value):
    """Показываем только файлы из архива визитов, в том числе на публичной станции."""
    if not isinstance(value, str) or not value:
        return None
    path = (ROOT_DIR / value.replace("\\", "/")).resolve()
    if (path.is_relative_to(VISITS_DIR.resolve()) and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            and path.is_file()):
        return path
    return None


def _jump(index):
    st.session_state.album_frame = index + 1


@st.dialog("Дневник наблюдений", width="large")
def _album(rows, label, cat):
    size = len(rows)
    idx = min(max(int(st.session_state.album_frame) - 1, 0), size - 1)
    row = rows.iloc[idx]
    photo = visit_photo(row.image_path)
    species = str(row.species or "").strip() or ("Кот" if cat else "Вид не определён")
    if row.get("reviewed", False):
        species += " · проверено"
    with st.container(key="visit-album"):
        st.html(f'<div class="album-info"><span>{escape(label)}</span><span>{idx + 1} из {size}</span></div>')
        if photo:
            st.image(str(photo), width="stretch")
        else:
            st.info("У этого визита нет сохранённого снимка.")
        with st.container(key="film-controls"):
            back, center, forward = st.columns([1, 7, 1], vertical_alignment="center")
            back.button("", icon=":material/chevron_left:", help="Предыдущий визит",
                        on_click=_jump, args=(idx-1,), disabled=idx == 0, key="previous_frame")
            center.html(f'<div class="album-caption"><strong>{escape(species)}</strong>'
                        f'<span>{escape(str(row.start_time))} · {row.duration_sec:g} с</span></div>')
            forward.button("", icon=":material/chevron_right:", help="Следующий визит",
                           on_click=_jump, args=(idx+1,), disabled=idx == size-1, key="next_frame")
        if size > 1:
            st.slider("Перейти к визиту", min_value=1, max_value=size, key="album_frame",
                      label_visibility="collapsed", format="%d", help="Перемещайтесь по снимкам в хронологическом порядке.")


def open_album(day, slot, cat=False):
    if not isinstance(slot, int) or not -1 <= slot < 48:
        return
    rows = album_rows(day, slot)
    if rows.empty:
        return
    stamp = date.fromisoformat(rows.iloc[0].date).strftime("%d.%m.%Y")
    label = stamp + (" · Весь день" if slot == -1 else f" · {period_label(slot)}")
    _jump(0)
    _album(rows, label, cat)
