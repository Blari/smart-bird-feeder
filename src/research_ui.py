"""Локальные инструменты исследователя и общие фильтры аналитики."""
from datetime import date, datetime
import json

import pandas as pd
import streamlit as st

from archive_station import backup, ROOT
from config import ROOT_DIR, REVIEW_BIRD_CLASSES
from db import research_data, add_experiment, review_visit
from research import CAL, RULE, EVENTS, calendar, associations, report
from analytics import build_daily_summary


def experiment_form(events):
    st.markdown("#### Журнал экспериментов")
    with st.form("feed_event", clear_on_submit=True):
        a,b,c = st.columns(3)
        day = a.date_input("Дата события", max_value=date.today())
        clock = b.time_input("Время", step=60)
        action = c.selectbox("Событие", ["Досыпали", "Корм закончился", "Сменили смесь", "Наблюдение"])
        a,b = st.columns([3,1])
        feed = a.text_input("Корм или состав смеси", max_chars=120)
        grams = b.number_input("Масса, г", min_value=0., value=None)
        note = st.text_input("Условия и наблюдения", max_chars=500)
        if st.form_submit_button("Добавить запись", type="primary"):
            stamp = datetime.combine(day, clock)
            if stamp > datetime.now() or not (feed.strip() or note.strip()):
                st.warning("Укажите корм или описание и проверьте время события.")
            else:
                add_experiment(stamp.isoformat(" ", timespec="minutes"), action, feed.strip(), grams, note.strip())
                st.rerun()
    if not events.empty:
        st.dataframe(events[list(EVENTS)].rename(columns=EVENTS), hide_index=True, width="stretch")


def select_days(visits, weather, food, cfg, public):
    coverage, events, tracks = research_data()
    cal = calendar(visits, food, coverage, cfg)
    if cal.empty:
        if not public:
            experiment_form(events)
        st.info("Здесь появится календарь после первого наблюдения.")
        return None
    with st.container(key="period"):
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        dates = left.date_input("Период наблюдений", value=(date.fromisoformat(cal.date.min()), date.today()),
                                min_value=date.fromisoformat(cal.date.min()), max_value=date.today(), format="DD.MM.YYYY")
        report_slot = right.empty()
    filters = st.expander("Отбор дней и пропуски")
    strict = filters.checkbox("Только подтверждённые дни", help="Исключить архивные дни без поминутного журнала камеры.")
    if len(dates) != 2:
        st.info("Выберите конец периода.")
        return None
    start, end = [d.isoformat() for d in dates]
    cal = cal[cal.date.between(start,end)].copy()
    if strict:
        cal["used"] = cal.status.eq("Полный")
    excluded = filters.multiselect("Исключить даты из расчётов", cal.loc[cal.used, "date"].tolist(),
                              placeholder="Например, дни со сменой корма")
    cal.loc[cal.date.isin(excluded),"used"] = False
    estimated = int((cal.used & cal.status.eq("Оценка")).sum())
    st.caption(f"Включено дней — {int(cal.used.sum())} из {len(cal)}. "
               f"Полнота наблюдений оценена косвенно для {estimated} дн." if estimated else
               f"Включено дней — {int(cal.used.sum())} из {len(cal)}.")
    with filters:
        st.caption(RULE + " Пропуск — самый длинный перерыв внутри окна. Прочерк означает отсутствие точных замеров.")
        st.dataframe(cal.iloc[::-1].rename(columns=CAL), hide_index=True, width="stretch")
    sel = cal.loc[cal.used,"date"]
    results = st.container(key='study')
    if not public:
        with st.expander("Эксперименты и подкормка"):
            experiment_form(events)
        with st.expander("Траектории отдельных птиц · эксперимент"):
            st.caption("Траектория связывает рамки в пределах одного эпизода. Требуется минимум два кадра. "
                       "Птица может получить новую траекторию после перекрытия или паузы более 2,5 с. "
                       "Отдельные траектории не позволяют определить число уникальных особей.")
            t = tracks[tracks.date.between(start, end)].copy()
            if t.empty:
                st.info("Здесь появятся подтверждённые траектории за выбранный период, включая неполные дни.")
            else:
                t["Секунд"] = (pd.to_datetime(t.end) - pd.to_datetime(t.start)).dt.total_seconds().round(1)
                st.write(f"Траекторий за период — {len(t)}. Эпизодов с траекториями — {t.visit_id.nunique()}.")
                t = t.rename(columns=dict(date="Дата",visit_id="Эпизод",track_id="Трек",start="Начало",end="Конец",
                                          frames="Кадры",species="Вид",conf="Средняя уверенность"))
                st.dataframe(t, hide_index=True, width="stretch")
                st.download_button("Скачать траектории", t.to_csv(index=False).encode("utf-8-sig"), "tracks.csv")
    if sel.empty:
        st.info("Нет завершённых дней для сравнения. Проверьте период и условия отбора.")
        return None
    subset = visits[visits.date.isin(sel)].copy()
    daily = build_daily_summary(subset, cfg, weather_df=weather, observed_dates=sel.tolist())
    if not public:
        ev = events[events.happened.str[:10].between(start, end)] if len(events) else events
        report_slot.download_button("Отчёт НПК", report(daily, subset, cal, ev, cfg["city"]).encode("utf-8"),
                           f"NPK_{start}_{end}.html", mime="text/html", type="primary", icon=":material/download:", width="stretch", help="Скачать отчёт НПК с графиками для печати или сохранения в PDF")

    with st.expander("Связь с погодой и освещённостью"):
        st.caption("Коэффициент Пирсона рассчитан по доступным парам за выбранные дни. Нужно минимум три пары "
                   "и разброс по обоим показателям. Яркость измеряется камерой во время визитов.")
        st.dataframe(associations(daily), hide_index=True, width="stretch")
    if subset.empty:
        st.info("За выбранные дни визитов не зарегистрировано.")
        return None
    return subset, daily, results


def review_panel(filtered, cfg, cache):
    with st.expander("Проверить и исправить вид по фотографии"):
        visits = filtered.iloc[::-1].set_index("visit_id")
        pending = visits[(visits.suggestion != "") & ~visits.reviewed.astype(bool)]
        if len(pending) and st.checkbox(f"Только предположения о лазоревке ({len(pending)})"):
            visits = pending
        key = st.selectbox("Номер эпизода", visits.index.tolist(), key="check_visit",
                           help="Начните вводить номер из таблицы. Для смены даты используйте фильтр над таблицей.")
        if key is None:
            return
        row = visits.loc[key]
        a,b = st.columns([1.3,1])
        photo = (ROOT_DIR / row.image_path).resolve()
        if photo.is_relative_to(ROOT_DIR / "data" / "visits") and photo.is_file():
            a.image(str(photo), width="stretch")
        else:
            a.info("Кадр отсутствует.")
        with b:
            st.write(f"{row.date} · {row.start_time} · до {row.max_birds} птиц")
            st.text(f"Модель — {row.suggestion + '?' if row.suggestion else row.model_species or 'без метки'}")
            names = list(dict.fromkeys(["Без метки", "Несколько видов", *cfg["custom_classes"]["bird"],
                                        *REVIEW_BIRD_CLASSES, "Другая птица", row.species or "Без метки"]))
            label = st.selectbox("Метка эпизода", names, index=names.index(row.species or "Без метки"), key=f"fix_{key}")
            st.caption("Исправление применяется локально. Исходная метка и фото сохраняются.")
            save = st.button("Подтвердить метку", type="primary")
            reset = st.button("Вернуть метку модели", disabled=not row.reviewed)
            if save or reset:
                review_visit("bird", key, None if reset else ("" if label == "Без метки" else label))
                cache.clear()
                st.rerun()


def backup_panel():
    with st.expander("Резервные копии и восстановление запуска"):
        from station_start import startup_path, enable_startup
        st.caption("Монитор ежедневно копирует базу, настройки и новые фото визитов в data/backups на этом диске.")
        manifests = list(ROOT.glob("*/manifest.json"))
        if manifests:
            path = max(manifests, key=lambda p:p.stat().st_mtime)
            meta = json.loads(path.read_text(encoding="utf-8"))
            st.text(f"Последняя копия — {meta['created'].replace('T',' ')} · фото {meta['photos']} · пропущено {len(meta['missing'])}")
        if st.button("Создать копию сейчас"):
            try:
                with st.spinner("Копирование…"):
                    dest = backup(manual=True)
                st.success(str(dest))
            except Exception as exc:
                st.error(f"Копирование не завершилось. {exc}")
        startup = startup_path()
        if startup:
            enabled = startup.exists()
            st.caption("Автозапуск после входа в Windows откроет локальный сервер дашборда. "
                       "Камера возобновит работу по расписанию, если перед перезагрузкой наблюдение было включено. "
                       "Пауза сохраняется. Публикация на сервер не включается.")
            if st.button("Отключить автозапуск" if enabled else "Включить автозапуск при входе в Windows"):
                enable_startup(not enabled)
                st.rerun()
