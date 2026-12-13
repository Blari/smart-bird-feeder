"""Визуальные компоненты локальной и публичной станции."""
from base64 import b64encode
from datetime import date, datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from analytics import compute_sun_table, hours_to_hhmm
from config import DATASET_DIR
from visit_album import open_album, period_label
from species_guide import SPECIES_CATALOG, get_species_media

HERE = Path(__file__).parent
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
PORTRAITS = {"great_tit": "20261204_152226_336032", "nuthatch": "20261204_151820_150334",
             "blue_tit": "20261206_163211_976409", "sparrow": "20261211_125341",
             "hawfinch": "20261213_122529_538989"}
BIRD = """<svg class="logomark" width="57" height="53" viewBox="0 0 74 64" aria-hidden="true">
<path d="M25 35 2 50l17-4-7 6 22-10" fill="#243f38"/>
<path d="M14 43Q19 27 37 18C47-4 66 8 62 25Q59 42 43 47 28 51 14 43" fill="#dcae45"/>
<path d="M42 13Q23 19 14 43Q38 44 51 24Z" fill="#819261"/>
<path d="M12 45Q22 26 35 25T46 31Q43 43 12 45" fill="#2c514a"/>
<path d="M19 40Q30 29 42 30" stroke="#fff9dd" stroke-width="2.1" fill="none"/>
<path d="M37 18Q44-1 59 9L63 15 73 18 62 21Q59 30 55 31L48 45 47 31Q37 22 37 18" fill="#1b3831"/>
<path d="M43 18Q49 12 58 20 57 29 49 25 43 22 43 18" fill="#fffdf3"/>
<circle cx="55" cy="14" r="1.7" fill="#fffef9"/>
<path d="m33 48-3 6m14-8-2 7M14 56l47-5" fill="none" stroke="#465b43" stroke-width="2" stroke-linecap="round"/>
<path d="M53 51Q57 40 68 41 63 50 53 51M55 52Q64 51 69 57 57 58 55 52" fill="#7e9563"/>
</svg>"""
ICONS = {
    "arrow": '<path d="m9 6 6 6-6 6"/>',
    "album": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="m21 16-5-5-9 9"/>',
    "place": '<path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.8"/>',
    "seed": '<path d="M5 21c-3-7 0-14 15-18 1 14-6 19-15 18ZM4 22l11-12"/>',
    "rise": '<path d="M2 18h20M6 22h12M6 18a6 6 0 0 1 12 0M12 9V2m-3 3 3-3 3 3M5 11 3 9m16 2 2-2"/>',
    "set": '<path d="M2 18h20M6 22h12M6 18a6 6 0 0 1 12 0M12 2v7m-3-3 3 3 3-3M5 11 3 9m16 2 2-2"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
}


def icon(key):
    return (f'<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round">{ICONS[key]}</svg>')


def branding(cfg, cat=False):
    title = "Умная полка" if cat else "Умная кормушка"
    logo = '<svg class="logomark" viewBox="0 0 64 64" width="50" height="50" aria-hidden="true"><path fill="#557866" d="M7 6l16 11h18L57 6v26a25 22 0 1 1-50 0Z"/><path d="M16 31h9m14 0h9M29 38l3 3 3-3" stroke="#f8f8ef" stroke-width="3" fill="none"/></svg>' if cat else BIRD
    st.markdown(f'<div class="brand">{logo}<h1>{title}</h1>'
                f'<span class="place">{icon("place")}{escape(cfg["city"])}</span></div>', unsafe_allow_html=True)


_PANEL = st.components.v2.component(
    "observation_day",
    isolate_styles=False,
    html='<div class="day-root"></div>',
    js="""
    export default function({data, parentElement, setTriggerValue}) {
        const root = parentElement.querySelector('.day-root');
        if (root.source !== data.html) {
            root.innerHTML = data.html;
            root.source = data.html;
        }
        root.onclick = (event) => {
            const btn = event.target.closest("button");
            if (!btn || btn.disabled) return;
            if (btn.dataset.day) setTriggerValue('day',btn.dataset.day);
            if (btn.dataset.slot) setTriggerValue('slot',Number(btn.dataset.slot));
        };
    }
    """,
)


def day_header(stamp, selected, dates):
    index = dates.index(selected)
    prev_date = dates[index-1] if index else ""
    following = dates[index+1] if index+1 < len(dates) else ""
    def arrow(target, side, title):
        disabled = "" if target else "disabled"
        return (f'<button type="button" class="turn-page {side}" data-day="{escape(target)}" '
                f'aria-label="{title}" title="{title}" {disabled}>{icon("arrow")}</button>')
    today = selected == date.today().isoformat()
    title = "Сегодня" if today else stamp
    secondary = stamp if today else selected[:4]
    return (f'<div class="day-head"><h2>{title}</h2><span>{secondary}</span>'
            f'<div class="day-arrows">{arrow(prev_date,"prev","Предыдущий день наблюдений")}'
            f'{arrow(following,"next","Следующий день наблюдений")}</div></div>')


def activity(day):
    """Получасовые интервалы, включая нулевые. Границы расширяются при ранних и поздних визитах."""
    start = min(8, int(day.start_hour.min())) if len(day) else 8
    stop = max(18, int(day.start_hour.max()) + 1) if len(day) else 18
    counts = (day.start_hour * 2).astype(int).value_counts()
    peak = int(counts.max()) if len(counts) else 0
    bars = []
    for i in range(2*start, 2*stop):
        count = int(counts.get(i, 0))
        title = f"{period_label(i)} · {count}"
        h = max(3, count / max(1,peak) * 100)
        tint = "peak" if count == peak and count else "bar" if count else "empty"
        disabled = "" if count else "disabled"
        bars.append(f'<button type="button" data-slot="{i}" data-tip="{title}" aria-label="{title}" {disabled}>'
                    f'<i class="{tint}" style="height:{h:.2f}%"></i></button>')
    labels = "".join(f"<span>{hours_to_hhmm(start + i * (stop-start)/5)}</span>" for i in range(6))
    return f'<div class="histogram">{"".join(bars)}</div><div class="axis">{labels}</div>'


def pause_scene(reason, cfg):
    """Показываем оформление отдельно от реального последнего кадра."""
    now = datetime.now(ZoneInfo(cfg["timezone"]))
    sun = compute_sun_table([now.date().isoformat()], cfg).iloc[0]
    sky = "day" if sun.sunrise_h <= now.hour + now.minute / 60 < sun.sunset_h else "night"
    illustration = (HERE / "tit.svg").read_text(encoding="utf-8")
    art = b64encode(illustration.replace("<svg ", f'<svg class="{sky}" ', 1).encode()).decode("ascii")
    subtitle = ""
    if reason == "Эфир на паузе":
        subtitle = f'Расписание наблюдений · {escape(cfg["schedule_start"])} — {escape(cfg["schedule_end"])}'
    st.markdown(
        f'<div class="rest" style="background-image:url(data:image/svg+xml;base64,{art})">'
        '<div class="rest-copy"><div class="pause-symbol" aria-hidden="true"></div>'
        f'<div class="rest-title">{escape(reason)}</div>'
        f'<div class="rest-time">{subtitle}</div></div></div>', unsafe_allow_html=True)


@st.dialog("Последний кадр с камеры", width="large")
def show_still(still):
    if not still.is_file():
        st.info("Снимок больше недоступен.")
        return
    stamp = datetime.fromtimestamp(still.stat().st_mtime)
    st.image(str(still), width="stretch")
    st.caption(stamp.strftime("Камера · %d.%m.%Y в %H:%M"))


def daily_panel(day, status, selected, dates, cat=False, last_food=None):
    day_date = date.fromisoformat(selected)
    stamp = f"{day_date.day} {MONTHS[day_date.month-1]}"
    n = len(day)
    word = "визитов" if 11 <= n % 100 <= 14 else "визит" if n%10 == 1 else "визита" if 2 <= n%10 <= 4 else "визитов"
    first = hours_to_hhmm(day.start_hour.min()) if n else "—"
    last = hours_to_hhmm(day.end_hour.max()) if n else "—"
    peak = int(day.start_hour.astype(int).mode().iloc[0]) if n else None
    peak_time = f"{peak:02d}:00–{peak+1:02d}:00" if n else "—"
    food = status.get("food_pct") if day_date == date.today() else None
    bottom = ""
    if not cat:
        stamp_food = ""
        if food is None and last_food is not None and last_food["date"] == selected:
            food = last_food["food_pct"]
            stamp_food = f'<time>в {escape(str(last_food["timestamp"])[11:16])}</time>'
        if food is not None:
            pct = max(0, min(100, round(food)))
            bottom = (f'<div class="feed-meter"><div>{icon("seed")}Корм в лотке{stamp_food}<b>{pct}%</b></div>'
                      f'<div class="gauge"><i style="width:{pct}%"></i></div></div>')
        else:
            bottom = f'<div class="feed-meter"><div>{icon("seed")}Корм в лотке<b>Нет замеров</b></div></div>'
    else:
        bottom = f'<div class="feed-meter">Время на полке <b>{day.duration_sec.sum()/60:.1f} мин</b></div>'
    first_label, last_label = ("Первый визит", "Последний визит") if cat else ("Первый прилёт", "Последний прилёт")
    show_all = (f'<button type="button" class="view-day" data-slot="-1" aria-label="Смотреть визиты за день">'
                f'{icon("album")}Снимки</button>') if n else ""
    html = (
        f'<section class="today-panel">{day_header(stamp, selected, dates)}'
        f'<div class="day-count"><div><strong>{n}</strong> {word}</div>{show_all}</div>'
        f'<div class="chart" role="group" aria-label="Визиты по полчаса. Самый активный час {peak_time}">'
        f'{activity(day)}</div>'
        f'<div class="day-pair"><div><span>{first_label}</span><b>{first}</b></div>'
        f'<div><span>{last_label}</span><b>{last}</b></div></div>'
        f'<div class="peak-hour">{icon("clock")}Пик активности<b>{peak_time}</b></div>'
        f'{bottom}</section>')
    event = _PANEL(key="observation_day_cat" if cat else "observation_day_bird",
                   data={"html": html}, on_day_change=lambda: None, on_slot_change=lambda: None)
    destination = getattr(event, "day", None)
    if destination in dates and destination != selected:
        st.session_state["view_date_" + ("cat" if cat else "bird")] = (
            None if destination == date.today().isoformat() else destination)
        st.rerun(scope="fragment")
    slot = getattr(event, "slot", None)
    if slot is not None:
        open_album(day, slot, cat)


def daylight(cfg, now=None):
    now = now or datetime.now(ZoneInfo(cfg["timezone"]))
    sun = compute_sun_table([now.date().isoformat()], cfg).iloc[0]
    span = sun.sunset_h - sun.sunrise_h
    progress = (now.hour + now.minute / 60 - sun.sunrise_h) / max(span, 1 / 60)
    pct = min(100, max(0, progress * 100))
    phase = "sun" if 0 <= progress <= 1 else "moon"
    title = (f"Сейчас {now:%H:%M} · Рассвет {hours_to_hhmm(sun.dawn_h)} · "
             f"Сумерки {hours_to_hhmm(sun.dusk_h)}")
    return (f'<div class="daylight" title="{title}">'
            f'{icon("rise")}<span>Восход</span><b>{hours_to_hhmm(sun.sunrise_h)}</b>'
            f'<div class="sun-track {phase}" role="img" aria-label="{title}">'
            f'<i style="width:{pct:.2f}%"></i></div>'
            f'{icon("set")}<span>Закат</span><b>{hours_to_hhmm(sun.sunset_h)}</b></div>')


def cover(item, public):
    slug = item["slug"]
    if not public and slug in PORTRAITS:
        prefix = "sparrow_snow_" if slug == "sparrow" else "crop_"
        photo = DATASET_DIR / "bird" / item["key"] / (prefix + PORTRAITS[slug] + ".jpg")
        if photo.is_file():
            return photo
    photos, _ = get_species_media(slug)
    return photos[0] if photos else None


@st.dialog("У кормушки")
def portrait_dialog(item, photo):
    st.image(str(photo), width="stretch")
    st.subheader(item["title"])
    st.caption(item["latin"] + " · " + item["bel"])
    st.write(item["looks"])
    st.write(item["diet"])


def portraits(public):
    birds = [(item, cover(item, public)) for item in SPECIES_CATALOG if item["slug"] in PORTRAITS]
    birds = [(item, photo) for item, photo in birds if photo]
    if not birds:
        return
    with st.container(key="portraits"):
        st.html('<h2 class="section-title">Гости кормушки</h2>')
        for col, (item, photo) in zip(st.columns(len(birds), gap="small"), birds):
            with col:
                st.image(str(photo), width="stretch")
                title = item["title"].replace("Обыкновенная ", "").replace("Обыкновенный ", "").capitalize()
                if st.button(title, key="portrait_" + item["slug"], width="stretch"):
                    portrait_dialog(item, photo)
                st.html(f'<div class="binomial">{escape(item["latin"])}</div>')
