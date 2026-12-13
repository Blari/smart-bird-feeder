"""Общие расчёты для дашборда и автономного отчёта НПК."""
from datetime import date
from html import escape

import pandas as pd
from analytics import compute_sun_table

FACTORS = {"temp_min": "Минимум за сутки, °C", "temp_mean": "Средняя температура, °C",
           "precip_mm": "Осадки, мм", "avg_brightness": "Яркость кадра при визитах"}
METRICS = {"visits_count": "Эпизоды", "total_min": "Суммарно, мин", "avg_duration_sec": "Среднее, с"}
CAL = {"date": "Дата", "status": "Наблюдения", "minutes": "Минут с кадрами", "pct": "Покрытие, %",
       "gap": "Пропуск, мин", "visits_count": "Эпизоды", "used": "В анализе"}
EVENTS = {"happened": "Когда", "action": "Событие", "feed": "Корм", "grams": "Масса, г", "note": "Примечание"}
RULE = ("Контрольное окно охватывает световой день и по 15 минут до восхода и после заката. "
        "Полный день содержит кадры минимум в 95% минут окна, перерыв не превышает 10 минут. "
        "До начала поминутного учёта полнота только оценивалась по замерам корма и визитам "
        "с интервалом до 30 минут. Текущий день в сравнения не входит.")


def calendar(visits, food, coverage, cfg, today=None):
    today = today or date.today()
    starts = [str(x.min()) for x in (visits.date, food.date, coverage.day) if len(x)]
    if not starts:
        return pd.DataFrame(columns=CAL)
    days = pd.date_range(min(starts), today).strftime("%Y-%m-%d").tolist()
    counts = visits.groupby("date").size()
    stamps = {}
    for df, key in [(food, "hour"), (visits, "start_hour"), (visits, "end_hour")]:
        for day, group in df.groupby("date"):
            stamps.setdefault(day, set()).update((group[key].dropna() * 60).astype(int))
    logs = {day: set(g.minute) for day, g in coverage.groupby("day")}
    rows = []
    for sun in compute_sun_table(days, cfg).itertuples():
        d = sun.date
        a, b = max(0, round(sun.sunrise_h * 60) - 15), min(1440, round(sun.sunset_h * 60) + 15)
        logged = d in logs
        points = logs.get(d, stamps.get(d, set()))
        inside = sorted(m for m in points if a <= m < b)
        gap = max(y - x - 1 for x, y in zip([a-1] + inside, inside + [b]))
        pct = 100 * len(inside) / max(1, b - a)
        if d == today.isoformat():
            status = "Сегодня"
        elif not points:
            status = "Нет данных"
        elif logged:
            status = "Полный" if pct >= 95 and gap <= 10 else "Пропуски"
        else:
            status = "Оценка" if gap <= 30 else "Пропуски"
        rows.append(dict(date=d, status=status, minutes=len(points) if logged else None,
                         pct=round(pct, 1) if logged else None,
                         gap=gap if logged and d < today.isoformat() else None,
                         visits_count=int(counts.get(d, 0)), used=status in ("Полный", "Оценка")))
    return pd.DataFrame(rows)


def associations(daily):
    rows = []
    for x, factor in FACTORS.items():
        for y, metric in METRICS.items():
            pair = daily[[x,y]].apply(pd.to_numeric, errors="coerce").dropna()
            r = None
            if len(pair) >= 3 and pair[x].nunique() > 1 and pair[y].nunique() > 1:
                r = round(float(pair[x].corr(pair[y])), 3)
            rows.append({"Условие": factor, "Показатель": metric, "Дней": len(pair), "r Пирсона": r})
    return pd.DataFrame(rows)


def with_review_fields(visits: pd.DataFrame) -> pd.DataFrame:
    """Совместимость с журналами до появления ручной проверки и подсказок."""
    fields = ("reviewed", "model_species", "suggestion")
    if all(field in visits for field in fields) and not any(visits[field].isna().any() for field in fields):
        return visits
    result = visits.copy()
    if "species" not in result:
        result["species"] = ""
    if "reviewed" in result:
        result["reviewed"] = result["reviewed"].isin([True, 1, "1", "True", "true"])
    else:
        result["reviewed"] = False
    if "model_species" not in result:
        result["model_species"] = result["species"].where(~result["reviewed"], "")
    result["model_species"] = result["model_species"].fillna("")
    result["suggestion"] = result["suggestion"].fillna("") if "suggestion" in result else ""
    return result


def species_summary(visits):
    return (visits.assign(label=visits.species.replace("", "Без метки"))
            .groupby("label").agg(Эпизоды=("visit_id", "count"), Секунд=("duration_sec", "sum"),
                                  Среднее=("duration_sec", "mean"))
            .sort_values("Эпизоды", ascending=False).round(1).rename_axis("Метка эпизода").reset_index())


def report(daily, visits, cal, events, city):
    visits = with_review_fields(visits)

    def table(frame):
        return frame.to_html(index=False, border=0, escape=True, na_rep="—", float_format=lambda x: f"{x:.3f}".rstrip("0").rstrip("."))
    period = f"{cal.date.min()} — {cal.date.max()}"
    def chart(key, title, color):
        peak = max(1, daily[key].max())
        items = []
        for day, val in zip(daily.date, daily[key]):
            items.append(f'<div class="row"><span>{escape(day)}</span><div><i style="width:{val/peak*100:.2f}%;background:{color}"></i></div><b>{val:.1f}</b></div>')
        return f'<section><h3>{title}</h3>{"".join(items)}</section>'
    stats = daily[["date","visits_count","total_min","avg_duration_sec","first_time_str","last_time_str",
                   "temp_min","temp_mean","precip_mm","avg_brightness"]].copy().round(2)
    stats.columns = ["Дата","Эпизоды","Минуты","Среднее, с","Старт","Финиш","Мин. °C","Ср. °C","Мм","Яркость"]
    diary = table(events[list(EVENTS)].rename(columns=EVENTS)) if len(events) else "<p>Нет записей за период.</p>"
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>НПК · {period}</title>
    <style>body{{margin:40px auto;max-width:980px;color:#18342d;font:16px/1.5 Segoe UI,Arial;padding:0 20px}}
    h1{{font-size:36px;margin:6px 0}}h2{{margin:28px 0 8px}}small,h3{{color:#176552}}
    table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #d6e5dc;padding:6px;text-align:left;overflow-wrap:anywhere}}
    th{{background:#edf5ee}}tr,h2,h3,.row{{break-inside:avoid}}h2,h3{{break-after:avoid}}
    .row{{display:grid;grid-template-columns:85px 1fr 54px;font-size:13px;gap:8px;align-items:center}}
    i{{display:block;height:10px;border-radius:3px;print-color-adjust:exact}}
    article{{display:grid;grid-template-columns:1fr 1fr;gap:32px}}@media print{{body{{margin:0;padding:0}}table{{font-size:10px}}}}
    </style><small>НПК &nbsp; / &nbsp; {escape(city)} &nbsp; / &nbsp; {period}</small>
    <h1>Птицы на оконной кормушке</h1>
    <p>В расчёте <b>{len(daily)} из {len(cal)} дней</b> · {len(visits)} эпизодов · {daily.total_min.sum():.1f} мин присутствия.
    В {int((visits.max_birds>1).sum())} эпизодах замечено несколько птиц. Метку вручную проверили для {int(visits.reviewed.sum())} эпизодов.</p>
    <p>Эпизод объединяет появления птиц с короткими перерывами. Одна метка описывает весь эпизод.
    Длительность отражает присутствие в кадре и может включать паузы. По ней нельзя установить время кормления одной особи.</p>
    <article>{chart("visits_count","Число эпизодов","#23846a")}{chart("total_min","Время присутствия, мин","#c77c23")}</article>
    <h2>Наблюдения по дням</h2>{table(stats)}
    <h2>Сравнение видов</h2>{table(species_summary(visits))}
    <h2>Погода и активность</h2><p>Для каждой пары учтены дни с обоими измерениями.
    При постоянных значениях или менее чем трёх парах коэффициент не рассчитывается.
    На малой выборке результат чувствителен к отдельным дням. Корреляция не доказывает причинную связь.</p>
    {table(associations(daily))}<h2>Журнал экспериментов за период</h2>{diary}
    <h2>Отбор наблюдений</h2><p>{RULE} Пропуск означает самый длинный перерыв внутри окна. Дополнительные исключения отражены в таблице.</p>
    {table(cal[list(CAL)].rename(columns=CAL).replace({True:"Да", False:"Нет"}))}
    </html>"""
