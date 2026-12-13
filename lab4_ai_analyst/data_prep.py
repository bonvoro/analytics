import numpy as np
import pandas as pd

SPLIT_DATE = pd.Timestamp("2024-04-19")
AGE_BINS = [0, 24, 34, 44, 54, 200]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55+"]
WEEKDAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"]

DATA_NOTES = (
    "Мобільний застосунок знайомств. Дані з 05.04.2024 по 11.05.2024, 11.05 - неповний день (до 11:05). "
    "З 19.04.2024 змінилася вибірка: кількість активних користувачів зросла з ~1,8 тис. до 23-33 тис. на день, "
    "лог activities замінено на денні агрегати activities_aggregated, стартував A/B-тест (user_split_groups). "
    "registrations містить і старих користувачів, зареєстрованих задовго до періоду. "
    "amount_usd - сума платежу в доларах, duration - тривалість сесії в секундах, "
    "feature_type_name - тип покупки (premium або vip), app - платформа."
)


def load_tables(folder="data"):
    countries = pd.read_csv(f"{folder}/country_info_dict.csv", keep_default_na=False)
    features = pd.read_csv(f"{folder}/feature_type_dict.csv")
    activity_types = pd.read_csv(f"{folder}/activity_type_dict.csv")
    registrations = pd.read_csv(f"{folder}/registrations.csv", parse_dates=["reg_dt"],
                                keep_default_na=False, na_values={"age": [""], "country_code": [""]})
    registrations = registrations.merge(countries, on="country_code", how="left")
    payments = pd.read_csv(f"{folder}/payments.csv", parse_dates=["pay_dt"]).merge(features, on="feature_type_id", how="left")
    activities = pd.read_csv(f"{folder}/activities.csv", parse_dates=["dt"]).merge(activity_types, on="activity_type", how="left")
    activities_aggregated = pd.read_csv(f"{folder}/activities_aggregated.csv", parse_dates=["dt"]).merge(
        activity_types, on="activity_type", how="left")
    return {
        "registrations": registrations,
        "sessions": pd.read_csv(f"{folder}/sessions.csv", parse_dates=["session_start_dt"]),
        "payments": payments,
        "activities": activities,
        "activities_aggregated": activities_aggregated,
        "user_split_groups": pd.read_csv(f"{folder}/user_split_groups.csv", parse_dates=["dt"]),
    }


def user_dims(tables, top_countries=10):
    reg = tables["registrations"]
    top = reg[reg["reg_dt"] >= SPLIT_DATE]["country_name"].value_counts().head(top_countries).index
    groups = tables["user_split_groups"].sort_values("dt").drop_duplicates("user_id", keep="last")
    dims = reg[["user_id", "reg_dt", "app", "gender"]].assign(
        country=reg["country_name"].where(reg["country_name"].isin(top), "Other"),
        age_group=pd.cut(reg["age"], AGE_BINS, labels=AGE_LABELS).astype(str).replace("nan", "unknown"),
        cohort=np.where(reg["reg_dt"] < SPLIT_DATE, "до 19.04", "з 19.04"),
    )
    dims = dims.merge(groups[["user_id", "group_id"]], on="user_id", how="left")
    dims["ab_group"] = dims["group_id"].map({0: "A", 1: "B"}).fillna("поза тестом")
    return dims.drop(columns="group_id")


def add_user_dims(df, tables, dims=None):
    dims = user_dims(tables) if dims is None else dims
    out = df.merge(dims.drop(columns="reg_dt"), on="user_id", how="left")
    cols = ["app", "gender", "country", "age_group", "cohort", "ab_group"]
    out[cols] = out[cols].fillna("unknown")
    return out


def build_users(tables, start="2024-04-19", end="2024-05-03", dims=None):
    dims = user_dims(tables) if dims is None else dims
    end = pd.Timestamp(end) + pd.Timedelta(days=1)
    users = dims[(dims["reg_dt"] >= pd.Timestamp(start)) & (dims["reg_dt"] < end)].copy()
    users["reg_date"] = users["reg_dt"].dt.normalize()
    users["reg_weekday"] = users["reg_date"].dt.dayofweek.map(dict(enumerate(WEEKDAYS)))

    ses = tables["sessions"].merge(users[["user_id", "reg_date"]], on="user_id")
    ses["day"] = (ses["session_start_dt"].dt.normalize() - ses["reg_date"]).dt.days
    week = ses[ses["day"].between(0, 6)]
    activity = week.groupby("user_id").agg(sessions_7d=("day", "size"), active_days_7d=("day", "nunique"),
                                           minutes_7d=("duration", "sum"))
    activity["minutes_7d"] = activity["minutes_7d"] / 60
    users = users.merge(activity, on="user_id", how="left")
    users[["sessions_7d", "active_days_7d", "minutes_7d"]] = users[["sessions_7d", "active_days_7d", "minutes_7d"]].fillna(0)
    users["retention_d1"] = users["user_id"].isin(ses.loc[ses["day"] == 1, "user_id"]).astype(int)
    users["retention_d7"] = users["user_id"].isin(ses.loc[ses["day"] == 7, "user_id"]).astype(int)

    pay = tables["payments"].merge(users[["user_id", "reg_date"]], on="user_id")
    pay = pay[(pay["pay_dt"].dt.normalize() - pay["reg_date"]).dt.days.between(0, 6)]
    revenue = pay.groupby("user_id")["amount_usd"].sum().rename("revenue_7d")
    users = users.merge(revenue, on="user_id", how="left")
    users["revenue_7d"] = users["revenue_7d"].fillna(0)
    users["payer_7d"] = (users["revenue_7d"] > 0).astype(int)
    return users.drop(columns=["reg_dt"])


def daily_series(tables, start="2024-04-19", end="2024-05-10"):
    days = pd.date_range(start, end, freq="D")
    ses = tables["sessions"]
    pay = tables["payments"]
    reg = tables["registrations"]
    return {
        "DAU": ses.groupby(ses["session_start_dt"].dt.normalize())["user_id"].nunique().reindex(days, fill_value=0),
        "Нові користувачі за день": reg.groupby(reg["reg_dt"].dt.normalize()).size().reindex(days, fill_value=0),
        "Виручка за день, $": pay.groupby(pay["pay_dt"].dt.normalize())["amount_usd"].sum().reindex(days, fill_value=0),
    }


def _in_period(dates, period):
    start = pd.Timestamp(period[0])
    end = pd.Timestamp(period[1]) + pd.Timedelta(days=1)
    return (dates >= start) & (dates < end)


def period_metrics(tables, period):
    ses = tables["sessions"][_in_period(tables["sessions"]["session_start_dt"], period)]
    pay = tables["payments"][_in_period(tables["payments"]["pay_dt"], period)]
    reg = tables["registrations"][_in_period(tables["registrations"]["reg_dt"], period)]
    active = ses["user_id"].nunique()
    payers = pay["user_id"].nunique()
    revenue = pay["amount_usd"].sum()
    return {
        "Нові користувачі": len(reg),
        "Середній DAU": ses.groupby(ses["session_start_dt"].dt.normalize())["user_id"].nunique().mean(),
        "Активні користувачі за період": active,
        "Виручка, $": revenue,
        "Платники": payers,
        "ARPPU, $": revenue / payers if payers else np.nan,
        "Частка платників серед активних, %": payers / active * 100 if active else np.nan,
        "Медіана тривалості сесії, хв": ses["duration"].median() / 60,
    }


def kpi_table(tables, current, previous):
    prev = period_metrics(tables, previous)
    cur = period_metrics(tables, current)
    kpi = pd.DataFrame({"metric": list(cur), "previous": list(prev.values()), "current": list(cur.values())})
    kpi["change_pct"] = (kpi["current"] / kpi["previous"] - 1) * 100
    return kpi.round(2)
