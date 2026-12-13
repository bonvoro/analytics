import json
import math
import os
import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import APIConnectionError, BadRequestError, InternalServerError, OpenAI, RateLimitError

import prompts

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
HISTORY = []
PLACEHOLDERS = {"", "unknown", "null", "none", "nan", "n/a", "-", "?", "undefined"}
FORBIDDEN = re.compile(r"\bimport\b|__|(?<![.\w])(open|exec|eval|compile|globals|locals|getattr|setattr|input)\(|"
                       r"\b(os|sys|plt)\.|subprocess|shutil|\.to_(csv|excel|parquet|pickle)\(|\bread_\w+\(|"
                       r"inplace\s*=\s*True|\.plot\b")
NUMBER_RE = re.compile(r"(?<![\w.,:/])[-−]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?![\d:])")
SCALE_RE = re.compile(r"\s?(тис|млн|млрд|k|K)(?![a-zA-Z])")
SCALES = {"тис": 1e3, "k": 1e3, "K": 1e3, "млн": 1e6, "млрд": 1e9}
WEEKDAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"]

_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError("Не задано LLM_API_KEY. Створіть файл .env за зразком .env.example")
        _client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL") or None)
    return _client


def parse_json(text):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if match:
        text = match.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("у відповіді немає JSON")
    return json.loads(text[start:end + 1])


def llm_json(system, messages, attempts=5):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    params = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}] + messages,
        "response_format": {"type": "json_object"},
    }
    error = None
    for attempt in range(attempts):
        try:
            response = get_client().chat.completions.create(**params)
            text = response.choices[0].message.content
            HISTORY.append({"system": system, "messages": messages, "response": text})
            return parse_json(text)
        except (RateLimitError, InternalServerError, APIConnectionError) as e:
            error = e
            time.sleep(15 * (attempt + 1))
        except BadRequestError as e:
            if "response_format" not in params:
                raise
            error = e
            params.pop("response_format")
        except ValueError as e:
            error = e
    raise RuntimeError(f"Не вдалося отримати відповідь LLM за {attempts} спроб: {error}")


def _convert(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(x).strftime("%Y-%m-%d")
    return str(x)


def to_json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1, default=_convert)


def _round(x, digits=4):
    if x is None or pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), digits)


def _day(x):
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def load_csv(path):
    df = pd.read_csv(path)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            continue
        sample = df[col].dropna().head(200)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > 0.95:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _numeric_stats(x):
    x = x.astype(float)
    q = x.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    iqr = q[0.75] - q[0.25]
    outliers = int(((x < q[0.25] - 1.5 * iqr) | (x > q[0.75] + 1.5 * iqr)).sum())
    top = x.value_counts(normalize=True).head(3)
    return {
        "kind": "numeric",
        "min": _round(x.min()), "p01": _round(q[0.01]), "p25": _round(q[0.25]), "median": _round(q[0.5]),
        "p75": _round(q[0.75]), "p99": _round(q[0.99]), "max": _round(x.max()),
        "mean": _round(x.mean()), "std": _round(x.std()),
        "zeros": int((x == 0).sum()), "negatives": int((x < 0).sum()),
        "iqr_outliers": outliers, "iqr_outliers_pct": _round(outliers / len(x) * 100, 2),
        "top_values": [{"value": _round(k), "share_pct": _round(v * 100, 2)} for k, v in top.items()],
    }


def _category_stats(x, top=5):
    x = x.astype(str)
    counts = x.value_counts(normalize=True)
    normalized = x.str.strip().str.lower()
    return {
        "kind": "category",
        "top_values": [{"value": k, "share_pct": _round(v * 100, 2)} for k, v in counts.head(top).items()],
        "other_share_pct": _round((1 - counts.head(top).sum()) * 100, 2),
        "variants_after_normalization": int(x.nunique() - normalized.nunique()),
        "placeholder_values": int(normalized.isin(PLACEHOLDERS).sum()),
    }


def _datetime_stats(x):
    daily = x.dt.floor("D").value_counts().sort_index()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0)
    median = daily[daily > 0].median()
    recent = daily.iloc[-29:-1].median() if len(daily) > 1 else daily.iloc[-1]
    previous = daily.shift(1)
    change = (daily / previous)[previous >= max(1, 0.05 * recent)]
    q = x.quantile([0.01, 0.05, 0.5])
    stats = {
        "kind": "datetime",
        "min": str(x.min()), "max": str(x.max()),
        "p01": _day(q[0.01]), "p05": _day(q[0.05]), "median": _day(q[0.5]),
        "days_in_range": len(daily), "days_without_records": int((daily == 0).sum()),
        "median_per_day": _round(median, 1),
        "last_day": _day(daily.index[-1]), "last_day_count": int(daily.iloc[-1]),
        "last_day_vs_median_28d": _round(daily.iloc[-1] / recent, 2) if recent else None,
    }
    if len(change):
        stats.update({
            "max_jump_day": _day(change.idxmax()), "max_jump_ratio": _round(change.max(), 2),
            "max_drop_day": _day(change.idxmin()), "max_drop_ratio": _round(change.min(), 2),
        })
    return stats


def profile_table(df, top=5):
    n = len(df)
    profile = {"rows": n, "columns": int(df.shape[1]), "duplicate_rows": int(df.duplicated().sum()), "columns_info": []}
    for col in df.columns:
        s = df[col]
        x = s.dropna()
        info = {"column": col, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "missing_pct": _round(s.isna().mean() * 100, 2), "unique": int(x.nunique())}
        if x.empty:
            info["kind"] = "empty"
        elif pd.api.types.is_datetime64_any_dtype(s):
            info.update(_datetime_stats(x))
        elif pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            info.update(_category_stats(x, top))
        elif info["unique"] <= 10:
            info.update(_category_stats(x, top))
            info["kind"] = "code"
        elif col.lower() == "id" or col.lower().endswith("_id"):
            info.update({"kind": "id", "min": _round(x.min()), "max": _round(x.max()),
                         "repeated_values": int(len(x) - info["unique"])})
        else:
            info.update(_numeric_stats(x))
        profile["columns_info"].append(info)
    return profile


def profile_frame(profile):
    rows = []
    for info in profile["columns_info"]:
        row = {k: v for k, v in info.items() if not isinstance(v, list)}
        if "top_values" in info:
            row["top_values"] = ", ".join(f"{t['value']} ({t['share_pct']}%)" for t in info["top_values"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("column")


def plot_profile(df, profile, max_plots=9, ncols=3):
    infos = [i for i in profile["columns_info"] if i["kind"] in ("numeric", "category", "code", "datetime")]
    infos = infos[:max_plots]
    nrows = -(-len(infos) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), squeeze=False)
    for ax, info in zip(axes.flat, infos):
        s = df[info["column"]].dropna()
        if info["kind"] == "numeric":
            s = s[(s >= info["p01"]) & (s <= info["p99"])]
            ax.hist(s, bins=40, color="#4C72B0")
            ax.set_title(f"{info['column']} (p1-p99)")
        elif info["kind"] == "datetime":
            daily = s.dt.floor("D").value_counts().sort_index()
            daily = daily[daily.index >= daily.index.max() - pd.Timedelta(days=60)]
            ax.plot(daily.index, daily.values, color="#4C72B0")
            ax.set_title(f"{info['column']}: записів на день")
            ax.tick_params(axis="x", rotation=45)
        else:
            counts = s.astype(str).value_counts().head(10)[::-1]
            ax.barh(counts.index, counts.values, color="#4C72B0")
            ax.set_title(f"{info['column']}: топ-10 значень")
    for ax in list(axes.flat)[len(infos):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def auto_eda(data, name=None, description="", profile=None):
    if isinstance(data, (str, os.PathLike)):
        name = name or os.path.splitext(os.path.basename(data))[0]
        data = load_csv(data)
    if data is None or data.empty or data.shape[1] == 0:
        raise ValueError(f"Таблиця {name} порожня, аналізувати нічого")
    profile = profile or profile_table(data)
    user = prompts.EDA_USER.format(name=name, description=description or "немає", profile=to_json(profile))
    report = llm_json(prompts.EDA_SYSTEM, user)
    return {"name": name, "profile": profile, "report": report, "check": check_numbers(report, profile)}


def _is_binary(s):
    return set(pd.unique(s.dropna())) <= {0, 1, True, False}


def segment_facts(df, metrics, dims, min_users=500, top=3, min_diff_pct=15):
    facts = []
    n = len(df)
    for metric, col in metrics.items():
        x = df[col].astype(float)
        scale = 100 if _is_binary(df[col]) else 1
        overall = x.mean() * scale
        total, total_sq = x.sum(), (x ** 2).sum()
        facts.append({"type": "overall", "metric": metric, "segment": "усі", "users": n, "value": _round(overall, 3)})
        for dim in dims:
            g = df.assign(_x=x, _x2=x ** 2).groupby(dim, observed=True).agg(
                size=("_x", "size"), s=("_x", "sum"), s2=("_x2", "sum"))
            g = g[g["size"] >= min_users]
            if len(g) < 2 or not overall:
                continue
            mean = g["s"] / g["size"]
            rest_n = n - g["size"]
            rest_mean = (total - g["s"]) / rest_n
            se = np.sqrt((g["s2"] / g["size"] - mean ** 2) / g["size"] + ((total_sq - g["s2"]) / rest_n - rest_mean ** 2) / rest_n)
            g["p_value"] = [math.erfc(abs(z) / math.sqrt(2)) for z in (mean - rest_mean) / se]
            g["value"] = mean * scale
            g["diff_pct"] = (g["value"] / overall - 1) * 100
            if len(g) > 3:
                g = g[g["diff_pct"].abs() >= min_diff_pct]
                g = g.loc[g["diff_pct"].abs().sort_values(ascending=False).index].head(top)
            for segment, row in g.iterrows():
                facts.append({"type": "segment", "metric": metric, "segment": f"{dim} = {segment}",
                              "users": int(row["size"]), "share_users_pct": _round(row["size"] / n * 100, 1),
                              "value": _round(row["value"], 3), "overall": _round(overall, 3),
                              "ratio": _round(row["value"] / overall, 2), "diff_pct": _round(row["diff_pct"], 1),
                              "p_value": _round(row["p_value"], 4)})
    return facts


def time_facts(series, name, z_threshold=3.5, max_anomalies=3):
    s = series.sort_index().astype(float)
    facts = [{"type": "time", "metric": name, "segment": "середнє за день", "value": _round(s.mean(), 1),
              "first_day": _day(s.index[0]), "last_day": _day(s.index[-1]), "days": len(s)}]
    if len(s) >= 14:
        first, last = s.iloc[:7].mean(), s.iloc[-7:].mean()
        facts.append({"type": "time", "metric": name, "segment": "перші 7 днів проти останніх 7",
                      "first_week": _round(first, 1), "last_week": _round(last, 1),
                      "diff_pct": _round((last / first - 1) * 100, 1) if first else None})
        by_weekday = s.groupby(s.index.dayofweek).mean() / s.mean()
        facts.append({"type": "time", "metric": name, "segment": "день тижня",
                      "max_weekday": WEEKDAYS[by_weekday.idxmax()], "max_ratio": _round(by_weekday.max(), 2),
                      "min_weekday": WEEKDAYS[by_weekday.idxmin()], "min_ratio": _round(by_weekday.min(), 2)})
    change = (s / s.shift(1)).dropna()
    if len(change):
        facts.append({"type": "time", "metric": name, "segment": "найбільша зміна за день",
                      "jump_day": _day(change.idxmax()), "jump_ratio": _round(change.max(), 2),
                      "drop_day": _day(change.idxmin()), "drop_ratio": _round(change.min(), 2),
                      "drop_from": _round(s.shift(1)[change.idxmin()], 1), "drop_to": _round(s[change.idxmin()], 1)})
    mad = (s - s.median()).abs().median() * 1.4826
    if mad:
        z = ((s - s.median()) / mad)
        for day in z.abs().sort_values(ascending=False).index[:max_anomalies]:
            if abs(z[day]) >= z_threshold:
                facts.append({"type": "anomaly", "metric": name, "segment": f"день {_day(day)}",
                              "value": _round(s[day], 1), "median": _round(s.median(), 1), "robust_z": _round(z[day], 1)})
    return facts


def build_facts(df=None, metrics=None, dims=None, series=None, min_users=500):
    facts = []
    if df is not None and metrics and dims:
        facts += segment_facts(df, metrics, dims, min_users=min_users)
    for name, s in (series or {}).items():
        facts += time_facts(s, name)
    for i, fact in enumerate(facts, 1):
        fact["id"] = f"F{i}"
    return [{"id": f["id"], **{k: v for k, v in f.items() if k != "id"}} for f in facts]


def suggest_hypotheses(facts, context="", n_min=5, n_max=8):
    if not facts:
        raise ValueError("Немає фактів, на які можна спертися")
    user = prompts.HYPOTHESES_USER.format(context=context or "немає", n_min=n_min, n_max=n_max, facts=to_json(facts))
    reply = llm_json(prompts.HYPOTHESES_SYSTEM, user)
    by_id = {f["id"]: f for f in facts}
    rows = []
    for h in reply.get("hypotheses", []):
        ids = [str(i) for i in h.get("fact_ids", [])]
        known = [i for i in ids if i in by_id]
        unknown = [i for i in ids if i not in by_id]
        check = check_numbers(f"{h.get('observation', '')} {h.get('hypothesis', '')}", [by_id[i] for i in known])
        bad = check.loc[~check["found"], "number"].tolist()
        rows.append({**h, "fact_ids": ", ".join(ids), "unknown_fact_ids": ", ".join(unknown),
                     "unverified_numbers": ", ".join(bad), "verified": bool(known) and not unknown and not bad})
    return pd.DataFrame(rows)


def describe_tables(tables, max_values=12, samples=3):
    lines = []
    for name, df in tables.items():
        lines.append(f"{name}: {len(df)} рядків")
        for col in df.columns:
            s = df[col].dropna()
            line = f"  - {col} ({df[col].dtype})"
            if pd.api.types.is_datetime64_any_dtype(s):
                line += f": від {s.min():%Y-%m-%d %H:%M} до {s.max():%Y-%m-%d %H:%M}"
            elif s.nunique() <= max_values:
                line += ": значення " + ", ".join(map(str, sorted(s.unique(), key=str)))
            elif pd.api.types.is_numeric_dtype(s) and not col.endswith("_id"):
                line += f": від {s.min()} до {s.max()}, медіана {s.median()}"
            else:
                line += ": приклади " + ", ".join(map(str, s.head(samples)))
            lines.append(line)
    return "\n".join(lines)


def _check_code(code):
    match = FORBIDDEN.search(code)
    if match:
        raise ValueError(f"Заборонена конструкція у коді: {match.group(0)}")


def run_code(code, tables):
    _check_code(code)
    env = {"pd": pd, "np": np}
    env.update({name: df.copy(deep=False) for name, df in tables.items()})
    exec(code, env)
    if "result" not in env:
        raise ValueError("Код не створив змінну result")
    return env["result"]


def as_frame(result):
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, pd.Series):
        return result.to_frame()
    if isinstance(result, dict):
        return pd.DataFrame([result])
    return pd.DataFrame({"result": [result]})


def ask(question, tables, schema=None, context="", explain=True, max_attempts=3):
    out = {"question": question, "assumptions": "", "code": "", "result": None, "error": "", "attempts": 0}
    if not question or not question.strip():
        out["error"] = "Порожнє питання"
        return out
    schema = schema or describe_tables(tables)
    messages = [{"role": "user", "content": prompts.CODE_USER.format(schema=schema, context=context or "немає", question=question)}]
    for attempt in range(1, max_attempts + 1):
        reply = llm_json(prompts.CODE_SYSTEM, messages)
        out["attempts"] = attempt
        out["assumptions"] = reply.get("assumptions", "")
        if not reply.get("can_answer", True) or not reply.get("code"):
            out["error"] = reply.get("reason") or "Модель не змогла скласти код"
            return out
        out["code"] = reply["code"]
        try:
            out["result"] = run_code(reply["code"], tables)
            out["error"] = ""
            break
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
            messages = messages + [
                {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)},
                {"role": "user", "content": prompts.CODE_FIX.format(error=out["error"])},
            ]
    if out["error"] or not explain:
        return out
    preview = as_frame(out["result"]).head(30)
    reply = llm_json(prompts.ANSWER_SYSTEM, prompts.ANSWER_USER.format(question=question, code=out["code"], result=preview.to_string()))
    out["answer"] = reply.get("answer", "")
    out["check"] = check_numbers(out["answer"], preview)
    return out


def _period(dates, period):
    start = pd.Timestamp(period[0]).normalize()
    end = pd.Timestamp(period[1]).normalize() + pd.Timedelta(days=1)
    return (dates >= start) & (dates < end), (end - start).days


def _additive_total(part, metric, days):
    return part.groupby("_day")[metric["column"]].agg(metric["agg"]).sum() / days


def _additive_table(prev, cur, metric, dim, prev_days, cur_days, total_prev, delta):
    col, agg = metric["column"], metric["agg"]
    p = prev.groupby([dim, "_day"], observed=True)[col].agg(agg).groupby(level=0, observed=True).sum() / prev_days
    c = cur.groupby([dim, "_day"], observed=True)[col].agg(agg).groupby(level=0, observed=True).sum() / cur_days
    t = pd.DataFrame({"previous": p, "current": c}).fillna(0)
    t["delta"] = t["current"] - t["previous"]
    t["delta_pct"] = (t["delta"] / t["previous"].where(t["previous"] > 0) * 100)
    t["share_previous_pct"] = t["previous"] / total_prev * 100
    t["contribution_pct"] = t["delta"] / delta * 100 if delta else np.nan
    return t


def _ratio_table(prev, cur, metric, dim):
    (num_col, num_agg), (den_col, den_agg) = metric["numerator"], metric["denominator"]
    g0 = prev.groupby(dim, observed=True).agg(num=(num_col, num_agg), den=(den_col, den_agg))
    g1 = cur.groupby(dim, observed=True).agg(num=(num_col, num_agg), den=(den_col, den_agg))
    t = g0.join(g1, how="outer", lsuffix="_prev", rsuffix="_cur").fillna(0)
    r_prev_total = t["num_prev"].sum() / t["den_prev"].sum()
    r_cur_total = t["num_cur"].sum() / t["den_cur"].sum()
    w0 = t["den_prev"] / t["den_prev"].sum()
    w1 = t["den_cur"] / t["den_cur"].sum()
    r0 = (t["num_prev"] / t["den_prev"]).where(t["den_prev"] > 0)
    r1 = (t["num_cur"] / t["den_cur"]).where(t["den_cur"] > 0)
    base = r0.fillna(r_prev_total)
    out = pd.DataFrame({"previous": r0, "current": r1, "share_previous_pct": w0 * 100, "share_current_pct": w1 * 100})
    out["mix"] = (w1 - w0) * (base - r_prev_total)
    out["rate"] = (w1 * (r1 - base)).fillna(0)
    delta = r_cur_total - r_prev_total
    out["contribution_pct"] = (out["mix"] + out["rate"]) / delta * 100 if delta else np.nan
    return out


def decompose_change(df, date_col, metric, current, previous, dims, top=5):
    data = df.assign(_day=df[date_col].dt.normalize())
    cur_mask, cur_days = _period(data["_day"], current)
    prev_mask, prev_days = _period(data["_day"], previous)
    cur, prev = data[cur_mask], data[prev_mask]
    if cur.empty or prev.empty:
        raise ValueError("В одному з періодів немає даних")
    ratio = "numerator" in metric
    if ratio:
        (num_col, num_agg), (den_col, den_agg) = metric["numerator"], metric["denominator"]
        total_prev = prev[num_col].agg(num_agg) / prev[den_col].agg(den_agg)
        total_cur = cur[num_col].agg(num_agg) / cur[den_col].agg(den_agg)
    else:
        total_prev = _additive_total(prev, metric, prev_days)
        total_cur = _additive_total(cur, metric, cur_days)
    delta = total_cur - total_prev
    tables, dimensions = {}, []
    for dim in dims:
        if ratio:
            t = _ratio_table(prev, cur, metric, dim)
        else:
            t = _additive_table(prev, cur, metric, dim, prev_days, cur_days, total_prev, delta)
        t = t.sort_values("contribution_pct", key=lambda x: x.abs(), ascending=False)
        tables[dim] = t
        concentration = (t["contribution_pct"] - t["share_previous_pct"]).abs().max()
        segments = t.head(top).round(2).reset_index().rename(columns={dim: "segment"}).to_dict("records")
        dimensions.append({"dimension": dim, "concentration": _round(concentration, 1), "segments": segments})
    dimensions.sort(key=lambda d: d["concentration"] or 0, reverse=True)
    if ratio:
        daily_num = data[prev_mask | cur_mask].groupby("_day")[num_col].agg(num_agg)
        daily_den = data[prev_mask | cur_mask].groupby("_day")[den_col].agg(den_agg)
        daily = daily_num / daily_den
    else:
        daily = data[prev_mask | cur_mask].groupby("_day")[metric["column"]].agg(metric["agg"])
    summary = {
        "metric": metric["name"], "type": "ratio" if ratio else "additive, середнє за день",
        "previous": {"from": _day(previous[0]), "to": _day(previous[1]), "value": _round(total_prev, 2)},
        "current": {"from": _day(current[0]), "to": _day(current[1]), "value": _round(total_cur, 2)},
        "delta": _round(delta, 2), "delta_pct": _round(delta / total_prev * 100, 1) if total_prev else None,
        "dimensions": dimensions,
        "daily": [{"day": _day(d), "value": _round(v, 2)} for d, v in daily.items()],
    }
    return {"summary": summary, "tables": tables, "daily": daily, "current": current, "previous": previous}


def plot_change(change, dim=None):
    s = change["summary"]
    dim = dim or s["dimensions"][0]["dimension"]
    t = change["tables"][dim].head(8)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    daily = change["daily"]
    axes[0].plot(daily.index, daily.values, marker="o", color="#4C72B0")
    for period, color in [(change["previous"], "#999999"), (change["current"], "#DD8452")]:
        axes[0].axvspan(pd.Timestamp(period[0]) - pd.Timedelta(hours=12), pd.Timestamp(period[1]) + pd.Timedelta(hours=12),
                        color=color, alpha=0.15)
    axes[0].set_title(f"{s['metric']} по днях")
    axes[0].tick_params(axis="x", rotation=45)
    colors = ["#C44E52" if v < 0 else "#55A868" for v in t["contribution_pct"] * np.sign(s["delta"] or 1)]
    axes[1].barh(t.index.astype(str), t["contribution_pct"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"Внесок у зміну, % ({dim})")
    fig.tight_layout()
    return fig


def explain_change(change, context=""):
    user = prompts.CHANGE_USER.format(context=context or "немає", data=to_json(change["summary"]))
    report = llm_json(prompts.CHANGE_SYSTEM, user)
    return {"report": report, "check": check_numbers(report, change["summary"])}


def summary_markdown(report):
    lines = [f"**{report.get('title', '')}**", "", "Що сталося:"]
    lines += [f"- {x}" for x in report.get("what_happened", [])]
    lines += ["", f"Чому це важливо: {report.get('why_it_matters', '')}", "", "Що робити:"]
    lines += [f"- {x}" for x in report.get("next_steps", [])]
    return "\n".join(lines)


def executive_summary(metrics, findings=None, audience="продакт-менеджер", period=""):
    if isinstance(metrics, pd.DataFrame):
        metrics = metrics.round(2).to_dict("records")
    if not metrics:
        raise ValueError("Немає метрик для summary")
    user = prompts.SUMMARY_USER.format(audience=audience, period=period or "не вказано",
                                       metrics=to_json(metrics), findings=to_json(findings or []))
    report = llm_json(prompts.SUMMARY_SYSTEM, user)
    text = summary_markdown(report)
    return {"report": report, "text": text, "words": len(re.findall(r"\w+", text)),
            "check": check_numbers(text, [metrics, findings or []])}


def extract_numbers(text):
    found = []
    for m in NUMBER_RE.finditer(text):
        raw = m.group(0)
        clean = raw.replace("−", "-").replace("\u00a0", "").replace("\u202f", "").replace(" ", "").replace(",", ".")
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        suffix = SCALE_RE.match(text, m.end())
        scale = SCALES[suffix.group(1)] if suffix else 1
        found.append((raw + (suffix.group(0) if suffix else ""), float(clean) * scale, 0.5 * 10 ** -decimals * scale))
    return found


def collect_numbers(obj):
    values = []
    if isinstance(obj, pd.Series):
        obj = obj.to_frame()
    if isinstance(obj, pd.DataFrame):
        if not isinstance(obj.index, pd.RangeIndex):
            values += collect_numbers(list(obj.index))
        for col in obj.columns:
            s = obj[col].dropna()
            if pd.api.types.is_bool_dtype(s):
                continue
            if pd.api.types.is_numeric_dtype(s):
                values += s.astype(float).tolist()
            else:
                values += collect_numbers(list(s.astype(str).unique()[:2000]))
            values += collect_numbers(str(col))
    elif isinstance(obj, dict):
        for v in obj.values():
            values += collect_numbers(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            values += collect_numbers(v)
    elif isinstance(obj, (bool, np.bool_)):
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        if np.isfinite(obj):
            values.append(float(obj))
    elif isinstance(obj, str):
        values += [v for _, v, _ in extract_numbers(obj)]
    return values


def _flatten(obj):
    if isinstance(obj, dict):
        return " ; ".join(_flatten(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ; ".join(_flatten(v) for v in obj)
    return str(obj)


def _looks_like_date(raw):
    m = re.fullmatch(r"(\d{1,2})\.(\d{2})", raw)
    return bool(m) and 1 <= int(m.group(1)) <= 31 and 1 <= int(m.group(2)) <= 12


def check_numbers(text, source, ignore_small=10):
    if not isinstance(text, str):
        text = _flatten(text)
    allowed = np.abs(np.array(collect_numbers(source), dtype=float))
    allowed = np.unique(np.concatenate([allowed, allowed * 100])) if len(allowed) else allowed
    rows = []
    for raw, value, tol in extract_numbers(text):
        v = abs(value)
        if v.is_integer() and (v <= ignore_small or 1990 <= v <= 2100):
            continue
        found = bool(len(allowed)) and bool(np.any(np.abs(allowed - v) <= tol + 0.002 * v))
        if not found and _looks_like_date(raw):
            continue
        rows.append({"number": raw, "value": value, "found": found})
    return pd.DataFrame(rows, columns=["number", "value", "found"])
