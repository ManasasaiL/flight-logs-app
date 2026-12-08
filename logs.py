"""
Flight Logs - Flight Intelligence (Streamlit)
===========================================
Dark sidebar menu, breadcrumb bar, page header with Export / Upload buttons, filters card and KPI cards.
Pages: Overview | Speed Evaluation | Altitude | Region | Throttle | Airspeed | Quadrant |
       Quadrant Transitions | Region Frequency | Multilog Comparison
Filters (Flight log, Region, Quadrant, Altitude range) apply to every page.
Settings (top right): column detection, region / quadrant sources, file labels, table position.

Run:  streamlit run logs.py
"""
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
TOL = (2, 5, 10)
REGIONS = ["Top", "Middle", "Low"]
QUADS = [f"Q{i}" for i in range(1, 10)]
GENERAL = ["Min", "Max", "MAE", "RMSE", "Median", "P90", "P95", "P99"]
MAGNITUDE = ["MAE", "RMSE", "Median", "P90", "P95", "P99"]
TOL_N = [f"Within ±{t} (n)" for t in TOL] + [f"> ±{TOL[-1]} (n)"]
TOL_P = [f"Within ±{t} (%)" for t in TOL] + [f"> ±{TOL[-1]} (%)"]
_TCOL = ["#2e7d32", "#9ccc65", "#ffa726", "#e53935"]
TOL_P_COLORS = dict(zip(TOL_P, _TCOL))
TOL_N_COLORS = dict(zip(TOL_N, _TCOL))
PLOT_METRICS = ["MAE", "RMSE", "Median", "P90", "P95", "P99", "Min", "Max"] + TOL_P + TOL_N + ["N"]
METRIC_HELP = {
    "MAE": "MAE – average error (m/s)", "RMSE": "RMSE – typical error, big misses count more (m/s)",
    "Median": "Median – the middle error (m/s)", "P90": "P90 – 9 in 10 samples have less error than this (m/s)",
    "P95": "P95 – 19 in 20 samples have less error than this (m/s)",
    "P99": "P99 – 99 in 100 samples have less error than this (m/s)",
    "Min": "Min – lowest signed error (m/s)", "Max": "Max – highest signed error (m/s)",
    "N": "Number of samples",
}
for _t, _tp, _tn in zip(TOL, TOL_P, TOL_N):
    METRIC_HELP[_tp] = f"Share of samples within ±{_t} m/s (%)"
    METRIC_HELP[_tn] = f"Number of samples within ±{_t} m/s"
METRIC_HELP[TOL_P[-1]] = f"Share of samples with more than ±{TOL[-1]} m/s error (%)"
METRIC_HELP[TOL_N[-1]] = f"Number of samples with more than ±{TOL[-1]} m/s error"
TREND_MODES = ["Linear", "Non-linear"]   # shown after the Raw graph, one graph each
METHOD_META = {}                        # series -> (log, method); filled in main() in PX4 mode
NL_DEGREE = 2                           # polynomial degree of the Non-linear fit
NONE = "— none —"

# Ground-speed data model: PX4 reference = truth; the three methods are compensated estimates.
REF_NAME = "PX4 reference"
METHODS = ["Raw calculated", "Linear compensated", "Non-linear compensated"]
METHOD_COLORS = {"Raw calculated": "#3b82f6", "Linear compensated": "#e8901a",
                 "Non-linear compensated": "#0f9f7a", REF_NAME: "#374151"}
METHOD_MODE = "Compensation methods vs PX4 reference"


def _norm(c):
    return str(c).lower().replace("_", "").replace(" ", "").replace("-", "")


def _best(cols, must, mustnot=(), taken=()):
    """Column whose name has all `must` words and none of `mustnot`; ground-speed columns win."""
    c = [x for x in cols if x not in taken and all(k in _norm(x) for k in must)
         and not any(k in _norm(x) for k in mustnot)]
    c.sort(key=lambda x: (not any(k in _norm(x) for k in ("ground", "gndspd", "gs")),
                          "speed" not in _norm(x) and "spd" not in _norm(x), len(x)))
    return c[0] if c else None


def detect_methods(cols):
    """PX4 reference = the calculated ground speed; Raw slot = the linear (uncompensated) ground speed;
    Linear / Non-linear compensated = the machine-compensated ground speeds."""
    N = _norm
    gs = lambda x: any(k in N(x) for k in ("ground", "gndspd", "gs"))          # noqa: E731
    comp = lambda x: any(k in N(x) for k in ("comp", "machine"))               # noqa: E731
    ref = (_best(cols, ["px4"]) or _best(cols, ["reference"]) or _best(cols, ["truth"])
           or next((c for c in cols if gs(c) and "cal" in N(c) and not comp(c)
                    and not any(k in N(c) for k in ("lin", "raw", "air"))), None)
           or next((c for c in cols if gs(c) and not comp(c)
                    and not any(k in N(c) for k in ("lin", "raw", "air"))), None))
    taken = [ref]
    nl = _best(cols, ["non", "lin"], taken=taken)
    taken.append(nl)
    lin = (next((c for c in cols if c not in taken and "lin" in N(c) and "non" not in N(c) and comp(c)), None)
           or next((c for c in cols if c not in taken and "non" not in N(c) and comp(c)), None))
    taken.append(lin)
    raw = (_best(cols, ["raw"], [], taken)
           or next((c for c in cols if c not in taken and "lin" in N(c) and "non" not in N(c)
                    and not comp(c) and gs(c)), None)
           or next((c for c in cols if c not in taken and "lin" in N(c) and "non" not in N(c)
                    and not comp(c)), None))
    taken.append(raw)
    if lin is None:
        lin = _best(cols, ["lin"], ["non"], taken)
    return ref, {"Raw calculated": raw, "Linear compensated": lin, "Non-linear compensated": nl}


# Table layout: False = one row per file (metrics as columns). True = files as columns (metrics as rows).
FILES_AS_COLUMNS = False

# Graph axes: False = file names on the x axis and values on the y axis (vertical bars).
# True = x and y swapped on every graph (bars horizontal, matrices transposed). Change it here.
SWAP_AXES = False

PRED_KEYS = ["pred", "model", "forecast", "fcst", "estimate", "est"]
OBS_KEYS = ["obs", "actual", "truth", "measured", "meas", "ref"]
ERR_KEYS = ["error", "err", "diff", "residual", "bias"]
ALT_KEYS = ["altitude", "alt", "height", "hgt", "elevation", "level"]


# --------------------------------------------------------------------------- #
# Loading & helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_table(name: str, raw: bytes) -> pd.DataFrame:
    buf = io.BytesIO(raw)
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf)
    else:
        df = pd.read_csv(buf, sep=None, engine="python")  # auto-detect , ; tab
    df.columns = [str(c).strip() for c in df.columns]
    return df


def num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def guess(cols, keys):
    """Exact (case-insensitive) match first, then substring match for keys of 3+ chars."""
    low = {c.lower(): c for c in cols}
    for k in keys:
        if k in low:
            return low[k]
    for k in keys:
        if len(k) >= 3:
            for c in cols:
                if k in c.lower():
                    return c
    return None


def pick(container, label, cols, keys, optional=False, key=None, default=None):
    opts = ([NONE] if optional else []) + list(cols)
    g = default if default is not None else guess(cols, keys)
    idx = opts.index(g) if g in opts else 0
    if key and st.session_state.get(key) in opts:
        v = container.selectbox(label, opts, key=key)
    else:
        v = container.selectbox(label, opts, index=idx, key=key)
    return None if v == NONE else v


def nice(x: float) -> float:
    if not np.isfinite(x) or x <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(x))
    m = x / p
    return float((1 if m < 1.5 else 2 if m < 3.5 else 5 if m < 7.5 else 10) * p)


def to_region(s: pd.Series) -> pd.Series:
    def f(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().lower()
        if t.startswith(("top", "high", "upper")):
            return "Top"
        if t.startswith(("mid", "medium")):
            return "Middle"
        if t.startswith(("low", "bottom")):
            return "Low"
        return np.nan
    return s.map(f)


def to_quadrant(s: pd.Series) -> pd.Series:
    def f(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().upper().lstrip("Q")
        try:
            n = int(float(t))
        except ValueError:
            return np.nan
        return f"Q{n}" if 1 <= n <= 9 else np.nan
    return s.map(f)


def derive_region(alt: pd.Series, t1: float, t2: float) -> pd.Series:
    """Low < t1 <= Middle < t2 <= Top"""
    return pd.cut(alt, [-np.inf, t1, t2, np.inf], right=False,
                  labels=["Low", "Middle", "Top"]).astype(object)


def derive_quadrant(x, y, x1, x2, y1, y2) -> pd.Series:
    """3×3 grid. Q1 Q2 Q3 = top row (highest Y), Q7 Q8 Q9 = bottom row; X increases left→right."""
    xi = pd.cut(x, [-np.inf, x1, x2, np.inf], right=False, labels=False)
    yi = pd.cut(y, [-np.inf, y1, y2, np.inf], right=False, labels=False)
    q = (2 - yi) * 3 + xi + 1
    return q.map(lambda v: np.nan if pd.isna(v) else f"Q{int(v)}")


def to_order(s: pd.Series) -> pd.Series:
    n = num(s)
    if n.notna().mean() > 0.9:
        return n
    return pd.to_datetime(s, errors="coerce")


def make_alt_bins(alt: pd.Series, size: float, custom: str = ""):
    """Returns (binned series, ordered labels, {label: bin centre})."""
    edges = None
    if custom.strip():
        try:
            edges = sorted({float(v) for v in custom.replace(";", ",").split(",") if v.strip()})
        except ValueError:
            st.sidebar.error("Custom edges must be numbers separated by commas. Using bin size instead.")
            edges = None
        if edges is not None and len(edges) < 2:
            edges = None
    if edges is None:
        lo = math.floor(alt.min() / size) * size
        hi = math.floor(alt.max() / size) * size + size
        if int(round((hi - lo) / size)) > 200:
            size = nice((hi - lo) / 50)
            st.sidebar.warning(f"Too many bins – bin size increased to {size:g}.")
            lo = math.floor(alt.min() / size) * size
            hi = math.floor(alt.max() / size) * size + size
        edges = list(np.arange(lo, hi + size * 0.5, size))
    labels = [f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    mids = {lab: (a + b) / 2 for lab, a, b in zip(labels, edges[:-1], edges[1:])}
    cat = pd.cut(alt, edges, right=False, labels=labels)
    return cat, labels, mids


def fmt_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return "–"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    return f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(err, abs_pct: bool = True) -> dict:
    e = num(pd.Series(err)).dropna().to_numpy(dtype=float)
    n = e.size
    out = {"N": n}
    if n == 0:
        out.update({k: np.nan for k in GENERAL})
        out.update({k: 0 for k in TOL_N})
        out.update({k: np.nan for k in TOL_P})
        return out
    a = np.abs(e)
    base = a if abs_pct else e
    out.update({
        "Min": float(e.min()),
        "Max": float(e.max()),
        "MAE": float(a.mean()),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "Median": float(np.median(base)),
        "P90": float(np.percentile(base, 90)),
        "P95": float(np.percentile(base, 95)),
        "P99": float(np.percentile(base, 99)),
    })
    counts = [int((a <= t).sum()) for t in TOL] + [int((a > TOL[-1]).sum())]
    for kn, kp, c in zip(TOL_N, TOL_P, counts):
        out[kn] = c
        out[kp] = 100.0 * c / n
    return out


def metric_table(d: pd.DataFrame, by: list, abs_pct: bool) -> pd.DataFrame:
    rows = []
    for keys, g in d.groupby(by, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **compute_metrics(g["Error"], abs_pct)})
    return pd.DataFrame(rows, columns=by + ["N"] + GENERAL + TOL_N + TOL_P)


def frequency_table(d: pd.DataFrame, col: str, states: list) -> pd.DataFrame:
    rows = []
    for f, g in d.groupby("File", observed=True, sort=True):
        vc = g[col].astype(object).value_counts().reindex(states, fill_value=0)
        tot = int(vc.sum())
        for s, c in vc.items():
            rows.append({"File": f, col: s, "Count": int(c),
                         "Percent": 100.0 * c / tot if tot else np.nan})
    return pd.DataFrame(rows, columns=["File", col, "Count", "Percent"])


def transition_matrix(g: pd.DataFrame, col: str, states: list) -> pd.DataFrame:
    """Counts transitions between consecutive rows (sorted by _order) within the same _gid."""
    g = g.sort_values(["_gid", "_order"], kind="stable")
    cur = g[col].astype(object)
    prev = cur.groupby(g["_gid"], sort=False).shift(1)
    mask = cur.notna() & prev.notna()
    if mask.any():
        m = pd.crosstab(prev[mask].rename("From"), cur[mask].rename("To"))
    else:
        m = pd.DataFrame()
    m = m.reindex(index=states, columns=states, fill_value=0).fillna(0).astype(int)
    m.index.name, m.columns.name = "From", "To"
    return m


def normalize(m: pd.DataFrame, how: str) -> pd.DataFrame:
    """'Count' = raw counts, 'Frequency %' = count / total transitions × 100."""
    m = m.astype(float)
    if how == "Count":
        return m
    tot = m.values.sum()
    return m / tot * 100 if tot else m * np.nan


def transition_summary(mats: dict) -> pd.DataFrame:
    return pd.DataFrame([{"File": f, "Total transitions": int(m.values.sum())}
                         for f, m in mats.items()])


def transitions_long(mats: dict) -> pd.DataFrame:
    out = []
    for f, m in mats.items():
        cnt = m.stack().rename("Transition count")
        pct = normalize(m, "Frequency %").stack().rename("Frequency %")
        t = pd.concat([cnt, pct], axis=1).reset_index()
        t.insert(0, "File", f)
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def to_excel(tables: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in tables.items():
            if df is not None and not df.empty:
                df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Trend lines (linear / non-linear)
# --------------------------------------------------------------------------- #
def fit_trend(x, y, mode: str, degree: int):
    """Least-squares polynomial fit. Linear = degree 1, Non-linear = chosen degree (2–5)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2 or np.ptp(x) == 0:
        return None
    deg = 1 if mode == "Linear" else int(degree)
    deg = min(deg, np.unique(x).size - 1)          # can't fit a higher degree than points allow
    poly = np.polynomial.Polynomial.fit(x, y, deg)   # scaled internally → numerically stable
    yhat = poly(x)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum((y - yhat) ** 2)) / ss_tot if ss_tot > 0 else np.nan
    xs = np.linspace(x.min(), x.max(), 200)
    return {"xs": xs, "ys": poly(xs), "coef": poly.convert().coef, "deg": deg, "r2": r2,
            "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))), "n": int(x.size)}


def equation(coef, xname="x", yname="y") -> str:
    parts = []
    for p in range(len(coef) - 1, -1, -1):
        c = float(coef[p])
        body = f"{abs(c):.4g}" + ("" if p == 0 else f"·{xname}" if p == 1 else f"·{xname}^{p}")
        parts.append(("−" if c < 0 else "+", body))
    s = ("−" if parts[0][0] == "−" else "") + parts[0][1]
    for sign, body in parts[1:]:
        s += f" {sign} {body}"
    return f"{yname} = {s}"


def add_trends(fig, d, x, y, files, cmap, mode, degree, swap=False, xname="x", yname="y"):
    """Adds one fitted line per file to fig. swap=True draws the fit with axes swapped
    (used for altitude profiles where altitude is on the y-axis). Returns fit-table rows."""
    rows = []
    if mode == "Raw":
        return rows
    for f in files:
        g = d[d["File"] == f]
        r = fit_trend(g[x], g[y], mode, degree)
        if r is None:
            continue
        px_, py_ = (r["ys"], r["xs"]) if swap else (r["xs"], r["ys"])
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines", name=f"{f} – {mode.lower()} fit",
                                 line=dict(color=cmap.get(f), width=3, dash="dash")))
        rows.append({"File": f,
                     "Fit": "Linear" if r["deg"] == 1 else f"Non-linear (degree {r['deg']})",
                     "Equation": equation(r["coef"], xname, yname),
                     "R²": r["r2"], "Fit RMSE": r["rmse"], "Points": r["n"]})
    return rows


def add_bar_trends(fig, order, mode, degree, facet=None):
    """Adds a trend line to every bar series in a (possibly faceted) bar chart.
    The x-axis categories are mapped to positions 1, 2, 3 … in `order` and y is fitted
    against that position (Linear or Non-linear). Returns fit-table rows."""
    rows = []
    if mode == "Raw" or not order:
        return rows
    order = [str(o) for o in order]
    pos = {o: i + 1 for i, o in enumerate(order)}
    for tr in [t for t in fig.data if t.type == "bar"]:
        if tr.x is None or tr.y is None:
            continue
        pts = []
        for xv, yv in zip(tr.x, tr.y):
            try:
                yv = float(yv)
            except (TypeError, ValueError):
                continue
            if str(xv) in pos and np.isfinite(yv):
                pts.append((pos[str(xv)], yv))
        if len(pts) < 2:
            continue
        pts.sort()
        xi = np.array([p[0] for p in pts], dtype=float)
        yi = np.array([p[1] for p in pts], dtype=float)
        r = fit_trend(xi, yi, mode, degree)
        if r is None:
            continue
        yfit = np.polynomial.polynomial.polyval(xi, r["coef"])
        color = tr.marker.color if isinstance(tr.marker.color, str) else None
        panel = ""
        fkey = f"{facet or 'File'}="
        if tr.hovertemplate and fkey in tr.hovertemplate and tr.name != "":
            panel = tr.hovertemplate.split(fkey, 1)[1].split("<", 1)[0]
            if panel.startswith("%{"):      # that field is the x-axis, not a facet panel
                panel = ""
        fig.add_trace(go.Scatter(
            x=[order[int(i) - 1] for i in xi], y=yfit, mode="lines+markers",
            name=f"{tr.name} trend", legendgroup=tr.legendgroup, showlegend=False,
            xaxis=tr.xaxis, yaxis=tr.yaxis, offsetgroup=tr.offsetgroup,
            alignmentgroup=tr.alignmentgroup,
            line=dict(color=color, width=2.5, dash="dash",
                      shape="linear" if r["deg"] == 1 else "spline"),
            marker=dict(symbol="diamond", size=7, color=color),
            hovertemplate=f"{tr.name} {mode.lower()} trend: %{{y:.3f}}<extra></extra>"))
        row = {"Series": tr.name}
        if panel and panel != tr.name:
            row["Panel"] = panel
        row.update({"Fit": "Linear" if r["deg"] == 1 else f"Non-linear (degree {r['deg']})",
                    "Equation (x = position 1, 2, 3 …)": equation(r["coef"], "x", "y"),
                    "R²": r["r2"]})
        rows.append(row)
    fig.update_layout(scattermode="group")
    return rows


# --------------------------------------------------------------------------- #
# Display helpers
# --------------------------------------------------------------------------- #
def tidy_facets(fig):
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    return fig


def files_as_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Re-shape a table so document (File) names are the columns and metrics are the rows.
    Tables with one row per file are transposed; tables with one row per file per group
    (altitude bin, region, quadrant, From/To ...) get one block of metric rows per group."""
    if "File" not in df.columns or df.empty:
        return df
    t = df.copy()
    t["File"] = t["File"].astype(str)
    files = list(dict.fromkeys(t["File"]))
    if not t["File"].duplicated().any():                      # one row per file
        out = t.set_index("File").astype(object).T
        out.index.name = "Metric"
        out = out.reset_index()
        out.columns.name = None
        return out
    ids = [c for c in t.columns if c != "File" and not pd.api.types.is_numeric_dtype(t[c])]
    vals = [c for c in t.columns if c not in ids and c != "File"]
    blocks = []
    for keys, g in t.groupby(ids, sort=False, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        b = g.set_index("File")[vals].astype(object).T.reindex(columns=files)
        b.columns.name = None
        b.insert(0, "Metric", b.index)
        for i, (k, v) in enumerate(zip(ids, keys)):
            b.insert(i, k, v)
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


_DL = [0]        # download-button counter (reset every run so keys stay stable)
_SEC = [""]      # title of the section being drawn (used to name downloaded files)


def dl_button(df: pd.DataFrame, name=None, label="⬇ Download CSV"):
    """CSV download for one table / metric, named after the page and section."""
    if df is None or len(df) == 0:
        return
    _DL[0] += 1
    page_ = st.session_state.get("page", "page")
    base = re.sub(r"[^A-Za-z0-9]+", "_", f"{page_}_{name or _SEC[0] or 'table'}").strip("_")[:90]
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=f"{base}.csv",
                       mime="text/csv", key=f"dl_{_DL[0]}")


def show_plain(df: pd.DataFrame, precision=3, name=None):
    st.dataframe(df.style.format(precision=precision, na_rep="–"), hide_index=True)
    dl_button(df, name)


def show_table(df: pd.DataFrame, precision=3, name=None):
    # Table layout switch (top of file): False = files down the rows, metrics across the columns;
    # True = files across the columns, metrics down the rows.
    if FILES_AS_COLUMNS:
        df = files_as_columns(df)
    show_plain(df, precision, name)


def _swap_xy_template(tpl):
    """Swaps the %{x} and %{y} placeholders of a hover / bar-label template."""
    if not isinstance(tpl, str):
        return tpl
    return tpl.replace("%{x", "\0").replace("%{y", "%{x").replace("\0", "%{y")


def swap_axes(fig):
    """Swaps the x and y axes of a chart: what was on x goes to y and what was on y goes to x.
    Bars become horizontal bars; labels, hover text, axis titles, ranges and category order are swapped too.
    Heatmaps (matrices) are transposed, so rows and columns trade places with their axis titles."""
    try:
        for t in fig.data:
            if t.type in ("heatmap", "image"):
                if t.type == "heatmap":
                    t.z = np.asarray(t.z).T
                    t.x, t.y = t.y, t.x
                    t.hovertemplate = _swap_xy_template(t.hovertemplate)
                continue
            t.x, t.y = t.y, t.x
            t.hovertemplate = _swap_xy_template(t.hovertemplate)
            if t.type == "bar":
                t.texttemplate = _swap_xy_template(t.texttemplate)
                t.orientation = "v" if t.orientation == "h" else "h"
        xs, ys = list(fig.select_xaxes()), list(fig.select_yaxes())
        if xs and ys:
            xa, ya = xs[0], ys[0]
            xt, yt = xa.title.text, ya.title.text
            xr, yr = xa.range, ya.range
            xc, yc = (xa.categoryorder, xa.categoryarray), (ya.categoryorder, ya.categoryarray)
            fig.update_xaxes(title_text=yt, range=yr, categoryorder=yc[0], categoryarray=yc[1])
            fig.update_yaxes(title_text=xt, range=xr, categoryorder=xc[0], categoryarray=xc[1])
        first_y = next((t.y for t in fig.data if t.type != "heatmap" and t.y is not None and len(t.y)), None)
        if first_y is not None and isinstance(first_y[0], str):   # names now on y: keep top-to-bottom order
            fig.update_yaxes(autorange="reversed")
        return fig
    except Exception as ex:  # noqa: BLE001 - never break a page because of a cosmetic swap
        st.caption(f"⚠️ Could not swap the axes of this chart ({type(ex).__name__}: {ex}).")
        return fig


def show_variants(variants, table: pd.DataFrame, key: str, precision=2, ratio=(3, 2)):
    """Shows several versions of one chart one after another (e.g. Raw, Linear, Non-linear), then its data table.
    variants = [(label, figure, fit_rows), ...]. Fit equations go in an expander under their graph.
    The table goes below the graphs (or beside them, per the sidebar setting)."""
    swap = SWAP_AXES

    def _graphs():
        for label, f, rows in variants:
            if len(variants) > 1:
                st.markdown(f"**{label}**")
            st.plotly_chart(swap_axes(f) if swap else f, key=f"{key}_{label}")
            if rows:
                with st.expander(f"{label} fit equations"):
                    st.dataframe(pd.DataFrame(rows).style.format(precision=4, na_rep="–"),
                                 hide_index=True)

    if st.session_state.get("table_pos", "Below graph") == "Beside graph":
        c1, c2 = st.columns(list(ratio))
        with c1:
            _graphs()
        with c2:
            st.write("")
            st.write("")
            if table is not None:
                show_table(table, precision)
    else:
        _graphs()
        if table is not None:
            show_table(table, precision)
    st.divider()


def pair(fig, table: pd.DataFrame, key: str, precision=2, ratio=(3, 2), x_order=None, facet=None):
    """Show a graph together with its data table.
    If x_order is given (bar charts), three graphs are shown one after another: Raw (as calculated),
    Linear (straight best-fit line added) and Non-linear (polynomial best-fit curve added)."""
    variants = [("Raw", fig, [])]
    if x_order is not None:
        for mode in TREND_MODES:
            f = go.Figure(fig)                       # copy, so each graph gets its own trend lines
            variants.append((mode, f, add_bar_trends(f, x_order, mode, NL_DEGREE, facet)))
    show_variants(variants, table, key, precision, ratio)


def heatmap(m: pd.DataFrame, title: str, fmt: str = ".1f", diverging=False,
            zmin=None, zmax=None, xlab="To", ylab="From"):
    kw = dict(color_continuous_scale="RdBu_r", color_continuous_midpoint=0) if diverging \
        else dict(color_continuous_scale="Blues", zmin=zmin, zmax=zmax)
    fig = px.imshow(m.values.astype(float), x=[str(c) for c in m.columns],
                    y=[str(i) for i in m.index], text_auto=fmt, aspect="auto",
                    labels=dict(x=xlab, y=ylab, color=""), **kw)
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=60, b=10),
                      height=max(320, 45 * len(m.index) + 120))
    fig.update_xaxes(side="top")
    return fig


def quad_grid_fig(values: dict, title: str, fmt=".2f", zmin=None, zmax=None):
    z = np.array([[values.get(QUADS[r * 3 + c], np.nan) for c in range(3)] for r in range(3)],
                 dtype=float)
    text = [[f"<b>{QUADS[r * 3 + c]}</b><br>"
             f"{'' if np.isnan(z[r, c]) else format(z[r, c], fmt)}"
             for c in range(3)] for r in range(3)]
    if SWAP_AXES:      # x ↔ y: transpose the 3×3 grid (Q1 Q4 Q7 across the top row)
        z = z.T
        text = [list(row) for row in zip(*text)]
    fig = go.Figure(go.Heatmap(z=z, text=text, texttemplate="%{text}", hoverinfo="text",
                               colorscale="Blues", zmin=zmin, zmax=zmax, showscale=False))
    fig.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=45, b=10))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed")
    return fig


def in_columns(items, per_row=3):
    items = list(items)
    for i in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for c, it in zip(cols, items[i:i + per_row]):
            yield c, it


def sample_per_file(d: pd.DataFrame, n=20000) -> pd.DataFrame:
    parts = [g.sample(min(len(g), n), random_state=0) for _, g in d.groupby("File", observed=True)]
    return pd.concat(parts) if parts else d


def files_x_bar(df, value_vars, files, colors, title, ytitle, var_name="Metric", fmt=".2f"):
    """Grouped bar chart: files on the x-axis, one coloured bar per value, side by side."""
    m = df.melt(id_vars="File", value_vars=value_vars, var_name=var_name, value_name="Value")
    if METHOD_META:   # PX4 mode: one panel per metric, files on x, Raw / Linear / Non-linear bars side by side
        m["Log"] = m["File"].astype(str).map(lambda x_: METHOD_META[x_][0])
        m["Method"] = m["File"].astype(str).map(lambda x_: METHOD_META[x_][1])
        logs_ = list(dict.fromkeys(v[0] for v in METHOD_META.values()))
        meths_ = list(dict.fromkeys(v[1] for v in METHOD_META.values()))
        wrap = min(3, len(value_vars))
        fig = px.bar(m, x="Log", y="Value", color="Method", facet_col=var_name, facet_col_wrap=wrap,
                     barmode="group", text_auto=fmt, color_discrete_map=METHOD_COLORS,
                     category_orders={"Log": logs_, "Method": meths_, var_name: list(value_vars)},
                     title=title)
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(title_text="")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(height=380 * math.ceil(len(value_vars) / wrap), yaxis_title=ytitle,
                          legend_title_text="")
        return fig
    fig = px.bar(m, x="File", y="Value", color=var_name, barmode="group", text_auto=fmt,
                 color_discrete_map=colors, category_orders={"File": files, var_name: value_vars},
                 title=title)
    fig.update_layout(yaxis_title=ytitle)
    return fig


# --------------------------------------------------------------------------- #
# Per-log graphs: tolerance bands and region (Raw / Linear / Non-linear grouped together)
# --------------------------------------------------------------------------- #
def add_log_method(t):
    """Adds Log and Method columns (from METHOD_META in PX4 mode; otherwise both = File)."""
    d = t.copy()
    d["File"] = d["File"].astype(str)
    if METHOD_META:
        d["Log"] = d["File"].map(lambda x_: METHOD_META[x_][0])
        d["Method"] = d["File"].map(lambda x_: METHOD_META[x_][1])
    else:
        d["Log"] = d["File"]
        d["Method"] = d["File"]
    return d


def tolerance_per_log(df, vars_, colors, ytitle, key, fmt=".1f", precision=1, ymax=None,
                      show_table=True):
    """One graph per flight log: x axis = tolerance bands, y axis = values.
    In PX4 mode the Raw / Linear / Non-linear methods are bars side by side inside each band."""
    d = add_log_method(df)
    for lg in dict.fromkeys(d["Log"]):
        sub = d[d["Log"] == lg]
        m = sub.melt(id_vars=["File", "Method"], value_vars=vars_, var_name="Tolerance",
                     value_name="Value")
        if METHOD_META:
            fig = px.bar(m, x="Tolerance", y="Value", color="Method", barmode="group", text_auto=fmt,
                         color_discrete_map=METHOD_COLORS,
                         category_orders={"Tolerance": vars_, "Method": list(dict.fromkeys(sub["Method"]))},
                         title=f"{lg} – error tolerance")
        else:
            fig = px.bar(m, x="Tolerance", y="Value", color="Tolerance", barmode="group", text_auto=fmt,
                         color_discrete_map=colors, category_orders={"Tolerance": vars_},
                         title=f"{lg} – error tolerance")
            fig.update_layout(showlegend=False)
        fig.update_layout(yaxis_title=ytitle, xaxis_title="", legend_title_text="")
        if ymax is not None:
            fig.update_layout(yaxis_range=[0, ymax])
        pair(fig, sub[list(df.columns)] if show_table else None, f"{key}_{lg}", precision=precision)


def group_per_log(t, col, order, metric, key, fmt=".2f", precision=2):
    """One graph per flight log: x axis = groups (Top / Middle / Low ...), y axis = metric.
    Raw / Linear / Non-linear bars sit side by side inside each group."""
    d = add_log_method(t)
    d[col] = d[col].astype(str)
    meths = list(dict.fromkeys(d["Method"]))
    for lg in dict.fromkeys(d["Log"]):
        sub = d[d["Log"] == lg]
        present = [o for o in order if o in set(sub[col])]
        fig = px.bar(sub, x=col, y=metric, color="Method", barmode="group", text_auto=fmt,
                     color_discrete_map=METHOD_COLORS if METHOD_META else None,
                     category_orders={col: present, "Method": meths},
                     title=f"{lg} – {metric} by {col.lower()}")
        fig.update_layout(xaxis_title="", legend_title_text="")
        tb = sub.pivot(index="File", columns=col, values=metric).reindex(columns=present).reset_index()
        tb.columns.name = None
        pair(fig, tb, f"{key}_{lg}", precision=precision)


def tol_group_per_log(t, col, order, vars_, ytitle, key, fmt=".1f", precision=1):
    """One graph per flight log: a panel per group (Top / Middle / Low), x axis = tolerance bands,
    Raw / Linear / Non-linear bars side by side inside each panel."""
    d = add_log_method(t)
    d[col] = d[col].astype(str)
    meths = list(dict.fromkeys(d["Method"]))
    for lg in dict.fromkeys(d["Log"]):
        sub = d[d["Log"] == lg]
        present = [o for o in order if o in set(sub[col])]
        m = sub.melt(id_vars=["File", "Method", col], value_vars=vars_, var_name="Tolerance",
                     value_name="Value")
        fig = px.bar(m, x="Tolerance", y="Value", color="Method", facet_col=col, facet_col_wrap=3,
                     barmode="group", text_auto=fmt,
                     color_discrete_map=METHOD_COLORS if METHOD_META else None,
                     category_orders={col: present, "Tolerance": vars_, "Method": meths},
                     title=f"{lg} – error tolerance by {col.lower()}")
        fig.update_layout(height=380 * math.ceil(len(present) / 3) + 80, legend_title_text="")
        fig.update_xaxes(title_text="")
        fig.update_yaxes(title_text="")
        pair(tidy_facets(fig), sub[["File", col] + vars_], f"{key}_{lg}", precision=precision)


def scatter_with_trend(d, x, y, files, cmap, trend, degree, title, key,
                       xname, yname, identity=False):
    d = d.dropna(subset=[x, y])
    if d.empty:
        st.info("No data for this graph.")
        return
    smp = sample_per_file(d)
    fig = px.scatter(smp, x=x, y=y, color="File", opacity=0.25, render_mode="webgl",
                     color_discrete_map=cmap, category_orders={"File": files}, title=title)
    fig.update_traces(marker=dict(size=4))
    if identity:
        lo = float(min(d[x].min(), d[y].min()))
        hi = float(max(d[x].max(), d[y].max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="1 : 1 line",
                                 line=dict(color="grey", dash="dot")))
    base = pd.DataFrame([{"File": f, "Points": int((d["File"] == f).sum()),
                          "Correlation r": d.loc[d["File"] == f, [x, y]].corr().iloc[0, 1]
                          if (d["File"] == f).sum() > 2 else np.nan} for f in files])
    fig.update_layout(height=500)
    variants = [("Raw", fig, [])]
    for mode in TREND_MODES:                         # Linear and Non-linear graphs after the Raw one
        f = go.Figure(fig)
        variants.append((mode, f, add_trends(f, d, x, y, files, cmap, mode, degree,
                                             xname=xname, yname=yname)))
    show_variants(variants, base, key, precision=4)


# --------------------------------------------------------------------------- #
# Reusable tab sections
# --------------------------------------------------------------------------- #
def grouped_section(t, col, order, files, cmap, ref, key, trend, degree,
                    grid=False, mids=None, raw=None, sig="Altitude", all_metrics=False):
    """All general + tolerance metrics by a grouping column (altitude bin / region / quadrant)."""
    if t.empty:
        st.warning("No data for this breakdown.")
        return
    order = [o for o in order if o in set(t[col])]
    per_log = col in ("Region", "Quadrant")   # Region / Quadrant pages: one graph set per flight log
    cat = {col: order, "File": files}

    def _metric_block(metric, ks):
        piv = t.pivot(index=col, columns="File", values=metric).reindex(index=order, columns=files)
        piv.columns = [str(c) for c in piv.columns]

        # 1. selected metric: file names on the x axis, values on the y axis, one coloured bar per group
        by_file = piv.T.rename_axis("File").reset_index()          # table: one row per file
        if mids is not None:  # profile of the metric against the altitude / signal value (line per file)
            xcol = f"{sig} (bin centre)"
            tp = t.assign(**{xcol: t[col].map(mids).astype(float)}).sort_values(xcol)
            fig = px.line(tp, x=xcol, y=metric, color="File", markers=True,
                          color_discrete_map=cmap, category_orders=cat, hover_data={col: True},
                          title=f"{metric} by {sig.lower()}")
            fig.update_layout(height=450)
            variants = [("Raw", fig, [])]
            for mode in TREND_MODES:                     # Linear and Non-linear graphs after the Raw one
                f = go.Figure(fig)
                variants.append((mode, f, add_trends(f, tp, xcol, metric, files, cmap, mode, degree,
                                                     xname=sig.lower()[:3], yname=metric)))
            show_variants(variants, None, f"{key}{ks}_prof", precision=2)
        if per_log:
            group_per_log(t, col, order, metric, f"{key}{ks}_main")
        else:
            fig = px.bar(t, x="File", y=metric, color=col, barmode="group", text_auto=".2f",
                         category_orders={"File": files, col: order}, title=f"{metric} by file and {col}")
            pair(fig, by_file, f"{key}{ks}_main", precision=2, x_order=files)

        # 2. difference vs reference
        if len(files) > 1 and ref in piv.columns:
            delta = piv.sub(piv[ref], axis=0).drop(columns=ref)
            pair(heatmap(delta, f"Δ {metric} vs {ref}", ".2f", diverging=True, xlab="File", ylab=col),
                 delta.reset_index(), f"{key}{ks}_delta", precision=2)

        # 3. quadrant 3×3 maps
        if grid:
            st.markdown(f"**{metric} on the 3×3 quadrant grid**")
            vals = t[metric].astype(float)
            zmin, zmax = (vals.min(), vals.max()) if vals.notna().any() else (None, None)
            for c, f in in_columns(files):
                sub = t[t["File"] == f].set_index(col)[metric].to_dict()
                with c:
                    st.plotly_chart(quad_grid_fig(sub, f, zmin=zmin, zmax=zmax), key=f"{key}{ks}_grid_{f}")
            st.divider()


    if all_metrics:      # Quadrant: a separate set of graphs for every metric, per flight log
        for m_ in MAGNITUDE:
            st.markdown(f"###### {m_} by {col.lower()} (m/s)")
            _metric_block(m_, f"_{m_}")
    else:
        _metric_block(st.selectbox("Metric to compare", PLOT_METRICS, key=f"{key}_metric"), "")

    # 4. error tolerance % and count per group (one panel per file, bars side by side)
    nrow = math.ceil(len(order) / 3)
    for vars_, colors, ylab, k in [(TOL_P, TOL_P_COLORS, "Percentage (%)", "pct"),
                                   (TOL_N, TOL_N_COLORS, "Sample count", "cnt")]:
        if col == "Region":          # no error-tolerance-by-region graphs on the Region page
            continue
        if per_log:
            tol_group_per_log(t, col, order, vars_, ylab, f"{key}_tol_{k}",
                              ".1f" if k == "pct" else "d", 1 if k == "pct" else 0)
            continue
        tb = t.melt(id_vars=["File", col], value_vars=vars_, var_name="Tolerance", value_name="Value")
        fig = px.bar(tb, x="File", y="Value", color="Tolerance", facet_col=col, facet_col_wrap=3,
                     barmode="group", category_orders={**cat, "Tolerance": vars_},
                     color_discrete_map=colors, title=f"Error tolerance ({ylab.lower()}) by {col}")
        fig.update_layout(height=330 * nrow + 80)
        fig.update_yaxes(title_text="")
        pair(tidy_facets(fig), t[["File", col] + vars_], f"{key}_tol_{k}",
             precision=1 if k == "pct" else 0, x_order=files, facet=col)

    # 5. sample count
    npiv = t.pivot(index=col, columns="File", values="N").reindex(index=order, columns=files)
    npiv.columns = [str(c) for c in npiv.columns]
    if per_log:
        group_per_log(t, col, order, "N", f"{key}_n", fmt="d", precision=0)
    else:
        fig = px.bar(t, x="File", y="N", color=col, barmode="group", category_orders=cat,
                     title=f"Sample count by file and {col}")
        pair(fig, npiv.T.rename_axis("File").reset_index(), f"{key}_n", precision=0, x_order=files)

    # 6. error vs altitude scatter with trend (altitude tab only)
    if raw is not None:
        scatter_with_trend(raw, sig, "Error", files, cmap, trend, degree,
                           f"Error vs {sig.lower()} (every sample)", f"{key}_scatter",
                           sig.lower()[:3], "error")

    with st.expander("Full tables – all general and tolerance metrics"):
        show_table(t[["File", col, "N"] + GENERAL])
        show_table(t[["File", col, "N"] + TOL_N + TOL_P], precision=2)


def frequency_section(ft, col, states, files, ref, key, grid=False):
    if ft.empty or ft["Count"].sum() == 0:
        st.warning("No data.")
        return
    cat = {col: states, "File": files}
    pct = ft.pivot(index=col, columns="File", values="Percent").reindex(index=states, columns=files)
    cnt = ft.pivot(index=col, columns="File", values="Count").reindex(index=states, columns=files)
    pct.columns = cnt.columns = [str(c) for c in pct.columns]

    fig = px.bar(ft, x="File", y="Percent", color=col, barmode="group", text_auto=".1f",
                 category_orders=cat, title=f"{col} frequency (% of samples)")
    fig.update_layout(yaxis_title="Percentage (%)", height=480)
    pair(fig, pct.T.rename_axis("File").reset_index(), f"{key}_pct", precision=2, x_order=files)

    fig = px.bar(ft, x="File", y="Count", color=col, barmode="group", text_auto=True,
                 category_orders=cat, title=f"{col} sample count")
    fig.update_layout(yaxis_title="Sample count", height=480)
    pair(fig, cnt.T.rename_axis("File").reset_index(), f"{key}_cnt", precision=0, x_order=files)

    if len(files) > 1 and ref in pct.columns:
        delta = pct.sub(pct[ref], axis=0).drop(columns=ref)
        pair(heatmap(delta, f"Δ percentage points vs {ref}", ".1f", diverging=True,
                     xlab="File", ylab=col), delta.reset_index(), f"{key}_delta", precision=2)

    if grid:
        st.markdown("**Frequency on the 3×3 quadrant grid (%)**")
        zmax = float(np.nanmax(pct.values)) if np.isfinite(pct.values).any() else None
        for c, f in in_columns(files):
            with c:
                st.plotly_chart(quad_grid_fig(pct[f].to_dict(), f, fmt=".1f", zmin=0, zmax=zmax),
                                key=f"{key}_grid_{f}")


def most_frequent_transitions(mats, files, key, what, topn=10):
    stay = st.checkbox(f"Leave out staying in the same {what}", value=True, key=f"{key}_nostay")
    rows = []
    for f in files:
        m = mats[f]
        tot = float(m.values.sum())
        for a_ in m.index:
            for b_ in m.columns:
                if stay and a_ == b_:
                    continue
                c_ = int(m.loc[a_, b_])
                if c_ > 0:
                    rows.append({"File": f, "From": a_, "To": b_, "Transition": f"{a_} → {b_}",
                                 "Count": c_, "Frequency %": 100.0 * c_ / tot if tot else np.nan})
    if not rows:
        st.info("No transitions to show.")
        return
    df = pd.DataFrame(rows)
    for f in files:
        sub = df[df["File"] == f].sort_values("Count", ascending=False).head(topn)
        if sub.empty:
            continue
        st.markdown(f"**{f}** – top {len(sub)}")
        fig = px.bar(sub, x="Count", y="Transition", orientation="h", text="Count",
                     category_orders={"Transition": list(sub["Transition"])})
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=max(300, 34 * len(sub) + 100), yaxis_title="", showlegend=False)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(fig, key=f"{key}_mf_{f}")
        with c2:
            show_plain(sub[["Transition", "Count", "Frequency %"]], 2, name=f"{what}_most_frequent_{f}")
    st.divider()


def transition_section(mats, states, files, cmap, ref, key, what="quadrant"):
    n_ = len(states)
    how = st.radio("Show matrix as", ["Count", "Frequency %"], horizontal=True, key=f"{key}_how",
                   help="Frequency % = transition count / total transitions × 100")
    summ = transition_summary(mats)
    if summ["Total transitions"].sum() == 0:
        st.warning("No transitions found. Check the time / ID columns in Settings (top right).")
        return
    fmt = "d" if how == "Count" else ".1f"
    prec = 0 if how == "Count" else 2
    norm = {f: normalize(m, how) for f, m in mats.items()}
    zmax = max(float(np.nanmax(v.values)) if np.isfinite(v.values).any() else 0 for v in norm.values())

    # 1. the matrix
    _SEC[0] = f"{n_}x{n_} {what} transition matrix"
    st.markdown(f"### {n_} × {n_} {what} transition matrix ({how})")
    st.caption("Rows = From, columns = To")
    for f in files:
        pair(heatmap(norm[f], f, fmt, zmin=0, zmax=zmax or None), norm[f].reset_index(),
             f"{key}_m_{f}", precision=prec, ratio=(1, 1))

    # 2. summary
    _SEC[0] = f"{what} transition summary"
    st.markdown("### Transition summary")
    fig = px.bar(summ, x="File", y="Total transitions", color="File", text_auto=True,
                 category_orders={"File": files}, title="Total transitions per file")
    fig.update_layout(showlegend=False, height=350)
    pair(fig, summ, f"{key}_summary", precision=0, x_order=files)
    out_df = pd.DataFrame([{"File": f, f"From {what}": q, "Value": float(norm[f].loc[q].sum())}
                           for f in files for q in states])
    fig = px.bar(out_df, x="File", y="Value", color=f"From {what}", barmode="group",
                 text_auto=".1f" if how != "Count" else True,
                 category_orders={f"From {what}": states, "File": files},
                 title=f"Transitions starting in each {what} ({how})")
    fig.update_layout(yaxis_title=how)
    opiv = out_df.pivot(index=f"From {what}", columns="File", values="Value").reindex(
        index=states, columns=files)
    opiv.columns = [str(c) for c in opiv.columns]
    pair(fig, opiv.T.rename_axis("File").reset_index(), f"{key}_from", precision=prec, x_order=files)

    # 3. most frequent transitions
    _SEC[0] = f"{what} most frequent transitions"
    st.markdown("### Most frequent transitions")
    most_frequent_transitions(mats, files, key, what)

    # 4. difference vs reference + full table (kept)
    if len(files) > 1:
        st.markdown(f"**Difference vs reference ({ref}) – {how}**")
        refm = normalize(mats[ref], how)
        for f in [f for f in files if f != ref]:
            d = normalize(mats[f], how) - refm
            pair(heatmap(d, f"{f} − {ref}", fmt, diverging=True), d.reset_index(),
                 f"{key}_d_{f}", precision=prec, ratio=(1, 1))

    with st.expander("Full transition table (count and frequency %)"):
        show_table(transitions_long(mats), precision=2, name=f"{what}_transitions_full")


# --------------------------------------------------------------------------- #
# Report-style tables and transition-matrix cards (HTML)
# --------------------------------------------------------------------------- #
import html as _html


def _disp(x):
    """Label shown in tables / matrices ('Middle' is shortened to 'Mid')."""
    return "Mid" if str(x) == "Middle" else str(x)


def _fmt_val(v, fmt):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if callable(fmt):
        return fmt(v)
    if isinstance(v, str):
        return _html.escape(v)
    return format(v, fmt)


def dot_legend(fig, min_traces=2):
    """Round legend dots (as in the reference) instead of Plotly's bar squares / line dashes."""
    try:
        named = [t for t in fig.data if getattr(t, "name", None) and t.showlegend is not False
                 and t.type in ("bar", "scatter")]
        if len(named) < min_traces:
            return
        extra = []
        for t in named:
            col = t.marker.color if t.type == "bar" else t.line.color
            t.showlegend = False
            extra.append(go.Scatter(x=[None], y=[None], mode="markers", name=t.name, hoverinfo="skip",
                                    marker=dict(color=col, size=11, symbol="circle")))
        for e in extra:
            fig.add_trace(e)
        fig.update_layout(legend=dict(itemsizing="constant"))
    except Exception:  # noqa: BLE001 - keep the default legend
        pass


def wide_table(title, subtitle, rows, logs, groups, name, first_col="Speed method / bin", footer=True):
    """One column group per metric, one sub-column per flight log.
    rows   = [{"label": str, "color": hex|None, "vals": {group: {log: value}}, "fmt": {group: fmt}}]
    groups = [{"name": str, "fmt": format spec, "color": True|False (best / worst across logs)}]"""
    h = ['<div class="wt"><div class="wt-top"><div><div class="wt-title">%s</div>%s</div></div>'
         '<div class="wt-scroll"><table class="wtab"><thead><tr><th rowspan="2" class="wt-first">%s</th>'
         % (_html.escape(title), (f'<div class="wt-sub">{_html.escape(subtitle)}</div>' if subtitle else ""),
            _html.escape(first_col))]
    for g in groups:
        h.append(f'<th colspan="{len(logs)}" class="wt-grp">{_html.escape(g["name"])}</th>')
    h.append("</tr><tr>")
    for g in groups:
        for lg in logs:
            h.append(f'<th class="wt-log" title="{_html.escape(str(lg))}">{_html.escape(str(lg))}'
                     f'<span class="wt-sort">⇅</span></th>')
    h.append("</tr></thead><tbody>")
    flat = []
    for r in rows:
        dot = f'<span class="wt-dot" style="background:{r["color"]}"></span>' if r.get("color") else ""
        h.append(f'<tr><td class="wt-first">{dot}{_html.escape(r["label"])}</td>')
        rec = {first_col: r["label"]}
        for g in groups:
            vals = r["vals"].get(g["name"], {})
            fin = {lg: vals.get(lg) for lg in logs
                   if isinstance(vals.get(lg), (int, float, np.floating, np.integer)) and np.isfinite(vals.get(lg))}
            lo = hi = None
            if g.get("color") and len(fin) > 1 and max(fin.values()) > min(fin.values()):
                lo, hi = min(fin.values()), max(fin.values())
            for lg in logs:
                v = vals.get(lg)
                cls = ""
                if lo is not None and lg in fin:
                    cls = " best" if fin[lg] == lo else (" worst" if fin[lg] == hi else "")
                if g.get("flag") and lg in fin and fin[lg] < g["flag"]:
                    cls += " flag"
                f_ = (r.get("fmt") or {}).get(g["name"], g["fmt"])
                h.append(f'<td class="wt-c{cls}">{_fmt_val(v, f_)}</td>')
                rec[f'{g["name"]} | {lg}'] = v
        h.append("</tr>")
        flat.append(rec)
    h.append("</tbody></table></div>")
    if footer:
        h.append('<div class="wt-foot"><span>Errors: estimate − PX4 reference · AE = absolute error · m/s</span>'
                 '<span><b class="best-t">Best error</b> / <b class="worst-t">Worst error</b> · compared across '
                 'logs by absolute magnitude</span></div>')
    h.append("</div>")
    st.markdown("".join(h), unsafe_allow_html=True)
    dl_button(pd.DataFrame(flat), name=name)


_MAT_COLORS = ["#eaf6f2", "#c6eae0", "#9ad6c5", "#63bba5", "#2a9783"]


def matrix_card_html(log_label, n_idx, mat, states, zmax):
    """One flight log: transition matrix as shaded cells with the count and the percentage."""
    total = int(mat.values.sum())
    step = max(int(math.ceil(zmax / 4)), 1) if zmax > 0 else 1
    big = len(states) > 5
    cells = ['<div class="mx" style="grid-template-columns:auto repeat(%d,1fr)">' % len(states), "<div></div>"]
    for c in states:
        cells.append(f'<div class="mx-h">{_html.escape(_disp(c))}</div>')
    for r in states:
        cells.append(f'<div class="mx-h mx-r">{_html.escape(_disp(r))}</div>')
        for c in states:
            v = int(mat.loc[r, c])
            lvl = 0 if v == 0 else min(int(math.ceil(v / step)), 4)
            col = "#fff" if lvl == 4 else "#1f2937"
            pct = 100.0 * v / total if total else 0.0
            cells.append(f'<div class="mx-c{" sm" if big else ""}" style="background:{_MAT_COLORS[lvl]};color:{col}">'
                         f'<b>{v:,}</b><span>{pct:.1f}%</span></div>')
    cells.append("</div>")
    leg = ['<div class="mx-leg">']
    leg.append(f'<span><i style="background:{_MAT_COLORS[0]}"></i>0</span>')
    for k in range(1, 5):
        leg.append(f'<span><i style="background:{_MAT_COLORS[k]}"></i>≤ {step * k:,}</span>')
    leg.append("</div>")
    return (f'<div class="vcard"><div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_idx:02d}</span>'
            f'<span class="log-name">{_html.escape(str(log_label))}</span></div>' + "".join(cells) + "".join(leg)
            + f'<div class="mx-foot"><span>{total:,} transitions</span><span>Missing-frame gaps excluded</span></div></div>')


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Flight Logs look & feel (CSS, brand, menu, header, KPI cards)
# --------------------------------------------------------------------------- #
APP_NAME = "Flight Logs"
_DOC_ICON = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0b8f6a" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
            '<path d="M14 3v5h5M9 13h6M9 17h6"/></svg>')
APP_TAGLINE = "FLIGHT INTELLIGENCE"
APP_SUBTITLE = "UAV Ground Speed Analytics"

# (section label, [(page key, menu title, material icon)])
NAV = [
    ("Workspace", [("overview", "Overview", ":material/dashboard:")]),
    ("Flight Analytics", [
        ("speed", "Speed Evaluation", ":material/monitor_heart:"),
        ("altitude", "Altitude Analysis", ":material/landscape:"),
        ("region", "Region Analysis", ":material/view_agenda:"),
        ("throttle", "Throttle Analysis", ":material/speed:"),
        ("airspeed", "Airspeed Analysis", ":material/air:"),
        ("quadrant", "Quadrant Analysis", ":material/grid_view:"),
        ("transitions", "Quadrant Transitions", ":material/account_tree:"),
        ("frequency", "Region Frequency", ":material/bar_chart:"),
    ]),
    ("Compare", [("multilog", "Multilog Comparison", ":material/compare_arrows:")]),
]

# page key -> (page title, subtitle)
PAGE_META = {
    "overview": ("Overview Dashboard", "Ground-speed estimation performance across your flight logs."),
    "speed": ("Speed Evaluation", "PX4 reference vs raw, linear and non-linear compensated ground speed."),
    "altitude": ("Altitude Analysis", "General and error tolerance metrics by altitude bin."),
    "region": ("Region Analysis", "General and error tolerance metrics for the Top, Middle and Low regions."),
    "throttle": ("Throttle Analysis", "Throttle signal and error metrics by throttle bin."),
    "airspeed": ("Airspeed Analysis", "Airspeed signal and error metrics by airspeed bin."),
    "quadrant": ("Quadrant Analysis", "General and error tolerance metrics for quadrants Q1–Q9."),
    "transitions": ("Quadrant Transitions", "9 × 9 transition matrix with counts and frequency percentages."),
    "frequency": ("Region Frequency", "Sample count and percentage per region and per quadrant."),
    "multilog": ("Multilog Comparison", "Every uploaded flight log compared side by side."),
}

THEME_CSS = """
<style>
:root{
  --bg:#f4f6f8; --panel:#ffffff; --ink:#111827; --muted:#6b7280; --line:#e5e7eb;
  --side:#161d26; --side-ink:#aab4c0; --green:#0b8f6a; --green-soft:rgba(34,197,94,.16);
}
html, body, .stApp, [data-testid="stAppViewContainer"]{ background:var(--bg) !important; }
[data-testid="stHeader"]{ background:transparent !important; height:0; }
[data-testid="stToolbar"]{ display:none; }
.block-container{ padding:0 2.2rem 3rem 2.2rem !important; max-width:100% !important; }
h1,h2,h3,h4{ color:var(--ink); letter-spacing:-0.01em; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{ background:var(--side) !important; border-right:0; min-width:290px; max-width:290px; }
[data-testid="stSidebar"] > div{ background:var(--side) !important; }
[data-testid="stSidebar"] *{ color:var(--side-ink); }
/* the dark background must reach every wrapper Streamlit puts inside the sidebar (differs by version) */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div, [data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"], [data-testid="stSidebarNav"], [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{
  background:var(--side) !important; }
[data-testid="stSidebar"]{ visibility:visible !important; transform:none !important; }
[data-testid="stSidebar"] .brand .name, [data-testid="stSidebar"] .brand .name b{ color:#ffffff !important; }
[data-testid="stSidebar"] .nav-label{ color:#7d8998 !important; }
[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stButton > button p{ color:#cdd5df !important; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[kind="primary"]{ color:#eafff6 !important; }
[data-testid="stSidebarHeader"]{ display:none; }
[data-testid="stSidebarUserContent"]{ padding-top:1.2rem; }
.brand{ display:flex; align-items:center; gap:.8rem; padding:.4rem .4rem 1.4rem .4rem; }
.brand .name{ font-size:1.9rem; font-weight:300; color:#e5e7eb; line-height:1.05; }
.brand .name b{ font-weight:800; color:#ffffff; }
.brand .tag{ font-size:.72rem; letter-spacing:.16em; color:#8b97a5; margin-top:.15rem; }
.nav-label{ font-size:.74rem; letter-spacing:.14em; font-weight:700; color:#7d8998; text-transform:uppercase;
            margin:1.3rem 0 .35rem .4rem; }
[data-testid="stSidebar"] .stButton{ margin:0 0 .12rem 0; }
[data-testid="stSidebar"] .stButton > button{
  width:100%; justify-content:flex-start; text-align:left; background:transparent !important; border:0 !important;
  box-shadow:none !important; color:var(--side-ink) !important; font-weight:600; font-size:1rem;
  padding:.72rem .9rem; border-radius:11px; gap:.7rem; }
[data-testid="stSidebar"] .stButton > button:hover{ background:rgba(255,255,255,.06) !important; color:#fff !important; }
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]{
  background:var(--green-soft) !important; color:#eafff6 !important; }
[data-testid="stSidebar"] .stButton > button p{ text-align:left; margin:0; }
.side-foot{ font-size:.72rem; color:#5f6b79; margin:2rem 0 0 .4rem; }

/* ---------- top bar ---------- */
.st-key-topbar{ background:var(--panel); border-bottom:1px solid var(--line); margin:0 -2.2rem 1.6rem -2.2rem;
                padding:.9rem 2.2rem .5rem 2.2rem; }
.crumb{ font-size:1.05rem; color:var(--muted); padding-top:.45rem; }
.crumb b{ color:var(--ink); font-weight:700; }
.crumb .sep{ margin:0 .7rem; color:#9ca3af; }
.top-right{ text-align:right; color:var(--muted); font-size:1rem; padding-top:.4rem; }
.pill{ display:inline-block; margin-left:.7rem; padding:.28rem .65rem; border-radius:7px; background:#e9edf1;
       color:#4b5563; font-size:.74rem; font-weight:700; letter-spacing:.06em; }

/* ---------- page header ---------- */
.page-head h1{ font-size:2.45rem; font-weight:800; margin:.2rem 0 .3rem 0; padding:0; line-height:1.15; }
.page-head .badge{ font-size:.78rem; font-weight:700; letter-spacing:.07em; vertical-align:middle; margin-left:.8rem;
                   padding:.38rem .7rem; border-radius:8px; background:#e9edf1; color:#4b5563; }
.page-head p{ color:var(--muted); font-size:1.12rem; margin:.2rem 0 0 0; max-width:34rem; }
.st-key-export_box button{ background:#fff !important; color:var(--ink) !important; border:1px solid var(--line) !important;
                           border-radius:11px; font-weight:700; padding:.6rem 1rem; box-shadow:0 1px 2px rgba(0,0,0,.05); }
.st-key-upload_box button{ background:var(--green) !important; color:#fff !important; border:0 !important;
                           border-radius:11px; font-weight:700; padding:.7rem 1rem; }
.st-key-upload_box button *{ color:#fff !important; }

/* ---------- filters card ---------- */
.st-key-filters{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; margin:1.1rem 0 1.2rem 0; }
.st-key-filters [data-testid="stWidgetLabel"]{ display:none; }
.flt-label{ font-weight:700; color:var(--ink); padding-top:.55rem; font-size:1rem; }
.flt-sub{ color:var(--muted); padding-top:.55rem; font-size:1rem; text-align:right; }

/* ---------- KPI cards ---------- */
.kpis{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:1rem; margin:0 0 1.6rem 0; }
@media (max-width:1100px){ .kpis{ grid-template-columns:repeat(2, minmax(0,1fr)); } }
.kpi{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:1.15rem 1.3rem 1.2rem 1.3rem; }
.kpi-top{ display:flex; justify-content:space-between; align-items:flex-start; gap:.6rem; }
.kpi-label{ color:var(--muted); font-size:1.02rem; line-height:1.35; }
.kpi-ico{ width:2.7rem; height:2.7rem; border-radius:10px; background:#eef1f4; display:flex; align-items:center;
          justify-content:center; flex:0 0 auto; }
.kpi-ico svg{ width:1.35rem; height:1.35rem; stroke:#374151; fill:none; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }
.kpi-val{ font-size:2.6rem; font-weight:700; color:var(--ink); margin:.6rem 0 .3rem 0; line-height:1.1; }
.kpi-val small{ font-size:1.05rem; font-weight:500; color:var(--muted); margin-left:.35rem; }
.kpi-sub{ color:var(--muted); font-size:.95rem; line-height:1.4; }
.kpi-sub.good{ color:#0b7a5a; }
.log-head{ display:flex; align-items:center; gap:10px; margin:6px 0 2px; }
.log-badge{ background:#eaeef2; color:#6b7684; border-radius:8px; padding:8px 14px; font-size:.85rem;
  font-weight:600; letter-spacing:.03em; }
.log-name{ font-weight:600; font-size:1.05rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }

.wt{ background:#fff; border:1px solid var(--line); border-radius:12px; margin:0 0 1.2rem; overflow:hidden; }
.zl{ text-align:right; font-family:ui-monospace,Menlo,Consolas,monospace; font-size:.8rem; color:#6b7684; padding-top:.55rem; }
[class*="st-key-zb_"] button{ border:none !important; background:transparent !important; box-shadow:none !important;
  min-height:2rem; padding:0 .2rem; color:#111827; }
[class*="st-key-zb_"] button:disabled{ color:#9ca3af; }
[class*="st-key-zb_"]{ display:flex; justify-content:center; }
.wt-top{ padding:1rem 1.3rem .6rem; }
.wt-title{ font-weight:700; font-size:1.1rem; color:#1f2937; }
.wt-sub{ color:#6b7684; font-size:.8rem; margin-top:.2rem; }
.wt-scroll{ overflow-x:auto; }
table.wtab{ border-collapse:collapse; width:100%; min-width:760px; font-size:.9rem; }
table.wtab th{ background:#eff3f6; color:#6b7684; font-weight:500; text-align:left; padding:.7rem .9rem;
  border-bottom:1px solid var(--line); border-left:1px solid var(--line); white-space:nowrap; }
table.wtab th.wt-first{ color:#1f2937; font-weight:600; background:#eff3f6; min-width:240px; border-left:none; }
table.wtab th.wt-grp{ text-align:left; padding-left:1.1rem; }
table.wtab th.wt-log{ max-width:230px; min-width:150px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
table.wtab th.wt-log .wt-sort{ margin-left:.45rem; color:#374151; font-size:1.05rem; }
table.wtab td{ padding:.85rem .9rem; border-bottom:1px solid var(--line); border-left:1px solid var(--line); color:#1f2937; }
table.wtab td.wt-first{ font-weight:600; border-left:none; white-space:nowrap; }
td.best{ background:#dff3e8; color:#0b7a5a; font-weight:700; }
td.worst{ background:#fbeaec; color:#c62f3b; font-weight:700; }
td.flag{ color:#c76a00; font-weight:700; }
.wt-dot{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:.6rem; }
.wt-foot{ display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; padding:.8rem 1.3rem;
  color:#6b7684; font-size:.8rem; border-top:1px solid var(--line); }
.best-t{ color:#0b7a5a; font-weight:500; } .worst-t{ color:#c62f3b; font-weight:500; }
.mx{ display:grid; gap:5px; margin:1rem 0 .6rem; align-items:center; }
.mx-h{ text-align:center; color:#6b7684; font-size:.78rem; }
.mx-c{ border-radius:6px; padding:5px 0; text-align:center; line-height:1.15; min-width:0; }
.mx-c b{ display:block; font-weight:500; font-size:1rem; white-space:nowrap; }
.mx-c span{ display:block; font-size:.62rem; opacity:.85; white-space:nowrap; }
.mx-c.sm{ overflow:hidden; } .mx-c.sm b{ font-size:.68rem; letter-spacing:-.02em; } .mx-c.sm span{ font-size:.46rem; letter-spacing:-.03em; }
.mx-leg{ display:flex; flex-wrap:wrap; gap:.7rem 1rem; justify-content:center; font-size:.8rem; color:#6b7684; margin:.6rem 0; }
.mx-leg i{ display:inline-block; width:14px; height:14px; border-radius:3px; margin-right:.4rem; vertical-align:-2px; }
.mx-foot{ display:flex; justify-content:space-between; border-top:1px solid var(--line); margin-top:.6rem; padding-top:.7rem;
  color:#6b7684; font-size:.82rem; }
.qgrid{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:.8rem; }
.qtile{ background:#dcf5ee; border:1px solid #b7e4d6; border-radius:8px; padding:6px 6px 8px; text-align:center; min-width:0; }
.qtile .qn{ font-size:1.05rem; color:#1f2937; }
.qtile .qv{ font-size:1.9rem; font-weight:600; color:#1f2937; margin:.55rem 0 .45rem; }
.qtile .qs{ font-size:.72rem; color:#6b7684; text-align:left; line-height:1.3; }
.vcard{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; margin-bottom:1rem; }
.vpill{ display:inline-block; padding:.3rem .75rem; border-radius:999px; font-weight:700; font-size:.78rem; letter-spacing:.06em; }
.vpill.ok{ background:#dcfce7; color:#166534; }
.vpill.bad{ background:#fee2e2; color:#991b1b; }
.vpill.na{ background:#e9edf1; color:#4b5563; }
.vmeta{ color:var(--muted); font-size:.95rem; margin-top:.6rem; line-height:1.7; }
.vmeta b{ color:var(--ink); }

/* ---------- content ---------- */
[data-testid="stTabs"] button[aria-selected="true"]{ color:var(--green) !important; }
[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }
div[data-testid="stPlotlyChart"]{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:.4rem; }
hr{ border-color:var(--line) !important; }
</style>
"""

_ICON = {
    "logs": '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
    "pulse": '<svg viewBox="0 0 24 24"><polyline points="3 12 7 12 10 5 14 19 17 12 21 12"/></svg>',
    "target": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/></svg>',
    "check": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><polyline points="8 12 11 15 16 9"/></svg>',
}

_BRAND_LOGO = ('<svg width="44" height="44" viewBox="0 0 44 44" fill="none" stroke="#10b981" stroke-width="2.6" '
               'stroke-linecap="round"><circle cx="22" cy="22" r="16"/><circle cx="22" cy="22" r="3.2" fill="#10b981"/>'
               '<line x1="22" y1="2" x2="22" y2="10"/><line x1="22" y1="34" x2="22" y2="42"/>'
               '<line x1="2" y1="22" x2="10" y2="22"/><line x1="34" y1="22" x2="42" y2="22"/></svg>')


def kpi_card(label: str, value: str, unit: str, sub: str, icon: str, good: bool = False) -> str:
    unit_html = f"<small>{unit}</small>" if unit else ""
    cls = "kpi-sub good" if good else "kpi-sub"
    return (f'<div class="kpi"><div class="kpi-top"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-ico">{_ICON[icon]}</div></div>'
            f'<div class="kpi-val">{value}{unit_html}</div><div class="{cls}">{sub}</div></div>')


def box(key: str, border: bool = False):
    """A container that carries a CSS class (st-key-<key>); falls back on older Streamlit."""
    try:
        return st.container(key=key, border=border)
    except TypeError:
        try:
            return st.container(border=border)
        except TypeError:
            return st.container()


def popover(label: str, icon: str = None):
    """Opens a small panel from a button (falls back to an expander on older Streamlit)."""
    if hasattr(st, "popover"):
        try:
            return st.popover(label, icon=icon) if icon else st.popover(label)
        except TypeError:
            return st.popover(label)
    return st.expander(label)


def go_to(key: str):
    st.session_state["page"] = key


def render_sidebar() -> str:
    """Brand + grouped menu (buttons). Returns the key of the page that is open."""
    sb = st.sidebar
    st.session_state.setdefault("page", "overview")
    sb.markdown(f'<div class="brand"><div><div class="name"><b>Flight</b> Logs</div>'
                '</div></div>', unsafe_allow_html=True)
    for section, items in NAV:
        sb.markdown(f'<div class="nav-label">{section}</div>', unsafe_allow_html=True)
        for key, title, icon in items:
            kw = dict(key=f"nav_{key}", type="primary" if st.session_state["page"] == key else "secondary",
                      use_container_width=True, on_click=go_to, args=(key,))
            try:
                sb.button(title, icon=icon, **kw)
            except TypeError:                       # older Streamlit: no icon argument
                sb.button(title, **kw)
    sb.markdown('<div class="side-foot">Flight Logs · build 2026-12-08b (reference match)</div>', unsafe_allow_html=True)
    return st.session_state["page"]


def section_of(page: str) -> str:
    for section, items in NAV:
        if any(k == page for k, _, _ in items):
            return section
    return "Workspace"


def page_title(page: str) -> str:
    for _, items in NAV:
        for k, t, _ in items:
            if k == page:
                return t
    return page.title()


def head_html(page: str, n_logs: int) -> str:
    title, sub = PAGE_META[page]
    badge = ""
    if page == "overview":
        badge = f'<span class="badge">{n_logs} LOG{"S" if n_logs != 1 else ""}</span>'
    return f'<div class="page-head"><h1>{title}{badge}</h1><p>{sub}</p></div>'


SIGNAL_NAMES = {"Speed": "spd", "Airspeed": "air", "Throttle": "thr"}


def main():
    st.set_page_config(page_title="Flight Logs", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    _DL[0] = 0
    if not hasattr(st, "_orig_markdown"):                 # remember the heading above each table / chart
        st._orig_markdown, st._orig_subheader = st.markdown, st.subheader

    def _md(body=None, *a_, **k_):
        if isinstance(body, str) and body.lstrip().startswith("#"):
            _SEC[0] = body.lstrip("# ").replace("*", "").strip()
        return st._orig_markdown(body, *a_, **k_)

    def _sub(body=None, *a_, **k_):
        if isinstance(body, str):
            _SEC[0] = body.strip()
        return st._orig_subheader(body, *a_, **k_)
    st.markdown, st.subheader = _md, _sub

    # Graphs: no zoom toolbar; two-finger pinch / scroll wheel zooms, one finger / mouse drag pans,
    # double-click resets the view.
    _orig_pc = getattr(st.plotly_chart, "_orig", st.plotly_chart)      # survives Streamlit reruns
    _PCFG = {"displayModeBar": False, "scrollZoom": True, "doubleClick": "reset", "displaylogo": False}

    def _plotly(fig, *a_, **k_):
        try:
            fig.update_layout(dragmode="pan")
        except Exception:
            pass
        try:
            return _orig_pc(fig, *a_, config=_PCFG, **k_)
        except TypeError:
            return _orig_pc(fig, *a_, **k_)
    _plotly._orig = _orig_pc
    st.plotly_chart = _plotly
    page = render_sidebar()                     # dark menu on the left; returns the open page

    # ---------- top bar: breadcrumb + settings ----------
    with box("topbar"):
        t1, t2, t3 = st.columns([5, 3, 1.6])
        t1.markdown(f'<div class="crumb">{section_of(page)}<span class="sep">›</span>'
                    f'<b>{page_title(page)}</b></div>', unsafe_allow_html=True)
        t2.markdown(f'<div class="top-right">{APP_SUBTITLE}<span class="pill">UPLOADED DATA</span></div>',
                    unsafe_allow_html=True)
        with t3:
            tc1, tc2 = st.columns(2)
            with tc1:
                cfg = popover("Settings", icon=":material/tune:")
            with tc2:
                with popover("Help", icon=":material/help_outline:"):
                    st.markdown("**MAE** – average absolute error (m/s). **RMSE** – typical error, big misses count more. "
                                "**P90 / P95 / P99** – 90 / 95 / 99 % of samples have less error than this.  \n"
                                f"**Within ±{TOL[0]} m/s** – share of samples close enough to the reference.  \n"
                                "**Raw / Linear / Non-linear** – raw calculated speed and the same speed after "
                                "linear or non-linear compensation, compared with the PX4 reference.")

    # ---------- page header (title left, Export + Upload buttons right) ----------
    hl, hr = st.columns([3, 1.9])
    hb1, hb2 = hr.columns(2)
    with hb2:
        with box("upload_box"):
            with popover("Upload flight logs", icon=":material/upload:"):
                uploads = st.file_uploader("Upload CSV / Excel files (one per flight log, model or dataset)",
                                           type=["csv", "txt", "xlsx", "xls"], accept_multiple_files=True)
    # files added from Overview -> Flight logs -> Manage logs (kept in session state, so they survive page changes)
    _have = {u.name for u in (uploads or [])}
    uploads = list(uploads or []) + [f_ for f_ in st.session_state.get("_extra_files", []) if f_.name not in _have]
    if not uploads:
        hl.markdown(head_html(page, 0), unsafe_allow_html=True)
        st.info("Click **Upload flight logs** (top right) and add one or more CSV / Excel files. "
                "Files should share the same column names.")
        st.stop()

    raw = {}
    for up in uploads:
        try:
            raw[up.name] = read_table(up.name, up.getvalue())
        except Exception as ex:  # noqa: BLE001
            st.error(f"Could not read {up.name}: {ex}")
    if not raw:
        hl.markdown(head_html(page, 0), unsafe_allow_html=True)
        st.stop()
    all_names = list(raw)
    known = st.session_state.get("_known_logs", [])
    st.session_state["_known_logs"] = list(all_names)
    inc_ = [k for k in st.session_state.get("_included", all_names) if k in all_names] + \
           [k for k in all_names if k not in known]
    inc_ = list(dict.fromkeys(inc_))
    st.session_state["_included"] = inc_          # plain key: survives page changes
    if "inc_w" in st.session_state:               # let the Manage logs list show newly added files as selected
        st.session_state["inc_w"] = [k for k in inc_ if k in all_names]
    if inc_:
        raw = {k: v for k, v in raw.items() if k in inc_}
    hl.markdown(head_html(page, len(raw)), unsafe_allow_html=True)

    cfg.markdown("**Rename files (labels in charts)**")
    labels, used = {}, set()
    for name in raw:
        lab = cfg.text_input(name, Path(name).stem, key=f"lbl_{name}").strip() or Path(name).stem
        base, i = lab, 2
        while lab in used:
            lab, i = f"{base} ({i})", i + 1
        used.add(lab)
        labels[name] = lab
    logs = list(labels.values())

    frames = list(raw.values())
    cols = [c for c in frames[0].columns if all(c in f.columns for f in frames[1:])]
    if not cols:
        st.error("The uploaded files have no column names in common.")
        st.stop()
    all_cols = list(dict.fromkeys(c for f in frames for c in f.columns))   # every column of any file

    # ---------- display (inside Settings) ----------
    cfg.markdown("**Display**")
    trend, degree = "Raw", NL_DEGREE   # every graph is shown as Raw, Linear and Non-linear
    cfg.radio("Table position", ["Below graph", "Beside graph"], horizontal=True, key="table_pos")
    cfg.markdown("---")
    cfg.markdown("**Data & columns (auto-detected)**")

    # error
    cfg.markdown("**Wind error (m/s)**")
    pred_guess, act_guess, err_guess = (guess(cols, PRED_KEYS), guess(cols, OBS_KEYS),
                                        guess(cols, ERR_KEYS))
    px4_guess, meth_guess = detect_methods(cols)
    found_methods = px4_guess is not None and any(meth_guess.values())
    err_modes = [METHOD_MODE, "Predicted − Actual", "Error column in file"]
    err_mode = cfg.radio("Error source", err_modes,
                         index=0 if found_methods else (1 if (pred_guess and act_guess and not err_guess) else 2),
                         key="err_mode")
    method_mode = err_mode == METHOD_MODE
    pred_mode = err_mode == "Predicted − Actual"
    method_cols = {}
    if method_mode:
        ref_c = pick(cfg, "PX4 reference ground speed (truth)", cols, ["px4", "reference"], key="ref_c",
                     default=px4_guess)
        for m_ in METHODS:
            c_ = pick(cfg, f"{m_} column", cols, [], optional=True, key=f"mc_{m_}", default=meth_guess[m_])
            if c_:
                method_cols[m_] = c_
        cfg.caption("Error = compensated / raw speed − PX4 reference.")
        if not method_cols:
            cfg.warning("Choose at least one of the Raw / Linear / Non-linear columns.")
    elif pred_mode:
        pred = pick(cfg, "Predicted / model wind", cols, PRED_KEYS, key="pred")
        act = pick(cfg, "Actual / observed wind", cols, OBS_KEYS, key="act")
    else:
        errc = pick(cfg, "Error column", cols, ERR_KEYS, key="errc")
    abs_pct = cfg.checkbox("Median / P90 / P95 / P99 on |error|", value=True,
                           help="Ticked: percentiles of absolute error. Unticked: of signed error. "
                                "Min and Max always use the signed error.")

    # altitude
    cfg.markdown("**Altitude**")
    alt_col = pick(cfg, "Altitude column", cols, ALT_KEYS, optional=True, key="alt")
    alt_all = pd.concat([num(f[alt_col]) for f in frames]) if alt_col else pd.Series(dtype=float)
    alt_ok = bool(alt_all.notna().any())
    bin_size, custom_edges = 1.0, ""
    if alt_col and alt_ok:
        amin, amax = float(alt_all.min()), float(alt_all.max())
        bin_size = cfg.number_input("Altitude bin size", min_value=1e-9,
                                    value=nice((amax - amin) / 10), format="%g", key="binsize")
        custom_edges = cfg.text_input("Custom bin edges (optional)",
                                      placeholder="e.g. 0, 1000, 3000, 6000", key="edges")
    elif alt_col:
        cfg.warning("Altitude column has no numeric values.")

    # region
    cfg.markdown("**Region (Top / Middle / Low)**")
    reg_opts = ["Column in file", "Derive from altitude", "Not available"]
    reg_guess = guess(cols, ["region", "layer", "zone"])
    reg_mode = cfg.radio("Region source", reg_opts,
                         index=0 if reg_guess else (1 if alt_ok else 2), key="reg_mode")
    if reg_mode == reg_opts[0]:
        reg_col = pick(cfg, "Region column", cols, ["region", "layer", "zone"], key="reg_col")
        cfg.caption("Values like Top/High/Upper, Middle/Mid, Low/Bottom are recognised.")
    elif reg_mode == reg_opts[1]:
        if not alt_ok:
            cfg.warning("Choose a numeric altitude column first.")
            reg_mode = reg_opts[2]
        else:
            d1, d2 = np.nanpercentile(alt_all, [100 / 3, 200 / 3])
            t1 = cfg.number_input("Low / Middle boundary", value=float(round(d1, 2)), key="t1")
            t2 = cfg.number_input("Middle / Top boundary", value=float(round(d2, 2)), key="t2")
            if t2 <= t1:
                cfg.error("Middle/Top boundary must be greater than Low/Middle boundary.")
            cfg.caption(f"Low < {t1:g} ≤ Middle < {t2:g} ≤ Top")

    spd_default = next((c for c in cols if "speed" in c.lower() and "air" not in c.lower()), None) \
        or guess(cols, ["gs", "velocity"])
    # quadrant
    cfg.markdown("**Quadrant (Q1–Q9)**")
    q_opts = ["Column in file", "Derive from 3×3 grid of two columns", "Not available",
              "Auto: level (altitude / speed) × error band"]
    q_guess = guess(cols, ["quadrant", "quad", "sector", "cell"])
    q_mode = cfg.radio("Quadrant source", q_opts, index=0 if q_guess else 3, key="q_mode")
    if q_mode == q_opts[0]:
        q_col = pick(cfg, "Quadrant column", cols, ["quadrant", "quad", "sector", "cell"], key="q_col")
        cfg.caption("Values like Q1…Q9 or 1…9 are recognised.")
    elif q_mode == q_opts[1]:
        qx = pick(cfg, "X column (grid columns)", cols, ["lon", "longitude", "x", "u"], key="qx")
        qy = pick(cfg, "Y column (grid rows)", cols, ["lat", "latitude", "y", "v"], key="qy")
        xs = pd.concat([num(f[qx]) for f in frames])
        ys = pd.concat([num(f[qy]) for f in frames])
        if xs.notna().any() and ys.notna().any():
            dx1, dx2 = np.nanpercentile(xs, [100 / 3, 200 / 3])
            dy1, dy2 = np.nanpercentile(ys, [100 / 3, 200 / 3])
            c1, c2 = cfg.columns(2)
            x1 = c1.number_input("X split 1", value=float(round(dx1, 4)), format="%g", key="x1")
            x2 = c2.number_input("X split 2", value=float(round(dx2, 4)), format="%g", key="x2")
            y1 = c1.number_input("Y split 1", value=float(round(dy1, 4)), format="%g", key="y1")
            y2 = c2.number_input("Y split 2", value=float(round(dy2, 4)), format="%g", key="y2")
            cfg.caption("Grid layout:  Q1 Q2 Q3 (highest Y) / Q4 Q5 Q6 / Q7 Q8 Q9 (lowest Y); "
                        "X increases left → right.")
        else:
            cfg.warning("X / Y columns need numeric values.")
            q_mode = q_opts[2]

    elif q_mode == q_opts[3]:
        cfg.caption(f"Q1–Q3 = high level, Q4–Q6 = middle, Q7–Q9 = low (thirds of altitude, or of PX4 / "
                    f"speed if there is no altitude). Within a row: error < −{TOL[0]} | within ±{TOL[0]} | "
                    f"> +{TOL[0]} m/s.")

    def lvl_of(df_):
        if alt_col:
            return num(df_[alt_col])
        if method_mode:
            return num(df_[ref_c])
        return num(df_[spd_default]) if spd_default else pd.Series(np.nan, index=df_.index)

    if q_mode == q_opts[3]:
        lv_all = pd.concat([lvl_of(f) for f in frames])
        if lv_all.notna().any():
            lq1, lq2 = np.nanpercentile(lv_all, [100 / 3, 200 / 3])
        else:
            q_mode = q_opts[2]

    # sequence
    cfg.markdown("**Sequence (for transitions)**")
    time_col = pick(cfg, "Time / order column", cols,
                    ["frame", "frame_id", "frame_number", "time", "timestamp", "datetime", "date", "epoch"], optional=True, key="time")
    id_col = pick(cfg, "Track / flight ID column", cols,
                  ["id", "flight_id", "track_id", "flight", "track", "sonde", "station"],
                  optional=True, key="gid")
    cfg.caption("Transitions are counted between consecutive rows (sorted by time) within the same ID. "
                "Without a time column the file's row order is used.")

    # frame number for every graph's x axis: a numeric "frame" column, else the row number (1, 2, 3 ...)
    _bad = ("width", "height", "rate", "count", "size", "fps")
    frame_opts = [c_ for c_ in all_cols if "frame" in c_.lower() and not any(b_ in c_.lower() for b_ in _bad)
                  and all(num(f[c_]).notna().mean() > 0.9 for f in frames if c_ in f.columns)]
    frame_col = frame_opts[0] if frame_opts else None

    # signals
    cfg.markdown("**Signals (Speed / Airspeed / Throttle pages)**")
    cfg.caption("Signal columns can be chosen from every column in your files, even one that only some logs have.")
    spd_col = pick(cfg, "Speed column (ground speed)", all_cols, [], optional=True, key="spd",
                   default=(ref_c if method_mode else spd_default))
    air_col = pick(cfg, "Airspeed column", all_cols,
                   ["airspeed", "air_speed", "air speed", "ias", "tas"], optional=True, key="air")
    thr_col = pick(cfg, "Throttle column", all_cols, ["throttle", "thr", "thrust", "throt"], optional=True, key="thr")
    sig_cols = {"Speed": spd_col, "Airspeed": air_col, "Throttle": thr_col}

    # ---------- series = one per (flight log, method) ----------
    METHOD_META.clear()
    TREND_MODES[:] = [] if method_mode else ["Linear", "Non-linear"]   # PX4 mode: methods replace the trend graphs
    method_list = list(method_cols) if method_mode else [""]
    meta = {}                                   # series label -> (log, method)
    for lg in logs:
        for m_ in method_list:
            meta[f"{lg} · {m_}" if method_mode else lg] = (lg, m_)
    files = list(meta)
    if method_mode:
        METHOD_META.update(meta)
    cmap = {sname: (METHOD_COLORS[mm] if method_mode else px.colors.qualitative.Plotly[i % 10])
            for i, (sname, (lg, mm)) in enumerate(meta.items())}
    ref = cfg.selectbox("Reference series for Δ comparisons (Multilog)", files, key="ref")
    cfg.markdown("**Flight validation**")
    val_pct = cfg.number_input(f"A flight is validated if at least this % of samples are within ±{TOL[0]} m/s",
                               min_value=0.0, max_value=100.0, value=90.0, step=1.0, key="val_pct")
    cfg.caption("Each flight log is judged on its own, using its best compensated method "
                "(Raw is only used if it is the only method).")

    # ---------- build combined data ----------
    parts, info_rows, sig_frames = [], [], {}
    label_to_name = {v: k for k, v in labels.items()}
    for sname, (lab, mth) in meta.items():
        name = label_to_name[lab]
        df = raw[name]
        p = pd.DataFrame({"File": sname, "Log": lab, "Method": mth}, index=df.index)
        if method_mode:
            p["Predicted"] = num(df[method_cols[mth]])
            p["Actual"] = num(df[ref_c])
            p["Error"] = p["Predicted"] - p["Actual"]
        elif pred_mode:
            p["Predicted"] = num(df[pred])
            p["Actual"] = num(df[act])
            p["Error"] = p["Predicted"] - p["Actual"]
        else:
            p["Error"] = num(df[errc])
        p["Altitude"] = num(df[alt_col]) if alt_col else np.nan
        for sig_, scol in sig_cols.items():
            p[sig_] = num(df[scol]) if (scol and scol in df.columns) else np.nan
        if reg_mode == reg_opts[0]:
            p["Region"] = to_region(df[reg_col])
        elif reg_mode == reg_opts[1]:
            p["Region"] = derive_region(p["Altitude"], t1, t2)
        else:
            p["Region"] = np.nan
        if q_mode == q_opts[0]:
            p["Quadrant"] = to_quadrant(df[q_col])
        elif q_mode == q_opts[1]:
            p["Quadrant"] = derive_quadrant(num(df[qx]), num(df[qy]), x1, x2, y1, y2)
        elif q_mode == q_opts[3]:
            lv = lvl_of(df)
            rw = np.where(lv >= lq2, 0, np.where(lv >= lq1, 1, 2))
            cl = np.where(p["Error"] < -TOL[0], 0, np.where(p["Error"] > TOL[0], 2, 1))
            qn = rw * 3 + cl + 1
            p["Quadrant"] = pd.Series(qn, index=p.index).map(lambda n_: f"Q{n_}").where(lv.notna() & p["Error"].notna())
        else:
            p["Quadrant"] = np.nan
        p["_order"] = to_order(df[time_col]) if time_col else np.arange(len(df))
        fr_ = num(df[frame_col]) if (frame_col and frame_col in df.columns) else None   # frame number for the graphs
        p["_frame"] = fr_ if (fr_ is not None and fr_.notna().mean() >= 0.9) else np.arange(1, len(df) + 1)
        p["_gid"] = df[id_col].astype(str) if id_col else "all"
        parts.append(p)

        valid = int(p["Error"].notna().sum())
        info_rows.append({
            "File": sname, "Document": name, "Rows": len(df), "Columns": df.shape[1],
            "Valid error samples": valid, "Missing / invalid": len(df) - valid,
            "Valid %": 100 * valid / len(df) if len(df) else np.nan,
            "Tracks / IDs": int(df[id_col].nunique()) if id_col else "–",
            "Start": fmt_value(p["_order"].min()) if time_col else "–",
            "End": fmt_value(p["_order"].max()) if time_col else "–",
            "Altitude min": p["Altitude"].min(), "Altitude max": p["Altitude"].max(),
            "Regions present": int(p["Region"].dropna().nunique()),
            "Quadrants present": int(p["Quadrant"].dropna().nunique()),
        })
    info = pd.DataFrame(info_rows)

    data = pd.concat(parts, ignore_index=True)
    data["File"] = pd.Categorical(data["File"], categories=files, ordered=True)
    for lg in logs:                                       # one frame per log for the ground-speed charts
        d0 = raw[label_to_name[lg]]
        xs_ = num(d0[frame_col]) if (frame_col and frame_col in d0.columns) else None   # frame number, else row number
        if xs_ is None or xs_.notna().mean() < 0.9:
            xs_ = pd.Series(np.arange(1, len(d0) + 1), index=d0.index)
        fr = pd.DataFrame({"x": xs_.values})
        if method_mode:
            fr[REF_NAME] = num(d0[ref_c]).values
            for m_, c_ in method_cols.items():
                fr[m_] = num(d0[c_]).values
        elif pred_mode:
            fr["Actual"] = num(d0[act]).values
            fr["Predicted"] = num(d0[pred]).values
        elif spd_col:
            fr["Ground speed"] = num(d0[spd_col]).values
        if fr.shape[1] > 1:
            sig_frames[lg] = fr.dropna(subset=["x"]).sort_values("x")
    data["Region"] = pd.Categorical(data["Region"].astype(object), categories=REGIONS, ordered=True)
    data["Quadrant"] = pd.Categorical(data["Quadrant"].astype(object), categories=QUADS, ordered=True)

    alt_order, alt_mids = [], {}
    if alt_col and alt_ok:
        data["Altitude bin"], alt_order, alt_mids = make_alt_bins(data["Altitude"], bin_size, custom_edges)

    if data["Error"].notna().sum() == 0:
        st.error("No numeric error values – open Settings (top right) and check the columns.")
        st.stop()

    has_alt = bool(alt_order) and data["Altitude bin"].notna().any()
    has_reg = bool(data["Region"].notna().any())
    has_q = bool(data["Quadrant"].notna().any())

    # ---------- filters card ----------
    alt_lo = alt_hi = None
    if has_alt:
        alt_lo, alt_hi = float(data["Altitude"].min()), float(data["Altitude"].max())
    with box("filters", border=False):
        r1 = st.columns([0.75, 0.85, 2.2, 0.7, 1.5, 0.85, 1.6, 1.4])
        r1[0].markdown('<div class="flt-label">Filters</div>', unsafe_allow_html=True)
        r1[1].markdown('<div class="flt-sub" style="text-align:left">Flight log</div>', unsafe_allow_html=True)
        f_log = r1[2].selectbox("Flight log", ["All flight logs"] + logs, key="f_log",
                                label_visibility="collapsed")
        r1[3].markdown('<div class="flt-sub" style="text-align:left">Region</div>', unsafe_allow_html=True)
        f_reg = r1[4].selectbox("Region", ["All regions"] + (REGIONS if has_reg else []), key="f_reg",
                                label_visibility="collapsed", disabled=not has_reg)
        r1[5].markdown('<div class="flt-sub" style="text-align:left">Quadrant</div>', unsafe_allow_html=True)
        f_q = r1[6].selectbox("Quadrant", ["All quadrants"] + (QUADS if has_q else []), key="f_q",
                              label_visibility="collapsed", disabled=not has_q)
        f_m = "All methods"
        alt_rng = None
        with r1[7]:
            with popover("More filters", icon=":material/tune:"):
                if method_mode:
                    f_m = st.selectbox("Method", ["All methods"] + method_list, key="f_m")
                if has_alt and alt_hi > alt_lo:
                    alt_rng = st.slider("Altitude range", alt_lo, alt_hi, (alt_lo, alt_hi), key="f_alt")
                elif not method_mode:
                    st.caption("No altitude column – no further filters.")

    mask = pd.Series(True, index=data.index)
    if f_reg != "All regions":
        mask &= data["Region"].astype(object) == f_reg
    if f_q != "All quadrants":
        mask &= data["Quadrant"].astype(object) == f_q
    if alt_rng and (alt_rng[0] > alt_lo or alt_rng[1] < alt_hi):
        mask &= data["Altitude"].between(alt_rng[0], alt_rng[1])
    fdata = data[mask]                                   # every log, region / quadrant / altitude filters applied
    view_files = [sn for sn, (lg_, mm_) in meta.items()
                  if (f_log == "All flight logs" or lg_ == f_log) and (f_m == "All methods" or mm_ == f_m)]
    view_logs = [lg for lg in logs if f_log == "All flight logs" or lg == f_log]
    view = fdata[fdata["File"].isin(view_files)]
    if view.empty:
        st.warning("No rows match the current filters. Widen the filters above.")
        st.stop()
    view_files = [f for f in view_files if (view["File"] == f).any()]

    # ---------- tables for ALL logs (Overview + Multilog + Export) ----------
    overall = metric_table(fdata, ["File"], abs_pct)
    alt_t = metric_table(fdata.dropna(subset=["Altitude bin"]), ["File", "Altitude bin"], abs_pct) if has_alt else pd.DataFrame()
    reg_t = metric_table(fdata.dropna(subset=["Region"]), ["File", "Region"], abs_pct) if has_reg else pd.DataFrame()
    q_t = metric_table(fdata.dropna(subset=["Quadrant"]), ["File", "Quadrant"], abs_pct) if has_q else pd.DataFrame()
    q_freq = frequency_table(fdata, "Quadrant", QUADS) if has_q else pd.DataFrame()
    q_mats = {f: transition_matrix(fdata[fdata["File"] == f], "Quadrant", QUADS) for f in files} if has_q else {}

    one = view                      # rows shown on the Flight Analytics pages
    one_files = view_files
    sel = one_files[0]              # reference log for those pages

    # ---------- speed evaluation export table: one row per flight log x method ----------
    def raw_meta(df_, names, default):
        for c_ in df_.columns:
            if _norm(c_) in names and df_[c_].notna().any():
                return df_[c_].dropna().iloc[0]
        return default

    def speed_eval_table():
        rows = []
        for sname, (lg, mth) in meta.items():
            df0 = raw[label_to_name[lg]]
            g = fdata[fdata["File"].astype(str) == sname]
            e = g["Error"].dropna().to_numpy(dtype=float)
            a = np.abs(e)
            n = e.size
            cnt = [int((a <= TOL[0]).sum()), int(((a > TOL[0]) & (a <= TOL[1])).sum()),
                   int(((a > TOL[1]) & (a <= TOL[2])).sum()), int((a > TOL[2]).sum())]
            pc = lambda c_: 100.0 * c_ / n if n else np.nan                       # noqa: E731
            q = lambda p_: float(np.percentile(a, p_)) if n else np.nan           # noqa: E731
            rows.append({
                "log": lg, "log_id": logs.index(lg) + 1,
                "altitude_source": raw_meta(df0, {"altitudesource"}, alt_col or ""),
                "frame_width": raw_meta(df0, {"framewidth"}, ""),
                "frame_height": raw_meta(df0, {"frameheight"}, ""),
                "speed_units": raw_meta(df0, {"speedunits", "units"}, "m/s"),
                "dataset": raw_meta(df0, {"dataset"}, Path(label_to_name[lg]).stem),
                "method": mth or lg,
                "total": int(len(g)), "valid": int(n),
                "maxSigned": float(e.max()) if n else np.nan, "minSigned": float(e.min()) if n else np.nan,
                "maxAE": float(a.max()) if n else np.nan, "minAE": float(a.min()) if n else np.nan,
                "mean": float(e.mean()) if n else np.nan, "mae": float(a.mean()) if n else np.nan,
                "rmse": float(np.sqrt(np.mean(e ** 2))) if n else np.nan,
                "median": float(np.median(a)) if n else np.nan,
                "std": float(e.std(ddof=1)) if n > 1 else np.nan,
                "p90": q(90), "p95": q(95), "p99": q(99),
                "within_2_count": cnt[0], "within_2_percent": pc(cnt[0]),
                "2_to_5_count": cnt[1], "2_to_5_percent": pc(cnt[1]),
                "5_to_10_count": cnt[2], "5_to_10_percent": pc(cnt[2]),
                "over_10_count": cnt[3], "over_10_percent": pc(cnt[3]),
                "cumulative_within_2_percent": pc(cnt[0]),
                "cumulative_within_5_percent": pc(cnt[0] + cnt[1]),
                "cumulative_within_10_percent": pc(cnt[0] + cnt[1] + cnt[2]),
            })
        return pd.DataFrame(rows)

    speed_eval = speed_eval_table()

    # ---------- Export report button (header) ----------
    report = {
        "0_Speed_Evaluation": speed_eval,
        "0_Overview": info,
        "1_General": overall[["File", "N"] + GENERAL],
        "2_Error_Tolerance": overall[["File", "N"] + TOL_N + TOL_P],
        "3_Altitude": alt_t, "4_Region": reg_t, "7_Quadrant": q_t, "8_Quadrant_Frequency": q_freq,
        "9_Quadrant_Transitions": transitions_long(q_mats) if q_mats else pd.DataFrame(),
        "9_Quadrant_Trans_Summary": transition_summary(q_mats) if q_mats else pd.DataFrame(),
    }
    with hb1:
        with box("export_box"):
            try:
                xl = to_excel(report)
            except ImportError:
                xl = None
            if xl is not None:
                try:
                    st.download_button("Export report", xl, file_name="flight_logs_report.xlsx",
                                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                       icon=":material/download:")
                except TypeError:
                    st.download_button("Export report", xl, file_name="flight_logs_report.xlsx",
                                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    def need(msg):
        st.info(msg)

    xt = "Frame number"

    def zoom_bar(key):
        """Reference-style zoom row above a graph:  1.0x  [+] [-] [fit] [reset].  Returns (zoom, fit_y)."""
        zk, fk = f"z_{key}", f"zfit_{key}"
        z = float(st.session_state.get(zk, 1.0))
        fit = bool(st.session_state.get(fk, True))

        def _in():
            st.session_state[zk] = min(float(st.session_state.get(zk, 1.0)) * 1.5, 40.0)

        def _out():
            st.session_state[zk] = max(float(st.session_state.get(zk, 1.0)) / 1.5, 1.0)

        def _fit():
            st.session_state[fk] = not bool(st.session_state.get(fk, True))

        def _reset():
            st.session_state[zk] = 1.0
            st.session_state[fk] = True

        cs = st.columns([3, 1, 1, 1, 1])
        cs[0].markdown(f'<div class="zl">{z:.1f}×</div>', unsafe_allow_html=True)
        for c_, ic, fn, hlp, dis, k_ in ((cs[1], ":material/zoom_in:", _in, "Zoom in", z >= 40, "in"),
                                         (cs[2], ":material/zoom_out:", _out, "Zoom out", z <= 1.0001, "out"),
                                         (cs[3], ":material/center_focus_strong:", _fit,
                                          "Fit the speed axis to the visible frames", False, "fit"),
                                         (cs[4], ":material/restart_alt:", _reset, "Reset view", False, "rst")):
            try:
                c_.button(" ", icon=ic, key=f"zb_{key}_{k_}", on_click=fn, help=hlp, disabled=dis)
            except TypeError:                                     # older Streamlit without icon=
                c_.button({"in": "+", "out": "−", "fit": "⌖", "rst": "↺"}[k_], key=f"zb_{key}_{k_}",
                          on_click=fn, help=hlp, disabled=dis)
        return z, fit

    def apply_zoom(fig, x, ys, z, fit):
        """Zoom the frame axis around the middle of the flight; optionally re-fit the y axis to what is visible."""
        if z <= 1.0001 or x is None or not len(x):
            return
        x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
        w = (x1 - x0) / z
        c = (x0 + x1) / 2
        lo, hi = c - w / 2, c + w / 2
        fig.update_xaxes(range=[lo, hi], tickvals=None, ticktext=None, nticks=5)
        if fit and ys is not None:
            m_ = (x >= lo) & (x <= hi)
            v_ = ys[m_]
            if len(v_) and np.isfinite(v_).any():
                a, b = float(np.nanmin(v_)), float(np.nanmax(v_))
                pad = (b - a) * 0.08 or 1.0
                fig.update_yaxes(range=[a - pad, b + pad], tickvals=None, ticktext=None, nticks=5)

    def ground_speed_chart(lg, xr=None, yr=None, z=1.0, fit=True):
        fr = sig_frames[lg]
        if len(fr) > 1500:
            fr = fr.iloc[::math.ceil(len(fr) / 1500)]
        fig = go.Figure()
        for i_, nm in enumerate([c_ for c_ in fr.columns if c_ != "x"]):   # reference first, methods over it
            if nm in fr:
                ref_ = nm in (REF_NAME, "Actual")
                ok_ = fr[nm].notna()                       # missing values (NaN) are not plotted
                fig.add_trace(go.Scatter(x=fr.loc[ok_, "x"], y=fr.loc[ok_, nm], mode="lines", name=nm,
                                         line=dict(color=METHOD_COLORS.get(nm, px.colors.qualitative.Plotly[i_ % 10]),
                                                   width=2.2 if ref_ else 2.6,
                                                   dash="dash" if ref_ else "solid",
                                                   shape="spline", smoothing=1.1)))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                          paper_bgcolor="white", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.22, x=0, xanchor="left", font=dict(size=12)))
        fig.update_xaxes(title_text=xt, showgrid=False, zeroline=False, nticks=3, showline=False)
        fig.update_yaxes(title_text="Ground speed (m/s)", nticks=4, showgrid=True, gridcolor="#e5e7eb",
                         griddash="dash", zeroline=False)
        try:                                    # ticks as in the reference: first / middle / last frame; min .. max speed
            x0_, x1_ = float(fr["x"].min()), float(fr["x"].max())
            xm_ = x0_ + round((x1_ - x0_) / 2, -2) if x1_ - x0_ >= 200 else x0_ + (x1_ - x0_) / 2
            fig.update_xaxes(tickvals=[x0_, xm_, x1_], ticktext=[f"{v_:g}" for v_ in (x0_, xm_, x1_)])
            ys_ = fr[[c_ for c_ in fr.columns if c_ != "x"]]
            lo_, hi_ = float(ys_.min().min()), float(ys_.max().max())
            st_ = max(round((hi_ - lo_) / 4), 1)
            tv_ = [lo_, lo_ + st_, lo_ + 2 * st_, hi_]
            fig.update_yaxes(tickvals=tv_, ticktext=[f"{v_:.1f}".rstrip("0").rstrip(".") for v_ in tv_])
        except Exception:                       # noqa: BLE001 - keep Plotly's automatic ticks
            pass
        if xr is not None:                      # shared axis scaling: same frame and speed range for every log
            fig.update_xaxes(range=list(xr))
        if yr is not None:
            fig.update_yaxes(range=list(yr))
        if z > 1.0001:
            ycols_ = [c_ for c_ in fr.columns if c_ != "x"]
            if ycols_:
                apply_zoom(fig, np.tile(fr["x"].to_numpy(float), len(ycols_)),
                           np.concatenate([fr[c_].to_numpy(float) for c_ in ycols_]), z, fit)
        dot_legend(fig)
        return fig

    def ground_speed_grid(lgs, shared=False):
        xr = yr = None
        have = [sig_frames[lg] for lg in lgs if lg in sig_frames]
        if shared and have:
            allf = pd.concat(have)
            ycols = [c_ for c_ in allf.columns if c_ != "x"]
            xr = (float(allf["x"].min()), float(allf["x"].max()))
            lo, hi = float(allf[ycols].min().min()), float(allf[ycols].max().max())
            pad = (hi - lo) * 0.05 or 1.0
            yr = (lo - pad, hi + pad)
        for r0 in range(0, len(lgs), 3):
            cs = st.columns(3)
            for c_, lg in zip(cs, lgs[r0:r0 + 3]):
                with c_:
                    n_ = logs.index(lg) + 1
                    st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_:02d}</span>'
                                f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)
                    z_, fit_ = zoom_bar(f"gs_{lg}_{int(shared)}")
                    st.plotly_chart(ground_speed_chart(lg, xr, yr, z_, fit_), key=f"gs_{lg}_{int(shared)}")
        if lgs and any(lg in sig_frames for lg in lgs):
            gs_all = pd.concat([sig_frames[lg].assign(Log=lg) for lg in lgs if lg in sig_frames])
            dl_button(gs_all.rename(columns={"x": xt}), name="ground_speed_over_flight")

    def tolerance_dist_chart(lg, band_view="All bands", ymax=100, tbl=None, gcol=None, gval=None):
        """Share of samples in each error band (not cumulative); methods side by side."""
        bands = [f"≤ {TOL[0]} m/s", f"{TOL[0]}–{TOL[1]} m/s", f"{TOL[1]}–{TOL[2]} m/s", f"> {TOL[2]} m/s"]
        fig = go.Figure()
        for sname, (lg_, mth) in meta.items():
            if lg_ != lg:
                continue
            tb_ = overall if tbl is None else tbl
            r_ = tb_[tb_["File"].astype(str) == sname]
            if gcol is not None:
                r_ = r_[r_[gcol].astype(str) == gval]
            if r_.empty:
                continue
            r_ = r_.iloc[0]
            c0, c1, c2, c3 = (r_[k_] for k_ in TOL_P)
            vals = [c0, c1 - c0, c2 - c1, c3]
            if band_view == "Cumulative":
                bands = [f"≤ {TOL[0]} m/s", f"≤ {TOL[1]} m/s", f"≤ {TOL[2]} m/s", "All samples"]
                vals = [c0, c1, c2, 100.0]
            if band_view == f"≤ {TOL[0]} m/s":
                bands, vals = bands[:1], vals[:1]
            fig.add_trace(go.Bar(x=bands, y=vals, name=mth or lg_,
                                 marker=dict(color=METHOD_COLORS.get(mth) or cmap.get(sname)),
                                 hovertemplate="%{x}: %{y:.1f}%<extra>" + (mth or lg_) + "</extra>"))
        try:
            fig.update_traces(marker_cornerradius=4)
        except Exception:  # noqa: BLE001 - older Plotly: square bars
            pass
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                          paper_bgcolor="white", barmode="group", bargap=0.25, bargroupgap=0.06,
                          legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center", font=dict(size=12)))
        fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
        fig.update_yaxes(range=[0, ymax], tickvals=[0, 25, 50] if ymax <= 50 else [0, 25, 50, 75, 100],
                         ticksuffix="%",
                         showgrid=True, gridcolor="#e5e7eb", griddash="dash", zeroline=False)
        dot_legend(fig)
        return fig

    def tolerance_dist_grid(lgs, band_view="All bands", ymax=100, key="tolD", tbl=None, gcol=None, gval=None):
        for r0 in range(0, len(lgs), 3):
            cs = st.columns(3)
            for c_, lg in zip(cs, lgs[r0:r0 + 3]):
                with c_:
                    n_ = logs.index(lg) + 1
                    st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_:02d}</span>'
                                f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)
                    st.plotly_chart(tolerance_dist_chart(lg, band_view, ymax, tbl, gcol, gval), key=f"{key}_{lg}")
        src_ = overall if tbl is None else tbl
        if gcol is not None:
            src_ = src_[src_[gcol].astype(str) == gval]
        dl_button(src_[["File"] + ([gcol] if gcol else []) + ["N"] + TOL_N + TOL_P],
                  name=f"error_tolerance_distribution{'_' + gval if gval else ''}")

    def log_head(lg):
        n_ = logs.index(lg) + 1
        st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_:02d}</span>'
                    f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)

    def log_series(lg):
        return [f for f in one_files if meta[f][0] == lg]

    def card_grid(draw, lgs=None):
        lgs = view_logs if lgs is None else lgs
        for r0 in range(0, len(lgs), 3):
            for c_, lg in zip(st.columns(3), lgs[r0:r0 + 3]):
                with c_:
                    log_head(lg)
                    draw(lg)

    def style_card(fig, ymax=None, pct=False):
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                          paper_bgcolor="white", barmode="group", bargap=0.2, bargroupgap=0.05,
                          legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center", font=dict(size=12)))
        try:
            fig.update_traces(marker_cornerradius=4)
        except Exception:  # noqa: BLE001 - older Plotly: square bars
            pass
        fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
        fig.update_yaxes(range=[0, ymax] if ymax else None, showgrid=True, gridcolor="#e5e7eb",
                         griddash="dash", zeroline=False, ticksuffix="%" if pct else "")
        if ymax and ymax > 0:                   # reference look: 0, step, 2 x step and the top value
            mag = 10 ** math.floor(math.log10(ymax))
            top = math.ceil(ymax / (mag / 2)) * (mag / 2)
            stp = float(f"{top / 4:.1g}")
            tv = [0, stp, 2 * stp, top]
            fig.update_yaxes(range=[0, top], tickvals=tv, ticktext=[f"{v:g}" for v in tv])
        dot_legend(fig)

    def group_pack(gcol, order):
        """Metrics per flight-log series and group (region / quadrant ...), plus share of samples."""
        d_ = one.dropna(subset=[gcol])
        t_ = metric_table(d_, ["File", gcol], abs_pct)
        t_[gcol] = t_[gcol].astype(str)
        t_["Method"] = t_["File"].astype(str).map(lambda f_: meta[f_][1] or meta[f_][0])
        t_["Share of samples (%)"] = 100.0 * t_["N"] / t_.groupby("File")["N"].transform("sum")
        return t_

    def bar_cards(t_, gcol, order, ycol, key, pct=False):
        qs = [o for o in order if o in set(t_[gcol].astype(str))]
        v_ = t_[ycol].astype(float)
        ymax = float(v_.max()) * 1.1 if v_.notna().any() and v_.max() > 0 else 1.0

        def draw(lg):
            fig = go.Figure()
            for sname in (log_series(lg)[:1] if ycol in ("N", "Share of samples (%)") else log_series(lg)):
                mth = meta[sname][1] if ycol not in ("N", "Share of samples (%)") else ""
                r_ = t_[t_["File"].astype(str) == sname].set_index(gcol).reindex(qs)
                fig.add_trace(go.Bar(x=qs, y=r_[ycol], name=mth or lg,
                                     marker=dict(color=METHOD_COLORS.get(mth) or ("#007f6d" if ycol in ("N", "Share of samples (%)") else cmap.get(sname))),
                                     hovertemplate="%{x}: %{y:.2f}<extra>" + (mth or lg) + "</extra>"))
            style_card(fig, ymax, pct)
            if ycol in ("N", "Share of samples (%)"):
                fig.update_layout(bargap=0.12)
            st.plotly_chart(fig, key=f"{key}_{lg}")
        card_grid(draw)
        dl_button(t_[["File", "Method", gcol, "N"] + GENERAL + TOL_P + TOL_N + ["Share of samples (%)"]])

    def sec_vs_error(t_, gcol, order, key, title, metric=None, xunit=""):
        _SEC[0] = title
        h1, h2 = st.columns([4, 1])
        if metric is None:
            metric = h2.selectbox("Metric", PLOT_METRICS, index=PLOT_METRICS.index("MAE"), key=f"{key}_vsm",
                                  label_visibility="collapsed")
        unit = "m/s" if metric in GENERAL else ("%" if metric in TOL_P else "samples")
        h1.markdown(f"### {title}")
        h1.caption("Shared bins · " + (f"{xunit} · " if xunit else "") + unit
                   + ("" if metric in ("MAE", "RMSE") else f" · {metric}"))
        bar_cards(t_, gcol, order, metric, key, pct=metric in TOL_P)

    def sec_dist(t_, gcol, order, key, title="Sample distribution"):
        _SEC[0] = title
        st.markdown(f"### {title}")
        st.caption("All located observations · shared sample axis")
        bar_cards(t_, gcol, order, "N", key)

    def sec_freq(t_, gcol, order, key, title):
        _SEC[0] = title
        st.markdown(f"### {title}")
        st.caption("Share of the log's samples (%)" if gcol != "Quadrant"
                   else "All observations with valid screen coordinates")
        bar_cards(t_, gcol, order, "Share of samples (%)", key, pct=True)

    def sec_table(t_, gcol, order, title, cols, unit=""):
        """Report-style table: one row per bin (and method), one column group per metric, one sub-column per log."""
        _SEC[0] = title
        lgs = [lg for lg in view_logs if log_series(lg)]
        tt = t_.assign(_f=t_["File"].astype(str)).set_index(["_f", gcol])
        present = set(t_[gcol].astype(str))
        ms = list(dict.fromkeys(meta[f][1] for f in one_files))
        sk = {(meta[f][0], meta[f][1]): f for f in one_files}
        plain = ("N", "Share of samples (%)")
        with_m = any(c not in plain for c in cols)
        names = {"N": "Samples", "Share of samples (%)": "Percentage"}
        groups = []
        for c in cols:
            if c == "N":
                groups.append({"name": "Samples", "fmt": ",.0f", "flag": 30 if with_m else None})
            elif c == "Share of samples (%)":
                groups.append({"name": "Percentage", "fmt": lambda v: f"{v:.2f}%"})
            else:
                groups.append({"name": names.get(c, c), "fmt": ",.0f" if c in TOL_N else ".2f",
                               "color": c in MAGNITUDE})
        rows_ = []
        for b_ in [o_ for o_ in order if o_ in present]:
            for m_ in (ms if with_m else ms[:1]):
                vals = {}
                for c, g in zip(cols, groups):
                    vals[g["name"]] = {}
                    for lg in lgs:
                        f_ = sk.get((lg, m_))
                        try:
                            vals[g["name"]][lg] = float(tt.loc[(f_, b_), c])
                        except Exception:            # noqa: BLE001
                            vals[g["name"]][lg] = None
                bl_ = f"{_disp(b_)} {unit}".strip() if with_m else _disp(b_)
                lab = f"{bl_} · {m_}" if (with_m and m_) else bl_
                rows_.append({"label": lab, "color": METHOD_COLORS.get(m_) if (with_m and m_) else None,
                              "vals": vals})
        wide_table(title, "Bins with fewer than 30 valid samples are flagged" if with_m else "",
                   rows_, lgs, groups, title, first_col="Speed method / bin")

    def transition_cards_page(states, what, key, big_title):
        """Matrix cards (one per log), transition summary and most frequent transitions."""
        ms = list(dict.fromkeys(meta[f][1] for f in one_files))
        h1, h2 = st.columns([4, 1])
        h1.markdown(f"### {big_title}")
        h1.caption("Rows: from · columns: to · shared count colour scale · cells show count and percentage")
        m_sel = ms[-1]
        if len(ms) > 1:
            m_sel = h2.selectbox("Method", ms, index=len(ms) - 1, key=f"{key}_msel", label_visibility="collapsed")
        gcol = "Region" if what == "region" else "Quadrant"
        lgs, mats = [], {}
        for lg in view_logs:
            f_ = next((f for f in log_series(lg) if meta[f][1] == m_sel), None)
            if f_ is None:
                continue
            mats[lg] = transition_matrix(one[one["File"] == f_], gcol, states)
            lgs.append(lg)
        if not lgs or sum(int(m.values.sum()) for m in mats.values()) == 0:
            st.warning("No transitions found. Check the time / ID columns in Settings (top right).")
            return
        zmax = max(int(m.values.max()) for m in mats.values())
        for r0 in range(0, len(lgs), 3):
            for c_, lg in zip(st.columns(3), lgs[r0:r0 + 3]):
                with c_:
                    st.markdown(matrix_card_html(lg, logs.index(lg) + 1, mats[lg], states, zmax),
                                unsafe_allow_html=True)
        dl_button(transitions_long({lg: mats[lg] for lg in lgs}), name=f"{what}_transition_matrix")

        # summary
        _SEC[0] = f"{what} transition summary"
        tot = {lg: float(mats[lg].values.sum()) for lg in lgs}
        unc = {lg: float(np.trace(mats[lg].values)) for lg in lgs}
        wide_table("Transition summary", "", [
            {"label": "Total transitions", "vals": {"Value": tot}, "fmt": {"Value": ",.0f"}},
            {"label": "Unchanged", "vals": {"Value": unc}, "fmt": {"Value": ",.0f"}},
            {"label": "Unchanged rate (%)", "vals": {"Value": {lg: 100 * unc[lg] / tot[lg] if tot[lg] else None
                                                              for lg in lgs}}, "fmt": {"Value": ".2f"}},
        ], lgs, [{"name": "Value", "fmt": ".2f"}], f"{what}_transition_summary")

        # most frequent
        _SEC[0] = f"{what} most frequent transitions"
        top = {}
        for lg in lgs:
            st_ = mats[lg].stack().sort_values(ascending=False)
            top[lg] = [(f"{_disp(i[0])} → {_disp(i[1])}", float(v), 100 * float(v) / tot[lg] if tot[lg] else None)
                       for i, v in st_.head(5).items()]
        rows_ = []
        for k in range(5):
            rows_.append({"label": f"Rank {k + 1}", "vals": {
                "Transition": {lg: top[lg][k][0] if k < len(top[lg]) else None for lg in lgs},
                "Count": {lg: top[lg][k][1] if k < len(top[lg]) else None for lg in lgs},
                "Percentage": {lg: top[lg][k][2] if k < len(top[lg]) else None for lg in lgs}}})
        wide_table("Most frequent transitions", "", rows_, lgs, [
            {"name": "Transition", "fmt": lambda v: str(v)},
            {"name": "Count", "fmt": ",.0f"}, {"name": "Percentage", "fmt": lambda v: f"{v:.2f}%"}],
            f"{what}_most_frequent")

    def sec_occupancy(key):
        methods = list(dict.fromkeys(meta[f][1] for f in one_files))
        h1, h2 = st.columns([4, 1])
        h1.markdown("### Frame quadrant occupancy")
        h1.caption("1280 × 720 frame")
        mth_sel = h2.selectbox("Method", methods, index=len(methods) - 1, key=f"{key}_method",
                               label_visibility="collapsed")

        def draw(lg):
            fs = [f for f in log_series(lg) if meta[f][1] == mth_sel]
            g = one[one["File"] == fs[0]].dropna(subset=["Quadrant"]) if fs else None
            if g is None or g.empty:
                st.info("No data.")
                return
            g = g.assign(_q=g["Quadrant"].astype(str))
            n_all = len(g)
            tiles = []
            for q in QUADS:                                   # Q1..Q9 laid out as a 3 × 3 grid
                gq = g[g["_q"] == q]
                mae_ = gq["Error"].abs().mean() if len(gq) else float("nan")
                sub_ = (f"{100 * len(gq) / n_all:.1f}% · MAE {mae_:.2f} m/s" if len(gq)
                        else "0.0% · no samples")
                tiles.append(f'<div class="qtile"><div class="qn">{q}</div><div class="qv">{len(gq):,}</div>'
                             f'<div class="qs">{sub_}</div></div>')
            st.markdown('<div class="qgrid">' + "".join(tiles) + "</div>", unsafe_allow_html=True)
        card_grid(draw)
        occ = one[one["Method"] == mth_sel].dropna(subset=["Quadrant"]) if method_mode else \
            one.dropna(subset=["Quadrant"])
        dl_button(occ[["Log", "Method", "_frame", "Quadrant"]].rename(columns={"_frame": "Frame"}),
                  name="frame_quadrant_occupancy")

    def signal_picker(label, state_key, current):
        """Choose / change the column for a signal right on its page."""
        with st.expander(f"{label} column: {current or 'not found'}  –  click to choose another",
                         expanded=not current):
            if not current:
                st.warning(f"No {label.lower()} column was detected in your files. Pick it below.")
            idx_ = all_cols.index(current) if current in all_cols else 0
            st.selectbox(f"Column to use as {label.lower()}", all_cols, index=idx_, key=f"{state_key}_page_pick")
            miss_ = [labels[n_] for n_, d_ in raw.items() if current and current not in d_.columns]
            if miss_:
                st.warning(f"'{current}' is missing in: {', '.join(miss_)}. Those logs are left out of this page.")
            st.button("Use this column", key=f"{state_key}_page_btn",
                      on_click=lambda: st.session_state.__setitem__(state_key, st.session_state[f"{state_key}_page_pick"]))

    def glossary():
        with st.expander("ℹ️  How to read these graphs (plain-language guide)"):
            st.markdown(
                "- **Error** = estimated ground speed − PX4 reference speed, in m/s. **Lower is better**; 0 is perfect.\n"
                "- **Absolute error** ignores the sign (too high or too low both count as error).\n"
                "- **MAE** is the average error. **RMSE** is similar but punishes big misses more.\n"
                "- **P90 / P95 / P99**: 90% / 95% / 99% of samples have less error than this value.\n"
                f"- **Within ±{TOL[0]} m/s (%)**: share of samples that are close enough to the reference.\n"
                "- **Raw / Linear / Non-linear**: the raw calculated speed, and the same speed after linear or "
                "non-linear compensation. A good compensation has a lower error than Raw.\n"
                "- Each flight log is shown on its own. A *range* is a slice of altitude, throttle or airspeed.\n"
                "- Every table has a **Download CSV** button; use the camera icon on a chart to save it as a picture.")

    def header(title):
        st.caption("Flight log(s): **" + ", ".join(one_files) + "**")

    # ======================================================================= #
    # PAGES
    # ======================================================================= #
    def page_overview():
        # 0. four summary cards
        tot_rows = sum(len(d_) for d_ in raw.values())
        ovk = overall.assign(_log=overall["File"].astype(str).map(lambda x_: meta[x_][0]))
        tot_valid = int(ovk.groupby("_log")["N"].max().sum())
        if method_mode:
            ab = fdata.assign(_a=fdata["Error"].abs()).dropna(subset=["_a"])
            mae_m = ab.groupby("Method", observed=True)["_a"].mean()
            best_m, best_v = mae_m.idxmin(), float(mae_m.min())
            rawv = mae_m.get("Raw calculated")
            best_sub = (f"{100 * (rawv - best_v) / rawv:.1f}% lower than raw calculated"
                        if best_m != "Raw calculated" and rawv and rawv > 0 else f"Lowest overall · {best_m}")
            bm = ab[ab["Method"] == best_m]["_a"]
            w_cnt = int((bm <= TOL[0]).sum())
            w_pct = 100.0 * w_cnt / len(bm) if len(bm) else float("nan")
            w_sub = f"{best_m.replace(' compensated', '').replace(' calculated', '')} · {w_cnt:,} samples"
        else:
            b_ = overall.loc[overall["MAE"].idxmin()]
            best_v, best_sub = float(b_["MAE"]), f"Lowest in {b_['File']}"
            w_cnt = int(overall[TOL_N[0]].sum())
            w_pct = 100.0 * w_cnt / max(int(overall["N"].sum()), 1)
            w_sub = f"{w_cnt:,} samples across all logs"
        st.markdown('<div class="kpis">' + "".join([
            kpi_card("Flight logs", f"{len(logs):02d}", "", f"{len(logs)} uploaded · analyzed independently", "logs"),
            kpi_card("Valid samples", f"{tot_valid:,}", "", f"{tot_valid:,} total · shared reference observations", "pulse"),
            kpi_card("Best mean absolute error", f"{best_v:.2f}", "m/s", best_sub, "target", good=True),
            kpi_card(f"Within ±{TOL[0]} m/s", f"{w_pct:.1f}", "%", w_sub, "check", good=True),
        ]) + "</div>", unsafe_allow_html=True)

        # 1. ground speed over the flight, one chart per flight log
        gh1, gh2 = st.columns([3, 2])
        gh1.markdown("#### Ground speed over flight")
        gh1.caption("m/s · per-log frame and speed axes")
        scale = gh2.radio("Axis scaling", ["Independent Axis Scaling", "Shared Axis Scaling"],
                          horizontal=True, label_visibility="collapsed", key="gs_scale")
        if sig_frames:
            # ground speed (y) against frame number (x), one graph per log
            ground_speed_grid(view_logs, shared=scale == "Shared Axis Scaling")
        else:
            need("No ground speed column was found. Choose it in Settings (top right): the PX4 reference "
                 "and compensated columns, or the 'Speed column'.")

        # 1b. ground speed vs frame number with the columns chosen here (always available)
        st.markdown("##### Ground speed vs frame number")
        st.caption("Pick the frame-number column and the ground-speed column(s); one graph per flight log.")
        fcol = [c_ for c_ in [frame_col] if c_ in all_cols]
        gdef = [c_ for c_ in (list(method_cols.values()) if method_mode else []) + [ref_c if method_mode else None,
                spd_col] if c_ and c_ in all_cols]
        gdef = list(dict.fromkeys(gdef))
        g1, g2 = st.columns(2)
        fsel = g1.selectbox("Frame number column", ["Row number"] + all_cols,
                            index=(all_cols.index(fcol[0]) + 1) if fcol else 0, key="gvf_frame")
        gsel = g2.multiselect("Ground speed column(s)", all_cols, default=gdef, key="gvf_speed")
        if not gsel:
            need("Choose at least one ground speed column.")
        else:
            for r0 in range(0, len(view_logs), 3):
                for c_, lg in zip(st.columns(3), view_logs[r0:r0 + 3]):
                    d0 = raw[label_to_name[lg]]
                    xs_ = num(d0[fsel]) if fsel != "Row number" and fsel in d0 else None
                    if xs_ is None or xs_.notna().mean() < 0.9:
                        xs_ = pd.Series(np.arange(1, len(d0) + 1), index=d0.index)
                    fig = go.Figure()
                    for i_, g_ in enumerate(gsel):
                        if g_ not in d0:
                            continue
                        y_ = num(d0[g_])
                        ok_ = y_.notna() & xs_.notna()
                        o_ = np.argsort(xs_[ok_].values)
                        fig.add_trace(go.Scatter(x=xs_[ok_].values[o_], y=y_[ok_].values[o_], mode="lines",
                                                 name=g_, line=dict(width=2.2, color=px.colors.qualitative.Plotly[i_ % 10])))
                    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                                      paper_bgcolor="white", hovermode="x unified",
                                      legend=dict(orientation="h", y=-0.3, x=0, xanchor="left"))
                    fig.update_xaxes(title_text="Frame number", showgrid=False)
                    fig.update_yaxes(title_text="Ground speed (m/s)", gridcolor="#e5e7eb", griddash="dash")
                    with c_:
                        st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {logs.index(lg) + 1:02d}</span>'
                                    f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)
                        st.plotly_chart(fig, key=f"gvf_{lg}")

        # 2. error tolerance distribution, one graph per flight log
        st.markdown("#### Error tolerance distribution")
        tolerance_dist_grid(view_logs)      # graphs only, one card per flight log

        # 3. speed evaluation summary (wide report table)
        speed_summary_table()

        # 4. flight logs (with manage logs) | compensation performance
        info_by = info.assign(_log=info["File"].astype(str).map(lambda x_: meta[x_][0])) \
                      .drop_duplicates("_log").set_index("_log")
        verdicts = []
        for lg in view_logs:
            cand = []
            for sname, (lg_, mth) in meta.items():
                if lg_ != lg:
                    continue
                r_ = overall[overall["File"].astype(str) == sname]
                if r_.empty or int(r_.iloc[0]["N"]) == 0:
                    continue
                r_ = r_.iloc[0]
                cand.append({"m": mth or lg, "w": float(r_[TOL_P[0]]), "mae": float(r_["MAE"]),
                             "n": int(r_["N"])})
            pool = [c_ for c_ in cand if c_["m"] != "Raw calculated"] or cand
            best_ = max(pool, key=lambda c_: c_["w"]) if pool else None
            verdicts.append((lg, best_, cand))

        left, right = st.columns(2)
        with left:
            hh1, hh2 = st.columns([2, 1])
            hh1.markdown("#### Flight logs")
            with hh2:
                with popover("Manage logs", icon=":material/folder_managed:"):
                    def _sync_included():
                        st.session_state["_included"] = list(st.session_state["inc_w"])
                    st.multiselect("Logs included in the analysis", all_names,
                                   default=[k for k in st.session_state["_included"] if k in all_names] or all_names,
                                   key="inc_w", on_change=_sync_included,
                                   help="Remove a log to leave it out of every page. Add it back here any time.")
                    def _save_extra():
                        cur = st.session_state.get("_extra_files", [])
                        have_ = {f_.name for f_ in cur}
                        for f_ in st.session_state.get("manage_add") or []:
                            if f_.name not in have_:
                                cur.append(f_)
                        st.session_state["_extra_files"] = cur
                    st.file_uploader("Add flight logs (CSV / Excel)", type=["csv", "txt", "xlsx", "xls"],
                                     accept_multiple_files=True, key="manage_add", on_change=_save_extra,
                                     help="New files are added to the analysis straight away.")
                    st.caption("Rename a log in Settings (top right) → Rename files.")
            st.caption(f"Each flight log is evaluated on its own. Validated = at least {val_pct:g}% of samples "
                       f"within ±{TOL[0]} m/s of the PX4 reference for its best compensated method.")
            for lg, best_, cand in verdicts:
                n_ = logs.index(lg) + 1
                if best_ is None:
                    pill, meta_html = '<span class="vpill na">NO DATA</span>', "No valid samples."
                else:
                    ok_ = best_["w"] >= val_pct
                    pill = ('<span class="vpill ok">✔ VALIDATED</span>' if ok_
                            else '<span class="vpill bad">✖ NOT VALIDATED</span>')
                    meta_html = (f'Best method: <b>{best_["m"]}</b><br>'
                                 f'Within ±{TOL[0]} m/s: <b>{best_["w"]:.1f}%</b> (needs {val_pct:g}%)<br>'
                                 f'MAE: <b>{best_["mae"]:.2f} m/s</b> · Samples: <b>{best_["n"]:,}</b>')
                st.markdown(f'<div class="vcard"><div class="log-head">{_DOC_ICON}'
                            f'<span class="log-badge">LOG {n_:02d}</span><span class="log-name">{lg}</span></div>'
                            f'<div style="margin-top:.5rem">{pill}</div>'
                            f'<div class="vmeta">{meta_html}</div></div>', unsafe_allow_html=True)
            rows_ = []
            for lg, best_, cand in verdicts:
                row = {"Flight log": lg,
                       "Document": info_by.loc[lg, "Document"] if lg in info_by.index else "–",
                       "Rows": int(info_by.loc[lg, "Rows"]) if lg in info_by.index else 0}
                for c_ in cand:
                    row[f"{c_['m']} within ±{TOL[0]} (%)"] = c_["w"]
                row["Best method"] = best_["m"] if best_ else "–"
                row["Status"] = ("No data" if best_ is None else
                                 "Validated" if best_["w"] >= val_pct else "Not validated")
                rows_.append(row)
            show_plain(pd.DataFrame(rows_), 1)

        with right:
            st.markdown("#### Compensation performance")
            st.caption("How much the Linear and Non-linear compensation improve on the Raw calculated speed "
                       "(positive = lower error than Raw).")
            perf = []
            for lg in view_logs:
                by_m = {meta[f][1]: overall[overall["File"].astype(str) == f] for f in meta
                        if meta[f][0] == lg}
                rw = by_m.get("Raw calculated")
                if rw is None or rw.empty:
                    continue
                rw = rw.iloc[0]
                for m_ in ("Linear compensated", "Non-linear compensated"):
                    r_ = by_m.get(m_)
                    if r_ is None or r_.empty:
                        continue
                    r_ = r_.iloc[0]
                    perf.append({
                        "Flight log": lg, "Method": m_,
                        "Raw MAE (m/s)": float(rw["MAE"]), "MAE (m/s)": float(r_["MAE"]),
                        "MAE improvement (%)": 100.0 * (rw["MAE"] - r_["MAE"]) / rw["MAE"] if rw["MAE"] else np.nan,
                        "RMSE improvement (%)": 100.0 * (rw["RMSE"] - r_["RMSE"]) / rw["RMSE"] if rw["RMSE"] else np.nan,
                        f"Within ±{TOL[0]} gain (pts)": float(r_[TOL_P[0]] - rw[TOL_P[0]]),
                    })
            if not perf:
                need("Compensation performance needs the Raw calculated column plus a Linear or Non-linear "
                     "compensated column (Settings, top right).")
            else:
                pf = pd.DataFrame(perf)
                fig = px.bar(pf, x="Flight log", y="MAE improvement (%)", color="Method", barmode="group",
                             text_auto=".1f", color_discrete_map=METHOD_COLORS)
                fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                                  paper_bgcolor="white", legend_title_text="", xaxis_title="",
                                  legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
                fig.update_yaxes(showgrid=True, gridcolor="#e5e7eb", griddash="dash", zeroline=True,
                                 zerolinecolor="#9ca3af", ticksuffix="%")
                st.plotly_chart(fig, key="ov_comp_perf")
                show_plain(pf, 2)

    # ---- Speed / Airspeed / Throttle: error metrics by signal bin ----
    def signal_page(title, sig):
        header(title)
        scol = sig_cols[sig]
        if not scol:
            need(f"No {sig.lower()} column was found. Open '⚙ Data & column settings' in the sidebar "
                 f"and choose the {sig.lower()} column.")
            return
        vals = one[sig].dropna()
        if vals.empty:
            need(f"The column '{scol}' has no numeric values in this log.")
            return
        k = SIGNAL_NAMES[sig]
        st.caption(f"{sig} column: **{scol}**")

        # signal over the log
        d = one.dropna(subset=[sig, "_frame"]).sort_values("_frame")
        fig = px.line(d, x="_frame", y=sig, color="File", color_discrete_map=cmap,
                      title=f"{sig} over the log")
        fig.update_layout(xaxis_title="Time / row order", height=380)
        rows_ = []
        for f_ in one_files:
            v_ = one.loc[one["File"] == f_, sig].dropna()
            if v_.empty:
                continue
            rows_.append({"File": f_, "N": int(v_.size), "Min": v_.min(), "Max": v_.max(),
                          "Mean": v_.mean(), "Median": v_.median(), "Std": v_.std(),
                          "P90": v_.quantile(.9), "P95": v_.quantile(.95), "P99": v_.quantile(.99)})
        stats = pd.DataFrame(rows_)
        pair(fig, stats, f"{k}_line", precision=3)

        # error metrics by signal bin (same analysis as altitude)
        st.subheader(f"Error metrics by {sig.lower()} bin")
        span = float(vals.max() - vals.min())
        size = st.number_input(f"{sig} bin size", min_value=1e-9, value=nice(span / 10) if span > 0 else 1.0,
                               format="%g", key=f"{k}_bin")
        d = one.copy()
        cat, order, mids = make_alt_bins(d[sig], size, "")
        bcol = f"{sig} bin"
        d[bcol] = cat
        t = metric_table(d.dropna(subset=[bcol]), ["File", bcol], abs_pct)
        grouped_section(t, bcol, order, one_files, cmap, sel, k, trend, degree,
                        mids=mids, raw=d, sig=sig)

    def speed_wide(title, sub, spec, name):
        """Wide report table: rows = methods, one column group per measure, one sub-column per flight log."""
        lgs = [lg for lg in view_logs if log_series(lg)]
        ms = list(dict.fromkeys(meta[f][1] for f in one_files))
        sk = {(meta[f][0], meta[f][1]): f for f in one_files}
        ov = overall.assign(_f=overall["File"].astype(str)).set_index("_f")
        groups = [{"name": g, "fmt": fmt, "color": col} for g, key_, fmt, col in spec]
        rows = []
        for m_ in ms:
            vals = {}
            for g, key_, fmt, col in spec:
                vals[g] = {}
                for lg in lgs:
                    f_ = sk.get((lg, m_))
                    try:
                        vals[g][lg] = 100.0 if key_ == "ALL" else float(ov.loc[f_, key_])
                    except Exception:                            # noqa: BLE001
                        vals[g][lg] = None
            rows.append({"label": m_ or "All samples", "color": METHOD_COLORS.get(m_), "vals": vals})
        wide_table(title, sub, rows, lgs, groups, name, first_col="Speed method / bin")

    def speed_summary_table():
        spec = [("Samples", "N", ",.0f", False)] + [(m_, m_, ".2f", True) for m_ in MAGNITUDE] \
               + [("Min", "Min", ".2f", False), ("Max", "Max", ".2f", False)]
        speed_wide("Speed evaluation summary", "Common valid observations · all speed units in m/s", spec,
                   "speed_evaluation_summary")

    def tolerance_bands_table():
        pc = lambda v: f"{v:.2f}%"                                  # noqa: E731
        spec = [(f"≤ {TOL[0]} m/s", TOL_P[0], pc, False), (f"≤ {TOL[1]} m/s", TOL_P[1], pc, False),
                (f"≤ {TOL[2]} m/s", TOL_P[2], pc, False), ("All samples", "ALL", pc, False)]
        speed_wide("Absolute-error tolerance bands", "", spec, "absolute_error_tolerance_bands")

    def signed_error_block():
        # signed error (method − reference) against frame number, one graph per flight log
        h1, h2 = st.columns([3, 2])
        h1.subheader("Signed error over flight")
        scale = h2.radio("Axis scaling", ["Independent axis scaling", "Shared axis scaling"],
                         horizontal=True, key="spd_scale", label_visibility="collapsed")
        shared = scale.startswith("Shared")
        e_all = one["Error"].dropna()
        lim = float(e_all.abs().max()) * 1.05 if len(e_all) else 1.0
        for r0 in range(0, len(view_logs), 3):
            for c_, lg in zip(st.columns(3), view_logs[r0:r0 + 3]):
                with c_:
                    n_ = logs.index(lg) + 1
                    st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_:02d}</span>'
                                f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)
                    z_, fit_ = zoom_bar(f"se_{lg}")
                    fig = go.Figure()
                    xs_all, ys_all = [], []
                    for sname, (lg_, mth) in meta.items():
                        if lg_ != lg or sname not in one_files:
                            continue
                        g = one[one["File"] == sname].dropna(subset=["Error", "_frame"]).sort_values("_frame")
                        if len(g) > 1500:
                            g = g.iloc[::math.ceil(len(g) / 1500)]
                        fig.add_trace(go.Scatter(x=g["_frame"], y=g["Error"], mode="lines", name=mth or lg,
                                                 line=dict(color=METHOD_COLORS.get(mth), width=1.8,
                                                           shape="spline", smoothing=1.0)))
                        xs_all.append(g["_frame"].to_numpy(float))
                        ys_all.append(g["Error"].to_numpy(float))
                    fig.add_hline(y=0, line=dict(color="#9ca3af", width=1, dash="dash"))
                    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                                      paper_bgcolor="white", hovermode="x unified",
                                      legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"))
                    fig.update_xaxes(title_text=xt, showgrid=False, zeroline=False)
                    fig.update_yaxes(title_text="Signed error (m/s)", showgrid=True, gridcolor="#e5e7eb",
                                     griddash="dash", zeroline=False, range=[-lim, lim] if shared else None)
                    if z_ > 1.0001 and xs_all:
                        xa_ = np.concatenate(xs_all)
                        ya_ = np.concatenate(ys_all)
                        apply_zoom(fig, xa_, ya_, z_, fit_)
                    elif xs_all:                              # reference ticks: first / middle / last frame
                        xa_ = np.concatenate(xs_all)
                        x0_, x1_ = float(xa_.min()), float(xa_.max())
                        xm_ = x0_ + round((x1_ - x0_) / 2, -2) if x1_ - x0_ >= 200 else x0_ + (x1_ - x0_) / 2
                        fig.update_xaxes(tickvals=[x0_, xm_, x1_], ticktext=[f"{v_:g}" for v_ in (x0_, xm_, x1_)])
                    dot_legend(fig)
                    st.plotly_chart(fig, key=f"spd_err_{lg}")
        dl_button(one[one["File"].isin(one_files)][["Log", "Method", "_frame", "Error"]]
                  .rename(columns={"_frame": "Frame", "Error": "Signed error"}), name="signed_error_over_flight")

    def page_speed():
        if not method_mode:
            signed_error_block()
            signal_page("🚀 Speed Analysis", "Speed")
            return
        header("🚀 Speed Evaluation")

        signed_error_block()

        # 2. error tolerance distribution; band view + y-range buttons on the right
        h1, h2, h3 = st.columns([2, 2, 2])
        h1.subheader("Error tolerance distribution")
        band_view = h2.radio("Bands", [f"≤ {TOL[0]} m/s", "All bands"], index=1, horizontal=True,
                             key="spd_bands", label_visibility="collapsed")
        yr = h3.radio("Y axis", ["0 – 100%", "0 – 50%"], horizontal=True, key="spd_yr",
                      label_visibility="collapsed")
        if yr.endswith("50%"):
            st.caption("0 – 50% view: bars above 50% are cut off at the top of the chart.")
        tolerance_dist_grid(view_logs, band_view, 50 if yr.endswith("50%") else 100, key="spdD")

        # speed evaluation summary, then absolute-error tolerance bands (wide report tables)
        speed_summary_table()
        tolerance_bands_table()
        ov_ = metric_table(one, ["File"], abs_pct)

        # existing graphs (kept)
        st.markdown("---")
        st.subheader("Error vs PX4 reference (m/s)")
        pair(files_x_bar(ov_, MAGNITUDE, one_files, None, "MAE, RMSE, Median, P90, P95, P99", "m/s"),
             ov_[["File", "N"] + MAGNITUDE], "spd_mag", precision=3, x_order=one_files)
        tolerance_per_log(ov_, TOL_P, TOL_P_COLORS, "Percentage (%)", "spd_tol",
                          fmt=".1f", precision=1)
        scatter_with_trend(one, "Actual", "Predicted", one_files, cmap, trend, degree,
                           "Compensated vs PX4 reference ground speed", "spd_scatter",
                           "PX4 reference", "method", identity=True)

    def page_airspeed():
        header("💨 Airspeed Analysis")
        signal_cards_page("Airspeed", "Airspeed", "air", air_col, "air", "m/s")

    def range_sections(data_, xcol, bcol, order, mids, key, xlabel, freq=True, lgs=None, series=None):
        """Independent evaluation for every flight log: error vs a signal, sample distribution and
        metrics per range (bin). Raw / Linear / Non-linear are compared inside each log."""
        # one separate set of graphs for each flight log (its methods are compared inside it)
        glossary()
        st.caption(f"Each flight log is shown on its own. Inside a log, the colours are the methods "
                   f"(Raw calculated, Linear compensated, Non-linear compensated). "
                   f"The {xlabel.lower()} is split into ranges so you can see where the error is largest.")
        for lg in (view_logs if lgs is None else lgs):
            fl = [f for f in (one_files if series is None else series) if meta[f][0] == lg]
            if not fl:
                continue
            n_ = logs.index(lg) + 1
            st.markdown(f'<div class="log-head">{_DOC_ICON}<span class="log-badge">LOG {n_:02d}</span>'
                        f'<span class="log-name">{lg}</span></div>', unsafe_allow_html=True)
            sub = data_[data_["File"].isin(fl)].copy()
            sub["Series"] = sub["File"].astype(str).map(lambda f_: meta[f_][1] or lg)
            cm = {meta[f][1] or lg: cmap[f] for f in fl}
            ser_order = list(cm)
            sub["Abs error"] = sub["Error"].abs()
            t = metric_table(sub.dropna(subset=[bcol]), ["File", bcol], abs_pct)
            t["Series"] = t["File"].astype(str).map(lambda f_: meta[f_][1] or lg)
            bins = [b_ for b_ in order if b_ in set(t[bcol].astype(str))]
            t[bcol] = t[bcol].astype(str)

            # key finding in one sentence
            if not t.empty and t["MAE"].notna().any():
                wavg = {sn_: float(np.average(g_["MAE"], weights=g_["N"])) if g_["N"].sum() else np.nan
                        for sn_, g_ in t.groupby("Series")}
                best_s = min(wavg, key=lambda k_: wavg[k_])
                worst = t.loc[t["MAE"].idxmax()]
                thin = int((t["N"] < 30).sum())
                msg = (f"**In short:** lowest average error is **{best_s}** ({wavg[best_s]:.2f} m/s). "
                       f"The biggest error is **{worst['Series']}** in the **{worst[bcol]}** range "
                       f"({float(worst['MAE']):.2f} m/s).")
                if thin:
                    msg += f"  ⚠️ {thin} range(s) have fewer than 30 samples, so read those with care."
                st.info(msg)

            if freq:        # sample frequency (share of the log's samples in each range)
                st.markdown(f"**4 · What share of the flight is spent in each {xlabel.lower()} range?**")
                t["Share of samples (%)"] = 100.0 * t["N"] / t.groupby("File")["N"].transform("sum")
                fig = px.bar(t, x=bcol, y="Share of samples (%)", color="Series", barmode="group",
                             text_auto=".1f", color_discrete_map=cm,
                             category_orders={bcol: bins, "Series": ser_order})
                fig.update_layout(height=400, xaxis_title=bcol, yaxis_title="Share of samples (%)",
                                  legend_title_text="")
                st.plotly_chart(fig, key=f"{key}{n_}_freq")
            st.markdown("---")

    def signal_cards_page(label, sig, key, col_, picker_key, unit):
        """X vs error, sample distribution, X wise metrics and X sample frequency – one card per flight log."""
        signal_picker(label, picker_key, col_)
        if not col_:
            need(f"Choose the {label.lower()} column above to see this page.")
            return
        vals = one[sig].dropna()
        if vals.empty:
            need(f"The column '{col_}' has no numeric values (it may be text or empty). "
                 "Pick a different column above.")
            return
        c1_, c2_ = st.columns([4, 1])
        c1_.caption(f"{label} column: {col_} · {len(view_logs)} independent log"
                    f"{'s' if len(view_logs) != 1 else ''}")
        with c2_:
            with popover("Configure bins", icon=":material/tune:"):
                span_ = float(vals.max() - vals.min())
                size_ = st.number_input(f"{label} bin size ({unit})", min_value=1e-9, format="%g",
                                        value=nice(span_ / 10) if span_ > 0 else 1.0, key=f"{key}_cfg_bin")
                st.caption("Bins are shared by every flight log so they can be compared.")
        bcol_ = f"{label} range"
        cat_, order_, mids_ = make_alt_bins(one[sig], size_, "")
        d_ = one.copy()
        d_[bcol_] = cat_
        t_ = metric_table(d_.dropna(subset=[bcol_]), ["File", bcol_], abs_pct)
        t_[bcol_] = t_[bcol_].astype(str)
        t_["Method"] = t_["File"].astype(str).map(lambda f_: meta[f_][1] or meta[f_][0])
        t_["Share of samples (%)"] = 100.0 * t_["N"] / t_.groupby("File")["N"].transform("sum")
        sec_vs_error(t_, bcol_, order_, f"{key}vs", f"{label} vs error", xunit=unit)
        sec_dist(t_, bcol_, order_, f"{key}dist", "Sample distribution")
        sec_table(t_, bcol_, order_, f"{label}-wise metrics", ["N"] + GENERAL + TOL_P, unit=unit)
        sec_freq(t_, bcol_, order_, f"{key}freq", f"{label} sample frequency")

    def page_throttle():
        header("🎚️ Throttle Analysis")
        signal_cards_page("Throttle", "Throttle", "thr", thr_col, "thr", "%")

    # ---- Altitude / Region / Quadrant ----
    def page_altitude():
        header("⛰️ Altitude Analysis")
        if not has_alt:
            need("Select a numeric altitude column in Settings (top right).")
            return
        # bins can be changed here; the default comes from Settings
        c1_, c2_ = st.columns([4, 1])
        c1_.caption(f"{len(view_logs)} independent log{'s' if len(view_logs) != 1 else ''} · 1280 × 720 px")
        with c2_:
            with popover("Configure bins", icon=":material/tune:"):
                a_vals = one["Altitude"].dropna()
                a_span = float(a_vals.max() - a_vals.min()) if len(a_vals) else 0.0
                size_ = st.number_input("Altitude bin size (m)", min_value=1e-9, format="%g", key="alt_cfg_bin",
                                        value=float(bin_size) if bin_size else (nice(a_span / 10) if a_span > 0 else 1.0))
                st.caption("Bins are shared by every flight log so they can be compared.")
        cat_a, order_a, mids_a = make_alt_bins(one["Altitude"], size_, "")
        da = one.copy()
        da["Altitude bin"] = cat_a
        ta = metric_table(da.dropna(subset=["Altitude bin"]), ["File", "Altitude bin"], abs_pct)
        ta["Altitude bin"] = ta["Altitude bin"].astype(str)
        ta["Method"] = ta["File"].astype(str).map(lambda f_: meta[f_][1] or meta[f_][0])
        ta["Share of samples (%)"] = 100.0 * ta["N"] / ta.groupby("File")["N"].transform("sum")
        sec_vs_error(ta, "Altitude bin", order_a, "altvs", "Altitude vs error", xunit="m")
        sec_dist(ta, "Altitude bin", order_a, "altdist", "Altitude sample distribution")
        sec_table(ta, "Altitude bin", order_a, "Altitude-wise metrics", ["N"] + GENERAL + TOL_P, unit="m")
        sec_table(ta, "Altitude bin", order_a, "Altitude sample frequency", ["N", "Share of samples (%)"])

    def page_region():
        header("🗺️ Region Analysis")
        if not has_reg:
            need("Set the region source in Settings (top right).")
            return
        tr = group_pack("Region", REGIONS)
        sec_vs_error(tr, "Region", REGIONS, "rvs", "Region vs error")
        sec_dist(tr, "Region", REGIONS, "rdist")
        sec_table(tr, "Region", REGIONS, "Region wise metrics", ["N"] + GENERAL + TOL_P)
        sec_table(tr, "Region", REGIONS, "Region sample metrics",
                  ["N", "Share of samples (%)"] + TOL_N)
        sec_freq(tr, "Region", REGIONS, "rfreq", "Region sample frequency")

    def page_quadrant():
        header("🧭 Quadrant Analysis")
        if not has_q:
            need("Set the quadrant source in Settings (top right).")
            return
        tq = group_pack("Quadrant", QUADS)
        sec_vs_error(tq, "Quadrant", QUADS, "qvs", "Quadrant vs error")
        sec_occupancy("qocc")
        sec_table(tq, "Quadrant", QUADS, "Quadrant wise metrics", ["N"] + GENERAL + TOL_P)
        sec_freq(tq, "Quadrant", QUADS, "qfreq", "Quadrant frequency")
        sec_vs_error(tq, "Quadrant", QUADS, "qp95", "Quadrant P95 absolute error", metric="P95")
        sec_table(tq, "Quadrant", QUADS, "Quadrant sample frequency", ["N", "Share of samples (%)"])

    def page_transitions():
        header("🔀 Quadrant Transitions (9 × 9)")
        if not has_q:
            need("Set the quadrant source in Settings (top right).")
            return
        transition_cards_page(QUADS, "quadrant", "qt", "9 × 9 quadrant transition matrix")
        tq = group_pack("Quadrant", QUADS)
        sec_table(tq, "Quadrant", QUADS, "Quadrant frequency", ["N", "Share of samples (%)"])

    def page_frequency():
        header("📊 Region Frequency Analysis")
        if not has_reg:
            need("Region is not available – set the region source in Settings (top right).")
            return
        transition_cards_page(REGIONS, "region", "rt", "3 × 3 region transition matrix")
        tr = group_pack("Region", REGIONS)
        sec_table(tr, "Region", REGIONS, "Region frequency", ["N", "Share of samples (%)"])

    # ---- Multilog Comparison: every log side by side ----
    def page_multilog():
        st.success(f"Comparing {len(files)} log(s): {', '.join(files)}")
        tabs = st.tabs(["1 General summary", "2 Error Tolerance", "3 Altitude", "4 Region",
                        "5 Speed comparison", "6 Side by side logs", "7 Quadrant",
                        "8 Quadrant Frequency", "9 Quadrant Transitions", "⬇ Export"])

        with tabs[0]:
            st.subheader("General error metrics (m/s)")
            pair(files_x_bar(overall, MAGNITUDE, files, None, "MAE, RMSE, Median, P90, P95, P99", "m/s"),
                 overall[["File", "N"] + MAGNITUDE], "gen_mag", precision=3, x_order=files)
            pair(files_x_bar(overall, ["Min", "Max"], files, {"Min": "#1f77b4", "Max": "#d62728"},
                             "Min / Max error", "m/s"),
                 overall[["File", "Min", "Max"]], "gen_minmax", precision=3, x_order=files)
            if len(files) > 1:
                delta = overall.set_index("File")[GENERAL]
                delta = (delta - delta.loc[ref]).drop(index=ref).reset_index()
                pair(files_x_bar(delta, GENERAL, [f for f in files if f != ref], None,
                                 f"Difference vs reference ({ref}) – negative MAE/RMSE = better", "Δ m/s"),
                     delta, "gen_delta", precision=3, x_order=[f for f in files if f != ref])
            if pred_mode or method_mode:
                scatter_with_trend(data, "Actual", "Predicted", files, cmap, trend, degree,
                                   "Predicted vs Actual wind", "gen_scatter", "actual", "predicted",
                                   identity=True)
            else:
                st.info("Predicted vs Actual graph is available when the error source is 'Predicted − Actual'.")

        with tabs[1]:
            st.subheader("Error tolerance (|error| in m/s)")
            st.caption(f"'Within ±{TOL[1]}' also includes the samples within ±{TOL[0]} (cumulative). "
                       "One graph per flight log: x = tolerance bands, y = values.")
            tolerance_per_log(overall, TOL_P, TOL_P_COLORS, "Percentage (%)", "tol_pct",
                              fmt=".1f", precision=1, ymax=105)
            tolerance_per_log(overall, TOL_N, TOL_N_COLORS, "Sample count", "tol_cnt",
                              fmt="d", precision=0)

        with tabs[2]:
            st.subheader("Metrics by altitude bin")
            if has_alt:
                st.caption("A separate set of graphs for each flight log; Raw, Linear and Non-linear are compared inside each log.")
                range_sections(fdata, "Altitude", "Altitude bin", alt_order, alt_mids, "mlalt", "Altitude",
                               freq=False, lgs=logs, series=files)
                st.markdown("---")
                st.subheader("All logs together")
                grouped_section(alt_t, "Altitude bin", alt_order, files, cmap, ref, "mlalt", trend,
                                degree, mids=alt_mids, raw=data)
            else:
                st.info("Select a numeric altitude column in Settings (top right).")

        with tabs[3]:
            st.subheader("Metrics by region")
            if has_reg:
                grouped_section(reg_t, "Region", REGIONS, files, cmap, ref, "mlreg", trend, degree)
            else:
                st.info("Set the region source in Settings (top right).")

        with tabs[4]:
            _SEC[0] = "speed comparison by region"
            st.subheader("Speed comparison by region")
            st.caption("MAE, RMSE, P90, P95 and sample count for every flight log and method.")
            cmp_cols = ["MAE", "RMSE", "P90", "P95", "N"]
            if has_reg and not reg_t.empty:
                sc = reg_t.copy()
                sc["Region"] = sc["Region"].astype(str)
                gcol_, order_ = "Region", REGIONS
            else:
                st.info("No region data – showing the overall values instead.")
                sc = overall.copy()
                sc["Region"] = "All"
                gcol_, order_ = "Region", ["All"]
            sc["Log"] = sc["File"].astype(str).map(lambda f_: meta[f_][0])
            sc["Method"] = sc["File"].astype(str).map(lambda f_: meta[f_][1] or meta[f_][0])
            for m_ in cmp_cols:
                st.markdown(f"**{m_ if m_ != 'N' else 'Sample count'} by region**")
                fig = px.bar(sc, x=gcol_, y=m_, color="Method", facet_col="Log", facet_col_wrap=3,
                             barmode="group", text_auto=".2f" if m_ != "N" else "d",
                             color_discrete_map=METHOD_COLORS if method_mode else None,
                             category_orders={gcol_: order_, "Log": logs})
                fig.update_xaxes(title_text="")
                fig.update_yaxes(title_text="")
                st.plotly_chart(tidy_facets(fig), key=f"mlsc_{m_}")
                dl_button(sc[["Log", "Method", gcol_, m_]], name=f"speed_comparison_{m_}")
            _SEC[0] = "speed comparison table"
            show_plain(sc[["Log", "Method", gcol_] + cmp_cols].sort_values(["Log", gcol_, "Method"]), 3,
                       name="speed_comparison_all")

        with tabs[5]:
            _SEC[0] = "side by side log comparison"
            st.subheader("Side by side log comparison")
            pick_logs = st.multiselect("Logs to compare", logs, default=logs, key="sbs_logs")
            ser_ = [f for f in files if meta[f][0] in pick_logs]
            if not ser_:
                st.info("Choose at least one log.")
            else:
                st.markdown("**All metrics, one column per log / method**")
                sb_ = overall[overall["File"].astype(str).isin(ser_)][["File", "N"] + GENERAL + TOL_N + TOL_P]
                show_plain(files_as_columns(sb_), 3, name="side_by_side_metrics")
                mets_ = ["MAE", "RMSE", "P90", "P95", "P99"]
                ymax_ = float(overall[overall["File"].astype(str).isin(ser_)][mets_].max().max()) * 1.1

                def draw_sbs(lg):
                    fig = go.Figure()
                    for f_ in [f for f in ser_ if meta[f][0] == lg]:
                        r_ = overall[overall["File"].astype(str) == f_]
                        if r_.empty:
                            continue
                        mth = meta[f_][1]
                        fig.add_trace(go.Bar(x=mets_, y=[float(r_.iloc[0][m_]) for m_ in mets_],
                                             name=mth or lg,
                                             marker=dict(color=METHOD_COLORS.get(mth) or cmap.get(f_))))
                    style_card(fig, ymax_)
                    st.plotly_chart(fig, key=f"sbs_err_{lg}")
                st.markdown("**Error metrics (m/s)**")
                card_grid(draw_sbs, pick_logs)
                dl_button(overall[overall["File"].astype(str).isin(ser_)][["File", "N"] + mets_],
                          name="side_by_side_error_metrics")
                st.markdown("**Error tolerance distribution**")
                tolerance_dist_grid(pick_logs, "All bands", 100, key="sbsD")

            st.subheader("Metrics by quadrant")
            if has_q:
                grouped_section(q_t, "Quadrant", QUADS, files, cmap, ref, "mlquad", trend, degree,
                                grid=True)
            else:
                st.info("Set the quadrant source in Settings (top right).")

        with tabs[7]:
            st.subheader("Quadrant frequency")
            if has_q:
                frequency_section(q_freq, "Quadrant", QUADS, files, ref, "mlqf", grid=True)
            else:
                st.info("Set the quadrant source in Settings (top right).")

        with tabs[8]:
            st.subheader("Quadrant transitions (9 × 9)")
            if has_q:
                transition_section(q_mats, QUADS, files, cmap, ref, "mlqt")
            else:
                st.info("Set the quadrant source in Settings (top right).")

        with tabs[9]:
            st.subheader("Download all results")
            tables = {
                "0_Speed_Evaluation": speed_eval,
                "0_Overview": info,
                "1_General": overall[["File", "N"] + GENERAL],
                "2_Error_Tolerance": overall[["File", "N"] + TOL_N + TOL_P],
                "3_Altitude": alt_t,
                "4_Region": reg_t,
                "7_Quadrant": q_t,
                "8_Quadrant_Frequency": q_freq,
                "9_Quadrant_Transitions": transitions_long(q_mats) if q_mats else pd.DataFrame(),
                "9_Quadrant_Trans_Summary": transition_summary(q_mats) if q_mats else pd.DataFrame(),
            }
            try:
                st.download_button("⬇ Download Excel workbook (all categories)", to_excel(tables),
                                   file_name="wind_error_comparison.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            except ImportError:
                st.info("Install openpyxl (pip install openpyxl) to enable the Excel download.")
            for name, df in tables.items():
                if df is not None and not df.empty:
                    st.download_button(f"{name}.csv", df.to_csv(index=False).encode(), f"{name}.csv",
                                       "text/csv", key=f"csv_{name}")

    # ======================================================================= #
    # OPEN THE PAGE PICKED IN THE LEFT MENU
    # ======================================================================= #
    pages = {
        "overview": page_overview, "speed": page_speed, "altitude": page_altitude,
        "region": page_region, "throttle": page_throttle, "airspeed": page_airspeed,
        "quadrant": page_quadrant, "transitions": page_transitions, "frequency": page_frequency,
        "multilog": page_multilog,
    }
    pages.get(page, page_overview)()


if __name__ == "__main__":
    main()