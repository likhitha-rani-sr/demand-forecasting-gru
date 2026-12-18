"""
Supermarket Demand Forecasting with a GRU (PyTorch)
---------------------------------------------------
* Loads a sales CSV (date, item, sales[, promo]) OR generates a realistic
  supermarket dataset with item names if no CSV is given.
* Features: lagged sales window + weekly/yearly seasonality + holiday + promo.
* One global GRU model for all items (item one-hot included).
* Multi-step forecast (next HORIZON days).
* Metrics: RMSE, MAE, MAPE  (compared against a seasonal-naive baseline).

Usage (Kaggle "Store Item Demand Forecasting Challenge"):
    pip install kaggle torch pandas numpy matplotlib
    python gru_demand_forecast.py --kaggle comp:demand-forecasting-kernels-only
  or download train.csv manually from Kaggle and run:
    python gru_demand_forecast.py --csv train.csv
Other Kaggle sales data: --csv file.csv --date-col .. --item-col .. --sales-col ..
Product names (if you have them): --item-names names.csv  (columns: id,name)
"""
import argparse, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

LOOKBACK, HORIZON = 28, 7          # use 28 past days -> predict next 7 days
EPOCHS, BATCH, LR, HIDDEN = 40, 128, 2e-3, 64


# --------------------------------------------------------------------------
# 1. DATA
# --------------------------------------------------------------------------
def make_supermarket_data(start="2022-01-01", end="2025-12-31"):
    """Synthetic daily sales with trend, weekly + yearly seasonality,
    festival spikes, promotions and noise (item names are real products)."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(start, end, freq="D")
    items = {  # base demand, weekend lift, summer(+)/winter(-) amplitude, trend/yr
        "Milk (1L)":        (220, 0.15,  0.05, 0.03),
        "Bread":            (150, 0.25,  0.00, 0.02),
        "Basmati Rice 5kg": ( 60, 0.20,  0.00, 0.04),
        "Cooking Oil 1L":   ( 85, 0.15,  0.00, 0.05),
        "Eggs (12 pack)":   (110, 0.20, -0.10, 0.03),
        "Ice Cream":        ( 45, 0.50,  0.60, 0.06),
        "Soft Drink 2L":    ( 95, 0.35,  0.35, 0.04),
        "Chocolates":       ( 70, 0.30,  0.00, 0.05),
    }
    # festival / holiday windows (approximate: Pongal, Holi, Ganesh, Diwali, Christmas)
    def festival(d):
        m, day = d.month, d.day
        return int((m == 1 and 13 <= day <= 16) or (m == 3 and 22 <= day <= 25) or
                   (m == 9 and 5 <= day <= 10) or (m == 10 and 28 <= day <= 31) or
                   (m == 11 and 1 <= day <= 3) or (m == 12 and 22 <= day <= 26))
    fest = np.array([festival(d) for d in dates])
    rows = []
    t = np.arange(len(dates))
    for name, (base, wk, yr, tr) in items.items():
        promo = (rng.random(len(dates)) < 0.06).astype(int)
        # promos last 3 days
        promo = np.clip(np.convolve(promo, np.ones(3), "same"), 0, 1).astype(int)
        weekly = 1 + wk * (dates.dayofweek >= 5)
        yearly = 1 + yr * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
        trend = 1 + tr * t / 365.25
        lam = base * weekly * yearly * trend * (1 + 0.25 * fest) * (1 + 0.30 * promo)
        sales = rng.poisson(lam) * rng.normal(1, 0.04, len(dates))
        rows.append(pd.DataFrame({"date": dates, "item": name,
                                  "sales": np.round(sales).clip(0),
                                  "promo": promo, "holiday": fest}))
    return pd.concat(rows, ignore_index=True)


def download_kaggle(spec, folder="kaggle_data"):
    """spec = 'comp:demand-forecasting-kernels-only' or 'data:owner/dataset-name'.
    Needs `pip install kaggle` and ~/.kaggle/kaggle.json (kaggle.com > Settings > API).
    For competitions you must first click 'Join / accept rules' on the Kaggle page."""
    import glob, os, zipfile
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    kind, name = spec.split(":", 1)
    os.makedirs(folder, exist_ok=True)
    if kind == "comp":
        api.competition_download_files(name, path=folder, quiet=False)
        for z in glob.glob(f"{folder}/*.zip"):
            zipfile.ZipFile(z).extractall(folder)
    else:
        api.dataset_download_files(name, path=folder, unzip=True, quiet=False)
    print("Downloaded files:", os.listdir(folder))
    return folder


def load_data(args):
    if args.demo:
        return make_supermarket_data()
    if args.kaggle:
        download_kaggle(args.kaggle)
    path = args.csv or "kaggle_data/train.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={args.date_col: "date", args.item_col: "item",
                            args.sales_col: "sales"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.groupby(["date", "item"], as_index=False)["sales"].sum()  # sum over stores
    df["sales"] = df["sales"].clip(lower=0)
    # keep the N best-selling items (faster training)
    if args.top_items:
        top = df.groupby("item")["sales"].sum().nlargest(args.top_items).index
        df = df[df["item"].isin(top)]
    # item names: optional mapping file (JSON or CSV with columns id,name)
    if args.item_names:
        if args.item_names.endswith(".json"):
            m = json.load(open(args.item_names))
        else:
            nm = pd.read_csv(args.item_names)
            m = dict(zip(nm.iloc[:, 0].astype(str), nm.iloc[:, 1].astype(str)))
        df["item"] = df["item"].astype(str).map(m).fillna("Item " + df["item"].astype(str))
    elif pd.api.types.is_numeric_dtype(df["item"]):
        df["item"] = "Item " + df["item"].astype(str)   # dataset has IDs only
    # holiday flag (US federal calendar) -- replace with your country's calendar if needed
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(df.date.min(), df.date.max())
    df["holiday"] = df["date"].isin(hol).astype(int)
    df["promo"] = 0
    # fill missing days with 0 so each item has a continuous daily series
    full = pd.date_range(df.date.min(), df.date.max(), freq="D")
    parts = []
    for it, g in df.groupby("item"):
        g = g.set_index("date").reindex(full)
        g["item"] = it; g["sales"] = g["sales"].fillna(0)
        g["holiday"] = g["holiday"].fillna(0); g["promo"] = 0
        parts.append(g.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def build_features(df):
    """Per-item scaled sales + calendar (seasonality) features."""
    out = []
    items = sorted(df["item"].unique())
    stats = {}
    for i, it in enumerate(items):
        d = df[df.item == it].sort_values("date").reset_index(drop=True)
        d["dow_s"] = np.sin(2 * np.pi * d.date.dt.dayofweek / 7)
        d["dow_c"] = np.cos(2 * np.pi * d.date.dt.dayofweek / 7)
        d["doy_s"] = np.sin(2 * np.pi * d.date.dt.dayofyear / 365.25)
        d["doy_c"] = np.cos(2 * np.pi * d.date.dt.dayofyear / 365.25)
        d["weekend"] = (d.date.dt.dayofweek >= 5).astype(float)
        for j in range(len(items)):
            d[f"item_{j}"] = float(i == j)
        d["item_id"] = i
        out.append(d)
    return pd.concat(out, ignore_index=True), items


CAL = ["dow_s", "dow_c", "doy_s", "doy_c", "weekend", "promo", "holiday"]


def make_windows(d, item_cols, split_date_val, split_date_test, mu, sd):
    """Sliding windows for one item. Returns dict of train/val/test arrays."""
    sales = ((d["sales"].values - mu) / sd).astype(np.float32)
    feats = np.column_stack([sales, d[CAL].values.astype(np.float32),
                             d[item_cols].values.astype(np.float32)])
    cal_future = np.column_stack([d[CAL].values.astype(np.float32),
                                  d[item_cols].values.astype(np.float32)])
    dates = d["date"].values
    X, Y, T = [], [], []
    for s in range(len(d) - LOOKBACK - HORIZON + 1):
        X.append(np.concatenate([feats[s:s + LOOKBACK]], 0))
        Y.append(sales[s + LOOKBACK:s + LOOKBACK + HORIZON])
        T.append(dates[s + LOOKBACK])           # first forecast day
    return np.array(X), np.array(Y), np.array(T)


# --------------------------------------------------------------------------
# 2. MODEL
# --------------------------------------------------------------------------
class GRUForecaster(nn.Module):
    def __init__(self, n_in, hidden=HIDDEN, horizon=HORIZON, layers=2, drop=0.2):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True,
                          dropout=drop)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(64, horizon))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])              # last hidden state -> 7 days


# --------------------------------------------------------------------------
# 3. METRICS
# --------------------------------------------------------------------------
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p):  return float(np.mean(np.abs(y - p)))
def mape(y, p):
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)


# --------------------------------------------------------------------------
# 4. MAIN
# --------------------------------------------------------------------------
def main(args):
    df = load_data(args)
    print(f"Data: {df.date.min().date()} -> {df.date.max().date()}  |  "
          f"{df.item.nunique()} items  |  {len(df):,} rows")
    feat_df, items = build_features(df)
    item_cols = [f"item_{j}" for j in range(len(items))]

    last = feat_df.date.max()
    test_start = last - pd.Timedelta(days=89)      # last 90 days = test
    val_start = test_start - pd.Timedelta(days=90) # 90 days before = validation

    tr = {"X": [], "Y": []}; va = {"X": [], "Y": []}; te = {"X": [], "Y": [], "item": []}
    scalers = {}
    for i, it in enumerate(items):
        d = feat_df[feat_df.item == it].reset_index(drop=True)
        train_part = d[d.date < val_start]["sales"]
        mu, sd = train_part.mean(), train_part.std() + 1e-8   # no leakage
        scalers[it] = (mu, sd)
        X, Y, T = make_windows(d, item_cols, val_start, test_start, mu, sd)
        T = pd.to_datetime(T)
        end_day = T + pd.Timedelta(days=HORIZON - 1)
        m_tr = end_day < val_start
        m_va = (T >= val_start) & (end_day < test_start)
        m_te = T >= test_start
        tr["X"].append(X[m_tr]); tr["Y"].append(Y[m_tr])
        va["X"].append(X[m_va]); va["Y"].append(Y[m_va])
        te["X"].append(X[m_te]); te["Y"].append(Y[m_te]); te["item"] += [it] * m_te.sum()
    tr = {k: np.concatenate(v) for k, v in tr.items() if k != "item"}
    va = {k: np.concatenate(v) for k, v in va.items()}
    Xte, Yte = np.concatenate(te["X"]), np.concatenate(te["Y"])
    te_items = np.array(te["item"])
    print(f"Windows -> train {len(tr['X']):,} | val {len(va['X']):,} | test {len(Xte):,}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRUForecaster(tr["X"].shape[2]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.HuberLoss()
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xtr, Ytr, Xva, Yva = t(tr["X"]), t(tr["Y"]), t(va["X"]), t(va["Y"])

    best, best_state, bad = 1e9, None, 0
    hist = {"train": [], "val": []}
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tl = 0
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva), Yva).item()
        tl /= len(Xtr); sched.step(vl)
        hist["train"].append(tl); hist["val"].append(vl)
        if vl < best: best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else: bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}  train {tl:.4f}  val {vl:.4f}")
        if bad >= 8:
            print(f"early stop at epoch {ep}"); break
    model.load_state_dict(best_state)

    # ---------------- evaluation on held-out test period ----------------
    model.eval()
    with torch.no_grad():
        P = model(t(Xte)).cpu().numpy()
    P_real = np.zeros_like(P); Y_real = np.zeros_like(Yte); B_real = np.zeros_like(P)
    for it in items:
        m = te_items == it
        mu, sd = scalers[it]
        P_real[m] = np.clip(P[m] * sd + mu, 0, None)
        Y_real[m] = Yte[m] * sd + mu
        # seasonal-naive baseline: same weekday last week (sales are col 0 of window)
        last_week = Xte[m][:, -7:, 0] * sd + mu
        B_real[m] = np.tile(last_week, (1, 1))[:, :HORIZON]

    rows = []
    for it in items + ["ALL ITEMS"]:
        m = np.ones(len(te_items), bool) if it == "ALL ITEMS" else te_items == it
        rows.append({"item": it,
                     "GRU_RMSE": rmse(Y_real[m], P_real[m]), "GRU_MAE": mae(Y_real[m], P_real[m]),
                     "GRU_MAPE_%": mape(Y_real[m], P_real[m]),
                     "Naive_RMSE": rmse(Y_real[m], B_real[m]), "Naive_MAE": mae(Y_real[m], B_real[m]),
                     "Naive_MAPE_%": mape(Y_real[m], B_real[m])})
    np.savez("test_predictions.npz", actual=Y_real, gru=P_real, naive=B_real, items=te_items)
    json.dump(hist, open("training_history.json", "w"))
    res = pd.DataFrame(rows).round(2)
    print("\n=== TEST RESULTS (last 90 days, 7-day-ahead forecasts) ===")
    print(res.to_string(index=False))
    res.to_csv("metrics.csv", index=False)

    # ---------------- future forecast (next 7 days after last date) ----------------
    fut = []
    last_date = feat_df.date.max()
    for i, it in enumerate(items):
        d = feat_df[feat_df.item == it].reset_index(drop=True)
        mu, sd = scalers[it]
        x = np.column_stack([((d["sales"].values - mu) / sd).astype(np.float32),
                             d[CAL].values.astype(np.float32),
                             d[item_cols].values.astype(np.float32)])[-LOOKBACK:]
        with torch.no_grad():
            p = model(t(x[None])).cpu().numpy()[0] * sd + mu
        for h, v in enumerate(np.clip(p, 0, None)):
            fut.append({"item": it, "date": (last_date + pd.Timedelta(days=h + 1)).date(),
                        "forecast_units": int(round(v))})
    fut = pd.DataFrame(fut)
    fut.to_csv("future_forecast.csv", index=False)
    print("\n=== NEXT 7-DAY DEMAND FORECAST ===")
    print(fut.pivot(index="item", columns="date", values="forecast_units").to_string())

    # ---------------- plots ----------------
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax[0, 0].plot(hist["train"], label="train"); ax[0, 0].plot(hist["val"], label="val")
    ax[0, 0].set_title("GRU training curve (Huber loss)"); ax[0, 0].legend()
    for a, it in zip(ax.flat[1:], [items[0], items[5 % len(items)], items[1]]):
        m = np.where(te_items == it)[0]
        a.plot(Y_real[m][:, 0], label="actual", lw=2)
        a.plot(P_real[m][:, 0], label="GRU (1-day ahead)", ls="--")
        a.set_title(f"{it}: test period"); a.set_xlabel("days"); a.set_ylabel("units"); a.legend()
    plt.tight_layout(); plt.savefig("forecast_plots.png", dpi=110)
    torch.save({"model": model.state_dict(), "scalers": scalers, "items": items}, "gru_demand.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--date-col", default="date")
    ap.add_argument("--item-col", default="item"); ap.add_argument("--sales-col", default="sales")
    ap.add_argument("--item-names", help="optional JSON/CSV mapping item id -> name")
    ap.add_argument("--kaggle", help="comp:<competition> or data:<owner/dataset> to auto-download")
    ap.add_argument("--top-items", type=int, default=10, help="use N best-selling items (0 = all)")
    ap.add_argument("--demo", action="store_true", help="use built-in synthetic data instead of Kaggle")
    main(ap.parse_args())
