import math
import numpy as np
import pandas as pd
import streamlit as st

DT, DAY, HORIZON = 600, 144, 36   # 10 minute step, 6 hour look-ahead

CROPS = {"Tomato (mature green)": (13.0, 15.0), "Potato": (7.0, 10.0), "Onion (dry)": (0.0, 2.0),
         "Cabbage": (0.0, 2.0), "Cauliflower": (0.0, 2.0), "Carrot": (0.0, 2.0),
         "Brinjal": (10.0, 12.0), "Okra (bhindi)": (7.0, 10.0), "Capsicum": (7.0, 10.0),
         "Cucumber": (10.0, 12.5), "French beans": (4.0, 7.0), "Other": (8.0, 12.0)}


def ambient(p, i):
    mean, half = (p["tmax"] + p["tmin"]) / 2, (p["tmax"] - p["tmin"]) / 2
    return mean + half * math.cos(((i % DAY) / 6 - 14) * math.pi / 12)


def solar(p, i):
    h = (i % DAY) / 6
    return p["pv"] * 0.8 * p["sky"] * math.sin((h - 6) * math.pi / 12) if 6 < h < 18 else 0.0


def door(p, i):
    n = p["doors"]
    return int(any(int(48 + (k + 0.5) * 72 / n) == i % DAY for k in range(n)))


def plant(p, r, t, on, a, d):
    """Physics model that acts as the 'real' cold room."""
    exchange = 100 * (t - r)
    heat = 25 * (a - r) + exchange - on * p["cool"] * 1000 + d * 800
    new_r = r + heat * DT / 3e6
    new_t = t + (-exchange + p["mass"] * 0.02) * DT / (p["mass"] * 3900)
    return new_r, new_t


def features(p, r, t, on, a, d):
    return [1.0, (a - r) / 10, t - r, on * p["cool"], d]


def make_data(p, n, seed):
    def rnd():
        nonlocal seed
        seed = (seed * 16807) % 2147483647
        return seed / 2147483647

    r = t = (p["lo"] + p["hi"]) / 2
    on, X, y = 0, [], []
    for _ in range(n):
        if rnd() < 0.12:
            on = 1 - on
        if r > p["hi"] + 1:
            on = 1
        if r < p["lo"] - 1:
            on = 0
        a = 24 + rnd() * 20
        d = 1 if rnd() < 0.05 else 0
        new_r, new_t = plant(p, r, t, on, a, d)
        measured = new_r + (rnd() - 0.5) * 0.06   # sensor noise
        X.append(features(p, r, t, on, a, d))
        y.append(measured - r)
        r, t = new_r, new_t
    return np.array(X), np.array(y)


def predictive(p, w, r, t, i, last):
    """Search 6 hours ahead with the learned model, return compressor ON/OFF."""
    w0, w1, w2, w3, w4 = w
    beam = [(0.0, r, t, last, 0)]          # cost, room, veg, on, first action
    for h in range(HORIZON):
        a, s, d = ambient(p, i + h), solar(p, i + h), door(p, i + h)
        best = {}
        for cost, br, bt, bon, first in beam:
            for on in (0, 1):
                nr = br + w0 + w1 * (a - br) / 10 + w2 * (bt - br) + w3 * on * p["cool"] + w4 * d
                nt = bt - 100 * (bt - br) * DT / (p["mass"] * 3900)
                e = on * p["elec"]
                viol = max(0, p["lo"] + 0.1 - nr) + max(0, nr - p["hi"] + 0.1)
                c = cost + max(0, e - s) / 6 + 0.01 * e / 6 + viol * 20 + (0.015 if on != bon else 0)
                key = (on, round(nr * 20))
                if key not in best or c < best[key][0]:
                    best[key] = (c, nr, nt, on, first if h else on)
        beam = list(best.values())
    mid = (p["lo"] + p["hi"]) / 2
    return min(beam, key=lambda b: b[0] + 0.25 * (b[1] - mid) + 0.15 * (b[2] - mid) * p["mass"] / 500)[4]


def simulate(p, kind, w, days):
    r, t, on = p["r0"], p["t0"], 0
    room, veg, state = [], [], []
    grid = total = used = 0.0
    outside = switches = 0
    for i in range(DAY * days):
        prev = on
        if kind == "ai":
            on = predictive(p, w, r, t, i, on)
        else:
            precool = kind == "timer" and 9 <= (i % DAY) / 6 < 15
            high = p["lo"] + 0.9 if precool else p["hi"] - 0.3
            low = p["lo"] + 0.2 if precool else p["lo"] + 0.5
            if r > high:
                on = 1
            elif r < low:
                on = 0
        r, t = plant(p, r, t, on, ambient(p, i), door(p, i))
        e = on * p["elec"] / 6
        s = min(on * p["elec"], solar(p, i)) / 6
        total, used, grid = total + e, used + s, grid + e - s
        switches += on != prev
        outside += r < p["lo"] or r > p["hi"]
        room.append(r); veg.append(t); state.append(on)
    summary = {"Grid energy (kWh)": round(grid, 2), "Total electricity (kWh)": round(total, 2),
               "Solar used (kWh)": round(used, 2), "Minutes outside safe range": outside * 10,
               "Compressor switches": switches, "Final room temp (°C)": round(r, 2)}
    return summary, room, veg, state


# ---------------- Dashboard ----------------
st.set_page_config(page_title="KrishiCold AI", page_icon="❄️", layout="wide")
st.markdown("<style>.stApp{background:linear-gradient(160deg,#06211f,#2b2a14);color:#e8f6f1}"
            "[data-testid='stSidebar']{background:#0c2623}"
            "h1,h2,h3,label,p{color:#e8f6f1!important}"
                       ".stButton button{background:#e63946!important;border:none}"
            ".stButton button p{color:#ffffff!important}</style>", unsafe_allow_html=True)
st.title("❄️ KrishiCold AI")
st.write("Solar-aware predictive cooling for vegetable cold storage. All results are simulated.")

with st.sidebar:
    st.header("Inputs")
    crop = st.selectbox("Vegetable", list(CROPS))
    lo0, hi0 = CROPS[crop]
    p = {}
    p["lo"] = st.number_input("Safe minimum temp (°C)", value=lo0, key=f"lo{crop}")
    p["hi"] = st.number_input("Safe maximum temp (°C)", value=hi0, key=f"hi{crop}")
    p["mass"] = st.number_input("Vegetable weight (kg)", 50.0, 5000.0, 500.0)
    p["r0"] = st.number_input("Starting room temp (°C)", value=(lo0 + hi0) / 2, key=f"r{crop}")
    p["t0"] = st.number_input("Starting vegetable temp (°C)", value=(lo0 + hi0) / 2, key=f"t{crop}")
    p["tmax"] = st.number_input("Highest outside temp (°C)", value=35.0)
    p["tmin"] = st.number_input("Lowest outside temp (°C)", value=26.0)
    p["sky"] = st.slider("Sunshine", 0.0, 1.0, 1.0)
    p["pv"] = st.number_input("Solar panel size (kW)", 0.0, 20.0, 2.0)
    p["cool"] = st.number_input("Cooling capacity (kW)", 0.5, 20.0, 2.25)
    p["elec"] = st.number_input("Compressor power (kW)", 0.1, 10.0, 0.9)
    p["doors"] = st.number_input("Door openings per day", 0, 60, 6)
    tariff = st.number_input("Electricity price (₹/kWh)", 0.0, 50.0, 6.0)
    days = st.slider("Days to simulate", 1, 30, 1)
    clicked = st.button("Run simulation")

if p["hi"] - p["lo"] < 1.5 or p["tmin"] > p["tmax"]:
    st.error("Safe range must be at least 1.5 °C wide, and lowest outside temp below highest.")
    st.stop()

if not clicked:
    st.info("Set the inputs in the sidebar and press Run simulation.")
    st.stop()

with st.spinner("Training the model and simulating..."):
    X, y = make_data(p, 3000, 7)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    Xt, yt = make_data(p, 800, 99)
    results = {name: simulate(p, kind, w, days) for name, kind in
               [("AI (predictive)", "ai"), ("Thermostat", "thermo"), ("Solar timer", "timer")]}

ai, th = results["AI (predictive)"][0], results["Thermostat"][0]
diff = th["Grid energy (kWh)"] - ai["Grid energy (kWh)"]
pct = abs(diff) / th["Grid energy (kWh)"] * 100 if th["Grid energy (kWh)"] else 0
a, b, c = st.columns(3)
a.metric("AI grid energy", f"{ai['Grid energy (kWh)']} kWh")
b.metric("Grid vs thermostat", f"{pct:.1f}% {'less' if diff >= 0 else 'more'}")
c.metric("Monthly " + ("saving" if diff >= 0 else "extra cost"), f"₹{abs(diff) / days * 30 * tariff:.0f}")
if ai["Minutes outside safe range"]:
    st.warning("The room left the safe range. Cooling may be too small for these conditions.")

st.table(pd.DataFrame({k: {m: f"{v:g}" for m, v in res[0].items()} for k, res in results.items()}))

hours = [i / 6 for i in range(DAY * days)]
for title, idx in [("Room temperature (°C)", 1), ("Vegetable temperature (°C)", 2), ("Compressor ON/OFF", 3)]:
    st.subheader(title)
    df = pd.DataFrame({k: res[idx] for k, res in results.items()}, index=pd.Index(hours, name="Hour"))
    st.line_chart(df)

st.subheader("ML model check")
st.write(f"Average 10-minute prediction error: **{np.mean(np.abs(Xt @ w - yt)):.3f} °C**. "
         f"Guessing 'no change': **{np.mean(np.abs(yt)):.3f} °C**. Simulated data only.")
