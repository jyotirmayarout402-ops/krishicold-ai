import math
import base64
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DT, DAY, HORIZON = 600, 144, 18   # 10 minute step, 3 hour look-ahead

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


def predictive(p, w, r, t, i, last, weather):
    """Search 6 hours ahead with the learned model, return compressor ON/OFF."""
    w0, w1, w2, w3, w4 = w
    lo, hi, cool, elec = p["lo"] + 0.1, p["hi"] - 0.1, p["cool"], p["elec"]
    k_veg = 100 * DT / (p["mass"] * 3900)
    beam = [(0.0, r, t, last, 0)]          # cost, room, veg, on, first action
    for h in range(HORIZON):
        a, s, d = weather[(i + h) % DAY]
        best = {}
        for cost, br, bt, bon, first in beam:
            for on in (0, 1):
                nr = br + w0 + w1 * (a - br) / 10 + w2 * (bt - br) + w3 * on * cool + w4 * d
                nt = bt - (bt - br) * k_veg
                e = on * elec
                viol = lo - nr if nr < lo else (nr - hi if nr > hi else 0)
                c = cost + (e - s if e > s else 0) / 6 + 0.01 * e / 6 + viol * 20 + (0.015 if on != bon else 0)
                key = (on, round(nr * 20))
                if key not in best or c < best[key][0]:
                    best[key] = (c, nr, nt, on, first if h else on)
        beam = list(best.values())
    mid = (p["lo"] + p["hi"]) / 2
    return min(beam, key=lambda b: b[0] + 0.25 * (b[1] - mid) + 0.15 * (b[2] - mid) * p["mass"] / 500)[4]


@st.cache_data(show_spinner=False, max_entries=20)
def simulate(p, kind, w, days):
    r, t, on = p["r0"], p["t0"], 0
    room, veg, state = [], [], []
    weather = [(ambient(p, k), solar(p, k), door(p, k)) for k in range(DAY)]
    grid = total = used = 0.0
    outside = switches = 0
    for i in range(DAY * days):
        prev = on
        if kind == "ai":
            on = predictive(p, w, r, t, i, on, weather)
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


def scene():
    def panels(x, y, w, h, skew, n):
        out = ""
        for i in range(n):
            px = x + i * (w + 8)
            out += (f"<path d='M{px + skew} {y}h{w}l{-skew} {h}h{-w}z' fill='url(#pv)' stroke='#cfe8ff' stroke-width='3'/>"
                    f"<path d='M{px + skew / 2} {y + h / 2}h{w}M{px + skew + w / 3} {y}l{-skew} {h}M{px + skew + 2 * w / 3} {y}l{-skew} {h}' "
                    "stroke='#9fcaff' stroke-width='1.5' fill='none'/>")
        return out

    g = ("<defs><linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#063a40'/>"
         "<stop offset='.6' stop-color='#2f8f7a'/><stop offset='1' stop-color='#ffd27a'/></linearGradient>"
         "<linearGradient id='pv' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#3f86d9'/>"
         "<stop offset='1' stop-color='#0d2b57'/></linearGradient></defs>"
         "<rect width='1600' height='900' fill='url(#sky)'/>"
         "<circle cx='1400' cy='250' r='120' fill='#fff3b0' opacity='.25'/><circle cx='1400' cy='250' r='62' fill='#ffe27a'/>"
         "<path d='M0 560Q260 420 560 540T1100 520T1600 500V900H0Z' fill='#1f7a4d'/>"
         "<path d='M0 640Q400 560 800 640T1600 610V900H0Z' fill='#145c38'/>")
    for x, y in [(70, 560), (150, 590), (1500, 555), (1420, 590), (610, 560)]:
        g += f"<rect x='{x - 7}' y='{y}' width='14' height='70' fill='#6b4a2b'/><circle cx='{x}' cy='{y - 15}' r='48' fill='#2fa35c'/>"
    g += ("<ellipse cx='1080' cy='770' rx='390' ry='36' fill='#000' opacity='.3'/>"
          "<path d='M760 540H1250V765H760Z' fill='#eef8f5'/><path d='M1250 540L1400 480V705L1250 765Z' fill='#9cc9bd'/>"
          "<path d='M730 545L890 400H1290L1250 545Z' fill='#d5ebe5'/><path d='M1250 545L1290 400L1430 490L1400 505Z' fill='#6fa99b'/>")
    g += panels(780, 422, 100, 108, 66, 4)
    for x in (800, 920):
        g += f"<rect x='{x}' y='590' width='100' height='175' fill='#0f3d40'/>"
        for y, c in [(640, '#ff5a4f'), (695, '#8be05a'), (750, '#ffb627')]:
            g += f"<path d='M{x} {y + 12}h100' stroke='#b98a58' stroke-width='6'/>"
            g += "".join(f"<circle cx='{x + 20 + k * 30}' cy='{y}' r='13' fill='{c}'/>" for k in range(3))
    g += ("<rect x='1065' y='610' width='90' height='155' rx='6' fill='#8fc4ba'/><circle cx='1080' cy='692' r='6' fill='#0f3d40'/>"
          "<text x='1205' y='660' font-size='64' text-anchor='middle' fill='#2a8fd6'>❄</text>")
    for row in range(2):
        g += panels(40 + row * 30, 665 + row * 85, 125, 58, 40, 4)
    for i in range(46):
        x = i * 36
        g += f"<circle cx='{x}' cy='{862 + (i % 3) * 8}' r='22' fill='{['#3fbf63', '#2e9e50', '#57d173'][i % 3]}'/>"
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' preserveAspectRatio='xMidYMax slice'>"
            + g + "</svg>")


# ---------------- Dashboard ----------------
NAMES = ["AI (predictive)", "Thermostat", "Solar timer"]
COLORS = alt.Scale(domain=NAMES, range=["#2ee6a8", "#ff7a7a", "#ffc94d"])

st.set_page_config(page_title="KrishiCold AI", page_icon="❄️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 90% 0%,#3d3a12 0,transparent 35%),linear-gradient(160deg,#061f24,#0b2b22);color:#eefaf6}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#0a2527}
h1,h2,h3,label,p{color:#eefaf6!important}
.hero{padding:22px 26px;border-radius:18px;background:linear-gradient(110deg,#0f5c52,#1c7c54 60%,#b58a1b);margin-bottom:18px}
.hero h1{margin:0;padding:0;font-size:2.4rem}
.hero p{margin:4px 0 0}
[data-testid="stMetric"]{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);border-radius:14px;padding:14px 16px}
[data-testid="stMetricValue"]{color:#2ee6a8}
.stButton button{background:#e63946!important;border:none;width:100%}
.stButton button p{color:#fff!important;font-weight:700}
.tile{background:linear-gradient(150deg,rgba(255,255,255,.09),rgba(46,230,168,.06));border:1px solid rgba(255,255,255,.13);border-radius:16px;padding:14px;margin-bottom:12px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.two div,.alert{background:rgba(0,0,0,.28);border-radius:10px;padding:8px 10px;margin-top:8px}
.two b{display:block;font-size:1.45rem}
.bar{display:flex;height:16px;border-radius:8px;overflow:hidden;background:#2ee6a8;margin:8px 0}
.bar i{background:#ffb627}
</style><div class="hero"><h1>❄️ KrishiCold AI</h1><p>Solar-aware smart cooling for vegetable cold storage · simulation</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Inputs")
    crop = st.selectbox("🥬 Vegetable", list(CROPS))
    lo0, hi0 = CROPS[crop]
    days = st.slider("📅 Days to simulate", 1, 30, 1)
    p = {}
    with st.expander("🌦️ Weather", expanded=True):
        p["tmax"] = st.number_input("Highest outside temp (°C)", value=35.0)
        p["tmin"] = st.number_input("Lowest outside temp (°C)", value=26.0)
        p["sky"] = st.slider("Sunshine", 0.0, 1.0, 1.0)
    with st.expander("🧊 Storage"):
        p["lo"] = st.number_input("Safe minimum temp (°C)", value=lo0, key=f"lo{crop}")
        p["hi"] = st.number_input("Safe maximum temp (°C)", value=hi0, key=f"hi{crop}")
        p["mass"] = st.number_input("Vegetable weight (kg)", 50.0, 5000.0, 500.0)
        p["r0"] = st.number_input("Starting room temp (°C)", value=(lo0 + hi0) / 2, key=f"r{crop}")
        p["t0"] = st.number_input("Starting vegetable temp (°C)", value=(lo0 + hi0) / 2, key=f"t{crop}")
        p["doors"] = st.number_input("Door openings per day", 0, 60, 6)
    with st.expander("⚡ Equipment and price"):
        p["pv"] = st.number_input("Solar panel size (kW)", 0.0, 20.0, 2.0)
        p["cool"] = st.number_input("Cooling capacity (kW)", 0.5, 20.0, 2.25)
        p["elec"] = st.number_input("Compressor power (kW)", 0.1, 10.0, 0.9)
        tariff = st.number_input("Electricity price (₹/kWh)", 0.0, 50.0, 6.0)
    clicked = st.button("▶ Run simulation")

if p["hi"] - p["lo"] < 1.5 or p["tmin"] > p["tmax"]:
    st.error("Safe range must be at least 1.5 °C wide, and lowest outside temp below highest.")
    st.stop()

if not clicked:
    bg = ""
    if os.path.exists("hero.jpg"):
        with open("hero.jpg", "rb") as f:
            pic = base64.b64encode(f.read()).decode()
        bg = ("[data-testid=stMain]{background-color:#09251f;background-repeat:no-repeat;background-position:top,bottom;"
              "background-size:100% 100%,100% 68%;background-image:linear-gradient(to bottom,#09251f 32%,rgba(9,37,31,0) 66%),"
              f"url('data:image/jpeg;base64,{pic}')}}")
    cards = "".join(f"<div class='card'><span>{i}</span><div><b>{t}</b><small>{u}</small></div></div>" for i, t, u in
                    [("❄️", "11 vegetables", "Safe temperature ranges"), ("☀️", "3-hour look-ahead", "Solar-aware planning"),
                     ("⚡", "Grid power compare", "AI vs thermostat vs timer")])
    if os.path.exists("bg.jpg"):
        with open("bg.jpg", "rb") as f:
            full = base64.b64encode(f.read()).decode()
        bg = ("[data-testid=stMain]{background:linear-gradient(to right,rgba(4,30,26,.72),rgba(4,30,26,.1) 70%),"
              f"url('data:image/jpeg;base64,{full}') center/cover no-repeat}}")
    st.markdown("<style>" + bg + ".head{font-size:clamp(2rem,4.5vw,3.6rem);font-weight:800;line-height:1.12;text-shadow:0 3px 14px #000}"
                ".row{display:flex;flex-wrap:wrap;gap:12px;margin-top:16px}"
                ".pill{padding:8px 18px;border-radius:30px;background:rgba(4,38,30,.82);border:1px solid #5a9c8a;font-weight:600}"
                ".card{display:flex;gap:12px;align-items:center;padding:10px 18px;border-radius:12px;background:rgba(4,38,30,.82);"
                "border:1px solid #5a9c8a;font-size:1.6rem}.card b,.card small{display:block;font-size:1rem}</style>"
                "<div class='head'>Smarter Cooling.<br>Healthier Harvests.</div>"
                "<div class='row'><span class='pill'>☀️ Solar powered</span><span class='pill'>🤖 AI optimized</span>"
                "<span class='pill'>👈 Set inputs, then Run simulation</span></div>"
                f"<div class='row'>{cards}</div>"
                "<div style='position:fixed;right:16px;bottom:56px;font-size:12px;background:rgba(0,0,0,.6);padding:2px 8px;"
                "border-radius:8px'>Simulation · Illustration AI-generated</div>", unsafe_allow_html=True)
    st.stop()

with st.spinner("Training the model and simulating..."):
    X, y = make_data(p, 3000, 7)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    Xt, yt = make_data(p, 800, 99)
    results = {n: simulate(p, k, w, days) for n, k in zip(NAMES, ["ai", "thermo", "timer"])}

ai, th = results[NAMES[0]][0], results[NAMES[1]][0]
diff = th["Grid energy (kWh)"] - ai["Grid energy (kWh)"]
pct = abs(diff) / th["Grid energy (kWh)"] * 100 if th["Grid energy (kWh)"] else 0
a, b, c, d = st.columns(4)
a.metric("AI grid energy", f"{ai['Grid energy (kWh)']} kWh")
b.metric("Grid vs thermostat", f"{pct:.1f}% {'less' if diff >= 0 else 'more'}")
c.metric("Monthly " + ("saving" if diff >= 0 else "extra cost"), f"₹{abs(diff) / days * 30 * tariff:.0f}")
d.metric("AI minutes unsafe", ai["Minutes outside safe range"])
if ai["Minutes outside safe range"]:
    st.warning("The room left the safe range. Cooling may be too small for these conditions.")

hours = np.arange(DAY * days) / 6


def temp_chart(idx):
    df = pd.concat([pd.DataFrame({"Hour": hours, "Temp": r[idx], "Controller": n}) for n, r in results.items()])
    low, high = float(min(df.Temp.min(), p["lo"]) - 0.5), float(max(df.Temp.max(), p["hi"]) + 0.5)
    ys = alt.Scale(domain=[low, high], zero=False)
    xs = alt.Scale(domain=[0, 24 * days], nice=False)
    zone = alt.Chart(pd.DataFrame({"a": [p["lo"]], "b": [p["hi"]]})).mark_rect(color="#2ee6a8", opacity=0.10).encode(
        y=alt.Y("a:Q", scale=ys, title="°C"), y2="b:Q")
    suns = alt.Chart(pd.DataFrame({"s": [24 * k + 6 for k in range(days)], "e": [24 * k + 18 for k in range(days)]})
                     ).mark_rect(color="#ffc94d", opacity=0.12).encode(x=alt.X("s:Q", scale=xs, title="Hour"), x2="e:Q")
    base = alt.Chart(df).encode(x=alt.X("Hour:Q", scale=xs, title="Hour"), y=alt.Y("Temp:Q", scale=ys, title="°C"),
                                color=alt.Color("Controller:N", scale=COLORS, legend=alt.Legend(orient="top", title=None)))
    only_ai = alt.datum.Controller == NAMES[0]
    glow = base.transform_filter(only_ai).mark_line(strokeWidth=10, opacity=0.2)
    lines = base.mark_line().encode(
        strokeDash=alt.StrokeDash("Controller:N", scale=alt.Scale(domain=NAMES, range=[[1, 0], [7, 4], [2, 3]]), legend=None),
        strokeWidth=alt.condition(only_ai, alt.value(3.5), alt.value(1.8)),
        tooltip=["Controller", alt.Tooltip("Hour:Q", format=".1f"), alt.Tooltip("Temp:Q", format=".2f")])
    text = pd.DataFrame({"x": [0.3], "y": [p["lo"]], "t": [f"Safe zone {p['lo']:g}–{p['hi']:g}°C"]})
    label = alt.Chart(text).mark_text(align="left", dy=-9, color="#9ff5d4", fontSize=12).encode(
        x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="t:N")
    return (zone + suns + glow + lines + label).properties(height=340).interactive()


def bar_chart(keys):
    df = pd.DataFrame([{"Controller": n, "Type": k, "kWh": r[0][k]} for n, r in results.items() for k in keys])
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("Controller:N", title=None, sort=NAMES, axis=alt.Axis(labelAngle=0)), y="kWh:Q",
        color=alt.Color("Controller:N", scale=COLORS, legend=None), tooltip=["Controller", "kWh"]).properties(height=280)


ROOM = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 420 300'>
<ellipse cx='210' cy='262' rx='180' ry='24' fill='#000' opacity='.35'/><circle cx='362' cy='42' r='24' fill='#ffc94d'/>
<path d='M70 100L130 62H340L290 100Z' fill='#cfe9e4'/><path d='M290 100L340 62V215L290 255Z' fill='#6fa8a0'/>
<rect x='70' y='100' width='220' height='155' fill='#e8f7f4'/><rect x='92' y='122' width='110' height='133' fill='#12363a'/>
<g fill='#e63946'><circle cx='112' cy='222' r='11'/><circle cx='136' cy='222' r='11'/><circle cx='124' cy='204' r='11'/></g>
<g fill='#5cc96b'><circle cx='166' cy='222' r='13'/><circle cx='188' cy='224' r='10'/></g>
<g stroke='#9a6b3f' stroke-width='7'><path d='M96 237H198M96 178H198'/></g>
<g fill='#ffc94d'><circle cx='120' cy='164' r='10'/><circle cx='145' cy='164' r='10'/><circle cx='170' cy='164' r='10'/></g>
<rect x='218' y='132' width='54' height='123' rx='4' fill='#9ccfc7'/><circle cx='228' cy='195' r='4' fill='#12363a'/>
<path d='M128 88L162 68H298L268 88Z' fill='#1d4f91' stroke='#8fc3ff' stroke-width='2'/>
<path d='M162 88L196 68M198 88L232 68M232 88L266 68' stroke='#8fc3ff'/></svg>"""


def overview():
    res, room, veg, state = results[NAMES[0]]
    share = res["Solar used (kWh)"] / res["Total electricity (kWh)"] * 100 if res["Total electricity (kWh)"] else 0
    left, mid, right = st.columns([1, 1.4, 1.2])
    left.markdown(f'''<div class="tile"><b>Conditions at end of run</b><div class="two">
<div>Room<b>{room[-1]:.1f}°C</b></div><div>Vegetable<b>{veg[-1]:.1f}°C</b></div>
<div>Outside max<b>{p["tmax"]:.0f}°C</b></div><div>Stored<b>{p["mass"]:.0f} kg</b></div></div></div>
<div class="tile"><b>AI consumption</b><h2>{res["Total electricity (kWh)"]} kWh</h2>
<div class="bar"><i style="width:{share:.0f}%"></i></div>🟧 Solar {share:.0f}% &nbsp; 🟩 Grid {100 - share:.0f}%</div>''', unsafe_allow_html=True)
    notes = []
    if res["Minutes outside safe range"]:
        notes.append(f"🔴 Unsafe temperature for {res['Minutes outside safe range']} min")
    else:
        notes.append("🟢 Room stayed in the safe range")
    notes.append(f"🟡 Compressor switched {res['Compressor switches']} times (thermostat: {th['Compressor switches']})")
    left.markdown('<div class="tile"><b>Alerts</b>' + "".join(f'<div class="alert">{n}</div>' for n in notes) + "</div>", unsafe_allow_html=True)
    if os.path.exists("coldroom.jpg"):
        with open("coldroom.jpg", "rb") as f:
            src = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    else:
        src = "data:image/svg+xml;base64," + base64.b64encode(ROOM.encode()).decode()
    mid.markdown(f'''<div class="tile"><b>Cold room summary</b>
<img src="{src}" style="width:100%;border-radius:12px"><small>Illustration (AI-generated)</small>
<h3>{crop}</h3><div class="two"><div>Safe range<b>{p["lo"]:g}–{p["hi"]:g}°C</b></div><div>Solar panel<b>{p["pv"]:g} kW</b></div></div></div>''', unsafe_allow_html=True)
    use = np.array(state[:DAY]) * p["elec"]
    sun = np.minimum(use, [solar(p, i) for i in range(DAY)])
    df = pd.DataFrame({"Hour": np.tile(np.arange(24), 2), "Source": ["Solar"] * 24 + ["Grid"] * 24,
                       "kWh": np.r_[sun.reshape(24, 6).sum(1), (use - sun).reshape(24, 6).sum(1)] / 6})
    right.markdown("**AI site power (day 1)**")
    right.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X("Hour:O", axis=alt.Axis(values=[0, 6, 12, 18], labelAngle=0)), y="kWh:Q",
        color=alt.Color("Source:N", scale=alt.Scale(domain=["Solar", "Grid"], range=["#ffb627", "#2ee6a8"]),
                        legend=alt.Legend(orient="top"))).properties(height=240), width="stretch")
    right.markdown("**Grid energy comparison**")
    right.altair_chart(bar_chart(["Grid energy (kWh)"]).properties(height=190), width="stretch")


def compressor_clock():
    colors = ["#2ee6a8", "#ff7a7a", "#ffc94d"]

    def pt(rad, h, cx=250, cy=250):
        a = math.radians(h * 15 - 90)
        return f"{cx + rad * math.cos(a):.1f} {cy + rad * math.sin(a):.1f}"

    def arc(rad, a, b, color, width, cx=250, cy=250):
        b = min(b, a + 23.99)
        return (f"<path d='M{pt(rad, a, cx, cy)}A{rad} {rad} 0 {int(b - a > 12)} 1 {pt(rad, b, cx, cy)}' "
                f"fill='none' stroke='{color}' stroke-width='{width}' stroke-linecap='round'/>")

    g = f"<path d='M250 250L{pt(215, 6)}A215 215 0 0 1 {pt(215, 18)}Z' fill='#ffc94d' opacity='.13'/>"
    g += "".join(f"<text x='{pt(232, h).split()[0]}' y='{float(pt(232, h).split()[1]) + 5}' text-anchor='middle'>{h}h</text>"
                 for h in range(0, 24, 3))
    for k, (name, rad) in enumerate(zip(NAMES, [190, 150, 110])):
        state = results[name][3][:DAY]
        g += f"<circle cx='250' cy='250' r='{rad}' fill='none' stroke='#fff' stroke-opacity='.08' stroke-width='24'/>"
        start = None
        for i, on in enumerate(state + [0]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                g += arc(rad, start / 6 + 0.1, max(i / 6 - 0.1, start / 6 + 0.11), colors[k], 15)
                start = None
        hrs, y = sum(state) / 6, 100 + k * 150
        g += f"<circle cx='580' cy='{y}' r='52' fill='none' stroke='#fff' stroke-opacity='.1' stroke-width='11'/>"
        if hrs:
            g += arc(52, 0, hrs, colors[k], 11, 580, y)
        g += (f"<text x='580' y='{y + 8}' text-anchor='middle' style='font-size:24px;font-weight:700'>{hrs:.1f}h</text>"
              f"<text x='660' y='{y - 2}' style='font-size:18px;fill:{colors[k]}'>{name}</text>"
              f"<text x='660' y='{y + 22}'>ON in 24 h</text>")
    g += ("<text x='250' y='248' text-anchor='middle' style='font-size:28px;font-weight:700'>24h</text>"
          "<text x='250' y='270' text-anchor='middle'>day 1</text>")
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 860 500'>"
            "<style>text{font:14px sans-serif;fill:#eefaf6}</style>" + g + "</svg>")


t0, t1, t2, t3, t4 = st.tabs(["🏠 Overview", "⚡ Energy", "🌡️ Temperature", "🔁 Compressor", "🤖 ML model and data"])
with t0:
    overview()
with t1:
    energy_cols = st.columns(2)
    for col, key, pick, badge, note in [
            (energy_cols[0], "Grid energy (kWh)", min, "Lowest grid use", "Lower is better"),
            (energy_cols[1], "Solar used (kWh)", max, "Max solar use", "Higher is better")]:
        vals = {n: r[0][key] for n, r in results.items()}
        best = pick(vals.values())
        df = pd.DataFrame({"Controller": NAMES, "kWh": [vals[n] for n in NAMES],
                           "Text": [f"{vals[n]:g} kWh" for n in NAMES],
                           "Badge": [badge if vals[n] == best else "" for n in NAMES]})
        base = alt.Chart(df).encode(x=alt.X("Controller:N", title=None, sort=NAMES, axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("kWh:Q", scale=alt.Scale(domain=[0, max(max(vals.values()), 0.1) * 1.3])))
        color = alt.Color("Controller:N", scale=COLORS, legend=None)
        glow = base.mark_bar(size=92, opacity=0.18, cornerRadius=14).encode(color=color)
        bars = base.mark_bar(size=80, cornerRadiusTopLeft=10, cornerRadiusTopRight=10).encode(
            color=color, tooltip=["Controller", "kWh"])
        text = base.mark_text(dy=-12, fontSize=16, fontWeight="bold", color="#eefaf6").encode(text="Text:N")
        tag = base.mark_text(dy=-34, fontSize=13, color="#9ff5d4").encode(text="Badge:N")
        col.subheader(key)
        col.caption(note)
        col.altair_chart((glow + bars + text + tag).properties(height=360), width="stretch")
with t2:
    st.caption("Green band = safe range, yellow = solar hours (6–18). Scroll to zoom, drag to move.")
    st.subheader("Room temperature")
    st.altair_chart(temp_chart(1), width="stretch")
    st.subheader("Vegetable temperature")
    st.altair_chart(temp_chart(2), width="stretch")
with t3:
    st.subheader("When the compressor was ON (day 1)")
    clock = base64.b64encode(compressor_clock().encode()).decode()
    st.markdown(f'<div class="tile"><img src="data:image/svg+xml;base64,{clock}" style="width:100%">'
                '<small>Outer ring: AI · middle: thermostat · inner: solar timer · yellow half: solar hours (6–18)</small></div>',
                unsafe_allow_html=True)
with t4:
    model_err, naive_err = np.mean(np.abs(Xt @ w - yt)), np.mean(np.abs(yt))
    rows = ""
    for key in results[NAMES[0]][0]:
        vals = [results[n][0][key] for n in NAMES]
        tag = ""
        if key == "Grid energy (kWh)" and vals[0] == min(vals):
            tag = "Lowest"
        if key == "Solar used (kWh)" and vals[0] == max(vals):
            tag = "Highest"
        cells = "".join(f"<td{' class=ai' if i == 0 else ''}>{v:g}"
                        + (f" <span class='chip'>{tag}</span>" if i == 0 and tag else "") + "</td>"
                        for i, v in enumerate(vals))
        rows += f"<tr><td>{key}</td>{cells}</tr>"
    ratio = naive_err / max(model_err, 1e-9)
    st.markdown(f'''<style>
.cards{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}}
.cards .tile b{{display:block;font-size:2.2rem}}
.chip{{font-size:.75rem;padding:2px 9px;border-radius:12px;border:1px solid #2ee6a8;color:#2ee6a8}}
.res{{width:100%;border-collapse:collapse}}
.res th,.res td{{padding:10px 12px;border:1px solid rgba(255,255,255,.12);text-align:left}}
.res th{{background:rgba(255,255,255,.08)}}
.res .ai{{background:rgba(46,230,168,.13)}}
</style>
<div class="cards"><div class="tile" style="border-color:#2ee6a8">ML prediction error (10 min)
<b style="color:#2ee6a8">{model_err:.3f} °C</b><span class="chip">{ratio:.0f}x smaller error than guessing</span></div>
<div class="tile">'No change' guess error<b style="color:#ffaaa0">{naive_err:.3f} °C</b></div></div>
<div style="overflow-x:auto"><table class="res"><tr><th></th><th class="ai">🤖 {NAMES[0]}</th><th>🌡️ {NAMES[1]}</th>
<th>☀️ {NAMES[2]}</th></tr>{rows}</table></div>''', unsafe_allow_html=True)
    st.caption("All results are simulated, not measured in a real cold room.")
