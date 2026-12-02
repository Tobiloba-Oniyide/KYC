import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shop Customer Segments", page_icon="🛒", layout="wide")

# The same columns, in the same order, that the model was trained on in Colab
FEATURES = ["Income", "TotalSpending", "TotalPurchases", "TotalChildren"]

COLORS = ["#2F7D5B", "#B05F06"]

# The two groups: the one with the higher average spending is the high-value group
GROUPS = {
    "high": {
        "name": "High-value customers",
        "advice": "Higher income and much higher spending, with frequent purchases. Protect this group: offer loyalty rewards, early access to new and premium products, and personal recommendations. They buy for quality, so avoid heavy discounts.",
    },
    "budget": {
        "name": "Budget customers",
        "advice": "Lower income and low spending. Use discounts, coupons, multi-buy deals and value packs, and keep messages short and focused on savings. Small offers that raise the number of purchases can move them towards the high-value group.",
    },
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F4F7F5; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1100px; }
h1, h2, h3 { font-family: 'Bricolage Grotesque', sans-serif !important; color: #0F3D2E; }

.hero { background: #0F3D2E; color: white; border-radius: 20px; padding: 2.2rem 2.4rem; margin-bottom: 1.5rem; }
.hero h1 { color: white !important; font-size: 2.6rem; margin: 0 0 .4rem 0; font-weight: 800; }
.hero p { color: #BFDCCD; font-size: 1.1rem; margin: 0; max-width: 560px; }

.card { background: white; border-radius: 16px; padding: 1.4rem 1.6rem; border: 1px solid #DCE6E0; margin-bottom: 1rem; }
.result { border-left: 10px solid var(--c); }
.chip { display: inline-block; background: var(--c); color: white; border-radius: 99px; padding: .15rem .8rem; font-size: .85rem; font-weight: 700; }
.result h2 { font-size: 2rem; margin: .6rem 0 .4rem 0; }
.result p, .card p { color: #3D4F46; line-height: 1.6; margin: 0; }
.empty { color: #5A6B62; text-align: center; padding: 3rem 1rem; }
.empty h3 { margin-bottom: .3rem; }
.small { font-size: .95rem; color: #3D4F46; margin: .2rem 0; }
.selected { box-shadow: 0 0 0 3px var(--c); }

div[data-testid="stForm"] { background: white; border-radius: 16px; border: 1px solid #DCE6E0; padding: 1.4rem; }
.stButton button, div[data-testid="stFormSubmitButton"] button {
    background: #0F3D2E; color: white; border-radius: 10px; border: none; font-weight: 700; padding: .6rem 1.4rem; width: 100%;
}
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover { background: #2F7D5B; color: white; }
button[data-baseweb="tab"] { font-weight: 700; }

.banner { background: var(--c); color: white; border-radius: 20px; padding: 2.4rem 2.4rem; margin-bottom: 1.5rem; animation: pop .4s ease-out; }
.banner .label { font-size: 1.3rem; margin: 0; opacity: .9; }
.banner h2 { color: white !important; font-size: clamp(2.4rem, 7vw, 4.2rem); font-weight: 800; margin: .2rem 0 0 0; line-height: 1.1; }
@keyframes pop { from { transform: scale(.97); opacity: 0; } to { transform: scale(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .banner { animation: none; } }
.pie-row { display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap; }
.pie { width: 170px; height: 170px; flex-shrink: 0; }
.pie-number { font-family: 'Bricolage Grotesque', sans-serif; font-size: 8px; font-weight: 800; fill: #0F3D2E; }
.dot { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: .5rem; }
.you { background: #0F3D2E; color: white; border-radius: 99px; padding: .05rem .6rem; font-size: .8rem; font-weight: 700; margin-left: .3rem; }
.navbar { display: flex; align-items: center; gap: .6rem; margin-bottom: 1rem; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.15rem; color: #0F3D2E; }
.navbar .logo { background: #0F3D2E; color: white; border-radius: 10px; padding: .15rem .55rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


def build_segments(model, scaler):
    # Convert the scaled cluster centres back to real values (income, spending, ...)
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    high_id = int(centers["TotalSpending"].idxmax())  # the group that spends the most

    counts = np.bincount(model.labels_)  # how many customers are in each group

    segments = []
    for i in range(len(centers)):
        info = GROUPS["high"] if i == high_id else GROUPS["budget"]
        rank = 0 if i == high_id else 1  # 0 = high-value group, shown first
        segments.append({"id": i, "rank": rank, "name": info["name"], "advice": info["advice"], "means": centers.iloc[i], "count": int(counts[i])})
    return segments


def pie_html(segments, chosen_id):
    # A donut chart made from SVG circles: the customer's group is bold, the other is faded
    ordered = sorted(segments, key=lambda x: x["rank"])
    total = sum(x["count"] for x in ordered)
    circles = ""
    legend = ""
    start = 25  # start drawing at the top of the circle
    centre_text = ""
    for x in ordered:
        percent = x["count"] * 100 / total
        color = COLORS[x["rank"]]
        mine = x["id"] == chosen_id
        opacity = 1 if mine else 0.25
        circles += (
            f'<circle cx="21" cy="21" r="15.9155" fill="none" stroke="{color}" stroke-width="7" '
            f'stroke-dasharray="{percent:.2f} {100 - percent:.2f}" stroke-dashoffset="{start:.2f}" opacity="{opacity}"></circle>'
        )
        start -= percent
        tag = '<span class="you">You are here</span>' if mine else ""
        legend += (
            f'<p class="small"><span class="dot" style="background:{color}"></span>'
            f'<b>{x["name"]}</b>: {percent:.0f}% of customers ({x["count"]:,}) {tag}</p>'
        )
        if mine:
            centre_text = f'<text x="21" y="22" text-anchor="middle" class="pie-number">{percent:.0f}%</text>'

    return f"""
    <div class="card">
        <h3>Where you fit among our customers</h3>
        <div class="pie-row">
            <svg viewBox="0 0 42 42" class="pie" role="img" aria-label="Share of customers in each class">{circles}{centre_text}</svg>
            <div>{legend}</div>
        </div>
    </div>
    """


# ---------- Page ----------
st.markdown('<div class="navbar"><span class="logo">G7</span><span>Group 7</span></div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
        <h1>Which class do you belong to?</h1>
        <p>We’ll be pleased to tell you. Enter your details below.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("Model files not found. Put kmeans_model.pkl and scaler.pkl in the same folder as app.py.")
    st.stop()

segments = build_segments(model, scaler)

left, right = st.columns([1, 1.2], gap="large")

with left:
    with st.form("customer_form"):
        st.subheader("Customer details")
        income = st.number_input("Yearly income", min_value=0, value=50000, step=1000)
        spending = st.number_input(
            "Total spending", min_value=0, value=600, step=50,
            help="All product categories added together (wine, fruits, meat, fish, sweets, gold).",
        )
        purchases = st.number_input(
            "Total purchases", min_value=0, value=12, step=1,
            help="Web, catalog and store purchases added together.",
        )
        children = st.number_input(
            "Children at home", min_value=0, max_value=6, value=1, step=1,
            help="Kids and teenagers added together.",
        )
        submitted = st.form_submit_button("Find customer group")

with right:
    banner_slot = st.empty()  # the big display is filled in after the form is submitted
    if submitted:
        customer = pd.DataFrame([[income, spending, purchases, children]], columns=FEATURES)
        cluster = int(model.predict(scaler.transform(customer))[0])
        
        seg = segments[cluster]
        color = COLORS[seg["rank"]]

        # Big display screen
        banner_slot.markdown(
            f"""
            <div class="banner" style="--c:{color}">
                <p class="label">You’re in this class</p>
                <h2>{seg["name"]}</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Pie chart of the customer's class
        st.markdown(pie_html(segments, cluster), unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="card result" style="--c:{color}">
                <span class="chip">Group {seg["rank"] + 1}</span>
                <p style="margin-top:.6rem">{seg["advice"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**This customer compared with the group average**")
        cols = st.columns(4)
        values = [income, spending, purchases, children]
        for col, feature, value in zip(cols, FEATURES, values):
            average = seg["means"][feature]
            col.metric(feature, f"{value:,.0f}", f"{value - average:+,.0f} vs group", delta_color="off")
    else:
        st.markdown(
            """
            <div class="card empty">
                <h3>No customer yet</h3>
                <p>Fill in the details and select Find customer group.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
