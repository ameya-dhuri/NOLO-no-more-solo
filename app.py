import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="NOLO – No More Solo", page_icon="🤝", layout="wide")

@st.cache_resource
def load_assets():
    users = pd.read_csv("nolo_data/nolo_users.csv")
    venues = pd.read_csv("nolo_data/nolo_venues.csv")
    matcher = joblib.load("nolo_models/matcher_logreg.pkl")
    tribes = joblib.load("nolo_models/tribes_kmeans.pkl")
    demand = joblib.load("nolo_models/demand_ridge.pkl")
    safety = joblib.load("nolo_models/safety_layer.pkl")
    return users, venues, matcher, tribes, demand, safety

df_users, df_venues, clf_matcher, tribes_bundle, demand_bundle, safety_bundle = load_assets()

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

ICEBREAKERS = {
    "Food": ["What's your go-to order here? Always looking for hidden menu gems!", "Do you prefer filter coffee or masala chai after breakfast?"],
    "Religious": ["Do you visit this temple regularly, or is today a special occasion?", "Morning darshan is always so peaceful—what time do you usually arrive?"],
    "Entertainment": ["Have you seen the trailer or reviews yet? Hoping it lives up to the hype!", "Which classic movies or plays do you always recommend to friends?"],
    "Exercise": ["How long have you been doing this route? What pace feels comfortable today?", "Do you usually grab a quick refreshment nearby after wrapping up?"],
    "Games": ["Are you more into casual warm-up rounds or competitive strategy?", "Ready for a friendly match—shall we grab a table 10 mins early?"],
    "Workshops": ["What sparked your interest in signing up for this session?", "What books or topics have you been enjoying lately?"],
    "Travel": ["What is your favorite neighborhood memory or landmark along this stretch?", "Shall we plan a relaxed pace with a tea stop along the route?"],
    "Social": ["Always nice to share an evening cup of chai—do you prefer ginger or elaichi?", "What topics or stories are you hoping to swap today?"]
}

RISK_RULES = [
    ("whatsapp", 30, "asks to leave app"), ("photo", 35, "asks for photos"),
    ("my place", 45, "private-location request"), ("upi", 50, "financial/UPI request"),
    ("deposit", 45, "financial/UPI request"), ("private number", 30, "asks for private contact"),
    ("real date", 35, "intent mismatch (romantic push)"), ("cute", 25, "intent mismatch (romantic push)"),
    ("stupid", 30, "harassment / negative sentiment")
]

# Header & User Intent Bar
st.title("🤝 NOLO. No More Solo.")
st.caption("Activity-First AI Companionship Platform • Powered by Python Scikit-Learn Pipeline (24 Mumbai Locations × 32 Activities)")

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    demo_choice = st.selectbox("I am", ["Young Professional / Student", "Active Senior (60+)"])
    is_senior = 1 if "Senior" in demo_choice else 0
with col2:
    activities_list = sorted(df_users["activity_name"].unique())
    act_choice = st.selectbox("I want to do", activities_list)
with col3:
    locations_list = sorted(df_users["location_name"].unique())
    loc_choice = st.selectbox("Near", locations_list)
with col4:
    hour_choice = st.slider("Around (Hour)", 6, 22, 9)
with col5:
    intent_choice = st.selectbox("Looking for", ["Companionship only", "Open to dating"])
    intent_val = 0 if intent_choice == "Companionship only" else 1

# Construct active query user profile
loc_ref = df_users[df_users["location_name"] == loc_choice].iloc[0]
act_ref = df_users[df_users["activity_name"] == act_choice].iloc[0]
me = {
    "is_senior": is_senior, "activity_id": act_ref["activity_id"], "activity_name": act_choice,
    "category": act_ref["category"], "location_name": loc_choice,
    "latitude": loc_ref["latitude"], "longitude": loc_ref["longitude"],
    "preferred_hour": hour_choice, "intent": intent_val, "pace_score": 0.5
}

tabs = st.tabs(["🔥 Live Match Feed", "🧭 Contextual Pods & Tribes", "📈 Demand Hotspots", "📍 Meeting Planner", "🛡️ Safety & Trust Layer"])

# TAB 1: Logistic Regression Match Feed
with tabs[0]:
    st.subheader("Activity-First Match Feed (Logistic Regression Classifier)")
    st.caption("Scores 2,400 users by activity alignment, time window, Haversine distance, demographic fit, and intent safety.")

    feats_list = []
    for _, u in df_users.iterrows():
        same_act = 1.0 if u["activity_id"] == me["activity_id"] else 0.0
        t_diff = min(abs(u["preferred_hour"] - me["preferred_hour"]), 6) / 6.0
        dist = min(haversine_km(me["latitude"], me["longitude"], u["latitude"], u["longitude"]), 25.0) / 25.0
        same_demo = 1.0 if u["is_senior"] == me["is_senior"] else 0.0
        same_int = 1.0 if u["intent"] == me["intent"] else 0.0
        pace = 1.0 - abs(u["pace_score"] - me["pace_score"])
        feats_list.append([same_act, t_diff, dist, same_demo, same_int, pace])

    df_scored = df_users.copy()
    df_scored["match_score"] = clf_matcher.predict_proba(feats_list)[:, 1]
    top_matches = df_scored.sort_values("match_score", ascending=False).head(6)

    for _, row in top_matches.iterrows():
        d_km = haversine_km(me["latitude"], me["longitude"], row["latitude"], row["longitude"])
        c1, c2 = st.columns([1, 5])
        c1.metric("Match", f"{row['match_score']*100:.0f}%")
        c2.markdown(f"**{row['name']}** (`{row['demographic']}`)  \n{row['activity_name']} • **{row['location_name']}** ({d_km:.1f} km away) at **{row['preferred_hour']}:00**")
        st.divider()

# TAB 2: DBSCAN Contextual Pods & K-Means Interest Tribes
with tabs[1]:
    st.subheader("Contextual Micro-Pods (DBSCAN) & Interest Tribes (K-Means)")
    sub_act = df_users[df_users["activity_name"] == act_choice].copy()
    coords = np.column_stack([sub_act["latitude"]*111.0, sub_act["longitude"]*104.0, sub_act["preferred_hour"]*2.5])
    sub_act["pod_id"] = DBSCAN(eps=4.5, min_samples=2).fit_predict(coords)
    st.info(f"**DBSCAN Spatial-Temporal Clustering:** Found **{len(sub_act)}** users wanting *{act_choice}*, grouped into **{len(set(sub_act['pod_id'])) - (1 if -1 in sub_act['pod_id'].values else 0)}** active local pods.")

    # K-Means Tribe assignment
    km_model = tribes_bundle["model"]
    cat_enc = tribes_bundle["encoder"]
    me_vec = np.hstack([
        ((np.array([[me["latitude"], me["longitude"]]]) - df_users[["latitude", "longitude"]].mean().values) / df_users[["latitude", "longitude"]].std().values) * 1.2,
        ((np.array([[me["preferred_hour"]]]) - df_users[["preferred_hour"]].mean().values) / df_users[["preferred_hour"]].std().values) * 1.2,
        cat_enc.transform([[me["category"]]]) * 1.5
    ])
    my_tribe = km_model.predict(me_vec)[0]
    st.success(f"**K-Means Interest Tribe Assignment:** You belong to **Tribe #{my_tribe} ({loc_choice} {me['category']} Crew)**.")
    st.dataframe(sub_act[["user_id", "name", "demographic", "location_name", "preferred_hour", "pod_id"]].head(15), use_container_width=True)

# TAB 3: Harmonic Ridge Regression Demand Hotspots
with tabs[2]:
    st.subheader("Mumbai Demand Hotspots (Harmonic Ridge Regression • R² = 0.815)")
    day_type = st.radio("Day Type", ["Weekend", "Weekday"], horizontal=True)
    is_wknd = 1 if day_type == "Weekend" else 0

    loc_enc = demand_bundle["encoder"]
    reg_model = demand_bundle["model"]
    all_locs = sorted(df_users["location_name"].unique())
    loc_ohe = loc_enc.transform(pd.DataFrame({"location_name": all_locs}))
    t = 2 * np.pi * hour_choice / 24.0
    harm = np.tile([np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t), is_wknd], (len(all_locs), 1))
    X_pred = np.hstack([loc_ohe, harm, loc_ohe * is_wknd])

    df_hotspots = pd.DataFrame({"Neighborhood": all_locs, "Predicted_Requests_Per_Hr": reg_model.predict(X_pred)}).sort_values("Predicted_Requests_Per_Hr", ascending=False)
    st.bar_chart(df_hotspots.set_index("Neighborhood").head(12))

# TAB 4: Cost-Based Dynamic Logistics Optimizer & NLP Icebreakers
with tabs[3]:
    st.subheader("Dynamic Logistics Optimizer & NLP Conversation Starters")
    best_partner = top_matches.iloc[0]
    target_hr = int(round((me["preferred_hour"] + best_partner["preferred_hour"]) / 2.0))
    cand_venues = df_venues[df_venues["activity_id"] == me["activity_id"]].copy()

    rows = []
    for _, v in cand_venues.iterrows():
        da = haversine_km(me["latitude"], me["longitude"], v["latitude"], v["longitude"])
        db = haversine_km(best_partner["latitude"], best_partner["longitude"], v["latitude"], v["longitude"])
        peak = (v["peak_start_hour"] <= target_hr <= v["peak_end_hour"])
        cost = (da + db) + 0.5 * abs(da - db) + (0.0 if peak else 3.5) - (v["avg_rating"] - 4.0)
        rows.append({"Venue": v["venue_name"], "Area": v["location_name"], "Your Distance (km)": round(da, 2), f"{best_partner['name']} Distance (km)": round(db, 2), "In Peak Hours": peak, "Optimization Cost": round(cost, 2)})
    df_opt = pd.DataFrame(rows).sort_values("Optimization Cost")

    st.success(f"**Recommended Meetup for You & {best_partner['name']}:** **{df_opt.iloc[0]['Venue']}** at **{target_hr}:00**")
    st.dataframe(df_opt, use_container_width=True)
    st.markdown("### 💬 Context-Aware NLP Icebreakers")
    for tip in ICEBREAKERS.get(me["category"], ICEBREAKERS["Social"]):
        st.info(f"“{tip}”")

# TAB 5: Safety & Trust Layer
with tabs[4]:
    st.subheader("Safety & Trust Layer (TF-IDF + Isolation Forest + Intent Rules)")
    test_msg = st.text_area("Test a chat message before sending:", f"Forget {act_choice} at {loc_choice}, why don't you whatsapp me and send a photo first?")
    if st.button("Analyze Message Risk"):
        vec = safety_bundle["tfidf"].transform([test_msg])
        ml_prob = safety_bundle["safety_clf"].predict_proba(vec)[0, 1]
        iso_anom = 1 if safety_bundle["iso_forest"].predict(vec)[0] == -1 else 0
        rule_score, flags = 0, []
        for kw, w, lbl in RISK_RULES:
            if kw in test_msg.lower():
                if "intent mismatch" in lbl and intent_val == 1:
                    continue
                rule_score += w
                if lbl not in flags:
                    flags.append(lbl)
        if iso_anom and "behavioral text anomaly" not in flags:
            flags.append("behavioral text anomaly")
        risk = min(100, int(round(0.55 * (ml_prob * 100) + 0.45 * rule_score + (10 if iso_anom else 0))))
        if risk >= 45:
            st.error(f"🚨 **Risk Score: {risk}/100 — BLOCKED FOR REVIEW** | Flags: {', '.join(flags)}")
        else:
            st.success(f"✅ **Risk Score: {risk}/100 — SAFE TO SEND**")
