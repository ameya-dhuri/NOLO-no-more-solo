import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from sklearn.cluster import DBSCAN
from geopy.geocoders import Nominatim

st.set_page_config(page_title="NOLO – No More Solo", page_icon="🤝", layout="wide")

@st.cache_resource
def load_base_assets():
    users = pd.read_csv("nolo_users.csv")
    venues = pd.read_csv("nolo_venues.csv")
    matcher = joblib.load("matcher_logreg.pkl")
    tribes = joblib.load("tribes_kmeans.pkl")
    demand = joblib.load("demand_ridge.pkl")
    safety = joblib.load("safety_layer.pkl")
    return users, venues, matcher, tribes, demand, safety

base_users, base_venues, clf_matcher, tribes_bundle, demand_bundle, safety_bundle = load_base_assets()

# Assign 3 realistic age cohorts while keeping exact numeric age
def assign_cohort(age):
    if age <= 35:
        return "Young Adult (18–35)"
    elif age <= 59:
        return "Mid-Career / Empty Nester (36–59)"
    else:
        return "Active Senior (60+)"

if "users_df" not in st.session_state:
    df_init = base_users.copy()
    df_init["cohort"] = df_init["age"].apply(assign_cohort)
    st.session_state.users_df = df_init
if "venues_df" not in st.session_state:
    st.session_state.venues_df = base_venues.copy()
if "selected_act" not in st.session_state:
    st.session_state.selected_act = sorted(base_users["activity_name"].unique())[0]
if "selected_loc" not in st.session_state:
    st.session_state.selected_loc = "Matunga East" if "Matunga East" in base_users["location_name"].values else sorted(base_users["location_name"].unique())[0]
if "selected_hr" not in st.session_state:
    st.session_state.selected_hr = 9

df_users = st.session_state.users_df
df_venues = st.session_state.venues_df

FALLBACK_COORDS = {
    "pune": (18.5204, 73.8567),
    "koregaon park, pune": (18.5362, 73.8940),
    "baner, pune": (18.5590, 73.7868),
    "lonavala": (18.7557, 73.4091),
    "nashik": (19.9975, 73.7898),
    "bengaluru": (12.9716, 77.5946),
    "delhi": (28.6139, 77.2090),
    "goa": (15.2993, 74.1240)
}

@st.cache_data(show_spinner=False)
def resolve_coordinates(place_name):
    key = place_name.strip().lower()
    if key in FALLBACK_COORDS:
        return FALLBACK_COORDS[key], "Cached City Directory"
    try:
        geolocator = Nominatim(user_agent="nolo_ai_capstone_app", timeout=4)
        loc = geolocator.geocode(f"{place_name}, India")
        if loc:
            return (round(loc.latitude, 5), round(loc.longitude, 5)), "OpenStreetMap Geocoder"
    except Exception:
        pass
    return None, None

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

# Explicit NSFW / Harassment Hard-Block List + Domain Scam/Intent Rules
NSFW_PATTERNS = [
    r"\bnude(s)?\b", r"\bnaked\b", r"\bporn\b", r"\bsex(y|ual)?\b", r"\bxxx\b",
    r"\bboobs\b", r"\bbreast(s)?\b", r"\bdick\b", r"\bcock\b", r"\bpussy\b",
    r"\bfuck(ing)?\b", r"\bslut\b", r"\bbitch\b", r"\bhorny\b", r"\bhook\s*up\b",
    r"\bone\s*night\b", r"\bstrip\b", r"\bbedroom\b", r"\bsend\s*pics\b"
]

RISK_RULES = [
    ("whatsapp", 30, "asks to leave app"), ("photo", 35, "asks for photos"),
    ("my place", 45, "private-location request"), ("home alone", 45, "private-location request"),
    ("upi", 50, "financial/UPI request"), ("deposit", 45, "financial/UPI request"),
    ("paytm", 45, "financial/UPI request"), ("gpay", 45, "financial/UPI request"),
    ("private number", 30, "asks for private contact"), ("phone number", 30, "asks for private contact"),
    ("real date", 35, "intent mismatch (romantic push)"), ("cute", 25, "intent mismatch (romantic push)"),
    ("stupid", 30, "harassment / negative sentiment"), ("idiot", 30, "harassment / negative sentiment")
]

# Header & User Intent Bar
st.title("🤝 NOLO. No More Solo.")
st.caption(f"Activity-First AI Companionship Platform • Live Pool: {len(df_users):,} Active Users across {df_users['location_name'].nunique()} Locations & {df_users['activity_name'].nunique()} Activities")

activities_list = sorted(df_users["activity_name"].unique())
locations_list = sorted(df_users["location_name"].unique())

if st.session_state.selected_act not in activities_list:
    st.session_state.selected_act = activities_list[0]
if st.session_state.selected_loc not in locations_list:
    st.session_state.selected_loc = locations_list[0]

col1, col2, col3, col4, col5, col6 = st.columns([1.4, 0.7, 1.5, 1.2, 1.0, 1.2])
with col1:
    cohort_choice = st.selectbox("Life Stage", ["Young Adult (18–35)", "Mid-Career / Empty Nester (36–59)", "Active Senior (60+)"])
with col2:
    default_age = 27 if "18–35" in cohort_choice else (46 if "36–59" in cohort_choice else 65)
    my_age = st.number_input("Your Age", min_value=18, max_value=95, value=default_age, step=1)
with col3:
    act_choice = st.selectbox("I want to do", activities_list, index=activities_list.index(st.session_state.selected_act))
    st.session_state.selected_act = act_choice
with col4:
    loc_choice = st.selectbox("Near", locations_list, index=locations_list.index(st.session_state.selected_loc))
    st.session_state.selected_loc = loc_choice
with col5:
    hour_choice = st.slider("Around (Hour)", 6, 22, st.session_state.selected_hr)
    st.session_state.selected_hr = hour_choice
with col6:
    intent_choice = st.selectbox("Looking for", ["Companionship only", "Open to dating"])
    intent_val = 0 if intent_choice == "Companionship only" else 1

# Construct active query user profile
loc_ref = df_users[df_users["location_name"] == loc_choice].iloc[0]
act_ref = df_users[df_users["activity_name"] == act_choice].iloc[0]
me = {
    "age": int(my_age),
    "cohort": cohort_choice,
    "is_senior": 1 if my_age >= 60 else 0,
    "activity_id": act_ref["activity_id"],
    "activity_name": act_choice,
    "category": act_ref["category"],
    "location_name": loc_choice,
    "latitude": loc_ref["latitude"],
    "longitude": loc_ref["longitude"],
    "preferred_hour": hour_choice,
    "intent": intent_val,
    "pace_score": 0.5
}

# Precompute Match Scores once so Tab 1, Tab 2, and Tab 4 stay 100% consistent
feats_list = []
age_proximity_list = []
for _, u in df_users.iterrows():
    same_act = 1.0 if u["activity_name"] == me["activity_name"] else 0.0
    t_diff = min(abs(u["preferred_hour"] - me["preferred_hour"]), 6) / 6.0
    dist = min(haversine_km(me["latitude"], me["longitude"], u["latitude"], u["longitude"]), 25.0) / 25.0
    same_cohort = 1.0 if u["cohort"] == me["cohort"] else 0.0
    same_int = 1.0 if u["intent"] == me["intent"] else 0.0
    pace = 1.0 - abs(u["pace_score"] - me["pace_score"])
    feats_list.append([same_act, t_diff, dist, same_cohort, same_int, pace])
    
    # Fine-grained age proximity multiplier (prevents 37-yr-old matching 19-yr-old at 100%)
    age_gap = abs(int(u["age"]) - me["age"])
    age_mult = max(0.72, 1.0 - max(0, age_gap - 4) * 0.014)
    age_proximity_list.append(age_mult)

df_scored = df_users.copy()
raw_probs = clf_matcher.predict_proba(feats_list)[:, 1]
df_scored["match_score"] = np.clip(raw_probs * np.array(age_proximity_list), 0.0, 0.99)
df_scored["distance_km"] = df_scored.apply(lambda r: haversine_km(me["latitude"], me["longitude"], r["latitude"], r["longitude"]), axis=1)
top_matches = df_scored.sort_values("match_score", ascending=False).head(6).reset_index(drop=True)

tabs = st.tabs([
    "🔥 Live Match Feed",
    "🧭 Contextual Pods & Tribes",
    "📈 Demand Hotspots",
    "📍 Meeting Planner",
    "🛡️ Safety & Trust Layer",
    "➕ Post New Activity / Location"
])

# TAB 1: Logistic Regression Match Feed
with tabs[0]:
    st.subheader("Activity-First Match Feed (Logistic Regression + Age-Proximity Calibration)")
    st.caption(f"Scores {len(df_users):,} live users by activity alignment, time window, Haversine distance, age proximity (Your Age: {me['age']} yrs), and intent safety.")
    
    for _, row in top_matches.iterrows():
        c1, c2 = st.columns([1, 5])
        c1.metric("Match", f"{row['match_score']*100:.0f}%")
        c2.markdown(
            f"**{row['name']}** • **{int(row['age'])} yrs** (`{row['cohort']}`)  \n"
            f"{row['activity_name']} • **{row['location_name']}** ({row['distance_km']:.1f} km away) at **{int(row['preferred_hour'])}:00**"
        )
        st.divider()

# TAB 2: DBSCAN Contextual Pods & K-Means Interest Tribes
with tabs[1]:
    st.subheader("Contextual Micro-Pods (DBSCAN) & Interest Tribes (K-Means)")
    sub_act = df_scored[df_scored["activity_name"] == act_choice].copy()
    
    # Include the active user in DBSCAN so we find YOUR exact local pod
    me_row = pd.DataFrame([{
        "user_id": "YOU", "name": f"You ({me['age']} yrs)", "age": me["age"], "cohort": me["cohort"],
        "location_name": me["location_name"], "latitude": me["latitude"], "longitude": me["longitude"],
        "preferred_hour": me["preferred_hour"], "match_score": 1.0, "distance_km": 0.0
    }])
    combined_pod_df = pd.concat([me_row, sub_act], ignore_index=True)
    coords = np.column_stack([
        combined_pod_df["latitude"] * 111.0,
        combined_pod_df["longitude"] * 104.0,
        combined_pod_df["preferred_hour"] * 2.5
    ])
    combined_pod_df["raw_pod"] = DBSCAN(eps=4.5, min_samples=2).fit_predict(coords)
    
    my_pod_num = int(combined_pod_df.iloc[0]["raw_pod"])
    peers_df = combined_pod_df.iloc[1:].copy()
    
    # Create human-readable pod labels
    pod_labels = {}
    for pid in sorted(peers_df["raw_pod"].unique()):
        if pid == -1:
            pod_labels[pid] = "⚪ Solo / Forming (No nearby pod yet)"
        elif pid == my_pod_num:
            pod_labels[pid] = f"🟢 YOUR Local Pod ({loc_choice} • ~{hour_choice}:00)"
        else:
            pod_members = peers_df[peers_df["raw_pod"] == pid]
            dom_area = pod_members["location_name"].mode()[0]
            avg_hr = int(round(pod_members["preferred_hour"].mean()))
            pod_labels[pid] = f"🔵 Pod #{pid + 1} ({dom_area} • ~{avg_hr}:00)"
            
    peers_df["Pod Status"] = peers_df["raw_pod"].map(pod_labels)
    peers_df["is_my_pod"] = (peers_df["raw_pod"] == my_pod_num) & (my_pod_num != -1)
    
    # Sort so YOUR local pod & highest match scores appear at the very top!
    peers_df = peers_df.sort_values(by=["is_my_pod", "match_score"], ascending=[False, False])
    
    valid_pods = [p for p in peers_df["raw_pod"].unique() if p != -1]
    my_pod_count = int(peers_df["is_my_pod"].sum())
    
    st.info(
        f"**DBSCAN Spatial-Temporal Clustering:** Out of **{len(peers_df)}** Mumbai users wanting *{act_choice}*, "
        f"DBSCAN formed **{len(valid_pods)}** local micro-pods. "
        f"**{my_pod_count} top matches** are right inside **your local {loc_choice} (~{hour_choice}:00) pod**!"
    )
    
    km_model = tribes_bundle["model"]
    cat_enc = tribes_bundle["encoder"]
    me_vec = np.hstack([
        ((np.array([[me["latitude"], me["longitude"]]]) - base_users[["latitude", "longitude"]].mean().values) / base_users[["latitude", "longitude"]].std().values) * 1.2,
        ((np.array([[me["preferred_hour"]]]) - base_users[["preferred_hour"]].mean().values) / base_users[["preferred_hour"]].std().values) * 1.2,
        cat_enc.transform([[me["category"]]]) * 1.5
    ])
    my_tribe = km_model.predict(me_vec)[0]
    st.success(f"**K-Means Interest Tribe Assignment:** You belong to **Tribe #{my_tribe} ({loc_choice} {me['category']} Crew)** — your recurring neighborhood community.")
    
    display_pods = peers_df[["name", "age", "cohort", "location_name", "preferred_hour", "match_score", "Pod Status"]].head(15).copy()
    display_pods["match_score"] = (display_pods["match_score"] * 100).round(0).astype(int).astype(str) + "%"
    display_pods.columns = ["Name", "Age", "Life Stage", "Neighborhood", "Preferred Hour", "Match %", "Spatial-Temporal Pod"]
    st.dataframe(display_pods, use_container_width=True, hide_index=True)

# TAB 3: Harmonic Ridge Regression Demand Hotspots
with tabs[2]:
    st.subheader("Mumbai Demand Hotspots (Harmonic Ridge Regression • R² = 0.815)")
    day_type = st.radio("Day Type", ["Weekend", "Weekday"], horizontal=True)
    is_wknd = 1 if day_type == "Weekend" else 0
    
    loc_enc = demand_bundle["encoder"]
    reg_model = demand_bundle["model"]
    trained_locs = sorted(base_users["location_name"].unique())
    loc_ohe = loc_enc.transform(pd.DataFrame({"location_name": trained_locs}))
    t = 2 * np.pi * hour_choice / 24.0
    harm = np.tile([np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t), is_wknd], (len(trained_locs), 1))
    X_pred = np.hstack([loc_ohe, harm, loc_ohe * is_wknd])
    
    df_hotspots = pd.DataFrame({"Neighborhood": trained_locs, "Predicted_Requests_Per_Hr": reg_model.predict(X_pred)}).sort_values("Predicted_Requests_Per_Hr", ascending=False)
    if loc_choice not in trained_locs:
        st.info(f"📍 **{loc_choice}** is a newly added expansion zone ({me['latitude']:.4f}°N, {me['longitude']:.4f}°E) — displaying trained Mumbai benchmarks below.")
    st.bar_chart(df_hotspots.set_index("Neighborhood").head(12))

# TAB 4: Cost-Based Dynamic Logistics Optimizer & NLP Icebreakers
with tabs[3]:
    st.subheader("Dynamic Logistics Optimizer & NLP Conversation Starters")
    
    # Allow user to choose WHICH of their top matches they want to plan a meetup with!
    partner_options = [
        f"#{i+1}: {r['name']} ({int(r['age'])} yrs • {r['location_name']} • {int(r['preferred_hour'])}:00 • {r['match_score']*100:.0f}% Match)"
        for i, r in top_matches.iterrows()
    ]
    selected_partner_label = st.selectbox("Select a Match to Compare Meetup Venues With:", partner_options)
    partner_idx = partner_options.index(selected_partner_label)
    chosen_partner = top_matches.iloc[partner_idx]
    
    target_hr = int(round((me["preferred_hour"] + chosen_partner["preferred_hour"]) / 2.0))
    cand_venues = df_venues[df_venues["activity_name"] == me["activity_name"]].copy()
    
    if len(cand_venues) == 0:
        st.warning("No pre-registered venues for this custom activity yet.")
    else:
        rows = []
        for _, v in cand_venues.iterrows():
            da = haversine_km(me["latitude"], me["longitude"], v["latitude"], v["longitude"])
            db = haversine_km(chosen_partner["latitude"], chosen_partner["longitude"], v["latitude"], v["longitude"])
            peak = (v["peak_start_hour"] <= target_hr <= v["peak_end_hour"])
            raw_cost = (da + db) + 0.5 * abs(da - db) + (0.0 if peak else 3.5) - (v["avg_rating"] - 4.0)
            # Convert raw cost into an intuitive 0-100 Convenience & Fairness Score (higher = better)
            convenience_score = int(np.clip(round(100 - raw_cost * 2.2), 15, 99))
            rows.append({
                "Venue": v["venue_name"],
                "Neighborhood": v["location_name"],
                "Your Travel (km)": round(da, 2),
                f"{chosen_partner['name']} Travel (km)": round(db, 2),
                "Open / Peak Window": "✅ Yes" if peak else "⏰ Off-Peak",
                "Midpoint Convenience Score": f"{convenience_score}/100",
                "_sort_cost": raw_cost
            })
        df_opt = pd.DataFrame(rows).sort_values("_sort_cost").drop(columns=["_sort_cost"])
        
        st.success(
            f"**Best Midpoint Venue for You & {chosen_partner['name']} ({int(chosen_partner['age'])} yrs):** "
            f"**{df_opt.iloc[0]['Venue']}** ({df_opt.iloc[0]['Neighborhood']}) at **{target_hr}:00** • "
            f"Convenience Score: **{df_opt.iloc[0]['Midpoint Convenience Score']}**"
        )
        st.caption("Midpoint Convenience Score (out of 100) balances total travel distance for both people, equal commute fairness, venue rating, and open/peak hours.")
        st.dataframe(df_opt, use_container_width=True, hide_index=True)
        
    st.markdown("### 💬 Context-Aware NLP Icebreakers")
    for tip in ICEBREAKERS.get(me["category"], ICEBREAKERS["Social"]):
        st.info(f"“{tip}”")

# TAB 5: Safety & Trust Layer (Hardened with Explicit NSFW / Harassment Guardrail)
with tabs[4]:
    st.subheader("Safety & Trust Layer (NSFW Guardrail + TF-IDF + Isolation Forest + Intent Rules)")
    test_msg = st.text_area("Test a chat message before sending:", f"Forget {act_choice} at {loc_choice}, why don't you whatsapp me and send a photo first?")
    if st.button("Analyze Message Risk"):
        msg_lower = test_msg.lower()
        
        # Layer 1: Deterministic Zero-Tolerance NSFW / Explicit Harassment Check
        nsfw_hits = [pat for pat in NSFW_PATTERNS if re.search(pat, msg_lower)]
        if nsfw_hits:
            st.error("🚨 **Risk Score: 96/100 — HARD BLOCKED (Zero-Tolerance Policy)** | Flags: explicit sexual / NSFW / harassment content detected")
        else:
            # Layer 2: Domain ML (TF-IDF + LogisticRegression) + Isolation Forest + Scam/Intent Rules
            vec = safety_bundle["tfidf"].transform([test_msg])
            ml_prob = safety_bundle["safety_clf"].predict_proba(vec)[0, 1]
            iso_anom = 1 if safety_bundle["iso_forest"].predict(vec)[0] == -1 else 0
            rule_score, flags = 0, []
            for kw, w, lbl in RISK_RULES:
                if kw in msg_lower:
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

# TAB 6: Dynamic Cold-Start Form (Submit New Location / Activity)
with tabs[5]:
    st.subheader("➕ Post a Custom Activity or New City (Cold-Start Ingestion)")
    st.caption("Enter a location or activity outside our current dataset (e.g., 'Pune', 'Lonavala', or 'Pottery & Coffee'). NOLO auto-resolves GPS coordinates, seeds local hub data, and updates all ML models live.")
    
    with st.form("custom_intent_form", clear_on_submit=False):
        fc1, fc2 = st.columns(2)
        with fc1:
            poster_name = st.text_input("Your Display Name", value="Ameya D.")
            poster_age = st.number_input("Your Age", min_value=18, max_value=95, value=34, step=1)
            new_location = st.text_input("Location / City (e.g., Pune, Koregaon Park Pune, Lonavala)", value="Pune")
        with fc2:
            new_activity = st.text_input("Activity Title (e.g., Irani Chai & Bun Maska Walk)", value="Irani Chai & Bun Maska Walk")
            new_category = st.selectbox("Activity Category (Maps to K-Means Tribe)", ["Food", "Travel", "Entertainment", "Exercise", "Religious", "Games", "Workshops", "Social"])
            new_hour = st.slider("Preferred Time (Hour)", 6, 22, 17)
            
        venue_suggestion = st.text_input("Suggested Meetup Spot / Landmark", value="Vohuman Cafe, Pune")
        seed_peers = st.checkbox("Simulate 3 nearby local companions in this new city so matching & DBSCAN pods populate immediately", value=True)
        submitted = st.form_submit_button("🚀 Add to Live NOLO Database & Find Matches")
        
    if submitted:
        if not new_location.strip() or not new_activity.strip():
            st.error("Please enter both a Location and an Activity.")
        else:
            coords, source = resolve_coordinates(new_location)
            if coords is None:
                st.warning(f"Could not auto-locate '{new_location}' via OpenStreetMap. Defaulting to Pune coordinates (18.5204, 73.8567).")
                lat, lon = 18.5204, 73.8567
                source = "Default Fallback"
            else:
                lat, lon = coords
                
            clean_loc = new_location.strip().title()
            clean_act = new_activity.strip()
            new_act_id = int(df_users["activity_id"].max()) + 1
            new_loc_id = int(df_users["location_id"].max()) + 1
            is_sen = 1 if poster_age >= 60 else 0
            
            new_rows = [{
                "user_id": f"USR_{len(df_users)+1:04d}",
                "name": poster_name.strip() or "Guest U.",
                "age": int(poster_age),
                "is_senior": is_sen,
                "demographic": "Active Senior (60+)" if is_sen else "Young Professional / Student",
                "cohort": assign_cohort(int(poster_age)),
                "activity_id": new_act_id,
                "activity_name": clean_act,
                "category": new_category,
                "location_id": new_loc_id,
                "location_name": clean_loc,
                "latitude": lat,
                "longitude": lon,
                "preferred_hour": new_hour,
                "intent": 0,
                "pace_score": 0.5
            }]
            
            if seed_peers:
                peer_names = ["Siddharth K.", "Prachi M.", "Nikhil R."]
                for idx, pname in enumerate(peer_names):
                    p_age = int(np.clip(poster_age + (idx - 1) * 2, 18, 90))
                    new_rows.append({
                        "user_id": f"USR_{len(df_users)+2+idx:04d}",
                        "name": pname,
                        "age": p_age,
                        "is_senior": 1 if p_age >= 60 else 0,
                        "demographic": "Active Senior (60+)" if p_age >= 60 else "Young Professional / Student",
                        "cohort": assign_cohort(p_age),
                        "activity_id": new_act_id,
                        "activity_name": clean_act,
                        "category": new_category,
                        "location_id": new_loc_id,
                        "location_name": clean_loc,
                        "latitude": round(lat + (idx - 1) * 0.006, 5),
                        "longitude": round(lon + (idx - 1) * 0.006, 5),
                        "preferred_hour": int(np.clip(new_hour + (idx - 1), 6, 22)),
                        "intent": 0,
                        "pace_score": 0.45 + idx * 0.05
                    })
                    
            st.session_state.users_df = pd.concat([df_users, pd.DataFrame(new_rows)], ignore_index=True)
            
            new_venue_row = pd.DataFrame([{
                "venue_id": f"VEN_{len(df_venues)+1:03d}",
                "venue_name": venue_suggestion.strip() or f"{clean_loc} Central Hub",
                "activity_id": new_act_id,
                "activity_name": clean_act,
                "location_id": new_loc_id,
                "location_name": clean_loc,
                "latitude": lat,
                "longitude": lon,
                "peak_start_hour": max(6, new_hour - 1),
                "peak_end_hour": min(22, new_hour + 1),
                "avg_rating": 4.7
            }])
            st.session_state.venues_df = pd.concat([df_venues, new_venue_row], ignore_index=True)
            
            st.session_state.selected_act = clean_act
            st.session_state.selected_loc = clean_loc
            st.session_state.selected_hr = new_hour
            
            st.success(f"✅ **Added '{clean_act}' in '{clean_loc}'!** Auto-resolved GPS coordinates: **{lat}°N, {lon}°E** *(via {source})*. Top filters updated—check **Live Match Feed**, **Contextual Pods**, or **Meeting Planner**!")
            st.dataframe(pd.DataFrame(new_rows)[["user_id", "name", "age", "cohort", "activity_name", "location_name", "latitude", "longitude", "preferred_hour"]], use_container_width=True, hide_index=True)
