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
if "registered_user" not in st.session_state:
    st.session_state.registered_user = None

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

# ==============================================================================
# VIEW 1: INDIVIDUAL USER REGISTRATION / ONBOARDING SCREEN
# ==============================================================================
if st.session_state.registered_user is None:
    st.title("🤝 NOLO. No More Solo.")
    st.markdown("#### Activity-First AI Companionship Platform • Register Your Profile to Find Local Matches")
    st.caption("Connect with verified neighbors in Mumbai (or add your own city & activity) for safe, interest-led meetups—from morning temple visits and breakfast walks to board games and book clubs.")
    
    st.divider()
    
    with st.form("user_registration_form"):
        st.subheader("📝 Create Your Member Profile")
        c1, c2 = st.columns(2)
        with c1:
            reg_name = st.text_input("Full Name / Display Name", placeholder="e.g., Ameya Deshmukh")
            reg_age = st.number_input("Your Age", min_value=18, max_value=95, value=32, step=1)
            
            loc_mode = st.radio("Select Location Mode", ["Choose from 24 Mumbai Neighborhoods", "Enter a Custom City / Area (e.g., Pune)"], horizontal=True)
            if loc_mode == "Choose from 24 Mumbai Neighborhoods":
                reg_loc = st.selectbox("Your Neighborhood", sorted(df_users["location_name"].unique()), index=sorted(df_users["location_name"].unique()).index("Chembur") if "Chembur" in df_users["location_name"].values else 0)
                custom_loc_text = ""
            else:
                custom_loc_text = st.text_input("Enter City or Area", placeholder="e.g., Koregaon Park, Pune")
                reg_loc = ""
                
        with c2:
            act_mode = st.radio("Select Activity Mode", ["Choose from 32 Curated Activities", "Propose a Custom Activity"], horizontal=True)
            if act_mode == "Choose from 32 Curated Activities":
                reg_act = st.selectbox("Primary Activity Interest", sorted(df_users["activity_name"].unique()))
                custom_act_text = ""
                reg_cat = df_users[df_users["activity_name"] == reg_act].iloc[0]["category"]
            else:
                custom_act_text = st.text_input("Custom Activity Name", placeholder="e.g., Irani Chai & Heritage Walk")
                reg_cat = st.selectbox("Activity Category", ["Food", "Travel", "Entertainment", "Exercise", "Religious", "Games", "Workshops", "Social"])
                reg_act = ""
                
            reg_hour = st.slider("Preferred Meetup Time (Hour of Day)", 6, 22, 9)
            pace_label = st.select_slider("Activity Pace / Energy", options=["Relaxed", "Moderate", "Brisk"], value="Moderate")
            reg_intent = st.selectbox("Connection Intent", ["Companionship only", "Open to dating"])
            
        col_btn1, col_btn2 = st.columns([2, 1])
        with col_btn1:
            submit_reg = st.form_submit_button("🚀 Register & View My AI Matches", use_container_width=True, type="primary")
        with col_btn2:
            quick_demo = st.form_submit_button("⚡ Quick Demo (Skip Form)", use_container_width=True)

    if quick_demo:
        loc_meta = df_users[df_users["location_name"] == "Matunga East"].iloc[0]
        act_meta = df_users[df_users["activity_name"] == "South Indian Breakfast (Dosa/Idli)"].iloc[0]
        st.session_state.registered_user = {
            "user_id": "USR_GUEST", "name": "Guest Explorer", "age": 30,
            "cohort": assign_cohort(30), "is_senior": 0,
            "activity_id": int(act_meta["activity_id"]), "activity_name": act_meta["activity_name"],
            "category": act_meta["category"], "location_name": "Matunga East",
            "latitude": float(loc_meta["latitude"]), "longitude": float(loc_meta["longitude"]),
            "preferred_hour": 9, "intent": 0, "pace_score": 0.5
        }
        st.rerun()

    if submit_reg:
        final_name = reg_name.strip() or "Member U."
        final_loc = custom_loc_text.strip().title() if loc_mode != "Choose from 24 Mumbai Neighborhoods" else reg_loc
        final_act = custom_act_text.strip() if act_mode != "Choose from 32 Curated Activities" else reg_act
        
        if not final_loc or not final_act:
            st.error("Please enter both a Location and an Activity Interest to register.")
        else:
            # Resolve coordinates
            if final_loc in df_users["location_name"].values:
                l_row = df_users[df_users["location_name"] == final_loc].iloc[0]
                lat, lon, loc_id = float(l_row["latitude"]), float(l_row["longitude"]), int(l_row["location_id"])
            else:
                coords, _ = resolve_coordinates(final_loc)
                lat, lon = coords if coords else (18.5204, 73.8567)
                loc_id = int(df_users["location_id"].max()) + 1
                
            # Resolve activity ID
            if final_act in df_users["activity_name"].values:
                a_row = df_users[df_users["activity_name"] == final_act].iloc[0]
                act_id, final_cat = int(a_row["activity_id"]), a_row["category"]
            else:
                act_id, final_cat = int(df_users["activity_id"].max()) + 1, reg_cat
                
            pace_val = 0.25 if pace_label == "Relaxed" else (0.5 if pace_label == "Moderate" else 0.85)
            intent_val = 0 if reg_intent == "Companionship only" else 1
            is_sen = 1 if reg_age >= 60 else 0
            new_uid = f"USR_{len(df_users)+1:04d}"
            
            profile = {
                "user_id": new_uid,
                "name": final_name,
                "age": int(reg_age),
                "is_senior": is_sen,
                "demographic": "Active Senior (60+)" if is_sen else "Young Professional / Student",
                "cohort": assign_cohort(int(reg_age)),
                "activity_id": act_id,
                "activity_name": final_act,
                "category": final_cat,
                "location_id": loc_id,
                "location_name": final_loc,
                "latitude": lat,
                "longitude": lon,
                "preferred_hour": int(reg_hour),
                "intent": intent_val,
                "pace_score": pace_val
            }
            
            # Append newly registered user to the live pool (excluding self when matching)
            new_entries = [profile]
            # If user entered a brand-new city/activity, seed 3 local peers so matching & pods populate
            if final_loc not in base_users["location_name"].values or final_act not in base_users["activity_name"].values:
                for idx, pname in enumerate(["Siddharth K.", "Prachi M.", "Nikhil R."]):
                    p_age = int(np.clip(reg_age + (idx - 1) * 2, 18, 90))
                    new_entries.append({
                        "user_id": f"USR_{len(df_users)+2+idx:04d}",
                        "name": pname, "age": p_age, "is_senior": 1 if p_age >= 60 else 0,
                        "demographic": "Active Senior (60+)" if p_age >= 60 else "Young Professional / Student",
                        "cohort": assign_cohort(p_age), "activity_id": act_id, "activity_name": final_act,
                        "category": final_cat, "location_id": loc_id, "location_name": final_loc,
                        "latitude": round(lat + (idx - 1) * 0.005, 5),
                        "longitude": round(lon + (idx - 1) * 0.005, 5),
                        "preferred_hour": int(np.clip(reg_hour + (idx - 1), 6, 22)),
                        "intent": intent_val, "pace_score": pace_val
                    })
                # Also add a default venue if custom activity
                if final_act not in df_venues["activity_name"].values:
                    v_row = pd.DataFrame([{
                        "venue_id": f"VEN_{len(df_venues)+1:03d}",
                        "venue_name": f"{final_loc} Central Meetup Hub",
                        "activity_id": act_id, "activity_name": final_act,
                        "location_id": loc_id, "location_name": final_loc,
                        "latitude": lat, "longitude": lon,
                        "peak_start_hour": max(6, reg_hour - 1),
                        "peak_end_hour": min(22, reg_hour + 1),
                        "avg_rating": 4.7
                    }])
                    st.session_state.venues_df = pd.concat([df_venues, v_row], ignore_index=True)
                    
            st.session_state.users_df = pd.concat([df_users, pd.DataFrame(new_entries)], ignore_index=True)
            st.session_state.registered_user = profile
            st.rerun()

# ==============================================================================
# VIEW 2: PERSONALIZED AI MATCHING & DISCOVERY DASHBOARD (POST-REGISTRATION)
# ==============================================================================
else:
    me = st.session_state.registered_user
    
    # Top Profile Banner with Logout / Edit Registration button
    head_c1, head_c2 = st.columns([4, 1])
    with head_c1:
        st.title("🤝 NOLO. No More Solo.")
        st.success(
            f"👤 **Registered Profile:** **{me['name']}** (`{me['user_id']}`) • **{me['age']} yrs** (`{me['cohort']}`) • "
            f"Base: **{me['location_name']}** • Mode: **{'Companionship only' if me['intent']==0 else 'Open to dating'}**"
        )
    with head_c2:
        st.write("")
        st.write("")
        if st.button("🔄 Switch / Register New User", use_container_width=True):
            st.session_state.registered_user = None
            st.rerun()

    # Allow registered user to explore other activities/times while keeping their registered profile
    activities_list = sorted(df_users["activity_name"].unique())
    locations_list = sorted(df_users["location_name"].unique())
    
    f1, f2, f3, f4 = st.columns([1.6, 1.4, 1.0, 1.2])
    with f1:
        act_choice = st.selectbox("Activity You Want to Do", activities_list, index=activities_list.index(me["activity_name"]))
    with f2:
        loc_choice = st.selectbox("Preferred Neighborhood", locations_list, index=locations_list.index(me["location_name"]))
    with f3:
        hour_choice = st.slider("Around (Hour)", 6, 22, int(me["preferred_hour"]))
    with f4:
        intent_choice = st.selectbox("Connection Intent", ["Companionship only", "Open to dating"], index=int(me["intent"]))
        intent_val = 0 if intent_choice == "Companionship only" else 1

    loc_ref = df_users[df_users["location_name"] == loc_choice].iloc[0]
    act_ref = df_users[df_users["activity_name"] == act_choice].iloc[0]
    active_query = {
        **me,
        "activity_id": int(act_ref["activity_id"]),
        "activity_name": act_choice,
        "category": act_ref["category"],
        "location_name": loc_choice,
        "latitude": float(loc_ref["latitude"]),
        "longitude": float(loc_ref["longitude"]),
        "preferred_hour": hour_choice,
        "intent": intent_val
    }

    # Exclude the registered user's own ID from candidate pool
    candidates_df = df_users[df_users["user_id"] != me["user_id"]].copy()

    feats_list, age_proximity_list = [], []
    for _, u in candidates_df.iterrows():
        same_act = 1.0 if u["activity_name"] == active_query["activity_name"] else 0.0
        t_diff = min(abs(u["preferred_hour"] - active_query["preferred_hour"]), 6) / 6.0
        dist = min(haversine_km(active_query["latitude"], active_query["longitude"], u["latitude"], u["longitude"]), 25.0) / 25.0
        same_cohort = 1.0 if u["cohort"] == active_query["cohort"] else 0.0
        same_int = 1.0 if u["intent"] == active_query["intent"] else 0.0
        pace = 1.0 - abs(u["pace_score"] - active_query["pace_score"])
        feats_list.append([same_act, t_diff, dist, same_cohort, same_int, pace])
        
        age_gap = abs(int(u["age"]) - active_query["age"])
        age_proximity_list.append(max(0.72, 1.0 - max(0, age_gap - 4) * 0.014))

    candidates_df["match_score"] = np.clip(clf_matcher.predict_proba(feats_list)[:, 1] * np.array(age_proximity_list), 0.0, 0.99)
    candidates_df["distance_km"] = candidates_df.apply(lambda r: haversine_km(active_query["latitude"], active_query["longitude"], r["latitude"], r["longitude"]), axis=1)
    top_matches = candidates_df.sort_values("match_score", ascending=False).head(6).reset_index(drop=True)

    tabs = st.tabs([
        "🔥 My Live Match Feed",
        "🧭 My Contextual Pods & Tribe",
        "📈 Demand Hotspots",
        "📍 Meeting Planner",
        "🛡️ Safety & Trust Layer"
    ])

    # TAB 1: Personalized Match Feed
    with tabs[0]:
        st.subheader(f"Top Activity Matches for {me['name']} ({me['age']} yrs)")
        st.caption(f"Ranked by Logistic Regression across activity alignment, time window (~{hour_choice}:00), proximity to {loc_choice}, age fit, and intent safety.")
        for _, row in top_matches.iterrows():
            c1, c2 = st.columns([1, 5])
            c1.metric("Match", f"{row['match_score']*100:.0f}%")
            c2.markdown(
                f"**{row['name']}** • **{int(row['age'])} yrs** (`{row['cohort']}`)  \n"
                f"{row['activity_name']} • **{row['location_name']}** ({row['distance_km']:.1f} km away) at **{int(row['preferred_hour'])}:00**"
            )
            st.divider()

    # TAB 2: DBSCAN Contextual Pods & K-Means Tribes
    with tabs[1]:
        st.subheader("Contextual Micro-Pods (DBSCAN) & Interest Tribe (K-Means)")
        sub_act = candidates_df[candidates_df["activity_name"] == act_choice].copy()
        me_row = pd.DataFrame([{
            "user_id": me["user_id"], "name": f"{me['name']} (You)", "age": me["age"], "cohort": me["cohort"],
            "location_name": active_query["location_name"], "latitude": active_query["latitude"],
            "longitude": active_query["longitude"], "preferred_hour": active_query["preferred_hour"],
            "match_score": 1.0, "distance_km": 0.0
        }])
        combined_pod_df = pd.concat([me_row, sub_act], ignore_index=True)
        coords = np.column_stack([
            combined_pod_df["latitude"] * 111.0,
            combined_pod_df["longitude"] * 104.0,
            combined_pod_df["preferred_hour"] * 2.5
        ])
        # Tighter eps=2.8 forms genuine 4-8 person hyper-local micro-pods instead of one giant cluster
        combined_pod_df["raw_pod"] = DBSCAN(eps=2.8, min_samples=2).fit_predict(coords)
        
        my_pod_num = int(combined_pod_df.iloc[0]["raw_pod"])
        peers_df = combined_pod_df.iloc[1:].copy()
        
        valid_pods = sorted([p for p in peers_df["raw_pod"].unique() if p != -1])
        my_pod_peers = peers_df[(peers_df["raw_pod"] == my_pod_num) & (my_pod_num != -1)].sort_values("match_score", ascending=False)
        
        st.info(
            f"**DBSCAN Spatial-Temporal Clustering:** Found **{len(peers_df)}** members wanting *{act_choice}*, "
            f"grouped into **{len(valid_pods)}** hyper-local micro-pods (**{len(my_pod_peers)} members** in your immediate {loc_choice} ~{hour_choice}:00 pod)."
        )
        
        km_model = tribes_bundle["model"]
        cat_enc = tribes_bundle["encoder"]
        me_vec = np.hstack([
            ((np.array([[active_query["latitude"], active_query["longitude"]]]) - base_users[["latitude", "longitude"]].mean().values) / base_users[["latitude", "longitude"]].std().values) * 1.2,
            ((np.array([[active_query["preferred_hour"]]]) - base_users[["preferred_hour"]].mean().values) / base_users[["preferred_hour"]].std().values) * 1.2,
            cat_enc.transform([[active_query["category"]]]) * 1.5
        ])
        my_tribe = km_model.predict(me_vec)[0]
        st.success(f"**K-Means Interest Tribe Assignment:** You belong to **Tribe #{my_tribe} ({loc_choice} {active_query['category']} Crew)**.")
        
        # Section 1: Your Immediate Micro-Pod (No redundant pod-name column!)
        st.markdown(f"#### 🟢 Your Active Micro-Pod ({loc_choice} • ~{hour_choice}:00)")
        if len(my_pod_peers) == 0:
            st.warning("No dense group pod within ~2.5 km right now—check nearby pods below or connect 1-on-1 from your Match Feed.")
        else:
            df_my_pod = my_pod_peers[["name", "age", "cohort", "location_name", "distance_km", "preferred_hour", "match_score"]].head(8).copy()
            df_my_pod["distance_km"] = df_my_pod["distance_km"].round(1).astype(str) + " km"
            df_my_pod["preferred_hour"] = df_my_pod["preferred_hour"].astype(int).astype(str) + ":00"
            df_my_pod["match_score"] = (df_my_pod["match_score"] * 100).round(0).astype(int).astype(str) + "%"
            df_my_pod.columns = ["Name", "Age", "Life Stage", "Neighborhood", "Distance", "Time", "Match %"]
            st.dataframe(df_my_pod, use_container_width=True, hide_index=True)

        # Section 2: Other Active Pods Across Mumbai (Shows how DBSCAN separates neighborhoods/times)
        other_pods = [p for p in valid_pods if p != my_pod_num]
        if other_pods:
            with st.expander(f"🔵 Explore {len(other_pods)} Other Active Mumbai Pods for '{act_choice}'"):
                pod_summaries = []
                for idx, pid in enumerate(other_pods, start=1):
                    grp = peers_df[peers_df["raw_pod"] == pid]
                    dom_area = grp["location_name"].mode()[0]
                    avg_hr = int(round(grp["preferred_hour"].mean()))
                    avg_dist = round(grp["distance_km"].mean(), 1)
                    sample_names = ", ".join(grp.sort_values("match_score", ascending=False)["name"].head(3).tolist())
                    pod_summaries.append({
                        "Pod": f"Pod #{idx}",
                        "Primary Hub": dom_area,
                        "Peak Window": f"~{avg_hr}:00",
                        "Members": len(grp),
                        "Avg Distance from You": f"{avg_dist} km",
                        "Top Members": sample_names
                    })
                st.dataframe(pd.DataFrame(pod_summaries), use_container_width=True, hide_index=True)

    # TAB 3: Demand Hotspots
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
        st.bar_chart(df_hotspots.set_index("Neighborhood").head(12))

    # TAB 4: Meeting Planner with Match Selector
    with tabs[3]:
        st.subheader("Dynamic Logistics Optimizer & NLP Conversation Starters")
        partner_options = [
            f"#{i+1}: {r['name']} ({int(r['age'])} yrs • {r['location_name']} • {int(r['preferred_hour'])}:00 • {r['match_score']*100:.0f}% Match)"
            for i, r in top_matches.iterrows()
        ]
        selected_partner_label = st.selectbox("Select a Match to Compare Meetup Venues With:", partner_options)
        chosen_partner = top_matches.iloc[partner_options.index(selected_partner_label)]
        
        target_hr = int(round((active_query["preferred_hour"] + chosen_partner["preferred_hour"]) / 2.0))
        cand_venues = df_venues[df_venues["activity_name"] == active_query["activity_name"]].copy()
        
        if len(cand_venues) == 0:
            st.warning("No pre-registered venues for this custom activity yet.")
        else:
            rows = []
            for _, v in cand_venues.iterrows():
                da = haversine_km(active_query["latitude"], active_query["longitude"], v["latitude"], v["longitude"])
                db = haversine_km(chosen_partner["latitude"], chosen_partner["longitude"], v["latitude"], v["longitude"])
                peak = (v["peak_start_hour"] <= target_hr <= v["peak_end_hour"])
                raw_cost = (da + db) + 0.5 * abs(da - db) + (0.0 if peak else 3.5) - (v["avg_rating"] - 4.0)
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
                f"**Best Midpoint Venue for {me['name']} & {chosen_partner['name']} ({int(chosen_partner['age'])} yrs):** "
                f"**{df_opt.iloc[0]['Venue']}** ({df_opt.iloc[0]['Neighborhood']}) at **{target_hr}:00** • "
                f"Convenience Score: **{df_opt.iloc[0]['Midpoint Convenience Score']}**"
            )
            st.caption("Midpoint Convenience Score (out of 100) balances total travel distance, equal commute fairness, venue rating, and open/peak hours.")
            st.dataframe(df_opt, use_container_width=True, hide_index=True)
            
        st.markdown("### 💬 Context-Aware NLP Icebreakers")
        for tip in ICEBREAKERS.get(active_query["category"], ICEBREAKERS["Social"]):
            st.info(f"“{tip}”")

    # TAB 5: Safety & Trust Layer
    with tabs[4]:
        st.subheader("Safety & Trust Layer (NSFW Guardrail + TF-IDF + Isolation Forest + Intent Rules)")
        test_msg = st.text_area("Test a chat message before sending:", f"Forget {act_choice} at {loc_choice}, why don't you whatsapp me and send a photo first?")
        if st.button("Analyze Message Risk"):
            msg_lower = test_msg.lower()
            nsfw_hits = [pat for pat in NSFW_PATTERNS if re.search(pat, msg_lower)]
            if nsfw_hits:
                st.error("🚨 **Risk Score: 96/100 — HARD BLOCKED (Zero-Tolerance Policy)** | Flags: explicit sexual / NSFW / harassment content detected")
            else:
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
