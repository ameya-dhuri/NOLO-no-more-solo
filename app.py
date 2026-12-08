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

@st.cache_resource
def get_shared_live_store():
    df_init = base_users.copy()
    df_init["cohort"] = df_init["age"].apply(assign_cohort)
    return {
        "users_df": df_init,
        "venues_df": base_venues.copy(),
        "next_user_num": len(df_init) + 1
    }

live_store = get_shared_live_store()
if "registered_user" not in st.session_state:
    st.session_state.registered_user = None

df_users = live_store["users_df"]
df_venues = live_store["venues_df"]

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
    st.caption(f"Live Member Pool: {len(df_users):,} Active Profiles across {df_users['location_name'].nunique()} Locations & {df_users['activity_name'].nunique()} Activities")
    
    st.divider()
    
    with st.form("user_registration_form"):
        st.subheader("📝 Create Your Member Profile")
        c1, c2 = st.columns(2)
        with c1:
            reg_name = st.text_input("Full Name / Display Name", placeholder="e.g., Ameya Deshmukh")
            reg_age = st.number_input("Your Age", min_value=18, max_value=95, value=32, step=1)
            
            loc_mode = st.radio("Select Location Mode", ["Choose from Existing Neighborhoods", "Enter a Custom City / Area (e.g., Pune)"], horizontal=True)
            if loc_mode == "Choose from Existing Neighborhoods":
                locs_sorted = sorted(df_users["location_name"].unique())
                default_loc_idx = locs_sorted.index("Chembur") if "Chembur" in locs_sorted else 0
                reg_loc = st.selectbox("Your Neighborhood", locs_sorted, index=default_loc_idx)
                custom_loc_text = ""
            else:
                custom_loc_text = st.text_input("Enter City or Area", placeholder="e.g., Koregaon Park, Pune")
                reg_loc = ""
                
        with c2:
            act_mode = st.radio("Select Activity Mode", ["Choose from Curated Activities", "Propose a Custom Activity"], horizontal=True)
            if act_mode == "Choose from Curated Activities":
                acts_sorted = sorted(df_users["activity_name"].unique())
                reg_act = st.selectbox("Primary Activity Interest", acts_sorted)
                custom_act_text = ""
                reg_cat = df_users[df_users["activity_name"] == reg_act].iloc[0]["category"]
            else:
                custom_act_text = st.text_input("Custom Activity Name", placeholder="e.g., Irani Chai & Heritage
