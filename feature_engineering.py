"""
Feature engineering for the RVCE event booking data.

``extract_features`` was moved here verbatim from eda_and_feature_extraction.py so
pipelines can import it without running that script's EDA side effects
(reading files, plotting, writing CSVs at import time).
"""

import numpy as np
import pandas as pd


def extract_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    
    # Parse dates and times
    dt_event = pd.to_datetime(df["Request Date"], format="%m/%d/%Y")
    dt_submit = pd.to_datetime(df["Request Submitted On"], format="%m/%d/%Y")
    t_event = pd.to_datetime(df["Requested Time"], format="%I:%M%p")
    
    fe = pd.DataFrame(index=df.index)
    
    # 1. Temporal & Calendar Features
    fe["month"] = dt_event.dt.month
    fe["day_of_week"] = dt_event.dt.dayofweek            # 0=Monday, 6=Sunday
    fe["is_saturday"] = (fe["day_of_week"] == 5).astype(int)
    fe["week_of_year"] = dt_event.dt.isocalendar().week.astype(int)
    fe["is_exam_season"] = fe["month"].isin([4, 5, 11, 12]).astype(int) # College exam period
    
    # 2. Time of Day & Duration Features
    fe["hour"] = t_event.dt.hour                          # 24-hr format
    fe["is_afternoon"] = (fe["hour"] >= 14).astype(int)   # >= 2:00 PM (post-class slot)
    fe["duration_min"] = df["Duration"].str.replace("min", "").astype(int)
    
    # 3. Booking Behavior
    fe["lead_days"] = (dt_event - dt_submit).dt.days      # Planning / promo window
    
    # 4. Ordinal Encodings (Hierarchy preserved)
    fe["type_level"] = df["Type"].map({"Normal": 1, "Important": 2, "Very important": 3})
    fe["designation_level"] = df["Faculty_Designation"].map({
        "Assistant Professor": 1, 
        "Associate Professor": 2, 
        "Professor": 3
    })
    
    # 5. Room Physical Attributes
    fe["room_no"] = df["Requested Room No"]
    fe["room_capacity"] = df["Room_Capacity"]
    
    # 6. Entity Frequency Encodings
    fe["faculty_event_count"] = df.groupby("Faculty_id")["Event"].transform("count")
    fe["room_usage_count"] = df.groupby("Requested Room No")["Event"].transform("count")
    
    # 7. Spatio-Temporal Interval Overlap (Room Clash Engine)
    # Checks prior chronological requests for the same room & date with overlapping times
    start = t_event.dt.hour * 60 + t_event.dt.minute
    end = start + fe["duration_min"]
    clash = np.zeros(len(df), dtype=int)
    seen = {}
    for i in df["Request Submitted On"].argsort(kind="stable").values:
        key = (df.at[i, "Requested Room No"], df.at[i, "Request Date"])
        clash[i] = sum(1 for s, e in seen.get(key, []) if start[i] < e and s < end[i])
        seen.setdefault(key, []).append((start[i], end[i]))
    fe["earlier_clash_count"] = clash
    
    # 8. Nominal One-Hot Encodings (Fixed vocabulary)
    for c in ["academic", "cultural", "fun_club", "sports", "technical"]:
        fe[f"cat_{c}"] = (df["Event_Category"] == c).astype(int)
        
    # 9. Targets & Interaction Metric
    fe["TARGET_registers"] = df["Registers"]
    fe["TARGET_accept"] = (df["Accept/Reject"] == "Accept").astype(int)
    fe["fill_ratio"] = df["Registers"] / df["Room_Capacity"]
    if "Budget" in df.columns:
        fe["TARGET_budget"] = df["Budget"]
    
    return fe
