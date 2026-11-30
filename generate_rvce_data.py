"""
================================================================================
RV College of Engineering (RVCE) — 8th Mile Festival Dataset Generator
================================================================================
Synthetic data, grounded in the official RVCE 8th Mile Festival Timetable:
  • Real Venues: Main Stage, IEM Auditorium, Civil Sem. Hall, ECE Sem.-Hall,
                 ISE Sem. Hall, ET Sem. Hall, MCA & BT Sem. Hall, Chem Sem. Hall,
                 ME Sem. Hall, DTL Huddle, Video Room, Memorial Lane,
                 Civil Dept Stretch, NCC Training Ground, Biotech Quad,
                 CV-114 Classroom, ET-101/102 Classrooms, Classrooms.
  • Official 3-Day 8th Mile Timeline Events:
      - Day 1: Kannada Habba, Rangataranga, Theme Photography, Amazing Race,
               Mr. & Ms. 8th Mile, Name It, Fandom Quiz: Anime, Pranesh Stand-Up,
               Raghu Vinestore, Sid 18 Rapper, Naveen Sajju, Overnight Hackathon,
               Satellite Payload Design.
      - Day 2: Shaurya, CS:GO/Mortal Kombat/FIFA, F1 Simulator, Stock Market,
               Math-O-Mania, Soul Train, Euphorism, Mr. & Ms. 8th Mile R2,
               Fandom Quiz: TV & Movies, Open Mic, Sketch Showdown, Amaal Mallik Pro-Night,
               Business Marathon.
      - Day 3: Cquence, Aircrash Investigation, Mock IPL Auction Quiz, Clash of Chords,
               Morse Decoding, RC Car Rukus, Mock G20 Summit, 5D Space Venture,
               TVS Stunt Show, Business Marathon Final, Verve Fashion, Mock IPL Auction,
               Progressive Brothers EDM Night.
================================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

ROWS_PER_EDITION = 300                      # three yearly editions -> 900 booking requests, about 75,000 registrations
EDITIONS = {year: datetime(year, 6, first) for year, first in ((2024, 13), (2025, 12), (2026, 11))}   # first fest day
PREPARATION_DAYS = 10                       # prelims, rehearsals and workshops are booked in the days before the fest

# ------------------------------------------------------------------------------
# 1. RVCE VENUES & CAPACITY SPECIFICATIONS
# ------------------------------------------------------------------------------
VENUES = [
    {"name": "Main Stage", "room_no": 100, "capacity": 1500, "weight": 0.12},
    {"name": "IEM Auditorium", "room_no": 101, "capacity": 350, "weight": 0.10},
    {"name": "Civil Sem. Hall", "room_no": 102, "capacity": 160, "weight": 0.08},
    {"name": "ECE Sem.-Hall", "room_no": 103, "capacity": 180, "weight": 0.08},
    {"name": "ISE Sem. Hall", "room_no": 104, "capacity": 160, "weight": 0.08},
    {"name": "ET Sem. Hall", "room_no": 105, "capacity": 140, "weight": 0.06},
    {"name": "MCA & BT Sem. Hall", "room_no": 106, "capacity": 150, "weight": 0.07},
    {"name": "Chem Sem. Hall", "room_no": 107, "capacity": 120, "weight": 0.05},
    {"name": "ME Sem. Hall", "room_no": 108, "capacity": 130, "weight": 0.05},
    {"name": "BT Quadrangle", "room_no": 109, "capacity": 300, "weight": 0.05},
    {"name": "DTL Huddle", "room_no": 111, "capacity": 120, "weight": 0.05},
    {"name": "Video Room", "room_no": 112, "capacity": 60, "weight": 0.03},
    {"name": "CV-114 Classroom", "room_no": 114, "capacity": 60, "weight": 0.03},
    {"name": "Memorial Lane", "room_no": 115, "capacity": 250, "weight": 0.03},
    {"name": "Civil Dept Stretch", "room_no": 116, "capacity": 600, "weight": 0.03},
    {"name": "NCC Training Ground", "room_no": 117, "capacity": 500, "weight": 0.03},
    {"name": "ET-101 / ET-102 Classrooms", "room_no": 118, "capacity": 80, "weight": 0.03},
    {"name": "ISE Classroom", "room_no": 201, "capacity": 70, "weight": 0.03},
    {"name": "ECE Classroom", "room_no": 202, "capacity": 70, "weight": 0.03},
    {"name": "ASE Classroom", "room_no": 203, "capacity": 70, "weight": 0.02},
    {"name": "BT Classroom", "room_no": 204, "capacity": 70, "weight": 0.02},
    {"name": "Chem Classroom", "room_no": 205, "capacity": 70, "weight": 0.02},
]

# ------------------------------------------------------------------------------
# 2. RVCE 8th MILE EVENTS TAXONOMY (OFFICIAL SCHEDULE)
# ------------------------------------------------------------------------------
EVENTS_CATALOG = [
    # --- DAY 1 OFFICIAL EVENTS ---
    {"event": "Kannada Habba", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 850, "base_cost": 65000, "def_time": "9:00am", "def_day": 1},
    {"event": "Rangataranga", "cat": "cultural", "type": "Important", "pref_venue": "IEM Auditorium", "base_turnout": 280, "base_cost": 28000, "def_time": "11:00am", "def_day": 1},
    {"event": "Theme Based Photography", "cat": "fun_club", "type": "Normal", "pref_venue": "Video Room", "base_turnout": 45, "base_cost": 8000, "def_time": "1:00pm", "def_day": 1},
    {"event": "Amazing Race", "cat": "fun_club", "type": "Important", "pref_venue": "ISE Sem. Hall", "base_turnout": 130, "base_cost": 16000, "def_time": "2:00pm", "def_day": 1},
    {"event": "Mr. & Ms. 8th Mile", "cat": "cultural", "type": "Very important", "pref_venue": "ECE Sem.-Hall", "base_turnout": 160, "base_cost": 32000, "def_time": "2:00pm", "def_day": 1},
    {"event": "Name It", "cat": "academic", "type": "Normal", "pref_venue": "Chem Sem. Hall", "base_turnout": 80, "base_cost": 10000, "def_time": "2:30pm", "def_day": 1},
    {"event": "Fandom Quiz: Anime", "cat": "fun_club", "type": "Important", "pref_venue": "MCA & BT Sem. Hall", "base_turnout": 120, "base_cost": 14000, "def_time": "3:00pm", "def_day": 1},
    {"event": "Pranesh (Stand-up)", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 950, "base_cost": 75000, "def_time": "3:00pm", "def_day": 1},
    {"event": "Raghu Vinestore", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1100, "base_cost": 85000, "def_time": "7:00pm", "def_day": 1},
    {"event": "Sid 18 (Rapper)", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1150, "base_cost": 88000, "def_time": "7:30pm", "def_day": 1},
    {"event": "Naveen Sajju", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1250, "base_cost": 95000, "def_time": "8:00pm", "def_day": 1},
    {"event": "Overnight Hackathon", "cat": "technical", "type": "Very important", "pref_venue": "DTL Huddle", "base_turnout": 110, "base_cost": 35000, "def_time": "10:00pm", "def_day": 1},
    {"event": "Satellite Payload Design", "cat": "technical", "type": "Important", "pref_venue": "IEM Auditorium", "base_turnout": 180, "base_cost": 25000, "def_time": "10:00pm", "def_day": 1},

    # --- DAY 2 OFFICIAL EVENTS ---
    {"event": "Shaurya (Day 2)", "cat": "sports", "type": "Important", "pref_venue": "NCC Training Ground", "base_turnout": 220, "base_cost": 30000, "def_time": "9:00am", "def_day": 2},
    {"event": "CS:GO, Mortal Kombat, FIFA", "cat": "technical", "type": "Important", "pref_venue": "ECE Classroom", "base_turnout": 65, "base_cost": 18000, "def_time": "9:00am", "def_day": 2},
    {"event": "F1 Simulator", "cat": "technical", "type": "Important", "pref_venue": "CV-114 Classroom", "base_turnout": 55, "base_cost": 22000, "def_time": "9:00am", "def_day": 2},
    {"event": "Stock Market Competition", "cat": "academic", "type": "Important", "pref_venue": "Civil Sem. Hall", "base_turnout": 135, "base_cost": 20000, "def_time": "10:00am", "def_day": 2},
    {"event": "Math-O-Mania", "cat": "academic", "type": "Normal", "pref_venue": "ET-101 / ET-102 Classrooms", "base_turnout": 65, "base_cost": 10000, "def_time": "10:00am", "def_day": 2},
    {"event": "Soul Train", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 500, "base_cost": 40000, "def_time": "10:00am", "def_day": 2},
    {"event": "Euphorism", "cat": "cultural", "type": "Important", "pref_venue": "ET Sem. Hall", "base_turnout": 120, "base_cost": 20000, "def_time": "10:00am", "def_day": 2},
    {"event": "Mr. & Ms. 8th Mile Round 2", "cat": "cultural", "type": "Very important", "pref_venue": "MCA & BT Sem. Hall", "base_turnout": 140, "base_cost": 28000, "def_time": "12:00pm", "def_day": 2},
    {"event": "Fandom Quiz: TV & Movies", "cat": "fun_club", "type": "Normal", "pref_venue": "MCA & BT Sem. Hall", "base_turnout": 95, "base_cost": 11000, "def_time": "2:15pm", "def_day": 2},
    {"event": "Open Mic", "cat": "cultural", "type": "Important", "pref_venue": "Main Stage", "base_turnout": 350, "base_cost": 22000, "def_time": "3:00pm", "def_day": 2},
    {"event": "Sketch Showdown", "cat": "cultural", "type": "Normal", "pref_venue": "DTL Huddle", "base_turnout": 70, "base_cost": 12000, "def_time": "4:00pm", "def_day": 2},
    {"event": "Amaal Mallik Live Concert", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1450, "base_cost": 120000, "def_time": "8:00pm", "def_day": 2},
    {"event": "Business Marathon", "cat": "academic", "type": "Important", "pref_venue": "DTL Huddle", "base_turnout": 100, "base_cost": 24000, "def_time": "10:00pm", "def_day": 2},

    # --- DAY 3 OFFICIAL EVENTS ---
    {"event": "Cquence", "cat": "technical", "type": "Important", "pref_venue": "Civil Sem. Hall", "base_turnout": 110, "base_cost": 18000, "def_time": "10:00am", "def_day": 3},
    {"event": "Aircrash Investigation", "cat": "academic", "type": "Important", "pref_venue": "ECE Sem.-Hall", "base_turnout": 120, "base_cost": 20000, "def_time": "10:00am", "def_day": 3},
    {"event": "Mock IPL Auction Quiz", "cat": "sports", "type": "Important", "pref_venue": "MCA & BT Sem. Hall", "base_turnout": 130, "base_cost": 18000, "def_time": "10:00am", "def_day": 3},
    {"event": "Clash of Chords", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 600, "base_cost": 50000, "def_time": "10:00am", "def_day": 3},
    {"event": "Morse Decoding", "cat": "technical", "type": "Normal", "pref_venue": "ME Sem. Hall", "base_turnout": 65, "base_cost": 10000, "def_time": "10:00am", "def_day": 3},
    {"event": "RC Car Rukus", "cat": "technical", "type": "Important", "pref_venue": "Memorial Lane", "base_turnout": 180, "base_cost": 26000, "def_time": "10:00am", "def_day": 3},
    {"event": "Mock G20 Summit", "cat": "academic", "type": "Very important", "pref_venue": "DTL Huddle", "base_turnout": 100, "base_cost": 30000, "def_time": "10:00am", "def_day": 3},
    {"event": "5D Space Venture", "cat": "technical", "type": "Important", "pref_venue": "BT Quadrangle", "base_turnout": 220, "base_cost": 32000, "def_time": "11:00am", "def_day": 3},
    {"event": "TVS Stunt Show", "cat": "sports", "type": "Very important", "pref_venue": "Civil Dept Stretch", "base_turnout": 550, "base_cost": 60000, "def_time": "12:00pm", "def_day": 3},
    {"event": "Business Marathon: Final", "cat": "academic", "type": "Important", "pref_venue": "IEM Auditorium", "base_turnout": 220, "base_cost": 28000, "def_time": "12:00pm", "def_day": 3},
    {"event": "Verve, Mr. & Ms. 8th Mile", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 950, "base_cost": 65000, "def_time": "2:30pm", "def_day": 3},
    {"event": "Mock IPL Auction", "cat": "sports", "type": "Important", "pref_venue": "Civil Sem. Hall", "base_turnout": 150, "base_cost": 25000, "def_time": "3:00pm", "def_day": 3},
    {"event": "Progressive Brothers", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1450, "base_cost": 115000, "def_time": "8:00pm", "def_day": 3},
    
    # Campus club & department preliminaries
    {"event": "Mystere.exe (Cryptic Hunt)", "cat": "technical", "type": "Important", "pref_venue": "ECE Classroom", "base_turnout": 65, "base_cost": 16000, "def_time": "4:00pm", "def_day": 1},
    {"event": "Cloud Pirates (DevOps Hack)", "cat": "technical", "type": "Important", "pref_venue": "ISE Sem. Hall", "base_turnout": 120, "base_cost": 22000, "def_time": "11:00am", "def_day": 2},
    {"event": "Aero Ops (Drone & CAD Flight)", "cat": "technical", "type": "Important", "pref_venue": "ASE Classroom", "base_turnout": 60, "base_cost": 18000, "def_time": "2:00pm", "def_day": 3},
    {"event": "Vasuki Vaibhav Live Concert", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1200, "base_cost": 95000, "def_time": "7:00pm", "def_day": 1},
    {"event": "DJ Night (Lights & Bass)", "cat": "cultural", "type": "Very important", "pref_venue": "Main Stage", "base_turnout": 1300, "base_cost": 85000, "def_time": "8:00pm", "def_day": 2},
]

# ------------------------------------------------------------------------------
# 3. RVCE FACULTY LEADERS
# ------------------------------------------------------------------------------
FACULTY_LIST = [
    {"id": "RVCE_FAC0101", "name": "Dr. Shanmukha N", "desig": "Professor", "dept": "Mechanical"},
    {"id": "RVCE_FAC0102", "name": "Dr. Ramesh K", "desig": "Professor", "dept": "Civil"},
    {"id": "RVCE_FAC0103", "name": "Dr. Geetha V", "desig": "Professor", "dept": "ISE"},
    {"id": "RVCE_FAC0104", "name": "Dr. K.N. Subramanya", "desig": "Professor", "dept": "IEM"},
    {"id": "RVCE_FAC0105", "name": "Dr. Renuka Prasad", "desig": "Professor", "dept": "MCA"},
    {"id": "RVCE_FAC0106", "name": "Dr. Vidya Niranjan", "desig": "Professor", "dept": "Biotechnology"},
    {"id": "RVCE_FAC0107", "name": "Dr. Ravish Aradhya", "desig": "Professor", "dept": "ECE"},
    {"id": "RVCE_FAC0108", "name": "Dr. Mamatha G.S", "desig": "Associate Professor", "dept": "ISE"},
    {"id": "RVCE_FAC0109", "name": "Prof. Anand Kumar", "desig": "Associate Professor", "dept": "ECE"},
    {"id": "RVCE_FAC0110", "name": "Prof. Sunitha B", "desig": "Associate Professor", "dept": "Chemical"},
    {"id": "RVCE_FAC0111", "name": "Prof. Chethana R", "desig": "Associate Professor", "dept": "Aerospace"},
    {"id": "RVCE_FAC0112", "name": "Dr. K. Viswanath", "desig": "Associate Professor", "dept": "ETE"},
    {"id": "RVCE_FAC0113", "name": "Dr. Preethi N", "desig": "Associate Professor", "dept": "CSE"},
    {"id": "RVCE_FAC0114", "name": "Prof. Harish Kumar", "desig": "Assistant Professor", "dept": "Mathematics"},
    {"id": "RVCE_FAC0115", "name": "Prof. Prakash Biswagar", "desig": "Assistant Professor", "dept": "Cultural Committee"},
    {"id": "RVCE_FAC0116", "name": "Prof. Girish Rao", "desig": "Assistant Professor", "dept": "Sports Dept"},
    {"id": "RVCE_FAC0117", "name": "Prof. Shwetha M", "desig": "Assistant Professor", "dept": "ISE"},
    {"id": "RVCE_FAC0118", "name": "Prof. Abhishek Gowda", "desig": "Assistant Professor", "dept": "ECE"},
    {"id": "RVCE_FAC0119", "name": "Prof. Deepa K", "desig": "Assistant Professor", "dept": "CSE"},
    {"id": "RVCE_FAC0120", "name": "Prof. Naveen Chandra", "desig": "Assistant Professor", "dept": "Mechanical"},
]

venue_lookup = {v["name"]: v for v in VENUES}
venue_names = [v["name"] for v in VENUES]
venue_weights = np.array([v["weight"] for v in VENUES], dtype=float)
venue_weights = venue_weights / venue_weights.sum()

TIME_SLOTS = ["9:00am", "9:30am", "10:00am", "10:30am", "11:00am", "12:00pm", "1:00pm", "2:00pm", "2:30pm", "3:00pm", "4:00pm", "7:00pm", "7:30pm", "8:00pm", "10:00pm"]
DURATIONS = ["60min", "90min", "120min", "180min", "240min"]
DURATION_WEIGHTS = [0.20, 0.40, 0.25, 0.10, 0.05]

def parse_time_min(t_str):
    dt = datetime.strptime(t_str, "%I:%M%p")
    return dt.hour * 60 + dt.minute

occupied_intervals = {}
records = []

# ------------------------------------------------------------------------------
# 4. BOOKING REQUESTS: per edition, each official event once on its fest day, then smaller prelim / rehearsal bookings
# ------------------------------------------------------------------------------
SMALL_VENUES = [v for v in VENUES if v["capacity"] <= 400]
small_weights = np.array([v["weight"] for v in SMALL_VENUES]) / sum(v["weight"] for v in SMALL_VENUES)
CATEGORY_BASE = {"cultural": 24000, "technical": 18000, "sports": 15000, "academic": 11000, "fun_club": 7000}
TYPE_MULTIPLIER = {"Normal": 1.0, "Important": 1.5, "Very important": 2.2}
DESIGNATION_BONUS = {"Professor": 7000, "Associate Professor": 4000, "Assistant Professor": 1500}
POPULARITY = {2024: 0.92, 2025: 1.0, 2026: 1.08}          # the fest grows a little every year


def book(event, venue, req_date, lead_days, time_slot, duration, kind, registers):
    """One request, decided first come first served: room clash, then capacity, then rare policy refusals."""
    faculty = FACULTY_LIST[np.random.choice(len(FACULTY_LIST))]
    capacity = venue["capacity"]
    minutes = int(duration.replace("min", ""))
    start = parse_time_min(time_slot)
    key = (venue["room_no"], req_date.strftime("%m/%d/%Y"))
    clash = any(start < end and begin < start + minutes for begin, end in occupied_intervals.get(key, []))
    reason = ("Room conflict" if clash else "Capacity exceeded" if registers > capacity
              else "Policy/other" if np.random.rand() < 0.02 else "")
    if not reason:
        occupied_intervals.setdefault(key, []).append((start, start + minutes))
    rush = 4500 if lead_days < 4 else (-2000 if lead_days >= 14 else 0)
    budget = (CATEGORY_BASE[event["cat"]] * TYPE_MULTIPLIER[kind] + capacity * 130 + registers * 190 + minutes / 60 * 4000
              + DESIGNATION_BONUS[faculty["desig"]] + rush + np.random.normal(0, 2800))
    records.append({
        "SNO": len(records) + 1, "Event": event["event"], "Event_Category": event["cat"],
        "Faculty_id": faculty["id"], "Faculty_name": faculty["name"], "Faculty_Designation": faculty["desig"],
        "Registers": registers, "Type": kind, "Request for Booking": 1, "Request for Cancelling": 0,
        "Requested Room No": venue["room_no"], "Requested Venue": venue["name"], "Room_Capacity": capacity,
        "Request Date": req_date.strftime("%m/%d/%Y"),
        "Request Submitted On": (req_date - timedelta(days=lead_days)).strftime("%m/%d/%Y"),
        "Requested Time": time_slot, "Duration": duration,
        "Room Available/Not Available": "Not Available" if clash else "Available",
        "Accept/Reject": "Reject" if reason else "Accept", "Reject_Reason": reason,
        "Budget": int(round(max(budget, 6000) / 100) * 100),
    })


for year, first_day in EDITIONS.items():
    for event in EVENTS_CATALOG:                            # the official timetable
        venue = venue_lookup.get(event["pref_venue"], venue_lookup["Main Stage"])
        turnout = event["base_turnout"] * POPULARITY[year] * np.random.normal(0.97, 0.07)
        book(event, venue, first_day + timedelta(days=event.get("def_day", 1) - 1), int(np.random.randint(8, 25)),
             event.get("def_time", "10:00am"), "120min" if event["type"] == "Very important" else "90min", event["type"],
             int(np.clip(turnout, 20, venue["capacity"])))
    for _ in range(ROWS_PER_EDITION - len(EVENTS_CATALOG)):  # prelims, rehearsals, workshops
        event = EVENTS_CATALOG[np.random.choice(len(EVENTS_CATALOG))]
        preferred = venue_lookup.get(event["pref_venue"])
        if preferred in SMALL_VENUES and np.random.rand() < 0.65:
            venue = preferred
        else:
            venue = SMALL_VENUES[np.random.choice(len(SMALL_VENUES), p=small_weights)]
        req_date = first_day + timedelta(days=int(np.random.randint(-PREPARATION_DAYS, 3)))
        kind = str(np.random.choice(["Normal", "Important", "Very important"], p=[0.65, 0.30, 0.05]))
        if np.random.rand() < 0.04:                          # more sign-ups than seats
            registers = int(venue["capacity"] * np.random.uniform(1.05, 1.25))
        else:
            interest = min(event["base_turnout"], 400) * POPULARITY[year]
            registers = int(np.clip(interest * np.random.uniform(0.06, 0.20) + np.random.normal(0, 4), 8, venue["capacity"]))
        book(event, venue, req_date, int(min(np.random.exponential(scale=6) + 2, 30)),
             str(np.random.choice(TIME_SLOTS)), str(np.random.choice(DURATIONS, p=DURATION_WEIGHTS)), kind, registers)

df_rvce = pd.DataFrame(records)

df_rvce.to_csv("rvce_8th_mile_data.csv", index=False)
df_rvce.to_csv("synthetic_event_data.csv", index=False)

print(f"🎉 Successfully generated {len(df_rvce)} rows for RVCE 8th Mile Festival!")
print("Saved files:")
print("  • rvce_8th_mile_data.csv")
print("  • synthetic_event_data.csv")
print("\n--- DATASET SUMMARY ---")
print(f"Events:       {df_rvce['Event'].nunique()} distinct 8th Mile events")
print(f"Venues:       {df_rvce['Requested Venue'].nunique()} RVCE campus venues")
print(f"Approval:     {df_rvce['Accept/Reject'].value_counts(normalize=True).round(3).to_dict()}")
print(f"Attendance:   Mean={df_rvce['Registers'].mean():.1f}, Max={df_rvce['Registers'].max()}")
print(f"Budget (₹):   Mean=₹{df_rvce['Budget'].mean():,.2f}, Max=₹{df_rvce['Budget'].max():,.2f}")
