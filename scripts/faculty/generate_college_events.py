#!/usr/bin/env python
"""
SYNTHETIC college events and conferences (IEEE/ACM/Springer conferences, national workshops, FDPs, symposia,
hackathons, guest lectures), each organised by one department of the REAL faculty roster.

Titles/descriptions are built from department topic vocabularies; ~20% of events borrow a topic from a related
department (IoT, ML, networks... are genuinely shared), so routing an event to its department is a real, imperfect
text-classification problem. Seeded, every row marked synthetic=1.

  python scripts/faculty/generate_college_events.py [--events 3000] [--seed 11]
  -> data/faculty/college_events_synthetic.csv
"""

import argparse
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "faculty", "college_events_synthetic.csv")

TOPICS = {
    "Industrial Engineering & Management": ["supply chain optimisation", "operations research", "lean manufacturing",
        "total quality management", "industry 4.0 analytics", "ergonomics and work design", "project management",
        "production planning and control", "six sigma"],
    "Aerospace Engineering": ["aerodynamics", "propulsion systems", "unmanned aerial vehicles", "avionics",
        "satellite systems design", "computational fluid dynamics", "space mission design", "aircraft structures",
        "flight mechanics"],
    "Biotechnology": ["genomics", "bioinformatics", "bioprocess engineering", "drug discovery", "CRISPR gene editing",
        "environmental biotechnology", "food biotechnology", "immunology", "tissue engineering"],
    "Information Science & Engineering": ["cloud computing", "software engineering", "web technologies",
        "blockchain applications", "information systems", "big data platforms", "DevOps", "mobile application development",
        "Internet of Things"],
    "Chemical Engineering": ["process control", "catalysis", "petroleum refining", "polymer engineering",
        "sustainable chemical processes", "separation processes", "chemical reaction engineering", "green hydrogen",
        "water treatment"],
    "Electronics & Communication Engineering": ["VLSI design", "embedded systems", "digital signal processing",
        "antenna design", "semiconductor devices", "robotics and automation", "analog circuit design",
        "image processing hardware", "Internet of Things"],
    "Electronics & Telecommunication Engineering": ["5G and 6G wireless", "optical communication", "RF engineering",
        "telecommunication networks", "satellite communication", "mobile communication", "microwave engineering",
        "wireless sensor networks", "signal propagation"],
    "Computer Science & Engineering": ["algorithms and complexity", "distributed systems", "compiler design",
        "operating systems", "computer vision", "natural language processing", "database systems",
        "parallel computing", "machine learning"],
    "Artificial Intelligence & Machine Learning (AIML)": ["deep learning", "generative AI", "reinforcement learning",
        "large language models", "explainable AI", "MLOps", "machine learning", "AI for healthcare", "neural networks"],
    "CSE - Data Science": ["data science", "data analytics", "data visualisation", "statistical learning",
        "big data analytics", "business intelligence", "time series forecasting", "data engineering", "machine learning"],
    "CSE - Cyber Security": ["cyber security", "ethical hacking", "cryptography", "network security",
        "digital forensics", "malware analysis", "cloud security", "secure software", "blockchain security"],
    "M.Tech Computer Science & Engineering": ["high performance computing", "research methodology",
        "advanced algorithms", "quantum computing", "advanced computer architecture", "edge computing",
        "parallel computing", "distributed systems", "machine learning research"],
    "M.Tech Computer Networks & Engineering": ["software defined networking", "network protocols",
        "network performance analysis", "routing and switching", "network function virtualisation",
        "wireless sensor networks", "network security", "edge computing", "5G networks"],
}
RELATED = {  # where borrowed topics come from (genuine overlaps)
    "Information Science & Engineering": ["Computer Science & Engineering", "CSE - Data Science"],
    "Electronics & Communication Engineering": ["Electronics & Telecommunication Engineering", "Aerospace Engineering"],
    "Electronics & Telecommunication Engineering": ["Electronics & Communication Engineering", "M.Tech Computer Networks & Engineering"],
    "Computer Science & Engineering": ["Artificial Intelligence & Machine Learning (AIML)", "Information Science & Engineering", "M.Tech Computer Science & Engineering"],
    "Artificial Intelligence & Machine Learning (AIML)": ["Computer Science & Engineering", "CSE - Data Science"],
    "CSE - Data Science": ["Artificial Intelligence & Machine Learning (AIML)", "Information Science & Engineering"],
    "CSE - Cyber Security": ["M.Tech Computer Networks & Engineering", "Information Science & Engineering"],
    "M.Tech Computer Science & Engineering": ["Computer Science & Engineering"],
    "M.Tech Computer Networks & Engineering": ["Electronics & Telecommunication Engineering", "CSE - Cyber Security"],
    "Biotechnology": ["Chemical Engineering"], "Chemical Engineering": ["Biotechnology", "Industrial Engineering & Management"],
    "Aerospace Engineering": ["Electronics & Communication Engineering"],
    "Industrial Engineering & Management": ["CSE - Data Science", "Chemical Engineering"],
}
FORMATS = {  # format: (probability, scope, sponsors, duration choices, attendance range)
    "international_conference": (0.15, "international", ["IEEE", "ACM", "Springer", "IEEE Computer Society", "IEEE Bangalore Section"], [480], (250, 900)),
    "national_conference": (0.12, "national", ["IEEE", "AICTE", "DST", "VTU", "ISTE"], [480], (150, 500)),
    "workshop": (0.18, "national", ["AICTE", "IEEE Student Branch", "ISTE", "Industry partner"], [180, 240, 360], (40, 150)),
    "faculty_development_programme": (0.10, "national", ["AICTE ATAL", "VTU", "ISTE"], [360, 480], (30, 90)),
    "symposium": (0.08, "college", ["IEEE Student Branch", "Department Association"], [240, 360], (80, 300)),
    "hackathon": (0.10, "college", ["IEEE Student Branch", "ACM Student Chapter", "Industry partner"], [480, 720], (100, 400)),
    "guest_lecture": (0.17, "college", ["Department Association", "IEEE Student Branch", "Alumni cell"], [60, 90, 120], (60, 250)),
    "student_project_expo": (0.10, "college", ["Department Association", "Industry partner"], [240, 360], (100, 500)),
}
TEMPLATES = {
    "international_conference": "{sponsor} International Conference on {Topic} ({acro} {year})",
    "national_conference": "National Conference on Recent Advances in {Topic}",
    "workshop": "Hands-on Workshop on {Topic}",
    "faculty_development_programme": "Faculty Development Programme on {Topic}",
    "symposium": "Symposium on Emerging Trends in {Topic}",
    "hackathon": "{sponsor} Hackathon: {Topic} Challenge",
    "guest_lecture": "Guest Lecture: {Topic} in Practice",
    "student_project_expo": "Student Project Expo on {Topic}",
}
DESCRIPTIONS = [
    "Organised with the department to bring together researchers, students and industry experts working on {t1} and {t2}.",
    "Sessions cover {t1}, with invited talks and paper presentations on {t2}.",
    "Participants will work on {t1} problems; tracks include {t2}.",
    "Covers fundamentals and applications of {t1} with case studies in {t2}.",
]


def acronym(topic: str) -> str:
    return "IC" + "".join(w[0] for w in topic.split() if w[0].isalpha()).upper()[:4]


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    depts = list(TOPICS)
    fmt_names, fmt_p = list(FORMATS), np.array([FORMATS[f][0] for f in FORMATS])
    rows, span = [], (date(2025, 12, 31) - date(2023, 1, 2)).days
    for i in range(n):
        dept = depts[rng.integers(len(depts))]
        own = TOPICS[dept]
        borrow = rng.random() < 0.2
        src = RELATED[dept][rng.integers(len(RELATED[dept]))] if borrow else dept
        t1 = TOPICS[src][rng.integers(len(TOPICS[src]))]
        t2 = own[rng.integers(len(own))]
        fmt = fmt_names[rng.choice(len(fmt_names), p=fmt_p / fmt_p.sum())]
        _, scope, sponsors, durs, (lo, hi) = FORMATS[fmt]
        sponsor = sponsors[rng.integers(len(sponsors))]
        day = date(2023, 1, 2) + timedelta(days=int(rng.integers(span)))
        rows.append({
            "event_id": f"C{i + 1:05d}", "title": TEMPLATES[fmt].format(sponsor=sponsor, Topic=t1.title() if t1.islower() else t1,
                                                                        acro=acronym(t1), year=day.year),
            "description": DESCRIPTIONS[rng.integers(len(DESCRIPTIONS))].format(t1=t1, t2=t2),
            "format": fmt, "scope": scope, "sponsor": sponsor, "department": dept, "borrowed_topic": int(borrow),
            "event_date": day.isoformat(), "start_time": "9:00am" if durs[0] >= 360 else ["9:00am", "11:00am", "2:00pm"][rng.integers(3)],
            "duration_min": int(durs[rng.integers(len(durs))]), "expected_attendance": int(rng.integers(lo, hi)),
            "synthetic": 1})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--events", type=int, default=3000)
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args(argv)
    df = generate(a.events, a.seed)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} synthetic college events/conferences -> {OUT}")
    print(df["format"].value_counts().to_string())


if __name__ == "__main__":
    main()
