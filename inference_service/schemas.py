"""Pydantic request/response schemas. Requests are raw booking fields; features are built with the
same feature_engineering.extract_features used in training (no duplicated feature logic)."""

from datetime import date
from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Category(str, Enum):
    academic = "academic"
    cultural = "cultural"
    fun_club = "fun_club"
    sports = "sports"
    technical = "technical"


class EventType(str, Enum):
    normal = "Normal"
    important = "Important"
    very_important = "Very important"


class Designation(str, Enum):
    assistant = "Assistant Professor"
    associate = "Associate Professor"
    professor = "Professor"


class BookingRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "event_date": "2025-10-16", "submitted_date": "2025-10-02", "start_time": "2:00pm", "duration_min": 120,
        "room_no": 101, "room_capacity": 350, "category": "cultural", "event_type": "Important",
        "faculty_designation": "Associate Professor", "faculty_event_count": 72, "room_usage_count": 122,
        "earlier_clash_count": 0}})

    event_date: date
    submitted_date: date
    start_time: str = Field(..., pattern=r"^(1[0-2]|0?[1-9]):[0-5][0-9]\s?(am|pm|AM|PM)$", description="e.g. 2:00pm")
    duration_min: int = Field(..., ge=15, le=720)
    room_no: int = Field(..., ge=1, le=9999)
    room_capacity: int = Field(..., ge=1, le=10000)
    category: Category
    event_type: EventType
    faculty_designation: Designation
    faculty_event_count: int = Field(..., ge=0, description="bookings by this faculty in the booking history")
    room_usage_count: int = Field(..., ge=0, description="bookings of this room in the booking history")
    earlier_clash_count: int = Field(..., ge=0, description="earlier overlapping bookings for this room/slot")

    @model_validator(mode="after")
    def _submitted_before_event(self):
        if self.submitted_date > self.event_date:
            raise ValueError("submitted_date must be on or before event_date")
        return self


class BudgetRequest(BookingRequest):
    expected_registrations: Optional[int] = Field(
        None, ge=0, description="known registrations; if omitted the attendance model's forecast is used")


class RoomRequest(BudgetRequest):
    pass


class ModelRef(BaseModel):
    name: str
    model_id: str
    source: str  # "clearml" | "cache"
    lakefs_commit: Optional[str] = None


class AttendanceResponse(BaseModel):
    request_id: str
    predicted_registrations: float
    model: ModelRef


class BudgetResponse(BaseModel):
    request_id: str
    predicted_budget_inr: float
    registrations_used: float
    registrations_source: str  # "provided" | "predicted"
    model: ModelRef


class RoomResponse(BaseModel):
    request_id: str
    approval_probability: float
    decision: str
    fill_ratio: float
    registrations_source: str
    model: ModelRef


class FeedbackRequest(BaseModel):
    request_id: str
    model: str = Field(..., pattern="^(attendance|budget|room)$")
    actual: float

    @field_validator("actual")
    @classmethod
    def _finite(cls, v: float) -> float:
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("actual must be finite")
        return v


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: object = None


class ModelInfo(BaseModel):
    models: Dict[str, dict]
    shadow: Dict[str, dict] = {}  # challengers scored in shadow (never returned to callers)


class FacultyAllocationRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "event_name": "ISE Tech Talk: MLOps in practice", "department": "Information Science & Engineering",
        "category": "technical", "event_type": "Important", "event_date": "2026-01-14", "start_time": "2:00pm",
        "duration_min": 120, "expected_attendance": 180, "top_k": 3, "assign": True}})

    event_name: str = Field(..., min_length=2, max_length=200)
    department: str = Field(..., description="must match a department in the faculty roster")
    category: Category
    event_type: EventType
    event_date: date
    start_time: str = Field(..., pattern=r"^(1[0-2]|0?[1-9]):[0-5][0-9]\s?(am|pm|AM|PM)$")
    duration_min: int = Field(..., ge=15, le=720)
    expected_attendance: int = Field(..., ge=1, le=10000)
    top_k: int = Field(3, ge=1, le=20)
    assign: bool = Field(True, description="false = rank only (no assignment, no notification)")


class FacultyAllocationResponse(BaseModel):
    request_id: str
    department: str
    candidates_considered: int
    assigned: Optional[dict] = None
    ranking: list
    excluded: list
    notification: Optional[dict] = None
    model: ModelRef


class EventFormat(str, Enum):
    international_conference = "international_conference"
    national_conference = "national_conference"
    workshop = "workshop"
    faculty_development_programme = "faculty_development_programme"
    symposium = "symposium"
    hackathon = "hackathon"
    guest_lecture = "guest_lecture"
    student_project_expo = "student_project_expo"


class EventAssignmentRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "title": "IEEE International Conference on VLSI Design and Embedded Systems",
        "description": "Paper presentations and keynotes on low-power VLSI, SoC design and embedded systems.",
        "format": "international_conference", "sponsor": "IEEE", "event_date": "2026-03-12", "start_time": "9:00am",
        "duration_min": 480, "expected_attendance": 450, "assign": True}})

    title: str = Field(..., min_length=5, max_length=300)
    description: str = Field("", max_length=2000)
    format: EventFormat
    sponsor: str = Field("", max_length=100)
    department: Optional[str] = Field(None, description="override the router (required when it is not confident)")
    event_date: date
    start_time: str = Field(..., pattern=r"^(1[0-2]|0?[1-9]):[0-5][0-9]\s?(am|pm|AM|PM)$")
    duration_min: int = Field(..., ge=15, le=1440)
    expected_attendance: int = Field(..., ge=1, le=20000)
    assign: bool = True


class EventAssignmentResponse(BaseModel):
    request_id: str
    routing: dict
    department: str
    team: list
    unfilled_roles: list
    excluded: list
    notifications: list
    models: Dict[str, ModelRef]
