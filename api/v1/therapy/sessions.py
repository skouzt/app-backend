
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from typing import List
from typing import Optional
import traceback
from core.rate_limit import Limit, enforce
from core.security import get_current_user_id
from db.supabase import supabase

router = APIRouter()


# The old module-level `request_history` dict never evicted anyone, so it grew
# with every user who ever called the API and was never reclaimed. core.rate_limit
# sweeps idle entries and adds a daily cap on top of the burst window.
def check_rate_limit(user_id: str, max_requests: int = 10, window_seconds: int = 60):
    enforce(user_id, "therapy_read", Limit(max_requests, window_seconds, daily=2000))



class SessionRow(BaseModel):
    id: str
    user_id: str
    created_at: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_minutes: Optional[int] = None  # <-- ADD THIS
    session_intensity: int
    title: Optional[str] = None
    summary: Optional[str] = None

class JourneyPoint(BaseModel):
    date: str
    intensity: int

class SessionsResponse(BaseModel):
    sessions: List[SessionRow]
    has_more: bool
    page: int

class JourneyResponse(BaseModel):
    journey: List[JourneyPoint]

class Config:
        from_attributes = True

@router.get("/sessions", response_model=SessionsResponse)
async def get_sessions(
    page: int = Query(0, ge=0),
    page_size: int = Query(5, ge=1, le=50),
    user_id: str = Depends(get_current_user_id)
):
    check_rate_limit(user_id, max_requests=10, window_seconds=60)

    try:
        query = supabase.table("therapy_sessions") \
            .select("*") \
            .eq("user_id", user_id) \
            .order("created_at", desc=True)  # ✅ fixed

        if page > 0:
            from_idx = page * page_size
            to_idx = from_idx + page_size - 1
            query = query.range(from_idx, to_idx)
        else:
            query = query.limit(page_size)

        result = query.execute()

        sessions = result.data or []
        has_more = len(sessions) == page_size

        normalized = [
            {
                **s,
                "session_intensity": int(s.get("session_intensity") or 1)  
            }
            for s in sessions
        ]

        return SessionsResponse(
            sessions=normalized,
            has_more=has_more,
            page=page
        )

    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to fetch sessions")


@router.get("/journey", response_model=JourneyResponse)
async def get_journey(
    user_id: str = Depends(get_current_user_id)
):
    check_rate_limit(user_id, max_requests=10, window_seconds=60)

    try:
        result = supabase.table("therapy_sessions") \
            .select("session_intensity, created_at") \
            .eq("user_id", user_id) \
            .order("created_at", desc=False)  

        result = result.execute()

        if not result.data:
            return JourneyResponse(journey=[])

        journey = [
            JourneyPoint(
                date=d["created_at"],
                intensity=int(d.get("session_intensity") or 1)  
            )
            for d in result.data
        ]

        return JourneyResponse(journey=journey)

    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to fetch journey")


@router.post("/sessions/clear")
async def clear_all_sessions(user_id: str = Depends(get_current_user_id)):
    try:
        result = supabase.table("therapy_sessions") \
            .delete() \
            .eq("user_id", user_id) \
            .execute()

        return {"status": "success", "deleted": len(result.data) if result.data else 0}

    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to clear sessions")
