"""
Central API router combining all route modules.
"""

from fastapi import APIRouter
from backend.app.api.routes import auth, health, screening #added screening

api_router = APIRouter()

# Register route modules
api_router.include_router(health.router, prefix="/health", tags=["Health"])
api_router.include_router(auth.router, prefix="/auth", tags=["Authentication"])

#added
api_router.include_router(
    screening.router,
    prefix="/screening",
    tags=["Screening"]
)