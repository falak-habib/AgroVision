"""
Central API router combining all route modules.
"""

from fastapi import APIRouter
from backend.app.api.routes import auth, health, predictions

api_router = APIRouter()

# Register route modules
api_router.include_router(health.router, prefix="/health", tags=["Health"])
api_router.include_router(auth.router, prefix="/auth", tags=["Authentication"])
api_router.include_router(predictions.router, prefix="/predictions", tags=["Predictions"])
