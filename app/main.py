from fastapi import FastAPI

from app.api.routes import router
from app.config import load_settings

settings = load_settings()

app = FastAPI(title=settings.app_name, version="0.1.0")
app.state.settings = settings

app.include_router(router)
