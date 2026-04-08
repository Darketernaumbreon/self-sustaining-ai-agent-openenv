import sys, os

# In Docker, files are flat in /app. Locally, we need parent on path.
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openenv.core.env_server import create_app
from environment import SurvivalEnvironment
from models import SurvivalAction, SurvivalObservation

# Create the OpenEnv app with higher concurrency to avoid connection blocks
app = create_app(
    SurvivalEnvironment, 
    SurvivalAction, 
    SurvivalObservation,
    max_concurrent_envs=10
)

# Serve the UI
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
# Fallback for Docker where static is at /app/static
if not os.path.isdir(static_dir):
    static_dir = "/app/static"

if os.path.isdir(static_dir):
    @app.get("/", include_in_schema=False)
    async def serve_ui():
        return FileResponse(os.path.join(static_dir, "index.html"))
