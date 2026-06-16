import uvicorn
from fastapi import FastAPI
from src.api.main import create_app
from src.config import settings

def main():
    app = create_app()
    uvicorn.run(
        app,
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.APP_RELOAD,
    )

if __name__ == "__main__":
    main()