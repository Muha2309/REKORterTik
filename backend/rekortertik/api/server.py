"""Точка входа: python -m rekortertik.api.server"""

import os

import uvicorn


def main() -> None:
    uvicorn.run("rekortertik.api.app:create_app", factory=True, host=os.getenv("REKORTERTIK_HOST", "127.0.0.1"),
                port=int(os.getenv("REKORTERTIK_PORT", "8000")), access_log=False)


if __name__ == "__main__":
    main()
