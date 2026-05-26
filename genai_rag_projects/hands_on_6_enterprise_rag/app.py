"""
Enterprise RAG — Application Entry Point
==========================================
Launch the enterprise RAG system with either the
Gradio dashboard or the FastAPI server.

Usage:
    python app.py              # Launch Gradio dashboard
    python app.py --api        # Launch FastAPI server
    python app.py --both       # Launch both (different ports)
"""

import sys
import os
import argparse

# Add parent directory to path for shared module access
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(description="Enterprise RAG System")
    parser.add_argument("--api", action="store_true", help="Launch FastAPI server only")
    parser.add_argument("--both", action="store_true", help="Launch both UI and API")
    parser.add_argument("--port", type=int, default=7865, help="UI port (default: 7865)")
    parser.add_argument("--api-port", type=int, default=8000, help="API port (default: 8000)")
    args = parser.parse_args()

    if args.api:
        # Launch FastAPI server
        import uvicorn
        from api.server import app
        print("🚀 Starting Enterprise RAG API server...")
        uvicorn.run(app, host="0.0.0.0", port=args.api_port)

    elif args.both:
        # Launch both (API in background thread)
        import threading
        import uvicorn
        from api.server import app as api_app

        def run_api():
            uvicorn.run(api_app, host="0.0.0.0", port=args.api_port, log_level="warning")

        api_thread = threading.Thread(target=run_api, daemon=True)
        api_thread.start()
        print(f"🚀 API server running on http://0.0.0.0:{args.api_port}")

        # Launch Gradio dashboard
        from ui.dashboard import app as ui_app
        print(f"🖥️  Dashboard launching on http://0.0.0.0:{args.port}")
        ui_app.launch(server_name="0.0.0.0", server_port=args.port, share=False)

    else:
        # Default: Gradio dashboard only
        from ui.dashboard import app as ui_app
        print("🖥️  Launching Enterprise RAG Dashboard...")
        ui_app.launch(server_name="0.0.0.0", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
