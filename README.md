# Schema Alignment Tool

Schema Alignment Tool provides a FastAPI backend and React (Vite) frontend for experimenting with schema-alignment pipelines. Use it locally with Python and Node.js or run both services together through Docker Compose.

## Backend Setup

1. Ensure Python 3.10+ is available.
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Start the API with Uvicorn:
   ```bash
   uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
   ```

## Frontend Setup

1. Ensure Node.js 18+ and npm are available.
2. Install dependencies:
   ```bash
   cd frontend
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
   The app runs on `http://localhost:5173` and expects the backend at `http://localhost:8000`.

## Docker Compose

Build and run backend and frontend together:
```bash
docker compose up --build
```
The backend listens on `http://localhost:8000` and the frontend on `http://localhost:5173`.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
