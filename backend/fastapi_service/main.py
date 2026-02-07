from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import asyncio
import httpx
from datetime import datetime
import json

app = FastAPI(
    title="Fake News Detector - FastAPI Microservice",
    description="Async batch processing and real-time notifications",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass

manager = ConnectionManager()

# Models
class Article(BaseModel):
    text: Optional[str] = None
    url: Optional[str] = None

class BatchRequest(BaseModel):
    articles: List[Article]

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    lstm_confidence: float
    bert_confidence: float
    consensus_score: float
    text_snippet: str

# Flask backend URL
FLASK_BACKEND = "http://127.0.0.1:5000"

@app.get("/")
async def root():
    return {
        "service": "FastAPI Microservice",
        "status": "running",
        "features": [
            "Batch processing",
            "WebSocket notifications",
            "Async request handling",
            "Auto-generated API docs at /docs"
        ]
    }

@app.post("/batch/predict", response_model=List[PredictionResponse])
async def batch_predict(batch: BatchRequest):
    """
    Process multiple articles in parallel (batch processing)
    Much faster than processing one by one!
    """
    results = []
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        tasks = []
        for article in batch.articles:
            task = client.post(
                f"{FLASK_BACKEND}/predict_with_bert",
                json={"text": article.text, "url": article.url}
            )
            tasks.append(task)
        
        # Process all requests in parallel
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        for idx, response in enumerate(responses):
            if isinstance(response, Exception):
                results.append({
                    "prediction": "Error",
                    "confidence": 0.0,
                    "lstm_confidence": 0.0,
                    "bert_confidence": 0.0,
                    "consensus_score": 0.0,
                    "text_snippet": f"Error: {str(response)}"
                })
            else:
                try:
                    data = response.json()
                    results.append(data)
                    
                    # Broadcast to WebSocket clients
                    await manager.broadcast({
                        "type": "prediction",
                        "data": {
                            "article_number": idx + 1,
                            "prediction": data.get("prediction"),
                            "confidence": data.get("confidence"),
                            "timestamp": datetime.utcnow().isoformat()
                        }
                    })
                except:
                    results.append({
                        "prediction": "Error",
                        "confidence": 0.0,
                        "lstm_confidence": 0.0,
                        "bert_confidence": 0.0,
                        "consensus_score": 0.0,
                        "text_snippet": "Failed to parse response"
                    })
    
    return results

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time notifications
    Connect to this to receive live updates
    """
    await manager.connect(websocket)
    try:
        await websocket.send_json({
            "type": "connection",
            "message": "Connected to FastAPI WebSocket"
        })
        
        while True:
            # Keep connection alive
            data = await websocket.receive_text()
            await websocket.send_json({
                "type": "echo",
                "message": f"Received: {data}"
            })
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    # Check if Flask backend is accessible
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{FLASK_BACKEND}/health")
            flask_status = "connected" if response.status_code == 200 else "disconnected"
    except:
        flask_status = "disconnected"
    
    return {
        "status": "running",
        "flask_backend": flask_status,
        "active_websocket_connections": len(manager.active_connections)
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("FASTAPI MICROSERVICE - Starting...")
    print("="*60)
    print("📡 API Docs: http://127.0.0.1:8000/docs")
    print("🔌 WebSocket: ws://127.0.0.1:8000/ws")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)