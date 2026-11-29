import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Form, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from typing import List, Dict
from app.auth import verify_api_key, API_KEY
from app.vision import BilliardVision
from app.geometry import BilliardGeometry
from app.physics import PhysicsSimulator

app = FastAPI(title="SKAYY CLIENT Vision API", version="2.0.0")

class CalculateRequest(BaseModel):
    cue_ball: Dict[str, float]
    target_balls: List[Dict[str, float]]
    pockets: List[Dict[str, float]]
    table_bounds: List[int]

class SimulationRequest(BaseModel):
    balls: List[Dict[str, float]]
    table_bounds: List[int]
    steps: int = 60

def decode_image(file_bytes: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Gambar tidak valid.")
    return img

@app.get("/")
async def root():
    return {"service": "SKAYY_VISION_ENGINE", "status": "running", "docs": "/docs"}

@app.get("/api/status")
async def get_status(_: str = Depends(verify_api_key)):
    return {"status": "online", "version": "2.0.0", "websocket": "/ws/analyze"}

@app.post("/api/detect")
async def detect_objects(image: UploadFile = File(...), sensitivity: float = Form(1.0), _: str = Depends(verify_api_key)):
    img = decode_image(await image.read())
    vision = BilliardVision(sensitivity=sensitivity)
    bounds = vision.detect_table_bounds(img)
    if not bounds:
        raise HTTPException(status_code=422, detail="Meja tidak terdeteksi.")
    balls = vision.detect_balls(img, bounds)
    return {"table_bounds": bounds, "pockets": vision.get_pockets(bounds), **balls}

@app.post("/api/calculate")
async def calculate_best_shot(req: CalculateRequest, _: str = Depends(verify_api_key)):
    if not req.target_balls or not req.pockets:
        raise HTTPException(status_code=400, detail="Data bola atau lubang kosong.")
    ranked = BilliardGeometry.rank_shots(req.cue_ball, req.target_balls, req.pockets, tuple(req.table_bounds))
    return {"best_shot": ranked[0], "candidates": ranked}

@app.post("/api/analyze")
async def full_analyze(image: UploadFile = File(...), sensitivity: float = Form(1.0), api_key: str = Depends(verify_api_key)):
    det = await detect_objects(image=image, sensitivity=sensitivity, _=api_key)
    if not det["cue_ball"] or not det["target_balls"]:
        return {"detection": det, "best_shot": None, "candidates": []}
    ranked = BilliardGeometry.rank_shots(det["cue_ball"], det["target_balls"], det["pockets"], tuple(det["table_bounds"]))
    return {"detection": det, "best_shot": ranked[0], "candidates": ranked}

@app.post("/api/simulation")
async def run_simulation(req: SimulationRequest, _: str = Depends(verify_api_key)):
    frames = PhysicsSimulator().simulate_step(req.balls, tuple(req.table_bounds), req.steps)
    return {"frames_count": len(frames), "frames": frames}

@app.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket):
    if websocket.query_params.get("api_key") != API_KEY:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    sensitivity = 1.0
    try:
        while True:
            msg = await websocket.receive()
            if "text" in msg:
                try:
                    sensitivity = max(0.5, min(2.0, float(msg["text"])))
                    await websocket.send_json({"type": "config", "sensitivity": sensitivity})
                except ValueError:
                    await websocket.send_json({"type": "error", "detail": "Sensitivitas harus angka."})
            elif "bytes" in msg and msg["bytes"]:
                img = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    await websocket.send_json({"type": "error", "detail": "Frame bytes tidak valid."})
                    continue
                vision = BilliardVision(sensitivity=sensitivity)
                bounds = vision.detect_table_bounds(img)
                if not bounds:
                    await websocket.send_json({"type": "frame_result", "detected": False})
                    continue
                balls = vision.detect_balls(img, bounds)
                pockets = vision.get_pockets(bounds)
                ranked = BilliardGeometry.rank_shots(balls["cue_ball"], balls["target_balls"], pockets, bounds) if (balls["cue_ball"] and balls["target_balls"]) else []
                await websocket.send_json({
                    "type": "frame_result", "detected": True, "table_bounds": bounds,
                    "balls": balls, "best_shot": ranked[0] if ranked else None, "candidates": ranked
                })
    except WebSocketDisconnect:
        pass
