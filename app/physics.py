class PhysicsSimulator:
    def __init__(self, friction: float = 0.985):
        self.friction = friction

    def simulate_step(self, balls, bounds, steps: int = 60):
        bx, by, bw, bh = bounds
        state, history = [dict(b) for b in balls], []
        for _ in range(steps):
            for b in state:
                b["x"] += b.get("vx", 0)
                b["y"] += b.get("vy", 0)
                b["vx"] = b.get("vx", 0) * self.friction
                b["vy"] = b.get("vy", 0) * self.friction
                r = b.get("radius", 10)
                if b["x"] - r < bx or b["x"] + r > bx + bw:
                    b["vx"] = -b["vx"]
                if b["y"] - r < by or b["y"] + r > by + bh:
                    b["vy"] = -b["vy"]
            history.append([{"x": round(b["x"], 1), "y": round(b["y"], 1)} for b in state])
        return history
