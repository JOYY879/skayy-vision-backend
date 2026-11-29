import math

class BilliardGeometry:
    @staticmethod
    def calculate_ghost_ball(target, pocket, ball_radius):
        dx, dy = pocket["x"] - target["x"], pocket["y"] - target["y"]
        dist = math.hypot(dx, dy) or 1.0
        return (target["x"] - (dx / dist) * 2 * ball_radius, target["y"] - (dy / dist) * 2 * ball_radius)

    @staticmethod
    def calculate_shot(cue, target, pocket, bounds):
        radius = cue.get("radius", 12)
        gx, gy = BilliardGeometry.calculate_ghost_ball(target, pocket, radius)
        dx, dy = gx - cue["x"], gy - cue["y"]
        angle_deg = round(math.degrees(math.atan2(dy, dx)), 2)
        cue_to_ghost = math.hypot(dx, dy)
        target_to_pocket = math.hypot(pocket["x"] - target["x"], pocket["y"] - target["y"])
        total_dist = cue_to_ghost + target_to_pocket
        diag = max(1.0, math.hypot(bounds[2], bounds[3]))
        power = round(min(1.0, max(0.15, (total_dist / diag) * 1.15)), 2)
        score = round(max(1.0, 100.0 - (total_dist / diag) * 65.0), 2)
        return {
            "angle_degrees": angle_deg,
            "power": power,
            "score": score,
            "contact_point": {"x": round(gx, 1), "y": round(gy, 1)},
            "trajectory": [{"x": cue["x"], "y": cue["y"]}, {"x": round(gx, 1), "y": round(gy, 1)}, {"x": pocket["x"], "y": pocket["y"]}]
        }

    @staticmethod
    def predict_wall_bounce(start, angle_deg, bounds, max_bounces=2):
        bx, by, bw, bh = bounds
        x, y = start
        rad = math.radians(angle_deg)
        vx, vy = math.cos(rad), math.sin(rad)
        points = [{"x": round(x, 1), "y": round(y, 1)}]
        for _ in range(max_bounces):
            tx = ((bx + bw - x) / vx) if vx > 0 else ((bx - x) / vx) if vx < 0 else float("inf")
            ty = ((by + bh - y) / vy) if vy > 0 else ((by - y) / vy) if vy < 0 else float("inf")
            t = min(tx, ty)
            if t == float("inf") or t <= 0:
                break
            x, y = x + vx * t, y + vy * t
            points.append({"x": round(x, 1), "y": round(y, 1)})
            if tx < ty:
                vx = -vx
            else:
                vy = -vy
        return points

    @classmethod
    def rank_shots(cls, cue, targets, pockets, bounds, top_k=3):
        candidates = []
        for target in targets:
            for pocket in pockets:
                shot = cls.calculate_shot(cue, target, pocket, bounds)
                shot["target"] = target
                shot["pocket"] = pocket
                shot["wall_bounce_preview"] = cls.predict_wall_bounce((cue["x"], cue["y"]), shot["angle_degrees"], bounds)
                candidates.append(shot)
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates[:top_k]
