import argparse
import json
from collections import deque
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

# Color definitions (OpenCV HSV: H 0-179, S 0-255, V 0-255)
HUE_RANGES = {
    "green":  [((35, 40, 40), (85, 255, 255))],
    "yellow": [((20, 60, 60), (34, 255, 255))],
    "orange": [((8, 80, 80), (19, 255, 255))],
    "red":    [((0, 80, 60), (7, 255, 255)), ((170, 80, 60), (179, 255, 255))],
    "purple": [((125, 40, 40), (155, 255, 255))],
}
DARK_SPOT_MAX_VALUE = 60

# Ripeness profiles: (stage, {color: min_ratio}, description). First match wins.
PROFILES: dict[str, dict[str, Any]] = {
    "Banana": {"rules": [
        ("OVERRIPE", {"dark": 0.12}, "dark/brown spots"),
        ("RIPE", {"yellow": 0.45}, "yellow surface"),
        ("UNRIPE", {"green": 0.35}, "green surface")]},
    "Mango": {"rules": [
        ("OVERRIPE", {"dark": 0.15}, "dark spots / bruising"),
        ("RIPE", {"orange": 0.30, "yellow": 0.35}, "yellow-orange surface"),
        ("UNRIPE", {"green": 0.35}, "green surface")]},
    "Tomato": {"rules": [
        ("OVERRIPE", {"dark": 0.15}, "dark/soft spots"),
        ("RIPE", {"red": 0.45}, "deep red surface"),
        ("UNRIPE", {"green": 0.35, "orange": 0.30}, "green/orange, not fully red")]},
    "Papaya": {"rules": [
        ("OVERRIPE", {"dark": 0.15}, "dark/bruised spots"),
        ("RIPE", {"orange": 0.30, "yellow": 0.35}, "yellow-orange surface"),
        ("UNRIPE", {"green": 0.35}, "green surface")]},
    "Pineapple": {"rules": [
        ("OVERRIPE", {"dark": 0.18}, "dark/brown patches"),
        ("RIPE", {"yellow": 0.40}, "golden-yellow skin"),
        ("UNRIPE", {"green": 0.35}, "green skin")]},
    "Guava": {"rules": [
        ("OVERRIPE", {"dark": 0.15}, "dark/soft spots"),
        ("RIPE", {"yellow": 0.25}, "pale yellow-green skin"),
        ("UNRIPE", {"green": 0.40}, "deep green skin")]},
    "Avocado": {"rules": [
        ("RIPE", {"dark": 0.35}, "dark green/near-black skin"),
        ("UNRIPE", {"green": 0.45}, "bright green skin")],
        "uncertain": "check softness too"},
    "Rambutan": {"rules": [
        ("OVERRIPE", {"dark": 0.20}, "blackened spines/skin"),
        ("RIPE", {"red": 0.35}, "red skin"),
        ("UNRIPE", {"green": 0.35}, "green skin")]},
    "Watermelon": {"rules": [
        ("OVERRIPE", {"dark": 0.20}, "dark/rotten patches"),
        ("RIPE", {"yellow": 0.15}, "yellow field spot"),
        ("UNRIPE", {"green": 0.40}, "solid green rind")]},
    "Dragonfruit": {"rules": [
        ("OVERRIPE", {"dark": 0.20}, "shriveled/dark bracts"),
        ("RIPE", {"purple": 0.35, "red": 0.30}, "deep pink-magenta skin"),
        ("UNRIPE", {"green": 0.30}, "green tips/bracts")]},
    "StarApple": {"rules": [
        ("OVERRIPE", {"dark": 0.20}, "dark/wrinkled skin"),
        ("RIPE", {"purple": 0.35}, "deep purple skin"),
        ("UNRIPE", {"green": 0.35}, "green skin")]},
    "Jackfruit": {"rules": [
        ("OVERRIPE", {"dark": 0.18}, "dark/fermenting patches"),
        ("RIPE", {"yellow": 0.30, "orange": 0.20}, "yellow-brown rind"),
        ("UNRIPE", {"green": 0.40}, "spiky green rind")]},
    "Calamansi": {"rules": [
        ("OVERRIPE", {"dark": 0.15}, "dark/soft spots"),
        ("RIPE", {"yellow": 0.30, "orange": 0.25}, "yellow-orange peel"),
        ("UNRIPE", {"green": 0.35}, "green peel")]},
    "Generic": {"rules": [
        ("OVERRIPE", {"dark": 0.20}, "dark/soft spots"),
        ("RIPE", {"yellow": 0.35, "orange": 0.35, "red": 0.35, "purple": 0.35},
         "ripe-colored surface"),
        ("UNRIPE", {"green": 0.40}, "green surface")]},
}

CLIP_NAMES = {
    "StarApple": "star apple (caimito)",
    "Dragonfruit": "dragon fruit (pitaya)",
    "Calamansi": "calamansi (small green citrus)",
}
EXTRA_FRUITS = ["apple", "orange", "lemon", "strawberry", "grapes", "pear",
                "peach", "lychee", "kiwi", "plum", "santol"]
NOT_FRUIT = ["a person's hand", "a person's face", "an empty table",
             "a blank wall", "a phone", "a cup"]

MIN_CONFIDENCE = 0.35
INFER_EVERY = 8
SMOOTHING = 5
MODEL_ID = "openai/clip-vit-base-patch32"

STAGE_COLORS = {  # BGR
    "UNRIPE": (60, 200, 60),
    "RIPE": (0, 215, 255),
    "OVERRIPE": (0, 80, 200),
}
GRAY = (170, 170, 170)

# Measuring colors
def analyze_roi(hsv_roi):
    total = hsv_roi.shape[0] * hsv_roi.shape[1]
    ratios: dict[str, float] = {}
    for name, ranges in HUE_RANGES.items():
        count = sum(
            cv2.countNonZero(cv2.inRange(hsv_roi, np.array(lo), np.array(hi)))
            for lo, hi in ranges
        )
        ratios[name] = min(count / total, 1.0)
    ratios["dark"] = float((hsv_roi[:, :, 2] < DARK_SPOT_MAX_VALUE).sum()) / total
    return ratios

# Deciding ripeness
def classify(profile, ratios):
    """Always returns UNRIPE, RIPE or OVERRIPE (closest guess if nothing matches)."""
    for stage, thresholds, label in profile["rules"]:
        hits = [ratios.get(c, 0.0) for c, t in thresholds.items() if ratios.get(c, 0.0) > t]
        if hits:
            return stage, f"{max(hits) * 100:.0f}% {label}"

    best = (-1.0, "UNRIPE", "no color match", 0.0)
    for stage, thresholds, label in profile["rules"]:
        for c, t in thresholds.items():
            r = ratios.get(c, 0.0)
            if r / t > best[0]:
                best = (r / t, stage, label, r)
    _, stage, label, r = best
    return stage, f"~{r * 100:.0f}% {label} ({profile.get('uncertain', 'low confidence')})"

# Extra rules
def load_profiles(path):
    """Merge extra fruit profiles from JSON:
    {"Lychee": {"rules": [["RIPE", {"red": 0.4}, "red skin"], ...]}}"""
    with open(path, encoding="utf-8") as f:
        extra = json.load(f)
    for name, prof in extra.items():
        prof["rules"] = [(stage, limits, label) for stage, limits, label in prof["rules"]]
        PROFILES[name] = prof


# Fruit identification (CLIP zero-shot)
def build_candidates():
    """List of (display_name, profile_key_or_None, clip_prompt)."""
    cands: list[tuple[str, Optional[str], str]] = []
    for name in PROFILES:
        if name == "Generic":
            continue
        text = CLIP_NAMES.get(name, name.lower())
        cands.append((name, name, f"a photo of a {text}, a fruit"))
    known = {c[0].lower() for c in cands}
    for fruit in EXTRA_FRUITS:
        if fruit.lower() not in known:
            cands.append((fruit.capitalize(), "Generic", f"a photo of a {fruit}, a fruit"))
    for text in NOT_FRUIT:
        cands.append((text, None, f"a photo of {text}"))
    return cands


class FruitIdentifier:
    def __init__(self, candidates):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CLIP model on {self.device} (first run downloads ~600 MB)...")
        model: Any = CLIPModel.from_pretrained(MODEL_ID)
        self.model = model.to(self.device).eval()
        self.processor: Any = CLIPProcessor.from_pretrained(MODEL_ID)

        prompts = [c[2] for c in candidates]
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            feats = self._tensor(self.model.get_text_features(**inputs))
        self.text_feats = feats / feats.norm(dim=-1, keepdim=True)

    def _tensor(self, out: Any) -> Any:
        return out if isinstance(out, self.torch.Tensor) else out.pooler_output

    def predict(self, bgr_roi):
        """Return a probability vector over the candidates."""
        torch = self.torch
        img = Image.fromarray(cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            f = self._tensor(self.model.get_image_features(**inputs))
            f = f / f.norm(dim=-1, keepdim=True)
            logits = 100.0 * f @ self.text_feats.T
            return logits.softmax(dim=-1)[0].cpu().numpy()

# UI
def draw_ui(frame, box, title, stage, detail, mode):
    x1, y1, x2, y2 = box
    h = frame.shape[0]
    color = STAGE_COLORS.get(stage or "", GRAY)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(frame, (10, 10), (500, 110), (20, 20, 20), -1)
    cv2.putText(frame, title, (22, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, stage or "---", (22, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)
    cv2.putText(frame, detail, (22, 96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Mode: {mode}  --  [m] auto/manual  [n/p] switch fruit  [q] quit",
                (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Auto fruit ID + ripeness scanner")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--profiles", help="JSON file with extra fruit profiles")
    args = parser.parse_args()

    if args.profiles:
        load_profiles(args.profiles)

    candidates = build_candidates()
    identifier = FruitIdentifier(candidates)
    history: deque = deque(maxlen=SMOOTHING)

    manual_names = [n for n in PROFILES if n != "Generic"]
    manual_idx = 0
    auto_mode = True

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open the webcam. Check your camera or try a different --camera index.")
        return

    window = "Fruit Ripeness Scanner"
    cv2.namedWindow(window)
    frame_count = 0
    print("Running. Hold a fruit inside the box.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        bw, bh = int(w * 0.4), int(h * 0.4)
        x1, y1 = (w - bw) // 2, (h - bh) // 2
        x2, y2 = x1 + bw, y1 + bh
        roi = frame[y1:y2, x1:x2]

        fruit_name, profile, conf = None, None, None

        if auto_mode:
            if frame_count % INFER_EVERY == 0:
                history.append(identifier.predict(roi))
            if history:
                avg = np.mean(history, axis=0)
                k = int(avg.argmax())
                name, profile_key, _ = candidates[k]
                conf = float(avg[k])
                if profile_key is not None and conf >= MIN_CONFIDENCE:
                    fruit_name, profile = name, PROFILES[profile_key]
        else:
            fruit_name = manual_names[manual_idx]
            profile = PROFILES[fruit_name]

        if profile is not None:
            blurred = cv2.GaussianBlur(roi, (5, 5), 0)
            stage, detail = classify(profile, analyze_roi(cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)))
            title = f"Fruit: {fruit_name}" + (f" ({conf * 100:.0f}% sure)" if conf else "")
        else:
            stage, detail = None, "Place a fruit inside the box"
            title = "No fruit detected"

        draw_ui(frame, (x1, y1, x2, y2), title, stage, detail, "AUTO" if auto_mode else "MANUAL")
        cv2.imshow(window, frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            auto_mode = not auto_mode
            history.clear()
        elif key == ord("n") and not auto_mode:
            manual_idx = (manual_idx + 1) % len(manual_names)
        elif key == ord("p") and not auto_mode:
            manual_idx = (manual_idx - 1) % len(manual_names)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()