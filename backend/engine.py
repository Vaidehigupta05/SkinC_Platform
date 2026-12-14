import json
import os
import uuid
from datetime import datetime
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

PHASE2_GUIDANCE = {
    "Bacterial_Infection": {
        "title": "Suspected Bacterial Skin Infection (e.g., Cellulitis / Impetigo)",
        "warning": "Do NOT apply cosmetic actives or home remedies. Bacterial infections can spread and require prompt medical evaluation.",
        "red_flags": "Seek urgent care if redness spreads rapidly, feels hot or swollen, oozes pus, or comes with fever or chills.",
    },
    "Fungal_Ringworm_Tinea": {
        "title": "Suspected Fungal Infection (e.g., Ringworm / Tinea)",
        "warning": "Avoid heavy creams or unprescribed steroids that can worsen fungal growth. Consult a doctor or pharmacist.",
        "red_flags": "Keep the area clean and dry, wash towels and linens separately, and avoid sharing personal items.",
    },
    "Nail_Fungus": {
        "title": "Suspected Nail Fungal Infection (Onychomycosis)",
        "warning": "Standard skin creams rarely penetrate nails effectively. Consult a dermatologist for proper assessment.",
        "red_flags": "Seek prompt care if the nail causes pain, lifts from the nail bed, or if you have diabetes or poor circulation.",
    },
    "Parasitic_Infestation": {
        "title": "Suspected Parasitic Skin Infestation (e.g., Scabies / Bites)",
        "warning": "Requires targeted medical treatment. Avoid scratching to prevent secondary bacterial infection.",
        "red_flags": "Consult a healthcare provider promptly, especially if itching worsens at night or close contacts have symptoms.",
    },
    "Viral_Infection": {
        "title": "Suspected Viral Skin Condition (e.g., Warts / Herpes / Viral Rash)",
        "warning": "Avoid irritating cosmetics or picking lesions. Have a clinician evaluate the rash for appropriate care.",
        "red_flags": "Seek urgent medical attention if blisters appear near the eyes or face, or if pain or fever develops.",
    },
}

CATALOG = {
    "Acne": {
        "remedies": [
            "Cleanse gently twice daily with lukewarm water—avoid harsh physical scrubs.",
            "Change pillowcases every 2–3 days and wipe down phone screens regularly.",
            "Use a cool compress for 5 minutes to calm inflamed spots without squeezing.",
        ],
        "products": [
            {"name": "Gentle Amino-Ceramide Cleanser", "step": "1. Cleanse", "skin_types": ["Oily", "Combination", "Normal", "Sensitive"], "allergens": ["Fragrance"]},
            {"name": "2% Salicylic Acid (BHA) Clarifying Gel", "step": "2. Treat", "skin_types": ["Oily", "Combination"], "allergens": ["Salicylic Acid", "Fragrance"]},
            {"name": "5% Niacinamide + Zinc Oil-Control Serum", "step": "2. Treat", "skin_types": ["Oily", "Combination", "Normal", "Sensitive"], "allergens": ["Niacinamide"]},
            {"name": "Non-Comedogenic Water-Gel Moisturizer", "step": "3. Moisturize", "skin_types": ["Oily", "Combination", "Normal"], "allergens": ["Fragrance"]},
            {"name": "Matte Oil-Free Broad-Spectrum SPF 50", "step": "4. Protect", "skin_types": ["Oily", "Combination", "Normal", "Sensitive"], "allergens": ["Fragrance"]},
        ],
    },
    "Blackheads": {
        "remedies": [
            "Hold a warm, damp cloth on the area for 2–3 minutes before cleansing to soften sebum.",
            "Avoid heavy oils or thick occlusive butters on congested areas.",
        ],
        "products": [
            {"name": "Salicylic Acid Pore-Clearing Cleanser", "step": "1. Cleanse", "skin_types": ["Oily", "Combination"], "allergens": ["Salicylic Acid", "Fragrance"]},
            {"name": "Kaolin & Bentonite Clay Mask (1x/week)", "step": "2. Treat", "skin_types": ["Oily", "Combination", "Normal"], "allergens": ["Fragrance", "Essential Oils"]},
            {"name": "Lightweight Hyaluronic Gel Cream", "step": "3. Moisturize", "skin_types": ["Oily", "Combination", "Normal", "Sensitive"], "allergens": ["Fragrance"]},
        ],
    },
    "Dark Spots": {
        "remedies": [
            "Apply broad-spectrum sunscreen every morning—UV exposure deepens dark spots.",
            "Avoid picking or scratching blemishes to reduce post-inflammatory pigmentation.",
        ],
        "products": [
            {"name": "10% Vitamin C + Ferulic Brightening Serum", "step": "2. Treat", "skin_types": ["Oily", "Combination", "Dry", "Normal"], "allergens": ["Fragrance"]},
            {"name": "2% Alpha Arbutin + Niacinamide Tone Serum", "step": "2. Treat", "skin_types": ["Oily", "Combination", "Dry", "Sensitive", "Normal"], "allergens": ["Niacinamide"]},
            {"name": "Broad-Spectrum SPF 50+ PA++++ Sunscreen", "step": "4. Protect", "skin_types": ["Oily", "Combination", "Dry", "Sensitive", "Normal"], "allergens": ["Fragrance"]},
        ],
    },
    "Pores": {
        "remedies": [
            "Blot excess oil gently during the day instead of washing repeatedly.",
            "Rinse off sweat after workouts to keep pores clear.",
        ],
        "products": [
            {"name": "pH-Balanced Foaming Gel Cleanser", "step": "1. Cleanse", "skin_types": ["Oily", "Combination", "Normal"], "allergens": ["Fragrance"]},
            {"name": "5% Niacinamide Pore-Refining Serum", "step": "2. Treat", "skin_types": ["Oily", "Combination", "Normal", "Sensitive"], "allergens": ["Niacinamide", "Fragrance"]},
            {"name": "Oil-Free Ceramide Barrier Lotion", "step": "3. Moisturize", "skin_types": ["Oily", "Combination", "Dry", "Normal", "Sensitive"], "allergens": ["Fragrance"]},
        ],
    },
    "Redness": {
        "remedies": [
            "Use a cool water compress for 5–10 minutes to soothe visible flushing.",
            "Pause strong exfoliating acids, retinoids, and hot showers until skin settles.",
        ],
        "products": [
            {"name": "Fragrance-Free Micellar Cream Cleanser", "step": "1. Cleanse", "skin_types": ["Sensitive", "Dry", "Combination", "Normal"], "allergens": ["Fragrance"]},
            {"name": "Centella Asiatica + Panthenol Calming Serum", "step": "2. Treat", "skin_types": ["Sensitive", "Dry", "Oily", "Combination", "Normal"], "allergens": ["Essential Oils"]},
            {"name": "Ceramide Barrier Repair Cream", "step": "3. Moisturize", "skin_types": ["Sensitive", "Dry", "Normal", "Combination"], "allergens": ["Fragrance"]},
            {"name": "100% Mineral Zinc Oxide SPF 50", "step": "4. Protect", "skin_types": ["Sensitive", "Dry", "Oily", "Combination", "Normal"], "allergens": ["Fragrance"]},
        ],
    },
    "Wrinkles": {
        "remedies": [
            "Aim for consistent sleep and steady daily hydration.",
            "Wear daily sunscreen and sunglasses outdoors to reduce UV-driven fine lines.",
        ],
        "products": [
            {"name": "Hydrating Cream Cleanser", "step": "1. Cleanse", "skin_types": ["Dry", "Normal", "Sensitive", "Combination"], "allergens": ["Fragrance"]},
            {"name": "Multi-Peptide + Hyaluronic Acid Serum", "step": "2. Treat", "skin_types": ["Dry", "Normal", "Combination", "Oily", "Sensitive"], "allergens": ["Fragrance"]},
            {"name": "0.3% Encapsulated Retinol Night Treatment", "step": "2. Treat", "skin_types": ["Normal", "Combination", "Dry", "Oily"], "allergens": ["Retinoids", "Fragrance"]},
            {"name": "Rich Ceramide + Squalane Barrier Cream", "step": "3. Moisturize", "skin_types": ["Dry", "Normal", "Sensitive"], "allergens": ["Fragrance"]},
        ],
    },
}


class SkinCEngine:
    def __init__(
        self,
        phase1_path: str = "models/phase1_mobilenetv2_finetuned.pth",
        phase2_path: str = "models/phase2_triage_mobilenetv2_best.pth",
        data_dir: str = "backend/data",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data_dir = data_dir
        self.uploads_dir = os.path.join(data_dir, "uploads")
        self.history_file = os.path.join(data_dir, "scan_history.json")
        os.makedirs(self.uploads_dir, exist_ok=True)

        p1_ckpt = torch.load(phase1_path, map_location=self.device)
        self.p1_classes = p1_ckpt["classes"]
        self.p1_model = self._build_mobilenet(len(self.p1_classes), p1_ckpt["model_state_dict"])

        p2_ckpt = torch.load(phase2_path, map_location=self.device)
        self.p2_classes = p2_ckpt["classes"]
        self.p2_model = self._build_mobilenet(len(self.p2_classes), p2_ckpt["model_state_dict"])

    def _build_mobilenet(self, num_classes: int, state_dict: dict) -> nn.Module:
        net = models.mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        net.load_state_dict(state_dict)
        return net.to(self.device).eval()

    def _predict(self, model: nn.Module, tensor: torch.Tensor) -> list[float]:
        with torch.no_grad():
            return torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

    def _build_recommendations(self, condition: str, confidence: float, profile: dict) -> dict:
        skin_type = profile.get("skin_type", "Normal")
        allergies = set(profile.get("allergies", []))
        lifestyle = profile.get("lifestyle", {})

        severity = "Mild" if confidence < 0.65 else ("Moderate" if confidence < 0.85 else "Severe")
        entry = CATALOG.get(condition, {"remedies": [], "products": []})

        safe_products = [
            prod for prod in entry["products"]
            if skin_type in prod["skin_types"] and not (set(prod["allergens"]) & allergies)
        ]

        remedies = list(entry["remedies"])
        if lifestyle.get("sun_exposure") == "High":
            remedies.append("Lifestyle tip (High Sun Exposure): Reapply SPF 50+ every 2 hours when outdoors.")
        if lifestyle.get("sleep_hours", 7) < 6:
            remedies.append("Lifestyle tip (Low Sleep): Aim for 7+ hours of sleep to support skin recovery.")
        if lifestyle.get("water_intake") == "Low":
            remedies.append("Lifestyle tip (Low Hydration): Drink water steadily throughout the day.")
        if lifestyle.get("stress_level") == "High":
            remedies.append("Lifestyle tip (High Stress): Keep your routine simple and soothing during high-stress periods.")

        return {
            "severity": severity,
            "refer_dermatologist": severity == "Severe",
            "home_remedies": remedies,
            "products": safe_products,
        }

    def analyze_scan(self, user_id: str, pil_image: Image.Image, profile: dict, triage_threshold: float = 0.50) -> dict:
        safe_user_id = user_id.strip().lower() or "default_user"
        scan_id = uuid.uuid4().hex[:10]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        saved_img_path = os.path.join(self.uploads_dir, f"{safe_user_id}_{scan_id}.jpg")

        rgb_img = pil_image.convert("RGB")
        rgb_img.save(saved_img_path, format="JPEG", quality=90)
        tensor = INFER_TRANSFORM(rgb_img).unsqueeze(0).to(self.device)

        p2_probs = self._predict(self.p2_model, tensor)
        p2_idx = max(range(len(p2_probs)), key=lambda i: p2_probs[i])
        p2_label = self.p2_classes[p2_idx]
        p2_conf = float(p2_probs[p2_idx])

        if p2_label != "Non_Infectious_Cosmetic" and p2_conf >= triage_threshold:
            guidance = PHASE2_GUIDANCE.get(p2_label, {
                "title": f"Suspected Medical Condition ({p2_label})",
                "warning": "Consult a licensed dermatologist rather than using cosmetic products.",
                "red_flags": "Seek prompt medical care if symptoms worsen or spread.",
            })
            record = {
                "scan_id": scan_id,
                "timestamp": timestamp,
                "user_id": safe_user_id,
                "image_path": saved_img_path,
                "stage": "phase2_triage",
                "condition": p2_label,
                "confidence": round(p2_conf, 4),
                "severity": "Medical Triage Alert",
                "refer_dermatologist": True,
                "guidance": guidance,
                "home_remedies": [],
                "products": [],
                "profile_snapshot": profile,
            }
        else:
            p1_probs = self._predict(self.p1_model, tensor)
            p1_idx = max(range(len(p1_probs)), key=lambda i: p1_probs[i])
            p1_label = self.p1_classes[p1_idx]
            p1_conf = float(p1_probs[p1_idx])
            rec = self._build_recommendations(p1_label, p1_conf, profile)

            record = {
                "scan_id": scan_id,
                "timestamp": timestamp,
                "user_id": safe_user_id,
                "image_path": saved_img_path,
                "stage": "phase1_cosmetic",
                "condition": p1_label,
                "confidence": round(p1_conf, 4),
                "all_scores": {c: round(float(p), 4) for c, p in zip(self.p1_classes, p1_probs)},
                **rec,
                "profile_snapshot": profile,
            }

        self._save_record(safe_user_id, record)
        return record

    def _save_record(self, user_id: str, record: dict) -> None:
        all_data = {}
        if os.path.exists(self.history_file):
            with open(self.history_file, "r", encoding="utf-8") as f:
                all_data = json.load(f)
        all_data.setdefault(user_id, []).append(record)
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(all_data, f, indent=2)

    def get_user_history(self, user_id: str) -> list[dict]:
        safe_user_id = user_id.strip().lower() or "default_user"
        if not os.path.exists(self.history_file):
            return []
        with open(self.history_file, "r", encoding="utf-8") as f:
            return json.load(f).get(safe_user_id, [])