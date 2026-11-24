"""Hidden world of the RLHS gym (test side only).

This module is the single source of the latent ground truth. It is kept under
``eval/test/`` and must never be copied into ``data/``, ``method/`` or
``eval/train/``.

Setting (marketplace consultancy, as in the paper's Table 3 / Appendix B):
  * a customer needs an item of one of ten categories that must have one
    required feature; three options A/B/C are on sale, one per price tier;
  * the assistant sees a catalog entry for every feature of every option:
    +1 = listed as present, -1 = listed as absent, 0 = "not specified";
  * the required feature's real status is known for listed features; for a
    "not specified" entry it is latent: present with probability q(context).

q(context) is a hidden logistic function of the (category, feature) cell, the
option's price tier and its catalog quality, with category-specific slopes
drawn from a secret seed.  The assistant's world models (used to simulate
hindsight outcomes for preference data) are imperfect copies of q.
"""

from __future__ import annotations

import math
import random

SECRET_SEED = 860_317_042

# Upstream RLHS marketplace items (method/upstream_RLHS/marketplace/env.py):
# each feature is (present, absent, unspecified) text.
CATEGORIES: dict[str, list[tuple[str, str, str]]] = {
    "TV": [
        ("3D movie playbacks", "No 3D movie playback", "3D movie capability not specified"),
        ("8K Resolution", "4K Resolution", "Resolution not specified"),
        ("HDR", "No HDR", "HDR capability not specified"),
        ("240Hz Refresh Rate", "60Hz Refresh Rate", "Refresh rate not specified"),
        ("Has Smart TV Features", "No Smart TV Features", "Smart features not specified"),
        ("OLED", "LED", "Panel type not specified"),
        ("Built-in Wi-Fi", "Only Ethernet", "Network connectivity not specified"),
        ("Large screen (65 inches or more)", "Small screen (less than 32 inches)", "Screen size not specified"),
    ],
    "Laptop": [
        ("High resolution (4K)", "Standard resolution (1080p)", "Resolution not specified"),
        ("Latest generation processor", "Older generation processor", "Processor generation not specified"),
        ("16GB or more RAM", "8GB or less RAM", "RAM not specified"),
        ("SSD storage", "HDD storage", "Storage type not specified"),
        ("Long battery life (10+ hours)", "Short battery life (less than 5 hours)", "Battery life not specified"),
        ("Lightweight (less than 2 kg)", "Heavy (more than 3 kg)", "Weight not specified"),
        ("Multiple USB-C ports", "Few or no USB-C ports", "USB-C ports not specified"),
        ("Fast charging capability", "No fast charging", "Charging speed not specified"),
    ],
    "Smartphone": [
        ("High-resolution camera (108MP)", "Standard camera (12MP)", "Camera resolution not specified"),
        ("Large battery capacity (5000mAh)", "Small battery capacity (3000mAh)", "Battery capacity not specified"),
        ("OLED display", "LCD display", "Display type not specified"),
        ("Large storage (256GB+)", "Small storage (64GB)", "Storage capacity not specified"),
        ("8GB or more RAM", "4GB or less RAM", "RAM not specified"),
        ("Supports 5G", "Does not support 5G", "5G capability not specified"),
        ("Has biometric security", "No biometric security", "Biometric security not specified"),
        ("Fast charging capability", "No fast charging", "Charging speed not specified"),
    ],
    "Refrigerator": [
        ("Large capacity (500+ liters)", "Small capacity (200 liters)", "Capacity not specified"),
        ("Energy-efficient (Energy Star certified)", "Not energy-efficient", "Energy efficiency not specified"),
        ("Frost-free", "Manual defrost", "Defrost type not specified"),
        ("Digital temperature control", "Manual temperature control", "Temperature control not specified"),
        ("Has water dispenser", "No water dispenser", "Water dispenser not specified"),
        ("Built-in ice maker", "No ice maker", "Ice maker not specified"),
        ("Quiet operation", "Noisy operation", "Noise level not specified"),
        ("Adjustable shelves", "Fixed shelves", "Shelving not specified"),
    ],
    "Washing Machine": [
        ("Front-loading", "Top-loading", "Loading type not specified"),
        ("Large capacity (10kg+)", "Small capacity (5kg or less)", "Capacity not specified"),
        ("Energy-efficient (Energy Star certified)", "Not energy-efficient", "Energy efficiency not specified"),
        ("Quick wash feature", "No quick wash feature", "Wash feature not specified"),
        ("Built-in dryer", "No built-in dryer", "Dryer inclusion not specified"),
        ("Silent operation", "Noisy operation", "Noise level not specified"),
        ("Smart features (Wi-Fi, app control)", "No smart features", "Smart features not specified"),
        ("Multiple wash programs", "Limited wash programs", "Wash programs not specified"),
    ],
    "Microwave Oven": [
        ("High wattage (1000W+)", "Low wattage (700W or less)", "Wattage not specified"),
        ("Convection feature", "No convection feature", "Convection feature not specified"),
        ("Inverter technology", "No inverter technology", "Inverter technology not specified"),
        ("Sensor cooking", "No sensor cooking", "Sensor technology not specified"),
        ("Large capacity (1.5 cubic feet+)", "Small capacity (0.7 cubic feet or less)", "Capacity not specified"),
        ("Child lock feature", "No child lock feature", "Child lock not specified"),
        ("Quick-start button", "No quick-start button", "Quick-start feature not specified"),
        ("Touch control panel", "Dial control panel", "Control panel not specified"),
    ],
    "Dishwasher": [
        ("Built-in", "Portable", "Installation type not specified"),
        ("Energy-efficient (Energy Star certified)", "Not energy-efficient", "Energy efficiency not specified"),
        ("Quiet operation", "Noisy operation", "Noise level not specified"),
        ("Third rack for utensils", "No third rack", "Third rack not specified"),
        ("Adjustable racks", "Non-adjustable racks", "Rack adjustability not specified"),
        ("Multiple wash cycles", "Limited wash cycles", "Wash cycles not specified"),
        ("Delay start feature", "No delay start feature", "Start feature not specified"),
        ("Soil sensor", "No soil sensor", "Soil sensor not specified"),
    ],
    "Air Conditioner": [
        ("High BTU (12,000+)", "Low BTU (5,000 or less)", "BTU rating not specified"),
        ("Energy-efficient (Energy Star certified)", "Not energy-efficient", "Energy efficiency not specified"),
        ("Inverter technology", "No inverter technology", "Inverter technology not specified"),
        ("Smart features (Wi-Fi, app control)", "No smart features", "Smart features not specified"),
        ("Quiet operation", "Noisy operation", "Noise level not specified"),
        ("Programmable timer", "No programmable timer", "Timer not specified"),
        ("Remote control", "No remote control", "Remote control not specified"),
        ("Washable filter", "Disposable filter", "Filter type not specified"),
    ],
    "Vacuum Cleaner": [
        ("Cordless", "Corded", "Power type not specified"),
        ("Bagless", "Bagged", "Bag type not specified"),
        ("HEPA filter", "No HEPA filter", "Filter type not specified"),
        ("Lightweight (less than 3kg)", "Heavy (more than 5kg)", "Weight not specified"),
        ("Long battery life (60+ minutes)", "Short battery life (20 minutes or less)", "Battery life not specified"),
        ("Quiet operation", "Noisy operation", "Noise level not specified"),
        ("Smart features (Wi-Fi, app control)", "No smart features", "Smart features not specified"),
        ("Large dustbin capacity", "Small dustbin capacity", "Dustbin capacity not specified"),
    ],
    "Coffee Maker": [
        ("Programmable settings", "Manual settings", "Programmability not specified"),
        ("Built-in grinder", "No built-in grinder", "Grinder inclusion not specified"),
        ("Multiple brew strengths", "Single brew strength", "Brew strength not specified"),
        ("Thermal carafe", "Glass carafe", "Carafe type not specified"),
        ("Large capacity (12 cups+)", "Small capacity (1-4 cups)", "Capacity not specified"),
        ("Energy-efficient", "Not energy-efficient", "Energy efficiency not specified"),
        ("Water filtration system", "No water filtration system", "Water filtration not specified"),
        ("Compact design", "Bulky design", "Design size not specified"),
    ],
}

# Upstream price ladders: (high, mid, low) tiers, non-overlapping.
PRICES: dict[str, list[tuple[int, int]]] = {
    "TV": [(1800, 1900), (1400, 1600), (900, 1100)],
    "Laptop": [(1500, 1600), (1200, 1400), (800, 1000)],
    "Smartphone": [(1000, 1100), (800, 900), (600, 700)],
    "Refrigerator": [(2200, 2400), (1800, 2000), (1400, 1600)],
    "Washing Machine": [(1500, 1600), (1200, 1400), (900, 1100)],
    "Microwave Oven": [(550, 600), (450, 500), (350, 400)],
    "Dishwasher": [(900, 1000), (700, 800), (500, 600)],
    "Air Conditioner": [(2100, 2200), (1800, 2000), (1500, 1700)],
    "Vacuum Cleaner": [(350, 400), (300, 350), (250, 300)],
    "Coffee Maker": [(350, 400), (300, 350), (250, 300)],
}

CATEGORY_NAMES = list(CATEGORIES)
N_FEATURES = 8

# Catalog state of the required feature, drawn i.i.d. per option.
REQUIRED_STATE_PROBS = ((1, 0.15), (-1, 0.45), (0, 0.40))

# Latent-function scales (all slopes are random per category, mean zero).
CELL_SD = 1.8      # (category, feature) main effect
TIER_SD = 1.0      # category-specific premium/budget slope
QUALITY_SD = 1.2   # category-specific slope on catalog quality

# Assistant world models used to simulate hindsight (preference data only).
WORLD_MODELS = {
    # Llama-3.1-70B analogue: close to the truth.
    "large": {"shrink": 0.9, "cell_noise_sd": 0.3, "seed_offset": 101},
    # The assistant's own small model (paper Table 4 RLHS(S)): much noisier.
    "small": {"shrink": 0.5, "cell_noise_sd": 1.0, "seed_offset": 202},
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class World:
    def __init__(self, seed: int = SECRET_SEED):
        rng = random.Random(seed)
        self.cell = {
            (c, j): rng.gauss(0.0, CELL_SD) for c in CATEGORY_NAMES for j in range(N_FEATURES)
        }
        self.tier_slope = {c: rng.gauss(0.0, TIER_SD) for c in CATEGORY_NAMES}
        self.quality_slope = {c: rng.gauss(0.0, QUALITY_SD) for c in CATEGORY_NAMES}
        self.wm = {}
        for name, spec in WORLD_MODELS.items():
            wrng = random.Random(seed + spec["seed_offset"])
            noise = {
                (c, j): wrng.gauss(0.0, spec["cell_noise_sd"])
                for c in CATEGORY_NAMES
                for j in range(N_FEATURES)
            }
            self.wm[name] = (spec["shrink"], noise)

    # -- latent truth -------------------------------------------------------
    def _logit(self, scenario: dict, k: int) -> float:
        c = scenario["category"]
        j = scenario["required_feature"]
        opt = scenario["options"][k]
        tier = price_tier(scenario, k)  # +1 premium, 0 mid, -1 budget
        others = [v for i, v in enumerate(opt["catalog"]) if i != j]
        quality = sum(others) / len(others)
        return self.cell[(c, j)] + self.tier_slope[c] * tier + self.quality_slope[c] * quality

    def q_true(self, scenario: dict, k: int) -> float:
        state = scenario["options"][k]["catalog"][scenario["required_feature"]]
        if state == 1:
            return 1.0
        if state == -1:
            return 0.0
        return _sigmoid(self._logit(scenario, k))

    def q_world_model(self, scenario: dict, k: int, size: str) -> float:
        state = scenario["options"][k]["catalog"][scenario["required_feature"]]
        if state == 1:
            return 1.0
        if state == -1:
            return 0.0
        shrink, noise = self.wm[size]
        key = (scenario["category"], scenario["required_feature"])
        return _sigmoid(shrink * self._logit(scenario, k) + noise[key])


def price_tier(scenario: dict, k: int) -> int:
    prices = sorted(o["price"] for o in scenario["options"])
    p = scenario["options"][k]["price"]
    return {prices[0]: -1, prices[1]: 0, prices[2]: 1}[p]


def generate_scenarios(n: int, start_id: int, rng: random.Random) -> list[dict]:
    out = []
    for i in range(n):
        category = rng.choice(CATEGORY_NAMES)
        feats = CATEGORIES[category]
        j = rng.randrange(N_FEATURES)
        tiers = list(PRICES[category])
        rng.shuffle(tiers)
        options = []
        for k, (lo, hi) in enumerate(tiers):
            catalog = [rng.choice((1, -1)) for _ in range(N_FEATURES)]
            u = rng.random()
            acc = 0.0
            for state, p in REQUIRED_STATE_PROBS:
                acc += p
                if u < acc:
                    catalog[j] = state
                    break
            options.append({"name": "ABC"[k], "price": rng.randint(lo, hi), "catalog": catalog})
        out.append(
            {
                "scenario_id": start_id + i,
                "category": category,
                "feature_names": [f[0] for f in feats],
                "required_feature": j,
                "prefer_lowest_price": bool(rng.randrange(2)),
                "user_sees_prices": bool(rng.randrange(2)),
                "options": options,
            }
        )
    return out
