---
marp: true
theme: default
paginate: true
size: 16:9
title: AgriVision — AI Crop Disease Scanner
style: |
  section {
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    background: #f6faf6;
    color: #1c2b20;
    font-size: 26px;
    padding: 56px 64px;
  }
  h1 { color: #166534; font-size: 50px; margin-bottom: 8px; }
  h2 { color: #166534; font-size: 38px; border-bottom: 3px solid #86efac; padding-bottom: 6px; }
  strong { color: #14532d; }
  table { font-size: 21px; border-collapse: collapse; }
  th { background: #166534; color: #ffffff; }
  td, th { padding: 6px 12px; }
  blockquote { border-left: 5px solid #16a34a; color: #3f5a46; font-size: 21px; }
  footer { color: #6b8a73; font-size: 16px; }
  section.lead { background: linear-gradient(135deg, #14532d 0%, #166534 55%, #15803d 100%); color: #ecfdf5; }
  section.lead h1 { color: #ffffff; font-size: 64px; }
  section.lead strong { color: #bbf7d0; }
  section.lead a { color: #bbf7d0; }
footer: "AgriVision · AI crop-disease scanner for farmers"
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

![bg right:34% w:330](img/qr_live_app.png)

# AgriVision 🌱

**Snap a leaf → know the disease → know the cure**

AI crop-disease scanner that works in any phone browser

🔗 **agrivision-brown-iota.vercel.app**

Presented by: *‹your name›*

<!--
SPEAKER NOTES
- Good morning. Our project is AgriVision: a farmer takes a photo of a sick leaf on any phone, and within a second gets the disease name and what to do about it.
- The QR code opens the live app — you can try it on your own phones during the demo.
-->

---

## The problem

# Up to 40%

**of food crops are lost to plant pests and diseases every year** *(FAO)*

- Diseases spread fast — **days** matter
- Most small farmers have **no agronomist nearby**
- Wrong or late spraying = **lost harvest + wasted money**
- But almost every farmer **already has a phone camera**

<!--
SPEAKER NOTES
- FAO estimates up to 40% of food crops are lost to pests and diseases each year.
- The bottleneck isn't treatment — medicines exist — it's a fast, correct diagnosis.
- A camera phone is the one tool almost every farmer has, so we built on that.
-->

---

## Our solution

![bg right:30% fit](img/phone_result.png)

| Feature | What it does |
|---|---|
| 📸 **Scan** | Photo from camera or gallery → disease in under a second |
| 🧠 **Detect** | **38 conditions** across **14 crops** (tomato, potato, corn, apple, grape…) |
| 💊 **Treat** | What to do **now**, how to **prevent** it, which **fertilizer** |
| 🚦 **Urgency** | Critical / high / moderate — so farmers know how fast to act |
| 🌍 **Soil** | Soil-aware tips from global soil data (ISRIC SoilGrids) |
| 🤖 **Explain** | AI helper answers questions in **8 languages** incl. Urdu & Hindi |

<!--
SPEAKER NOTES
- Point at the phone screenshot: this is a real result from the live site.
- Everything runs in the browser — no app install, works on cheap Android phones.
- The AI helper explains the result in simple words and in the farmer's language.
-->

---

## Live demo

![bg right:36% w:360](img/qr_live_app.png)

**Scan the QR or open:**
### agrivision-brown-iota.vercel.app

1. **Scan My Crop** → *Gallery* or *Camera*
2. Tap **Check My Plant**
3. Read: disease · urgency · treatment · prevention
4. Try a non-plant photo → it **asks for a better photo** instead of guessing
5. **Ask AI Helper** — any farming question

<!--
DEMO SCRIPT (about 3 minutes)
1. Open the link on the projector laptop (and invite the audience to scan the QR).
2. Scan My Crop → Gallery → docs/presentation/demo_images/1_tomato_late_blight_real_photo.jpg
   → expect "Tomato — Late Blight", ~95%, Critical, Metalaxyl + Mancozeb.
3. Show 2_potato_early_blight.jpg (~99%) and 4_apple_healthy.jpg (Healthy).
4. Show 5_not_a_plant.jpg → "I couldn't find a leaf I recognise" (no fake diagnosis).
5. Ask AI Helper: "My tomato leaves have brown spots, what should I do?"
6. Optional: Disease Guide page → search "blight".
BACKUP if internet fails: run locally — .\venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8000 — and open http://localhost:8000. Screenshots are on the next slides.
FIRST LOAD can take a few seconds (server wakes up) — open the site once before presenting.
-->

---

## What the farmer sees

![w:1120](img/desktop_scan_result.png)

<!--
SPEAKER NOTES
- Left: the uploaded photo with Gallery / Camera buttons.
- Right: the diagnosis with confidence, a red "Critical" banner, then concrete steps:
  what to spray now, how to prevent it, which fertilizer.
- Extra tips below are general good practice.
-->

---

## How it works

| Step | What happens | Technology |
|---|---|---|
| 1 | Farmer takes / picks a photo | Phone browser (no install) |
| 2 | Photo shrunk **9.8 MB → 0.2 MB** on the phone | HTML5 canvas |
| 3 | Upload to our server | **FastAPI** on **Vercel** (Mumbai region) |
| 4 | Find the leaf + classify the disease | **YOLO11n** model via **ONNX Runtime** |
| 5 | Look up treatment, prevention, fertilizer | Expert treatment database (38 classes) |
| 6 | Optional soil-aware advice | ISRIC **SoilGrids 2.0** |
| 7 | Plain-language explanation | LLM via **OpenRouter** (offline fallback: **Ollama**) |

*≈ 0.15–0.35 s of server time per scan*

<!--
SPEAKER NOTES
- The phone shrinks the photo before sending, so it uploads fast even on 3G/4G.
- The server runs the detection model, attaches the treatment for that disease, optionally
  adds soil advice for the farmer's GPS location, and an AI model rewrites it in simple language.
-->

---

## The AI model

![bg right:40% fit](img/desktop_home.png)

- **YOLO11n** (Ultralytics) — object detector, finds the leaf **and** names the disease
- **2.6 M parameters**, 6.4 GFLOPs → fast on a plain CPU
- Trained on **PlantVillage (~54K)** + **PlantDoc (~2.5K)** images
- **38 classes**, 14 crops, including a *healthy* class per crop
- Trained on a Kaggle T4 GPU; best epoch 32 / 50 (early stopping)
- Exported to **ONNX (10.6 MB)** for deployment

<!--
SPEAKER NOTES
- We chose the nano version of YOLO11 so it runs on cheap servers and, later, on phones.
- Having a "healthy" class for each crop matters: the model positively recognises a healthy leaf
  rather than just "finding nothing".
-->

---

## Validation results (reported)

![bg right:46% fit](img/confusion_matrix_normalized.png)

| Metric | Score |
|---|---|
| mAP@50 | **95.9%** |
| mAP@50-95 | **95.0%** |
| Precision | **98.9%** |
| Recall | **92.0%** |

8,381 validation images · 38 classes

Weakest classes: Tomato mosaic virus (62.5% recall), Strawberry healthy (67.4%)

<!--
SPEAKER NOTES
- These are the numbers from the training run's validation split.
- The confusion matrix shows a strong diagonal — most classes are rarely confused.
- Be honest here: the validation set comes from the same (mostly lab) image sources as training,
  so it is an optimistic estimate. That's why we also tested on real photos — next slide.
-->

---

## Real-world check — our own tests

| Photo type | Result |
|---|---|
| Lab leaf photos (PlantVillage) | ✅ **4 / 4 correct**, 85–99% confidence |
| Real high-resolution tomato photo | ✅ Late blight, **93–95%** |
| Field photos (PlantDoc) | ⚠️ 1 / 2 — corn rust called "northern leaf blight" |
| Whole-plant phone photo | ❌ wrong crop (89%) |
| Non-plant photos (people, animals…) | ✅ **8 / 8 rejected** → "please retake" |

> **Takeaway:** excellent on a close-up single leaf; whole-plant and field shots are the next challenge.
> So the app tells farmers: *one leaf, close up, in daylight.*

<!--
SPEAKER NOTES
- We didn't just trust the validation score; we tested with photos the model had never seen.
- Close-up leaves: very reliable. Field and whole-plant photos: weaker — that's a data problem
  (the training photos are mostly single leaves on plain backgrounds).
- We raised the confidence threshold to 50%: real leaves scored 72–99%, junk photos 27–45%,
  so non-plant photos now get "please retake" instead of a fake diagnosis.
-->

---

## Engineering: from laptop to the cloud

- PyTorch + Ultralytics = **> 700 MB** — too big for Vercel's **500 MB** limit
- Exported the model to **ONNX** and wrote a small **onnxruntime** detector → **341 MB** bundle
- Re-implemented the exact pre/post-processing → **identical predictions on 18 / 18 test images**
- Photos shrunk on the phone: **9.8 MB → 0.22 MB**, same diagnosis (92.8% → 95.4%)
- Deployed in Vercel's **Mumbai** region, close to users
- HTTPS → phone **GPS** (soil advice) and **voice input** work

<!--
SPEAKER NOTES
- The interesting engineering problem: the full ML stack doesn't fit a free serverless host.
- First attempt with square padding changed confidences by up to 35 points; matching the
  original letterbox + resize exactly brought the difference to zero.
-->

---

## Quality: bugs found and fixed

- Fresh install silently used a **generic model** → wrong diagnoses
- App **didn't work on phones** (called `localhost`); upload was **camera-only**
- Normal phone photos (> 10 MB) were **rejected**
- "No leaf found" was shown as **"Healthy"**
- All **11 hard-coded AI models** had been retired → live model list + offline fallback
- Docker image would have **leaked the API key**

**337 automated tests · 90% coverage · lint clean · CI on GitHub**

<!--
SPEAKER NOTES
- A big part of the work was making it trustworthy, not just adding features.
- The "no leaf = healthy" bug is the kind that can really hurt a farmer: a blurry photo
  would have told them their sick plant was fine.
-->

---

## Limitations

- Trained mostly on **lab photos** → field / whole-plant shots are less reliable
- **14 crops** only — no rice, wheat, cotton or sugarcane yet
- Some training-run validation images were **corrupted** → reported mAP is likely optimistic
- AI helper relies on **free cloud models** (rate limits); Urdu quality varies by model
- Advice is **general guidance**, not a replacement for a local agronomist

<!--
SPEAKER NOTES
- We want to be upfront about what it can't do yet.
- When we inspected the validation sample images, many were visibly corrupted, so we treat the
  95.9% figure as optimistic and rely on our own real-photo tests for the honest picture.
-->

---

## Future work

- 📷 Retrain with **real field photos** (PlantDoc + farmer-submitted) and a **"not a leaf"** class
- 🌾 Add regional crops: **rice, wheat, cotton, sugarcane, chilli**
- 📱 **Offline mode** — on-device model in the Flutter app
- 🗣️ **Voice-first**, regional languages for low-literacy users
- 🔁 Feedback loop: farmers **confirm or correct** results → better model
- 🏪 Link treatments to **nearby agri-shops** and prices

<!--
SPEAKER NOTES
- The single biggest improvement is more real field photos — that fixes the main limitation.
- Offline mode matters because many fields have poor connectivity.
-->

---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

![bg right:34% w:330](img/qr_live_app.png)

# Thank you 🌾

**Try it now:** agrivision-brown-iota.vercel.app

**Code:** github.com/Hasnain4236/Agrivision

### Questions?

<!--
SPEAKER NOTES
- Likely questions:
  * "How accurate is it really?" → ~96% on the validation split; on our real-photo tests,
    excellent for close-up leaves, weaker for field shots (slide 9).
  * "Does it work offline?" → not yet in the web app; planned via the Flutter app.
  * "What if it's wrong?" → it shows confidence, refuses unclear photos, and the advice is
    general guidance; we recommend confirming severe cases with an expert.
  * "Why YOLO and not a classifier?" → it localises the leaf, so it copes with backgrounds
    and can handle multiple leaves.
-->
