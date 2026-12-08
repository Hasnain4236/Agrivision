# AgriVision — presentation

- **Slides:** [`AgriVision_Presentation.md`](AgriVision_Presentation.md) (14 slides, speaker notes in each slide's `<!-- comment -->`)
- **Live app:** https://agrivision-brown-iota.vercel.app (the QR code on the slides opens it)
- **Images used by the slides:** [`img/`](img/) (screenshots of the live app, model charts, QR code)
- **Photos for the live demo:** [`demo_images/`](demo_images/) (numbered in demo order; sources in [`SOURCES.md`](demo_images/SOURCES.md))

## Turn the Markdown into PowerPoint

The slides use [Marp](https://marp.app) Markdown (`---` separates slides).

**VS Code:** install the *Marp for VS Code* extension → open `AgriVision_Presentation.md` →
click the Marp icon (top right) → **Export Slide Deck…** → choose **PPTX** (or PDF).

**Command line** (needs Node.js and Chrome):
```bash
npx @marp-team/marp-cli docs/presentation/AgriVision_Presentation.md --pptx --allow-local-files
```
Speaker notes become PowerPoint presenter notes. Replace `‹your name›` on the first slide.

## Before presenting

1. Open the live app once, so the server is warm for the demo.
2. Check **Ask AI Helper** answers. If it says the helper isn't set up, add the key once and redeploy:
   ```bash
   cd deploy/agrivision            # after: python scripts/build_vercel.py
   vercel env add OPENROUTER_API_KEY production
   vercel deploy --prod
   ```
3. Try the demo photos in order; expected results are in the speaker notes of the *Live demo* slide.
4. Backup if the internet fails: `uvicorn src.api.main:app --port 8000` and open http://localhost:8000.
