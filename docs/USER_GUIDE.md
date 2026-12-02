# User guide — Image → Prompt

This app takes a photo, has an AI model describe it, turns that description into text prompts, and asks an image
model to recreate the photo from each prompt. It then measures how close each recreation is. The research question
behind it: **does a structured, detailed prompt reproduce an image better than a plain caption?**

Part 1 is how to use it. Part 2 is how it works. Part 3 is troubleshooting.

---

## Part 1 — How to use it

### Start and stop

On Windows, from the `PE` folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1 -Port 8010
```

Three PowerShell windows open — **API**, **dashboard** and **worker**. Keep all three open while you use the app;
closing them stops it. Then open **http://localhost:5173**.

> Port 8000 is taken by Docker on this laptop, which is why `-Port 8010` is used. Before long jobs (Best quality,
> refinement), close Docker Desktop and Chrome tabs you don't need: memory is tight with 15 GB.

At the top right of the page:

* **● Ready · NVIDIA GeForce RTX 5060** — the worker is connected and using the GPU.
* **Image engine offline** — the worker window is closed or still starting. Work you start waits in a queue.

### The guided workflow (the home page)

Four steps, shown by the bar at the top.

**1. Upload a photo.** Drop a PNG, JPEG or WebP (up to 20 MB) or click to choose one, then press **Start**.
Previous photos are listed underneath — click one to reopen it.

**2. Describe it** (automatic, ~20–30 s). The vision model (Qwen3-VL) writes:

* a one-sentence **caption**, and
* a **structured description**: subject, other objects, layout, setting, lighting, colours, style.

It names recognisable *fictional* characters, artworks, landmarks and products ("Zoro from One Piece"). It never
names real people — they are described instead. The model is small and can get names wrong (it once called the game
"Sekiro: Shadows of the Past"); fix that with *Edit description*.

Buttons on this step:

* **Edit description** — correct the caption, subject, style, layout, background, lighting or colours. Your edits
  are saved as new versions labelled **edited by you**. The model's original description is never changed.
* **Describe again** — run the description again. A blue note appears when a photo was described with older
  instructions; Describe again uses the newest ones.

**3. Recreate it.** Choose a model, then **Create 3 images** (one per prompt, identical settings — only the prompt
differs):

| Option | Model | Time per image | Use it for |
|---|---|---|---|
| **Best quality** (default) | SDXL | ~35–40 s | Best looking results; matches your photo's shape (e.g. 1344×768 for 16:9) |
| **Balanced** | Stable Diffusion 1.5 | ~10 s | The model the earlier research and the fine-tuned adapters use |
| **Fast** | SD-Turbo | a few seconds | Quick checks |

*More options* lets you set the **seed** (the random starting point; same seed + same prompt = same image).

**4. Compare.** Your photo next to the three recreations:

* **Short caption** — the one-sentence caption used as the prompt.
* **Detailed description** — the structured description written out as prose.
* **Structured prompt** — the same description as an ordered keyword list.

*Show prompt* reveals the exact text used. The table below scores each image against your photo (see
[Part 2](#the-four-similarity-scores)); **closest** marks the best value in each row. The note under the table is
important: one photo with one seed shows what happened *here*, not which prompt style is better in general.

Buttons: **Try another photo**, **Recreate with other settings** (back to steps 2–3, including Edit/Describe
again), and **Rate the images or refine prompts →** (opens the advanced tools).

### Advanced tools

Click **Advanced tools** (top right). The left menu has every research page; **← Guided workflow** at the top
brings you back. Pick the photo to work on with the selector at the top of the page.

| Page | What it is for |
|---|---|
| **Overview** | Your photos, the job queue, and the worker's GPU / memory status. |
| **New Reconstruction** | Upload with a name, notes and an optional experiment. |
| **1 · Image Analysis** | Run caption / structured analysis yourself, see raw model output, or add a manual (human) annotation. |
| **2 · Prompt Studio** | Every prompt version, its validation warnings and token count; edit attributes to make a new version; compare two versions. |
| **3 · Image Generation** | Generate from any prompt version with full control (model, seed, steps, guidance, size, fine-tuned LoRA adapter), or run the controlled A · D · B comparison. |
| **4 · Evaluation** | The four scores for each image, with status. A score that hasn't run shows "—", never a guess. |
| **5 · Refinement** | Improve a prompt step by step (see below). |
| **Compare & Rate** | All images of a photo side by side, grouped by identical settings, and **blind human ratings** (1–5). |
| **Experiments** | Group photos into an experiment; export JSON / CSV; write a report to `experiments/reports/`. |
| **Fine-tuning (LoRA)** | The two trained SD 1.5 adapters, their training curves and their test-set evaluation. |
| **Research Findings** | Charts aggregated over all photos — check *n* before drawing conclusions. |
| **Methodology** | What every number means and the controls that keep results honest. |
| **Presentation Mode** | Full-screen slides for a demo (→ to advance, Esc to exit). |

#### Refinement, step by step

1. On **5 · Refinement**, start a session from a prompt (usually the structured one). The baseline is generated and
   scored.
2. **Propose next** — the app compares a description of the *generated* image with the description of your photo
   and suggests up to 3 edits (e.g. "move *red* to the front of the colours", "add *dog* to the negative prompt").
3. Tick the edits you want and **Approve** (or **Reject**). The new prompt is generated and scored.
4. Repeat. The session stops by itself when the score stops improving, or when **"Nothing left to try"** appears.

Good to know:

* Edits that could not change the image are **skipped** and listed as *"Skipped (no effect on the image)"*. The
  image model only reads the first ~77 tokens of a prompt, and Fast mode ignores the negative prompt entirely.
* If you approve only some of the proposed edits, the page says *"You approved 2 of the 3 proposed edits"*.
* For reporting, use the **final** iteration, not the "best" one — picking the best after the fact flatters the
  method.

---

## Part 2 — How it works

### The pieces

```
 Browser (React page, :5173)
        │  HTTP /api/...
        ▼
 API server (FastAPI, :8010) ── SQLite database (backend/data/pe.db)
        │  job queue                     images in experiments/originals, experiments/generated
        ▼
 Worker (python -m app.workers.agent local) ── RTX 5060 GPU
        runs every model: Qwen3-VL · SD-Turbo · SD 1.5 · SDXL · CLIP · DINOv2 · LPIPS
```

* The **API** never loads AI models. It stores everything and puts work into a **job queue**.
* The **worker** picks jobs up, runs the models on the GPU and reports back. It keeps one model family in GPU memory
  at a time and unloads idle models after 5 minutes. That's why the first job after a pause is slower.
* Model weights live in the Hugging Face cache (`C:\Users\arham\.cache\huggingface`), not in the project.

### What happens to one photo

1. **Upload** — the file is checked (real image, size limits), named by its SHA-256 hash and stored.
2. **Analysis** — Qwen3-VL-2B writes the caption and the structured JSON description.
3. **Prompts** — fixed, versioned **templates** turn the description into prompts:

   | Condition | Template | Example shape |
   |---|---|---|
   | **A** caption | `caption_v1` | the caption, verbatim |
   | **D** detailed prose | `natural_v2` | "Photograph, a cup of espresso, centred, with saucer and spoon, …" |
   | **B** structured | `structured_v2` | "photograph, a cup of espresso, centred, saucer, spoon, …, background: …" |
   | **C** refined | from a refinement session | B after approved edits |

   The **v2** templates put the most important parts first (style, subject, layout, objects, background, lighting,
   colours), say each thing once, cap long lists, and leave out the lowest-priority parts until the prompt fits the
   image model's 75-token limit. What was left out is listed in Prompt Studio ("Left out to fit…"). Photos prompted
   before 19 Nov 2026 used `structured_v1` / `natural_v1`, which include everything and often run past the limit.

   Each prompt is **validated** (contradictions, duplicates, length) and saved as an immutable version.
4. **Generation** — every condition uses the *same* model, seed, steps, guidance and size, so only the prompt
   differs.
5. **Evaluation** — four scores are computed automatically for every image.

### The four similarity scores

| Score | Measures | Better is |
|---|---|---|
| **Overall resemblance (CLIP ViT-L/14)** | Do the two images "mean" the same thing? | higher (≈0.6–0.9 typical) |
| **Visual content (DINOv2)** | Similar objects, shapes and layout | higher |
| **Pixel layout (SSIM)** | Pixel-level structure | higher (usually very low for recreations) |
| **Perceptual difference (LPIPS)** | How different they look to a perceptual model | **lower** |

The metrics often disagree. That is expected: they measure different things, which is why all four are shown and
none is combined into a single score. Your photo is centre-cropped to the generated image's shape before scoring.

### Why some results look the way they do

* **The 77-token limit.** The image models read only the first ~77 tokens (word pieces) of a prompt; anything after
  that is ignored. New (v2) prompts are trimmed to fit, so the least important details (camera angle, materials,
  textures) are the ones left out. Older v1 prompts show the warning "exceeds the CLIP window". Prompt Studio shows
  the token count.
* **Fast mode ignores the negative prompt** (it runs without guidance).
* **Style is the hardest part.** The models reproduce *what* is in a picture far better than *how* it is drawn
  (e.g. thin neon outlines on black).

### Research integrity — the labels you will see

* **Edited by you** — prompts you changed by hand. Images from them carry **no A/D/B/C label**, so they never enter
  the research comparison or the Findings charts.
* **Instruction versions** — every structured description records the instruction version that produced it
  (`structured_v1` … `structured_v4`; none recorded = v1). Results from different versions should not be pooled
  without saying so.
* **Template versions** — every prompt records its template (`structured_v1`/`v2`, `natural_v1`/`v2`). Conditions B
  and D built with v1 and v2 are different methods: compare them separately (Compare & Rate shows the template).
* **Refinement rule versions** — every proposal records its rule set (`rules_v1`, `rules_v2`). v2 skips edits that
  cannot change the image.
* **Nothing is simulated.** A score that didn't run shows "—". Images blacked out by the SD 1.5 safety checker are
  marked and excluded from scoring.

### Where things are on disk

| What | Where |
|---|---|
| Database | `backend\data\pe.db` |
| Uploaded / generated images | `experiments\originals\`, `experiments\generated\` |
| Reports | `experiments\reports\` |
| Fine-tuning runs and adapters | `backend\data\finetune\runs\` (shared copies in `experiments\finetune\`) |
| Settings (admin token, device, limits) | `backend\.env` |

---

## Part 3 — Troubleshooting

| Symptom | What to do |
|---|---|
| Page won't load / "site can't be reached" | The app isn't running — start `scripts\dev.ps1 -Port 8010` and keep the three windows open. |
| "Image engine offline" | The worker window was closed or is still starting; wait ~20 s or restart the app. |
| "Port 8010 is already in use" | The app is already running — just open http://localhost:5173. |
| Description takes minutes / Best quality very slow | Low free RAM. Close Docker Desktop (or run `wsl --shutdown`) and browser tabs. |
| A recreation shows "Failed" | Open Advanced tools → Overview → Job queue to see the error; **Retry** there. |
| Refinement says "Nothing left to try" | No rule can make an effective change; stop the session, or start one from a different (shorter) prompt. |
| Description names the wrong character / game | Use **Edit description** on the guided page. |
| Results look nothing like the photo's *style* | Expected limitation (see "Why some results look the way they do"); edit the style and layout fields. |

Developer checks: `powershell -ExecutionPolicy Bypass -File scripts\test.ps1` (backend tests + frontend build) and
`backend\.venv\Scripts\python.exe scripts\verify_inference.py --image <photo>` (real inference of every model).
Setup from scratch: [WINDOWS_SETUP.md](WINDOWS_SETUP.md).
