"""Stage 1 — image analysis provider interface."""
from __future__ import annotations

import abc
import json
import re
from typing import Any, Literal

from PIL import Image as PILImage
from pydantic import BaseModel, ValidationError

from app.prompt_engine.schema import ImageAttributes

AnalysisMode = Literal["structured", "caption"]
Execution = Literal["inline", "worker"]


class Availability(BaseModel):
    available: bool
    reason: str = ""


class AnalysisOutput(BaseModel):
    provider: str
    model: str
    mode: AnalysisMode
    raw_output: str
    attributes: ImageAttributes | None = None
    caption: str | None = None
    duration_s: float
    runtime_info: dict[str, Any] = {}


class AnalysisParseError(ValueError):
    pass


# v1 (until 2026-11-17) gave single example values ("e.g. 'centered subject, rule of thirds, symmetrical'"), which
# Qwen3-VL-2B copied verbatim regardless of the image. v2 describes what each field must capture instead; analyses
# record the version in runtime_info["instruction_version"] (absent = v1).
# v3 (2026-11-17): v2 never named recognisable subjects (the caption said "Zoro from One Piece", the structured
# subject "a character with spiky green hair"). v3 names fictional characters, artworks, landmarks and products —
# deliberately not real people.
# v4 (2026-11-17): v2/v3 produced full sentences (a samurai prompt reached ~218 CLIP tokens; CLIP reads 75), so most of
# every prompt was silently ignored and refinement had nothing effective to edit. v4 keeps v3 and adds length limits.
STRUCTURED_INSTRUCTION_VERSION = "structured_v4"
STRUCTURED_INSTRUCTION = """You are an expert visual analyst preparing data for a text-to-image model.
Describe ONLY what is visible in THIS image. Do not guess hidden content and do not use stock phrases.
If the main subject is a recognisable fictional character, artwork, landmark or product, name it (for a character:
its name and the series it comes from) at the start of "subject". Never name real people; describe them instead.
Return a single JSON object and nothing else, with exactly these keys:
{
  "subject": "the main subject as a noun phrase with its most distinctive visual qualities; for a recognisable character use the form '<full name> from <series>, <visual qualities>'",
  "secondary_objects": ["other notable objects, short noun phrases"],
  "spatial_relationships": [{"subject": "noun", "relation": "left of|right of|above|below|on|under|in front of|behind|next to|inside|holding|wearing", "object": "noun"}],
  "composition": "where the main subject is placed in the frame (left, right, centre, top, bottom), roughly how much of the frame it fills, and how much empty space surrounds it",
  "camera_angle": "viewpoint and shot size, one of: eye level, low angle, high angle, top-down, close-up, medium shot, full body, wide shot",
  "lighting": "light source, direction, quality, time of day",
  "colors": ["dominant colours, most prominent first"],
  "materials": ["what the visible things are made of"],
  "textures": ["visible surface textures"],
  "background": "what the background looks like, including whether it is plain, empty or detailed",
  "art_style": "the medium AND the rendering technique as they appear here, e.g. photograph, line drawing, watercolour, oil painting, 3D render, flat vector art, anime illustration, pixel art"
}
Write what is true for this particular image; the lists above are hints, not answers. Every value is a plain text
phrase (or a list of phrases), never a nested object. Be brief — the result must fit a 75-token prompt: each text
value at most 10 words (subject at most 15), no full sentences; each list at most 4 items of 1-3 words; at most 3
spatial_relationships. Use empty strings or empty lists for anything not visible. Use objects named in subject/secondary_objects when writing spatial_relationships."""

CAPTION_INSTRUCTION = (
    "Write one concise sentence describing this image, as an image caption. Output only the caption."
)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from model output (handles code fences and chatter)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start:i + 1])
                        except json.JSONDecodeError:
                            break
                        if isinstance(obj, dict):
                            return obj
                        break
            start = cand.find("{", start + 1)
    raise AnalysisParseError("No JSON object found in model output")


def parse_structured_output(text: str) -> ImageAttributes:
    obj = extract_json_object(text)
    # Tolerate common key variants from VLMs.
    aliases = {"colours": "colors", "style": "art_style", "camera": "camera_angle", "objects": "secondary_objects",
               "relationships": "spatial_relationships", "main_subject": "subject"}
    for k, v in aliases.items():
        if k in obj and v not in obj:
            obj[v] = obj.pop(k)
    rels = []
    for r in obj.get("spatial_relationships") or []:
        if isinstance(r, dict) and {"subject", "relation", "object"} <= r.keys():
            rels.append({k: str(r[k]) for k in ("subject", "relation", "object")})
    obj["spatial_relationships"] = rels
    # Small VLMs sometimes answer a multi-part text field with a nested object ({"where": "centre", ...}):
    # keep its values as a phrase instead of the object's repr.
    for k, v in obj.items():
        if isinstance(v, dict):
            obj[k] = ", ".join(str(x) for x in v.values() if x not in (None, ""))
    try:
        return ImageAttributes.model_validate({k: obj.get(k) for k in ImageAttributes.model_fields if k in obj})
    except ValidationError as e:  # pragma: no cover - validators are permissive
        raise AnalysisParseError(str(e)) from e


def parse_caption_output(text: str) -> str:
    cap = text.strip().strip('"').strip()
    if not cap:
        raise AnalysisParseError("Empty caption")
    return cap.splitlines()[0].strip()


class VLMProvider(abc.ABC):
    """A vision-language model that can describe an image.

    ``execution == "inline"`` providers are called from the API process (remote HTTP endpoints).
    ``execution == "worker"`` providers run on the GPU worker; the API only enqueues a job.
    """

    name: str
    execution: Execution
    description: str = ""

    @property
    @abc.abstractmethod
    def model_id(self) -> str: ...

    @abc.abstractmethod
    def availability(self) -> Availability: ...

    def analyze(self, image: PILImage.Image, mode: AnalysisMode) -> AnalysisOutput:  # pragma: no cover
        raise NotImplementedError(f"{self.name} runs on the GPU worker; enqueue a job instead")
