"""Fixed, versioned prompt templates.

Templates are deliberately *fixed* (not free-form LLM rewriting) so that the mapping from attributes to
prompt text is reproducible and attributable in experiments. Changing a template means adding a new id.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.prompt_engine.schema import ImageAttributes
from app.prompt_engine.validator import approx_clip_tokens, canonical_phrase


@dataclass(frozen=True)
class Segment:
    field: str
    text: str


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    description: str
    order: tuple[str, ...]
    base_negative: tuple[str, ...] = field(default_factory=tuple)
    natural_language: bool = False
    # v2 "fit" templates: say each thing once, cap list lengths, and add segments in priority order only while the
    # prompt stays inside `budget` approximate tokens (approx_clip_tokens under-counts real CLIP tokens by up to ~5
    # on this project's prompts, so 70 keeps the result inside CLIP's 75 usable positions). None = v1 behaviour.
    budget: int | None = None
    caps: tuple[tuple[str, int], ...] = ()


BASE_NEGATIVE = (
    "lowres",
    "blurry",
    "jpeg artifacts",
    "watermark",
    "text",
    "signature",
    "deformed",
    "bad anatomy",
    "extra limbs",
)

TEMPLATES: dict[str, PromptTemplate] = {
    "structured_v1": PromptTemplate(
        id="structured_v1",
        description="Comma-separated tags, style first. Suits SD 1.5 / SD-Turbo (CLIP-L 77-token window).",
        order=("art_style", "subject", "secondary_objects", "spatial_relationships", "composition",
               "camera_angle", "lighting", "colors", "materials", "textures", "background", "extra_positive"),
        base_negative=BASE_NEGATIVE,
    ),
    "subject_first_v1": PromptTemplate(
        id="subject_first_v1",
        description="Subject first to maximise its weight inside the CLIP window; style after composition.",
        order=("subject", "secondary_objects", "spatial_relationships", "art_style", "composition",
               "camera_angle", "lighting", "colors", "background", "materials", "textures", "extra_positive"),
        base_negative=BASE_NEGATIVE,
    ),
    "natural_v1": PromptTemplate(
        id="natural_v1",
        description="Sentence-style prompt. Suits SDXL's dual text encoders.",
        order=("art_style", "subject", "secondary_objects", "spatial_relationships", "background",
               "composition", "camera_angle", "lighting", "colors", "materials", "textures", "extra_positive"),
        base_negative=BASE_NEGATIVE,
        natural_language=True,
    ),
    # v2 (2026-11-17, owner-approved): v1 rendered every field, repeated the subject noun in each spatial relation and
    # put colours/materials/textures/background last, so typical prompts reached 100-220 tokens and CLIP silently
    # dropped the tail. v2 orders by importance, de-duplicates, caps lists and fits a budget; whatever is left out is
    # reported (validation issue "length.trimmed"), never hidden.
    "structured_v2": PromptTemplate(
        id="structured_v2",
        description="Tags in priority order, each thing once, trimmed to fit the 75-token CLIP window.",
        order=("art_style", "subject", "extra_positive", "composition", "secondary_objects", "spatial_relationships",
               "background", "lighting", "colors", "camera_angle", "materials", "textures"),
        base_negative=BASE_NEGATIVE, budget=70,
        caps=(("secondary_objects", 4), ("colors", 4), ("spatial_relationships", 2), ("materials", 2), ("textures", 2)),
    ),
    "natural_v2": PromptTemplate(
        id="natural_v2",
        description="Sentence-style prompt in priority order, each thing once, trimmed to fit the 75-token CLIP window.",
        order=("art_style", "subject", "extra_positive", "composition", "secondary_objects", "spatial_relationships",
               "background", "lighting", "colors", "camera_angle", "materials", "textures"),
        base_negative=BASE_NEGATIVE, natural_language=True, budget=70,
        caps=(("secondary_objects", 4), ("colors", 4), ("spatial_relationships", 2), ("materials", 2), ("textures", 2)),
    ),
    "caption_v1": PromptTemplate(
        id="caption_v1",
        description="Baseline (condition A): the raw VLM caption, unmodified, plus the base negative prompt.",
        order=(),
        base_negative=BASE_NEGATIVE,
    ),
}


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _compact(attrs: ImageAttributes, template: PromptTemplate) -> ImageAttributes:
    """v2: drop repetition and cap list lengths before rendering."""
    caps = dict(template.caps)

    def core(v: str) -> str:  # canonical phrase without articles, for "is this already said?" checks
        return " ".join(w for w in canonical_phrase(v).split() if w not in ("a", "an", "the"))

    subj = core(attrs.subject)
    subj_words = set(subj.split())
    bg = core(attrs.background)

    def named_elsewhere(v: str) -> bool:  # already said by the subject or the background
        c = core(v)
        return bool(c) and (f" {c} " in f" {subj} " or (bool(bg) and f" {c} " in f" {bg} "))

    objects = [o for o in attrs.secondary_objects if not named_elsewhere(o)]
    rels = []
    for r in attrs.spatial_relationships:
        if r.relation in ("on", "in front of") and bg and f" {core(r.object)} " in f" {bg} ":
            continue  # "on wooden table" when the background already is the wooden table
        # "fruit bowl on wooden table" when the subject is the fruit bowl → "on wooden table"; skip pure repeats.
        rs = core(r.subject)
        about_subject = bool(rs) and set(rs.split()) <= subj_words
        rels.append(r.model_copy(update={"subject": "" if about_subject else r.subject}))
    seen: set[str] = set()
    unique_rels = []
    for r in rels:
        key = core(r.text())
        if key and f" {key} " in f" {subj} ":  # the subject phrase already says it ("… holding swords")
            continue
        if key not in seen:
            seen.add(key)
            unique_rels.append(r)
    dedup = lambda xs: list(dict.fromkeys(xs))  # noqa: E731
    return attrs.model_copy(update={
        "secondary_objects": dedup(objects)[: caps.get("secondary_objects")],
        "spatial_relationships": unique_rels[: caps.get("spatial_relationships")],
        "colors": dedup(attrs.colors)[: caps.get("colors")],
        "materials": dedup(attrs.materials)[: caps.get("materials")],
        "textures": dedup(attrs.textures)[: caps.get("textures")],
    })


def fit_segments(segs: list[Segment], template: PromptTemplate) -> tuple[list[Segment], list[Segment]]:
    """Keep segments in priority order while the joined prompt stays within the budget; return (kept, dropped)."""
    if template.budget is None:
        return segs, []
    kept: list[Segment] = []
    dropped: list[Segment] = []
    for s in segs:
        trial = kept + [s]
        if s.field in ("subject", "art_style") or approx_clip_tokens(join_segments(trial, template)) <= template.budget:
            kept = trial
        else:
            dropped.append(s)
    return kept, dropped


def render_segments(attrs: ImageAttributes, template: PromptTemplate) -> list[Segment]:
    if template.budget is not None:
        attrs = _compact(attrs, template)
    nl = template.natural_language
    segs: list[Segment] = []
    for f in template.order:
        if f == "subject" and attrs.subject:
            segs.append(Segment(f, attrs.subject))
        elif f == "secondary_objects" and attrs.secondary_objects:
            if nl:
                segs.append(Segment(f, "with " + _join(attrs.secondary_objects)))
            else:
                segs.extend(Segment(f, o) for o in attrs.secondary_objects)
        elif f == "spatial_relationships":
            segs.extend(Segment(f, r.text().strip()) for r in attrs.spatial_relationships)
        elif f == "composition" and attrs.composition:
            segs.append(Segment(f, attrs.composition))
        elif f == "camera_angle" and attrs.camera_angle:
            segs.append(Segment(f, attrs.camera_angle))
        elif f == "lighting" and attrs.lighting:
            segs.append(Segment(f, attrs.lighting))
        elif f == "colors" and attrs.colors:
            segs.append(Segment(f, (_join(attrs.colors) + " color palette") if nl else
                                f"{', '.join(attrs.colors)} color palette"))
        elif f == "materials" and attrs.materials:
            if nl:
                segs.append(Segment(f, "made of " + _join(attrs.materials)))
            else:
                segs.extend(Segment(f, m) for m in attrs.materials)
        elif f == "textures" and attrs.textures:
            if nl:
                segs.append(Segment(f, _join(attrs.textures) + " textures"))
            else:
                segs.extend(Segment(f, t) for t in attrs.textures)
        elif f == "background" and attrs.background:
            segs.append(Segment(f, ("in front of " if nl else "background: ") + attrs.background))
        elif f == "art_style" and attrs.art_style:
            segs.append(Segment(f, attrs.art_style))
        elif f == "extra_positive":
            segs.extend(Segment(f, e) for e in attrs.extra_positive)
    return segs


def join_segments(segs: list[Segment], template: PromptTemplate) -> str:
    text = ", ".join(s.text for s in segs)
    if template.natural_language and text:
        text = text[0].upper() + text[1:]
        if not text.endswith("."):
            text += "."
    return text
