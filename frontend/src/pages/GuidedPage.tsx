import clsx from "clsx";
import {
  AlertTriangle, ArrowRight, Check, ChevronDown, Crown, Gem, ImagePlus, Loader2, Pencil, RotateCcw, ScanSearch, Settings2, Zap,
} from "lucide-react";
import { useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { defaultParams } from "../components/GenParamsForm";
import { hasPending } from "../components/WithReconstruction";
import { PENDING, useApi } from "../hooks/useApi";
import { useActiveReconstruction } from "../hooks/useActiveReconstruction";
import { fmtNum } from "../lib/format";
import { api } from "../services/api";
import type { Analysis, Generation, ModelSpec, PromptVersion, Reconstruction, SystemInfo } from "../types/api";

/**
 * Guided mode: one photo, one path. Upload → the VLM describes it → three prompts recreate it with identical
 * settings → side-by-side comparison with the automatically computed metrics. Every step calls the same API as the
 * advanced pages, so everything done here also appears there (Compare & Rate, Findings, …).
 */

const CONDS = ["A_caption", "D_detailed", "B_structured"] as const;
type Cond = (typeof CONDS)[number];

const COND_TEXT: Record<Cond, { title: string; sub: string }> = {
  A_caption: { title: "Short caption", sub: "One sentence written by the vision model" },
  D_detailed: { title: "Detailed description", sub: "Full prose built from the analysis" },
  B_structured: { title: "Structured prompt", sub: "Organised keyword prompt from the analysis" },
};

const METRIC_TEXT: Record<string, string> = {
  clip_l14: "Overall resemblance (CLIP)",
  dinov2_base: "Visual content (DINOv2)",
  ssim: "Pixel layout (SSIM)",
  lpips_alex: "Perceptual difference (LPIPS)",
};

const MODEL_NAME: Record<string, string> = { sd_turbo: "SD-Turbo", sd15: "Stable Diffusion 1.5", sdxl: "SDXL" };

const STEPS = ["Upload a photo", "Describe it", "Recreate it", "Compare"];
const msg = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function GuidedPage() {
  const [params] = useSearchParams();
  const rid = params.get("r");
  const sys = useApi(() => api.system(), [], { pollMs: 5000 });
  return (
    <div className="min-h-screen">
      <TopBar sys={sys.data} rid={rid} />
      <main className="mx-auto w-full max-w-5xl px-4 pb-16 pt-6 sm:px-6">
        {sys.data && !sys.data.gpu_worker_online && <WorkerOffline />}
        {rid ? <Flow key={rid} rid={rid} sys={sys.data} /> : <><StepBar current={0} /><UploadStep /></>}
      </main>
    </div>
  );
}

function TopBar({ sys, rid }: { sys: SystemInfo | null; rid: string | null }) {
  const worker = sys?.workers.find((w) => w.online);
  const device = worker?.capabilities.runtime?.gpu ?? worker?.capabilities.runtime?.selected_device;
  return (
    <header className="border-b border-ink-700/70 bg-ink-900/60">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
        <Link to="/" className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-accent-500 to-cyan-500">
            <ScanSearch className="h-4 w-4 text-white" />
          </div>
          <span className="text-sm font-semibold text-slate-100">Image → Prompt</span>
        </Link>
        <div className="ml-auto flex items-center gap-3 text-xs">
          {sys && (
            <span className={clsx("flex items-center gap-1.5", sys.gpu_worker_online ? "text-emerald-300" : "text-amber-300")}>
              <span className={clsx("h-2 w-2 rounded-full", sys.gpu_worker_online ? "bg-emerald-400" : "bg-amber-400")} />
              {sys.gpu_worker_online ? <>Ready{device && <span className="hidden sm:inline"> · {device}</span>}</> : "Image engine offline"}
            </span>
          )}
          <Link to={{ pathname: "/overview", search: rid ? `?r=${rid}` : "" }} className="btn-ghost px-2.5 py-1.5 text-xs">
            <Settings2 className="h-3.5 w-3.5" />Advanced tools
          </Link>
        </div>
      </div>
    </header>
  );
}

function WorkerOffline() {
  return (
    <div className="mb-6 flex gap-3 rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-3 text-sm text-amber-100">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <p>The image engine (worker) isn't running, so nothing will be processed yet. Start the app with
        <code className="mx-1 rounded bg-ink-800 px-1.5 py-0.5 text-xs">scripts\dev.ps1</code> — it opens a separate
        “worker” window. Work you start now will wait in the queue.</p>
    </div>
  );
}

function StepBar({ current }: { current: number }) {
  return (
    <ol className="mb-8 grid grid-cols-4 gap-2">
      {STEPS.map((s, i) => (
        <li key={s} className="flex flex-col gap-2">
          <div className={clsx("h-1.5 rounded-full", i < current ? "bg-emerald-500" : i === current ? "bg-accent-500" : "bg-ink-700")} />
          <span className={clsx("text-xs sm:text-sm", i === current ? "font-medium text-white" : i < current ? "text-emerald-300" : "text-slate-500")}>
            <span className="hidden sm:inline">{i + 1}. </span>{s}
          </span>
        </li>
      ))}
    </ol>
  );
}

function Heading({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-6">
      <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">{title}</h1>
      {children && <p className="mt-2 max-w-2xl text-slate-400">{children}</p>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------- step 1
function UploadStep() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { setActiveId } = useActiveReconstruction();
  const recent = useApi(() => api.reconstructions(), []);

  const pick = (f: File | undefined | null) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setError(null);
  };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); };
  const start = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.createReconstruction(file, file.name.replace(/\.[^.]+$/, ""), "");
      setActiveId(r.id);
    } catch (e) {
      setError(msg(e));
      setBusy(false);
    }
  };
  const previous = [...(recent.data ?? [])].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 6);

  return (
    <>
      <Heading title="Start with a photo">
        The model will describe it, write prompts from that description, and try to recreate the photo from each prompt
        so you can see which kind of prompt gets closest.
      </Heading>
      <label onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}
        className={clsx("flex min-h-[320px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-4 transition",
          drag ? "border-accent-400 bg-accent-500/5" : "border-ink-600 hover:border-ink-500")}>
        {preview ? <img src={preview} alt="Selected photo" className="max-h-[420px] max-w-full rounded-lg object-contain" /> : (
          <div className="text-center">
            <ImagePlus className="mx-auto mb-4 h-12 w-12 text-slate-500" />
            <p className="text-lg font-medium text-slate-100">Drop a photo here, or click to choose one</p>
            <p className="mt-1 text-sm text-slate-400">PNG, JPEG or WebP · up to 20 MB</p>
          </div>
        )}
        <input type="file" accept="image/png,image/jpeg,image/webp" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
      </label>
      {error && <p className="mt-4 text-sm text-rose-300">{error}</p>}
      <div className="mt-6 flex flex-wrap items-center gap-3">
        <button className="btn-primary px-6 py-3 text-base" disabled={!file || busy} onClick={start}>
          {busy ? <Loader2 className="h-5 w-5 animate-spin" /> : <ArrowRight className="h-5 w-5" />}
          {busy ? "Uploading…" : "Start"}
        </button>
        {file && !busy && <button className="btn-ghost" onClick={() => { setFile(null); setPreview(null); }}>Choose a different photo</button>}
      </div>

      {previous.length > 0 && (
        <section className="mt-12">
          <h2 className="mb-3 text-sm font-medium text-slate-300">Or continue with a previous photo</h2>
          <div className="grid grid-cols-3 gap-3 sm:grid-cols-6">
            {previous.map((p) => (
              <button key={p.id} onClick={() => setActiveId(p.id)} className="group text-left" title={p.name}>
                <img src={p.image.url} alt={p.name} className="aspect-square w-full rounded-lg border border-ink-700 object-cover transition group-hover:border-accent-400" />
                <span className="mt-1 block truncate text-xs text-slate-400 group-hover:text-slate-200">{p.name}</span>
              </button>
            ))}
          </div>
        </section>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------------------- steps 2 – 4
interface Derived {
  caption: Analysis | null; structured: Analysis | null;
  capPV?: PromptVersion; strPV?: PromptVersion; detPV?: PromptVersion;
  structuredUsable: boolean; set: Partial<Record<Cond, Generation>>; byId: Map<string, PromptVersion>;
}

const GUIDED_EDIT_NOTE = "Edited in guided mode";
const KIND_BY_TEMPLATE: Record<string, Cond> = { caption_v1: "A_caption", natural_v1: "D_detailed", natural_v2: "D_detailed", structured_v1: "B_structured", structured_v2: "B_structured" };
// New prompts use the v2 "fit" templates (always inside the 75-token CLIP window); v1 prompts of older photos stay as they are.
const STRUCTURED_T = "structured_v2", DETAILED_T = "natural_v2";
const isEdited = (p?: PromptVersion) => !!p && (p.source === "edited" || p.source === "manual");

function derive(r: Reconstruction): Derived {
  const ref = r.analyses.filter((a) => a.image_id === r.image.id && !a.is_manual);
  const latest = (mode: string) => [...ref].reverse().find((a) => a.mode === mode) ?? null;
  const caption = latest("caption");
  const structured = latest("structured");
  // Latest version per (analysis, template): the validated version for structured templates, or the user's edit.
  const pv = (a: Analysis | null, template: string) =>
    a ? [...r.prompt_versions].reverse().find((p) => p.analysis_id === a.id && p.template_id === template) : undefined;
  const byId = new Map(r.prompt_versions.map((p) => [p.id, p]));
  // A/D/B-labelled generations, plus unlabelled ones made here from user-edited prompts (kept out of the research
  // conditions on purpose; matched to their slot by template).
  const set: Partial<Record<Cond, Generation>> = {};
  for (const g of r.generations) {
    const p = byId.get(g.prompt_version_id);
    const c = (CONDS.includes(g.condition as Cond) ? g.condition
      : !g.condition && p?.note === GUIDED_EDIT_NOTE ? KIND_BY_TEMPLATE[p.template_id] : undefined) as Cond | undefined;
    if (c && (!set[c] || g.created_at > set[c]!.created_at)) set[c] = g;
  }
  return {
    caption, structured, set, byId,
    capPV: pv(caption, "caption_v1"), strPV: pv(structured, STRUCTURED_T), detPV: pv(structured, DETAILED_T),
    structuredUsable: structured?.status === "completed" && !!structured.result?.subject,
  };
}

/** SDXL was trained on many aspect ratios: keep ~1 megapixel in the photo's shape (multiples of 64). The 512-pixel
 *  models are kept square — at other shapes they tend to crop or duplicate the subject. */
function sizeFor(spec: ModelSpec, w: number, h: number): { width: number; height: number } {
  if (spec.family !== "sdxl") return { width: spec.default_size, height: spec.default_size };
  const ratio = Math.min(2, Math.max(0.5, w / h));
  const area = spec.default_size * spec.default_size;
  const snap = (v: number) => Math.min(spec.max_side, Math.max(512, Math.round(v / 64) * 64));
  return { width: snap(Math.sqrt(area * ratio)), height: snap(Math.sqrt(area / ratio)) };
}

const done = (a: Analysis | null) => !a || !PENDING.has(a.status);

function Flow({ rid, sys }: { rid: string; sys: SystemInfo | null }) {
  const q = useApi(() => api.reconstruction(rid), [rid], { pollMs: 2000, shouldPoll: hasPending });
  const started = useRef(new Set<string>());
  const chain = useRef<Promise<unknown>>(Promise.resolve());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [choosing, setChoosing] = useState(false);
  const reload = q.reload;

  // Drive the pipeline: each action runs at most once per page visit and strictly one after another.
  useEffect(() => {
    const r = q.data;
    if (!r) return;
    const d = derive(r);
    const once = (key: string, fn: () => Promise<unknown>) => {
      if (started.current.has(key)) return;
      started.current.add(key);
      chain.current = chain.current.then(fn).then(reload).catch((e) => setErrors((x) => ({ ...x, [key]: msg(e) })));
    };
    if (!d.caption && !d.structured) {
      once("analyze", async () => {
        for (const mode of ["caption", "structured"]) await api.requestAnalysis(r.id, { provider: "qwen3vl_local", mode });
      });
      return;
    }
    if (d.caption?.status === "completed" && !d.capPV) once(`caption_v1:${d.caption.id}`, () => api.promptsFromAnalysis(r.id, d.caption!.id, "caption_v1"));
    if (d.structuredUsable) {
      if (!d.strPV) once(`${STRUCTURED_T}:${d.structured!.id}`, () => api.promptsFromAnalysis(r.id, d.structured!.id, STRUCTURED_T));
      if (!d.detPV) once(`${DETAILED_T}:${d.structured!.id}`, () => api.promptsFromAnalysis(r.id, d.structured!.id, DETAILED_T));
    }
  }, [q.data, reload]);

  if (q.error) return <p className="text-rose-300">{q.error}</p>;
  if (!q.data) return <div className="flex justify-center py-24"><Loader2 className="h-6 w-6 animate-spin text-slate-400" /></div>;

  const r = q.data;
  const d = derive(r);
  const failed = (key: string) => key in errors;
  const describing = !d.caption && !d.structured ? !failed("analyze") : !done(d.caption) || !done(d.structured);
  const building = (d.caption?.status === "completed" && !d.capPV && !failed(`caption_v1:${d.caption.id}`))
    || (d.structuredUsable && ((!d.strPV && !failed(`${STRUCTURED_T}:${d.structured!.id}`)) || (!d.detPV && !failed(`${DETAILED_T}:${d.structured!.id}`))));
  const gens = CONDS.map((c) => d.set[c]).filter((g): g is Generation => !!g);
  const errorList = Object.values(errors);

  if (describing || building || !gens.length || choosing) {
    return (
      <>
        <StepBar current={describing || building ? 1 : 2} />
        <Describe r={r} d={d} describing={describing} building={building} errors={errorList} reload={reload} current={sys?.analysis_instruction_version} />
        {!describing && !building && (
          <Recreate r={r} d={d} sys={sys} rerun={gens.length > 0}
            onStarted={async () => { setChoosing(false); await reload(); }} onCancel={gens.length ? () => setChoosing(false) : undefined} />
        )}
      </>
    );
  }
  return <Results r={r} d={d} gens={gens} onAgain={() => setChoosing(true)} />;
}

function Describe({ r, d, describing, building, errors, reload, current }: {
  r: Reconstruction; d: Derived; describing: boolean; building: boolean; errors: string[]; reload: () => Promise<void>; current?: string;
}) {
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  // Show what the prompts will actually be built from: the user's edit if there is one, else the model's output.
  const a = d.strPV?.attributes ?? d.structured?.result;
  const captionText = d.capPV?.positive ?? d.caption?.caption;
  const edited = isEdited(d.capPV) || isEdited(d.strPV) || isEdited(d.detPV);
  const oldInstructions = d.structured?.status === "completed" && !!current && d.structured.runtime_info?.instruction_version !== current;
  const facts: [string, string][] = a ? ([
    ["Subject", a.subject], ["Also in the picture", a.secondary_objects.join(", ")], ["Layout", a.composition],
    ["Setting", a.background], ["Lighting", a.lighting], ["Colours", a.colors.join(", ")], ["Style", a.art_style],
  ] as [string, string][]).filter(([, v]) => v) : [];
  const status = (an: Analysis | null): "running" | "done" | "failed" =>
    !an || PENDING.has(an.status) ? "running" : an.status === "completed" ? "done" : "failed";
  const describeAgain = async () => {
    setBusy(true);
    setErr(null);
    try {
      for (const mode of ["caption", "structured"]) await api.requestAnalysis(r.id, { provider: "qwen3vl_local", mode });
      await reload();
    } catch (e) {
      setErr(msg(e));
    } finally {
      setBusy(false);
    }
  };
  const ready = !describing && !building;
  return (
    <>
      <Heading title={describing ? "Looking at your photo…" : building ? "Writing prompts…" : edited ? "Your edited description" : "Here's what the model saw"}>
        {describing ? "A vision-language model (Qwen3-VL) is describing the photo. This usually takes under a minute."
          : building ? "Turning the description into three different prompts."
          : "Each of the three prompts below is built from this description. If the model got something wrong, edit it."}
      </Heading>
      <div className="grid gap-6 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <img src={r.image.url} alt={r.name} className="w-full rounded-xl border border-ink-700 object-contain" />
        <div className="space-y-5">
          <ul className="space-y-2.5">
            <Task state={status(d.caption)} text="Write a one-sentence caption" />
            <Task state={status(d.structured) === "done" && !d.structuredUsable ? "failed" : status(d.structured)} text="List what's in the picture" />
            <Task state={describing ? "waiting" : building ? "running" : d.capPV || d.strPV ? "done" : "failed"} text="Build the prompts" />
          </ul>
          {ready && oldInstructions && (
            <p className="rounded-lg border border-sky-500/30 bg-sky-500/5 p-3 text-sm text-sky-100">
              This description was made with an older version of the analysis instructions (the newest ones also name
              recognisable characters, artworks and landmarks). “Describe again” uses the newest instructions.
            </p>
          )}
          {editing ? (
            <EditPanel r={r} d={d} onDone={async (saved) => { setEditing(false); if (saved) await reload(); }} />
          ) : (
            <>
              {edited && ready && <span className="inline-block rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-xs text-amber-200">Edited by you</span>}
              {captionText && (
                <blockquote className="rounded-xl border border-ink-700 bg-ink-900/80 p-4 text-lg leading-relaxed text-slate-100">“{captionText}”</blockquote>
              )}
              {facts.length > 0 && (
                <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-2 text-sm">
                  {facts.map(([k, v]) => <div key={k} className="contents"><dt className="text-slate-400">{k}</dt><dd className="text-slate-200">{v}</dd></div>)}
                </dl>
              )}
              {ready && (d.capPV || d.strPV) && (
                <div className="flex flex-wrap gap-2">
                  <button className="btn-secondary" onClick={() => setEditing(true)}><Pencil className="h-4 w-4" />Edit description</button>
                  <button className="btn-ghost" onClick={describeAgain} disabled={busy}>
                    {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <RotateCcw className="h-4 w-4" />}Describe again
                  </button>
                </div>
              )}
              {err && <p className="text-sm text-rose-300">{err}</p>}
            </>
          )}
          {d.structured && !PENDING.has(d.structured.status) && !d.structuredUsable && (
            <p className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-sm text-amber-100">
              The detailed description didn't come out in a usable form{d.structured.error ? ` (${d.structured.error})` : ""}, so only the
              caption prompt can be used for this photo. You can inspect the raw output under Advanced tools → Image Analysis.
            </p>
          )}
          {d.caption?.status === "failed" && <p className="text-sm text-rose-300">Caption failed: {d.caption.error}</p>}
          {errors.map((e, i) => <p key={i} className="text-sm text-rose-300">{e}</p>)}
        </div>
      </div>
    </>
  );
}

/** Edits become new prompt versions (source "edited", note GUIDED_EDIT_NOTE); the model's analysis is never changed. */
function EditPanel({ r, d, onDone }: { r: Reconstruction; d: Derived; onDone: (saved: boolean) => Promise<void> }) {
  const base = d.strPV?.attributes ?? d.structured?.result ?? null;
  const [caption, setCaption] = useState(d.capPV?.positive ?? "");
  const [f, setF] = useState({
    subject: base?.subject ?? "", art_style: base?.art_style ?? "", composition: base?.composition ?? "",
    background: base?.background ?? "", lighting: base?.lighting ?? "", colors: base?.colors.join(", ") ?? "",
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fields: [keyof typeof f, string, string][] = [
    ["subject", "Main subject", "who or what the picture is of"],
    ["art_style", "Style and technique", "e.g. photo, line art, watercolour, 3D render"],
    ["composition", "Layout", "where the subject is, how big, how much empty space"],
    ["background", "Background", ""], ["lighting", "Lighting", ""], ["colors", "Colours", "comma-separated"],
  ];
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      if (d.capPV && caption.trim() && caption.trim() !== d.capPV.positive) {
        await api.createPromptVersion(r.id, { parent_id: d.capPV.id, attributes: d.capPV.attributes, template_id: "caption_v1",
          note: GUIDED_EDIT_NOTE, positive_override: caption.trim() });
      }
      const colors = f.colors.split(",").map((s) => s.trim()).filter(Boolean);
      const changed = base && (["subject", "art_style", "composition", "background", "lighting"] as const).some((k) => f[k] !== base[k])
        || (base && colors.join("|") !== base.colors.join("|"));
      if (base && changed) {
        const attrs = { ...base, ...f, colors };
        for (const pv of [d.strPV, d.detPV]) {
          if (pv) await api.createPromptVersion(r.id, { parent_id: pv.id, attributes: attrs, template_id: pv.template_id, note: GUIDED_EDIT_NOTE });
        }
      }
      await onDone(true);
    } catch (e) {
      setError(msg(e));
      setBusy(false);
    }
  };
  return (
    <div className="space-y-4 rounded-xl border border-ink-700 bg-ink-900/70 p-4">
      {d.capPV && (
        <label className="block">
          <span className="mb-1 block text-sm text-slate-300">Caption</span>
          <textarea className="input min-h-20" value={caption} onChange={(e) => setCaption(e.target.value)} />
        </label>
      )}
      {base && fields.map(([k, label, hint]) => (
        <label key={k} className="block">
          <span className="mb-1 block text-sm text-slate-300">{label}{hint && <span className="ml-2 text-xs text-slate-500">{hint}</span>}</span>
          <input className="input" value={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.value })} />
        </label>
      ))}
      <p className="text-xs text-slate-500">Your edits are saved as new prompt versions marked “edited”. Images made from them are kept out of the
        research comparison (A/D/B), which only uses the model's own descriptions.</p>
      {error && <p className="text-sm text-rose-300">{error}</p>}
      <div className="flex gap-2">
        <button className="btn-primary" onClick={save} disabled={busy}>{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}Save</button>
        <button className="btn-ghost" onClick={() => void onDone(false)} disabled={busy}>Cancel</button>
      </div>
    </div>
  );
}

function Task({ state, text }: { state: "running" | "done" | "failed" | "waiting"; text: string }) {
  return (
    <li className="flex items-center gap-3 text-sm">
      <span className={clsx("flex h-6 w-6 items-center justify-center rounded-full border",
        state === "done" && "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
        state === "running" && "border-accent-400/40 bg-accent-500/15 text-accent-300",
        state === "failed" && "border-amber-500/40 bg-amber-500/10 text-amber-300",
        state === "waiting" && "border-ink-600 text-slate-600")}>
        {state === "done" ? <Check className="h-3.5 w-3.5" /> : state === "running" ? <Loader2 className="h-3.5 w-3.5 animate-spin" />
          : state === "failed" ? <AlertTriangle className="h-3.5 w-3.5" /> : null}
      </span>
      <span className={state === "waiting" ? "text-slate-500" : "text-slate-200"}>{text}</span>
    </li>
  );
}

function Recreate({ r, d, sys, rerun, onStarted, onCancel }: {
  r: Reconstruction; d: Derived; sys: SystemInfo | null; rerun: boolean; onStarted: () => Promise<void>; onCancel?: () => void;
}) {
  const options = ["sdxl", "sd15", "sd_turbo"].map((k) => sys?.models.find((m) => m.key === k && m.downloaded !== false))
    .filter((m): m is ModelSpec => !!m);
  const [model, setModel] = useState("sdxl");
  const [seed, setSeed] = useState(42);
  const [more, setMore] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const prompts = [d.capPV, d.detPV, d.strPV].filter(Boolean).length;
  useEffect(() => { if (options.length && !options.find((m) => m.key === model)) setModel(options[0].key); }, [options, model]);

  const go = async () => {
    const spec = options.find((m) => m.key === model);
    if (!spec) return;
    setBusy(true);
    setError(null);
    try {
      const params = { ...defaultParams(spec), ...sizeFor(spec, r.image.width, r.image.height), seed };
      // Model-made prompts run as the controlled A/D/B comparison; user-edited ones run with identical settings but
      // without a condition label, so they never enter the research comparison.
      const auto = (p?: PromptVersion) => (p && !isEdited(p) ? p.id : undefined);
      if (auto(d.capPV) || auto(d.detPV) || auto(d.strPV)) {
        await api.startComparison(r.id, {
          caption_prompt_version_id: auto(d.capPV), detailed_prompt_version_id: auto(d.detPV),
          structured_prompt_version_id: auto(d.strPV), provider: "gpu_worker", params,
        });
      }
      for (const p of [d.capPV, d.detPV, d.strPV]) {
        if (p && isEdited(p)) await api.generate(r.id, { prompt_version_id: p.id, provider: "gpu_worker", params, condition: null });
      }
      await onStarted();
    } catch (e) {
      setError(msg(e));
    } finally {
      setBusy(false);
    }
  };
  const info: Record<string, { icon: ReactNode; title: string; text: string }> = {
    sd_turbo: { icon: <Zap className="h-5 w-5" />, title: "Fast", text: "SD-Turbo · a few seconds per image" },
    sd15: { icon: <Gem className="h-5 w-5" />, title: "Balanced", text: "Stable Diffusion 1.5 · ~10 s per image" },
    sdxl: { icon: <Crown className="h-5 w-5" />, title: "Best quality", text: "SDXL · ~40 s per image · matches your photo's shape" },
  };

  if (!prompts) {
    return (
      <div className="mt-10 flex flex-wrap items-center gap-4">
        <p className="text-slate-300">No prompt could be made from this photo, so there is nothing to recreate.</p>
        <Link to="/" className="btn-primary"><ImagePlus className="h-4 w-4" />Try another photo</Link>
      </div>
    );
  }
  return (
    <section className="mt-10 rounded-2xl border border-ink-700 bg-ink-900/70 p-5 sm:p-6">
      <h2 className="text-xl font-semibold text-white">{rerun ? "Recreate again" : "Next: recreate the photo"}</h2>
      <p className="mt-1 text-sm text-slate-400">
        {prompts} image{prompts > 1 ? "s" : ""} will be generated — one per prompt — with exactly the same model, seed and settings, so
        the only difference between them is the prompt.
      </p>
      <div className="mt-5 grid gap-3 sm:grid-cols-3">
        {options.map((m) => (
          <button key={m.key} onClick={() => setModel(m.key)}
            className={clsx("flex items-start gap-3 rounded-xl border p-4 text-left transition",
              model === m.key ? "border-accent-400 bg-accent-500/10 ring-2 ring-accent-500/30" : "border-ink-600 hover:border-ink-500")}>
            <span className={model === m.key ? "text-accent-300" : "text-slate-400"}>{info[m.key]?.icon}</span>
            <span><span className="block font-medium text-slate-100">{info[m.key]?.title ?? m.label}</span>
              <span className="text-sm text-slate-400">{info[m.key]?.text ?? m.hf_id}</span></span>
          </button>
        ))}
      </div>
      <button className="btn-ghost mt-3 px-2 text-xs" onClick={() => setMore((v) => !v)}>
        More options <ChevronDown className={clsx("h-3.5 w-3.5 transition", more && "rotate-180")} />
      </button>
      {more && (
        <label className="mt-2 flex max-w-xs items-center gap-3 text-sm text-slate-300">
          Seed
          <input type="number" className="input" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} />
        </label>
      )}
      {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}
      <div className="mt-5 flex flex-wrap gap-3">
        <button className="btn-primary px-6 py-3 text-base" disabled={busy || !options.length} onClick={go}>
          {busy ? <Loader2 className="h-5 w-5 animate-spin" /> : <ArrowRight className="h-5 w-5" />}Create {prompts} image{prompts > 1 ? "s" : ""}
        </button>
        {onCancel && <button className="btn-ghost" onClick={onCancel}>Back to results</button>}
      </div>
    </section>
  );
}

function Results({ r, d, gens, onAgain }: { r: Reconstruction; d: Derived; gens: Generation[]; onAgain: () => void }) {
  const navigate = useNavigate();
  // Slot (caption / detailed / structured) of each image; edited images have no research condition to read it from.
  const slot = (g: Generation) => COND_TEXT[CONDS.find((c) => d.set[c]?.id === g.id) ?? "A_caption"];
  const working = gens.some((g) => PENDING.has(g.status));
  const scoring = !working && gens.some((g) => g.metrics.some((m) => PENDING.has(m.status)));
  const ready = gens.filter((g) => g.status === "completed").length;
  const keys = Object.keys(METRIC_TEXT).filter((k) => gens.some((g) => g.metrics.some((m) => m.metric === k)));
  const value = (g: Generation, k: string) => {
    const m = g.metrics.filter((x) => x.metric === k && x.role === "evaluation").at(-1);
    return m?.status === "completed" ? m.value : null;
  };
  const higher = (k: string) => gens.flatMap((g) => g.metrics).find((m) => m.metric === k)?.higher_is_better ?? true;
  const closest = (k: string) => {
    const vals = gens.map((g) => [g, value(g, k)] as const).filter(([, v]) => v !== null) as [Generation, number][];
    if (vals.length < 2) return null;
    const best = vals.reduce((a, b) => ((higher(k) ? b[1] > a[1] : b[1] < a[1]) ? b : a));
    return vals.filter(([, v]) => v === best[1]).length > 1 ? null : best[0].id;
  };
  const p = gens[0]?.params;
  const shape = `${p?.width ?? 1} / ${p?.height ?? 1}`;
  const wide = (p?.width ?? 1) / (p?.height ?? 1) > 1.2;

  return (
    <>
      <StepBar current={working || scoring ? 2 : 3} />
      <Heading title={working ? `Recreating… ${ready} of ${gens.length} ready` : scoring ? "Measuring similarity…" : "How close did each prompt get?"}>
        {working ? "Each image uses the same model, seed and settings — only the prompt differs."
          : `Same model (${MODEL_NAME[gens[0]?.model_key] ?? gens[0]?.model_key}), seed ${p?.seed}, ${p?.steps} step${p?.steps === 1 ? "" : "s"} and ${p?.width}×${p?.height} for every image.`}
      </Heading>

      <div className={clsx("grid gap-4 sm:grid-cols-2", !wide && "lg:grid-cols-4")}>
        <figure className="overflow-hidden rounded-xl border-2 border-slate-500/50 bg-ink-900">
          <img src={r.image.url} alt="Your photo" style={{ aspectRatio: shape }} className="w-full bg-ink-850 object-contain" />
          <figcaption className="p-3"><p className="font-medium text-slate-100">Your photo</p><p className="text-xs text-slate-400">The reference</p></figcaption>
        </figure>
        {gens.map((g) => <ResultCard key={g.id} g={g} t={slot(g)} shape={shape} edited={isEdited(d.byId.get(g.prompt_version_id))} />)}
      </div>

      {keys.length > 0 && !working && (
        <section className="mt-8 overflow-x-auto rounded-xl border border-ink-700">
          <table className="w-full min-w-[560px] text-sm">
            <thead className="bg-ink-900/80 text-left text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">Similarity to your photo</th>
                {gens.map((g) => <th key={g.id} className="px-4 py-3 font-medium">{slot(g).title}</th>)}
              </tr>
            </thead>
            <tbody className="divide-y divide-ink-800">
              {keys.map((k) => {
                const win = closest(k);
                return (
                  <tr key={k}>
                    <td className="px-4 py-3 text-slate-300">{METRIC_TEXT[k]}<span className="ml-1 text-xs text-slate-500">{higher(k) ? "↑ higher is closer" : "↓ lower is closer"}</span></td>
                    {gens.map((g) => {
                      const v = value(g, k);
                      return (
                        <td key={g.id} className={clsx("px-4 py-3 font-mono tabular-nums", g.id === win ? "text-emerald-300" : "text-slate-200")}>
                          {v === null ? <span className="text-slate-500">{g.metrics.some((m) => m.metric === k && PENDING.has(m.status)) ? "…" : "—"}</span> : fmtNum(v, 3)}
                          {g.id === win && <span className="ml-2 rounded bg-emerald-500/15 px-1.5 py-0.5 font-sans text-[11px]">closest</span>}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="border-t border-ink-800 bg-ink-900/50 px-4 py-2.5 text-xs text-slate-500">
            One photo, one seed: this shows what happened here, not which prompt style is better in general. The metrics often disagree.
          </p>
        </section>
      )}

      <div className="mt-8 flex flex-wrap gap-3">
        <button className="btn-primary px-5 py-2.5" onClick={() => navigate("/")}><ImagePlus className="h-4 w-4" />Try another photo</button>
        <button className="btn-secondary px-5 py-2.5" onClick={onAgain} disabled={working}><RotateCcw className="h-4 w-4" />Recreate with other settings</button>
        <Link className="btn-ghost px-5 py-2.5" to={{ pathname: "/compare", search: `?r=${r.id}` }}>Rate the images or refine prompts →</Link>
      </div>
    </>
  );
}

function ResultCard({ g, t, shape, edited }: { g: Generation; t: { title: string; sub: string }; shape: string; edited: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <figure className="flex flex-col overflow-hidden rounded-xl border border-ink-700 bg-ink-900">
      <div style={{ aspectRatio: shape }} className="flex items-center justify-center bg-ink-850">
        {g.output_image ? <img src={g.output_image.url} alt={t.title} className="h-full w-full object-contain" />
          : g.status === "failed" ? <span className="px-4 text-center text-sm text-rose-300">Failed{g.error ? `: ${g.error}` : ""}</span>
          : <Loader2 className="h-6 w-6 animate-spin text-slate-500" />}
      </div>
      <figcaption className="flex-1 p-3">
        <p className="flex items-center gap-2 font-medium text-slate-100">{t.title}{edited && <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[11px] font-normal text-amber-200">edited by you</span>}</p>
        <p className="text-xs text-slate-400">{t.sub}</p>
        <button className="mt-2 flex items-center gap-1 text-xs text-accent-300 hover:text-accent-200" onClick={() => setOpen((v) => !v)}>
          {open ? "Hide prompt" : "Show prompt"}<ChevronDown className={clsx("h-3 w-3 transition", open && "rotate-180")} />
        </button>
        {open && <p className="mt-1.5 max-h-40 overflow-y-auto rounded-md bg-ink-950 p-2 font-mono text-[12px] leading-relaxed text-slate-300">{g.positive}</p>}
      </figcaption>
    </figure>
  );
}
