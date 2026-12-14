# CLAUDE.md — the Autoagent-Steered Diffusion campaign

Guidance for Claude Code working in `campaigns/asd_campaign/`. The plan and the queue are not
in this repo: they live in the sibling `autoagent_steered_diffusion` checkout (`asteer`) at
`plans/BACKLOG.md` — start at its `#start-here` queue, and at `#on-delta` on Delta. See this
repo's root `CLAUDE.md` for the rest.

## WARNING: "Model A/B/C" means two unrelated things, and this campaign touches both

**There are two independent A/B/C namespaces in the five checkouts. A letter on its own is
ambiguous and must never be written without its namespace.** They are not versions of each
other, they are not layers of one design, and nothing maps one onto the other — the collision
is accidental.

### 1. The ASD **surrogates** — what this campaign trains, promotes and scores with

Declared once, in `ROME/examples/impress/small_molecule_binding/streams.py:63`-`:65`:

| letter | `model_id` | what it is |
|---|---|---|
| **Model A** | `lig_anchor` | regresses on an *action* (an anchor set), not an embedding — `asteer/features.py:250` |
| **Model B** | `pocket_preorg` | the pocket-preorganisation scorer; `preorg_score` consults it and it feeds the FK potential |
| **Model C** | `aff_delta` | trains on `dg_corrected`, whose only source is the ABFE labeller |

These are **ROME-trained regressors**. They decide nothing about the campaign: they return
numbers that score or steer designs. This is the sense meant by *"is a promoted Model B
consulted by the next design round"*, by `MODEL_B`, and by nearly every "Model B" in `asteer`'s
`plans/`.

**Model B is currently a flat prior** (asteer backlog 164) — constants published as v0, fitted
on nothing, deliberately flat so it does not choose which designs get labelled. A number out of
`preorg_score` therefore does **not** mean a trained model answered; `rule=prior_model_allowed`
is the string that says a prior did.

### 2. The IMPRESS **control models** — `impress-a run … --model A|B|C|D`

A different axis entirely: which *planner* drives an IMPRESS campaign.
`IMPRESS/agent/src/impress_a/policy/registry.py`:

| letter | what it selects |
|---|---|
| **A** | a per-node reasoner — **unwired today** (`:109`, see `agentic.py`) |
| **B** | a `DecisionModel`; `None` selects `RehearsalOracle`, the deterministic one (`:111`). `--model-profile` reaches **B alone** |
| **C** | an external planner over the control plane (`impress-a serve --model C`), with a declared fallback (`:73`-`:80`) |
| **D** | the built-in planner, plus a replay variant (`:99`) |

**This campaign passes no `--model` at all** — look at `ARGS` in `delta_sbatch.sh`. The design
chain is the declared stage list in `IMPRESS/agent/campaigns/asd-smb-delta.yaml`, composed by
`impress_a.compose.composer.Composer` and judged by QC gates. The `--model D` in that spec's
header comment is the standalone-CLI usage line, not what a campaign run does.

### How to tell which one you are reading, and how to write it

- **`MODEL_A`/`MODEL_B`/`MODEL_C`, a `model_id`, a registry, a promotion, a score, a label, a
  `surrogates.models` entry, ROME, `asteer`** → namespace 1, the surrogates.
- **`--model`, `--model-profile`, a planner, a node, a directive, `policy/`, `impress-a serve`**
  → namespace 2, the control models.
- **Write the namespace, always**: *"Model B (`pocket_preorg`)"* or *"IMPRESS control model B"*.
  A bare "Model B" in a commit message, an episode doc or a backlog row is a defect in the
  record, because the two readings lead to different files.

**The trap this warning exists for**: both namespaces have an **A that involves a reasoner and
is not wired**. IMPRESS control model A is an unwired per-node reasoner; ASD Model A
(`lig_anchor`) is a surrogate that has never had a label in production. They are unrelated, and
reading one row as the other has already caused confusion.

**And neither namespace is an LLM driving this campaign.** AuCaM's decisions are
`AsdPolicy`/`AsdController` — a deterministic phase machine — and the LLM seam beside it
(`steering.py`'s `advise()`) returns `None` by design, with its result *recorded and not read*.
If a reasoner is ever attached, `IMPRESS/agent/src/impress_a/policy/llm.py:133` `_check` is what
enforces the machine-wide model-provenance policy at profile-load time.
