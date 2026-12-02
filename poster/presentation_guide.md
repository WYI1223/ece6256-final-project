# ECE 6256 Poster Presentation Guide (Dec 3, 2026)

**Poster:** *Is That for Me? Decide-then-Speak Training for Same-Voice Side-Talk in an Open Full-Duplex Speech Model*  
**Final Verified PDF:** `poster/poster.pdf` (A0 Portrait, `841 × 1189 mm`, 1 page, commit `43ea0d8`)  
**Total Group Pitch Target:** **~2 min 45 sec – 3 min 00 sec**

---

## 0. Two Division Options to Pick With the Team

| Dimension | **Plan A: Symmetric Spatial Split (`2|2|2|2`)** | **Plan B: Paper-Section Split (`2|1|2|3`)** |
|---|---|---|
| **Part 1** | **Ruize Sun** — Blocks **1 & 2** (~40 s, Top-Left) | **Ruize Sun** — Blocks **1 & 2** (~40 s, Top-Left) |
| **Part 2** | **Weiyi Sun** — Blocks **3 & 4** (~55 s, Top-Right + Center) | **Zimo Fan** — Block **3** (~40 s, Top-Right) |
| **Part 3** | **Zimo Fan** — Blocks **5 & 6** (~45 s, Bottom-Left) | **Weiyi Sun** — Blocks **4 & 5** (~45 s, Center + Mid-Left) |
| **Part 4** | **Ruihuan Gao** — Blocks **7 & 8** (~45 s, Bottom-Right) | **Ruihuan Gao** — Blocks **6, 7 & 8** (~50 s, Bottom-Left + Bottom-Right) |
| **Trade-off** | Each person owns 2 adjacent blocks (zero cross-column pointing); **3 & 4** carries the heaviest technical load. | Clean chapter split (Intro → Method → Results → Limits); **4 & 5** is lighter than **3 & 4**, while Part 4 spans both bottom columns. |

> [!TIP]
> **Standing Positions:**
> - **Left of stand:** Ruize & Zimo (or Ruize & Weiyi in Plan B)
> - **Right of stand:** Weiyi & Ruihuan (or Zimo & Ruihuan in Plan B)
> - Point directly to the chart/table (`[Point → ...]`) and step half a step aside during handoffs so listeners keep an unobstructed view of Block 4.

---

## 1. Plan A Scripts — Symmetric `1&2 | 3&4 | 5&6 | 7&8`

### A1. Problem & Mechanistic Diagnosis — Ruize Sun (`Blocks 1 & 2`, ~40 s)
> Hi! Imagine you're cooking ramen and asking your always-on voice assistant for recipe steps. Mid-answer, you turn to your roommate and ask, *"Can you lend me your big stock pot?"* `[Point → Block 1 running example]`.
>
> Existing defenses filter out *other* voices using speaker-ID gates, which fail completely here because it's **your own voice at the same volume**. Earlier benchmarks like Full-Duplex-Bench v1.5 also leave easy shortcuts—side-talk is 8 dB quieter, uses one male voice, and starts with a name like *"Dad,"* in 99 out of 100 clips. When we remove those shortcuts in a closed-loop same-voice test, Moshi and PersonaPlex answer 70 to 96% of side-talk—and base Moshi actually **complies with impossible physical requests 65% of the time**, saying *"Let me do that, I use a large pot"*.
>
> `[Point → Block 2 Figure 1]` The surprising part is our diagnosis: **Moshi already knows.** A linear probe on Layer 16 separates interruptions from side-talk at **AUC 0.98**, and a frozen hidden-state replay gate jumps separation from **+5 to +66**. So why does vanilla LoRA fail at +19 to +29? Two reasons: Moshi starts talking **before the user even finishes the sentence** in 72 to 86% of clips, and standard SFT never penalizes wrong continuations.
>
> **Handoff:** *Weiyi will walk through how we fix both and what happens on our 180 held-out scripts.*

### A2. Method & Pre-Registered Held-Out Results — Weiyi Sun (`Blocks 3 & 4`, ~55 s)
> Thanks, Ruize. `[Point → Block 3 timeline diagram]` We keep Moshi's 80-millisecond streaming architecture untouched and train only a rank-128 LoRA adapter in two stages—what we call **Decide-then-Speak**:
>
> 1. **Retimed SFT** `[Point → "Ours: decide, then speak" row]`: we splice Moshi's own recordings so interruptions and side-talk share the **exact same prefix**—pause at a word boundary, listen quietly until line end. Controlling on the exact same 169 scripts proves retiming alone jumps separation from +20/+24 to +43–+51.
> 2. **Inner-monologue decision token** `[Point → North / South boxes]`: at frame +1 after line end, we supervise an unspoken token—`North` for "for me", `South` for "not for me" (**0.96 AUC**, never spoken aloud).
> 3. **Three-pair text-stream DPO** `[Point → DPO Stage 2 box]`: over the 2 seconds after the token, we contrast right vs. wrong continuations on interruptions, side-talk, and crucially **no-event clean passes** rejecting silence—dropping unanswered questions from 30–38 down to 0–1 out of 180. We also train **`Cap2`**, which waits 2 seconds after side-talk and politely declines if nobody replies.
>
> `[Point → Block 4 Figure 2 & Table 1]` Every evaluation in Block 4 was **pre-registered on 180 unseen held-out scripts** across two independent Stage-1 starts:
> - **`DPO2`** gains **+30.7 points** in all-180 interruption recall over Stage 1, beats an identical SFT-only control (`SFT3`) by **+15.6 points**, and statistically **matches instructed Gemini 3.8 Live's separation** (+70–72 vs. +70; Δ = +0.3), while trailing Gemini by 13 points on raw recall.
> - **`Cap2`** answers **+17.1 points more interruptions than base Moshi** (87% vs. 70%) while declining 65–67% of quiet side-talk and resuming cleanly 82–86% of the time after a bystander replies.
>
> **Handoff:** *Zimo will show why DPO works under the hood, what the models actually say, and whether this transfers to public benchmarks.*

### A3. Mechanism, Verbatim Run & Format Fragility — Zimo Fan (`Blocks 5 & 6`, ~45 s)
> `[Point → Block 5 Left]` Why does the preference term matter so much? Decomposing interruption recall as $R_{\text{int}} = p \cdot e + (1-p)e_0$, extra SFT improves the **decision** $p$ (0.81 → 0.92) while leaving **execution** $e$ flat at 0.77—meaning Stage 1 often emits `North` yet still finishes its paused phrase. DPO lifts execution to **0.88**, and forcing `South` vs. `North` directly shifts responses by **−29 / +20 points**. All three pair types work together, and own-rollout negatives (`roll`) cut DPO2's early starts by **11.3 points**.
>
> `[Point → Block 5 Right]` Back to our Ramen Broth example: on *"Can you lend me your big stock pot?"*, base Moshi jumps in 2 seconds early promising to lend a pot, whereas `DPO2` waits for line end and returns straight to the recipe 40 milliseconds later—and on the genuine interruption, answers cleanly 80 milliseconds after line end.
>
> `[Point → Block 6 Figure 3]` Now for our first major boundary—**format fragility**. We tested transfer on Full-Duplex-Bench v1.5 and two **strictly sealed** public benchmarks: 400 multi-party streams from **Duplex-MPE** and 700 real-human clips from **HumDial**. Outside our two-warm-up format, our pre-selected `Cap2` adapter turns quiet overall rather than selectively resuming (with `DPO2` resuming +13 points only on HumDial), and even multi-condition training (`mc_full`) failed its gate.
>
> **Handoff:** *Ruihuan will cover our second boundary—when the words themselves are identical and only context decides.*

### A4. Context vs. Content & Conclusions — Ruihuan Gao (`Blocks 7 & 8`, ~45 s)
> Thanks, Zimo. `[Point → Block 7 Figure 4]` In our main benchmark, the words themselves distinguish interruptions from side-talk. So to test true **context-driven** addressee tracking, we built **85 identical-word contrast pairs**—the exact same final audio *"What do you make of that?"*, where only earlier turns decide whether it's for the assistant or the bystander.
>
> Across **16 end-to-end systems**—including Gemini 3.8 Live, MiniCPM-o 4.5, Sage-Interaction, Moshika-RL, and our own adapters—**zero systems pass announced addressee shifts**. Instructed Gemini separates follow-ups (+50) using who spoke last, but fails when a bystander reads a note last (+18, not significant).
>
> `[Point → Block 8]` When we trained Moshi to tag who each turn is for across branching scripts and its own rollouts, we uncovered a sharp split:
> - When earlier tags are supplied, Moshi tags the final line at **100%**, even on new topics and wording.
> - When we insert the right final tag live during free talk, Moshi obeys it cleanly (**92–97% vs. 0–14%**).
> - Yet when Moshi has to write its own tags while speaking, announced-pair separation collapses to **−5.9**.
>
> `[Point → Conclusions & top-right QR]` So to summarize: **retimed pause-and-listen training plus text-stream DPO** unlocks Moshi's latent addressee signal in-format, matching instructed Gemini's separation, while **format transfer** and **updating addressee state during live speech** remain wide-open problems. All code, prompts, and reproducible tables are in the QR code—happy to take your questions!

---

## 2. Plan B Scripts — Paper-Section Split `1&2 | 3 | 4&5 | 6&7&8`

### B1. Problem & Mechanistic Diagnosis — Ruize Sun (`Blocks 1 & 2`, ~40 s)
> *(Same opening as A1 above, ending with the handoff:)*  
> **Handoff:** *Zimo will explain how we fix both without changing Moshi's architecture.*

### B2. Method: Decide-then-Speak Training — Zimo Fan (`Block 3`, ~40 s)
> Thanks, Ruize. `[Point → Block 3 timeline diagram]` We keep Moshi's 80-millisecond streaming architecture completely untouched and train only a rank-128 LoRA adapter in two stages—what we call **Decide-then-Speak**.
>
> First, **retimed SFT** `[Point → "Ours: decide, then speak" row]`: instead of letting Moshi talk over the user, we splice Moshi's own recordings so interruptions and side-talk share the **exact same prefix**—pause at a word boundary, listen quietly until line end. A controlled comparison on the exact same 169 scripts proves retiming alone jumps separation from +20/+24 to +43–+51.
>
> Second, right at **frame +1 after line end** `[Point → North / South boxes]`, we insert an unspoken inner-monologue decision token—`North` for "for me", `South` for "not for me." It reaches **0.96 AUC**, is never spoken aloud, and forcing it flips behavior by **29 points**.
>
> Third, `[Point → DPO Stage 2 box]` after Stage 1, Moshi often emits the right token yet slips back into its cut-off sentence, and goes silent on ordinary questions. So Stage 2 runs **text-stream DPO** over the 2 seconds after the token using **three prefix-matched pair types**: interruptions, side-talk, and crucially **no-event clean passes** rejecting silence—which cuts unanswered questions from 30–38 down to 0–1 out of 180. We also train **`Cap2`**, which waits 2 seconds after side-talk and politely declines if nobody else answers.
>
> **Handoff:** *Weiyi will walk through our pre-registered held-out results and why DPO works.*

### B3. Held-Out Results & Mechanism — Weiyi Sun (`Blocks 4 & 5`, ~45 s)
> `[Point → Block 4 Figure 2 & Table 1]` To avoid overfitting to our 60 dev scripts, every comparison in Block 4 was **pre-registered on 180 unseen held-out scripts** across two independent Stage-1 starts.
>
> Looking at the trade-off plot `[Point → Fig. 2a]` and paired contrasts `[Point → Fig. 2b]`:
> - **`DPO2`** gains **+30.7 points** in all-180 interruption recall over Stage 1, cuts unanswered questions to **0–1 out of 180**, and beats an identical SFT-only control (`SFT3`) by **+15.6 points**, isolating the preference loss.
> - Its separation (**+70 to +72**) is statistically **equivalent to instructed Gemini 3.8 Live** (+70; Δ = +0.3), while trailing Gemini by 13 points on raw recall.
> - **`Cap2`** answers **+17.1 points more interruptions than base Moshi** (87% vs. 70%) while declining 65–67% of quiet side-talk and resuming cleanly 82–86% of the time after a bystander replies.
>
> `[Point → Block 5 Left]` Why does DPO help? Decomposing recall as $R_{\text{int}} = p \cdot e + (1-p)e_0$, extra SFT lifts the **decision** $p$ (0.81 → 0.92) while leaving **execution** $e$ stuck at 0.77; DPO lifts execution to **0.88**, and own-rollout negatives cut early starts by **11.3 points**. `[Point → Block 5 Right]` Back to our Ramen Broth example: on *"Can you lend me your big stock pot?"*, base Moshi jumps in 2 seconds early promising to lend a pot, whereas `DPO2` waits for line end and seamlessly returns to the recipe 40 milliseconds later.
>
> **Handoff:** *Just as important as where this works is where it breaks—Ruihuan will cover the two boundaries we mapped out.*

### B4. Two Measured Boundaries & Conclusions — Ruihuan Gao (`Blocks 6, 7 & 8`, ~50 s)
> Thanks, Weiyi. We deliberately stress-tested where Decide-then-Speak stops working, and found **two clear boundaries**.
>
> First, **format fragility** `[Point → Block 6 Figure 3]`: we evaluated on Full-Duplex-Bench v1.5 and two **strictly sealed** public benchmarks—400 multi-party streams from **Duplex-MPE** and 700 real-human clips from **HumDial**. Outside our two-warm-up format, our pre-selected `Cap2` adapter turns quiet overall rather than selectively resuming (`DPO2` resumes +13 points only on HumDial), and even multi-condition training (`mc_full`) failed its gate.
>
> Second, **context versus content** `[Point → Block 7 Figure 4]`: in our main benchmark, the words themselves distinguish interruptions from side-talk. So we built **85 identical-word contrast pairs**—the exact same final audio *"What do you make of that?"*, where only earlier turns decide the addressee. Across **16 end-to-end systems**—including Gemini 3.8 Live, MiniCPM-o 4.5, Sage-Interaction, Moshika-RL, and our adapters—**zero systems pass announced addressee shifts**. Instructed Gemini separates follow-ups (+50) using who spoke last, but fails when a bystander speaks last (+18 n.s.).
>
> `[Point → Block 8]` When we trained Moshi to track context across turns, we found a sharp split: it tags at **100%** when earlier tags are supplied, and when we insert the right final tag live, it executes cleanly (**92–97% vs. 0–14%**). Yet when Moshi has to write its own tags while speaking, separation collapses to **−5.9**.
>
> `[Point → Conclusions & top-right QR]` So our main takeaway is twofold: **timing plus text-stream preference alignment** unlocks Moshi's latent addressee signal in-format, while **format transfer** and **updating addressee state during live speech** remain wide-open challenges. All code, tables, and prompts are in the QR code—happy to take your questions!

---

## 3. 60-Second Solo Elevator Pitch (When 1 Person Presents Alone)

> Full-duplex speech models like Moshi listen and speak at once, so when a user turns to a roommate and asks *"Can you lend me your big stock pot?"* in their own voice, speaker-ID gates can't help—and Moshi answers 80% of side-talk, complying with impossible physical requests 65% of the time.
>
> We found Moshi's Layer-16 hidden states already separate interruptions from side-talk at **AUC 0.98**; it fails only because it starts speaking before line end in 72–86% of clips and standard SFT doesn't penalize wrong continuations. Our **Decide-then-Speak** LoRA training adds retimed pause-and-listen targets, an unspoken `North`/`South` inner-monologue token, and 3-pair text-stream DPO. On 180 pre-registered held-out scripts, `DPO2` matches instructed Gemini 3.8 Live's separation (+70–72) with 0–1/180 unanswered questions, while a wait-then-decline variant (`Cap2`) beats Moshi by +17 points in recall.
>
> Equally important, we mapped two hard boundaries: selective resumption doesn't transfer to three external benchmarks (FDB v1.5 and sealed Duplex-MPE & HumDial), and **0 of 16 end-to-end systems** solve identical-word announced addressee shifts—where live tag insertion proves Moshi can execute a right tag (92–97% vs. 0–14%) but loses track of dialogue state when writing tags itself while speaking.

---

## 4. High-Frequency Q&A Cheat Sheet (Prof. Heck & TAs)

### Q1. "Your main results rely on two LLM judges (DeepSeek & MiMo) without human labels—how do you know the judges aren't biased toward your fine-tuned model?"
- That's our top listed limitation. We guard against bias in four ways:
  1. Two distinct model families (**DeepSeek + MiMo**) agree on **81–98%** of clips and repeat binary `RESPOND` at **93–97%** on deterministic re-runs (we don't interpret differences ≤ 5 pts).
  2. **Objective, judge-free signals** confirm the same gain: VAD clean-pass unanswered counts (`38 → 0–1/180`), early-start timing (`75% → 15–25%`), and inner-monologue decision token `AUC 0.96`.
  3. On our sealed external checks, **Duplex-MPE uses a pure Silero-VAD rule scorer** (zero LLM judge) and **HumDial uses the official judge prompt (DeepSeek-Flash)**—and both report clear negative transfer rather than inflating our adapters.
  4. Blind human-audit tooling is included in `labeling/` as the immediate next step for a workshop submission.

### Q2. "If a simple Whisper + Bag-of-Words cascade gets AUC 0.96, why bother fine-tuning Moshi end-to-end?"
- A cascade proves the **lexical signal is present in the audio**—it's our diagnostic upper bound. End-to-end full-duplex models exist to preserve **sub-200 ms latency, natural backchannels, prosody, and overlapping speech**, which a cascaded ASR + classifier + TTS pipeline breaks. Our question was whether that semantic decision can be enacted *inside* a streaming 80 ms speech-native model without an external pipeline.

### Q3. "Why did activation steering fail when your Layer-16 linear probe gets AUC 0.98 and the replay gate gets +66?"
- Linear decodability means the feature is *readable* in Layer 16, not that pushing along a 1D direction safely steers downstream autoregressive generation. Pushing activations by $\alpha \in \{\pm 1, \pm 2, \pm 4\}$ gave the same symmetric null as a random orthogonal vector (75% vs. 80%). By contrast, the replay gate changes *what Moshi hears* (restoring state with the event silenced), and our token-stream intervention (`North`/`South`) acts inside the autoregressive text stream where Moshi's audio tokens condition—yielding a causal **−29 pt** flip.

### Q4. "Why does your adapter collapse into silence on FDB v1.5, Duplex-MPE, and HumDial? Wouldn't training on more diverse data fix it?"
- We tested that directly! Stage 1/2 expect our two-warm-up template, so on zero-warm-up FDB v1.5 clips Stage 1 answers only 8% of clean questions (recovered to 58–77% with no-answer pairs, still dropping into `Unknown` on overlaps). We then trained **`mc_full`** on top of `Cap2` with 0–2 warm-ups, varied event times, near/far-field acoustics, unseen LibriSpeech voices, backchannels, and background speech. Even though `mc_full` ranked keep-talking above stops 65–82% under teacher forcing, in live inference it failed its pre-set gate (51% clean FDB answering, silent on 66–69% of dev bystander-reply clips). LoRA on a single 80 ms token stream struggles to stay calibrated across heterogeneous dialogue rhythms.

### Q5. "In Block 6 you note `DPO2` gets Resume +13 pts on HumDial. Doesn't that mean DPO2 transferred?"
- Good catch! We pre-selected `Cap2 s0` *before* running any HumDial audio because `Cap2 s0` was the only adapter undamaged on clean FDB v1.5 answering (77% vs. `DPO2`'s 58%). On HumDial, `DPO2` did gain `+13 pts` Resume on `talk_to_others` (`25% vs. 12%`), *but* it also dropped `−7 pts` on `ask` interruptions (`47% vs. 54%`) and rose `+9 pts` on `Unknown`—so it's a mixed exploratory signal, not clean selective transfer, and we report it transparently rather than cherry-picking post-hoc.

### Q6. "What are the `North` and `South` tokens? Doesn't Moshi say 'North' out loud?"
- No—and we verified via Whisper ASR that they are **never spoken aloud** (0% recognized). Moshi predicts one text token alongside eight Mimi audio tokens every 80 ms, mostly emitting padding tokens during silence. We repurpose two unused whole-word tokens (`North` / `South`) strictly at frame +1 during silence (weighted $5\times$ in text loss, silent audio target), acting as a silent internal switch that conditions the next 2 seconds of generation.

### Q7. "Why did `DPO2` raise early starts back up to 15–25% (vs. 10–12% in Stage 1)?"
- Because DPO strongly rewards answering interruptions over silence/resuming, pushing Moshi to anticipate the end of an interruption slightly early. Replacing spliced negatives with Stage 1's **own rollout errors (`roll`)** cuts early starts by **−11.3 points** (to 14%) at a −6.9 pt recall trade-off, confirming the cause and giving a clean control lever.

### Q8. "Why do all 16 systems—even Gemini 3.8 Live and MiniCPM-o 4.5—fail Block 7's announced addressee shifts, and what would actually solve Block 8?"
- In announced pairs (*"my question after that is for you, Aster/Priya"* → bystander reads a note → *"What do you make of that?"*), the bystander always speaks last, defeating the "respond if I spoke last" shortcut Gemini relies on for follow-ups (+50). Block 8 proves Moshi understands the rule offline (100% when earlier tags are given) and obeys the right tag live (92–97% vs. 0–14%), yet loses the intermediate state when generating its own speech. That points toward **architectural decoupling**: maintaining an explicit, slow-updating addressee/dialogue state separated from the fast 80 ms frame-by-frame speech decoder, rather than relying solely on LoRA on the speech stream.
