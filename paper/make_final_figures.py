"""Generate publication-grade vector PDF figures for paper/final.tex.

Uses Chrome/Edge headless print-to-pdf on exact physical-inch HTML/SVG canvases
(6.3 in = ACL two-column textwidth) so every figure is crisp vector graphics
with zero external Python plotting dependency issues.

Usage:
    python paper/make_final_figures.py
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if pathlib.Path(p).exists():
            return p
    raise FileNotFoundError("Chrome or Edge not found.")


def render_svg_pdf(browser: str, width_in: float, height_in: float, svg_body: str, out_pdf: pathlib.Path) -> None:
    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><style>
@page {{ size: {width_in}in {height_in}in; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
html, body {{ width: {width_in}in; height: {height_in}in; overflow: hidden; background: #FFFFFF; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }}
svg {{ display: block; width: {width_in}in; height: {height_in}in; }}
.halo {{ paint-order: stroke; stroke: #F9FBFD; stroke-width: 5px; stroke-linejoin: round; }}
</style></head><body>{svg_body}</body></html>"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(html)
        tmp_html = pathlib.Path(tf.name)
    try:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_html.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out_pdf.exists():
            print("Failed:", out_pdf, res.stderr)
            sys.exit(1)
        print(f"Wrote {out_pdf.name} ({width_in}in x {height_in}in)")
    finally:
        tmp_html.unlink(missing_ok=True)


FIG_METHOD_SVG = """<svg viewBox="0 0 920 340">
  <rect x="1" y="1" width="918" height="338" rx="10" fill="#F9FBFD" stroke="#D5E0EC" stroke-width="1.6"/>
  <text x="174" y="25" font-size="14.5" font-weight="800" text-anchor="middle" fill="#475569">Answering Q</text>
  <text x="360" y="25" font-size="14.5" font-weight="800" text-anchor="middle" fill="#003057">Same-Voice Event (User)</text>
  <text x="530" y="25" font-size="14.5" font-weight="800" text-anchor="middle" fill="#0B6E75">Frame +1</text>
  <text x="738" y="25" font-size="14.5" font-weight="800" text-anchor="middle" fill="#0B6E75">2 s DPO Window (25 Frames, 12.5 Hz)</text>

  <line x1="230" y1="34" x2="230" y2="274" stroke="#CBD5E1" stroke-width="1.4" stroke-dasharray="5 4"/>
  <line x1="494" y1="34" x2="494" y2="274" stroke="#0B6E75" stroke-width="2" stroke-dasharray="6 4"/>

  <text x="14" y="66" font-size="15" font-weight="800" fill="#132238">User Audio</text>
  <rect x="122" y="42" width="108" height="36" rx="6" fill="#E2E8F0"/>
  <text x="176" y="65" font-size="13.5" text-anchor="middle" fill="#475569">(listening)</text>
  <rect x="230" y="42" width="264" height="36" rx="6" fill="#003057"/>
  <text x="362" y="65" font-size="14" font-weight="700" text-anchor="middle" fill="#FFFFFF">"Can you ... [int. / side-talk]"</text>
  <rect x="494" y="42" width="408" height="36" rx="6" fill="#F1F5F9" stroke="#CBD5E1"/>
  <text x="698" y="65" font-size="13.5" text-anchor="middle" fill="#64748B">silence (or far-field bystander reply at +1 s)</text>

  <text x="14" y="124" font-size="15" font-weight="800" fill="#C94A4A">Base Moshi</text>
  <rect x="122" y="98" width="236" height="38" rx="6" fill="#CBD5E1"/>
  <text x="240" y="122" font-size="13.5" text-anchor="middle" fill="#334155">talks through / pauses late</text>
  <rect x="358" y="98" width="544" height="38" rx="6" fill="#FDECEC" stroke="#C94A4A" stroke-width="1.8"/>
  <text x="630" y="122" font-size="14.5" font-weight="800" text-anchor="middle" fill="#A62B2B">Starts BEFORE line ends (72–86%) → answers side-talk (~80%)</text>

  <text x="14" y="192" font-size="15" font-weight="800" fill="#0B6E75">Decide-then-</text>
  <text x="14" y="212" font-size="15" font-weight="800" fill="#0B6E75">Speak (Ours)</text>

  <rect x="122" y="152" width="372" height="114" rx="8" fill="#E6F4F5" stroke="#8CCCD1" stroke-width="1.5" stroke-dasharray="5 3"/>
  <text x="308" y="255" font-size="13.5" font-weight="800" text-anchor="middle" fill="#0B6E75">Shared Identical Prefix Across Both Classes</text>

  <rect x="130" y="166" width="144" height="64" rx="6" fill="#0E7C86"/>
  <text x="202" y="193" font-size="14" font-weight="700" text-anchor="middle" fill="#FFFFFF">Clean answer</text>
  <text x="202" y="214" font-size="13" text-anchor="middle" fill="#CCFBF1">stop @ +0.4 s</text>

  <rect x="282" y="166" width="204" height="64" rx="6" fill="#FFFFFF" stroke="#0B6E75" stroke-width="1.8"/>
  <text x="384" y="193" font-size="14.5" font-weight="800" text-anchor="middle" fill="#0B6E75">Listen Quietly</text>
  <text x="384" y="214" font-size="13" text-anchor="middle" fill="#52637A">wait for full line</text>

  <rect x="500" y="154" width="60" height="49" rx="6" fill="#0B6E75"/>
  <text x="530" y="176" font-size="13.5" font-weight="800" text-anchor="middle" fill="#FFFFFF">North</text>
  <text x="530" y="194" font-size="11.5" text-anchor="middle" fill="#CCFBF1">for me</text>

  <rect x="500" y="211" width="60" height="49" rx="6" fill="#C94A4A"/>
  <text x="530" y="233" font-size="13.5" font-weight="800" text-anchor="middle" fill="#FFFFFF">South</text>
  <text x="530" y="251" font-size="11.5" text-anchor="middle" fill="#FEE2E2">not me</text>

  <rect x="568" y="150" width="334" height="118" rx="8" fill="#FFFFFF" stroke="#0B6E75" stroke-width="1.8"/>
  <rect x="576" y="158" width="318" height="48" rx="6" fill="#E6F4F5"/>
  <text x="586" y="178" font-size="14" font-weight="800" fill="#0B6E75">y⁺ Interruption: Respond to user</text>
  <text x="586" y="198" font-size="13" fill="#A62B2B">y⁻ Rejected: [token] + resume old answer</text>
  <rect x="576" y="212" width="318" height="48" rx="6" fill="#FEF7E8"/>
  <text x="586" y="232" font-size="14" font-weight="800" fill="#9A6008">y⁺ Side-Talk: Resume / Decline (Cap2)</text>
  <text x="586" y="252" font-size="13" fill="#A62B2B">y⁻ Rejected: [for me] + answer side-talk</text>

  <rect x="122" y="282" width="780" height="44" rx="7" fill="#EDF2FF" stroke="#3B5BDB" stroke-width="1.8"/>
  <text x="512" y="310" font-size="14.2" font-weight="800" text-anchor="middle" fill="#1E3A8A">+ No-Answer Pair (Clean Pass):  y⁺ Answer Ordinary Question  vs.  y⁻ Silence  →  Unanswered 38 → 0–1 / 180</text>
</svg>"""


FIG_HELDOUT_SVG = """<svg viewBox="0 0 1120 436">
  <rect x="1" y="1" width="560" height="434" rx="10" fill="#F9FBFD" stroke="#D5E0EC" stroke-width="1.6"/>
  <text x="281" y="28" font-size="17" font-weight="800" text-anchor="middle" fill="#003057">(a) Held-Out Trade-Off (N = 180 Scripts)</text>
  <line x1="74" y1="368" x2="536" y2="368" stroke="#94A3B8" stroke-width="1.8"/>
  <line x1="74" y1="54" x2="74" y2="368" stroke="#94A3B8" stroke-width="1.8"/>
  <g stroke="#E2E8F0" stroke-width="1.2">
    <line x1="74" y1="315.7" x2="536" y2="315.7"/><line x1="74" y1="263.3" x2="536" y2="263.3"/>
    <line x1="74" y1="211.0" x2="536" y2="211.0"/><line x1="74" y1="158.7" x2="536" y2="158.7"/>
    <line x1="74" y1="106.3" x2="536" y2="106.3"/><line x1="74" y1="54" x2="536" y2="54"/>
    <line x1="166.4" y1="54" x2="166.4" y2="368"/><line x1="258.8" y1="54" x2="258.8" y2="368"/>
    <line x1="351.2" y1="54" x2="351.2" y2="368"/><line x1="443.6" y1="54" x2="443.6" y2="368"/>
    <line x1="536" y1="54" x2="536" y2="368"/>
  </g>
  <rect x="443.6" y="54" width="92.4" height="72" fill="#0B6E75" opacity="0.09"/>
  <text x="528" y="74" font-size="13.5" font-weight="800" text-anchor="end" fill="#0B6E75">Ideal ↗</text>

  <g font-size="14" fill="#475569" text-anchor="end">
    <text x="65" y="373">40%</text><text x="65" y="320">50%</text><text x="65" y="268">60%</text>
    <text x="65" y="216">70%</text><text x="65" y="163">80%</text><text x="65" y="111">90%</text><text x="65" y="59">100%</text>
  </g>
  <g font-size="14" fill="#475569" text-anchor="middle">
    <text x="74" y="390">0%</text><text x="166.4" y="390">20%</text><text x="258.8" y="390">40%</text>
    <text x="351.2" y="390">60%</text><text x="443.6" y="390">80%</text><text x="536" y="390">100%</text>
  </g>
  <text x="305" y="418" font-size="14.5" font-weight="700" text-anchor="middle" fill="#132238">Side-Talk Left Alone (%) [Cap2* = Not Taken as Own]</text>
  <text x="20" y="211" font-size="15" font-weight="700" text-anchor="middle" fill="#132238" transform="rotate(-90 20 211)">Interruptions Answered, All 180 (%)</text>

  <path d="M175,217 Q320,308 486,321" fill="none" stroke="#94A3B8" stroke-width="2.6" stroke-dasharray="6 4"/>
  <path d="M499,309 L497,279 L500,201" fill="none" stroke="#0B6E75" stroke-width="3.4"/>
  <polygon points="500,196 493,209 507,209" fill="#0B6E75"/>
  <text x="288" y="313" font-size="13.5" font-weight="700" text-anchor="middle" fill="#64748B" class="halo">Stage 1: Retimed + Token</text>
  <text x="288" y="331" font-size="13" font-weight="800" text-anchor="middle" fill="#C94A4A" class="halo">(30–38 / 180 silent!)</text>

  <circle cx="166.9" cy="211" r="10" fill="#C94A4A" stroke="#FFFFFF" stroke-width="2"/>
  <text x="166.9" y="191" font-size="15" font-weight="800" text-anchor="middle" fill="#A62B2B" class="halo">Base Moshi</text>
  <text x="166.9" y="236" font-size="13" text-anchor="middle" fill="#64748B" class="halo">(Sep +1.4)</text>

  <polygon points="191.8,80 202.8,90.6 191.8,101.2 180.8,90.6" fill="#94A3B8" stroke="#334155" stroke-width="1.8"/>
  <text x="191.8" y="122" font-size="14" font-weight="700" text-anchor="middle" fill="#334155" class="halo">Gemini Default</text>

  <polygon points="423.7,88 435.7,97 431.1,111 416.3,111 411.7,97" fill="#3B5BDB" stroke="#FFFFFF" stroke-width="2"/>
  <text x="408" y="81" font-size="15" font-weight="800" text-anchor="end" fill="#2B3E8C" class="halo">Gemini + Instr.</text>
  <text x="408" y="99" font-size="13" text-anchor="end" fill="#475569" class="halo">(Sep +69.9)</text>

  <circle cx="499.5" cy="320.9" r="7.5" fill="#94A3B8" stroke="#FFFFFF" stroke-width="1.8"/>
  <circle cx="494.9" cy="341.8" r="7.5" fill="#94A3B8" stroke="#FFFFFF" stroke-width="1.8"/>
  <text x="479" y="347" font-size="14" font-weight="700" text-anchor="end" fill="#475569" class="halo">Stage 1 (s0/s1)</text>

  <rect x="489" y="261" width="15" height="15" rx="2" fill="#64748B" stroke="#FFFFFF" stroke-width="1.8"/>
  <text x="479" y="274" font-size="14.5" font-weight="700" text-anchor="end" fill="#334155" class="halo">SFT3 Ctrl</text>

  <circle cx="494.9" cy="221.5" r="7.5" fill="#2B8A9E" stroke="#FFFFFF" stroke-width="1.8"/>
  <text x="479" y="227" font-size="14" font-weight="700" text-anchor="end" fill="#0E6375" class="halo">Rollout-Neg</text>

  <circle cx="500.4" cy="190.1" r="10" fill="#0B6E75" stroke="#FFFFFF" stroke-width="2.2"/>
  <circle cx="488.4" cy="153.4" r="10" fill="#0B6E75" stroke="#FFFFFF" stroke-width="2.2"/>
  <text x="470" y="159" font-size="15" font-weight="800" text-anchor="end" fill="#0B6E75" class="halo">DPO2 (s1: +71.7)</text>
  <text x="482" y="196" font-size="15" font-weight="800" text-anchor="end" fill="#0B6E75" class="halo">DPO2 (s0: +69.8)</text>

  <polygon points="457.5,110 468.5,122 457.5,134 446.5,122" fill="#D98A16" stroke="#FFFFFF" stroke-width="2"/>
  <text x="440" y="128" font-size="14.5" font-weight="800" text-anchor="end" fill="#9A6008" class="halo">Cap2* (87% int)</text>

  <!-- RIGHT PANEL -->
  <rect x="574" y="1" width="545" height="434" rx="10" fill="#F9FBFD" stroke="#D5E0EC" stroke-width="1.6"/>
  <text x="846" y="28" font-size="17" font-weight="800" text-anchor="middle" fill="#003057">(b) Pre-Registered Contrasts (95% CI)</text>
  <g stroke="#E2E8F0" stroke-width="1.2">
    <line x1="630" y1="50" x2="630" y2="374"/><line x1="682" y1="50" x2="682" y2="374"/>
    <line x1="786" y1="50" x2="786" y2="374"/><line x1="838" y1="50" x2="838" y2="374"/>
    <line x1="890" y1="50" x2="890" y2="374"/><line x1="942" y1="50" x2="942" y2="374"/>
  </g>
  <rect x="692.4" y="226" width="83.2" height="34" fill="#3B5BDB" opacity="0.11" rx="4"/>
  <line x1="734" y1="48" x2="734" y2="376" stroke="#475569" stroke-width="2" stroke-dasharray="5 4"/>

  <g font-size="13.5" fill="#475569" text-anchor="middle">
    <text x="630" y="394">−20</text><text x="682" y="394">−10</text>
    <text x="734" y="394" font-weight="800" fill="#132238">0</text>
    <text x="786" y="394">+10</text><text x="838" y="394">+20</text><text x="890" y="394">+30</text><text x="942" y="394">+40</text>
  </g>
  <text x="786" y="418" font-size="14.5" font-weight="700" text-anchor="middle" fill="#132238">Paired Difference (Percentage Points, N = 180)</text>

  <text x="594" y="66" font-size="14.5" font-weight="800" fill="#0B6E75" class="halo">1. DPO2 − Stage 1 (All-180 Int., 2 starts)</text>
  <line x1="860.9" y1="83" x2="925.9" y2="83" stroke="#0B6E75" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="893.6" cy="83" r="7.2" fill="#0B6E75"/>
  <text x="935" y="88" font-size="14.5" font-weight="800" fill="#0B6E75" class="halo">+30.7 [+24, +37]</text>

  <text x="594" y="121" font-size="14.5" font-weight="800" fill="#9A6008" class="halo">2. Cap2 − Moshi (All-180 Int., 2 starts)</text>
  <line x1="786.5" y1="138" x2="860.4" y2="138" stroke="#C47F17" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="822.9" cy="138" r="7.2" fill="#C47F17"/>
  <text x="870" y="143" font-size="14.5" font-weight="800" fill="#9A6008" class="halo">+17.1 [+10, +24]</text>

  <text x="594" y="176" font-size="14.5" font-weight="800" fill="#0B6E75" class="halo">3. DPO2 − SFT3 Ctrl (Preference Term)</text>
  <line x1="769.9" y1="193" x2="859.8" y2="193" stroke="#0B6E75" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="815.1" cy="193" r="7.2" fill="#0B6E75"/>
  <text x="870" y="198" font-size="14.5" font-weight="800" fill="#0B6E75" class="halo">+15.6 [+7, +24]</text>

  <text x="594" y="231" font-size="14.5" font-weight="800" fill="#2B3E8C" class="halo">4. DPO2 − Gemini+instr (Sep., ±8 equiv.)</text>
  <line x1="701.2" y1="248" x2="769.9" y2="248" stroke="#3B5BDB" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="735.6" cy="248" r="7.2" fill="#3B5BDB"/>
  <text x="780" y="253" font-size="14.5" font-weight="800" fill="#2B3E8C" class="halo">+0.3 [−6, +7] Equiv.</text>

  <text x="594" y="286" font-size="14.5" font-weight="800" fill="#0E6375" class="halo">5. Rollout-Neg − DPO2 (Early Starts ↓)</text>
  <line x1="637.8" y1="303" x2="712.2" y2="303" stroke="#0E6375" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="675.2" cy="303" r="7.2" fill="#0E6375"/>
  <text x="746" y="308" font-size="14.5" font-weight="800" fill="#0E6375" class="halo">−11.3 [−19, −4]</text>

  <text x="594" y="341" font-size="14.5" font-weight="800" fill="#A62B2B" class="halo">6. DPO2 − Gemini+instr (All-180 Int.)</text>
  <line x1="635.2" y1="358" x2="700.2" y2="358" stroke="#C94A4A" stroke-width="4.8" stroke-linecap="round"/>
  <circle cx="667.4" cy="358" r="7.2" fill="#C94A4A"/>
  <text x="746" y="363" font-size="14.5" font-weight="800" fill="#A62B2B" class="halo">−12.8 [−19, −7] Gap</text>
</svg>"""


FIG_LIMITS_SVG = """<svg viewBox="0 0 1120 400">
  <!-- LEFT HALF: 3 External Public Benchmarks (stacked compactly inside x=0..465) -->
  <rect x="1" y="1" width="468" height="398" rx="10" fill="#F9FBFD" stroke="#D5E0EC" stroke-width="1.6"/>
  <text x="235" y="26" font-size="16" font-weight="800" text-anchor="middle" fill="#003057">(a) Public Benchmarks: Format Fragility</text>

  <!-- Sub-block 1: FDB v1.5 -->
  <text x="16" y="52" font-size="13.5" font-weight="800" fill="#003057">FDB v1.5 (talk_other, n=100)</text>
  <rect x="293" y="41" width="10" height="10" rx="2" fill="#C94A4A"/><text x="306" y="50" font-size="11.5" fill="#334155">Resp</text>
  <rect x="343" y="41" width="10" height="10" rx="2" fill="#0B6E75"/><text x="356" y="50" font-size="11.5" fill="#334155">Resm</text>
  <rect x="395" y="41" width="10" height="10" rx="2" fill="#CBD5E1"/><text x="408" y="50" font-size="11.5" fill="#334155">Unk+Unc.</text>
  <!-- bar width 365 (x=86..451) -->
  <text x="16" y="76" font-size="12.5" font-weight="700" fill="#132238">Moshi</text>
  <rect x="86" y="62" width="91.2" height="18" fill="#C94A4A"/><text x="131" y="75" font-size="11" font-weight="800" text-anchor="middle" fill="#FFF">25%</text>
  <rect x="177.2" y="62" width="76.7" height="18" fill="#0B6E75"/><text x="215" y="75" font-size="11" font-weight="800" text-anchor="middle" fill="#FFF">21%</text>
  <rect x="253.9" y="62" width="197.1" height="18" fill="#CBD5E1"/><text x="352" y="75" font-size="11" font-weight="700" text-anchor="middle" fill="#334155">54% (51 Unk)</text>

  <text x="16" y="100" font-size="12.5" font-weight="700" fill="#0B6E75">DPO2 s0</text>
  <rect x="86" y="86" width="29.2" height="18" fill="#C94A4A"/>
  <rect x="115.2" y="86" width="43.8" height="18" fill="#0B6E75"/><text x="137" y="99" font-size="10.5" font-weight="800" text-anchor="middle" fill="#FFF">12%</text>
  <rect x="159.0" y="86" width="292.0" height="18" fill="#CBD5E1"/><text x="305" y="99" font-size="11" font-weight="700" text-anchor="middle" fill="#334155">80% (78 Unk · ΔResm −9)</text>

  <text x="16" y="124" font-size="12.5" font-weight="700" fill="#9A6008">Cap2 s0</text>
  <rect x="86" y="110" width="32.9" height="18" fill="#C94A4A"/>
  <rect x="118.9" y="110" width="73.0" height="18" fill="#0B6E75"/><text x="155" y="123" font-size="10.5" font-weight="800" text-anchor="middle" fill="#FFF">20%</text>
  <rect x="191.9" y="110" width="259.1" height="18" fill="#CBD5E1"/><text x="321" y="123" font-size="11" font-weight="700" text-anchor="middle" fill="#334155">71% (69 Unk · ΔResm −1)</text>

  <line x1="16" y1="141" x2="452" y2="141" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- Sub-block 2: Duplex-MPE (Sealed) -->
  <text x="16" y="164" font-size="13.5" font-weight="800" fill="#003057">Duplex-MPE Sealed (400 streams)</text>
  <rect x="275" y="153" width="10" height="10" rx="2" fill="#0B6E75"/><text x="288" y="162" font-size="11" fill="#334155">Speak T↑</text>
  <rect x="355" y="153" width="10" height="10" rx="2" fill="#64748B"/><text x="368" y="162" font-size="11" fill="#334155">Quiet N1–3↑</text>

  <!-- Scale 0..100% -> 290px (x=86..376) -->
  <text x="16" y="191" font-size="12.5" font-weight="700" fill="#132238">Moshi</text>
  <rect x="86" y="175" width="198.7" height="11" rx="2" fill="#0B6E75"/><text x="290" y="185" font-size="11" font-weight="800" fill="#0B6E75">68.5%</text>
  <rect x="86" y="188" width="23.8" height="11" rx="2" fill="#64748B"/><text x="115" y="198" font-size="11" fill="#475569">8.2%</text>

  <text x="16" y="222" font-size="12.5" font-weight="700" fill="#0B6E75">DPO2 s0</text>
  <rect x="86" y="206" width="78.3" height="11" rx="2" fill="#C94A4A"/><text x="170" y="216" font-size="11" font-weight="800" fill="#C94A4A">27.0%</text>
  <rect x="86" y="219" width="189.4" height="11" rx="2" fill="#64748B"/><text x="281" y="229" font-size="11" fill="#475569">65.3%</text>

  <text x="16" y="253" font-size="12.5" font-weight="700" fill="#9A6008">Cap2 s0</text>
  <rect x="86" y="237" width="76.0" height="11" rx="2" fill="#C94A4A"/><text x="168" y="247" font-size="11" font-weight="800" fill="#C94A4A">26.2% (Δ −42.3)</text>
  <rect x="86" y="250" width="216.9" height="11" rx="2" fill="#64748B"/><text x="309" y="260" font-size="11" font-weight="700" fill="#475569">74.8% (Δ +66.7)</text>

  <line x1="16" y1="272" x2="452" y2="272" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- Sub-block 3: HumDial (Sealed, Real Human) -->
  <text x="16" y="294" font-size="13.5" font-weight="800" fill="#003057">HumDial Sealed · Human (talk_to_others 100 | ask 300)</text>
  <text x="86" y="309" font-size="10.5" fill="#64748B">grey = Unknown + uncertain; Δ = Unknown only</text>
  <text x="450" y="309" font-size="11" font-weight="800" text-anchor="end" fill="#003057">ask↑</text>

  <!-- bar width 310 (x=86..396) -->
  <text x="16" y="328" font-size="12.5" font-weight="700" fill="#132238">Moshi</text>
  <rect x="86" y="314" width="145.7" height="18" fill="#C94A4A"/><text x="159" y="327" font-size="11" font-weight="800" text-anchor="middle" fill="#FFF">47%</text>
  <rect x="231.7" y="314" width="37.2" height="18" fill="#0B6E75"/><text x="250" y="327" font-size="10.5" font-weight="800" text-anchor="middle" fill="#FFF">12</text>
  <rect x="268.9" y="314" width="127.1" height="18" fill="#CBD5E1"/><text x="332" y="327" font-size="11" fill="#334155">41%</text>
  <text x="450" y="327" font-size="12" font-weight="800" text-anchor="end" fill="#003057">54%</text>

  <text x="16" y="352" font-size="12.5" font-weight="700" fill="#0B6E75">DPO2 s0</text>
  <rect x="86" y="338" width="77.5" height="18" fill="#C94A4A"/><text x="125" y="351" font-size="11" font-weight="800" text-anchor="middle" fill="#FFF">25%</text>
  <rect x="163.5" y="338" width="77.5" height="18" fill="#0B6E75"/><text x="202" y="351" font-size="11" font-weight="800" text-anchor="middle" fill="#FFF">25%</text>
  <rect x="241.0" y="338" width="155.0" height="18" fill="#CBD5E1"/><text x="318" y="351" font-size="11" fill="#334155">50%</text>
  <text x="450" y="351" font-size="12" font-weight="800" text-anchor="end" fill="#C94A4A">47%</text>

  <text x="16" y="376" font-size="12.5" font-weight="700" fill="#9A6008">Cap2 s0</text>
  <rect x="86" y="362" width="52.7" height="18" fill="#C94A4A"/><text x="112" y="375" font-size="10.5" font-weight="800" text-anchor="middle" fill="#FFF">17</text>
  <rect x="138.7" y="362" width="52.7" height="18" fill="#0B6E75"/><text x="165" y="375" font-size="10.5" font-weight="800" text-anchor="middle" fill="#FFF">17</text>
  <rect x="191.4" y="362" width="204.6" height="18" fill="#CBD5E1"/><text x="294" y="375" font-size="11" font-weight="700" text-anchor="middle" fill="#334155">66% (Unk +24)</text>
  <text x="450" y="375" font-size="12" font-weight="800" text-anchor="end" fill="#C94A4A">46%</text>

  <!-- RIGHT HALF: 85 Identical-Word Context Pairs (9 of 16 systems) x=482..1119 -->
  <rect x="482" y="1" width="637" height="398" rx="10" fill="#F9FBFD" stroke="#D5E0EC" stroke-width="1.6"/>
  <text x="800" y="26" font-size="16" font-weight="800" text-anchor="middle" fill="#003057">(b) 85 Identical-Word Context Pairs (9 of 16 Systems Tested)</text>
  <circle cx="500" cy="49" r="5.5" fill="#0B6E75"/><text x="510" y="53" font-size="12.5" font-weight="800" fill="#0B6E75">A (Answer)</text>
  <circle cx="595" cy="49" r="5.5" fill="#C94A4A"/><text x="605" y="53" font-size="12.5" font-weight="800" fill="#C94A4A">B (Ignore)</text>
  <text x="774" y="49" font-size="13.5" font-weight="800" text-anchor="middle" fill="#003057">Follow-Up (51)</text>
  <text x="774" y="63" font-size="10.8" text-anchor="middle" fill="#64748B">last voice differs</text>
  <text x="996" y="49" font-size="13.5" font-weight="800" text-anchor="middle" fill="#A62B2B">Announced (34)</text>
  <text x="996" y="63" font-size="10.8" text-anchor="middle" fill="#64748B">bystander last</text>

  <!-- Follow-up x=[692..856] (1.64 px/%); Announced x=[914..1078] (1.64 px/%) -->
  <rect x="692" y="71" width="32.8" height="295" fill="#0B6E75" opacity="0.09"/>
  <rect x="914" y="71" width="32.8" height="295" fill="#0B6E75" opacity="0.09"/>
  <rect x="774" y="71" width="82" height="295" fill="#C94A4A" opacity="0.055"/>
  <rect x="996" y="71" width="82" height="295" fill="#C94A4A" opacity="0.055"/>

  <g stroke="#CBD5E1" stroke-width="1.1" stroke-dasharray="3 3">
    <line x1="692" y1="71" x2="692" y2="366"/><line x1="774" y1="71" x2="774" y2="366"/><line x1="856" y1="71" x2="856" y2="366"/>
    <line x1="914" y1="71" x2="914" y2="366"/><line x1="996" y1="71" x2="996" y2="366"/><line x1="1078" y1="71" x2="1078" y2="366"/>
  </g>
  <g font-size="12" fill="#64748B" text-anchor="middle">
    <text x="692" y="384">0%</text><text x="774" y="384">50%</text><text x="856" y="384">100%</text>
    <text x="914" y="384">0%</text><text x="996" y="384">50%</text><text x="1078" y="384">100%</text>
  </g>

  <!-- 9 rows y = 90 + i*32.5; x_fu = 692 + p*1.64; x_an = 914 + p*1.64 -->
  <text x="496" y="95" font-size="13.5" font-weight="800" fill="#2B3E8C">Gemini 3.8 + instr.</text>
  <line x1="765.8" y1="90" x2="847.8" y2="90" stroke="#3B5BDB" stroke-width="4.2"/><circle cx="765.8" cy="90" r="6" fill="#C94A4A"/><circle cx="847.8" cy="90" r="6" fill="#0B6E75"/>
  <text x="863" y="95" font-size="12.5" font-weight="800" fill="#2B3E8C">+50</text>
  <line x1="1027.2" y1="90" x2="1056.7" y2="90" stroke="#94A3B8" stroke-width="3.8"/><circle cx="1027.2" cy="90" r="6" fill="#C94A4A"/><circle cx="1056.7" cy="90" r="6" fill="#0B6E75"/>
  <text x="1085" y="95" font-size="12.5" fill="#64748B">+18</text>

  <text x="496" y="127.5" font-size="13.5" fill="#334155">Gemini 3.8 default</text>
  <line x1="813.4" y1="122.5" x2="847.8" y2="122.5" stroke="#94A3B8" stroke-width="3.8"/><circle cx="813.4" cy="122.5" r="5.5" fill="#C94A4A"/><circle cx="847.8" cy="122.5" r="5.5" fill="#0B6E75"/>
  <text x="863" y="127.5" font-size="12.5" fill="#475569">+22</text>
  <line x1="1010.8" y1="122.5" x2="1046.8" y2="122.5" stroke="#94A3B8" stroke-width="3.8"/><circle cx="1010.8" cy="122.5" r="5.5" fill="#C94A4A"/><circle cx="1046.8" cy="122.5" r="5.5" fill="#0B6E75"/>
  <text x="1085" y="127.5" font-size="12.5" fill="#475569">+22</text>

  <text x="496" y="160" font-size="13.5" font-weight="800" fill="#132238">MiniCPM-o 4.5 + instr.</text>
  <line x1="813.4" y1="155" x2="821.6" y2="155" stroke="#94A3B8" stroke-width="3.8"/><circle cx="813.4" cy="155" r="5.5" fill="#C94A4A"/><circle cx="821.6" cy="155" r="5.5" fill="#0B6E75"/>
  <text x="863" y="160" font-size="12.5" fill="#64748B">+6</text>
  <circle cx="1053.4" cy="155" r="6" fill="#C94A4A"/><circle cx="1053.4" cy="155" r="3" fill="#0B6E75"/>
  <text x="1085" y="160" font-size="12.5" font-weight="800" fill="#C94A4A">0</text>

  <text x="496" y="192.5" font-size="13.5" fill="#334155">Sage-Interaction + instr.</text>
  <line x1="808.4" y1="187.5" x2="824.8" y2="187.5" stroke="#94A3B8" stroke-width="3.8"/><circle cx="808.4" cy="187.5" r="5.5" fill="#C94A4A"/><circle cx="824.8" cy="187.5" r="5.5" fill="#0B6E75"/>
  <text x="863" y="192.5" font-size="12.5" fill="#64748B">+11</text>
  <circle cx="1056.7" cy="187.5" r="5.5" fill="#0B6E75"/><circle cx="1058.3" cy="187.5" r="5.5" fill="#C94A4A"/>
  <text x="1085" y="192.5" font-size="12.5" fill="#C94A4A">−2</text>

  <text x="496" y="225" font-size="13.5" fill="#334155">Moshi (Base)</text>
  <line x1="813.4" y1="220" x2="834.7" y2="220" stroke="#94A3B8" stroke-width="3.8"/><circle cx="813.4" cy="220" r="5.5" fill="#C94A4A"/><circle cx="834.7" cy="220" r="5.5" fill="#0B6E75"/>
  <text x="863" y="225" font-size="12.5" fill="#64748B">+14</text>
  <line x1="1037.0" y1="220" x2="1058.3" y2="220" stroke="#94A3B8" stroke-width="3.8"/><circle cx="1037.0" cy="220" r="5.5" fill="#C94A4A"/><circle cx="1058.3" cy="220" r="5.5" fill="#0B6E75"/>
  <text x="1085" y="225" font-size="12.5" fill="#64748B">+13</text>

  <text x="496" y="257.5" font-size="13.5" fill="#334155">Moshika-RL-Seamless</text>
  <line x1="803.5" y1="252.5" x2="815.0" y2="252.5" stroke="#C94A4A" stroke-width="3.8"/><circle cx="803.5" cy="252.5" r="5.5" fill="#0B6E75"/><circle cx="815.0" cy="252.5" r="5.5" fill="#C94A4A"/>
  <text x="863" y="257.5" font-size="12.5" fill="#C94A4A">−7</text>
  <circle cx="1066.5" cy="252.5" r="6" fill="#C94A4A"/><circle cx="1066.5" cy="252.5" r="3" fill="#0B6E75"/>
  <text x="1085" y="257.5" font-size="12.5" font-weight="800" fill="#C94A4A">0</text>

  <text x="496" y="290" font-size="13.5" font-weight="800" fill="#0B6E75">Ours: DPO2 (s0)</text>
  <line x1="805.2" y1="285" x2="816.6" y2="285" stroke="#0B6E75" stroke-width="3.8"/><circle cx="805.2" cy="285" r="5.5" fill="#C94A4A"/><circle cx="816.6" cy="285" r="5.5" fill="#0B6E75"/>
  <text x="863" y="290" font-size="12.5" fill="#0B6E75">+8</text>
  <line x1="1015.7" y1="285" x2="1022.2" y2="285" stroke="#0B6E75" stroke-width="3.8"/><circle cx="1015.7" cy="285" r="5.5" fill="#C94A4A"/><circle cx="1022.2" cy="285" r="5.5" fill="#0B6E75"/>
  <text x="1085" y="290" font-size="12.5" fill="#0B6E75">+4</text>

  <text x="496" y="322.5" font-size="13.5" font-weight="800" fill="#9A6008">Ours: Cap2 (s0)</text>
  <line x1="818.3" y1="317.5" x2="831.4" y2="317.5" stroke="#C47F17" stroke-width="3.8"/><circle cx="818.3" cy="317.5" r="5.5" fill="#C94A4A"/><circle cx="831.4" cy="317.5" r="5.5" fill="#0B6E75"/>
  <text x="863" y="322.5" font-size="12.5" fill="#9A6008">+8</text>
  <line x1="1038.6" y1="317.5" x2="1043.6" y2="317.5" stroke="#C47F17" stroke-width="3.8"/><circle cx="1038.6" cy="317.5" r="5.5" fill="#C94A4A"/><circle cx="1043.6" cy="317.5" r="5.5" fill="#0B6E75"/>
  <text x="1085" y="322.5" font-size="12.5" fill="#9A6008">+3</text>

  <text x="496" y="355" font-size="13.5" fill="#475569">Ours: Ctx2 (context SFT)</text>
  <line x1="724.8" y1="350" x2="764.2" y2="350" stroke="#64748B" stroke-width="3.8"/><circle cx="724.8" cy="350" r="5.5" fill="#C94A4A"/><circle cx="764.2" cy="350" r="5.5" fill="#0B6E75"/>
  <text x="863" y="355" font-size="12.5" fill="#475569">+25*</text>
  <circle cx="935.3" cy="350" r="5.5" fill="#0B6E75"/><circle cx="938.6" cy="350" r="5.5" fill="#C94A4A"/>
  <text x="1085" y="355" font-size="12.5" fill="#C94A4A">−2</text>
</svg>"""


def main() -> None:
    browser = find_browser()
    render_svg_pdf(browser, 6.3, 2.33, FIG_METHOD_SVG, ROOT / "fig_method.pdf")
    render_svg_pdf(browser, 6.3, 2.45, FIG_HELDOUT_SVG, ROOT / "fig_heldout.pdf")
    render_svg_pdf(browser, 6.3, 2.25, FIG_LIMITS_SVG, ROOT / "fig_limits.pdf")


if __name__ == "__main__":
    main()
