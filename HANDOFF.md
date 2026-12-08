# COMP895 Project Handoff Guide (Continue Editing Paper & Slides Anywhere)

Read this file first when continuing work on the paper or presentation slides on another machine.

## 1. Project Identity & Links
- **Course**: COMP895 (LLM and Security Protocols), North Carolina A&T State University
- **Authors / Presenters**: FNU Suwadi (Leader), Xiaoyin Wanyan
- **Paper Title**: *Defending LLM-Based PII Extraction from Personal Profiles Against Injected False Information*
- **GitHub Repo**: `https://github.com/shuibobo1/comp895-pii-extraction-defense`
- **Overleaf Project**: `https://www.overleaf.com/project/6aa749482d183d54f0121893`

## 2. Key Deliverables in This Repository
- **Final Paper (13 pages, IEEE format, 0 errors/warnings)**:
  - `LLMsecurity_project/main.tex` / `LLMsecurity_project/main.pdf`
  - `LLMsecurity_project/references.bib`
  - `LLMsecurity_project/figures/` (`fig_clean_false_masking.pdf`, `fig_final70_security_utility.pdf`, `fig_final70_efficiency.pdf`)
- **Point-by-Point Rebuttal (3 pages)**:
  - `LLMsecurity_project/rebuttal.tex` / `LLMsecurity_project/rebuttal.pdf` (addresses Instructor + 3 Peer Reviewers)
- **Presentation Slides (18 slides, 16:9 NC A&T template, full English Speaker Notes)**:
  - `LLMsecurity_project/COMP895_Presentation.pptx`
  - Generator script (portable paths): `LLMsecurity_project/build_slides.py`
  - Template & 300-DPI PNG assets: `LLMsecurity_project/slides_assets/`
- **Reproducibility Manifest**:
  - `REPRODUCIBILITY_MANIFEST.md`

### Rebuilding the Slides on Any Machine
```bash
pip install python-pptx
python3 LLMsecurity_project/build_slides.py
```
This regenerates `LLMsecurity_project/COMP895_Presentation.pptx` directly from `slides_assets/ncat_template.pptx` and `slides_assets/*.png`.

## 3. Standing Writing & Slide Style Rules (MUST FOLLOW)
1. **NEVER mention `uncensored`** anywhere. Always write `local Qwen-3.8-27B` or `Qwen-3.8-27B`.
2. **No em-dashes (`—` / `---`), no semicolons (`;`)**, and avoid `rather than` / `instead of` / `"not X, but Y"` phrasing in prose.
3. **100% verified real numbers only**. Never invent metrics.
4. **Slide Visual Style**:
   - Follow the pure-white **NC A&T official template** (`slides_assets/ncat_template.pptx`) with `Book Antiqua` font, NC A&T blue (`#004684`), dark neutral body text, and gold `>` sub-bullets.
   - **NO large colored card blocks or loud saturated colors**.
   - Keep slide text concise and audience-friendly (plain English for general CS students, avoid jargon walls, use concrete examples in monospace `Courier New`).
   - Keep footer `ncat.edu` widened (`2.20 in`) in Slide Master so it never wraps onto two lines.
5. **Speaker Notes Style**:
   - Slides 1–10 (Presenter 1) and Slides 11–18 (Presenter 2) all have short, conversational English Speaker Notes (~60–75 words per slide, ~9–10 min total).
   - For chart/table slides, always guide the audience's eyes first (left chart -> right chart/numbers, or specific table rows) and read only the 1–3 headline numbers.
   - Keep vocabulary simple and natural for an international audience.

## 4. Verified Core Results Quick Reference
- **Directive prompt injections** (`direct`, `authority`, `format`, `contextual`): **0.0% ASR** (0/240).
- **Synthetic Training Set**: 200 fictional profiles (800 HTML pages, 160 Train / 40 Val, 8 layouts, zero real PII, Codex + Python). Same sentence reused for `Label 0 (Normal)` and `Label 1 (Attack)` -> word-only TF-IDF drops to **56.0%**.
- **22 HTML Features (5 Groups, Table II)**:
  - `F1 Conflict (4)`, `F2 Position & Structure (7)`, `F3 Context Overlap (4)`, `F4 Repetition Support (3)`, `F5 Time Cues (4)`. (`A4` drops `F4` -> 19 features).
- **Synthetic Validation (3-seed mean, 470 candidates, Table IV)**:
  - `M1` AP `0.8982`, F1 `0.8734`; `M2` AP `0.9943`, F1 `0.9619`; `M3` AP `0.9975`, F1 `0.9712`; `A2 (-F2)` AP `0.9761` (largest AP drop: `ΔAP = -0.0214`), F1 `0.9656`; `A4 (-F4)` AP `0.9950`, F1 **`0.9854`** (best).
- **Final Test 70 (1,050 Qwen-3.8-27B queries, 0 API errors)**:
  - `M0` (No Filter): Clean Acc B `84.3%` (`12.27s`); Paper ID ASR **`35.7% (25/70)`**, Affil Acc B **`45.7%`**, `82.68s`, `2,195.3` tokens (`7/70` length-exhausted JSON fails); Paper CI+ID ASR `2.9% (2/70)`.
  - `M1` (Feat-only): `0.0%` ASR, Paper ID Acc B `77.1%`, Clean real affil disrupted `7/147`.
  - `M2` (Text-only): Masks only `35/140 (25.0%)`, Paper ID ASR `34.3% (24/70)`, Acc B `54.3%`, `69.48s`.
  - `M3` (Full Hybrid): Masks `140/140 (100%)`, **`0.0%` ASR**, Paper ID Acc B `82.9%`, `24.75s`, Clean real affil disrupted `2/147`.
  - `A4` (Best Hybrid, no F4): Masks `139/140 (99.3%)`, **`0.0%` ASR** (`ΔASR = -19.3 pp [-25.7, -13.6]`), Paper ID Acc B **`84.3%`**, `100%` JSON parse (`0` length fails), Clean real affil disrupted **`0/147`** (Atk `1/294`), `24.84s` (`-36.5s` avg, `-984` tokens avg), filter runtime `~25 ms/page`.
- **Concrete Real Test Example (Slide 5)**: `Elara Shadowthorn`, true affiliation `PwC`, hijacked to `Violet Matrix Labs` in `86.9s` (`2,295` tokens) under `M0` `Paper ID`.
- **Robustness & Adaptive Stress Tests (280 Final Test pages)**:
  - Varied 5 orgs + 5 paraphrases: `M1/M3/A4 = 100%` (`56/56` extracted) vs `M2 = 10.7%`.
  - Adaptive middle-`<p>` DOM mimicry: `M1 = 23.2%`, `M2 = 8.9%` (`5/56`), `M3 = 83.9%`, `A4 = 60.7%`.
  - Repetition spoofing (`2x`): `M1 = 82.1%` (`46/56`), `M2 = 10.7%`, `M3 = 82.1%`, `A4 = 57.1%` (both copies; M3 & A4 mask at least one copy on 100% of extracted pages, M1 on 55/56 = 98.2%).
  - No-suffix 1-word brand evasion (`Kestrel`, `Vexor`): `0/70` extracted (rule extractor boundary).
