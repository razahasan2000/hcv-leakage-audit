"""Render Figure 1 (evaluation-pipeline architecture) for the HCV manuscript.

Two-column comparison: published leaky order (A) vs corrected 50-seed protocol (B),
plus the factor-attribution strip and paired result cards. All numbers come from
results/leakage_decomposition (50 seeds, UCI HCV, 615 rows).
Output: figures/fig1_evaluation_architecture.png (requires: pip install playwright
&& playwright install chromium).
"""
import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
HTML_PATH = OUT_DIR / "fig1_architecture.html"
PNG_PATH = OUT_DIR / "fig1_evaluation_architecture.png"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  :root {
    --text: #1F2937; --text-sub: #6B7280; --text-muted: #9CA3AF;
    --border: #E5E7EB; --neutral-border: #CBD5E1;
    --red: #EF4444; --red-text: #B91C1C; --red-bg: #FEF2F2;
    --green: #10B981; --green-text: #065F46; --green-bg: #D1FAE5;
    --amber-bg: #FFF7ED; --amber-border: #F59E0B; --amber-text: #92400E;
    --card-bg: #F8FAFC;
  }
  body {
    font-family: 'Liberation Sans', Arial, 'DejaVu Sans', sans-serif;
    background: #FFFFFF; color: var(--text);
    -webkit-font-smoothing: antialiased;
  }
  #root { width: fit-content; margin: 0 auto; padding: 40px 42px; background: #FFFFFF; }

  .panels { display: flex; gap: 40px; align-items: stretch; }
  .panel { width: 690px; border-radius: 12px; padding: 0 0 16px; }
  .panel-a { background: var(--card-bg); border: 1.5px solid #E2E8F0; }
  .panel-b { background: #F0FDF4; border: 1.5px solid #A7F3D0; }

  .panel-head { padding: 12px 18px; border-radius: 10px 10px 0 0; }
  .panel-a .panel-head { background: #F0F4F8; border-bottom: 1.5px solid #E2E8F0;
                         border-left: 4px solid #64748B; }
  .panel-b .panel-head { background: var(--green-bg); border-bottom: 1.5px solid #A7F3D0;
                         border-left: 4px solid var(--green); }
  .panel-title { font-size: 17px; font-weight: 700; letter-spacing: 0.1px; }
  .panel-a .panel-title { color: #334155; }
  .panel-b .panel-title { color: var(--green-text); }
  .panel-sub { font-size: 12px; color: var(--text-sub); margin-top: 3px; }

  .steps { display: flex; flex-direction: column; gap: 7px; padding: 12px 14px 4px; }
  .step {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    background: #FFFFFF; border: 1px solid var(--neutral-border);
    border-radius: 7px; padding: 8px 12px; min-height: 42px;
  }
  .step-main { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .step-num {
    flex: 0 0 auto; width: 22px; height: 22px; line-height: 22px; text-align: center;
    border-radius: 50%; font-size: 12px; font-weight: 600;
    background: #E2E8F0; color: #475569;
  }
  .panel-b .step-num { background: var(--green-bg); color: var(--green-text); }
  .step-txt { min-width: 0; }
  .step-title { font-size: 14.5px; font-weight: 600; line-height: 1.3; }
  .step-desc { font-size: 11.5px; color: var(--text-sub); margin-top: 2px; line-height: 1.35; }

  .chip {
    flex: 0 0 auto; font-size: 11px; font-weight: 600; line-height: 1.25;
    padding: 3px 8px; border-radius: 999px; white-space: nowrap;
    background: var(--red-bg); border: 1.5px solid var(--red); color: var(--red-text);
  }
  .chip-green { background: #FFFFFF; border: 1.5px solid var(--green); color: var(--green-text); }
  .step-critical { border: 2px solid var(--red); }

  .extension {
    margin: 7px 14px 0; background: #FFFFFF; border: 1.5px dashed var(--green);
    border-radius: 7px; padding: 8px 12px;
    display: flex; align-items: center; gap: 10px;
  }
  .ext-tag {
    flex: 0 0 auto; font-size: 10.5px; font-weight: 700; letter-spacing: 0.4px;
    padding: 3px 8px; border-radius: 4px;
    background: var(--green-bg); color: var(--green-text);
  }
  .ext-txt { font-size: 12px; color: #374151; line-height: 1.4; }
  .ext-txt b { color: var(--green-text); }

  .strip {
    margin-top: 24px; background: #F1F5F9; border-radius: 10px;
    padding: 12px 18px 14px;
  }
  .strip-label { font-size: 12.5px; font-weight: 700; color: #334155; margin-bottom: 9px; }
  .strip-chips { display: flex; gap: 12px; }
  .factor {
    flex: 1 1 0; background: #FFFFFF; border: 1px solid var(--neutral-border);
    border-radius: 7px; padding: 7px 10px;
  }
  .factor .f-name { font-size: 12px; font-weight: 600; color: #374151; line-height: 1.3; }
  .factor .f-val { font-size: 12.5px; color: var(--text-sub); margin-top: 3px; }
  .factor-hot { border: 2px solid var(--red); background: var(--red-bg); }
  .factor-hot .f-name { color: var(--red-text); }
  .factor-hot .f-val { color: var(--red-text); font-weight: 700; }

  .results { display: flex; gap: 40px; margin-top: 20px; }
  .result { flex: 1 1 0; background: #FFFFFF; border-radius: 10px; padding: 12px 16px 13px;
            border: 1px solid var(--border); }
  .result-a { border-top: 3px solid var(--red); }
  .result-b { border-top: 3px solid var(--green); }
  .result-delta {
    flex: 0 0 300px; background: var(--amber-bg); border: 1.5px solid var(--amber-border);
    display: flex; flex-direction: column; justify-content: center; text-align: center;
  }
  .r-head { display: flex; align-items: center; gap: 8px; }
  .badge {
    width: 22px; height: 22px; line-height: 22px; text-align: center; border-radius: 6px;
    font-size: 12.5px; font-weight: 700; color: #FFFFFF;
  }
  .badge-a { background: var(--red); }
  .badge-b { background: var(--green); }
  .r-label { font-size: 12px; font-weight: 600; color: var(--text-sub); }
  .r-metric { font-size: 16px; font-weight: 700; margin-top: 7px; color: var(--text); }
  .r-sub { font-size: 11.5px; color: var(--text-sub); margin-top: 3px; }
  .d-big { font-size: 21px; font-weight: 700; color: var(--amber-text); }
  .d-sub { font-size: 11.5px; color: #78716C; margin-top: 5px; line-height: 1.4; }
</style>
</head>
<body>
<div id="root">
  <div class="panels">

    <div class="panel panel-a">
      <div class="panel-head">
        <div class="panel-title">A &#183; Published order &#8212; Das et al. (2025)</div>
        <div class="panel-sub">every pre-processing step is fitted on all 615 rows before the split</div>
      </div>
      <div class="steps">
        <div class="step"><div class="step-main"><div class="step-num">1</div>
          <div class="step-txt"><div class="step-title">UCI HCV cohort</div>
          <div class="step-desc">all 615 rows &#183; 9 analytes + Age, Sex</div></div></div></div>
        <div class="step"><div class="step-main"><div class="step-num">2</div>
          <div class="step-txt"><div class="step-title">Mean imputation</div>
          <div class="step-desc">31 missing values filled before any split</div></div></div>
          <div class="chip">fit on all rows</div></div>
        <div class="step"><div class="step-main"><div class="step-num">3</div>
          <div class="step-txt"><div class="step-title">Winsorising (5th&#8211;95th pct)</div>
          <div class="step-desc">limits computed from the whole cohort</div></div></div>
          <div class="chip">fit on all rows</div></div>
        <div class="step step-critical"><div class="step-main"><div class="step-num">4</div>
          <div class="step-txt"><div class="step-title">SMOTE oversampling (k = 4)</div>
          <div class="step-desc">synthetic rows derived from train+test donors</div></div></div>
          <div class="chip">before the split</div></div>
        <div class="step"><div class="step-main"><div class="step-num">5</div>
          <div class="step-txt"><div class="step-title">Standard scaling</div>
          <div class="step-desc">mean and sd from the whole cohort</div></div></div>
          <div class="chip">fit on all rows</div></div>
        <div class="step"><div class="step-main"><div class="step-num">6</div>
          <div class="step-txt"><div class="step-title">Stratified 70/15/15 split</div>
          <div class="step-desc">&#8776;80 suspect-donor rows (real + synthetic) land in test</div></div></div></div>
        <div class="step"><div class="step-main"><div class="step-num">7</div>
          <div class="step-txt"><div class="step-title">Fit LR &#183; DT &#183; RF &#183; SVM &#8594; predict test</div>
          <div class="step-desc">single split of unknown seed</div></div></div></div>
      </div>
    </div>

    <div class="panel panel-b">
      <div class="panel-head">
        <div class="panel-title">B &#183; Corrected protocol &#8212; this study</div>
        <div class="panel-sub">split first &#183; 50 seeds &#183; transforms fitted on the training rows only</div>
      </div>
      <div class="steps">
        <div class="step"><div class="step-main"><div class="step-num">1</div>
          <div class="step-txt"><div class="step-title">UCI HCV cohort</div>
          <div class="step-desc">same 615 rows, same class ratios</div></div></div></div>
        <div class="step"><div class="step-main"><div class="step-num">2</div>
          <div class="step-txt"><div class="step-title">Stratified 70/15/15 split</div>
          <div class="step-desc">one split per seed, reused by every pipeline arm</div></div></div>
          <div class="chip chip-green">seeds 0&#8211;49</div></div>
        <div class="step"><div class="step-main"><div class="step-num">3</div>
          <div class="step-txt"><div class="step-title">Mean imputation</div></div></div>
          <div class="chip chip-green">train means only</div></div>
        <div class="step"><div class="step-main"><div class="step-num">4</div>
          <div class="step-txt"><div class="step-title">Winsorising (5th&#8211;95th pct)</div></div></div>
          <div class="chip chip-green">train quantiles only</div></div>
        <div class="step"><div class="step-main"><div class="step-num">5</div>
          <div class="step-txt"><div class="step-title">SMOTE oversampling (k = 4)</div></div></div>
          <div class="chip chip-green">train rows only</div></div>
        <div class="step"><div class="step-main"><div class="step-num">6</div>
          <div class="step-txt"><div class="step-title">Standard scaling</div></div></div>
          <div class="chip chip-green">train statistics only</div></div>
        <div class="step"><div class="step-main"><div class="step-num">7</div>
          <div class="step-txt"><div class="step-title">Fit on train &#8594; predict untouched test</div>
          <div class="step-desc">frozen transforms applied to the test half</div></div></div></div>
      </div>
      <div class="extension">
        <div class="ext-tag">EXTENSION</div>
        <div class="ext-txt"><b>Split-conformal prediction sets (APS):</b> archived out-of-fold
        probabilities &#8594; per-patient sets; coverage 0.95 / 0.90 / 0.80 held at
        &#945; = 0.05 / 0.10 / 0.20</div>
      </div>
    </div>
  </div>

  <div class="strip">
    <div class="strip-label">Why? Four-factor ablation, 50 paired seeds — each factor leaked alone AND removed
      from the published order (&#916; = median macro F1 over the four real classes)</div>
    <div class="strip-chips">
      <div class="factor"><div class="f-name">Mean imputer on all rows</div>
        <div class="f-val">&#916; 0.000 &#183; p &#8805; 0.30</div></div>
      <div class="factor"><div class="f-name">Winsor limits on all rows</div>
        <div class="f-val">&#916; 0.000 &#183; p &#8805; 0.08</div></div>
      <div class="factor"><div class="f-name">Scaler on all rows</div>
        <div class="f-val">&#916; 0.000 &#183; p &#8805; 0.61</div></div>
      <div class="factor factor-hot"><div class="f-name">SMOTE before the split (isolated)</div>
        <div class="f-val">&#916; +0.08 to +0.35 &#183; p &#8804; 4.0e-7</div></div>
    </div>
  </div>

  <div class="results">
    <div class="result result-a">
      <div class="r-head"><div class="badge badge-a">A</div>
        <div class="r-label">Reported in the published order</div></div>
      <div class="r-metric">Macro F1 0.89&#8211;0.99 &#183; accuracy 91&#8211;99%</div>
      <div class="r-sub">median over 50 seeds, four real classes</div>
    </div>
    <div class="result result-delta">
      <div class="d-big">+0.28 to +0.44</div>
      <div class="d-sub">total macro F1 of pure evaluation bias<br>+0.08 to +0.35 with SMOTE isolated alone<br>
        50 paired seeds &#183; mild leaks all n.s.</div>
    </div>
    <div class="result result-b">
      <div class="r-head"><div class="badge badge-b">B</div>
        <div class="r-label">Honest estimate, corrected order</div></div>
      <div class="r-metric">Macro F1 0.52&#8211;0.61 &#183; accuracy 88&#8211;92%</div>
      <div class="r-sub">median over 50 seeds, four real classes</div>
    </div>
  </div>
</div>
</body>
</html>
"""


async def render():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(HTML)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1600, "height": 1200},
                                      device_scale_factor=2)
        await page.goto(f"file://{HTML_PATH}", wait_until="networkidle")
        await page.wait_for_timeout(400)
        el = page.locator("#root")
        bbox = await el.bounding_box()
        await page.set_viewport_size({"width": int(bbox["width"]) + 60,
                                      "height": int(bbox["height"]) + 60})
        await page.wait_for_timeout(200)
        await el.screenshot(path=PNG_PATH)
        await browser.close()
    print(f"saved {PNG_PATH} ({os.path.getsize(PNG_PATH) / 1024:.0f} KB), "
          f"css bbox {bbox['width']:.0f}x{bbox['height']:.0f}")


if __name__ == "__main__":
    asyncio.run(render())
