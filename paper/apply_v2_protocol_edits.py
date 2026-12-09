#!/usr/bin/env python3
"""Apply the protocol-v2 (FAR-budgeted union) revision to manuscript.docx.

Operates on an unpacked copy (word/document.xml, runs already merged), then the caller
re-zips. Numbers come from results/budget_v2/*.csv so text = tables = figures.
"""
import re, json, copy, subprocess, sys
from pathlib import Path
import pandas as pd
from lxml import etree

UNP = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[1]
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
doc = etree.parse(str(UNP / 'word/document.xml')); body = doc.getroot().find(W + 'body')
ch = list(body)
def ptext(p): return ''.join(x.text or '' for x in p.iter(W + 't'))
def find(prefix, start=0):
    for i in range(start, len(ch)):
        if ch[i].tag == W + 'p' and ptext(ch[i]).startswith(prefix): return ch[i]
    raise KeyError(prefix)
def set_text(p, text, keep_tab_prefix=False):
    """Replace all runs of a paragraph by one run (first run's rPr kept); optional leading 'num<TAB>' kept."""
    runs = p.findall(W + 'r'); rpr = None
    for r in runs:
        if r.find(W + 'rPr') is not None and rpr is None: rpr = copy.deepcopy(r.find(W + 'rPr'))
    prefix = ''
    if keep_tab_prefix:
        old = ptext(p); prefix = old.split('\t')[0] + '\t' if '\t' in old else ''
        # heading text uses a literal tab inside w:t
    for r in runs: p.remove(r)
    r = etree.SubElement(p, W + 'r')
    if rpr is not None: r.append(rpr)
    t = etree.SubElement(r, W + 't'); t.text = prefix + text
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
def set_tab_entry(p, key, text):
    """nomenclature paragraph: <w:r><w:t>KEY</w:t><w:tab/><w:t>text</w:t></w:r>"""
    runs = p.findall(W + 'r'); rpr = runs[0].find(W + 'rPr')
    for r in runs: p.remove(r)
    r = etree.SubElement(p, W + 'r')
    if rpr is not None: r.append(copy.deepcopy(rpr))
    t1 = etree.SubElement(r, W + 't'); t1.text = key; etree.SubElement(r, W + 'tab')
    t2 = etree.SubElement(r, W + 't'); t2.text = text; t2.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
def clone_after(ref, text=None, tab_entry=None):
    new = copy.deepcopy(ref)
    for k in list(new.attrib):
        if k.endswith('paraId') or k.endswith('textId'): del new.attrib[k]
    if tab_entry: set_tab_entry(new, *tab_entry)
    elif text is not None: set_text(new, text)
    ref.addnext(new); return new

# ---------------------------------------------------------------- 1) renumber equations
OLD2NEW = {1:1,2:2,3:3,4:5,5:6,6:7,7:8,8:9,9:10,10:11,11:12,12:13,13:14,14:15,15:17,16:18,17:19,18:20,
           19:21,20:22,21:23,22:24,23:25,24:26}
ref_re = re.compile(r'Eqs?\.\s?\(?\d{1,2}\)?(?:\s*(?:,|and|–|-|to)\s*\(?\d{1,2}\)?)*')
def renum_text(s):
    return ref_re.sub(lambda m: re.sub(r'\d{1,2}', lambda n: str(OLD2NEW[int(n.group())]), m.group()), s)
n_ref = 0; n_lab = 0
for p in body.iter(W + 'p'):
    has_math = p.find('.//' + M + 'oMath') is not None
    for t in p.iter(W + 't'):
        if t.text is None: continue
        if has_math and re.fullmatch(r'\(\d{1,2}\)', t.text.strip()):
            t.text = f"({OLD2NEW[int(t.text.strip()[1:-1])]})"; n_lab += 1
        elif ref_re.search(t.text):
            new = renum_text(t.text); n_ref += (new != t.text); t.text = new
print(f"renumbered {n_lab} equation labels, {n_ref} text runs with references")

# ---------------------------------------------------------------- 2) numbers
R = ['r0p01','r0p05','r0p1','r0p25','r0p5','r1p0']
main = pd.read_csv(ROOT / 'results/budget_v2/main.csv')
def row(df, m, met): return df[df.mdl == m].set_index('rt').reindex(R)[met].to_numpy()
def f3(x): return f"{x:.3f}"
def f2(x): return f"{x:.2f}"
def pct2(x): return f"{100*x:.2f}"

# ---------------------------------------------------------------- 3) prose
P = {}
P['• Differencing operators make foundation-model'] = '• Differencing operators make few-shot foundation-model prognosis data-efficient.'
P['• A union of velocity and acceleration'] = '• A false-alarm-budgeted union of level and velocity views keeps nuisance alarms below 1%.'
P['• 1% of the fault data matches'] = '• With 1% of the fault data the union still beats every baseline trained on all of it.'
P['• Early-warning metrics, not forecast error'] = '• Confirmed-alarm early-warning metrics on twelve held-out runs, not forecast error, judge prognosis.'
P['• Recall–false-alarm range is tunable'] = '• The acceleration view is shown to amplify forecast noise and is excluded by the budget.'
P['Early prognosis of abnormal situations is crucial'] = (
 "Early prognosis of abnormal situations is crucial for operational safety in chemical processes. However, data-driven prognostic models are often restricted by the cold-start problem, where newly commissioned equipment or novel operating conditions leave extremely limited fault data, so conventional deep-learning forecasters overfit and miss the incipient alarm. Time series foundation models (TSFMs) mitigate this scarcity through cross-domain pretraining, yet a single model still degrades as the adaptation data shrink, and the forecasters that remain sensitive tend to raise nuisance alarms in normal operation. This study therefore proposes an operator-augmented ensemble of time series foundation models with a false-alarm-budgeted decision rule for few-shot fault prognosis. The framework exposes the adapted backbone through a pool of differencing operators, level, velocity and acceleration views, which turn the non-stationary target into a near-stationary forecasting problem, and fuses the level and velocity decisions by a union rule whose alarm margins are calibrated on healthy operating data to an explicit nuisance-alarm budget of 1%. The method is validated on the Tennessee Eastman process under a slow incipient disturbance, with confirmed alarms, twelve held-out runs and a strictly nested data-scaling protocol. Using only 1% of the fault-adaptation windows, the budgeted union anticipates 73.8% of the confirmed alarm onsets with a mean lead time of 12.7 min within a 15 min horizon and a false prognosis rate of 0.7%, whereas the strongest competing method, a zero-shot foundation model, reaches 54.7% and 12.2 min, and the strongest supervised baseline reaches 54.9% only with the full data set. At every ratio the union leads every baseline on recall and lead time while holding the false prognosis rate below 1%. It thereby offers a proactive abnormal situation management strategy for process safety in large-scale chemical plants.")
P['To address this limitation, we propose'] = (
 "To address this limitation, we propose an operator-augmented ensemble of time series foundation models with a false-alarm-budgeted decision rule for few-shot fault prognosis. Rather than adapt a single backbone in isolation, the framework few-shot aligns a pretrained TSFM and then exposes it through a pool of differencing operators. The raw operator forecasts the level, the difference operator forecasts the velocity, and the second-difference operator forecasts the acceleration that precedes an alarm. Differencing removes the non-stationary operating level from the forecasting target, leaving a near-stationary residual that the backbone can fit from very few fault windows. This is the property that makes the framework data-efficient. A sensitive forecaster, however, is only useful if it stays quiet in normal operation, so the decision rule is built around an explicit nuisance-alarm budget: each view alarms when its forecast clears the plant alarm limit by a margin calibrated on healthy operating data, and a union rule fuses the level and velocity decisions under a budget allocation chosen on the same healthy data. The acceleration view, whose double integration amplifies forecast noise, is analysed and excluded by the budget. Consequently, the framework is designed not to minimize average prediction error, but to preserve early-warning reliability, at a guaranteed nuisance-alarm rate, precisely where operational data are scarcest.")
P['The contributions of this work are threefold.'] = (
 "The contributions of this work are threefold. First, we identify the non-stationarity of the forecasting target, rather than the capacity of the backbone, as the mechanism that makes few-shot fault prognosis fragile, and we show that differencing operators remove it. Second, we build an operator pool over a single few-shot aligned TSFM and fuse the level and velocity views through a false-alarm-budgeted union rule, whose alarm margins are set by a distribution-free calibration on healthy operating data and whose budget allocation between the views is chosen on the same data; the rule is applied identically to every method compared, so the comparison isolates the operators rather than the decision logic. Third, we evaluate prognosis with early-warning metrics on confirmed alarms, namely prognostic recall, false prognosis rate in normal operation and lead time conditioned on detection, under a 1% false-alarm budget, twelve held-out runs and a strictly nested data-scaling protocol, and report that 1% of the fault data suffices to outperform every baseline trained on all of it. The remainder of the paper is organized as follows. Section 2 formalizes fault prognosis and reviews the attention and foundation-model background. Section 3 presents the operator-augmented ensemble and the budgeted union rule. Section 4 reports the Tennessee Eastman case study, and Section 5 concludes.")
P['with μ_y and σ_y the healthy mean'] = (
 "with μ_y and σ_y the healthy mean and standard deviation of the target. The alarm band is therefore anchored to normal operation and is never informed by the test fault, which keeps the evaluation honest. Following alarm-management practice, a limit violation is only treated as an alarm once it has persisted for k consecutive samples, the on-delay that alarm standards recommend to suppress fleeting and chattering alarms [40]. The confirmed alarm indicator is")
P['where ĝ is the forecast second difference.'] = (
 "where ĝ is the forecast second difference. Second-order differencing removes both the operating level and the linear drift from the forecasting target, leaving a near-stationary, low-amplitude residual. The backbone then fits only the shape of the onset rather than relearning the operating level from scarce fault windows, which is the source of the data efficiency reported in Section 4.4. The restoration of Eq. (14), however, also integrates the forecast error twice: an error ε_j in the j-th predicted second difference contributes (h − j + 1) ε_j to the h-th restored step, so the restored error grows quadratically with the horizon, and the last observed difference d_t, itself a noisy quantity, is extrapolated linearly over the horizon. The acceleration view is therefore the most sensitive member of the pool but also the noisiest in normal operation. It is kept in the pool as an analysed member, and Section 4.6 shows that the budgeted decision of Section 3.3 assigns it no false-alarm budget.")
P['Two architecturally distinct foundation models, Time-MoE and Sundial, are additionally'] = (
 "Two architecturally distinct foundation models, Time-MoE and Sundial, are additionally evaluated as zero-shot references on the target variable. They are not fused into the proposed decision, but they calibrate how much of the framework's performance comes from foundation-model pretraining alone and how much from the operator augmentation, and Section 4.7 reports what the open pool gains when they are admitted. The pool is open by construction, since any forecaster that respects the prediction contract can be added without altering the fusion logic.")
P['The forecasts assembled so far are continuous trajectories'] = (
 "The forecasts assembled so far are continuous trajectories, whereas a prognostic system must emit a discrete early-warning decision. This subsection first maps a single operator's forecast to an alarm decision, together with the lead-time and false-alarm quantities on which the evaluation rests, then calibrates the alarm margin of each operator to an explicit false-alarm budget on healthy operating data, and finally defines the union rule that fuses the level and velocity operators at the decision level under that budget. Placing the rule here, downstream of the operators, keeps the decision logic separate from the forecasting model and makes explicit that the same rule is applied identically to every operator and baseline.")
P["At each decision time t an operator's forecast ŷ is compared"] = (
 "At each decision time t an operator's forecast ŷ^v is compared against the healthy alarm band of Eq. (3). The window issues an anticipated alarm when any step within the prognosis horizon H clears the band by more than a non-negative margin δ_v,")
P['so that a single forecast trajectory yields one binary'] = (
 "so that a single forecast trajectory yields one binary, act-or-wait decision. The margin is the only free parameter of the rule, and it is never negative: the plant limit is never relaxed, it can only be guarded. Writing the exceedance of a window as s_t^v = max_h max(ŷ^v_(t+h) − u, ℓ − ŷ^v_(t+h)), the rule reads A_t^v = 1[s_t^v > δ_v], and the margin is calibrated on n healthy windows 𝒟_c of normal operation, never used for adaptation or testing, by the split-conformal order statistic")
P['Let τ* denote the true onset, the first time'] = (
 "Let τ* denote the true onset, the first confirmed crossing of Eq. (4). An alarm counts as a correct anticipation when it is raised before onset and still points to a crossing at or after it. Aggregating over a fault event, the system detects the event if any window satisfies this condition, and the event lead time is the interval by which the earliest such alarm precedes the confirmed crossing,")
P['Rewarding early, on-target warnings is precisely'] = (
 "Rewarding early, on-target warnings is precisely what a reactive, error-only objective fails to capture, which is why forecasting accuracy alone is an incomplete proxy for prognostic value. Symmetrically, an alarm raised on a window that lies entirely before the first onset of its run, whose last forecast step still falls before τ*, is a nuisance alarm in normal operation. The false prognosis rate (FAR) normalizes these against the number of such pre-onset windows, which makes it the prognostic counterpart of the in-control false-alarm rate of statistical process monitoring,")
P['These per-operator quantities let us combine'] = (
 "These per-operator quantities let us combine the operators where it counts, at the decision. The level and velocity views catch different onset shapes, the velocity view leading on slow ramps that the level view smooths away and the level view recovering onsets whose last observed differences are too small to extrapolate. The union rule tests the upper limit against the larger of the two guarded forecasts and the lower limit against the smaller, and issues an anticipated alarm when either guarded boundary is breached anywhere in the horizon,")
P["which is exactly the logical union of the two operators' alarm flags"] = (
 "which is exactly the logical union of the two operators' alarm flags, A^U = A^raw ∨ A^∇. The union fires whenever either view anticipates a crossing, so it recovers onsets that either view alone would miss, and its false-alarm rate is at most the sum of the two members' rates. The budget β of the union is therefore allocated between the views: on the calibration windows, the pair (β_raw, β_∇) is chosen from a grid of shares such that the union's pre-onset false-alarm rate on 𝒟_c stays within β, and among the admissible pairs the one with the highest calibration recall is retained, ties being broken by the longer calibration lead time and then by the smaller margins. The allocation uses only the healthy windows and the confirmed onsets of the calibration runs, so no test information enters the decision rule, and it degenerates gracefully: a view that cannot earn recall within its share, such as the acceleration view, receives no budget and is silenced by its margin.")
P['Lead time and false alarms trade off against each other'] = (
 "Lead time and false alarms trade off against each other, so neither is meaningful in isolation. We therefore judge prognosis at a controlled operating point, reporting the prognostic recall and lead time attainable while the pre-onset false-alarm rate is held within the fixed budget β by construction. This budgeted view, rather than raw forecasting error, is the criterion at which a prognostic system is deployed, and it is the operating regime the operator-augmented framework is designed to dominate.")
P['The pipeline is disciplined to prevent leakage'] = (
 "The pipeline is disciplined to prevent leakage at every seam. The alarm limits are computed from healthy training data only, the instance-normalization statistics are fit on the training window alone, the alarm margins and the budget allocation are calibrated on a disjoint set of runs that is used neither for adaptation nor for testing, and the ground-truth trajectories supplied by the different operators are asserted identical before fusion, so any measured effect is attributable to the operators and the budgeted union rule, not to a bookkeeping artefact.")
P['The complete pipeline assembles the components'] = (
 "The complete pipeline assembles the components into a single few-shot fault-prognosis procedure. Three views of the target, raw, difference, and second-difference, are prepared over the same multivariate window. The backbone is few-shot aligned by Eq. (8) and run to produce window-aligned forecasts for each view on the calibration and test splits, with the difference views restored to the raw domain by Eqs. (12) and (14). Each view's exceedance is scored on the healthy calibration windows, the margins are calibrated by Eq. (16) for every budget allocation on the grid, and the allocation with the highest calibration recall within the budget is retained. Each operator's forecast is then mapped to a margined alarm decision by Eq. (15), and the level and velocity decisions are fused by the union rule of Eq. (20). The union decision is scored for lead time and false alarms by Eqs. (18) and (19), while forecasting error is evaluated per operator. Algorithm 1 states the procedure end to end.")
P['Algorithm 1. Operator-augmented ensemble'] = "Algorithm 1. Operator-augmented ensemble of TSFMs with a false-alarm-budgeted union for few-shot fault prognosis."
P['Fig. 1. Overview of the operator-augmented ensemble.'] = (
 "Fig. 1. Overview of the operator-augmented ensemble. A pretrained TSFM is few-shot aligned to the target unit and exposed through the raw, difference, and second-difference operators; the level and velocity alarm decisions, each guarded by a margin calibrated on healthy data, are fused by the budgeted union rule into the early-warning decision, while the acceleration view is analysed and excluded by the budget.")
P['Ten independent 2,000-sample runs'] = (
 "Twenty-seven independent 2,000-sample runs of this scenario are simulated and partitioned by role. Runs 1–7 form the adaptation pool of 12,663 windows, Run 8 is the validation split used for early stopping, Runs 11–17 form the calibration split whose healthy windows set the alarm margins of Section 3.3, and the twelve runs 9–10 and 18–27 are held out entirely and carry every metric reported below. The backbone is an 8-layer Timer-XL with model dimension 1,024, feed-forward dimension 2,048 and 8 attention heads, adapted for at most 10 epochs with batch size 32 and learning rate 5×10⁻⁶ under a cosine schedule, with early stopping at patience 3 on the validation split. The five supervised baselines are trained from scratch on the identical splits and window geometry with learning rate 10⁻³ and batch size 128. All runs share the few-shot seed 2021, so ρ = 1% selects the same 126 adaptation windows for every method.")
P['The alarm band (ℓ, u) is fit on the healthy record'] = (
 "The alarm band (ℓ, u) is fit on the healthy record by Eq. (3) and is never informed by the test fault. For XMEAS10 in this operating condition the band is ℓ = 0.1817 and u = 0.2415 in standardized units, and alarms are confirmed with an on-delay of k = 3 samples by Eq. (4). A window is a genuine prognostic opportunity only when the process is still inside the band at the decision time, which is made precise by the clean-window filter of Eq. (22).")
P['At each decision time t, the forecast origin, an operator predicts'] = (
 "At each decision time t, the forecast origin, an operator predicts ŷ_(t+1), …, ŷ_(t+H) with H = 5. A window carries a ground-truth prognostic label when the confirmed alarm of Eq. (4) is active anywhere in the horizon,")
P['and the forecast raises an anticipated alarm ŷ_w'] = (
 "and the forecast raises an anticipated alarm ŷ_w by the margined test of Eq. (15). Counting every in-band-to-out-of-band window as a positive would reward the trivial detection of an already active excursion. To restrict the evaluation to genuine anticipation, we require the measured target to lie strictly inside the band for the C = 10 samples immediately preceding the origin,")
P['The short pre-origin horizon, 10 samples or 30 min'] = (
 "The short pre-origin horizon, 10 samples or 30 min, keeps a window eligible as soon as the process has been inside the band for half an hour, rather than demanding that the full 96-sample look-back be clean, which would discard most leading-edge onsets. On the twelve held-out runs the filter leaves 344 genuine ante-onset windows out of 8,372 clean windows, drawn from the 127 confirmed onsets that a clean window can reach at all, and 6,101 clean windows that lie entirely before the first confirmed onset of their run. The three prognostic metrics are computed over clean windows only. The prognostic recall is")
P['the false prognosis rate (FAR) of Eq.'] = "the false prognosis rate (FAR) of Eq. (19), instantiated on the clean windows that precede the first confirmed onset τ*_r of their run r, is"
P['where t_e(τ*) is the earliest clean-window origin'] = (
 "where t_e(τ*) is the earliest clean-window origin whose forecast raises an anticipated alarm covering τ*, and D = {τ*: such an origin exists} collects the onsets the method anticipates at all. Conditioning on D keeps the lead time a measure of how early a warning arrives; how often one arrives is already reported by the prognostic recall, and folding the missed onsets in as zero lead would confound the two. Because the warning is issued at the forecast origin and the confirmed crossing must fall inside the H-step horizon, the lead time ranges from Δt = 3 min to H·Δt = 15 min. Forecast fidelity is summarized by the horizon-mean squared error in the restored raw domain,")
P['The false-alarm budget β of Section 3.3 is instantiated'] = (
 "The false-alarm budget β of Section 3.3 is instantiated as β = 0.01, one nuisance alarm per hundred healthy decision windows, or about one every five hours at Δt = 3 min, and the margins are calibrated to 0.8β on the 3,301 healthy calibration windows of Runs 11–17 so that the finite-sample variability of the order statistic and of the allocation search does not push the realized rate above the budget. The same calibration is applied to every method, so a method that already satisfies the budget at the plant limit keeps δ = 0, whereas a method that over-alarms is guarded by exactly the margin the budget requires.")
P['To probe the cold-start regime, the backbone is few-shot aligned'] = (
 "To probe the cold-start regime, the backbone is few-shot aligned at six nested subset ratios ρ ∈ {1%, 5%, 10%, 25%, 50%, 100%} of the fault windows by Eq. (9), and evaluated on the twelve held-out test runs. The proposed method is the budgeted union of the level and velocity views. The single-operator views are not competing methods but ablations of that pool, each evaluated under its own calibrated margin, and they are reported alongside it throughout so that the contribution of each component can be read directly; they are analysed as such in Section 4.6. The raw view has a dual role: it is the identity member of the operator pool and, being the same backbone without operator augmentation, the most direct foundation-model baseline, so it is grouped with the baselines in Tables 1–3 and 5 and used as the reference of the ablation in Table 4. The remaining comparison methods form two families. The first is the foundation-model family: the raw Timer-XL view just described, together with two architecturally distinct foundation models used zero-shot, Time-MoE and Sundial. The second is five supervised deep-learning baselines trained from scratch at each ratio: LSTM-GRU and CNN-LSTM, two standard recurrent–convolutional forecasters; TCN-Transformer [39]; DiPCA-LSTM, which couples dynamic-inner PCA [ ] to an LSTM head; and STA-ConvBiLSTM, a spatial–temporal attention model [38]. Every baseline is trained in the difference domain and restored to the raw domain, and every method, proposed or baseline, receives the same margin calibration of Eq. (16) at the same budget, so all methods are scored by the identical alarm criterion and metrics of Eqs. (21)–(26). Fig. 3 shows two representative ante-onset windows that illustrate the complementary behaviour of the level and velocity views.")
P['Fig. 3. Two example ante-onset windows'] = (
 "Fig. 3. Two example ante-onset windows on the held-out test runs, showing the (ℓ, u) band, the ground truth, the level, velocity and union forecasts, and for reference the acceleration view, the two zero-shot foundation models and the five supervised baselines: a slow-ramp onset caught by the velocity view while every baseline misses, and an onset caught by the level view but missed by the velocity view and by every baseline.")
P['Table 1 reports the prognostic recall across'] = (
 "Table 1 reports the prognostic recall across the six subset ratios, and Fig. 4 plots the same curves against ρ. The budgeted union is the most sensitive decision at every ratio, reaching 0.849 at full data and still 0.738 at 1%, and its curve stays flat where the data become scarce: between ρ = 10% and ρ = 1% it loses four recall points, whereas the velocity view loses four and the level view twenty. In stark contrast, the strongest supervised baseline, STA-ConvBiLSTM, needs the full training set to reach 0.549 and collapses to 0.026 at 1%; TCN-Transformer peaks at 0.648 at ρ = 25% and falls back to 0.328 with more data, a symptom of the unstable fit of a from-scratch Transformer on this target. The zero-shot foundation models are flat by construction at 0.547 and 0.544 and outrank every supervised baseline at ρ ≤ 10%, yet the union exceeds them by 19 points already at ρ = 1%.")
P['Table 1. Prognostic recall'] = (
 "Table 1. Prognostic recall (Eq. 23) versus training-subset ratio ρ on the twelve held-out runs. XMEAS10, IDV13, magnitude 25; H = 5, C = 10, confirmed alarms with k = 3, false-alarm budget β = 0.01. Rows are grouped into the proposed budgeted union, the single-operator ablations of the operator pool, and the two families of baselines; the same grouping is used in Tables 2, 3 and 5.")
P['Fig. 4. Prognostic recall versus'] = (
 "Fig. 4. Prognostic recall versus the training-subset ratio ρ (log scale) for the budgeted union, the operator views, the two zero-shot foundation models, and the two strongest supervised baselines, all under the β = 0.01 budget. The union curve stays flat while the baselines collapse at small ρ.")
P['The gap to the supervised baselines is large'] = (
 "The gap to the supervised baselines is large and widens as data shrinks. At 1% data the budgeted union anticipates 73.8% of the confirmed onsets, and the velocity view on its own 59.3%; both exceed the 54.9% that the strongest supervised baseline attains only with the full training set, a hundred-fold data advantage at better sensitivity. The advantage is not bought with false alarms. Table 2 shows that the union holds its false prognosis rate in normal operation between 0.59% and 0.87% at every ratio, inside the β = 1% budget by construction, and so do the single views; the calibrated margins that achieve this are small for the level and velocity views, between zero and 0.009 in standardized units against a band half-width of 0.030, and large for the acceleration view, 0.012 to 0.027, which quantifies its noise amplification. The supervised baselines show near-zero FAR mostly because they rarely alarm at all, the same conservatism that suppresses their recall; two cells of STA-ConvBiLSTM exceed the budget slightly, 1.21% and 1.02%, reflecting the finite-sample uncertainty of a calibration on the healthy windows of seven runs, whereas the union stays below 0.9% at every ratio.")
P['Table 2. False prognosis rate'] = "Table 2. False prognosis rate in normal operation (Eq. 24), in percent, versus ρ. Budget β = 1%, margins calibrated on the healthy windows of the calibration runs."
P['Mean lead time tells the same story'] = (
 "Mean lead time tells the same story in operational units (Table 3, Fig. 5). Averaged over the onsets each method anticipates, the budgeted union warns 12.7 to 13.5 min ahead of a 15 min ceiling and holds that lead down to 1% data. It is the earliest decision at every ratio except ρ = 50%, where the velocity view edges it by 0.2 min while anticipating ten fewer onsets, and it leads the best baseline by 0.2 min at ρ = 1%, where the zero-shot Sundial is the runner-up, and by 1.0 to 1.5 min at ρ ≥ 25%. Because the lead time is conditioned on detection, it must be read together with Table 1: at 1% data the union anticipates 120 of the 127 reachable confirmed onsets and STA-ConvBiLSTM only 8, so the latter's 10.1 min is an average over a handful of events. The lead to the first confirmed onset of each run, the classic prognosis task, is 12.3 min at ρ = 1% and 14.0 min at full data for the union, against 10.5 min for Time-MoE and 9.0 min for STA-ConvBiLSTM at ρ = 1%.")
P['Table 3. Mean lead time'] = (
 "Table 3. Mean lead time (Eq. 25), in minutes, versus ρ, averaged over the confirmed onsets each method anticipates. The metric ranges from Δt = 3 min to H·Δt = 15 min; how many events enter the average is governed by the prognostic recall of Table 1.")
P['Fig. 5. (a) False prognosis rate'] = (
 "Fig. 5. (a) False prognosis rate in normal operation and (b) mean lead time over anticipated onsets versus ρ for the same method set as Fig. 4. The shaded region in (a) marks the β = 1% budget.")
P['Table 4 ablates the operator pool'] = (
 "Table 4 ablates the operator pool, isolating the value each operator adds over the un-augmented Timer-XL backbone, the natural single-backbone reference, under the same budget. The comparison of the two subset ratios is the central message. At full data the velocity view improves the level view by six recall points and the union by seven, because the level view has enough windows to fit the level itself. As data is withdrawn the improvement multiplies, to ten and twenty-four points, because differencing removes the very quantity, the operating level, that the level view can no longer estimate from scarce data. The acceleration view, by contrast, falls below the level view at both ratios once it is held to the budget: the margin it needs to stay quiet in normal operation, 0.027 at ρ = 1% and 0.012 at full data, silences most of its genuine alarms as well, which is the quantitative form of the noise amplification identified in Section 3.2. The budget allocation of Section 3.3 reaches the same conclusion on the calibration runs alone: when the acceleration view is admitted to the pool as a third member, the allocation assigns it a vanishing budget share and the three-member union reproduces the two-member one to within two recall points at every ratio.")
P['Table 4. Ablation of the operator pool'] = (
 "Table 4. Ablation of the operator pool: improvement over the un-augmented Timer-XL-raw backbone at ρ = 1% and ρ = 100% under the β = 1% budget. Recall and MSE gains are given as percentages relative to the raw view; the lead-time gain is given in absolute minutes, because the metric is bounded between Δt = 3 min and H·Δt = 15 min and ratios on it are compressed. FAR in percent; δ is the calibrated margin in standardized units (for the union, the margins of the raw and ∇ members).")
P['The degradation of each method as data falls'] = (
 "The degradation of each method as data falls from 100% to 1% quantifies the same effect. The level view loses 36% of its recall and 0.9 min of its lead time, and its forecasting error inflates 3.6-fold, whereas the velocity view loses 29% of its recall while holding error growth to 1.9-fold, and the union loses 13% of its recall and 0.9 min of lead. The operators convert a data-hungry backbone into a data-efficient one, and the budgeted union keeps that efficiency at a fixed nuisance-alarm rate, the property required for cold-start deployment.")
P['Because the union decision and the individual members'] = (
 "Because the margins are calibrated to an explicit budget, the framework offers a tunable operating point rather than a single decision, and Fig. 6 places the budgeted union on the recall–FAR plane at three budgets together with the single views, the baselines and the un-budgeted decision at the plant limit itself. Tightening the budget to β = 0.5% keeps the realized rate at 0.30–0.57% and costs four to ten recall points, 0.669 at ρ = 1% and 0.750 at full data; relaxing it to 2% buys 0.791 and 0.924 at a realized 1.1–1.3%. The decision at the plant limit, δ = 0, is more sensitive still, 0.860 to 0.930, but its nuisance-alarm rate of 1.2–2.2% is what the budget exists to prevent, and the un-budgeted acceleration view alone alarms on 6.6–15% of the healthy windows. The protocol choices behave in the same way: a common margin shared by both views instead of the allocated pair costs two to twelve recall points; the on-delay k moves every method together, the union leading the best competing method by 13 to 26 recall points at k = 1, by 13 to 27 at k = 2 and by 5 to 23 at k = 5; and lengthening the clean window to C = 15 or 20 samples lowers all recalls by two to nine points without changing the ranking. Finally, the pool is open by construction. Admitting the two zero-shot foundation models as additional members, with the same budget allocation extended to four shares, raises the union to 0.782 at ρ = 1% and 0.890 at full data at a realized rate of 0.57–0.84%, a further two to seven points, because the zero-shot members alarm on a few onsets that the aligned backbone misses while needing no margin at all. We retain the two-member union as the proposed decision because it isolates the contribution of the operator pool, but the open pool is the natural deployment when several foundation models are available.")
P['Fig. 6. Recall against false prognosis rate'] = (
 "Fig. 6. Recall against false prognosis rate in normal operation, one marker per ρ (marker size grows with ρ), for the budgeted union at β = 0.5%, 1% and 2%, for the union at the plant limit without a budget, and for the single views and the strongest baselines at β = 1%. The β = 1% budget line is drawn.")
P['Table 5 reports the horizon-mean squared error'] = (
 "Table 5 reports the horizon-mean squared error in the restored raw domain (Fig. 7). The velocity view attains the lowest error at every ratio and barely degrades under data withdrawal. The supervised baselines split into two failure modes. STA-ConvBiLSTM approaches the operators only at ρ ≥ 25%, and it and TCN-Transformer then explode by three- to seven-fold as data shrinks, TCN-Transformer never matching any operator view at any ratio, while CNN-LSTM, DiPCA-LSTM and LSTM-GRU sit at a constant error regardless of ρ, a collapse to a near-constant predictor that also explains their vanishing recall. The union error is above that of the velocity view, as expected for a decision envelope rather than a point forecast, and is not a fidelity penalty of the method.")
P['Fig. 7. Horizon-mean squared error'] = (
 "Fig. 7. Horizon-mean squared error ×10³ versus ρ (log scale) for the same method set as Fig. 4. The collapsed baselines form a flat band near 0.48, well above the low, gently falling operator curves.")
P['Across prognostic recall, false prognosis rate, lead time'] = (
 "Across prognostic recall, false prognosis rate, lead time and forecasting error, the operator-augmented framework with a budgeted union holds its prognostic performance down to 1% of the fault data, where every supervised baseline has collapsed, and at every ratio it leads every baseline on recall and lead time while keeping its nuisance-alarm rate below 1% by construction. The differencing operators supply the inductive bias, stationarity of the forecasting target, that makes this data efficiency possible; the healthy-data calibration of the margins supplies the false-alarm guarantee; and the budgeted union converts the complementary level and velocity views into the highest-recall, earliest-warning decision obtainable from the pool, while silencing the noise-amplifying acceleration view. The framework therefore delivers a practical cold-start early-warning capability with an explicit, tunable false-alarm budget.")
P['This work presents an operator-augmented ensemble'] = (
 "This work presents an operator-augmented ensemble of time series foundation models with a false-alarm-budgeted decision rule for few-shot fault prognosis in chemical processes. A pretrained foundation model is lightly aligned to the target fault and then exposed through a pool of differencing operators, a level view, a velocity view and an acceleration view. Differencing transforms the non-stationary target into a near-stationary forecasting problem, so the backbone must fit only the shape of an incipient onset rather than relearn the operating level from scarce fault data. Each view alarms when its forecast clears the plant alarm limit by a margin calibrated on healthy operating data to an explicit nuisance-alarm budget, and a union rule fuses the level and velocity decisions under a budget allocation chosen on the same healthy data; the acceleration view, whose double integration amplifies forecast noise, is excluded by that allocation. On the Tennessee Eastman process under a slow incipient disturbance, evaluated on confirmed alarms over twelve held-out runs, the framework holds its prognostic recall and lead time down to 1% of the fault data, where every supervised baseline collapses, and keeps its false prognosis rate in normal operation below 1% at every ratio. With 1% of the adaptation windows the budgeted union anticipates 73.8% of the confirmed onsets at a mean lead time of 12.7 min and a false prognosis rate of 0.7%, against 54.7% for the best zero-shot foundation model and 54.9% for the best supervised baseline trained on a hundred times more data. The full quantitative comparison is reported in Section 4.")
P['The study is confined to a single target variable'] = (
 "The study is confined to a single target variable and a single slow-drift disturbance, the union rule is evaluated at one prognosis horizon, and every curve is obtained from one fixed few-shot seed, so run-to-run variability at the smallest ratios is not quantified. The results are conditioned on the clean-window length C = 10 and on the on-delay k = 3 of the confirmed alarm; Section 4.7 shows that the ranking is unchanged for C = 15 and 20 and for k ∈ {1, 2, 5}, although every recall moves with these choices. The false-alarm guarantee of the calibrated margin assumes that the healthy windows of the calibration runs are exchangeable with those of the deployment, so a drift in normal operation would call for recalibration on fresh healthy data, which the cold-start premise makes abundant. Future work will extend the operator pool to multivariate and faster-developing faults, learn the budget allocation jointly with the backbone, and validate the framework on live industrial cold-start deployments. By preserving early-warning reliability at a guaranteed nuisance-alarm rate precisely where operational data are scarcest, the operator-augmented ensemble offers a practical route toward proactive abnormal situation management in large-scale chemical plants.")
for k, v in P.items():
    set_text(find(k), v)
print(f"replaced {len(P)} paragraphs")
# substring edits
p = find('Two properties make this problem distinctive'); s = ptext(p)
assert 'for scaling and for setting the limits in Eq. (3)' in s
set_text(p, s.replace('for scaling and for setting the limits in Eq. (3)', 'for scaling, for setting the limits in Eq. (3) and for calibrating the alarm margins of Section 3.3'))
# headings (tab-separated number)
for old, title, new in [('3.3', 'Prognosis decision rule and union fusion', 'Prognosis decision rule and budgeted union fusion'),
                        ('4.7', 'Recall–FAR operating range', 'Budget sensitivity and the open pool')]:
    h = find(old + title); set_tab_entry(h, old, new)   # heading = <w:t>num</w:t><w:tab/><w:t>title</w:t>
# nomenclature
NOM = {'FAR': 'false prognosis rate in normal operation, Eqs. (19) and (24)', 'C': 'clean-window length preceding the forecast origin, Eq. (22)',
       'β': 'false-alarm budget, set to 0.01', 'τ*': 'true onset, first confirmed crossing of the alarm band, Eq. (4)',
       'Aᵁ': 'union alarm flag, Aᵁ = A^raw ∨ A^∇, Eq. (20)', 'D': 'set of onsets a method anticipates, Eq. (25)'}
nom_paras = {}
for i in range(15, 45):
    if ch[i].tag == W + 'p' and ch[i].find(W + 'r/' + W + 'tab') is not None:
        key = ch[i].find(W + 'r/' + W + 't').text; nom_paras[key] = ch[i]
for k, v in NOM.items(): set_tab_entry(nom_paras[k], k, v)
last = nom_paras['D']
for key, txt in [('k', 'on-delay of the confirmed alarm, in samples, Eq. (4)'), ('s_t^v', 'exceedance of the forecast of view v over the alarm band, Section 3.3'),
                 ('δ_v', 'alarm margin of view v, calibrated by Eq. (16)'), ('β_v', 'false-alarm budget share allocated to view v'),
                 ('𝒟_c', 'healthy calibration windows used to set the alarm margins')]:
    last = clone_after(last, tab_entry=(key, txt))
print("nomenclature updated")

# ---------------------------------------------------------------- 4) equations via pandoc
LATEX = {
 'eq4':  r"a_{t} = \mathbf{1}\left[\, y_{t-j} \notin [\ell, u]\ \ \text{for all}\ j = 0, \ldots, k-1 \,\right]",
 'eq15': r"A_{t}^{v} = \mathbf{1}\left[\, \exists\, h \in \{1,\ldots,H\} : \hat{y}_{t+h}^{v} < \ell - \delta_{v} \ \vee\ \hat{y}_{t+h}^{v} > u + \delta_{v} \,\right]",
 'eq16': r"\delta_{v} = \max\left(0,\ s_{(q_{v})}^{v}\right),\qquad q_{v} = \left\lceil (n+1)(1-\beta_{v}) \right\rceil",
 'eq20': r"A_{t}^{U} = \mathbf{1}\left\{ \exists\, h \in \{1,\ldots,H\} : \hat{y}_{t+h}^{\,raw} > u + \delta_{raw} \ \vee\ \hat{y}_{t+h}^{\,\nabla} > u + \delta_{\nabla} \ \vee\ \hat{y}_{t+h}^{\,raw} < \ell - \delta_{raw} \ \vee\ \hat{y}_{t+h}^{\,\nabla} < \ell - \delta_{\nabla} \right\}",
 'eq21': r"y_{w} = \mathbf{1}\left\{ \exists\, h \in \{1,\ldots,H\} : a_{t+h} = 1 \right\}",
 'eq24': r"FAR = \frac{\left|\{\, w : clean_{w}=1,\ (t_{w}+H)\,\Delta t < \tau_{r}^{*},\ \hat{y}_{w}=1 \,\}\right|}{\left|\{\, w : clean_{w}=1,\ (t_{w}+H)\,\Delta t < \tau_{r}^{*} \,\}\right|}",
}
tmp = Path('/tmp/claude-1010/-home-aicode-sherwin/163356d5-87f8-483a-82ee-7b7f20a361c0/scratchpad'); md = tmp / 'eqs.md'
md.write_text('\n\n'.join(f"$${v}$$" for v in LATEX.values()) + '\n')
subprocess.run(['pandoc', str(md), '-o', str(tmp / 'eqs.docx')], check=True)
import zipfile
exml = zipfile.ZipFile(tmp / 'eqs.docx').read('word/document.xml')
eroot = etree.fromstring(exml); omaths = eroot.findall('.//' + M + 'oMath')
assert len(omaths) == len(LATEX), (len(omaths), len(LATEX))
OM = dict(zip(LATEX.keys(), omaths))
def eq_para_label(p): return [t for t in p.iter(W + 't') if re.fullmatch(r'\(\d{1,2}\)', (t.text or '').strip())]
def eq_para_by_label(n):
    for p in body.iter(W + 'p'):
        if p.find('.//' + M + 'oMath') is not None and any(t.text.strip() == f'({n})' for t in eq_para_label(p)): return p
    raise KeyError(n)
def replace_omath(p, om):
    old = p.find('.//' + M + 'oMath'); old.getparent().replace(old, copy.deepcopy(om))
for n, key in [(15, 'eq15'), (20, 'eq20'), (21, 'eq21'), (24, 'eq24')]: replace_omath(eq_para_by_label(n), OM[key])
def new_eq_para_after(ref, key, label):
    tpl = eq_para_by_label(3); new = copy.deepcopy(tpl)
    for k in list(new.attrib):
        if k.endswith('paraId') or k.endswith('textId'): del new.attrib[k]
    replace_omath(new, OM[key]); eq_para_label(new)[0].text = f'({label})'
    ref.addnext(new); return new
e4 = new_eq_para_after(find('with μ_y and σ_y the healthy mean'), 'eq4', 4)
clone_after(e4 if False else e4, text=None)  # placeholder removed below
# explanatory paragraph after Eq. (4): clone a body paragraph style
body_tpl = find('Two properties make this problem distinctive')
p4 = copy.deepcopy(body_tpl)
for k in list(p4.attrib):
    if k.endswith('paraId') or k.endswith('textId'): del p4.attrib[k]
set_text(p4, "and the true onset τ* is the first sample at which a_t = 1. With Δt = 3 min and k = 3 the on-delay is 9 min, short against the slow drift studied here, yet long enough that an isolated noise excursion of one or two samples, which no forecaster can anticipate, is not counted as an onset. Prognosis then asks whether the forecast trajectory will leave the band ahead of the confirmed crossing: an anticipated alarm is meaningful only when it is issued before the onset and still points to that onset, its value grows with the lead time it provides, and it must not be bought with nuisance alarms in normal operation. Because the deployed decision operates on the fused forecast produced by the proposed model, we defer its precise formalization, together with the lead-time and false-alarm definitions, to the prognosis decision rule of Section 3.3.")
# remove the accidental clone created above (the 'clone_after(e4...)' call) and insert p4
acc = e4.getnext(); e4.getparent().remove(acc); e4.addnext(p4)
e16 = new_eq_para_after(find('so that a single forecast trajectory yields one binary'), 'eq16', 16)
p16 = copy.deepcopy(body_tpl)
for k in list(p16.attrib):
    if k.endswith('paraId') or k.endswith('textId'): del p16.attrib[k]
set_text(p16, "where s^v_(q) is the q-th smallest exceedance on 𝒟_c and β_v is the false-alarm budget granted to the view. For healthy windows exchangeable with the calibration set, the probability of a false alarm is then at most β_v, a distribution-free guarantee that holds for any forecaster [41]. The earliest horizon step that breaches the guarded band fixes the predicted crossing time,")
e16.addnext(p16)
print("equations updated")

# ---------------------------------------------------------------- 5) tables
def set_cell(tc, text):
    p = tc.find(W + 'p'); runs = p.findall(W + 'r'); rpr = None
    for r in runs:
        if r.find(W + 'rPr') is not None: rpr = copy.deepcopy(r.find(W + 'rPr')); break
    for r in runs: p.remove(r)
    r = etree.SubElement(p, W + 'r')
    if rpr is not None: r.append(rpr)
    t = etree.SubElement(r, W + 't'); t.text = text; t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
tables = body.findall(W + 'tbl')
ROWMAP = {'Union (∇, ∇²)': ('union', 'Union (raw ∨ ∇)'), 'Timer-XL-∇': ('diff', None), 'Timer-XL-∇²': ('diff2', None),
          'Timer-XL-raw': ('raw', None), 'Time-MoE (zero-shot)': ('Time-MoE', None), 'Sundial (zero-shot)': ('Sundial', None),
          'STA-ConvBiLSTM': ('STAConvBiLSTM', None), 'TCN-Transformer': ('TCNTransformer', None), 'DiPCA-LSTM': ('DiPCALSTM', None),
          'CNN-LSTM': ('CNNLSTM', None), 'LSTM-GRU': ('LSTMGRU', None)}
for tbl, met, fmt in [(tables[0], 'recall', f3), (tables[1], 'FAR', pct2), (tables[2], 'lead_min', f2), (tables[4], 'MSE_H_x1e3', f3)]:
    for tr in tbl.findall(W + 'tr'):
        tcs = tr.findall(W + 'tc'); lab = ptext(tcs[0])
        if lab in ROWMAP:
            key, newlab = ROWMAP[lab]; vals = row(main, key, met)
            if newlab: set_cell(tcs[0], newlab)
            for tc, v in zip(tcs[1:], vals): set_cell(tc, fmt(v))
# Table 4 (ablation) + extra delta column
t4 = tables[3]; rows4 = t4.findall(W + 'tr')
grid = t4.find(W + 'tblGrid')
if grid is not None: grid.append(copy.deepcopy(grid.findall(W + 'gridCol')[-1]))
for tr in rows4: tr.append(copy.deepcopy(tr.findall(W + 'tc')[-1]))
set_cell(rows4[0].findall(W + 'tc')[-1], 'δ'); set_cell(rows4[0].findall(W + 'tc')[5], 'FAR (%)')
deltas = {(m, rt): json.loads(main[(main.mdl == m) & (main.rt == rt)].deltas.iloc[0]) for m in ['raw', 'diff', 'diff2', 'union'] for rt in ['r0p01', 'r1p0']}
def dfmt(ds): return ' / '.join(f"{d:.4f}" for d in ds)
r_i = 1
for rt in ['r0p01', 'r1p0']:
    base = {met: float(main[(main.mdl == 'raw') & (main.rt == rt)][met].iloc[0]) for met in ['recall', 'lead_min', 'MSE_H_x1e3', 'FAR']}
    for m in ['raw', 'diff', 'diff2', 'union']:
        v = {met: float(main[(main.mdl == m) & (main.rt == rt)][met].iloc[0]) for met in base}
        tcs = rows4[r_i].findall(W + 'tc')
        if m == 'raw':
            cells = [f3(v['recall']), f2(v['lead_min']), f3(v['MSE_H_x1e3']), pct2(v['FAR']), dfmt(deltas[(m, rt)])]
        else:
            cells = [f"{f3(v['recall'])} ({100*(v['recall']/base['recall']-1):+.0f}%)",
                     f"{f2(v['lead_min'])} ({v['lead_min']-base['lead_min']:+.2f} min)",
                     f"{f3(v['MSE_H_x1e3'])} ({100*(v['MSE_H_x1e3']/base['MSE_H_x1e3']-1):+.0f}%)", pct2(v['FAR']), dfmt(deltas[(m, rt)])]
        for tc, c in zip(tcs[2:], cells): set_cell(tc, c)
        r_i += 1
print("tables updated")
# table 5 caption eq number
p = find('Table 5. Horizon-mean squared error'); set_text(p, ptext(p).replace('(Eq. 26)', '(Eq. 26)'))

# ---------------------------------------------------------------- 6) reference [41]
ref40 = find('[40]EEMUA'); clone_after(ref40, tab_entry=('[41]', "V. Vovk, A. Gammerman, G. Shafer, Algorithmic Learning in a Random World, Springer, New York, 2005. https://doi.org/10.1007/b106715."))

# ---------------------------------------------------------------- 7) algorithm image (media/image1.png, rId8)
import shutil
from PIL import Image
src = ROOT / 'paper/algorithm1.png'; shutil.copy(src, UNP / 'word/media/image1.png')
w_px, h_px = Image.open(src).size
for d in body.iter('{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}extent'):
    if d.getparent().find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip') is not None and \
       d.getparent().find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip').get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed') == 'rId8':
        cx = int(d.get('cx')); d.set('cy', str(int(cx * h_px / w_px)))
        for ext in d.getparent().iter('{http://schemas.openxmlformats.org/drawingml/2006/main}ext'):
            if ext.getparent().tag.endswith('}xfrm'):
                ext.set('cx', str(cx)); ext.set('cy', str(int(cx * h_px / w_px)))
        print("algorithm image extent updated")
# cloned paragraphs may carry bookmarks: drop duplicate bookmark ids
seen = set()
for tag in ('bookmarkStart', 'bookmarkEnd'):
    pass
for bs in list(body.iter(W + 'bookmarkStart')):
    bid = bs.get(W + 'id')
    if bid in seen: bs.getparent().remove(bs)
    else: seen.add(bid)
seen = set()
for be in list(body.iter(W + 'bookmarkEnd')):
    bid = be.get(W + 'id')
    if bid in seen: be.getparent().remove(be)
    else: seen.add(bid)
doc.write(str(UNP / 'word/document.xml'), xml_declaration=True, encoding='UTF-8', standalone=True)
print("document.xml written")
