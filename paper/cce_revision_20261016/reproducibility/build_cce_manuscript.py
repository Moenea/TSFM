"""Build the TEP-only CCE revision from audited numerical artifacts."""
from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree
from latex2mathml.converter import convert

MATH_XSL=etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
FORMULAS={
1:r'X_t=[x_{t-L+1},\ldots,x_t],\quad \hat y_{t+1:t+P}=F_\theta(X_t)',
2:r'b_t=\mathbf{1}\{y_t<\ell\ \mathrm{or}\ y_t>u\},\quad a_t=\prod_{j=0}^{k-1}b_{t-j}',
3:r'c_t=\prod_{j=0}^{C-1}(1-b_{t-j}),\quad z_t=\max_{1\le h\le H}a_{t+h}',
4:r'\mathcal S_\rho=\{w_{\pi(1)},\ldots,w_{\pi(\lfloor\rho N\rfloor)}\},\quad \mathcal S_{\rho_1}\subseteq\mathcal S_{\rho_2}\quad(\rho_1<\rho_2)',
5:r'\theta_v^*=\arg\min_\theta\frac{1}{|\mathcal S_\rho|P}\sum_{w\in\mathcal S_\rho}\sum_{h=1}^{P}(F_\theta(X_w^v)_h-y_{w,h}^v)^2',
6:r'\hat y_{t+h}^{\mathrm{diff}}=y_t+\sum_{j=1}^{h}\hat d_{t+j},\quad h=1,\ldots,H',
7:r'\hat y_{t+h}^{\mathrm{diff2}}=y_t+h d_t+\sum_{j=1}^{h}(h-j+1)\hat g_{t+j}',
8:r's_t^v=\max_{1\le h\le H}\max(\hat y_{t+h}^v-u,\ell-\hat y_{t+h}^v),\quad A_t^v=\mathbf1\{s_t^v>\delta_v\}',
9:r'q(b)=\lceil(n+1)(1-b)\rceil,\quad\delta_v(b)=\max(0,s_{(q(b))}^v),\quad b>0',
10:r'A_t^{\mathrm U}=A_t^{\mathrm{raw}}\lor A_t^{\mathrm{diff}}',
11:r'R_{\mathrm{window}}=\frac{\sum_{t\in\mathcal P}A_t}{|\mathcal P|}',
12:r'\mathrm{FAR}_{\mathrm{pre}}=\frac{\sum_{t\in\mathcal N_{\mathrm{pre}}}A_t}{|\mathcal N_{\mathrm{pre}}|},\quad\mathrm{FAR}_{\mathrm{all}}=\frac{\sum_{t\in\mathcal N_{\mathrm{all}}}A_t}{|\mathcal N_{\mathrm{all}}|}',
13:r'\mathrm{LT}_e=(e-\min\mathcal T_e)\Delta t,\quad\mathrm{LT}_{\mathrm{mean}}=\frac{1}{|\mathcal D|}\sum_{e\in\mathcal D}\mathrm{LT}_e'
}

OUT=Path('cce_submission');OUT.mkdir(exist_ok=True)
A=json.loads(Path('source/audit_results.json').read_text())
D=pd.read_csv('source/results/budget_v2/main.csv')
R=['r0p01','r0p05','r0p1','r0p25','r0p5','r1p0']; PCT=['1%','5%','10%','25%','50%','100%']
TITLE='Operator augmented time series foundation models for data efficient fault prognosis in chemical processes'
LABEL={'union':'Union (raw OR diff)','raw':'Timer-XL raw','diff':'Timer-XL diff','diff2':'Timer-XL diff2',
 'Time-MoE':'Time-MoE (zero-shot)','Sundial':'Sundial (zero-shot)','STAConvBiLSTM':'STA-ConvBiLSTM',
 'TCNTransformer':'TCN-Transformer','DiPCALSTM':'DiPCA-LSTM variant','CNNLSTM':'CNN-LSTM','LSTMGRU':'LSTM-GRU',
 'Persistence':'Persistence','LocalLinear10':'Local linear (10 samples)'}
ORDER=list(LABEL)[:11]
def rec(method,ratio):return next(x for x in A['results'] if x['method']==method and x['ratio']==ratio)
def val(method,ratio,key):return float(D[(D.mdl==method)&(D.rt==ratio)].iloc[0][key])
def fmt(x,n=2):return '—' if x is None or not np.isfinite(x) else f'{x:.{n}f}'
def doc_new():
 d=Document();s=d.sections[0];s.page_width=Inches(8.27);s.page_height=Inches(11.69)
 s.top_margin=Inches(.8);s.bottom_margin=Inches(.8);s.left_margin=Inches(.8);s.right_margin=Inches(.8)
 normal=d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(11)
 normal.paragraph_format.line_spacing=1.15;normal.paragraph_format.space_after=Pt(7)
 for name,size in [('Title',18),('Heading 1',13),('Heading 2',11.5),('Heading 3',11)]:
  st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
  st.paragraph_format.space_before=Pt(12);st.paragraph_format.space_after=Pt(6)
  st.paragraph_format.keep_with_next=True
 for name in ['Caption']:
  st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(9.5);st.font.color.rgb=RGBColor(0,0,0)
 foot=s.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
 f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');foot._p.append(f)
 d.core_properties.title=TITLE;d.core_properties.author='Zhiyuan Xie; Borui Yang; Jinsong Zhao'
 return d
def p(d,text):return d.add_paragraph(text)
def h(d,text,level=1):return d.add_heading(text,level)
def eq(d,text,num):
 para=d.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
 para.paragraph_format.space_before=Pt(5);para.paragraph_format.space_after=Pt(8)
 mathnode=MATH_XSL(etree.fromstring(convert(FORMULAS[num]).encode())).getroot();para._p.append(mathnode)
 para.add_run(f'    ({num})')
def table(d,caption,headers,rows,widths=None):
 cap=d.add_paragraph(caption,'Caption');cap.paragraph_format.keep_with_next=True
 t=d.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 widths=widths or [6.6/len(headers)]*len(headers)
 for i,w in enumerate(widths): t.columns[i].width=Inches(w)
 for c,txt in zip(t.rows[0].cells,headers):c.text=str(txt)
 for row in rows:
  cells=t.add_row().cells
  for c,txt in zip(cells,row):c.text=str(txt)
 for j,row in enumerate(t.rows):
  trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
  if j==0:
   rpt=OxmlElement('w:tblHeader');trpr.append(rpt)
  for i,cell in enumerate(row.cells):
   cell.width=Inches(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   cp=cell._tc.get_or_add_tcPr();border=OxmlElement('w:tcBorders')
   for edge in ['top','left','bottom','right']:
    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');border.append(e)
   cp.append(border)
   sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E7EDF4' if j==0 else ('F6F7F8' if j%2==0 else 'FFFFFF'));cp.append(sh)
   mar=OxmlElement('w:tcMar')
   for edge in ['top','bottom','left','right']:
    e=OxmlElement('w:'+edge);e.set(qn('w:w'),'65');e.set(qn('w:type'),'dxa');mar.append(e)
   cp.append(mar)
   for para in cell.paragraphs:
    para.paragraph_format.keep_with_next=(j < len(t.rows)-1)
    para.paragraph_format.space_after=Pt(2);para.paragraph_format.space_before=Pt(2);para.paragraph_format.line_spacing=1.0
    para.alignment=WD_ALIGN_PARAGRAPH.LEFT if i==0 else WD_ALIGN_PARAGRAPH.CENTER
    for rr in para.runs:rr.font.size=Pt(8.5);rr.bold=(j==0)
 d.add_paragraph().paragraph_format.space_after=Pt(1)
 return t
def fig(d,name,caption,width=6.6):
 q=d.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.keep_with_next=True
 q.add_run().add_picture(str(OUT/'figures'/f'{name}.png'),width=Inches(width))
 c=d.add_paragraph(caption,'Caption');c.paragraph_format.keep_with_next=False
def metrics_table(d,caption,key,factor=1,n=3):
 rows=[[LABEL[m]]+[fmt(val(m,r,key)*factor,n) for r in R] for m in ORDER]
 table(d,caption,['Method']+PCT,rows,[1.8]+[.8]*6)

abstract=('Forecasting an impending alarm from limited process data requires both sensitivity to developing deviations and control of nuisance warnings. '
'This study combines separately adapted level and first-difference views of a pretrained time series foundation model through an empirically calibrated union decision. '
'A second-difference view is evaluated as an ablation. The method is assessed on the Tennessee Eastman process for purge-rate prognosis under a slow reaction-kinetics disturbance. '
'Training subsets contain 1–100% of the available training windows, with fixed validation and calibration runs and twelve held-out test runs. '
'Using 1% of the training windows, the union attains 73.8% window-level recall, compared with 49.4% for the level view and 59.3% for the difference view. '
'The mean lead time among anticipated confirmed onsets is 12.7 min within a 15 min horizon. '
'The false prognosis rate is 0.72% on clean windows preceding the first confirmed alarm, but 3.20% across all clean negative windows, demonstrating that the operating-period definition materially affects nuisance-alarm assessment. '
'At full training size, union recall reaches 84.9%. Run-level bootstrap analysis supports the observed recall improvement at 1% training size, conditional on the fitted models and calibration. '
'The results support combining complementary representations for data-efficient prognosis in the studied scenario; they do not establish a deployment-wide false-alarm guarantee or generalization across fault types.')
assert len(abstract.split())<=250
d=doc_new();d.add_heading(TITLE,0)
p(d,'Zhiyuan Xie¹˒², Borui Yang¹˒², Jinsong Zhao¹˒²˒³*')
p(d,'¹ Department of Chemical Engineering, Tsinghua University, Beijing 100084, China\n² State Key Laboratory of Chemical Engineering and Low-carbon Technology, Beijing 100084, China\n³ School of Education, Tsinghua University, Beijing 100084, China')
p(d,'* Corresponding author: jinsongzhao@tsinghua.edu.cn')
h(d,'Abstract');p(d,abstract)
p(d,'Keywords: Abnormal situation prognosis; Time series foundation models; Limited training data; Alarm calibration; Tennessee Eastman process; Process monitoring')

h(d,'1 Introduction')
p(d,'Abnormal situation management in chemical plants requires decisions before a developing deviation compromises operation. Fault detection and diagnosis identify departures and their possible causes, whereas prognosis seeks an earlier indication from the predicted evolution of a process variable. These functions are complementary: a forecast can support operator assessment before an alarm limit is reached, but it does not replace existing alarm or protection systems (Eljack and Kazi, 2016; Shu et al., 2016). For a prognostic model, a small average forecasting error is therefore not sufficient. The forecast must identify impending limit violations while the measured process is still within its operating band, and it must avoid an excessive number of warnings on normal trajectories.')
p(d,'Recent process-prognosis studies have used multivariable Transformers, dynamic-inner principal component representations and trend-sensitive sequence models to predict key alarm variables (Bai and Zhao, 2023; Bai et al., 2023; Bai et al., 2024). These approaches motivate the use of temporal and cross-variable information, but acquiring representative training histories remains difficult during commissioning or after an operating change. A useful assessment must distinguish limited optimization data from the broader information available for preprocessing, validation and threshold selection. Here, data efficiency is defined by the number of training windows supplied to supervised adaptation. The validation and calibration records remain fixed, and preprocessing uses the complete training records. Thus the experiment tests limited-window adaptation rather than a setting in which only the selected windows are available in any form.')
p(d,'Pretrained time series models offer a source of reusable temporal representations. Timer-XL extends causal next-token forecasting to multivariate and covariate-informed contexts (Liu et al., 2025a). Time-MoE uses a sparse mixture of experts, while Sundial provides a generative forecasting formulation (Shi et al., 2025; Liu et al., 2025b). Their success in general forecasting motivates their use in process prognosis, but does not establish that the representation best suited to average prediction is also the most useful near a process alarm limit. In particular, a level forecast and an increment forecast can respond differently to the same incipient trajectory.')
p(d,'This work investigates an operator-augmented prognostic system based on separately adapted views of one pretrained backbone. The level view predicts the original variables. The first-difference view predicts increments that are cumulatively restored from the last observation. A second-difference view tests whether removing local linear variation provides additional benefit or instead amplifies restoration error. The level and first-difference alarm flags are combined by an OR rule, with their margins selected on disjoint calibration runs under an empirical pre-onset false-alarm constraint. Differencing, pretraining and union fusion are established components; the contribution is their explicit combination and evaluation for limited-window process prognosis, including the distinction between early-warning recall and forecasting error.')
p(d,'The study makes three specific contributions. First, it compares representations at identical nested training-window budgets and reports the incremental value of a decision-level union. Second, it makes the calibration objective, clean-window filter and false-alarm populations explicit, allowing the resulting sensitivity–nuisance trade-off to be inspected. Third, it provides a reproducible Tennessee Eastman case study with twelve held-out runs, operator ablations, calibration sensitivities, simple forecasting references and run-level uncertainty estimates. The scope is deliberately limited to one target and one slow-developing disturbance; the evidence is not presented as a general solution to industrial cold starts.')

h(d,'2 Prognostic task and data budget')
h(d,'2.1 Forecasts and confirmed alarms',2)
p(d,'Let xₜ ∈ ℝᴹ denote the measured process vector at sampling time t, with target channel yₜ. The input comprises L observations through t. Each forecaster produces P future values, of which the first H are used for the prognostic decision, with H ≤ P. The distinction matters here because the pretrained model and the saved adaptation experiments use P = 96, whereas the alarm horizon is H = 5.')
eq(d,'Xₜ = [xₜ₋ₗ₊₁, …, xₜ],    ŷₜ₊₁:ₜ₊ₚ = Fθ(Xₜ).',1)
p(d,'A fixed lower limit ℓ and upper limit u define a raw excursion. A confirmed alarm requires k successive samples outside the band. This implementation counts consecutive out-of-band samples, whether above or below the band; it is an experimental confirmation rule, not a complete plant alarm-management specification.')
eq(d,'bₜ = 1{yₜ < ℓ or yₜ > u},    aₜ = ∏ⱼ₌₀ᵏ⁻¹ bₜ₋ⱼ.',2)
p(d,'An onset is a rising edge of aₜ within a run, and τᵣ is the first confirmed onset in run r. The confirmation state is reset at a run boundary. At the decision time t, an eligible window requires C immediately preceding observations, including yₜ, to be inside the band. Its positive label means that at least one confirmed-alarm sample occurs in the following H steps.')
eq(d,'cₜ = ∏ⱼ₌₀ᶜ⁻¹ (1 − bₜ₋ⱼ),    zₜ = max₁≤ₕ≤ₕ aₜ₊ₕ.',3)
p(d,'In Eq. (3), the maximization is over h = 1, …, H. The clean-window filter prevents credit for simply extrapolating an excursion that is already visible at the decision time. It does not require all L historical observations to be normal. The positive label is a window-level label: several overlapping windows may refer to the same confirmed event.')
h(d,'2.2 Meaning of one percent training data',2)
p(d,'All valid windows in Runs 1–7 form the training pool 𝒟train. A fixed permutation π with seed 2021 defines nested subsets. For a fraction ρ, only the first floor(ρN) permuted window indices are used in supervised fitting, where N is the full training-window count.')
eq(d,'𝒮ρ = {wπ(1), …, wπ(⌊ρN⌋)},    𝒮ρ₁ ⊆ 𝒮ρ₂ for ρ₁ < ρ₂.',4)
p(d,'Consequently, “1% training data” means 1% of eligible training windows, not 1% of fault events, independent trajectories, elapsed operating time or all information used by the pipeline. The pool includes pre-disturbance and disturbed portions of the training records; windows are not restricted to labeled fault regions. Because windows overlap, their count overstates the number of independent observations. Subsets are matched by window index across the adapted views and supervised implementations.')
p(d,'The feature standardizer is fitted to the complete training files for each representation, before window subsampling. It therefore uses training-record information beyond 𝒮ρ, including disturbed portions. Validation and calibration sizes are held fixed across ρ. This convention isolates the amount of data used for parameter updates and is reported explicitly so that the experiment is not mistaken for a strict total-data-budget comparison.')

h(d,'3 Operator augmented prognosis')
h(d,'3.1 Independent adaptation of the representation views',2)
p(d,'Figure 1 shows the computation and separation of data roles. Each view starts from the same Timer-XL initialization but has its own adapted parameters. The method does not adapt one model once and apply three interchangeable transforms at inference. The objective is mean squared error in the domain of the view, over its supervised output patch.')
eq(d,'θᵥ* = arg minθ (1 / |𝒮ρ|P) Σw∈𝒮ρ Σₕ₌₁ᴾ (Fθ(Xwᵥ)ₕ − yw,ₕᵥ)².',5)
p(d,'The backbone uses an input patch of 96 samples and an output patch of 96 samples, eight Transformer layers, model dimension 1024, feed-forward dimension 2048 and eight attention heads. Covariates are supplied together with the target, which occupies the final channel. Training-window instance normalization is enabled in addition to the training-record standardization. Only observed values in the input window determine the instance statistics. The saved experiments use a learning rate of 5 × 10⁻⁶, cosine decay, batch size 32 and a maximum of ten epochs, with model selection on Run 8. A small learning rate limits update magnitude but is not, by itself, evidence that catastrophic forgetting has been eliminated.')
fig(d,'fig1_framework','Fig. 1. Computation and data roles. Raw and first-difference models are adapted separately and combined at the alarm-decision level. Second differences are a diagnostic ablation. Calibration includes both normal windows for the false-alarm constraint and positive windows for selecting the operating point.')
h(d,'3.2 Level and difference operators',2)
p(d,'The raw view forecasts the original multivariate series. The first-difference view uses dₜ = yₜ − yₜ₋₁ for the target and the corresponding transformation of the covariates. After inverse standardization, predicted increments are accumulated from the last observed target value:')
eq(d,'ŷₜ₊ₕdiff = yₜ + Σⱼ₌₁ʰ d̂ₜ₊ⱼ,    h = 1, …, H.',6)
p(d,'This representation separates prediction of short-term change from estimation of the absolute operating level. It can be advantageous when a limited training subset does not represent all levels encountered at test time. Differencing may reduce level variation, but does not in general make a process stationary. Its benefit is assessed empirically here rather than inferred from a stationarity theorem.')
p(d,'For the second-difference ablation, gₜ = yₜ − 2yₜ₋₁ + yₜ₋₂. Restoration uses both the last observed level and the last increment:')
eq(d,'ŷₜ₊ₕdiff2 = yₜ + h dₜ + Σⱼ₌₁ʰ (h − j + 1) ĝₜ₊ⱼ.',7)
p(d,'The weight h − j + 1 also multiplies each increment-prediction error. A persistent bias in second-difference prediction can therefore accumulate quadratically with horizon, while independent zero-mean errors have a different variance accumulation law. The initial observed increment is extrapolated over the entire horizon and can transmit measurement noise. These properties motivate testing the second-difference view, not assuming that a higher difference order must improve early warning.')
h(d,'3.3 Exceedance scores and empirical calibration',2)
p(d,'For a view v, the score is the largest predicted exceedance of either alarm limit within the first H forecast steps. A window alarms if that score exceeds its selected margin δᵥ. Forecasts, limits and margins are expressed in the same source-data scale after inverse transformation.')
eq(d,'sₜᵥ = max₁≤ₕ≤ₕ max(ŷₜ₊ₕᵥ − u, ℓ − ŷₜ₊ₕᵥ),    Aₜᵥ = 1{sₜᵥ > δᵥ}.',8)
p(d,'The maximization in Eq. (8) is over h = 1, …, H. Normal calibration windows are clean windows whose entire forecast horizon precedes the first confirmed onset in their run. Given n such scores and a candidate tail level b > 0, the margin is the nonnegative order statistic at rank q = ceil((n + 1)(1 − b)); if q > n, the margin is infinite. A zero-tail candidate is implemented as the largest calibration score plus a small positive numerical offset.')
eq(d,'q(b) = ⌈(n + 1)(1 − b)⌉,    δᵥ(b) = max(0, sᵥ₍q(b)₎),    b > 0.',9)
p(d,'For an individual model, the tail level is 0.8β, where β = 0.01 is the nominal pre-onset budget. For a two-view union, each candidate tail level is taken from eleven equally spaced values between 0 and β. The Cartesian product produces 121 candidate pairs. Pairs whose empirical union false-alarm rate on the normal calibration windows exceeds 0.8β are rejected. Among the remaining pairs, calibration window recall is maximized; ties favor longer event lead and then the smaller sum of margins. This search uses positive windows and onsets from the calibration runs as well as their normal windows. The selected two-view margins in the reported main experiment are all nonnegative.')
p(d,'The budget is an empirical constraint on the calibration population. The candidate tail levels are not constrained to sum to β, and the same calibration runs are used for margin construction and selection. Although the order statistic is motivated by split-conformal calibration (Vovk et al., 2005), the adaptive selection step and dependence among overlapping windows mean that the usual fixed-score exchangeability argument does not establish a deployment-wide guarantee for this pipeline. Distribution shift further limits such an interpretation (Barber et al., 2023). The factor 0.8 supplies an empirical safety allowance, not a proof that test FAR is bounded by β.')
h(d,'3.4 Union decision and implementation',2)
eq(d,'AₜU = Aₜraw ∨ Aₜdiff.',10)
p(d,'The union alarms when either view exceeds its own guarded limit. It is a binary decision, not an averaged trajectory or a uniquely defined point forecast. Its purpose is to retain complementary warnings. The second-difference model is evaluated separately and in a three-member sensitivity analysis; excluding it from the main two-member design is an empirical design choice, not a mathematically necessary outcome of the budget.')
table(d,'Algorithm 1. Adaptation, calibration and held-out evaluation.',['Step','Operation'],[
 ['1','Fix training, validation, calibration and test runs; fix alarm limits, L, P, H, C and k.'],
 ['2','Fit representation-specific standardizers to complete training records; generate matched nested training-window indices.'],
 ['3','Initialize each view separately from the pretrained checkpoint; adapt on the selected windows and select its checkpoint on Run 8.'],
 ['4','Predict the calibration runs; inverse-transform and restore differences using observed anchors only.'],
 ['5','Construct candidate margins and select the union operating point using calibration recall subject to empirical pre-onset FAR ≤ 0.8β.'],
 ['6','Freeze checkpoints and margins; infer the held-out runs and form raw OR diff decisions.'],
 ['7','Report window recall, both FAR populations, event-conditioned lead time and individual-model forecast error.']],[.5,6.1])
p(d,'No test outcomes enter the margin search. Forecast arrays from all views share the same window geometry and restored target values. The stored-model comparison uses one adaptation subset seed; uncertainty from drawing a different adaptation subset is therefore not represented by this experiment.')

h(d,'4 Experimental design')
h(d,'4.1 Tennessee Eastman case and data partitions',2)
p(d,'The Tennessee Eastman process is a benchmark for process systems and monitoring research (Downs and Vogel, 1993). The present case uses the revised simulator formulation described by Bathelt et al. (2015), with IDV13, a slow variation in reaction kinetics, at magnitude 25 in the simulation configuration. The target is XMEAS10, the purge-rate measurement. Four covariates are retained: XMEAS15 (stripper level), XMEAS17 (stripper underflow), XMV06 (purge valve) and XMV11 (condenser-coolant valve). Figure 2 illustrates a held-out trajectory. This is a controlled simulation case, not a plant deployment validation.')
p(d,'Each of the 27 runs contains 2000 samples at a three-minute interval. The 96-sample input covers 288 min. The full output patch also contains 96 samples, but prognosis and reported forecast MSE use only its first five samples, corresponding to 15 min. A unit sliding stride yields 1809 windows per run because the full 96-step output patch must be available. The final 91 origins that would be available for a five-step-only task are consequently omitted in every method. No window crosses a run boundary.')
table(d,'Table 1. Fixed data roles and training-window budgets.',['Role','Runs or ratios','Windows'],[
 ['Adaptation pool','Runs 1–7','12,663'],['Checkpoint selection','Run 8','1,809'],
 ['Margin calibration','Runs 11–17','12,663'],['Held-out evaluation','Runs 9–10 and 18–27','21,708'],
 ['Adaptation fractions','1%, 5%, 10%, 25%, 50%, 100%','126, 633, 1,266, 3,165, 6,331, 12,663']],[1.45,2.2,2.95])
p(d,'The fixed target limits are ℓ = 0.181729 and u = 0.241471 in the supplied target-data scale. They are applied after inverse transformation and should not be interpreted as z scores of the fitted feature standardizer. The experiment uses the existing limit configuration throughout; changing the operational limits would define a different prognosis task. The confirmation length is k = 3 samples and the clean-history requirement is C = 10 samples. Three-sample confirmation corresponds to a nominal nine-minute on-delay; with sampled data, the third excursion is observed two sampling intervals after the first. The reported lead is to this confirmed onset, not necessarily to the initial raw limit crossing.')
fig(d,'fig2_trajectory','Fig. 2. XMEAS10 in held-out Run 10 with the fixed lower and upper limits and the first confirmed onset. Excursions and recoveries after the first onset explain why a pre-onset FAR and a FAR over all clean negative windows describe different operating populations.')
h(d,'4.2 Compared methods and forecast contracts',2)
p(d,'The directly controlled comparison is among raw, first-difference and second-difference Timer-XL models and the raw/diff union. Each adapted view uses the same multivariable input selection, training-window subset and initialization family. Time-MoE and Sundial are frozen zero-shot references supplied with the target history only. Their lack of adaptation and their univariate inputs distinguish them from the adapted multivariate models; the comparison does not isolate architecture alone.')
p(d,'Five supervised implementations are retained from the original experiments: CNN-LSTM, LSTM-GRU, TCN-Transformer, STA-ConvBiLSTM and a DiPCA-LSTM variant. The latter three are motivated by Dong et al. (2025), Zhou et al. (2024) and Bai et al. (2023), respectively. They are task-adapted implementations, not claims of exact reproduction of the source papers. In particular, the DiPCA-LSTM variant estimates a lag-one projection from the first training batch and freezes it. All five use the difference-domain data, the same train/validation/test runs and window geometry, learning rate 10⁻³ and batch size 128. Architecture settings are provided in Supplementary Table S1. Their results characterize these saved implementations and settings, not the best achievable performance of their model families.')
p(d,'Two additional references require no supervised fitting. Persistence repeats the last observed value. A local linear reference estimates a least-squares slope from the last ten observations and extrapolates that slope from the latest observed level. The ten-sample span is fixed rather than optimized on the test data. Both receive the same individual-model margin calibration and are evaluated at exactly the same test origins. They help determine whether a pretrained representation adds value beyond retaining the present level or extrapolating a recent trend.')
h(d,'4.3 Window recall and false prognosis rates',2)
p(d,'Let 𝒲 be the evaluated origins, 𝒫 = {t ∈ 𝒲: cₜ = 1, zₜ = 1} the positive clean windows, and 𝒩all = {t ∈ 𝒲: cₜ = 1, zₜ = 0} the clean negative windows. The pre-onset subset is 𝒩pre = {t ∈ 𝒲: cₜ = 1, t + H < τᵣ(t)}. If a run has no confirmed onset, its eligible clean windows are pre-onset negatives. The primary recall is computed over windows:')
eq(d,'Rwindow = Σₜ∈𝒫 Aₜ / |𝒫|.',11)
eq(d,'FARpre = Σₜ∈𝒩pre Aₜ / |𝒩pre|,    FARall = Σₜ∈𝒩all Aₜ / |𝒩all|.',12)
p(d,'FARpre is the quantity targeted in calibration and measures warnings before the first confirmed onset. FARall additionally includes clean negative windows following earlier alarms or recoveries. These later intervals can remain affected by the disturbance even if the recent observations are inside the band. Neither rate is an alarm count per hour: adjacent positive decisions can form a single warning episode, and no alarm-episode suppression logic is simulated.')
p(d,'The held-out data contain 8372 clean windows, including 344 positives, 8028 clean negatives and 6101 pre-onset negatives. There are 327 confirmed onsets in the complete test records, but only 127 lie within the forecast horizon of at least one eligible clean window. These counts distinguish the denominators used for window recall, event detection and false prognosis.')
h(d,'4.4 Lead time and uncertainty',2)
p(d,'For onset e, let 𝒯e = {t: cₜ = 1, Aₜ = 1, 1 ≤ e − t ≤ H}. An event is anticipated when 𝒯e is nonempty. Its lead is measured from the earliest such decision origin; this definition does not additionally require a predicted crossing time to match the observed onset. The mean is conditional on events actually anticipated:')
eq(d,'LTe = (e − min 𝒯e)Δt,    LTmean = (1 / |𝒟|) Σe∈𝒟 LTe.',13)
p(d,'Here 𝒟 is the set of anticipated confirmed onsets. The lead is bounded between 3 and 15 min. Methods can average over different event sets, so lead must be read alongside recall and event counts. Individual-model forecast fidelity is the mean squared error over all evaluated windows and the first H steps, in the restored source-data scale. No primary point-forecast MSE is assigned to the binary union decision.')
p(d,'Uncertainty is assessed by resampling the twelve held-out runs with replacement 5000 times using seed 20261016. Each draw retains every window in the selected runs, and metrics are recomputed from summed numerator and denominator counts. Paired recall differences use the same resampled runs for both methods. The 2.5th and 97.5th percentiles form descriptive 95% intervals. Models, selected margins and the adaptation seed remain fixed. Thus the intervals reflect variation across the available test runs, not training randomness, calibration uncertainty or generalization to other process conditions.')

h(d,'5 Results and discussion')
h(d,'5.1 Recall under reduced training-window budgets',2)
p(d,'Table 2 reports window recall, and Fig. 4 shows the corresponding learning curves. At 1% of the training windows, the union reaches 73.84%, compared with 49.42% for raw Timer-XL and 59.30% for the first-difference view. These are increases of 24.42 and 14.53 percentage points, respectively. At full training size, union recall is 84.88%. Thus reducing the optimization set by a factor of 100 reduces union recall by 11.05 percentage points in this case. The result concerns selected training windows while retaining full-record preprocessing and fixed calibration data.')
metrics_table(d,'Table 2. Window recall (%) on the twelve held-out runs. All adapted methods use the indicated fraction of training windows. Zero-shot rows are constant because their forecasts do not depend on that fraction.','recall',100,2)
p(d,'Time-MoE and Sundial give 54.65% and 54.36% recall, respectively. The best supervised implementation at full training size, STA-ConvBiLSTM, gives 54.94%. The 1% union exceeds these reference values. However, the strongest supervised result across all its tested fractions is TCN-Transformer at 25%, with 64.83% recall, rather than the full-data STA-ConvBiLSTM result. Reporting this distinction avoids equating “best full-data baseline” with “best baseline configuration.” No claim of a globally optimal hyperparameter search is made.')
p(d,'The first-difference view is not uniformly superior to the level view at every fraction, and the individual curves are not monotonic. The union exploits their complementary decisions. Figure 3 gives two illustrative windows selected from the held-out results because only one member triggers the selected union rule. They demonstrate complementarity, but are not a random sample of test windows and are not independent evidence of average performance.')
fig(d,'fig3_examples','Fig. 3. Illustrative complementary warnings at 1% training size. The first eligible example of each type in the saved test order is shown. Dotted lines, where present, mark an upper guarded limit for the corresponding union member. Forecasts are restored to the original data scale; the union itself is a decision, not an additional forecast curve.')
fig(d,'fig4_recall','Fig. 4. Window recall versus training-window fraction. The shaded band is the 95% run-bootstrap interval for the union, conditional on the saved models and selected margins. It does not represent variation across adaptation seeds.')
p(d,'The 1% union recall interval is 68.66–79.01%. Its paired recall advantage over raw Timer-XL has a 95% interval of 19.68–28.12 percentage points, and its advantage over Time-MoE has an interval of 13.19–26.38 points. These conditional comparisons support a recall gain across the available test runs, while leaving adaptation-seed variability unresolved. The full-data union interval is 79.24–89.60%. Detailed intervals and paired differences are provided in the Supplementary Material.')
h(d,'5.2 The false-alarm population changes the conclusion',2)
p(d,'The pre-onset FAR of the union ranges from 0.59% to 0.87% across the six training fractions (Table 3). This is below the nominal 1% budget in the observed held-out results. At 1% training size, the run-bootstrap interval for FARpre is 0.39–1.10%; even this conditional uncertainty interval crosses the nominal budget. It would therefore be inappropriate to describe the observed point estimates as a strict guarantee.')
table(d,'Table 3. Union performance and the two false-alarm denominators. Lead time is conditional on anticipated confirmed onsets.',['Training','Recall (%)','FARpre (%)','FARall (%)','Lead (min)','Events'],[[PCT[i],fmt(val('union',r,'recall')*100),fmt(val('union',r,'FAR')*100),fmt(val('union',r,'FAR_allclean')*100),fmt(val('union',r,'lead_min')),f"{int(val('union',r,'n_events_anticipated'))}/127"] for i,r in enumerate(R)],[.7,1.05,1.05,1.05,1.05,1.0])
p(d,'Across all clean negative windows, the same union instead has FARall between 2.57% and 3.20%. At 1% training size, the value is 3.20% with a run-bootstrap interval of 2.54–3.89%. The difference is substantive: the calibration objective governs the pre-first-onset population, while later recoveries and lingering disturbance effects create a different prediction problem. Figure 5 and Supplementary Tables S2–S3 show both measures for all methods. The method offers an early-warning operating point under the specified pre-onset criterion, not a demonstrated sub-1% nuisance rate throughout disturbed operation.')
p(d,'The individual methods also exhibit different sensitivity–nuisance trade-offs. Zero-shot Time-MoE has no pre-onset false positives in these test windows, but its recall is lower than that of the union. Some supervised methods rarely warn and therefore have small FAR values; this is not automatically a desirable operating point. Conversely, STA-ConvBiLSTM exceeds the nominal pre-onset budget at two fractions despite receiving the same calibration procedure. These results reinforce the need to report realized test rates rather than infer them from the nominal budget.')
fig(d,'fig5_false_alarms','Fig. 5. Realized false prognosis rates for two populations. The dashed line in panel (a) is the nominal pre-onset budget. Panel (b) includes clean negative windows after earlier alarms and is not constrained by the calibration search. Both rates count decision windows, not separate alarm episodes.')
h(d,'5.3 Lead time and simple forecasting references',2)
p(d,'Mean union lead time rises from 12.65 min at 1% training size to 13.51 min at full data (Fig. 6). At 1%, the union anticipates 120 of the 127 reachable events, or 94.49%; this event proportion is distinct from its 73.84% window recall. It also anticipates the first confirmed onset in ten of the twelve test runs. Events lacking any eligible clean origin are excluded from the reachable-event denominator, so these figures should not be presented as detection of all 327 confirmed onsets.')
p(d,'The first-difference view has a slightly longer conditional mean lead than the union at 50% training size, while detecting fewer events. This is possible because lead is averaged over different detected-event sets. A method that misses difficult onsets can retain a large conditional mean lead. Reporting only that mean would conceal an important part of performance.')
fig(d,'fig6_lead','Fig. 6. Mean lead to confirmed onsets among the events each method anticipates. The upper dotted line is the 15 min horizon ceiling. The confirmation delay contributes to the interval between warning and confirmed onset, so these values should not be interpreted as lead to the first raw excursion.')
simple=[]
for m in ['Persistence','LocalLinear10','Time-MoE','Sundial','union']:
 z=rec(m,'none' if m in ['Persistence','LocalLinear10'] else 'r0p01')
 simple.append([LABEL[m],fmt(z['recall']*100),fmt(z['FAR']*100),fmt(z['FAR_allclean']*100),fmt(z['lead_min']),str(z['n_events_anticipated'])])
table(d,'Table 4. Simple and zero-shot references compared with the 1% union. No supervised adaptation is used by the first four references.',['Method','Recall (%)','FARpre (%)','FARall (%)','Lead (min)','Events'],simple,[1.65,1.,1.,1.,1.,.55])
p(d,'Persistence has zero recall under the clean-window rule because repeating an in-band last observation cannot predict a limit violation. This is a useful logical check on the evaluation. The ten-sample local linear extrapolator reaches 27.91% recall, FARpre = 0.54% and FARall = 0.95%, with a mean lead of 10.89 min over 62 anticipated events. Its lower false-alarm rate is accompanied by substantially lower sensitivity than the 1% union. The gain from the adapted representations therefore cannot be explained by this particular recent-slope extrapolation alone.')
h(d,'5.4 Operator ablations and forecast error',2)
p(d,'At 1% training size, the first-difference view improves recall from 49.42% to 59.30%, while the second-difference view reaches only 23.55%. At full size, the corresponding recalls are 77.62%, 83.43% and 56.69%. The second-difference margins needed by the individual-model calibration are 0.02921 and 0.01224 at the two endpoints, larger than the first-difference margins. This behavior is consistent with noise amplification during double integration, but does not establish that integration noise is the only mechanism.')
p(d,'The three-member union is a useful countercheck to a categorical rejection of second differences. Its recall is 73.55% at 1% training size and 82.85% at full size, compared with 73.84% and 84.88% for the two-member design. At 25%, it slightly improves recall to 79.07% from 78.20%. Hence the additional member has mixed, generally small effects under the calibrated operating points. The data do not support saying that the calibration always gives it zero budget or that it is universally useless.')
p(d,'Forecast MSE provides a different comparison. The first-difference view has the lowest MSE among the reported learned individual forecasts at every training fraction, from 0.0926 × 10⁻³ at 1% to 0.0495 × 10⁻³ at full size. Nevertheless, the union has higher recall than the first-difference model alone. The decision benefit is therefore not reducible to selecting the lowest-MSE forecaster. No fused point trajectory is required for this result. Supplementary Table S4 reports individual-model MSE; the archived envelope MSE is retained only as a labeled diagnostic, because an envelope chosen around alarm limits is not a conventional point forecast.')
p(d,'Several recurrent baseline implementations have MSE close to that of persistence and weak recall even at full training size. This result flags limitations of those trained implementations and their optimization settings. It is not sufficient evidence that recurrent forecasting architectures generally fail for prognosis. The raw-versus-difference and raw-versus-union comparisons within the same pretrained backbone provide a more controlled test of the proposed representation and decision design.')
h(d,'5.5 Sensitivity and scope of the evidence',2)
p(d,'Figure 7 examines nominal budget sensitivity and individual forecast accuracy. Tightening the budget to 0.5% reduces union recall to 66.86% at 1% training size and 75.00% at full size; relaxing it to 2% yields 79.07% and 92.44%. Realized test FAR need not equal the nominal value. The no-margin decision provides a further operating point, with higher sensitivity and higher pre-onset FAR. These comparisons make the trade-off visible rather than treating a single threshold as universally appropriate.')
p(d,'The supplementary sensitivity tables also report confirmation lengths k = 1, 2 and 5, clean-history lengths C = 15 and 20, and a common margin applied to the maximum member score. The k = 1 analysis is particularly relevant because it measures lead to an immediate raw excursion instead of a delayed confirmed alarm. Each setting changes the eligible windows or the onset definition, so values should be compared within a setting. Expanding the pool with zero-shot models is reported as an exploratory extension, not as a separately validated deployment recommendation.')
fig(d,'fig7_sensitivity_accuracy','Fig. 7. (a) Union operating points under three nominal calibration budgets and an unguarded limit-crossing decision; each marker represents one training fraction. (b) Forecast MSE for individual models over the first five output steps. A decision-level union has no primary point-forecast MSE.')
p(d,'The study has several limits. It covers one target variable, one slow disturbance and one magnitude in one operating mode. The single adaptation seed cannot establish robustness to the selected training windows, and full-training preprocessing plus fixed calibration data must be considered when interpreting data efficiency. The baseline implementations are not exhaustive architecture-specific optimizations. Test-run bootstrap intervals are conditional on the saved models and thresholds and use only twelve runs. Finally, neither the calibration population nor the clean-window filter represents every period of plant operation. Extending the claims requires additional faults, operating conditions, independently repeated adaptation and a prospective alarm-management evaluation.')

h(d,'6 Conclusions')
p(d,'Separately adapting a pretrained time series model to level and first-difference representations, then combining their calibrated alarm decisions, improves window-level prognosis in the studied Tennessee Eastman case. With 126 training windows, corresponding to 1% of the eligible training pool, the union attains 73.84% window recall, compared with 49.42% for the raw view and 59.30% for the first-difference view. Full-data union recall is 84.88%. Conditional test-run bootstrap comparisons support the observed recall gain, and the simple local linear reference does not explain it.')
p(d,'The operational interpretation depends on the false-alarm population. At 1% training size, union FAR is 0.72% before the first confirmed onset but 3.20% across all clean negative windows. The mean lead of 12.65 min is conditional on anticipated confirmed events and includes the chosen confirmation rule. These qualifications are integral to the result. The evidence supports operator complementarity and empirically calibrated decision fusion for limited-window prognosis in this scenario, while leaving cross-fault generalization and deployment-wide nuisance-alarm control for further validation.')

h(d,'CRediT authorship contribution statement')
p(d,'Zhiyuan Xie: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft. Borui Yang: Methodology, Software, Validation, Writing – review & editing. Jinsong Zhao: Conceptualization, Resources, Supervision, Project administration, Funding acquisition, Writing – review & editing.')
h(d,'Declaration of competing interest')
p(d,'The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.')
h(d,'Acknowledgements')
p(d,'This work was supported by the National Key Research and Development Program of China (2024YFC3013601).')
h(d,'Data availability')
p(d,'The Tennessee Eastman model is publicly documented. The simulation records, saved forecasts, adaptation code and evaluation scripts used for this study are available from the corresponding author on reasonable request. The Supplementary Material provides the split manifest, numerical results and reproduction settings.')
h(d,'Declaration of generative AI and AI assisted technologies in manuscript preparation')
p(d,'OpenAI Codex was used to assist with manuscript restructuring, language editing, consistency checks and the preparation of scripts for numerical verification and data visualization. The numerical results are derived from the saved experiment outputs and the explicitly described reference calculations. The authors are responsible for reviewing the manuscript, its calculations and references and for the final content of the publication.')

refs=[
'Bai, Y., Zhao, J., 2023. A novel transformer-based multi-variable multi-step prediction method for chemical process fault prognosis. Process Safety and Environmental Protection 169, 937–947. https://doi.org/10.1016/j.psep.2022.11.062.',
'Bai, Y., Xiang, S., Cheng, F., Zhao, J., 2023. A dynamic-inner LSTM prediction method for key alarm variables forecasting in chemical process. Chinese Journal of Chemical Engineering 55, 266–276. https://doi.org/10.1016/j.cjche.2022.08.024.',
'Bai, Y., Ye, H., Zhao, J., 2024. EPMITS: An efficient prediction method incorporating trends and shapes features for chemical process variables. Computers & Chemical Engineering 191, 108855. https://doi.org/10.1016/j.compchemeng.2024.108855.',
'Barber, R.F., Candès, E.J., Ramdas, A., Tibshirani, R.J., 2023. Conformal prediction beyond exchangeability. The Annals of Statistics 51, 816–845. https://doi.org/10.1214/23-AOS2276.',
'Bathelt, A., Ricker, N.L., Jelali, M., 2015. Revision of the Tennessee Eastman Process Model. IFAC-PapersOnLine 48(8), 309–314. https://doi.org/10.1016/j.ifacol.2015.08.199.',
'Dong, J., Liu, X., Su, R., Xu, H., Yu, T., 2025. TCN-Transformer Deep Network with Random Forest for Prediction of the Chemical Synthetic Ammonia Process. ACS Omega 10, 2269–2279. https://doi.org/10.1021/acsomega.4c09634.',
'Downs, J.J., Vogel, E.F., 1993. A plant-wide industrial process control problem. Computers & Chemical Engineering 17, 245–255. https://doi.org/10.1016/0098-1354(93)80018-I.',
'Eljack, F., Kazi, M.-K., 2016. Process safety and abnormal situation management. Current Opinion in Chemical Engineering 14, 35–41. https://doi.org/10.1016/j.coche.2016.07.004.',
'Liu, Y., Qin, G., Huang, X., Wang, J., Long, M., 2025a. Timer-XL: Long-Context Transformers for Unified Time Series Forecasting. arXiv:2410.04803, version 4. https://doi.org/10.48550/arXiv.2410.04803.',
'Liu, Y., Qin, G., Shi, Z., Chen, Z., Yang, C., Huang, X., Wang, J., Long, M., 2025b. Sundial: A Family of Highly Capable Time Series Foundation Models. arXiv:2502.00816. https://doi.org/10.48550/arXiv.2502.00816.',
'Shi, X., Wang, S., Nie, Y., Li, D., Ye, Z., Wen, Q., Jin, M., 2025. Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts. arXiv:2409.16040, version 4. https://doi.org/10.48550/arXiv.2409.16040.',
'Shu, Y., Ming, L., Cheng, F., Zhang, Z., Zhao, J., 2016. Abnormal situation management: Challenges and opportunities in the big data era. Computers & Chemical Engineering 91, 104–113. https://doi.org/10.1016/j.compchemeng.2016.04.011.',
'Vovk, V., Gammerman, A., Shafer, G., 2005. Algorithmic Learning in a Random World. Springer, New York. https://doi.org/10.1007/b106715.',
'Zhou, J., Li, X., Liu, D., Wang, F., Zhang, T., Ye, M., Liu, Z., 2024. A hybrid spatial-temporal deep learning prediction model of industrial methanol-to-olefins process. Frontiers of Chemical Science and Engineering 18, 42. https://doi.org/10.1007/s11705-024-2403-7.'
]
h(d,'References')
for ref in refs:
 q=p(d,ref);q.paragraph_format.first_line_indent=Inches(-.2);q.paragraph_format.left_indent=Inches(.2)
d.save(OUT/'manuscript_CCE_TEP.docx')

# Separate highlights file, each item <=85 characters.
hd=doc_new();hd.add_heading('Highlights',0)
highlights=[
'Level and difference views improve prognosis with limited training windows.',
'A calibrated union reaches 73.8% window recall using 1% of training windows.',
'Pre-onset and all-clean false prognosis rates are reported separately.',
'Run-level bootstrap analysis quantifies conditional test uncertainty.',
'Second differences show mixed benefits after forecast restoration.'
]
for item in highlights:
 assert len(item)<=85;p(hd,'• '+item)
hd.save(OUT/'Highlights_CCE.docx')

# Detailed supplementary tables generated from the same files as the main text.
s=doc_new();s.add_heading('Supplementary material',0);p(s,TITLE)
h(s,'S1 Reproduction settings')
p(s,'All main TEP results use the existing protocol-v2 saved forecasts. The revision re-evaluates those forecasts without changing model weights, adds CPU-only persistence and local-linear references, and computes conditional test-run bootstrap intervals. Ratios refer to training windows. The source result file is results/budget_v2/main.csv; the audit output is audit_results.json. The archive accompanying this revision includes the evaluation scripts and the numerical source tables.')
table(s,'Table S1. Architecture settings recorded in the baseline inference script. Model labels refer to the supplied implementations.',['Implementation','Model dim.','FF dim.','Layers','Notes'],[
 ['CNN-LSTM','230','1408','2','Difference-domain inputs'],['DiPCA-LSTM variant','472','2048','2','Lag-one projection from first training batch'],
 ['LSTM-GRU','316','2048','1','Difference-domain inputs'],['STA-ConvBiLSTM','268','2048','2','Task-adapted implementation'],
 ['TCN-Transformer','128','512','2','Task-adapted implementation'],['Timer-XL','1024','2048','8','8 heads; 96-point input/output tokens']],[1.55,.75,.75,.6,2.95])
p(s,'Baseline inference settings include 96-point input and output lengths, 48 label samples for the decoder adapter, dropout 0.2, batch size 128 and learning rate 10⁻³. Timer-XL uses batch size 32, learning rate 5 × 10⁻⁶, dropout 0.1 and instance normalization. The training checkpoint families are train25p5 for Timer-XL and train25 for the supervised baselines. Source scripts and checkpoint identifiers should be retained with the archived experiment. The maximum epoch setting does not imply that every model ran for that many epochs.')
p(s,'The DiPCA-LSTM implementation is explicitly a variant: it estimates symmetric lag-one cross-covariance loadings from the first training batch, applies deflation and freezes the resulting projection. Its recurrent output sequence is mapped to the forecast target using the supplied sequence head. It is not a validated, exact reproduction of every algorithmic choice in Bai et al. (2023). The other supervised labels likewise identify task-adapted code. Conclusions comparing model families should therefore remain conditional on these implementations.')
p(s,'Run manifests: training 1–7; checkpoint validation 8; calibration 11–17; test 9, 10, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27. Every run contains 2000 samples. Valid input/output origins are generated independently per run with L = P = 96. Training subset counts are floor(ρ × 12663). A RandomState(2021) permutation is shared across matched views. StandardScaler statistics use the full training files, not only the selected windows and not only healthy intervals.')
h(s,'S2 Full false-alarm and forecast-error tables')
metrics_table(s,'Table S2. Pre-onset FAR (%). The denominator contains clean windows whose horizons precede the first confirmed alarm.','FAR',100,3)
metrics_table(s,'Table S3. All-clean FAR (%). The denominator contains every clean negative window, including those after an earlier alarm.','FAR_allclean',100,3)
rows=[[LABEL[m]]+[fmt(val(m,r,'MSE_H_x1e3'),4) for r in R] for m in ORDER if m!='union']
table(s,'Table S4. Individual-model forecast MSE × 1000 over the first five forecast steps.',['Method']+PCT,rows,[1.8]+[.8]*6)
p(s,'The archived union-envelope MSE values are '+', '.join(fmt(val('union',r,'MSE_H_x1e3'),4) for r in R)+' across increasing training fractions. The archive constructs this envelope from the higher predicted value when it exceeds the upper limit and the lower value when it falls below the lower limit, otherwise retaining a base forecast. This diagnostic is not the error of a probabilistically or loss-optimally combined point forecaster and is not used as a primary union performance claim.')
h(s,'S3 Run-bootstrap intervals and paired comparisons')
p(s,'For each method, the audit stores six counts per test run: true-positive windows, positive windows, pre-onset false-positive windows, pre-onset negative windows, all-clean false-positive windows and all-clean negative windows. A bootstrap draw samples twelve run indices with replacement and computes each rate from the corresponding summed counts. This preserves within-run window dependence. Intervals are conditional on the saved training, validation and calibration choices; they do not correct for the small number of runs or cover adaptation-seed uncertainty. No multiplicity-adjusted significance claim is made.')
rows=[]
for r,pc in zip(R,PCT):
 z=rec('union',r)
 rows.append([pc]+[f"{z[key]*100:.2f} [{z[key+'_ci95'][0]*100:.2f}, {z[key+'_ci95'][1]*100:.2f}]" for key in ['recall','FAR','FAR_allclean']])
table(s,'Table S5. Union point estimates and conditional 95% run-bootstrap intervals (%).',['Training','Window recall','FARpre','FARall'],rows,[.7,2.,1.95,1.95])
rows=[]
for b in ['raw','diff','Time-MoE','Sundial','STAConvBiLSTM','TCNTransformer','LocalLinear10']:
 row=[LABEL[b]]
 for rt in ['r0p01','r1p0']:
  x=next(x for x in A['paired'] if x['ratio']==rt and x['baseline']==b)['recall_difference_ci95']
  row.append(f'[{x[0]*100:.2f}, {x[1]*100:.2f}]')
 rows.append(row)
table(s,'Table S6. Paired union-minus-reference recall differences, 95% intervals in percentage points.',['Reference','Union at 1%','Union at 100%'],rows,[2.6,2.,2.])
h(s,'S4 Protocol sensitivities')
p(s,'Each sensitivity retains the saved forecasts and re-runs the appropriate calibration and evaluation protocol. Altering k or C changes the eligible populations and event definitions. The common-margin configuration calibrates the maximum member exceedance score using one shared margin. The no-margin setting uses the plant limits directly. These are observed operating points, not distribution-free test guarantees.')
rows=[]
for fn,label in [('main','Main: β=1%, k=3, C=10'),('beta0p5','β=0.5%'),('beta2','β=2%'),('k1','k=1'),('k2','k=2'),('k5','k=5'),('C15','C=15'),('C20','C=20'),('delta0','No margin'),('common','Common margin')]:
 dd=pd.read_csv(f'source/results/budget_v2/{fn}.csv')
 for rt,pc in [('r0p01','1%'),('r1p0','100%')]:
  z=dd[(dd.mdl=='union')&(dd.rt==rt)].iloc[0]
  rows.append([label,pc,fmt(z.recall*100),fmt(z.FAR*100),fmt(z.FAR_allclean*100),fmt(z.lead_min)])
table(s,'Table S7. Union sensitivity at the endpoint training fractions.',['Setting','Training','Recall (%)','FARpre (%)','FARall (%)','Lead (min)'],rows,[1.7,.65,1.,1.,1.,1.25])
h(s,'S5 Operator-pool extensions')
p(s,'The three-member pool adds second differences to the raw/diff union. The four-member exploratory pool additionally combines raw and first differences with Time-MoE and Sundial. The archived grid endpoint for a zero nominal tail level is the maximum calibration score plus a small offset; this can produce a negative margin for an always-in-band zero-shot member. Such a margin relaxes its limit relative to the nominal band. These exploratory pool results therefore cannot be described as uniformly nonnegative guard margins. They are kept separate from the principal two-member results, whose selected margins are nonnegative.')
rows=[]
for rt,pc in zip(R,PCT):
 for m,lab in [('union','Two-view union'),('union3','Three-view union'),('unionFM','Four-member pool')]:
  z=D[(D.mdl==m)&(D.rt==rt)].iloc[0]
  rows.append([pc,lab,fmt(z.recall*100),fmt(z.FAR*100),fmt(z.FAR_allclean*100),fmt(z.lead_min)])
table(s,'Table S8. Exploratory pool results under their archived calibration settings.',['Training','Pool','Recall (%)','FARpre (%)','FARall (%)','Lead (min)'],rows,[.65,1.5,1.1,1.1,1.1,1.15])
h(s,'S6 Reproduction commands and numerical checks')
p(s,'From the TSFM project root, the archived primary evaluation is reproduced with:')
p(s,'PYTHONNOUSERSITE=1 python scripts/prognosis_budget_eval.py --config setting/bm_budget_v2.yaml --out results/budget_v2/main.csv')
p(s,'The revision audit is reproduced with:')
p(s,'OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 python scripts/audit_tep_cce_20261016.py')
p(s,'The audit reconstructs the selected margins from calibration forecasts and asserts agreement with archived recall, FARpre, FARall and mean lead to an absolute tolerance of 10⁻¹⁰ for all 66 principal method–ratio rows. It then adds the two deterministic references and 5000 test-run resamples. Forecast origins, clean windows and target scales are shared with the archived evaluator. Rebuilding the revised Word files and figures requires the supplied build_cce_manuscript.py and make_cce_figures.py scripts and their source result files.')
p(s,'For the local-linear reference, let xⱼ = j − 4.5 for j = 0, …, 9 and let vⱼ be the ten most recent observations. The slope is Σⱼ xⱼvⱼ / Σⱼ xⱼ². Forecast step h equals the latest observed target plus h times this slope. Persistence uses the latest observed target at every step. Margins are selected on calibration windows only. Neither reference is fitted to test outcomes.')
s.save(OUT/'Supplementary_CCE_TEP.docx')
Path(OUT/'build_summary.json').write_text(json.dumps(dict(abstract_words=len(abstract.split()),main_paragraphs=len(d.paragraphs),main_tables=len(d.tables),supplement_tables=len(s.tables),highlights_characters=[len(x) for x in highlights],sources='66 archived method-ratio rows numerically rechecked; 2 new deterministic references'),indent=2))
print('Built manuscript, highlights and supplementary material')
