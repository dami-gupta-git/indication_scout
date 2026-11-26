"""Real PubMed abstracts (from the local pubmed_abstracts table, 2026-11-26) for the report-type and trial-identity grade
test in test_pmid_grade.py."""

# HISTORI primary report: semaglutide x schizophrenia RCT; names the trial and its NCT number.
HISTORI_PRIMARY = {
    "pmid": "40900607",
    "title": (
        "Semaglutide Treatment of Antipsychotic-Treated Patients With Schizophrenia, Prediabetes, and "
        "Obesity: The HISTORI Randomized Clinical Trial."
    ),
    "abstract": (
        "IMPORTANCE: Patients with schizophrenia have reduced life expectancy due to cardiovascular disease "
        "and obesity-related type 2 diabetes, exacerbated by second-generation antipsychotic (SGA) "
        "medication. Existing interventions have shown limited effect. OBJECTIVES: To assess the effect of "
        "the once-weekly glucagon-like peptide-1 receptor agonist semaglutide in SGA-treated adults (aged "
        "18-60 years) with schizophrenia, prediabetes (glycosylated hemoglobin A1c [HbA1c], 5.7%-6.4% of "
        "total hemoglobin) (to convert HbA1c from percentage of total hemoglobin to mmol/mol, use the "
        "following formula: (HbA1c % - 2.152)/0.09148), and overweight or obesity (body mass index [BMI], "
        "calculated as weight in kilograms divided by height in meters squared, ≥27). DESIGN, SETTING, AND "
        "PARTICIPANTS: This placebo-controlled, double-blinded randomized clinical trial was conducted from "
        "January 2022 to May 2024, with 30 weeks of follow-up, among regional community-based mental health "
        "services in 2 regions of Denmark (Region of Southern Denmark and Region of Zealand). SGA-treated "
        "patients with schizophrenia, prediabetes, and overweight or obesity were randomized to semaglutide "
        "or placebo. Data analysis was completed from May 2024 to January 2025. INTERVENTION: Once-weekly "
        "subcutaneous semaglutide or placebo for 30 weeks; semaglutide was titrated up to 1.0 mg/week over 8 "
        "weeks. MAIN OUTCOMES AND MEASURES: The primary outcome was change in HbA1c. Secondary end points "
        "included changes in body weight, schizophrenia symptoms based on Positive and Negative Syndrome "
        "Scale 6 (PANSS-6) score, and physical and mental quality of life (QoL) (assessed via the 36-item "
        "Short Form Survey, version 2 [SF-36v2]). RESULTS: A total of 154 patients were recruited and "
        "randomized 1:1 to semaglutide or placebo (87 female participants (56.5%); mean [SD] age, 38.3 [10.7]"
        " years). Of 154 randomized patients, 141 (91.5%) completed the trial-74 of 77 patients randomized to"
        " semaglutide (96%) and 67 of 77 randomized to placebo (87%). Semaglutide reduced HbA1c by 0.46% of "
        "total hemoglobin (95% CI, -0.56% to -0.36%) and body weight by 9.21 kg (95% CI, -11.68 to -6.75). An"
        " HbA1c less than 5.7% of total hemoglobin was achieved in 81% vs 19% of patients treated with "
        "semaglutide and placebo, respectively (P < .001); improvements in high-density cholesterol by 10.81 "
        "mg/dL (95% CI, 2.70-18.53; P = .007) and triglycerides by -29.20 mg/dL (95% CI, -55.75 to 2.65; "
        "P = .03) (to convert to millimoles per liter, multiply by 0.0113) were also observed. Finally, "
        "semaglutide improved physical QoL by 3.75 points on the SF-36v2 (95% CI, 1.52-5.98; P = .001) but "
        "had no significant effect on mental QoL scores or PANSS-6 score. Gastrointestinal symptoms were more"
        " frequent in semaglutide-treated patients. A few semaglutide-treated patients were hospitalized more"
        " frequently than observed in the placebo-treated group, but the number of serious adverse effects "
        "did not differ between groups. CONCLUSIONS AND RELEVANCE: In this multicenter, double-blinded "
        "randomized clinical trial, 30 weeks of administration of semaglutide, up to 1.0 mg/week, was safe, "
        "lowered blood glucose (as measured by HbA1c) and weight, and improved physical QoL in SGA-treated "
        "patients with schizophrenia, prediabetes, and obesity without worsening mental health. TRIAL "
        "REGISTRATION: ClinicalTrials.gov Identifier: NCT05193578."
    ),
}

# Secondary analysis of HISTORI. The abstract names neither the trial nor its registry number.
HISTORI_SECONDARY = {
    "pmid": "41702353",
    "title": (
        "Improved quality of life with semaglutide in schizophrenia: Secondary analyses from a randomized "
        "controlled trial."
    ),
    "abstract": (
        "BACKGROUND: People with schizophrenia experience markedly reduced health-related quality of life "
        "(QoL), partly driven by obesity and metabolic dysregulation. Glucagon-like peptide-1 receptor "
        "agonists such as semaglutide induce substantial weight loss in the general population and in "
        "patients receiving antipsychotic medication. However, the extent to which semaglutide-associated "
        "weight loss mediates changes in QoL and symptom severity in schizophrenia remains unclear. METHODS: "
        "This secondary analysis of a randomized, double-blind, placebo-controlled trial included 154 adults "
        "with schizophrenia spectrum disorder, prediabetes, and overweight or obesity. Participants were "
        "randomized 1:1 to once-weekly semaglutide or placebo for 30 weeks. Outcomes were the SF-36v2 "
        "Physical and Mental Component Summary scores (PCS, MCS) and the Positive and Negative Syndrome "
        "Scale, 6-item version (PANSS-6). Causal mediation analyses estimated natural direct and indirect "
        "effects of semaglutide via weight loss at weeks 15 and 30. RESULTS: Semaglutide improved PCS at "
        "weeks 15 and 30, with effect sizes exceeding the minimally important difference. Indirect effects "
        "via weight loss were positive but not statistically significant, although at week 30 approximately "
        "half of the total PCS effect was estimated to be mediated through weight change. No total or "
        "mediated effects were found for MCS. For PANSS-6, no meaningful mediation was observed. CONCLUSIONS:"
        " Semaglutide improved physical QoL in patients with schizophrenia, and weight loss may partially "
        "contribute to this effect. Longer-term studies are needed to determine whether mental QoL or symptom"
        " effects emerge beyond 30 weeks."
    ),
}

# Systematic review and meta-analyses of PTSD treatments (bupropion among the drugs pooled).
PTSD_META_ANALYSIS = {
    "pmid": "27126398",
    "title": (
        "PSYCHOTHERAPY VERSUS PHARMACOTHERAPY FOR POSTTRAUMATIC STRESS DISORDER: SYSTEMIC REVIEW AND META-"
        "ANALYSES TO DETERMINE FIRST-LINE TREATMENTS."
    ),
    "abstract": (
        "BACKGROUND: Current clinical practice guidelines (CPGs) for posttraumatic stress disorder (PTSD) "
        "offer contradictory recommendations regarding use of medications or psychotherapy as first-line "
        "treatment. Direct head-to-head comparisons are lacking. METHODS: Systemic review of Medline, EMBASE,"
        " PILOTS, Cochrane Central Register of Controlled Trials, PsycINFO, and Global Health Library was "
        "conducted without language restrictions. Randomized clinical trials ≥8 weeks in duration using "
        "structured clinical interview-based outcome measures, active-control conditions (e.g. supportive "
        "psychotherapy), and intent-to-treat analysis were selected for analyses. Independent review, data "
        "abstraction, and bias assessment were performed using standardized processes. Study outcomes were "
        "grouped around conventional follow-up time periods (3, 6, and 9 months). Combined effect sizes were "
        "computed using meta-analyses for medication versus control, medication pre-/posttreatment, "
        "psychotherapy versus control, and psychotherapy pre-/posttreatment. RESULTS: Effect sizes for "
        "trauma-focused psychotherapies (TFPs) versus active control conditions were greater than medications"
        " versus placebo and other psychotherapies versus active controls. TFPs resulted in greater sustained"
        " benefit over time than medications. Sertraline, venlafaxine, and nefazodone outperformed other "
        "medications, although potential for methodological biases were high. Improvement following "
        "paroxetine and fluoxetine treatment was small. Venlafaxine and stress inoculation training (SIT) "
        "demonstrated large initial effects that decreased over time. Bupropion, citalopram, divalproex, "
        "mirtazapine, tiagabine, and topiramate failed to differentiate from placebo. Aripiprazole, "
        "divalproex, guanfacine, and olanzapine failed to differentiate from placebo when combined with an "
        "antidepressant. CONCLUSIONS: Study findings support use of TFPs over nontrauma-focused psychotherapy"
        " or medication as first-line interventions. Second-line interventions include SIT, and potentially "
        "sertraline or venlafaxine, rather than entire classes of medication, such as SSRIs. Future revisions"
        " of CPGs should prioritize studies that utilize active controls over waitlist or treatment-as-usual "
        "conditions. Direct head-to-head trials of TFPs versus sertraline or venlafaxine are needed."
    ),
}

# Primary report of a bupropion RCT in binge-eating disorder; registry number, no trial name.
BUPROPION_BED_TRIAL = {
    "pmid": "23656848",
    "title": (
        "Bupropion for overweight women with binge-eating disorder: a randomized, double-blind, placebo-"
        "controlled trial."
    ),
    "abstract": (
        "BACKGROUND: Binge-eating disorder (BED) is defined by recurrent binge eating (eating unusually large"
        " quantities of food during which a subjective loss of control is experienced), marked distress about"
        " the binge eating, and the absence of inappropriate weight compensatory behaviors. BED is strongly "
        "associated with excess weight, and many available psychological and pharmacologic approaches fail to"
        " produce much weight loss. The objective of this study was to perform a randomized placebo-"
        "controlled trial to evaluate the short-term efficacy of bupropion for the treatment of BED in "
        "overweight and obese women. METHOD: Sixty-one overweight and obese (mean body mass index [BMI] = "
        "35.8) women who met DSM-IV-TR research criteria for BED were randomly assigned to receive bupropion "
        "(300 mg/d) or placebo for 8 weeks. Participants were enrolled from November 2006 to December 2010. "
        "No dietary or lifestyle intervention was given. Primary outcome measures were binge-eating frequency"
        " and percent BMI loss. Secondary outcome measures were dimensional measures of eating disorder "
        "psychopathology, food craving, and depression levels. RESULTS: Eighty-nine percent (n = 54) of "
        "randomized participants completed the trial, without differential dropout between the bupropion and "
        "placebo groups. Mixed-effects analyses revealed significant time effects for all outcomes but no "
        "significant differences between bupropion and placebo on any outcome measure except for weight loss."
        " Participants taking bupropion lost significantly more weight (1.8% vs 0.6% BMI loss; F = 10.57, P ="
        " .002). CONCLUSIONS: Bupropion was well tolerated and produced significantly greater-albeit quite "
        "modest-short-term weight loss in overweight and obese women with BED. Bupropion did not improve "
        "binge eating, food craving, or associated eating disorder features or depression relative to "
        "placebo. Our findings do not support bupropion as a stand-alone treatment for BED. The preliminary "
        "findings regarding short-term weight losses suggest the need for larger and longer-term trials to "
        "evaluate the potential utility of bupropion for enhancing outcomes of psychological interventions "
        "that have demonstrated effectiveness for BED but fail to produce weight loss. TRIAL REGISTRATION: "
        "ClinicalTrials.gov identifier: NCT00414167"
    ),
}

# Meta-analysis of sildenafil for thin endometrium in infertile women.
SILDENAFIL_THIN_ENDOMETRIUM_META = {
    "pmid": "33176524",
    "title": (
        "Effect of sildenafil citrate on treatment of infertility in women with a thin endometrium: a "
        "systematic review and meta-analysis."
    ),
    "abstract": (
        "OBJECTIVE: Endometrial thickness is a prognostic factor for successful pregnancy. This meta-analysis"
        " aimed to examine the role of sildenafil citrate on infertile women with a thin endometrium. "
        "METHODS: Two investigators independently searched the literature on sildenafil citrate and infertile"
        " women with a thin endometrium from PubMed, EMBASE, and the Cochrane Controlled Trials Register "
        "Database from inception to January 2019. RESULTS: Nine studies involving 1452 patients were included"
        " for analysis in our study. We found that endometrial thickness in patients who received sildenafil "
        "citrate was significantly higher than that in the control group (placebo or no treatment) (weighted "
        "mean difference: 1.22; 95% confidence interval [CI]: 1.07-1.38). The radial artery resistance index "
        "was significantly lower (weighted mean difference: -0.12; 95% CI: -0.17 to -0.06), and the clinical "
        "pregnancy rate (risk ratio: 1.31; 95% CI: 1.11-1.53) and biochemical pregnancy rate (risk ratio: "
        "1.45; 95% CI: 1.11-1.89) were significantly higher in the sildenafil citrate group compared with the"
        " control group. CONCLUSION: Sildenafil citrate is effective in improving endometrial thickness, the "
        "clinical pregnancy rate, and the biochemical pregnancy rate in women who have a thin endometrium. "
        "This treatment is a potential therapeutic intervention for a thin endometrium."
    ),
}

# First report of the main results of two parallel phase 3 trials (evoke, evoke+), each with its NCT number.
EVOKE_PRIMARY = {
    "pmid": "41865758",
    "title": (
        "Efficacy and safety of oral semaglutide 14 mg (flexible dose) in early-stage symptomatic Alzheimer's"
        " disease (evoke and evoke+): two phase 3, randomised, placebo-controlled trials."
    ),
    "abstract": (
        "BACKGROUND: Evidence, including animal, clinical, and real-world studies in individuals with type 2 "
        "diabetes and/or obesity, suggests reduced risk of dementia and Alzheimer's disease after GLP-1 "
        "receptor agonist exposure. The evoke and evoke+ trials aimed to investigate the efficacy and safety "
        "of oral semaglutide in individuals with early Alzheimer's disease. METHODS: evoke and evoke+ were "
        "multicentre, randomised, double-blind, placebo-controlled phase 3 trials conducted across 566 sites "
        "in 40 countries. The trials assessed the efficacy and safety of oral semaglutide up to 14 mg once "
        "daily in participants with amyloid-confirmed Alzheimer's disease, aged 55-85 years, with mild "
        "cognitive impairment or mild dementia due to Alzheimer's disease. In evoke+, participants with "
        "significant small vessel pathology were included. Participants were randomly assigned (1:1) to once-"
        "daily semaglutide 14 mg (flexible dose) or placebo for up to 156 weeks. The primary endpoint was "
        "change in Clinical Dementia Rating-Sum of Boxes (CDR-SB) score from baseline to week 104, assessed "
        "in all randomised participants. Safety was assessed in all randomised participants and reported for "
        "those receiving at least one dose of study drug. These trials were registered at ClinicalTrials.gov "
        "(NCT04777396 and NCT04777409); both trials have been discontinued due to negative clinical outcome. "
        "FINDINGS: Between May 18, 2021, and Sept 8, 2023, 9981 participants were screened, of whom 3808 were"
        " randomly assigned; 1855 in evoke (semaglutide, n=928; placebo, n=927) and 1953 in evoke+ "
        "(semaglutide, n=976; placebo, n=977). Mean age was 72·2 years (SD 7·1), and mean CDR-SB score was "
        "3·7 (SD 1·6) at baseline. In evoke+, 54 (2·8%) participants had small vessel pathology. In evoke and"
        " evoke+, mean changes in CDR-SB score from baseline to week 104 were 2·3 (SE 0·1) and 2·2 (0·1) with"
        " semaglutide, compared with 2·3 (0·1) and 2·1 (0·1) with placebo (estimated difference -0·08 [95% CI"
        " -0·35 to 0·20], p=0·57 in evoke and 0·10 [-0·17 to 0·38], p=0·46 in evoke+). Treatment-emergent "
        "adverse events were reported in 1729 (91·2%) of 1896 participants receiving semaglutide versus 1613 "
        "(84·8%) of 1902 receiving placebo. There were five fatalities considered treatment-related by the "
        "investigators (one in the semaglutide group and four in the placebo group). INTERPRETATION: Oral "
        "semaglutide was not efficacious in slowing clinical progression in participants with early "
        "Alzheimer's disease. Safety and tolerability of semaglutide in early Alzheimer's disease is "
        "consistent with studies in other indications. FUNDING: Novo Nordisk."
    ),
}

# Later prespecified analysis pooling STEP-HFpEF and STEP-HFpEF DM, whose main results were reported elsewhere.
STEP_HFPEF_POOLED = {
    "pmid": "38913004",
    "title": (
        "Semaglutide and NYHA Functional Class in Obesity-Related Heart Failure With Preserved Ejection "
        "Fraction: The STEP-HFpEF Program."
    ),
    "abstract": (
        "BACKGROUND: In the Semaglutide Treatment Effect in People with obesity and HFpEF (STEP-HFpEF) "
        "program, semaglutide improved heart failure (HF)-related symptoms, physical limitations, and "
        "exercise function, and reduced bodyweight in patients with obesity-related heart failure with "
        "preserved ejection fraction (HFpEF). Whether semaglutide improves functional status, as assessed by "
        "NYHA functional class, is unknown. OBJECTIVES: The goal of this study was to examine the effects of "
        "semaglutide on change in NYHA functional class over time. We also investigated the effects of "
        "semaglutide on HF-related symptoms, physical limitations, and bodyweight and other trial endpoints "
        "across baseline NYHA functional class categories. METHODS: This was a prespecified analysis of "
        "pooled data from 2 international, double-blind, randomized trials (STEP-HFpEF and STEP-HFpEF type 2 "
        "diabetes [STEP-HFpEF DM], comprising the STEP-HFpEF program), which collectively randomized 1,145 "
        "participants with obesity-related HFpEF to once-weekly semaglutide 2.4 mg or placebo for 52 weeks. "
        "The outcome of interest for this analysis was the change in NYHA functional class (baseline to "
        "52 weeks). We also investigated the effects of semaglutide on the dual primary, confirmatory "
        "secondary, and selected exploratory endpoints according to baseline NYHA functional class. RESULTS: "
        "More semaglutide-treated than placebo-treated patients had an improvement in NYHA functional class "
        "(32.6% vs 21.5%, respectively; OR: 2.20 [95% CI: 1.62-2.99; P < 0.001]) and fewer semaglutide-"
        "treated patients experienced deterioration in NYHA functional class (2.09% vs 5.24%, respectively; "
        "OR: 0.36 [95% CI: 0.19-0.70; P = 0.003]) at 52 weeks. Semaglutide (vs placebo) improved the Kansas "
        "City Cardiomyopathy Questionnaire-Clinical Summary Score (KCCQ-CCS) across NYHA functional class "
        "categories; this was especially pronounced in those in NYHA functional classes III/IV (10.5 points "
        "[95% CI: 6.6-14.4 points]) vs NYHA functional class II (6.0 points [95% CI: 3.4-8.6 points]) (P "
        "interaction = 0.06). By contrast, the degree of reduction in bodyweight was similar with semaglutide"
        " vs placebo regardless of baseline NYHA functional class category (NYHA functional class II, -8.4% "
        "[95% CI: -9.4% to -7.3%]; NYHA functional classes III/IV, -8.3% [95% CI: -9.9% to -6.8%]; P "
        "interaction = 0.96). Semaglutide consistently improved 6-minute walking distance (6MWD), the "
        "hierarchical composite endpoint (death, HF events, differences in KCCQ-CSS, and 6MWD changes), and "
        "reduced C-reactive protein and N-terminal prohormone of brain natriuretic peptide across NYHA "
        "functional class categories (all P interactions = NS). CONCLUSIONS: In patients with obesity-related"
        " HFpEF, fewer semaglutide-treated than placebo-treated patients had a deterioration, and more had an"
        " improvement, in NYHA functional class at 52 weeks. Semaglutide consistently improved HF-related "
        "symptoms, physical limitations, and exercise function, and reduced bodyweight and biomarkers of "
        "inflammation and congestion in all NYHA functional class categories. Semaglutide-mediated "
        "improvements in health status were especially large in patients with NYHA functional classes III/IV."
        " (Research Study to Look at How Well Semaglutide Works in People Living With Heart Failure and "
        "Obesity; NCT04788511) (Research Study to Look at How Well Semaglutide Works in People Living With "
        "Heart Failure, Obesity and Type 2 Diabetes; NCT04916470)."
    ),
}
