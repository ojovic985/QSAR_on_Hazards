# Complementary Machine-Learning Approaches for Screening-Oriented Prediction of Chemical Hazard Bands

**Reproducible code, datasets, and results for structure-based prediction of GHS hazard classes, H-statement groups, and regulatory hazard bands.**

## Overview

How can molecular structure help identify chemicals that warrant closer hazard assessment when regulatory information is incomplete?

This repository provides the code, datasets, and documented results for a study evaluating complementary machine-learning (ML) and deep-learning (DL) approaches to structure-based chemical-hazard prediction. The study covers two major chemical-information resources: the European Chemicals Agency (ECHA) and PubChem.

Three levels of regulatory hazard information are investigated:

- **GHS hazard classes (H.C.):** prediction of broad regulatory hazard categories.
- **H-statement groups (H.S.G.):** prediction of more specific hazard information represented by grouped H statements.
- **Hazard bands:** prediction of hazard bands for four health-related endpoints under the hazard-banding framework of Arnone et al. (2015): eye effects, inhalation, local skin damage, and systemic effects following skin uptake.

The repository implements complementary modelling strategies, including XGBoost models based on molecular descriptors and structural fingerprints, and GINEConv graph neural networks that learn from molecular graph representations. For hazard-band prediction, it also includes both **direct prediction from molecular structure** and **indirect prediction**, in which H-statement groups are predicted first and then mapped to hazard bands using the established banding rules.

By bringing these tasks together, the study examines where structure-based prediction can support chemical screening and prioritisation, how performance varies with regulatory target specificity, and how predictions can be interpreted alongside model applicability and uncertainty analyses. Notably, the repository includes workflows for characterizing the statistical synergy between structural applicability domains and out-of-fold Mondrian conformal prediction efficiency bounds.

**The intended use is screening and prioritisation, not replacement of regulatory classification or expert chemical-hazard assessment.**

## Repository contents

The repository is organised into two database-specific folders, one for ECHA and one for PubChem. Each contains the scripts and supporting files required for the corresponding workflow.

The workflows cover:

1. Database curation and preparation of chemical structures.
2. Construction of target variables for hazard classes, H-statement groups, and hazard bands.
3. Generation and preparation of molecular descriptors, fingerprints, and graph representations.
4. Training and evaluation of ML and DL models under class-imbalance constraints.
5. Direct, indirect, and ordinal hazard-band prediction layers.
6. Unified applicability-domain and Mondrian cross-conformal prediction uncertainty analyses.
7. Generation of performance results documented in the accompanying study.

Each database folder contains its own `README.md`, which describes the relevant inputs, scripts, and execution order.

## Data availability and reproducibility

**ECHA dataset.** The required input data are included in the repository.

**PubChem dataset.** The original PubChem GHS input file must be obtained separately from PubChem. Because the file exceeds 500 MB and the generated descriptor and fingerprint data can exceed 5 GB, we do not include these large intermediate files in the repository. The PubChem workflow therefore requires particular attention to the input preparation and target-variable construction steps.

The `GineConv` subfolder contains the graph-model inputs for both databases, including standardised SMILES representations, so that the graph-based workflows do not require the same initial PubChem input-preparation sequence as the descriptor- and fingerprint-based XGBoost workflows.

The accompanying code and data are intended to reproduce the results documented in:

`Current_documented_QSAR_predictive_performances_Table_09_10_2026.docx`

Important results in that document are labelled with the corresponding script or code reference.

### How to reproduce the study

1. Start with the main README, then read the README in each database folder.
2. Follow the numbered scripts (**1–15**) in the prescribed order within each database workflow.
3. Check each script's input requirements and expected outputs before execution.
4. For PubChem XGBoost workflows, follow the specified data-preparation steps carefully, particularly the construction of independent variables and target variables.
5. Use the result labels in the accompanying Word document to identify the scripts associated with individual reported findings.

For detailed instructions and database-specific requirements, consult the README files in the respective folders before running the code.

## Scientific scope and intended use

This repository supports research into molecular-structure-based prediction of regulatory chemical-hazard information. By evaluating broad hazard classes, more specific H-statement groups, and endpoint-specific hazard bands, it provides a framework for examining the potential and limitations of these approaches at different levels of regulatory detail.

Predictions should be interpreted in the context of the relevant endpoint, training data, model performance, applicability domain, and uncertainty. They are intended to inform research, screening, and prioritisation; they do not independently establish regulatory classifications or replace authoritative hazard information.

## Citation

If you use this repository in your research, please cite the associated study:

*Complementary machine-learning approaches for screening-oriented prediction of chemical hazard bands.*

Add the final publication details or a persistent preprint DOI here when available.

## Licence and reuse

The curated chemical hazard data provided in this repository is derived from public datasets:

1. **PubChem:** Hosted by the National Institutes of Health (NIH).
   * *Citation:* Kim, S., Chen, J., Cheng, T., Gindulyte, A., He, J., He, S., Li, Q., Shoemaker, B. A., Thiessen, P. A., Yu, B., Zaslavsky, L., Zhang, J., & Bolton, E. E. (2025). PubChem 2025 update. *Nucleic Acids Research*, 53(D1), D1516–D1525. https://doi.org
2. **ECHA:** Source: European Chemicals Agency, https://echa.europa.eu/

### Disclaimer
In accordance with the ECHA Legal Notice, the user acknowledges that the European Chemicals Agency (ECHA) accepts no responsibility and/or liability for any use made of the information, documents, or data hosted in this repository. The structural curation, hazard banding mappings, and processed configurations provided here are the sole responsibility of the repository authors.

Please consult the repository's licence and the terms associated with the included datasets before reusing or redistributing the code or data. If no licence has yet been selected, one should be added before public release so that the permitted uses are explicit.

