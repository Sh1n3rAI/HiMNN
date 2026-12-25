# HiMNN: A Hierarchy-aware Multimodal Neural Network for Electrolyte Formulations Property Prediction


---

## 🔬 Overview

**HiMNN** (Hierarchy-aware Multimodal Neural Network) is a novel deep-learning framework for **accurate property prediction in multimolecular systems** (e.g., electrolyte formulations). By constructing a **multiscale graph** (atom → molecule → formulation) and **hierarchy-aware multimodal fusion**(atom → molecule → formulation → task) , HiMNN explicitly captures **intermolecular interactions** and **cross-modal relationships**, achieving state-of-the-art performance on four electrolyte datasets.

---

## 📊 Datasets

The four datasets are hosted in the [`data/`](data/) folder.

| Dataset | Domain | Samples | Components | Properties | Source |
|---------|--------|---------|------------|------------|--------|
| **LCE_23** | Li/Cu half-cell | 147 | 2–6 | Coulombic efficiency (CE) | [Kim et al. 2023](https://doi.org/10.1073/pnas.2214357120) |
| **LiquidCond** | Liquid electrolytes | 3,012 | 2–4 | Ionic conductivity (σ) | [Bradford et al. 2023](https://doi.org/10.1021/acscentsci.2c01123) |
| **SolidCond** | Quasi-solid electrolytes | 10,609 | 1–5 | Ionic conductivity (σ) | [Bradford et al. 2023](https://doi.org/10.1021/acscentsci.2c01123) |
| **LCE_25** | Li/Cu half-cell | 162 | 2–6 | Coulombic efficiency (CE) | This work |

---

## 📈 Dataset Statistics

<h2 align="center">Sample distribution across component counts</h1>

![Sample Distribution](image/distribution_new.png)

<h2 align="center">Property value ranges</h3>

![Property Ranges](image/description_new.png)

> 
> For the **LiquidCond** and **SolidCond** datasets, we manually reviewed the original publications to identify inconsistencies in the reported measurements, component ratios, and SMILES representations. A similar curation procedure was applied to the **LCE_23** and **LCE_25** datasets. **LCE_25** extends the literature coverage of **LCE_23** to include studies published through **May 2025**.
>
> As part of the public release, we further curated the datasets to address missing composition information and improve data consistency. **The statistics presented above are based on the current release and provide a more detailed characterization of the datasets described in our paper**.


