# 🧬 MOLECULE: Molecular-dynamics and Optimized deep Learning for Entropy-regularized Classification and Uncertainty-aware Ligand Evaluation.

This project explores a deep learning approach for classifying protein-ligand interactions as **allosteric** or **orthosteric** based on time-resolved molecular dynamics (MD) data and ligand fingerprints.

All experiments were implemented in **Python 3.12.10** and executed on a system equipped with an **NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)** using **CUDA 12.8**.

---

## 📁 Project Structure

```
project-root/
├── Data/
│   ├── Allosteric/
│   │   ├── MD_data/
│   │   │   ├── 3eqh_MD_data.csv
│   │   │   ├── 3f9n_MD_data.csv
│   │   │   ├── ...
│   │   ├── ligands/
│   │   │   ├── Mol_files/
│   │   │   │   ├── 0O7_4ebv.mol
│   │   │   │   ├── 0O8_4e6c.mol
│   │   │   │   ├── ...
│   │   │   ├── Allosteric_ligand_summary.csv
│   │   ├── residues_extraction/
│   │   │   ├── Allosteric_pdbs_residues.tsv
│   │   │   ├── Allosteric_pdbs_residues_with_data.csv
│   ├── Orthosteric/
│   │   ├── MD_data/
│   │   │   ├── 1a9u_MD_data.csv
│   │   │   ├── 1fin_MD_data.csv
│   │   │   ├── ...
│   │   ├── ligands/
│   │   │   ├── Mol_files/
│   │   │   │   ├── 0CI_7n5y.mol
│   │   │   │   ├── 0LI_4u0i.mol
│   │   │   │   ├── ...
│   │   │   ├── Orthosteric_ligand_summary.csv
│   │   ├── residues_extraction/
│   │   │   ├── Orthosteric_pdbs_residues.tsv
│   │   │   ├── Orthosteric_pdbs_residues_with_data.csv
│   ├── MD_data_extraction.py	
│   ├── residues_extraction_set.py	
│   ├── README.txt
├── MD_simulations/
│   ├── Allosteric/
│   │   ├── ABL1_3pyy
│   │   ├── ABL1_3qrk
│   │   ├── ...
│   ├── Orthosteric/
│   │   ├── ABL1_2gqg
│   │   ├── ABL1_2hyy
│   │   ├── ...
│   ├── prod.in
│   ├── README.txt
├── molecule.ipynb              # Jupyter notebook for running the main pipeline
├── repository.py               # Core training, inference, and utility functions
├── requirements.txt            # List of dependencies
├── README.md                   # Project documentation (this file)
```

---

## 📜 requirements.txt

```
torch==2.6.0+cu126
captum==0.8.0
rdkit==2024.09.4
adabelief-pytorch==0.2.1
umap-learn==0.5.7
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.4.1
matplotlib==3.8.4
seaborn==0.13.2
```

---

## 🚀 Usage

### 📓 `molecule.ipynb`

This notebook contains the full pipeline, including:

- Loading MD descriptors and ligand fingerprints
- Preprocessing and feature engineering
- Model training and evaluation
- Visualization of latent spaces (e.g., UMAP)
- Explainability using Captum

### 🧠 `repository.py`

Main module for:

- Custom CNN and MLP model definitions
- Training loops with dynamic focal loss and entropy regularization
- Uncertainty-aware classification (with thresholds at 0.5, 0.8, 0.95)
- Evaluation metrics and reproducibility utilities

---

## 🔁 Reproducibility

All experiments use **fixed random seeds** and controlled environments to ensure reproducible results. To further improve reproducibility:

- Use the same Python and CUDA versions
- Set seeds in PyTorch, NumPy, and Python `random`

---

## 📬 Contact

For questions or collaboration ideas, feel free to contact one of the author:
**Ivan Cucchi** at [ivan.cucchi01@universitadipavia.it](mailto:ivan.cucchi01@universitadipavia.it), 
**Elena Frasnetti** at [elena.frasnetti01@universitadipavia.it](mailto:elena.frasnetti01@universitadipavia.it), 
**Luca Franco Pavarino** at [luca.pavarino@unipv.it](mailto:luca.pavarino@unipv.it),
**Giorgio Colombo** at [g.colombo@unipv.it](mailto:g.colombo@unipv.it).
