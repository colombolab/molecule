The current folder contains the data used for the Molecular Dynamics simulations of the complexes.

It is organized based on ligand type (either "Orthosteric" or "Allosteric").

For each ligand-protein complex, the specific folder (named "<subfamily>_<PDB>") contains:
- the solvated topology file (.top),
- four AMBER restart files (.rst, one for each replica)

This folder additionally contains the script for the production step (prod.in).

All the simulations were carried out using AMBER v. 20.
