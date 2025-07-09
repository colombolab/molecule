The current folder contains the data derived from the Molecular Dynamics simulations of the complexes.

The scripts in this folder are:
- residues_extraction_set.py : python script used to determine the six reference residues on ATP binding site for each structure.

- MD_data_extraction.py : python script used to perform RMSD and distance calculations on the selected residues.


For both ligand types (i.e., Orthosteric or Allosteric), the folders contain:
- "residues_extraction" folder : contains .csv/.tsv files which summarize the reference residues chosen for each pdb.

- "ligands" folder: contains .csv file which summarizes which ligands (and their corresponding SMILES) are part of the dataset.
In the "Mol_files" subdfolder there are a few examples of the .mol files.

- "MD_data" folder: contains a few examples of the .csv files that store the MD-derived descriptors for each complex. The .csv files include:
	* Frame column 
	* RMSD columns (all_atoms and backbone)
	* distance columns (all_atoms and backbone) -> the 0 to 5 indices correspond to the order of residues in the list contained in "*_pdbs_residues.tsv" file in "residues_extraction" folder.
The entire dataset is available upon request to the authors.

