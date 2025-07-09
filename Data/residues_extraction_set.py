"""Script to to identify the set residues that are the closest to a set of reference residues from another structure"""

import os
import glob
import pandas as pd
import pymol
from pymol import cmd

#Initialize pymol once at the start
pymol.finish_launching(["pymol", "-qc"])

#Define the residues_extraction function
def residues_extraction(reference, query):
    #Ensure that any previous objects are cleared
    cmd.delete("all")
    
    #Load your reference and query protein structures if they are in the current folder
    cmd.load(f"./pdbs/{reference}.pdb", "ref")
    cmd.load(f"./pdbs/{query}.pdb", "qry")
    
    #Check if both proteins have been loaded
    loaded_objs = cmd.get_names("objects")
    #print("Loaded objects:", loaded_objs)
    if loaded_objs != ["ref", "qry"]:
        print("The two proteins were not loaded correctly")
	return

    #Superimpose the query protein onto the reference protein using only CA, C, and N atoms
    cmd.super("qry and name CA+C+N", "ref and name CA+C+N")

    #Define your list of amino acids in the reference protein -> CHANGE
    reference_residues = ["resi 10", "resi 33", "resi 64", "resi 81", "resi 134", "resi 145"] 

    #Define the list to store the closest residues in the query protein
    query_closest_residues = []

    #For each reference residue, find the closest residue in the query protein within 4 Å
    for ref_res in reference_residues:
        #Select the reference residue
        cmd.select("ref_res", f"ref and {ref_res}")
        
        #Find residues within 4 Å in the query protein
        cmd.select("nearby_residues", "qry within 4 of ref_res")
        
        #Initialize minimum distance and closest residue variable
        min_distance = float("inf")
        closest_residue = None

        #List to store nearby residues and their distances for sorting
        residue_distances = []

        #Loop over each residue in the selection of nearby residues
        for atom in cmd.get_model("nearby_residues").atom:
            qry_res = f"qry and resi {atom.resi}"
            
            #Measure the distance from the reference residue to the current query residue
            cmd.select("qry_res", qry_res)
            distance = cmd.distance("dist", "ref_res", "qry_res")
            
            #Store each residue and its distance in a list
            residue_distances.append((atom.resi, distance))

        #Sort residues by distance to find the closest, then iterate through to avoid duplicates
        residue_distances = sorted(residue_distances, key=lambda x: x[1])
        
        #Find the closest non-duplicate residue
        for resi, distance in residue_distances:
            if int(resi) not in query_closest_residues:
                closest_residue = int(resi)
                break

        #Append the closest non-duplicate residue in the query to the list
        if closest_residue:
            query_closest_residues.append(closest_residue)
    
    #Cleanup selections
    cmd.delete("ref_res")
    cmd.delete("qry_res")
    cmd.delete("dist")
    cmd.delete("nearby_residues")
    
    #Return the list of closest residues in the query protein
    return query_closest_residues


"""RUNNING CALCULATION"""
#Define ligand type
lig_type = "Allosteric"

#Set directory
path = f"Data/{lig_type}"
os.chdir(path)

#Read all the .pdb files in pdb folder and add them in a list
pdbs = []

for infile in glob.glob("./pdbs/*"):
    pdb = os.path.splitext(os.path.basename(infile))[0]
    pdbs.append(pdb)

#Make an empty DataFrame which has the pdbs as index and the column "Residues"
df = pd.DataFrame()
df.index = pdbs
df.sort_index(inplace=True)

if "Residues" not in df.columns:
    df["Residues"] = None

#Define the reference -> CHANGE
ref = "1fin"

#Loop through indices but skip the reference -> perform calculation
for ind in df.index:
    if ind != ref:
        #Print progress
        print(f"Starting with: {ind}")
        print((list(df.index).index(ind)+1),"/",len(df.index),"\n")
        #Run calculation 
        calculated_res = residues_extraction(ref, ind)
        #Add the query_closest_residues in the "Residues" column
        df.at[ind, "Residues"] = calculated_res
   else: # -> ONLY IF REFERENCE IS PART OF THE SET
        #Print progress     
        print(f"{ind} is the reference -> skipping calculation")
        print((list(df.index).index(ind)+1),"/",len(df.index),"\n")
        #Add the residues for reference -> CHANGE
        df.at[ind, "Residues"] = [10, 33, 64, 81, 134, 145] 

#Change the name of the index
df = df.reset_index().rename(columns={"index":"pdb"})

#Save final tsv -> CHANGE
df.to_csv(f"residues_extraction/{lig_type}_pdbs_residues.tsv", sep="\t", index=False)

