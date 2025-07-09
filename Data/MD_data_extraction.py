"""Script used to perform the analyses on MD simulations and store the results in the corresponding .csv file for each pdb"""

#Requirements for running the script:
#   - AMBER needs to be loaded, in order to use pytraj module
#   - List of residues (string form) selected for the distance and RMSD

import os
import glob
import pandas as pd
import pytraj as pt

#If the data are organized differently, define residues and path as variables, skip this function and use directly the "run_calculations" one
def data_extraction(pdb : str, lig_type : str): 
    print(f"Starting with {pdb}...")

    #Read dataframe with pdb information
    df =  pd.read_csv(f"Data/{lig_type}/residues_extraction/{lig_type}_pdbs_residues_with_data.csv", sep=";")

    #Get group, family and residues associated with the query pdb
    group = list(df.loc[(df["Pdb"] == pdb)]["Group"])[0]
    family = list(df.loc[(df["Pdb"] == pdb)]["Family"])[0]
    res = list(df.loc[(df["Pdb"] == pdb)]["Residues"])[0]

    #Define the path
    path = f"{os.getcwd()}/{group}_group/{family}/{lig_type}/*_{pdb}"
    return res, path

def pytraj_calc(path : str, res : str):
    #Create empty output dataframe
    df_out = pd.DataFrame()  

    #Load trajectory and topology
    traj = pt.load(f"{path}/prod_meta_*.nc", f"{path}/prod_meta_*.top")

    #Prepare residues string for rmsd calculation
    res_str = res[1:-1].replace(" ", "")

    #Run RMSD calculation (for all atoms and only backbone); add to dataframe
    rmsd_all = pt.rmsd(traj, ref=traj[0], mask=f":{res_str}", nofit=True)
    df_out = pd.concat([df_out, pd.Series(rmsd_all, name="rmsd_all_atoms").to_frame()], axis=1)
    rmsd_back = pt.rmsd(traj, ref=traj[0], mask=f"(:{res_str})&(@CA,C,N)", nofit=True)
    df_out = pd.concat([df_out, pd.Series(rmsd_back, name="rmsd_backbone").to_frame()], axis=1)

    #Prepare residues list for distance calculation
    res_list = res[1:-1].split(", ")
    
    #Run distance calculation (for all atoms and only backbone); add to dataframe
    for i in range(len(res_list)-1):
        for j in range(i, len(res_list)):
            if i != j:
                dist_all = pt.distance(traj, mask=f":{res_list[i]} :{res_list[j]}")
                df_out = pd.concat([df_out, pd.Series(dist_all, name=f"dist_{i}-{j}_all_atoms").to_frame()], axis=1)
                dist_back = pt.distance(traj, mask=f":{res_list[i]}@CA,C,N , :{res_list[j]}@CA,C,N")
                df_out = pd.concat([df_out, pd.Series(dist_back, name=f"dist_{i}-{j}_backbone").to_frame()], axis=1)

    #Add "Frame" column to dataframe ; return it as the output
    df_out = df_out.reset_index().rename(columns={"index" : "Frame"})
    
    #If the frame number is different than 8000 raise an error -> CHANGE NUMBER ACCORDING TO THE NUMBER OF FRAMES IN THE MD SIMULATIONS
    if df_out["Frame"].max() != 7999:
        print("Frame number is off, something went wrong!")
    
    #Delete trajectory
    del traj
    return df_out

def run_calculations(pdb : str, lig_type : str, res : str, path : str):
    #Look for md directory:
    #If there is none return an error
    if len(glob.glob(f"{path}/md*/")) == 0:
        print(f"ERROR: no MD directory found for {pdb}!")
        return
    
    #If there is one, do calculation like normal    
    elif len(glob.glob(f"{path}/md*/")) == 1:
        #print(f"One MD directory is found for {pdb}")
        md_dir = glob.glob(f"{path}/md*/")[0]
        output = pytraj_calc(md_dir, res)
        output.to_csv(f"Data/{lig_type}/MD_data/{pdb}_MD_data.csv", sep=",", index=False)

    #If there is more than one, loop though md directories and run calculations
    else:
        print(f"Multiple MD directories are found four {pdb}.")
        md_dirs = glob.glob(f"{path}/md*/")
        md_dirs.sort() #Make sure they are sorted in alphabetical order
        for i in range(len(md_dirs)):
            print(md_dirs[i],"->",f"{pdb}_{i+1}_MD_data.csv") #Print directories to be sure of which .csv correspond to which simulation
            output = pytraj_calc(md_dirs[i], res)
            output.to_csv(f"Data/{lig_type}/MD_data/{pdb}_{i+1}_MD_data.csv", sep=",", index=False)

    print(f"...Done with {pdb}.\n")


#EXAMPLE OF USAGE:
#Single pdb
pdb = "4e6c"
lig_type = "Allosteric"
#Define residues and outpath as a variable, if data organization does not match the one in "data_extraction" function; skip to "run_calcularions" function
residues, outpath = data_extraction(pdb, lig_type)  
out = run_calculations(pdb, lig_type, residues, outpath)

#Multiple pdbs
pdbs = ["3new", "4e6c", "5os0", "6npv"]
lig_type = "Allosteric"
for pdb in pdbs:
    residues, outpath = data_extraction(pdb, lig_type)  
    out = run_calculations(pdb, lig_type, residues, outpath)
