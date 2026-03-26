# Simple renamer program that goes through all the files in the current repo and replaces occurences of:
# 'Alpha_Alpha' -> 'Alpha'
# 'Beta_Beta' -> 'Beta'
# 'Theta_Theta' -> 'Theta'

import os

for file in os.listdir("."):
    if "Alpha_Alpha" in file:
        os.rename(file, file.replace("Alpha_Alpha", "Alpha"))
    if "Beta_Beta" in file:
        os.rename(file, file.replace("Beta_Beta", "Beta"))
    if "Theta_Theta" in file:
        os.rename(file, file.replace("Theta_Theta", "Theta"))