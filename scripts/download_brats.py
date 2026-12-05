import os
import synapseclient

# BraTS 2024 GLI training data, version 2 (corrected labels, md5 starts 1d910b17...)
SYN_ID = "syn60086071"
VERSION = 2
DEST = "data/raw"

os.makedirs(DEST, exist_ok=True)

syn = synapseclient.Synapse()
syn.login(authToken=os.environ["SYNAPSE_AUTH_TOKEN"], silent=True)

entity = syn.get(SYN_ID, version=VERSION, downloadLocation=DEST)
print("saved to:", entity.path)
print("synapse md5:", entity.md5)
