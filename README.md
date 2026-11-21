SimulacraBench submission: conditional survey-response prediction with probabilistic skip logic

Authors: Arnur Togambayev and Semyon Chistyakov (school students, Kazakhstan).

This repository holds the code of our SimulacraBench (NeurIPS 2026 competition) submission.
The entry point is main.predict(frame, schema). Everything is fitted inside predict() on the
visible rows; no respondent data are included.

Reproduce

1. Download the TabICL v2 checkpoint tabicl-classifier-v2-20260212.ckpt from Hugging Face
   jingang/TabICL and place it next to main.py
   (SHA-256 bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0).
2. pip install -r requirements.txt (numpy, pandas, scipy, scikit-learn and torch are expected
   from the hosted image).
3. In a clone of https://github.com/SituatedEvals/public (revision 5c69e17):
   python make_sandbox.py --schema data/unicef.json --out _sandbox/unicef
   python score.py --submission /path/to/this/repo --data _sandbox/unicef --schema data/unicef.json --phase 2
   and likewise for world_bank and unhcr. Expected skill: 0.3967, 0.2910, 0.2337.

The uploaded archive submission_final.zip is these files plus the checkpoint
(SHA-256 c79229a85c4c2ec4620975d531e21be85846efca2880d0a29b2ff1b366a33726).

License: MIT (LICENSE). TabICL checkpoint: BSD 3-Clause (LICENSE_TabICL.txt).
Models and external resources: DISCLOSURE.txt.
