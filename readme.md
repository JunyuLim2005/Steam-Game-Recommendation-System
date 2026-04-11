#Necessary Component
pip install streamlit
pip install pyarrow
pip install rapidfuzz
pip install seaborn

#Run This first
python precompute.py

#Run this after precompute.py finish
#Precompute will create files for steam_recommder.py to run
#No need to run precompute.py again and again
#Just use the code below to reopen the website
python -m streamlit run steam_recommender.py