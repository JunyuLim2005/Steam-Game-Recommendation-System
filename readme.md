#Necessary Component
pip install streamlit
pip install pyarrow
pip install rapidfuzz
pip install seaborn

#Run This when first time start
#Run This when need for update data such as currency rate or other config
python precompute.py

#Run this after precompute.py finish
#Precompute will create files for steam_recommder.py to run
#Just use the code below to re-open the website
python -m streamlit run steam_recommender.py