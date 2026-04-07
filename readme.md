python -m streamlit run 名字.py

在visual studio code 或者其他tools用以上的code来跑 
他会跳去浏览器开个website

需要的lib
pip install streamlit
pip install pyarrow
pip install rapidfuzz
pip install seaborn



# Step 1 — run ONCE (do this in terminal, takes 5–20 min)
python precompute.py

# Step 2 — run every time (now loads in ~1–2 seconds)
python -m streamlit run steam_recommender.py