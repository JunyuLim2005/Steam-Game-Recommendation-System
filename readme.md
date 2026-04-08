python -m streamlit run 名字.py

在visual studio code 或者其他tools用以上的code来跑 
他会跳去浏览器开个website

需要的lib
pip install streamlit
pip install pyarrow
pip install rapidfuzz
pip install seaborn

#Run This first
python precompute.py

#Run this after
python -m streamlit run steam_recommender.py