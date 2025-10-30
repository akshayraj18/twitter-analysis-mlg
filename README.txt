MLG Group Project 2025 - Using GNNs on tweet analysis to detect bots

Team Members: Sohan Malladi, Arnav Patidar, Akshay Raj, Adil Shaik, Sanjay Vijaysekar


Notes:
You will need to download the following two zips: 
- data.zip (contains .json format of edges, labels, nodes, and train/test split) for Twibot20 & Twibot22 
    - We will only work with Twibot-20 data as we do not have the raw data for Twibot22.
- Twibot-20.zip (contains the original data) for referencing the Twibot20 edge/label/node/split data from data.zip

- If you want to use .csv format instead of .json, you can also download Twibot-20-Format22.zip, which contains all the edge/label/split data in .csv format
    - Recommended: Use .json because the Twibot-22 data (edge, label, node, split) is also in .json format. 

- You should not the Twibot20_processed_data.zip as this contains tensors in pts (not ideal for RF but could be of use for GNNs)
    - Even if GNNs use tensors, we don't really have a labeling for the tensors, so it would be better just to recreate the tensors.