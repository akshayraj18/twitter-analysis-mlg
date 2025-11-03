# MLG Group Project 2025
## Using GNNs on Tweet Analysis to Detect Bots

### Team Members
- **Sohan Malladi**
- **Arnav Patidar**
- **Akshay Raj**
- **Adil Shaik**
- **Sanjay Vijaysekar**

---

### Required Downloads

You will need to download the following two ZIP files as our main sources of data:

1. **`data.zip`**
   - Contains `.json` files for **edges**, **labels**, **nodes**, and **train/test splits** for both *Twibot-20* and *Twibot-22*.
   - **Note:** We will only work with **Twibot-20** data since the raw data for *Twibot-22* is unavailable.

2. **`Twibot-20.zip`**
   - Contains the **original Twibot-20 data**, used to reference the edge/label/node/split files from `data.zip`.

---

### Optional Download

- **`Twibot-20-Format22.zip`**
  - Contains all **edge**, **label**, and **split** data in `.csv` format.
  - Use `.json` format because the *Twibot-22* data (edge, label, node, split) is also in `.json` format.

---

### Note on Processed Data

- We do not need to use the `Twibot20_processed_data.zip`, as it contains tensors in `.pts` format.
- These tensors are not ideal for Random Forest models, though they could be used for GNNs but definitely utilized later down the line.
- However, since we don’t have labels for these tensors, it would be better to **recreate the tensors manually**.
