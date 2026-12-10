# Sample Data & Full Dataset Download Guide

This folder contains two **20-row schema samples** (`nf_unsw_v3_sample.csv` and `nf_cic18_v3_sample.csv`, `< 10 KB` each) strictly for verifying column names, data types, and smoke-testing local environment setup.

## Full NetFlow-v3 Datasets
The full benchmark CSVs are not redistributed here due to file size (> 1 GB) and data-provider terms (non-commercial use with attribution). Download them directly from The University of Queensland Research Data Manager:

1. **NF-UNSW-NB15-v3** (`2,365,424` flows, 55 columns): https://doi.org/10.48610/6e0eda1
2. **NF-CSE-CIC-IDS2018-v3** (`20,115,529` flows, 55 columns): https://doi.org/10.48610/ece9b83

Both files share an identical 55-column schema: 47 numerical flow features plus `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`, `IPV4_SRC_ADDR`, `L4_SRC_PORT`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `Label`, and `Attack`.
