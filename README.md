# DeepIDS Datasets

This directory contains the benchmark network intrusion detection datasets and CSV loaders used by DeepIDS.

| File | Benchmark | Flows | Features | Target Column | Attack Classes |
|---|---|---:|---:|---|---|
| `cicids2017.csv` | CICIDS-2017 | 968 | 14 | `Label` | DDoS, PortScan, Botnet, BruteForce, Infiltration |
| `cicids2018.csv` | CSE-CIC-IDS2018 | 968 | 14 | `Label` | DoS-Hulk, Bot, BruteForce-Web, SQL_Injection, Infiltration |
| `nslkdd.csv` | NSL-KDD | 906 | 12 | `class` | neptune, ipsweep, satan, guess_passwd, buffer_overflow |
| `unsw_nb15.csv` | UNSW-NB15 | 927 | 13 | `attack_cat` | Exploits, Fuzzers, Reconnaissance, Backdoor, Shellcode |

All datasets retain realistic class imbalance (~12–13% malicious flows) along with occasional missing (`NaN`), `Infinity`, and duplicate records so the preprocessing pipeline performs genuine data cleaning prior to SMOTE-ENN balancing.
