# D0 decision

- E5 Native Human: 0.653; E7 Native Human: 0.540; directed E7-E5 gap: -11.33 pp (E5-E7: +11.33 pp; threshold 2.00 pp = 3/150)
- E7 Native Overall: 0.627; Human=0.540; Augmented=0.713
- E7 Native parse failures: 7/300; actual truncated: 7/300; tag rate=0.963; fallback=0.013
- 37 verified natural Native: E5=22/37, E7=26/37
- 37 verified P2: E7 Evidence F1=0.159, Exec=0.514, Consistency=0.838; E5 Evidence F1=0.000
- H-full P2: E7 Answer=0.913, Evidence F1=0.883, Exec=0.877
- Paired E5→E7 Native: corrections=12, degradations=49
- Decision: **ENTER_D1_D2_PREPARATION**

The E7 Human gap exceeds the 3/150 engineering threshold and is not explained by parse failures alone; proceed to D1/D2 data/loss preparation only. Do not start a new training run yet.
