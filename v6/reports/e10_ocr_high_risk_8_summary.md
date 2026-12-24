# E10 OCR high-risk 8 review summary

Offline HTML: `v6/reports/e10_ocr_high_risk_8_review.html` (SHA256 `c9fc96a6080976ca36ff8c5693a425a3da380fa901a785e3b3e0f2648bc588e9`)

Human review fields remain blank/unconfirmed; no human pass is claimed. No training target changed for these 8.

| lookup | finding | status |
|---|---|---|
| `e10_lookup_0575` | 可见数据标签：2010 = 3.18（线图点标签 3.18 清晰）；表=3.18；series 含 U.S. dollars；配对 calculate 3.18+4.0=7.18 dollars，图中 2011* 标签为 4。 | `readable_exact; no change` |
| `e10_lookup_0974` | 图中 2011 标签为 12 201（千分位空格），对应表值 12201；OCR 误读为 12.201。配对 calculate 12201+12523=24724 million，图中 2010/2011 标签为 12 523/12 201。 | `readable_with_thousands_space; no change` |
| `e10_lookup_0425` | Orderbook 为 0 长度柱，图上零值标签/基线与表 0 一致；OCR 未稳定抽取 0。配对 calculate 34+0=34。 | `actual_zero_confirmed; no change` |
| `e10_lookup_0750` | 图中 2000 点标签 9.5% 清晰；表 9.5%；配对 calculate abs(11.63-9.5)=2.13pp，图中 2001/2000 标签 11.63%/9.5%。 | `readable_exact; no change` |
| `e10_lookup_0457` | 图中 Super 8 的 2019 标签为 2 925（千分位空格），对应表 2925；OCR 拆成 2/925。配对 average (2889+2925)/2=2907。 | `readable_with_thousands_space; no change` |
| `e10_lookup_0703` | 图中 Białystok 的 April 2020/March 2020 深色柱标签为 -8%；表=-8%；OCR 方向/负号识别为 %8-。配对 difference abs(-8-6)=14pp。 | `readable_exact; no change` |
| `e10_lookup_0510` | 图中 2021 的 August 2020 为 0% 零值标签/基线，表=0%；配对 difference abs(3-0)=3pp；OCR 可识别 0%。 | `actual_zero_confirmed; no change` |
| `e10_lookup_0521` | 图中 1990/1991/1992 标签为 5.5% 且彼此重叠，OCR 合并为 5.59...；表 1991=5.5%。配对 difference abs(6.2-5.5)=0.7pp。保留并交由人工离线复核重叠标签。 | `readable_overlapping_labels; no change; human confirmation recommended` |
