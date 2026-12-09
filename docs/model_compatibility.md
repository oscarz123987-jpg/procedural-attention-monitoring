# Model compatibility

| Model | Implemented path | Observed validation |
|---|---|---|
| Qwen2.5-0.5B-Instruct | Genuine frozen15-member bank; cached replay; eager HF adapter | Original research model. Packaged cached inference and endpoint recount tested locally. Live LM replay remains a separate unrun check here. |
| Larger dense Qwen2.5, e.g.1.5B/3B/7B | Dynamic architecture inspection, capture interface, target-specific15-member training and calibration | Engineering interfaces implemented; no live larger-model run or qualified detector performance here. |
| Dense Qwen3, e.g.8B | Same experimental adapter with explicit non-thinking chat template | No live model validation or trained monitor here. |
| Phi3.5 | Historical research replication only; original research did not establish a broad attention advantage | No packaged live adapter or transferable weights. |
| Llama, MoE, vision-language, closed API models | Not supported | None. |

Head counts refer to query heads, not key/value heads in grouped-query attention. New config values are derived from the target architecture; feature dimensions and probe input widths change accordingly. Model family compatibility is not checkpoint compatibility. Quantization, FlashAttention/SDPA, long contexts, sharded weights and altered reasoning/chat templates require new engineering tests and scientific qualification.
