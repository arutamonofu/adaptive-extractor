# Evaluation Dual Report (`split=val`)

## Provenance
- **Timestamp (UTC)**: `2026-12-06T18:51:02Z`
- **Schema**: `benzimidazole_antibiotics` (`schema_hash=671c8a3bda5c`, `validation_hash=054f1f8076d2`)
- **Cache Disabled Guard**: `enable_cache=False` (`require_cache_disabled=True`)
- **Semantic Judge**: `enabled=True`, `model=gemini-3.8-flash`
- **Git Commit**: `7ed2791a8419c2869cac16e648d1af925cec6ba4` (dirty=`True`)
- **Schema SHA256**: `b1a0a3de759a8946c67da9838838d2b888c5132cb057e16aa1b72a2933c0601a`
- **Instruction SHA256**: `7321970a8ba7106d9610503a3fda41aa86b7ed31d3e9d4b7475f97e8f77ff661`
- **Agent SHA256**: `8739996a80c9a24d77070cd5b2a46efeadc30c624f331d5bd532f6e749716d3b`
- **GT `pre_audit` SHA256**: `9da9b0b0e4d6236f571dd921b7e1aa2d2d18744aab3a1d354c1629ad0dea82ce`
- **GT `post_audit` SHA256**: `e8586164d8e5f234d5062656c9e24ade6750666320893fb2116ee3f3cac998e1`

## Overall Dual Metrics
| GT Variant   |   Docs |   GTs |   Preds |   Semantic Micro F1 |   Semantic Macro F1 |   Strict Micro F1 |   Strict Macro F1 |   Parse Failures |   API Errors |
|--------------|--------|-------|---------|---------------------|---------------------|-------------------|-------------------|------------------|--------------|
| pre_audit    |      6 |   314 |     160 |              0.4977 |               0.329 |             0.444 |            0.3095 |                0 |            0 |
| post_audit   |      6 |   314 |     160 |              0.4977 |               0.329 |             0.444 |            0.3095 |                0 |            0 |

## Slice Breakdown
| GT Variant   | Slice     |   Docs |   GTs |   Preds |   Semantic Micro F1 |   Semantic Macro F1 |   Strict Micro F1 |   Strict Macro F1 |   Parse Failures |   API Errors |
|--------------|-----------|--------|-------|---------|---------------------|---------------------|-------------------|-------------------|------------------|--------------|
| pre_audit    | smoke_val |      2 |   160 |     160 |              0.9768 |              0.9871 |            0.8714 |            0.9286 |                0 |            0 |
| post_audit   | smoke_val |      2 |   160 |     160 |              0.9768 |              0.9871 |            0.8714 |            0.9286 |                0 |            0 |

## Per-Field Metrics (`pre_audit`)
| Field           |   Semantic F1 |   Strict F1 |
|-----------------|---------------|-------------|
| compound_id     |        0.4841 |      0.4841 |
| smiles          |        0.4586 |      0.4586 |
| target_type     |        0.5096 |      0.5096 |
| target_relation |        0.5096 |      0.5096 |
| target_value    |        0.5096 |      0.5096 |
| target_units    |        0.5096 |      0.5096 |
| bacteria        |        0.5032 |      0.1274 |

## Per-Document Breakdown (`pre_audit`)
| Doc ID               |   GTs |   Preds |   Semantic F1 |   Strict F1 |   Parse Failures |   API Errors |
|----------------------|-------|---------|---------------|-------------|------------------|--------------|
| acsomega.2c06142     |    16 |      16 |        1      |      1      |                0 |            0 |
| rjc.2023.1638382     |    14 |       0 |        0      |      0      |                0 |            0 |
| j.bmcl.2018.03.046   |   144 |     144 |        0.9742 |      0.8571 |                0 |            0 |
| j.ejmech.2020.112996 |    79 |       0 |        0      |      0      |                0 |            0 |
| s41598-022-21435-6   |     7 |       0 |        0      |      0      |                0 |            0 |
| j.ejmech.2019.03.026 |    54 |       0 |        0      |      0      |                0 |            0 |

## Per-Field Metrics (`post_audit`)
| Field           |   Semantic F1 |   Strict F1 |
|-----------------|---------------|-------------|
| compound_id     |        0.4841 |      0.4841 |
| smiles          |        0.4586 |      0.4586 |
| target_type     |        0.5096 |      0.5096 |
| target_relation |        0.5096 |      0.5096 |
| target_value    |        0.5096 |      0.5096 |
| target_units    |        0.5096 |      0.5096 |
| bacteria        |        0.5032 |      0.1274 |

## Per-Document Breakdown (`post_audit`)
| Doc ID               |   GTs |   Preds |   Semantic F1 |   Strict F1 |   Parse Failures |   API Errors |
|----------------------|-------|---------|---------------|-------------|------------------|--------------|
| acsomega.2c06142     |    16 |      16 |        1      |      1      |                0 |            0 |
| rjc.2023.1638382     |    14 |       0 |        0      |      0      |                0 |            0 |
| j.bmcl.2018.03.046   |   144 |     144 |        0.9742 |      0.8571 |                0 |            0 |
| j.ejmech.2020.112996 |    79 |       0 |        0      |      0      |                0 |            0 |
| s41598-022-21435-6   |     7 |       0 |        0      |      0      |                0 |            0 |
| j.ejmech.2019.03.026 |    54 |       0 |        0      |      0      |                0 |            0 |
