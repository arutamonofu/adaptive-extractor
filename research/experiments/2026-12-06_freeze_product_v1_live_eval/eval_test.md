# Evaluation Dual Report (`split=test`)

## Provenance
- **Timestamp (UTC)**: `2026-12-06T18:52:22Z`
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
| pre_audit    |      6 |   287 |     121 |              0.3922 |              0.3177 |            0.366  |            0.3061 |                0 |            0 |
| post_audit   |      6 |   285 |     121 |              0.4262 |              0.3222 |            0.4262 |            0.3222 |                0 |            0 |

## Slice Breakdown
| GT Variant   | Slice       |   Docs |   GTs |   Preds |   Semantic Micro F1 |   Semantic Macro F1 |   Strict Micro F1 |   Strict Macro F1 |   Parse Failures |   API Errors |
|--------------|-------------|--------|-------|---------|---------------------|---------------------|-------------------|-------------------|------------------|--------------|
| pre_audit    | unseen_test |      2 |   116 |     121 |              0.9702 |              0.9532 |            0.9055 |            0.9184 |                0 |            0 |
| post_audit   | unseen_test |      2 |   122 |     121 |              0.9956 |              0.9667 |            0.9956 |            0.9667 |                0 |            0 |

## Per-Field Metrics (`pre_audit`)
| Field           |   Semantic F1 |   Strict F1 |
|-----------------|---------------|-------------|
| compound_id     |        0.3925 |      0.3925 |
| smiles          |        0.3925 |      0.3925 |
| target_type     |        0.3925 |      0.3925 |
| target_relation |        0.3925 |      0.3925 |
| target_value    |        0.3925 |      0.3925 |
| target_units    |        0.3925 |      0.3925 |
| bacteria        |        0.3925 |      0.2082 |

## Per-Document Breakdown (`pre_audit`)
| Doc ID                    |   GTs |   Preds |   Semantic F1 |   Strict F1 |   Parse Failures |   API Errors |
|---------------------------|-------|---------|---------------|-------------|------------------|--------------|
| j.bmc.2014.09.008         |    82 |       0 |        0      |      0      |                0 |            0 |
| j.bioorg.2019.103252      |     8 |       7 |        0.9333 |      0.9333 |                0 |            0 |
| cjoc.202200326            |   108 |     114 |        0.973  |      0.9035 |                0 |            0 |
| s13065-018-0479-1         |    24 |       0 |        0      |      0      |                0 |            0 |
| j.ejmech.2014.06.004      |    39 |       0 |        0      |      0      |                0 |            0 |
| 0929867329666220407094430 |    26 |       0 |        0      |      0      |                0 |            0 |

## Per-Field Metrics (`post_audit`)
| Field           |   Semantic F1 |   Strict F1 |
|-----------------|---------------|-------------|
| compound_id     |        0.4246 |      0.4246 |
| smiles          |        0.4246 |      0.4246 |
| target_type     |        0.4246 |      0.4246 |
| target_relation |        0.4246 |      0.4246 |
| target_value    |        0.4246 |      0.4246 |
| target_units    |        0.4246 |      0.4246 |
| bacteria        |        0.4246 |      0.4246 |

## Per-Document Breakdown (`post_audit`)
| Doc ID                    |   GTs |   Preds |   Semantic F1 |   Strict F1 |   Parse Failures |   API Errors |
|---------------------------|-------|---------|---------------|-------------|------------------|--------------|
| j.bmc.2014.09.008         |    68 |       0 |        0      |      0      |                0 |            0 |
| j.bioorg.2019.103252      |     8 |       7 |        0.9333 |      0.9333 |                0 |            0 |
| cjoc.202200326            |   114 |     114 |        1      |      1      |                0 |            0 |
| s13065-018-0479-1         |    24 |       0 |        0      |      0      |                0 |            0 |
| j.ejmech.2014.06.004      |    43 |       0 |        0      |      0      |                0 |            0 |
| 0929867329666220407094430 |    28 |       0 |        0      |      0      |                0 |            0 |
