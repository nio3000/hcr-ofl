| Stage | Encoder / candidate | Validation primary | Main-protocol Acc | Adopted | Notes |
| --- | --- | ---: | ---: | --- | --- |
| R1 | initial feature-separable encoder | N/A | 71.55 | no | Initial Derma result. |
| R2 | conservative Derma encoder | N/A | 74.11 | no | Improved over R1, later superseded. |
| R2B | balanced-focused variant | N/A | 73.17 | no | Macro/balanced tradeoff, lower accuracy. |
| R3 | aggressive route | N/A | 54.86 | no | Failed route, excluded. |
| R2-DRW | delayed reweighting encoder | 77.97 | 77.21 | no | Superseded by fair early stopping. |
| R2-DRW switch60-fair | DRW-aware fair checkpoint | 78.56 | 78.40 | yes | Final Derma main-table encoder. |
| LOCAL-R3 candidates | local switch and loss-weight candidates | 78.46 best new primary | N/A | no | Did not improve primary validation; switch55-fair is only a balanced tradeoff. |

Derma optimization used validation-only selection. Local-R3 did not trigger a selected main-protocol run.
