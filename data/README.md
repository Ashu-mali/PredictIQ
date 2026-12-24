# Dataset attribution

**AI4I 2020 Predictive Maintenance Dataset** [Dataset]. (2020). UCI Machine Learning Repository. DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The unmodified CSV included here is extracted from the official archive. It is a published **synthetic, industry-inspired** dataset, not actual plant sensor telemetry. The file contains 10,000 ordered observations and current machine-failure labels. The original UDI, product ID and failure-mode columns are retained for audit and attribution but are deliberately excluded from model inputs. The derived features and fitted models are project outputs. For methodological context see S. Matzka (2020), *Explainable Artificial Intelligence for Predictive Maintenance Applications*.

Machine failure is a current-record classification target, not the time until future failure. A sequential split uses UDI as a proxy for ordered data; UDI is not a timestamp or an asset identifier. There is no claim of generalization to real factories.
