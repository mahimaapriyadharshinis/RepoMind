# Evaluation Label Change Log

Changes made strictly after reading the pinned `psf/requests` source (`76dfda3dbbe33933fa68700320ad889a3b97aa6a`) — never based on retrieval output.

| Date | QID | Change | Source Evidence / Reason |
|---|---|---|---|
| 2026-12-23 | Q26 | Changed `type` from `single_function` → `multi_function`; widened `relevant` from `["adapters.py::HTTPAdapter.init_poolmanager"]` → `["adapters.py::HTTPAdapter.__init__", "adapters.py::HTTPAdapter.init_poolmanager"]` | `HTTPAdapter.__init__` (`adapters.py:201-221`) accepts and stores `pool_connections`/`pool_maxsize` and forwards them to `self.init_poolmanager(...)`, which configures `PoolManager`. Both are needed to explain how pool limits are controlled. |
| 2026-12-23 | Q40 | Removed `utils.py::requote_uri` from `relevant` (now `["models.py::PreparedRequest.prepare_url", "models.py::RequestEncodingMixin._encode_params"]`) | In `PreparedRequest.prepare_url` (`models.py:551-563`), `_encode_params` builds the query string from `params`; `requote_uri` is only applied at the end to escape characters in the assembled URL, not to encode `params`. |
| 2026-12-23 | Q30 | *No change (verified kept)* | `CaseInsensitiveDict.__setitem__`, `__getitem__`, and `__iter__` are all required to explain case-insensitive lookup with original-case iteration. |

*Note: `held_out` results generated before these edits remain archived in `results/` for full transparency. Because `held_out` has already been inspected, a fresh blind question set is still needed for an unbiased final benchmark.*
