# Manual Answer Grading Sheet

Source run: `results/runs/hybrid_for_grading.json` (`hybrid` + `gemini-2.5-flash`, single fixed run, post Q26/Q40 label edits).

Rubric:
- **Supported:** every claim is backed by the cited code, and it answers the question.
- **Partly:** correct but incomplete, or one claim lacks support.
- **Wrong:** contradicts the code or misses the point.

## Q16 [single_function] (gold in top 8: 1/1)
**Question:** How does Requests pick up credentials from my ~/.netrc file?
**Checked citations:** `utils.py:231-280`, `utils.py:237-242`, `utils.py:248-253`, `utils.py:255-267`, `sessions.py:330-332`, `sessions.py:539-541`, `sessions.py:328-332`

> Requests picks up credentials from a `.netrc` file using the `get_netrc_auth` function [utils.py:231-280]. 
> 
> Specifically:
> - It checks the `NETRC` environment variable for a custom path, and if not set, it defaults to checking `~/.netrc` (via `NETRC_FILES`) [utils.py:237-242].
> - It expands user directories (`~`) and checks if the file exists [utils.py:248-253].
> - It parses the hostname from the request URL and attempts to retrieve authenticators from the netrc file for that host [utils.py:255-267].
> - If found, it returns a login and password tuple which is then used to prepare the request's authentication [utils.py:231-280, sessions.py:330-332, sessions.py:539-541].
> 
> This lookup occurs during request preparation (when `trust_env` is enabled and no explicit auth is provided) [sessions.py:539-541] and also when rebuilding authentication during redirects [sessions.py:328-332].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q17 [single_function] (gold in top 8: 1/1)
**Question:** What cleans up a URL containing raw spaces or odd percent-escapes before it is sent?
**Checked citations:** `utils.py:704-723`, `models.py:483-563`

> The `requote_uri` function cleans up a URI by passing it through an unquote/quote cycle (using `unquote_unreserved` and `quote`) to ensure it is fully and consistently quoted [utils.py:704-723]. This function is called during URL preparation (`PreparedRequest.prepare_url`) before the URL is sent [models.py:483-563].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q18 [single_function] (gold in top 8: 1/1)
**Question:** How do I register a custom transport adapter for one URL prefix?
**Checked citations:** `sessions.py:888-897`

> To register a custom transport adapter for a specific URL prefix, you can use the `mount` method on a `Session` object, passing the URL prefix and the adapter instance as arguments [sessions.py:888-897]:
> 
> ```python
> s = requests.Session()
> adapter = MyCustomAdapter()
> s.mount('https://example.com/path', adapter)
> ```

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q19 [single_function] (gold in top 8: 1/1)
**Question:** I'm tailing a big streamed log endpoint: what do I call to get each line as it arrives?
**Checked citations:** `models.py:994-1004`

> You can call `Response.iter_lines()` to iterate over the response data one line at a time [models.py:994-1004].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q20 [single_function] (gold in top 8: 1/1)
**Question:** Through a plain-http proxy the request line carries the whole URL: where is that decision made?
**Checked citations:** `adapters.py:565-597`

> That decision is made in `HTTPAdapter.request_url` within `adapters.py`, where it checks if it is a proxied HTTP request (using `proxy` and a scheme other than "https") and not using a SOCKS proxy, and if so, sets the URL to the full URL (`urldefragauth(request.url)`) instead of just the path portion [adapters.py:565-597].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q23 [single_function] (gold in top 8: 1/1)
**Question:** What happens to a file-like request body when a redirect means it must be sent again?
**Checked citations:** `utils.py:1139-1155`, `sessions.py:127-392`

> When a redirect means a request must be sent again, the file pointer for a file-like request body is moved back to its recorded starting position (rewound) using its `seek` method and the recorded `_body_position` so it can be read again [utils.py:1139-1155, sessions.py:127-392]. If the body cannot be rewound (e.g., if an `OSError` occurs or `seek` is not available), an `UnrewindableBodyError` is raised [utils.py:1139-1155].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q24 [single_function] (gold in top 8: 1/1)
**Question:** How does Requests work out the length of a file or stream body?
**Checked citations:** `utils.py:160-228`, `utils.py:164-167`, `utils.py:169-170`, `utils.py:172-173`, `utils.py:175-187`, `utils.py:202-206`, `utils.py:211-221`

> Requests determines the length of a file or stream body using a helper function called `super_len()` [utils.py:160-228, models.py:611]. It calculates the length by checking the object's properties or methods in the following order:
> 
> 1. **Strings**: If the object is a string (and not urllib3 2.x+), it encodes it to UTF-8 [utils.py:164-167].
> 2. **`__len__`**: If the object has a `__len__` attribute, it uses `len(o)` [utils.py:169-170].
> 3. **`len` attribute**: If the object has a `.len` attribute, it uses `o.len` [utils.py:172-173].
> 4. **`fileno` (File descriptor)**: If the object has a `fileno()` method, it attempts to retrieve the file size using `os.fstat(fileno).st_size` [utils.py:175-187].
> 5. **`tell` and `seek`**: If the object supports `.tell()`, it gets the current position [utils.py:202-206]. If it also supports `.seek()` and `total_length` is not yet determined, it seeks to the end of the file (`o.seek(0, 2)`), gets the length via `.tell()`, and then seeks back to the original position (`o.seek(current_position)`) [utils.py:211-221].
> 
> Finally, `super_len()` returns `max(0, total_length - current_position)` [utils.py:228].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q25 [single_function] (gold in top 8: 1/1)
**Question:** How is the filename guessed for a file object I upload?
**Checked citations:** `utils.py:283-287`, `models.py:182-241`

> The filename for an uploaded file object is guessed by checking the object's `name` attribute using `guess_filename()` [utils.py:283-287, models.py:182-241]. 
> 
> Specifically, `guess_filename()` gets the `name` attribute of the object, verifies that it is a string or bytes, and ensures it does not start with `<` or end with `>` before returning its base name via `os.path.basename(name)` [utils.py:283-287]. If no filename can be guessed this way, it falls back to the dictionary key (`k`) associated with the file [models.py:182-241].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q27 [single_function] (gold in top 8: 1/1)
**Question:** How are credentials written inside a URL like https://user:pass@host extracted?
**Checked citations:** `utils.py:1070-1084`

> Credentials written inside a URL are extracted using the `get_auth_from_url` function, which parses the URL and extracts the username and password into a tuple after unquoting them [utils.py:1070-1084].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q28 [single_function] (gold in top 8: 1/1)
**Question:** What does the bug-report helper collect about my environment?
**Checked citations:** `help.py:126-128`, `help.py:67-78`, `help.py:101-102`, `help.py:88-94`, `help.py:95-97`, `help.py:98-100`, `help.py:113-115`

> The bug-report helper collects the following information about your environment in a JSON dictionary [help.py:126-128]:
> 
> * **Platform info**: System name and release (handled gracefully with "Unknown" if an `OSError` occurs) [help.py:67-78].
> * **Implementation info**: Details from `_implementation()` [help.py:80].
> * **System SSL**: OpenSSL version number (`system_ssl_info`) [help.py:101-102, 106].
> * **Library versions and usage flags**:
>   * `urllib3` version [help.py:81]
>   * `charset_normalizer` version and whether it is being used (determined if `chardet` is `None`) [help.py:82, 85, 108]
>   * `chardet` version [help.py:83, 86, 110]
>   * `pyOpenSSL` version and its OpenSSL version, along with a boolean flag indicating if it is in use (`using_pyopenssl`) [help.py:88-94, 104, 107]
>   * `cryptography` version [help.py:95-97, 111]
>   * `idna` version [help.py:98-100, 112]
>   * `requests` version [help.py:113-115]

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q29 [single_function] (gold in top 8: 1/1)
**Question:** Where does the requests.codes lookup table (codes.ok, codes.not_found) get populated?
**Checked citations:** `status_codes.py:109-125`

> The `requests.codes` lookup table gets populated by the `_init()` function, which iterates over items in `_codes` and uses `setattr(codes, title, code)` and `setattr(codes, title.upper(), code)` to set the attributes [status_codes.py:109-125].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q31 [multi_function] (gold in top 8: 3/3)
**Question:** How does digest authentication run end to end, from the 401 challenge to the retried request?
**Checked citations:** `auth.py:321-343`, `auth.py:273-286`, `auth.py:279-285`, `auth.py:286-289`, `auth.py:289-296`, `auth.py:295-307`, `auth.py:157-164`, `auth.py:166-202`, `auth.py:214-220`, `auth.py:222-233`, `auth.py:235-242`, `auth.py:246-264`, `auth.py:307-312`, `auth.py:312-316`

> Based on the provided code, digest authentication runs end-to-end through the following steps:
> 
> 1. **Initial Request & Hook Registration**: When `HTTPDigestAuth.__call__` is invoked on a request, it initializes per-thread state, checks if a last nonce is saved, and registers `handle_401` and `handle_redirect` response hooks [auth.py:321-343].
> 2. **Handling the 401 Challenge**: When the server responds with a 4xx status code, the `handle_401` method is triggered [auth.py:273-286]. If the response status code is between 400 and 500, any file position indicator of the request body is rewound using `seek` if `pos` is set [auth.py:279-285].
> 3. **Checking Authenticate Headers**: The method checks if the `www-authenticate` header contains "digest" and ensures `num_401_calls` is less than 2 [auth.py:286-289]. It then increments the call counter, parses the challenge dictionary from the header, consumes the response content, and closes the original connection [auth.py:289-296].
> 4. **Preparing the Retried Request**: A copy of the original request is made, cookies are extracted and prepared, and `build_digest_header` is called using the request's method and URL to generate the digest response string [auth.py:295-307].
> 5. **Building the Digest Header (`build_digest_header`)**: 
>    - Extracts parameters like `realm`, `nonce`, `qop`, `algorithm`, and `opaque` from the challenge [auth.py:157-164].
>    - Selects the appropriate hashing algorithm (such as MD5, SHA, SHA-256, or SHA-512) [auth.py:166-202].
>    - Computes `HA1` using the username, realm, and password, and `HA2` using the method and path [auth.py:214-220].
>    - Handles nonce counts (`ncvalue`) and generates a client nonce (`cnonce`) [auth.py:222-233].
>    - Computes the response digest (`respdig`) using `KD` based on whether `qop` is specified [auth.py:235-242].
>    - Constructs and returns the final `Digest` authorization header string [auth.py:246-264].
> 6. **Sending the Retried Request**: The `Authorization` header on the copied prepared request is populated with the digest string, and the request is sent via `r.connection.send(prep, **kwargs)` [auth.py:307-312]. Finally, the original response is appended to the new response's history, the request reference is updated, and the new response is returned [auth.py:312-316].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q32 [multi_function] (gold in top 8: 1/4)
**Question:** How do cookies from one response end up on the next request in the same Session?
**Checked citations:** `sessions.py:785-794`, `sessions.py:511-555`

> When a response is received in a `Session`, its cookies are extracted and persisted into the session's cookie jar (`self.cookies`) inside the `Session.send()` method by calling `extract_cookies_to_jar(self.cookies, request, r.raw)` (and similarly for any history/redirect responses) [sessions.py:785-794]. 
> 
> Then, when the next request is made, `Session.prepare_request()` merges the session's cookies (`self.cookies`) into the new request's cookies via `merge_cookies()` to ensure they are sent with the subsequent request [sessions.py:511-555].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q33 [multi_function] (gold in top 8: 1/2)
**Question:** How do per-request headers and params get combined with Session-level defaults?
**Checked citations:** `sessions.py:511-555`

> Per-request headers and parameters are combined with Session-level defaults using `merge_setting` inside `Session.prepare_request()`, where `request.headers` is merged with `self.headers` (using `CaseInsensitiveDict`), and `request.params` is merged with `self.params` [sessions.py:511-555].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q34 [multi_function] (gold in top 8: 2/2)
**Question:** How does streaming a download in chunks work, including decoding each chunk to text?
**Checked citations:** `models.py:914-977`, `models.py:935-947`, `models.py:948-955`, `utils.py:594-604`, `utils.py:605-608`, `utils.py:609-610`, `utils.py:598-600`

> Streaming a download in chunks is handled via the `Response.iter_content` method, which avoids reading the entire response content into memory at once when `stream=True` [models.py:914-977]. 
> 
> 1. **Chunk Generation:** 
>    - If `self.raw` has a `stream` method (such as with urllib3), it yields data chunks directly from `self.raw.stream(chunk_size, decode_content=True)` [models.py:935-947].
>    - Otherwise, it reads from a standard file-like object in a loop using `self.raw.read(chunk_size)` until no more chunks are returned [models.py:948-955].
> 
> 2. **Decoding Chunks to Text:**
>    - If the `decode_unicode` parameter is set to `True`, the generated byte chunks are passed to the `stream_decode_response_unicode` function [models.py:914, 974].
>    - Inside `stream_decode_response_unicode`, if `r.encoding` is specified, an incremental decoder is retrieved via `codecs.getincrementaldecoder(r.encoding)(errors="replace")` [utils.py:594-604].
>    - Each chunk from the iterator is passed to `decoder.decode(chunk)`, and any resulting text value (`rv`) is yielded [utils.py:605-608].
>    - Finally, a final flush `decoder.decode(b"", final=True)` is performed to yield any remaining decoded text [utils.py:609-610]. If `r.encoding` is `None`, the original chunks are yielded without Unicode decoding [utils.py:598-600].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q35 [multi_function] (gold in top 8: 1/3)
**Question:** How does Requests choose the encoding it uses to turn response bytes into text?
**Checked citations:** `models.py:1053-1070`, `models.py:864-871`, `models.py:1053-1074`, `models.py:1053-1085`, `models.py:1091-1124`

> When turning response bytes into text via the `Response.text` property, Requests chooses the encoding using the following logic:
> 
> 1. It first checks `self.encoding` [models.py:1053-1070]. If `r.encoding` has been manually set, that encoding is used.
> 2. If `self.encoding` is `None`, it falls back to auto-detecting the encoding using `self.apparent_encoding` (which relies on `charset_normalizer` or `chardet`) [models.py:864-871, models.py:1053-1074].
> 3. If an encoding lookup/TypeError occurs or if no encoding can be determined, it falls back to using `"utf-8"` (with error replacement) [models.py:1053-1085].
> 
> Additionally, when decoding a JSON response body via `Response.json()`, if `self.encoding` is not set and the content length is greater than 3, it attempts to detect UTF-8, -16, or -32 using `guess_json_utf(self.content)` before falling back to `self.text` [models.py:1091-1124].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q36 [multi_function] (gold in top 8: 2/2)
**Question:** After urllib3 hands back its raw reply, where do status code, headers, encoding and cookies get copied onto the object I receive?
**Checked citations:** `adapters.py:365-401`

> The status code, headers, encoding, and cookies are copied onto the `Response` object inside the `HTTPAdapter.build_response` method [adapters.py:365-401]:
> 
> * **Status code:** Copied from `resp.status` via `getattr(resp, "status", None)` onto `response.status_code` [adapters.py:378].
> * **Headers:** Copied from `resp.headers` into a `CaseInsensitiveDict` assigned to `response.headers` [adapters.py:381].
> * **Encoding:** Determined using `get_encoding_from_headers(response.headers)` and assigned to `response.encoding` [adapters.py:384].
> * **Cookies:** Extracted from the server response into the cookie jar via `extract_cookies_to_jar(response.cookies, req, resp)` [adapters.py:393].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q37 [multi_function] (gold in top 8: 2/2)
**Question:** I set REQUESTS_CA_BUNDLE and also pass cert=(client.crt, client.key): where do these end up configuring TLS on the connection?
**Checked citations:** `sessions.py:831-868`, `adapters.py:403-453`, `adapters.py:85-119`, `adapters.py:307-363`, `adapters.py:634-748`

> When `REQUESTS_CA_BUNDLE` is set (and `verify` is `True` or `None`), it is used as the `verify` value [sessions.py:831-868]. 
> 
> Both `verify` (incorporating `REQUESTS_CA_BUNDLE`) and `cert` end up configuring TLS on the connection via two main mechanisms:
> 
> 1. **PoolKey Attributes (`pool_kwargs`)**: During connection selection via `build_connection_pool_key_attributes` / `_urllib3_request_context`, the settings populate pool keyword arguments:
>    - If `verify` is a string (like `REQUESTS_CA_BUNDLE`), either `pool_kwargs["ca_certs"]` is set to the file path (if it's not a directory) or `pool_kwargs["ca_cert_dir"]` is set (if it is a directory) [adapters.py:403-453, adapters.py:85-119].
>    - `pool_kwargs["cert_reqs"]` is set (typically `"CERT_REQUIRED"` unless `verify` is `False`) [adapters.py:85-119].
>    - If `cert` is specified as a tuple `(client.crt, client.key)`, `pool_kwargs["cert_file"]` is set to `client.crt` and `pool_kwargs["key_file"]` is set to `client.key` [adapters.py:85-119].
> 
> 2. **Connection Attributes (`cert_verify`)**: During the adapter's `send` method, `self.cert_verify(conn, request.url, verify, cert)` directly sets attributes on the urllib3 connection object (`conn`) [adapters.py:307-363, adapters.py:634-748]:
>    - `conn.cert_reqs` is set to `"CERT_REQUIRED"` (or `"CERT_NONE"` if verification is disabled) [adapters.py:307-363].
>    - `conn.ca_certs` or `conn.ca_cert_dir` is assigned the `verify` bundle path or directory [adapters.py:307-363].
>    - `conn.cert_file` and `conn.key_file` are assigned from the `cert` tuple (`client.crt` and `client.key`) [adapters.py:307-363].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q38 [multi_function] (gold in top 8: 2/2)
**Question:** How do max_retries and timeouts behave when the connection to the server fails?
**Checked citations:** `adapters.py:168-169`, `adapters.py:169-172`, `adapters.py:172-173`, `adapters.py:651-657`, `adapters.py:682-689`, `adapters.py:706-710`, `exceptions.py:91-95`

> Regarding `max_retries`:
> - It specifies the maximum number of retries each connection should attempt [adapters.py:168-169].
> - This applies only to failed DNS lookups, socket connections, and connection timeouts, and never to requests where data has made it to the server [adapters.py:169-172].
> - By default, Requests does not retry failed connections (`Retry(0, read=False)`) [adapters.py:172-173, adapters.py:207].
> 
> Regarding `timeouts`:
> - The `timeout` parameter specifies how long to wait for the server to send data before giving up, accepted as a float, a `(connect timeout, read timeout)` tuple, or a `urllib3 Timeout` object [adapters.py:651-657].
> - When passed as a tuple `(connect, read)`, it resolves into a `TimeoutSauce` with separate connect and read timeouts [adapters.py:682-689].
> - If the request times out while trying to connect to the remote server, a `ConnectTimeout` error is raised [adapters.py:706-710, exceptions.py:91-95].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q39 [multi_function] (gold in top 8: 1/3)
**Question:** How does a hook I pass get registered and later fired when the response arrives?
**Checked citations:** `models.py:254-270`, `hooks.py:32-47`

> **Registration:**
> A hook can be properly registered to an event using the `register_hook` method, which checks if the event is supported and appends the callable hook (or extends the hook list with callables if an iterable is passed) to `self.hooks[event]` [models.py:254-270].
> 
> **Firing:**
> When the response arrives, hooks are fired (dispatched) during `Session.send()` after the adapter sends the request and returns the response object `r` [sessions.py:752, 786-788]. Specifically, `dispatch_hook` is called with the `"response"` key, the request's hooks, and the response object `r`:
> ```python
> r = dispatch_hook("response", hooks, r, **kwargs)
> ```
> [sessions.py:788]
> 
> Inside `dispatch_hook`, the hook list for the given key is retrieved, and each hook is executed by passing the response data (`hook_data`) and `**kwargs` to it [hooks.py:32-47]:
> ```python
> _hook_data = hook(hook_data, **kwargs)
> ```
> [hooks.py:44]

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q41 [multi_function] (gold in top 8: 2/2)
**Question:** How does Requests keep proxy settings correct when a redirect lands on a different host?
**Checked citations:** `sessions.py:270-271`, `sessions.py:334-368`, `utils.py:911-939`

> When a redirect occurs, Requests keeps proxy settings correct by calling `rebuild_proxies()` on the prepared request during each step of resolving the redirect [sessions.py:270-271, sessions.py:334-368]. 
> 
> Specifically, `rebuild_proxies()` performs the following actions:
> - Re-evaluates the proxy configuration by considering environment variables and checking whether the new redirect URL is covered by `NO_PROXY` via `resolve_proxies()` (stripping proxy configuration if bypassed, or setting missing proxy keys for the new URL) [sessions.py:334-368, utils.py:911-939].
> - Removes any existing `Proxy-Authorization` header to prevent leaking credentials [sessions.py:334-368].
> - Replaces the `Proxy-Authorization` header with basic authentication derived from the new proxy configuration when applicable (for non-HTTPS schemes) [sessions.py:334-368].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 

## Q42 [multi_function] (gold in top 8: 1/2)
**Question:** How does a Request object become a sendable PreparedRequest inside a Session?
**Checked citations:** `sessions.py:511-555`

> A `Request` object becomes a sendable `PreparedRequest` inside a `Session` through the `Session.prepare_request()` method [sessions.py:511-555]. 
> 
> This method constructs a `PreparedRequest` by merging settings from the `Request` instance and the `Session` (such as cookies, authentication, headers, parameters, and hooks) and then calling the `PreparedRequest.prepare()` method with these combined values [sessions.py:511-555].

- [ ] Supported   - [ ] Partly   - [ ] Wrong   — Notes: 
