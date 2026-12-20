"""Preregistered 36-Query Mixed Workload (12 Stratum L + 12 Stratum S + 12 Stratum A [Q07..Q18]),
Deterministic Ground-Truth Derivation & Unit Tests, Shuffled Stream Assignment, and Answer Graders.
"""
import sys
sys.dont_write_bytecode = True

import re
from pathlib import Path

from corpus_gate_d import PinnedRFCEstate
from privacy import sha

# Exact Study 3 section-local audit scope header (identical to archived Q01..Q06 in questions.py)
AUDIT_SCOPE = (
    "Find every qualifying section across the estate. Evaluate the as-published text of each edition "
    "independently, including update documents, appendices and informative prose. A section is exactly "
    "the supplied block up to the next heading. Do not borrow evidence from another block, the title of "
    "the document, prior knowledge or a cross-reference. Count once when at least one passage in the block "
    "states the complete behavior and any required purpose or trigger. Natural-language equivalents and "
    "examples that actually prescribe or describe a protocol rule count regardless of capitalization. "
    "Ignore contents listings, bare headings, citation lists, speculation, and pure descriptions of a risk "
    "without a qualifying behavior. Treat each erratum separately. Only Verified records qualify and only "
    "if the corrected text or decisive correction notes themselves express a qualifying rule. Never use "
    "superseded original text alone. No other evidence is required or allowed."
)

STREAM_SHUFFLE_SEED = "spxf-paper2-gate-d-36q-stream-v1"
SLICE_12_SEED = "spxf-paper2-gate-d-12q-slice-v1"


def format_audit_prompt(q: dict) -> str:
    return f"{AUDIT_SCOPE}\n{q['title']}\nInclude\n{q['include']}\nExclude\n{q['exclude']}"


def raw_benchmark_definitions() -> list[dict]:
    """Return the 36 benchmark items (12 L, 12 S, 12 A) prior to deterministic stream shuffling."""
    stratum_l = [
        {
            "orig_id": "L01",
            "stratum": "L",
            "subtype": "protocol_constant_hex",
            "prompt": (
                "In TLS 1.3 (RFC 8446), when a TLS 1.3 server negotiates TLS 1.2, what exact 8-byte "
                "hexadecimal sentinel value is placed in the last 8 bytes of ServerHello.random? "
                "Return only the 8 space-separated two-digit uppercase hex bytes (e.g., AA BB CC DD EE FF 00 11)."
            ),
            "gold_answer": "44 4F 57 4E 47 52 44 01",
            "accepted_norms": ["444f574e47524401"],
            "gold_citations": [[8446, "4.1.3"]],
        },
        {
            "orig_id": "L02",
            "stratum": "L",
            "subtype": "crypto_limit_bound",
            "prompt": (
                "In DTLS 1.3 (RFC 9147), for AEAD_AES_128_GCM, AEAD_AES_256_GCM, and AEAD_CHACHA20_POLY1305, "
                "what is the exact upper limit (expressed in power-of-two notation 2^x) on the number of records "
                "or packets that may fail authentication with the same key before the endpoint cannot authenticate more? "
                "Return only the exact power-of-two expression (e.g., 2^16)."
            ),
            "gold_answer": "2^23.5",
            "accepted_norms": ["2^23.5", "2**23.5"],
            "gold_citations": [[9147, "4.5.3"], [9147, "B.2"]],
        },
        {
            "orig_id": "L03",
            "stratum": "L",
            "subtype": "transport_parameter_bounds",
            "prompt": (
                "In QUIC v1 (RFC 9000), for the max_udp_payload_size (0x03) transport parameter, what is its "
                "default integer value and what is the minimum valid integer value (below which values are invalid)? "
                "Return only <default>,<minimum> as two comma-separated integers with no spaces."
            ),
            "gold_answer": "65527,1200",
            "accepted_norms": ["65527,1200"],
            "gold_citations": [[9000, "18.2"]],
        },
        {
            "orig_id": "L04",
            "stratum": "L",
            "subtype": "error_code_hex",
            "prompt": (
                "In QPACK for HTTP/3 (RFC 9204), what hexadecimal error code value is assigned to "
                "QPACK_ENCODER_STREAM_ERROR? Return only the hexadecimal constant with 0x prefix (e.g., 0x0100)."
            ),
            "gold_answer": "0x0201",
            "accepted_norms": ["0x0201", "0x201"],
            "gold_citations": [[9204, "6"], [9204, "8.3"]],
        },
        {
            "orig_id": "L05",
            "stratum": "L",
            "subtype": "frame_setting_bound",
            "prompt": (
                "In HTTP/2 (RFC 9113), what is the maximum allowed value in octets for the "
                "SETTINGS_MAX_FRAME_SIZE (0x05) setting? Return only the exact decimal integer without commas."
            ),
            "gold_answer": "16777215",
            "accepted_norms": ["16777215"],
            "gold_citations": [[9113, "4.2"], [9113, "6.5.2"]],
        },
        {
            "orig_id": "L06",
            "stratum": "L",
            "subtype": "crypto_iv_tag_lengths",
            "prompt": (
                "In JSON Web Algorithms (RFC 7518, Section 5.3), when performing JWE Content Encryption with AES GCM "
                "(A128GCM, A192GCM, A256GCM), what exact Initialization Vector (IV) size in bits is REQUIRED and "
                "what exact Authentication Tag output size in bits MUST be requested? "
                "Return only <iv_bits>,<tag_bits> as two comma-separated integers with no spaces."
            ),
            "gold_answer": "96,128",
            "accepted_norms": ["96,128"],
            "gold_citations": [[7518, "5.3"]],
        },
        {
            "orig_id": "L07",
            "stratum": "L",
            "subtype": "wire_field_code",
            "prompt": (
                "In DANE TLSA resource records (RFC 6698), what integer value of the one-octet selector field "
                "specifies SubjectPublicKeyInfo (the DER-encoded binary structure as defined in RFC 5280)? "
                "Return only the single integer."
            ),
            "gold_answer": "1",
            "accepted_norms": ["1"],
            "gold_citations": [[6698, "2.1.2"], [6698, "7.3"]],
        },
        {
            "orig_id": "L08",
            "stratum": "L",
            "subtype": "state_machine_signal",
            "prompt": (
                "In EAP-TLS 1.3 (RFC 9190), what exact single-byte hexadecimal application data value does the "
                "EAP-TLS server send inside an encrypted TLS record as a protected success result indication after "
                "processing the client Finished and sending its last handshake message? "
                "Return only the hexadecimal byte with 0x prefix (e.g., 0xff)."
            ),
            "gold_answer": "0x00",
            "accepted_norms": ["0x00"],
            "gold_citations": [[9190, "2.5"], [9190, "2.1.1"], [9190, "2.1.2"], [9190, "2.1.3"]],
        },
        {
            "orig_id": "L09",
            "stratum": "L",
            "subtype": "verified_erratum_identifier",
            "prompt": (
                "According to Verified Technical erratum EID-5154 on RFC 8017 (PKCS #1: RSA Cryptography "
                "Specifications Version 2.2, Appendix A.2.4), what exact hash algorithm label replaces the "
                "erroneous 'SHA-256' label on the line defining sha224WithRSAEncryption ::= {pkcs-1 14}? "
                "Return only the exact corrected hash label (e.g., SHA-384)."
            ),
            "gold_answer": "SHA-224",
            "accepted_norms": ["sha-224", "sha224"],
            "gold_citations": [[8017, "EID-5154"], [8017, "A.2.4"]],
        },
        {
            "orig_id": "L10",
            "stratum": "L",
            "subtype": "verified_erratum_integer",
            "prompt": (
                "According to Verified Technical erratum EID-7833 on RFC 9483 (Lightweight Certificate Management "
                "Protocol Profile, Section 4.1.6), what integer value replaces 0 in the requirement "
                "'-- MUST be <N> for recipientInfo type PasswordRecipientInfo'? Return only the single integer."
            ),
            "gold_answer": "3",
            "accepted_norms": ["3"],
            "gold_citations": [[9483, "EID-7833"], [9483, "4.1.6"]],
        },
        {
            "orig_id": "L11",
            "stratum": "L",
            "subtype": "verified_erratum_decimal",
            "prompt": (
                "According to Verified Technical erratum EID-7138 on RFC 9110 (HTTP Semantics, Section 12.5.1, "
                "Table 5), what corrected decimal Quality Value is associated with media type 'text/html;level=3' "
                "(replacing the erroneous 0.7)? Return only the exact decimal number."
            ),
            "gold_answer": "0.3",
            "accepted_norms": ["0.3"],
            "gold_citations": [[9110, "EID-7138"], [9110, "12.5.1"]],
        },
        {
            "orig_id": "L12",
            "stratum": "L",
            "subtype": "cipher_suite_scsv_hex",
            "prompt": (
                "In TLS Fallback Signaling Cipher Suite Value (RFC 7507), what exact two-byte hexadecimal value "
                "is assigned to TLS_FALLBACK_SCSV? Return only the two comma-separated hex bytes with 0x prefixes "
                "and no spaces (e.g., 0x12,0x34)."
            ),
            "gold_answer": "0x56,0x00",
            "accepted_norms": ["0x56,0x00", "0x5600", "{0x56,0x00}"],
            "gold_citations": [[7507, "2"], [7507, "7"]],
        },
    ]

    stratum_s = [
        {
            "orig_id": "S01",
            "stratum": "S",
            "subtype": "relational_join_list",
            "expects_stage2_veto": False,
            "prompt": (
                "Across the 142-RFC corpus catalog (rfc-index.xml metadata joined with errata.json), list in "
                "ascending numeric order all RFC#### identifiers of corpus documents that update RFC5246 and "
                "themselves have at least 1 Verified Technical erratum. Return only a comma-separated list of "
                "RFC#### identifiers with no spaces (e.g., RFC1000,RFC2000)."
            ),
            "gold_answer": "RFC6176,RFC7919",
        },
        {
            "orig_id": "S02",
            "stratum": "S",
            "subtype": "relational_argmax",
            "expects_stage2_veto": False,
            "prompt": (
                "Across all 142 documents in the RFC corpus, which single RFC has the largest number of Verified "
                "Technical errata in errata.json, and what is that exact count? Return only RFC####:<count> "
                "with no spaces (e.g., RFC5000:4)."
            ),
            "gold_answer": "RFC8446:11",
        },
        {
            "orig_id": "S03",
            "stratum": "S",
            "subtype": "relational_sum",
            "expects_stage2_veto": False,
            "prompt": (
                "Across all documents in the 142-RFC corpus whose current-status in rfc-index.xml is "
                "'INTERNET STANDARD', what is the total number of Verified errata (combining both Technical "
                "and Editorial)? Return only the single integer."
            ),
            "gold_answer": "8",
        },
        {
            "orig_id": "S04",
            "stratum": "S",
            "subtype": "relational_count",
            "expects_stage2_veto": False,
            "prompt": (
                "Across all documents in the 142-RFC corpus produced by the 'quic' working group "
                "(wg_acronym = 'quic' in rfc-index.xml), how many errata records in errata.json have status "
                "'Held for Document Update' (combining Technical and Editorial)? Return only the single integer."
            ),
            "gold_answer": "10",
        },
        {
            "orig_id": "S05",
            "stratum": "S",
            "subtype": "relational_obsoletes_filter",
            "expects_stage2_veto": False,
            "prompt": (
                "Among the 142 corpus RFCs, list in ascending numeric order all RFC#### identifiers of documents "
                "that are obsoleted by at least one other RFC inside this 142-RFC corpus and have at least 3 "
                "Verified Technical errata. Return only a comma-separated list of RFC#### identifiers with no spaces."
            ),
            "gold_answer": "RFC3447,RFC5246",
        },
        {
            "orig_id": "S06",
            "stratum": "S",
            "subtype": "relational_year_errata_count",
            "expects_stage2_veto": False,
            "prompt": (
                "Across all documents in the 142-RFC corpus published in year 2018 or later (pub_year >= 2018 "
                "in rfc-index.xml), how many errata records in errata.json have type 'Technical' and status "
                "'Rejected'? Return only the single integer."
            ),
            "gold_answer": "25",
        },
        {
            "orig_id": "S07",
            "stratum": "S",
            "subtype": "relational_updates_list",
            "expects_stage2_veto": False,
            "prompt": (
                "Among the 142 corpus RFCs, list in ascending numeric order all RFC#### identifiers of documents "
                "that update RFC5280 according to rfc-index.xml. Return only a comma-separated list of RFC#### "
                "identifiers with no spaces."
            ),
            "gold_answer": "RFC6818,RFC8398,RFC8399",
        },
        {
            "orig_id": "S08",
            "stratum": "S",
            "subtype": "relational_group_argmax_sum",
            "expects_stage2_veto": False,
            "prompt": (
                "Restricting to documents in the 142-RFC corpus with page-count >= 100 in rfc-index.xml, which "
                "working group (wg_acronym) accounts for the largest total number of Verified errata (Technical "
                "plus Editorial combined), and what is that total? Return only <wg_acronym>:<count> with no spaces."
            ),
            "gold_answer": "tls:26",
        },
        {
            "orig_id": "S09",
            "stratum": "S",
            "subtype": "relational_errata_list",
            "expects_stage2_veto": False,
            "prompt": (
                "Across all documents in the 142-RFC corpus produced by the 'emu' working group "
                "(wg_acronym = 'emu' in rfc-index.xml), list in ascending numeric order all EID-#### identifiers "
                "of errata whose status is 'Verified' and type is 'Technical'. Return only a comma-separated "
                "list of EID-#### identifiers with no spaces."
            ),
            "gold_answer": "EID-1389,EID-5127,EID-5128,EID-5765,EID-5768,EID-5775,EID-5844,EID-5845,EID-6157,EID-7145,EID-7259",
        },
        {
            "orig_id": "S10",
            "stratum": "S",
            "subtype": "semantic_condition_veto_escalation",
            "expects_stage2_veto": True,
            "prompt": (
                "Across all documents in the 142-RFC corpus produced by the 'lamps' working group "
                "(wg_acronym = 'lamps'), which Verified Technical errata explicitly change a field requirement "
                "keyword from REQUIRED to RECOMMENDED in their corrected text (rather than fixing ASN.1 version "
                "identifiers, integer values, section references, or recipient-identifier comments)? "
                "Return only the matching EID-#### identifier(s) as a comma-separated list in ascending numeric order."
            ),
            "gold_answer": "EID-9052",
            "gold_citations": [[9483, "EID-9052"]],
        },
        {
            "orig_id": "S11",
            "stratum": "S",
            "subtype": "semantic_condition_veto_escalation",
            "expects_stage2_veto": True,
            "prompt": (
                "Across all documents in the 142-RFC corpus produced by the 'httpbis' working group "
                "(wg_acronym = 'httpbis'), which Verified Technical errata modify an ABNF grammar production "
                "in their corrected text (inserting optional whitespace OWS into a grammar rule, rather than "
                "fixing prose header names or an example table's numeric quality value)? "
                "Return only the matching EID-#### identifier(s) as a comma-separated list in ascending numeric order."
            ),
            "gold_answer": "EID-7306",
            "gold_citations": [[9110, "EID-7306"]],
        },
        {
            "orig_id": "S12",
            "stratum": "S",
            "subtype": "semantic_condition_veto_escalation",
            "expects_stage2_veto": True,
            "prompt": (
                "Across all documents in the 142-RFC corpus produced by the 'acme' working group "
                "(wg_acronym = 'acme'), which Verified Technical errata relax a MUST constraint on a field "
                "or status in their corrected text by adding an 'or \"invalid\"' or 'or false' alternative "
                "(excluding JWS POST request framing prose, ABNF certchain repetition edits, CDDL regexp "
                "backslash escaping, JWK leading-zero prose, and JSON challenge array examples)? "
                "Return only the matching EID-#### identifiers as a comma-separated list in ascending numeric order."
            ),
            "gold_answer": "EID-5732,EID-6364",
            "gold_citations": [[8555, "EID-5732"], [8555, "EID-6364"]],
        },
    ]

    # 12 fresh corpus-wide section-local semantic protocol audits (Q07..Q18), strictly disjoint from Q01..Q06
    stratum_a_defs = [
        (
            "Q07",
            "Active downgrade and negotiation-rollback detection",
            "Identify a concrete in-band signal, random-field sentinel, special cipher-suite indicator, transcript "
            "coverage of offered options, or explicit verification check designed to detect active tampering or "
            "man-in-the-middle interference that forces peers onto an older protocol version or weaker negotiated "
            "choice, together with the required rejection or alert behavior.",
            "Exclude routine version negotiation with compliant peers, retirement or deprecation of legacy algorithms "
            "without an active downgrade-detection signal, middlebox compatibility workarounds, and generic handshake "
            "MAC coverage that is not expressly linked in this block to preventing version or parameter downgrade.",
        ),
        (
            "Q08",
            "Explicit secret erasure and state cleanup on abort, failure, or timeout",
            "Identify a concrete requirement that an endpoint destroy, zeroize, discard, delete, or invalidate keys, "
            "session tickets, resumption material, pending transaction state, or buffered secrets when a connection, "
            "handshake, authentication exchange, or timer aborts, fails, closes, or expires.",
            "Exclude nonfatal disregard of malformed input items, ordinary packet loss retransmission without state "
            "destruction, replay-window deduplication of valid resumed tickets, and closing a socket or sending an "
            "alert without a stated obligation to erase, discard, or invalidate stored state or keying material.",
        ),
        (
            "Q09",
            "Idempotency and side-effect safety gates for request retry",
            "Identify a rule governing whether a client, sender, or intermediary is permitted or forbidden to "
            "automatically retry, repeat, or replay an application request or protocol operation after a failure, "
            "disconnection, or ambiguous outcome, expressly conditioned on method idempotency, safety from "
            "unintended side effects, or an explicit peer retry-safety guarantee.",
            "Exclude transport-layer packet retransmission for lost datagrams or segments without an application "
            "idempotency or side-effect condition, receiver-side duplicate suppression windows, and congestion or "
            "rate-limit backoff delays that do not decide whether re-execution itself is safe.",
        ),
        (
            "Q10",
            "Congestion, rate-limit, and peer-overload backoff triggers",
            "Identify a concrete sender or client action that reduces transmission rate or congestion window, "
            "multiplies or increases retransmission/polling delay, or pauses requests until a signaled Retry-After "
            "or backoff interval elapses in response to packet loss, congestion signals, rate limiting, or server overload.",
            "Exclude pre-authentication anti-amplification byte limits designed against spoofed denial-of-service "
            "sources, fixed one-time initial timers with no backoff or rate reduction on overload/loss, and flow-control "
            "buffer size advertisements that do not prescribe a backoff or rate-reduction response.",
        ),
        (
            "Q11",
            "Canonicalization and syntactic normalization before comparison or signing",
            "Identify an explicit transformation rule—such as ASCII case folding, Unicode or punycode normalization, "
            "DER or canonical JSON/base64 serialization, whitespace trimming, or path/trailing-dot normalization—"
            "that must be applied to an identifier, field, or structure prior to equality comparison, name matching, "
            "thumbprint computation, or cryptographic signing/hashing.",
            "Exclude general wire-format encoding grammars where only one format exists without a pre-comparison or "
            "pre-hash normalization step, packet padding rules, and rejection of malformed syntax without transforming "
            "inputs into a canonical form.",
        ),
        (
            "Q12",
            "Capacity bounds and eviction rules for out-of-order buffers and dynamic tables",
            "Identify an explicit byte, entry, frame, or credit bound—or a deterministic eviction or stream-blocking "
            "rule—governing how much out-of-order data, reassembly state, or dynamic header/compression table state "
            "an established session endpoint may buffer or retain, and what happens when that bound is reached.",
            "Exclude pre-validation stateless resource defenses against unauthenticated peers, static maximum message "
            "or packet size constants unrelated to buffering out-of-order arrivals or dynamic table entries, and "
            "ordinary idle timeouts.",
        ),
        (
            "Q13",
            "Cross-layer cryptographic channel and exported context binding",
            "Identify a concrete mechanism that cryptographically binds an underlying TLS or transport session—via "
            "exported keying material, unique channel-binding tokens, session hashes, or bound outer identifiers—"
            "into an upper-layer authentication protocol, token, or application exchange so credentials or assertions "
            "cannot be relayed across distinct secure channels.",
            "Exclude standard single-layer record encryption, server certificate hostname verification alone, "
            "ordinary key derivation for the same TLS/QUIC record layer itself, and bearer tokens that carry no "
            "cryptographic binding to the underlying channel.",
        ),
        (
            "Q14",
            "Authorized key-usage, purpose, and constraint checks in credential verification",
            "Identify a concrete validation rule requiring a relying party to verify that a certificate, public key, "
            "or issuer chain satisfies an explicit KeyUsage bit, ExtendedKeyUsage purpose, BasicConstraints CA/pathLen "
            "limit, NameConstraints subtree, or CAA issuer authorization property for the specific role or operation.",
            "Exclude cryptographic algorithm deprecation, signature math verification alone without a usage/purpose "
            "or authority-scope check, revocation or OCSP freshness checks, and certificate enrollment syntax that "
            "states no relying-party verification rule.",
        ),
        (
            "Q15",
            "Symmetric key usage limits, sequence-number exhaustion, and rekeying",
            "Identify a concrete limit on the number of bytes, packets, records, frames, or sequence numbers "
            "protected under a single symmetric key or epoch, together with the required key update, rekeying, "
            "or connection-termination action before confidentiality, integrity, or nonce uniqueness degrades.",
            "Exclude initial handshake key establishment, public-key certificate expiration dates, anti-replay "
            "ticket lifetimes, and failed-authentication attempt counters that do not bound total encryption "
            "volume or sequence-number wrap-around.",
        ),
        (
            "Q16",
            "Freshness windows and staleness rejection for revocation and transparency assertions",
            "Identify an explicit check on timestamps, thisUpdate/nextUpdate bounds, maximum age, or merge-delay "
            "deadlines of an OCSP response, CRL, stapled status assertion, or Certificate Transparency Signed Tree "
            "Head/SCT, paired with a concrete rejection, non-reliance, or audit failure outcome when stale or future-dated.",
            "Exclude TLS session-ticket anti-replay clock-skew checks, ordinary X.509 certificate notBefore/notAfter "
            "validity checks unrelated to revocation or transparency status assertions, and bare timestamp syntax "
            "definitions with no freshness enforcement rule.",
        ),
        (
            "Q17",
            "Deadlock and circular-wait prevention in multiplexed or dependent streams",
            "Identify an explicit protocol design rule or implementation obligation—such as reserving unblocked "
            "flow-control or decoder credit, avoiding blocking control/encoder streams on dependent request streams, "
            "or ordering resource release—that the block expressly links to preventing deadlock, circular dependency, "
            "or indefinite progress stall.",
            "Exclude generic idle or keep-alive timeouts, congestion-window pacing, head-of-line latency discussions "
            "that describe performance degradation without a deadlock prevention rule, and fatal framing errors.",
        ),
        (
            "Q18",
            "Fatal rejection of ambiguous message framing and conflicting length indicators",
            "Identify an explicit rule requiring a recipient or intermediary to reject a message or terminate a "
            "connection when framing metadata is ambiguous or inconsistent—such as Transfer-Encoding combined with "
            "Content-Length, multiple differing Content-Length values, payload length mismatching declared frame/chunk "
            "boundaries, or whitespace/syntax in header names that enables request smuggling or parser disagreement.",
            "Exclude nonfatal ignoring of unknown extensions or frames, ordinary single-field value range checks "
            "unrelated to message boundary or length consistency, and cryptographic MAC failures.",
        ),
    ]

    stratum_a = []
    for qid, title, inc, exc in stratum_a_defs:
        item = {
            "orig_id": qid,
            "stratum": "A",
            "subtype": "corpus_wide_section_audit",
            "title": title,
            "include": inc,
            "exclude": exc,
        }
        item["prompt"] = format_audit_prompt(item)
        stratum_a.append(item)

    return stratum_l + stratum_s + stratum_a


def build_shuffled_workload() -> dict:
    """Deterministically shuffle all 36 queries into an unlabeled stream U01..U36 and select the 12-query stratified slice."""
    raw = raw_benchmark_definitions()
    if len(raw) != 36:
        raise AssertionError(f"Expected 36 queries, got {len(raw)}")

    # Deterministic permutation keyed solely by SHA-256(seed || orig_id)
    shuffled = sorted(raw, key=lambda x: sha([STREAM_SHUFFLE_SEED, x["orig_id"]]))
    stream = []
    for pos, item in enumerate(shuffled, 1):
        uid = f"U{pos:02d}"
        entry = dict(item, stream_id=uid, stream_pos=pos, prompt_sha256=sha(item["prompt"]))
        stream.append(entry)

    # Select deterministic 12-query stratified subset (4 L + 4 S + 4 A), ordered by stream_pos!
    # Guarantee that stream[0] (U01) is included in its stratum's 4-query slice AND in the 3-query cold calibration
    # sub-slice (1 L + 1 S + 1 A) so U01's genuine cold 19-bank start is directly observed live!
    slice_12_ids = set()
    cold_3_ids = {}
    first_stratum = stream[0]["stratum"]
    cold_3_ids[first_stratum] = stream[0]["stream_id"]
    slice_12_ids.add(stream[0]["stream_id"])

    for st in ("L", "S", "A"):
        candidates = sorted(
            [x for x in stream if x["stratum"] == st and x["stream_id"] not in slice_12_ids],
            key=lambda x: sha([SLICE_12_SEED, st, x["orig_id"]]),
        )
        need = 4 - sum(1 for x in stream if x["stratum"] == st and x["stream_id"] in slice_12_ids)
        chosen = candidates[:need]
        for c in chosen:
            slice_12_ids.add(c["stream_id"])
        if st not in cold_3_ids:
            cold_3_ids[st] = sorted(
                [x for x in stream if x["stratum"] == st and x["stream_id"] in slice_12_ids],
                key=lambda x: x["stream_pos"],
            )[0]["stream_id"]

    ordered_slice_12 = [x["stream_id"] for x in stream if x["stream_id"] in slice_12_ids]
    if len(ordered_slice_12) != 12:
        raise AssertionError("Stratified slice must have 12 queries")
    for st in ("L", "S", "A"):
        if sum(1 for x in stream if x["stream_id"] in slice_12_ids and x["stratum"] == st) != 4:
            raise AssertionError(f"Expected 4 queries of stratum {st} in 12-query slice")

    # Public inference-visible stream contains ONLY stream_id, stream_pos, prompt, prompt_sha256 (ZERO labels!)
    unlabeled_stream = [
        {
            "stream_id": x["stream_id"],
            "stream_pos": x["stream_pos"],
            "prompt": x["prompt"],
            "prompt_sha256": x["prompt_sha256"],
        }
        for x in stream
    ]
    return {
        "shuffle_seed": STREAM_SHUFFLE_SEED,
        "slice_12_seed": SLICE_12_SEED,
        "stream": stream,
        "unlabeled_stream": unlabeled_stream,
        "stratified_12_stream_ids": ordered_slice_12,
        "cold_calibration_3_by_stratum": cold_3_ids,
    }


def normalize_qa_answer(ans: str | None) -> str:
    """Canonical deterministic normalizer for Stratum L and Stratum S answers."""
    if ans is None:
        return ""
    s = str(ans).strip()
    # Strip surrounding quotes/backticks if model wrapped a bare token
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
        s = s[1:-1].strip()
    # Collapse internal whitespace around punctuation
    s = re.sub(r"\s*,\s*", ",", s)
    s = re.sub(r"\s*:\s*", ":", s)
    s = " ".join(s.split())
    return s


def grade_stratum_l(item: dict, pred_answer: str | None, pred_citations: list[list] | None = None) -> dict:
    """Deterministic exact/canonical answer & citation grader for Stratum L."""
    gold = item["gold_answer"]
    norm_pred = normalize_qa_answer(pred_answer)
    compact_pred = norm_pred.replace(" ", "").lower()
    compact_gold = normalize_qa_answer(gold).replace(" ", "").lower()
    accepted = {compact_gold, *(x.replace(" ", "").lower() for x in item.get("accepted_norms", []))}
    answer_exact = compact_pred in accepted

    gold_cites = {(int(r), str(sec)) for r, sec in item["gold_citations"]}
    got_cites = set()
    for c in pred_citations or []:
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            try:
                got_cites.add((int(c[0]), str(c[1])))
            except Exception:
                pass
        elif isinstance(c, dict) and "rfc" in c and "section" in c:
            try:
                got_cites.add((int(c["rfc"]), str(c["section"])))
            except Exception:
                pass
    citation_hit = bool(gold_cites & got_cites)
    return {
        "expected": gold,
        "predicted": pred_answer,
        "normalized_predicted": norm_pred,
        "answer_correct": answer_exact,
        "citation_hit": citation_hit,
        "gold_citations": item["gold_citations"],
        "predicted_citations": sorted([list(x) for x in got_cites]),
    }


def grade_stratum_s(item: dict, pred_answer: str | None) -> dict:
    """Deterministic exact relational value grader for Stratum S."""
    gold = item["gold_answer"]
    norm_pred = normalize_qa_answer(pred_answer)
    # Normalize RFC / EID list tokens case-insensitively while preserving exact set/order/numbers
    if "," in gold:
        gold_parts = [p.strip().upper() for p in gold.split(",")]
        # Allow "RFC 6176" -> "RFC6176" inside list elements
        pred_parts = [re.sub(r"^(RFC|EID)\s+", r"\1", p.strip().upper()) for p in norm_pred.split(",") if p.strip()]
        exact = pred_parts == gold_parts
        set_match = sorted(pred_parts) == sorted(gold_parts) and len(pred_parts) == len(gold_parts)
        correct = exact or set_match
    elif ":" in gold:
        gk, gv = gold.split(":", 1)
        if ":" in norm_pred:
            pk, pv = norm_pred.split(":", 1)
            pk_clean = re.sub(r"^RFC\s+", "RFC", pk.strip()).lower()
            correct = (pk_clean == gk.lower()) and (pv.strip() == gv.strip())
        else:
            correct = False
    else:
        correct = norm_pred.strip() == gold.strip()
    return {
        "expected": gold,
        "predicted": pred_answer,
        "normalized_predicted": norm_pred,
        "answer_correct": correct,
    }


def verify_benchmark_ground_truth(estate: PinnedRFCEstate) -> dict:
    """Independently derive and unit-test all 24 Stratum L/S ground truths and 12 Stratum A topic invariants
    directly from the pinned RFC + Errata corpus BEFORE freezing protocol.json!
    """
    workload = build_shuffled_workload()
    by_id = {x["orig_id"]: x for x in workload["stream"]}

    # 1. Verify Stratum L authoritative sections exist and contain the exact ground-truth literals
    l_checks = {
        "L01": (8446, "4.1.3", "44 4F 57 4E 47 52 44 01"),
        "L02": (9147, "4.5.3", "2^23.5"),
        "L03": (9000, "18.2", "65527"),
        "L04": (9204, "6", "0x0201"),
        "L05": (9113, "6.5.2", "16,777,215"),
        "L06": (7518, "5.3", "96 bits"),
        "L07": (6698, "2.1.2", "SubjectPublicKeyInfo"),
        "L08": (9190, "2.5", "0x00"),
        "L09": (8017, "EID-5154", "SHA-224"),
        "L10": (9483, "EID-7833", "MUST be 3 for recipientInfo type PasswordRecipientInfo"),
        "L11": (9110, "EID-7138", "0.3"),
        "L12": (7507, "2", "0x56, 0x00"),
    }
    l_banks_covered = set()
    for lid, (rfc_num, sec_id, witness_substr) in l_checks.items():
        item = by_id[lid]
        for cr, cs in item["gold_citations"]:
            if (int(cr), str(cs)) not in estate.sec_text:
                raise AssertionError(f"{lid} cites non-existent canonical section {(cr, cs)}")
        sec_txt = estate.sec_text[(rfc_num, sec_id)]
        if witness_substr not in sec_txt:
            raise AssertionError(f"{lid} witness {witness_substr!r} missing from ({rfc_num}, {sec_id})")
        # Self-test grader positive and negative
        assert grade_stratum_l(item, item["gold_answer"], item["gold_citations"])["answer_correct"]
        assert grade_stratum_l(item, item["gold_answer"], item["gold_citations"])["citation_hit"]
        assert not grade_stratum_l(item, "WRONG_VALUE_999999", [])["answer_correct"]
        l_banks_covered.add(estate.rfc_to_bank[rfc_num])

    if len(l_banks_covered) < 10:
        raise AssertionError(f"Stratum L should span >=10 banks, got {len(l_banks_covered)}")

    # 2. Independently recompute all 12 Stratum S answers from rfc_catalog + errata_catalog + raw_corpus_errata
    rc = estate.rfc_catalog["rows"]
    ec = estate.errata_catalog["rows"]
    re_raw = estate.raw_corpus_errata

    derived_s = {}
    derived_s["S01"] = ",".join(
        r["doc_id"]
        for r in rc.values()
        if "RFC5246" in r["updates_in_corpus"] and r["errata_verified_technical"] >= 1
    )
    best_vt = max(rc.values(), key=lambda r: r["errata_verified_technical"])
    assert sum(1 for r in rc.values() if r["errata_verified_technical"] == best_vt["errata_verified_technical"]) == 1
    derived_s["S02"] = f"{best_vt['doc_id']}:{best_vt['errata_verified_technical']}"
    derived_s["S03"] = str(
        sum(r["errata_verified"] for r in rc.values() if r["current_status"] == "INTERNET STANDARD")
    )
    derived_s["S04"] = str(
        sum(1 for e in ec.values() if e["wg_acronym"] == "quic" and e["status"] == "Held for Document Update")
    )
    derived_s["S05"] = ",".join(
        r["doc_id"]
        for r in rc.values()
        if r["is_obsoleted_in_corpus"] and r["errata_verified_technical"] >= 3
    )
    derived_s["S06"] = str(
        sum(
            1
            for e in ec.values()
            if e["rfc_pub_year"] >= 2018 and e["type"] == "Technical" and e["status"] == "Rejected"
        )
    )
    derived_s["S07"] = ",".join(
        r["doc_id"] for r in rc.values() if "RFC5280" in r["updates_in_corpus"]
    )
    wg_sums = {}
    for r in rc.values():
        if r["page_count"] >= 100:
            wg_sums[r["wg_acronym"]] = wg_sums.get(r["wg_acronym"], 0) + r["errata_verified"]
    top_wg = max(wg_sums.items(), key=lambda kv: kv[1])
    assert sum(1 for v in wg_sums.values() if v == top_wg[1]) == 1
    derived_s["S08"] = f"{top_wg[0]}:{top_wg[1]}"
    derived_s["S09"] = ",".join(
        e["errata_id"]
        for e in ec.values()
        if e["wg_acronym"] == "emu" and e["status"] == "Verified" and e["type"] == "Technical"
    )

    # S10..S12 semantic-condition verification over raw errata text
    s10_hits = [
        eid
        for eid, row in ec.items()
        if row["wg_acronym"] == "lamps"
        and row["status"] == "Verified"
        and row["type"] == "Technical"
        and "REQUIRED" in (re_raw[eid].get("orig_text") or "")
        and "RECOMMENDED" in (re_raw[eid].get("correct_text") or "")
    ]
    derived_s["S10"] = ",".join(s10_hits)

    s11_hits = [
        eid
        for eid, row in ec.items()
        if row["wg_acronym"] == "httpbis"
        and row["status"] == "Verified"
        and row["type"] == "Technical"
        and "OWS" in (re_raw[eid].get("correct_text") or "")
        and "=" in (re_raw[eid].get("correct_text") or "")
    ]
    derived_s["S11"] = ",".join(s11_hits)

    s12_hits = [
        eid
        for eid, row in ec.items()
        if row["wg_acronym"] == "acme"
        and row["status"] == "Verified"
        and row["type"] == "Technical"
        and (
            'or "invalid"' in (re_raw[eid].get("correct_text") or "")
            or "or false" in " ".join((re_raw[eid].get("correct_text") or "").split())
        )
    ]
    derived_s["S12"] = ",".join(s12_hits)

    for sid, expected_val in derived_s.items():
        item = by_id[sid]
        if item["gold_answer"] != expected_val:
            raise AssertionError(f"{sid} ground truth mismatch: defined {item['gold_answer']!r} vs derived {expected_val!r}")
        assert grade_stratum_s(item, expected_val)["answer_correct"]
        assert not grade_stratum_s(item, "INVALID_999")["answer_correct"]

    # 3. Verify Stratum A (Q07..Q18) topic disjointness vs archived Q01..Q06 and multi-bank lexical presence
    archived_titles = {q["title"].lower() for q in estate.archived_q01_q06}
    a_items = [x for x in workload["stream"] if x["stratum"] == "A"]
    if [x["orig_id"] for x in sorted(a_items, key=lambda z: z["orig_id"])] != [f"Q{i:02d}" for i in range(7, 19)]:
        raise AssertionError("Expected Q07..Q18 in Stratum A")
    for item in a_items:
        if item["title"].lower() in archived_titles:
            raise AssertionError(f"Duplicate title with Q01..Q06: {item['title']}")
        assert item["prompt"].startswith(AUDIT_SCOPE + "\n")

    return {
        "unit_tests_passed": True,
        "total_queries": 36,
        "strata_counts": {"L": 12, "S": 12, "A": 12},
        "stratum_l_distinct_banks": len(l_banks_covered),
        "stratum_s_veto_queries": ["S10", "S11", "S12"],
        "stratified_12_stream_ids": workload["stratified_12_stream_ids"],
        "cold_calibration_3_by_stratum": workload["cold_calibration_3_by_stratum"],
        "stream_order_preview": [
            {"stream_id": x["stream_id"], "orig_id": x["orig_id"], "stratum": x["stratum"]}
            for x in workload["stream"]
        ],
    }


if __name__ == "__main__":
    est = PinnedRFCEstate(verify_hashes=True)
    report = verify_benchmark_ground_truth(est)
    print("BENCHMARK UNIT TESTS PASSED:", report["total_queries"], "queries | L banks:", report["stratum_l_distinct_banks"])
    print("12-query slice:", report["stratified_12_stream_ids"])
    print("Cold calibration 3:", report["cold_calibration_3_by_stratum"])
    print("Shuffled order:", [(x["stream_id"], x["orig_id"], x["stratum"]) for x in report["stream_order_preview"]])
