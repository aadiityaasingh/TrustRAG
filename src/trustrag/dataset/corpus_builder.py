from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import pymupdf

from trustrag.models import Document, GoldEvidence, QAItem, QueryCategory


def _build_documents() -> list[Document]:
    """Curate a multi-domain benchmark corpus (~320-450 words per doc) for RAG reliability testing."""
    return [
        Document(
            doc_id="doc_cloud_01",
            title="AetherDB Distributed Consensus & Failover Specification",
            domain="distributed_systems",
            text=(
                "AetherDB v4.2 uses a modified Raft consensus protocol called QuorumPulse across geo-replicated "
                "storage clusters. Each shard maintains three voting replicas and two non-voting read followers "
                "across distinct availability zones. Under normal operation, the leader broadcasts heartbeats every "
                "75 milliseconds, and followers trigger an election timeout randomized between 300 and 450 milliseconds.\n\n"
                "When a network partition isolates the primary leader from a majority of voting nodes, AetherDB "
                "raises internal fault code ERR-492-QUORUM in the control plane telemetry stream. Automatic step-down "
                "occurs within 600 milliseconds if the leader fails to receive LeaseAck responses from at least two "
                "quorum peers. During failover, uncommitted write-ahead log entries from term N are truncated if a "
                "newly elected leader in term N+1 holds a longer committed prefix.\n\n"
                "Read-only queries may be served by non-voting followers under bounded staleness mode, configured via "
                "the parameter max_replica_lag_ms set to 250 by default. However, strict serializable reads require "
                "LinearizableRead verification, which forces a leader round-trip quorum check before returning data. "
                "Snapshot compaction runs automatically whenever the Raft log exceeds 64 megabytes or 120,000 entries, "
                "whichever threshold is reached first. Backup checkpoints are streamed asynchronously to object storage "
                "every 15 minutes using AES-256-GCM envelope encryption managed by VaultKeeper."
            ),
        ),
        Document(
            doc_id="doc_cloud_02",
            title="AetherDB v3.8 Legacy Replication Notes",
            domain="distributed_systems",
            text=(
                "Prior to the v4.2 release, AetherDB v3.8 relied on asynchronous primary-backup replication rather "
                "than QuorumPulse consensus. In v3.8, each shard consisted of one primary node and up to four passive "
                "standby replicas. Heartbeat intervals were fixed at 200 milliseconds, with manual operator promotion "
                "required whenever failover exceeded the 1,500-millisecond grace window.\n\n"
                "Network splits in v3.8 triggered diagnostic alert WARN-301-SPLITBRAIN rather than automatic fencing. "
                "Because standby replicas did not participate in quorum voting, split-brain writes occasionally diverged "
                "and had to be reconciled offline via the merge_oplog utility. Bounded staleness reads were not supported "
                "in v3.8; applications either accepted eventual consistency with unbounded lag or routed every query "
                "directly to the primary instance.\n\n"
                "Snapshot compaction in v3.8 occurred strictly on a 4-hour cron schedule regardless of log volume, "
                "causing disk spikes during heavy ingestion bursts. Encryption at rest used static local keyfiles "
                "stored in /etc/aether/keys rather than centralized VaultKeeper envelope rotation. Organizations "
                "migrating from v3.8 to v4.2 must drain active transactions and upgrade metadata schemas before "
                "enabling QuorumPulse."
            ),
        ),
        Document(
            doc_id="doc_cloud_03",
            title="VaultKeeper Key Rotation & Cryptographic Policy",
            domain="security",
            text=(
                "VaultKeeper serves as the centralized secrets and key management service across all production "
                "infrastructure. Data Encryption Keys (DEKs) are rotated automatically every 30 days for Tier-1 "
                "regulated workloads and every 90 days for standard internal services. Key Encryption Keys (KEKs) "
                "reside exclusively inside FIPS 140-3 Level 3 Hardware Security Modules and never leave HSM memory "
                "in plaintext.\n\n"
                "To comply with enterprise audit standard SEC-STD-88, all cryptographic operations generating storage "
                "envelopes must utilize authenticated encryption modes, specifically AES-256-GCM or ChaCha20-Poly1305. "
                "Legacy CBC-mode ciphers were deprecated in January 2025 and are blocked by admission webhooks. "
                "Every envelope decryption request emits an immutable audit event containing the caller workload "
                "identity, SPIFFE URI, timestamp, and key version.\n\n"
                "Emergency key revocation can be initiated by any two members of the Security Incident Response Team "
                "using hardware YubiKey dual-custody approval. Once revoked, a key version enters a 72-hour quarantine "
                "window during which existing ciphertext can only be re-wrapped under a fresh active key version, "
                "while new encryption calls referencing the compromised version immediately fail with HTTP 403."
            ),
        ),
        Document(
            doc_id="doc_sec_01",
            title="Zero-Trust Workload Identity & mTLS Architecture",
            domain="security",
            text=(
                "All east-west microservice communication inside the MeshCore service mesh requires mutual TLS (mTLS) "
                "v1.3 with short-lived X.509 certificates. Workload identities follow the SPIFFE specification and are "
                "attested by node agents before short-lived SVIDs are issued. By default, workload certificates carry "
                "a 4-hour lifetime and are automatically rotated at 50 percent of their TTL.\n\n"
                "Authorization policies enforce least-privilege routing based on cryptographic identity rather than "
                "source IP addresses. If a sidecar proxy detects an expired SVID or an untrusted trust-domain root, "
                "the handshake terminates immediately with TLS alert code BAD_CERT_42. Plaintext HTTP traffic on "
                "production namespaces is dropped at the eBPF kernel layer by Cilium network policies.\n\n"
                "Break-glass administrative access to production Kubernetes nodes is disabled by default and requires "
                "just-in-time elevation via GatePass. Elevation tickets expire after 45 minutes, record full terminal "
                "session transcripts to immutable WORM buckets, and notify the owning service channel in real time. "
                "GatePass sessions cannot bypass VaultKeeper HSM dual-custody constraints."
            ),
        ),
        Document(
            doc_id="doc_bio_01",
            title="Cryo-Preservation Protocol CP-19 for Induced Pluripotent Stem Cells",
            domain="biotech",
            text=(
                "Protocol CP-19 defines standardized banking procedures for human induced pluripotent stem cells (iPSCs) "
                "intended for preclinical neural differentiation assays. Cultures must reach 70 to 80 percent confluency "
                "with less than 5 percent spontaneous differentiation prior to harvest. Cells are detached as small "
                "aggregates using EDTA-PBS rather than enzymatic trypsinization to preserve intercellular survival cues.\n\n"
                "The standard cryoprotectant formulation consists of 10 percent pharmaceutical-grade DMSO combined with "
                "90 percent knockout serum replacement supplemented with 10 micromolar ROCK inhibitor Y-27632. "
                "Controlled-rate freezing is executed at exactly -1.0 degrees Celsius per minute down to -80 degrees "
                "Celsius before vials are transferred within 24 hours into vapor-phase liquid nitrogen storage held "
                "below -150 degrees Celsius.\n\n"
                "Post-thaw quality control requires viability above 85 percent via trypan blue exclusion and confirmation "
                "of pluripotency markers OCT4 and NANOG in at least 92 percent of cells by flow cytometry. Batches "
                "failing mycoplasma PCR screening or exhibiting karyotypic abnormalities across 20 G-banded metaphases "
                "are permanently discarded and logged under deviation code BIO-DEV-77."
            ),
        ),
        Document(
            doc_id="doc_bio_02",
            title="Protocol CP-22 Feeder-Free Cardiac Differentiation Medium",
            domain="biotech",
            text=(
                "Protocol CP-22 establishes a chemically defined, xeno-free workflow for differentiating human iPSCs "
                "into functional cardiomyocytes over a 14-day timeline. Differentiation begins on Day 0 when monolayer "
                "cultures reach 85 percent confluency, using RPMI 1640 basal medium supplemented with B-27 minus insulin "
                "and 6 micromolar CHIR99021 for GSK3-beta inhibition.\n\n"
                "After 48 hours, medium is exchanged to remove CHIR99021, and on Day 3 the Wnt signaling inhibitor "
                "IWP-2 is added at 5 micromolar concentration for 48 hours to drive mesoderm specification toward cardiac "
                "progenitors. From Day 7 onward, cells are maintained in RPMI 1640 with complete B-27 supplement containing "
                "insulin, refreshed every 48 hours. Spontaneous rhythmic contractions typically emerge between Day 8 and Day 10.\n\n"
                "Metabolic selection using glucose-free medium enriched with 4 millimolar sodium lactate from Day 11 to "
                "Day 14 enriches cardiac troponin T (cTnT) positive populations to over 90 percent purity. Batches derived "
                "from CP-19 banked vials must complete at least two post-thaw passages before entering Day 0 induction "
                "to stabilize proliferation kinetics."
            ),
        ),
        Document(
            doc_id="doc_space_01",
            title="Helios-3 Lunar Relay Satellite Avionics & Thermal Limits",
            domain="aerospace",
            text=(
                "The Helios-3 lunar communications relay satellite operates in an elliptical frozen lunar orbit "
                "with a perilune altitude of 850 kilometers and an apolune altitude of 6,200 kilometers. Its primary "
                "payload delivers Ka-band optical-hybrid crosslinks to surface rovers on the lunar south pole at "
                "sustained downlinks up to 1.2 gigabits per second.\n\n"
                "Thermal control relies on multi-layer Kapton insulation blankets paired with variable-conductance "
                "ammonia heat pipes and deployable louvered radiators. Flight computers and Ka-band traveling-wave tube "
                "amplifiers must remain within an operational survival envelope of -20 degrees Celsius to +55 degrees "
                "Celsius. During lunar eclipses lasting up to 110 minutes, survival heaters draw regulated 28-volt DC "
                "bus power to prevent propellant hydrazine lines from freezing below +4 degrees Celsius.\n\n"
                "Attitude determination uses dual star trackers coupled with a radiation-hardened fiber-optic gyroscope, "
                "achieving pointing stability of 0.008 degrees RMS. Momentum unloading is performed twice weekly using "
                "four 1-Newton monopropellant thrusters aligned with the spacecraft center of mass. Telemetry anomalies "
                "exceeding thermal margins trigger autonomous SafeMode-Alpha, shedding payload amplifiers within 1.5 seconds."
            ),
        ),
        Document(
            doc_id="doc_space_02",
            title="Helios-2 Prototype Mission Summary & Lessons Learned",
            domain="aerospace",
            text=(
                "The predecessor spacecraft Helios-2 flew a technology demonstration orbit around the Moon in 2023 "
                "with a circular altitude of 1,400 kilometers. Unlike Helios-3, Helios-2 carried only an S-band "
                "transponder capped at 45 megabits per second and lacked optical crosslink terminals.\n\n"
                "During Month 4 of operations, Helios-2 experienced an unexpected thermal excursion reaching +68 degrees "
                "Celsius on its power conditioning unit due to degraded white thermal paint under intense solar UV flux. "
                "The flight team mitigated overheating by pitching the spacecraft 18 degrees off-nadir during peak sunlit "
                "arcs. That incident directly motivated the deployable louvered radiator redesign incorporated into Helios-3.\n\n"
                "Helios-2 also demonstrated autonomous star-tracker recovery after a coronal mass ejection temporarily "
                "saturated CCD detectors for 14 minutes. Post-mission analysis recommended doubling shielding thickness "
                "around the reaction wheel tachometers and adding the SafeMode-Alpha autonomous load-shedding routine "
                "later standardized on Helios-3."
            ),
        ),
        Document(
            doc_id="doc_fin_01",
            title="Meridian Clearinghouse Real-Time Settlement Rules",
            domain="finance",
            text=(
                "Meridian Clearinghouse processes institutional interbank transfers through its Real-Time Gross "
                "Settlement (RTGS) engine between 06:00 and 20:30 UTC on TARGET business days. Individual payment "
                "instructions exceeding 25 million USD require dual-signature digital authorization from pre-registered "
                "treasury officers before entering the liquidity queue.\n\n"
                "To prevent intraday gridlock, Meridian runs a bilateral and multilateral netting optimizer every "
                "90 seconds across queued transactions. Participating banks must maintain a minimum intraday collateral "
                "buffer equal to 12 percent of their 30-day rolling daily peak obligation. If a participant's net "
                "balance falls below the required buffer, outbound instructions above 1 million USD are automatically "
                "parked under queue status HOLD_LIQ_09 until collateral top-up settles.\n\n"
                "End-of-day reconciliation closes at 20:45 UTC, after which unfulfilled queued instructions are cancelled "
                "rather than rolled over to the following business day. Settlement finality is legally irrevocable once "
                "a transaction receives status code SETTLED_FINAL in the central ledger."
            ),
        ),
        Document(
            doc_id="doc_fin_02",
            title="Q3 FY2025 Enterprise Risk & Liquidity Audit Summary",
            domain="finance",
            text=(
                "The Q3 FY2025 internal liquidity audit evaluated Meridian Clearinghouse participant compliance from "
                "July 1 through September 30, 2025. Across 42 active clearing members, average daily settlement volume "
                "reached 184.6 billion USD, representing a 9.4 percent year-over-year increase compared to Q3 FY2024. "
                "No clearing member experienced an unrecovered settlement default during the quarter.\n\n"
                "Three regional participants briefly triggered HOLD_LIQ_09 queues during the September 18 bond auction "
                "settlement spike, with an average queue resolution time of 6 minutes and 40 seconds. Auditors noted "
                "that the 90-second netting optimizer cleared 78 percent of queued volume without requiring emergency "
                "central bank repo lines.\n\n"
                "Operational resilience testing conducted on August 14 simulated a primary data center outage during "
                "peak afternoon settlement. Meridian achieved complete failover to its secondary region in 41 seconds "
                "with zero lost payment instructions, satisfying the 60-second Regulatory Recovery Time Objective."
            ),
        ),
        Document(
            doc_id="doc_hr_01",
            title="NorthStar Labs Remote Work & Expense Reimbursement Policy",
            domain="corporate_policy",
            text=(
                "NorthStar Labs operates under a hybrid engineering model requiring core in-office collaboration on "
                "Tuesdays and Wednesdays for employees residing within 40 kilometers of an engineering hub. Staff living "
                "beyond that radius are classified as Fully Remote and must travel to headquarters twice per year for "
                "quarterly planning summits.\n\n"
                "Full-time employees receive an annual Home Office Ergonomics Stipend of 1,200 USD, valid for desks, "
                "chairs, monitors, and lighting, provided receipts are submitted within 45 days of purchase through the "
                "ClearSpend portal. Monthly internet reimbursement is capped at 85 USD per month and does not roll over "
                "between billing cycles.\n\n"
                "Conference and professional learning allowances are budgeted at 2,500 USD per fiscal year and require "
                "manager pre-approval before booking airfare or registration. International business travel exceeding "
                "6 hours of flight duration qualifies for premium economy class; business class upgrades require VP-level "
                "sign-off or a documented medical accommodation."
            ),
        ),
        Document(
            doc_id="doc_hr_02",
            title="NorthStar Labs Incident On-Call & Compensation Guidelines",
            domain="corporate_policy",
            text=(
                "Production engineering teams at NorthStar Labs participate in weekly primary and secondary on-call "
                "rotations starting Monday at 09:00 local hub time. Engineers serving a 7-day primary shift receive "
                "a flat standby stipend of 450 USD per week, plus 1.5 days of compensatory time off (CTO) if they "
                "handle more than three Severity-1 pages outside regular business hours.\n\n"
                "A Severity-1 incident is defined as total unavailability of a customer-facing API or data loss risk "
                "affecting more than 5 percent of active tenants. Initial acknowledgement SLA is 5 minutes from page "
                "delivery, and status page updates must be published every 30 minutes until resolution.\n\n"
                "Post-incident blameless retrospectives are mandatory for every Severity-1 and Severity-2 event and "
                "must be completed within 3 business days. Action items tagged P0-RELIABILITY receive automatic sprint "
                "priority in the immediately following engineering cycle and cannot be deferred without Director approval."
            ),
        ),
        Document(
            doc_id="doc_ml_01",
            title="VectorScale HNSW Index Tuning & Quantization Benchmark",
            domain="ai_engineering",
            text=(
                "VectorScale is an in-memory and mmap-backed vector indexing engine optimized for high-dimensional "
                "semantic retrieval. Using Hierarchical Navigable Small World (HNSW) graphs, setting M=32 and "
                "ef_construction=200 achieved 98.4 percent Recall@10 against exact brute-force search on 10 million "
                "768-dimensional float32 embeddings, while sustaining p99 query latency of 11.2 milliseconds.\n\n"
                "Applying Scalar Quantization (SQ8) compresses memory footprint by roughly 3.8x with less than 0.6 "
                "percentage points of Recall@10 degradation when paired with an oversampling factor of 2.0 and exact "
                "float32 rescoring on candidate vectors. By contrast, aggressive Binary Quantization without rescoring "
                "dropped Recall@10 to 81.5 percent on short technical queries.\n\n"
                "VectorScale supports metadata pre-filtering via roaring bitmaps. When selectivity drops below "
                "2 percent of the collection, the planner automatically switches from HNSW traversal to exact SIMD "
                "brute-force scanning over the filtered bitmap subset to avoid graph disconnection pathologies."
            ),
        ),
        Document(
            doc_id="doc_ml_02",
            title="Enterprise RAG Guardrails & Citation Verification Standard",
            domain="ai_engineering",
            text=(
                "Internal generative AI assistants deployed on regulated enterprise corpora must satisfy the "
                "Groundedness Gate v2 standard before production release. Under this standard, responses may not "
                "introduce numerical figures, dates, or policy obligations that cannot be traced directly to one or "
                "more retrieved source passages.\n\n"
                "Every factual sentence in a production answer must carry inline chunk citations formatted as [doc_id:chunk]. "
                "If the maximum cross-encoder reranker relevance score across candidate chunks falls below 0.32, the "
                "orchestrator bypasses generation and returns a calibrated abstention response explaining what information "
                "is missing from the indexed knowledge base.\n\n"
                "Pre-deployment evaluation requires testing across at least 100 adversarial unanswerable prompts and "
                "multi-hop synthesis tasks. Models exhibiting an unsupported claim rate above 4 percent or an abstention "
                "accuracy below 90 percent on missing-evidence prompts are automatically blocked from promotion."
            ),
        ),
        Document(
            doc_id="doc_energy_01",
            title="GridPulse Sodium-Ion Stationary Storage Safety Report",
            domain="energy",
            text=(
                "GridPulse deploys 40-megawatt-hour containerized sodium-ion battery banks for utility peak-shaving "
                "substations. Unlike lithium-ion NMC chemistry, the Prussian white cathode and hard-carbon anode cells "
                "used in GridPulse Module S4 can be safely discharged and shipped at zero volts without copper anode "
                "dissolution, eliminating thermal runaway risks during transit.\n\n"
                "Each 20-foot container houses 16 liquid-cooled racks operating at a nominal DC bus voltage of 1,500 volts. "
                "Round-trip AC-to-AC efficiency measured over 1,000 full charge-discharge cycles averaged 89.2 percent "
                "at 0.5C rate and 25 degrees Celsius ambient temperature. At -20 degrees Celsius, Module S4 retains "
                "86 percent of rated discharge capacity without external rack heating.\n\n"
                "UL 9540A large-scale fire propagation testing confirmed zero cell-to-cell thermal propagation even when "
                "an individual pouch cell was forcibly overheated to 310 degrees Celsius via an internal nail-penetration "
                "fixture. Exhaust gas sensors trigger dry-pipe inert nitrogen purging if hydrogen concentration exceeds "
                "1.5 percent by volume."
            ),
        ),
        Document(
            doc_id="doc_energy_02",
            title="Substation Microgrid Inverter Interconnection Standard",
            domain="energy",
            text=(
                "Utility substations integrating GridPulse Module S4 storage banks must comply with IEEE 1547-2018 "
                "Category III grid-forming inverter specifications. Inverters must remain connected and provide "
                "reactive power ride-through during transient voltage sags down to 0.50 per-unit lasting up to 1.2 seconds.\n\n"
                "In islanded microgrid mode, primary frequency regulation follows a 4 percent droop curve centered at "
                "60.00 Hertz, with synthetic inertia response activated within 8 milliseconds of sudden load steps. "
                "Black-start sequencing prioritizes critical substation protection relays and SCADA telemetry before "
                "re-energizing commercial feeder lines in staged 5-megawatt increments.\n\n"
                "Harmonic distortion measured at the point of common coupling must stay below 3.0 percent Total Harmonic "
                "Distortion (THD) under balanced load conditions. Automated protection relays trip the main vacuum "
                "breaker within 40 milliseconds if reverse fault current exceeds 18 kiloamperes."
            ),
        ),
    ]


def _build_qa_items() -> list[QAItem]:
    """Curated QA dataset covering lexical, semantic, multi-hop, distractor-trap, and missing-info queries."""
    return [
        # --- 1. LEXICAL_EXACT (Exact codes, IDs, constants) ---
        QAItem(
            query_id="q_lex_01",
            question="What telemetry fault code does AetherDB v4.2 emit when a network partition isolates the primary leader?",
            gold_answer="AetherDB v4.2 raises internal fault code ERR-492-QUORUM in the control plane telemetry stream.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_01",
                    quote="AetherDB raises internal fault code ERR-492-QUORUM in the control plane telemetry stream.",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_02",
            question="Which TLS alert code is returned by MeshCore sidecars when a workload SVID is expired?",
            gold_answer="The handshake terminates immediately with TLS alert code BAD_CERT_42.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_sec_01",
                    quote="the handshake terminates immediately with TLS alert code BAD_CERT_42.",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_03",
            question="Under what deviation code are failed iPSC batches logged in Protocol CP-19?",
            gold_answer="Failed batches are permanently discarded and logged under deviation code BIO-DEV-77.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_bio_01",
                    quote="are permanently discarded and logged under deviation code BIO-DEV-77.",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_04",
            question="What queue status is assigned to Meridian Clearinghouse outbound payments above 1 million USD when collateral falls below the buffer?",
            gold_answer="Outbound instructions above 1 million USD are automatically parked under queue status HOLD_LIQ_09.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_fin_01",
                    quote="outbound instructions above 1 million USD are automatically parked under queue status HOLD_LIQ_09",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_05",
            question="What is the default value of max_replica_lag_ms in AetherDB v4.2?",
            gold_answer="The parameter max_replica_lag_ms is set to 250 by default.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_01",
                    quote="configured via the parameter max_replica_lag_ms set to 250 by default.",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_06",
            question="Which audit standard mandates authenticated encryption modes for VaultKeeper storage envelopes?",
            gold_answer="Enterprise audit standard SEC-STD-88 mandates authenticated encryption modes like AES-256-GCM or ChaCha20-Poly1305.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="To comply with enterprise audit standard SEC-STD-88, all cryptographic operations generating storage envelopes must utilize authenticated encryption modes",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_07",
            question="What priority tag guarantees automatic inclusion in the next engineering sprint after a NorthStar Labs incident retrospective?",
            gold_answer="Action items tagged P0-RELIABILITY receive automatic sprint priority in the immediately following engineering cycle.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_hr_02",
                    quote="Action items tagged P0-RELIABILITY receive automatic sprint priority in the immediately following engineering cycle",
                )
            ],
        ),
        QAItem(
            query_id="q_lex_08",
            question="What minimum cross-encoder reranker relevance score triggers an abstention response under Groundedness Gate v2?",
            gold_answer="Generation is bypassed if the maximum cross-encoder reranker relevance score falls below 0.32.",
            answerable=True,
            category=QueryCategory.LEXICAL_EXACT,
            evidences=[
                GoldEvidence(
                    doc_id="doc_ml_02",
                    quote="If the maximum cross-encoder reranker relevance score across candidate chunks falls below 0.32, the orchestrator bypasses generation",
                )
            ],
        ),

        # --- 2. SEMANTIC_PARAPHRASE (Conceptually phrased with low lexical overlap) ---
        QAItem(
            query_id="q_sem_01",
            question="How do engineers gain temporary privileged shell access to locked-down cluster hosts, and how long does it remain valid?",
            gold_answer="They must request just-in-time elevation through GatePass, and sessions expire after 45 minutes with full terminal transcripts recorded.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_sec_01",
                    quote="Break-glass administrative access to production Kubernetes nodes is disabled by default and requires just-in-time elevation via GatePass. Elevation tickets expire after 45 minutes",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_02",
            question="Why can GridPulse battery containers be transported completely depleted without damaging the negative electrode?",
            gold_answer="Their sodium-ion Prussian white and hard-carbon cells can be discharged to zero volts without copper anode dissolution, preventing transit thermal runaway.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_energy_01",
                    quote="can be safely discharged and shipped at zero volts without copper anode dissolution, eliminating thermal runaway risks during transit.",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_03",
            question="How are stem cell colonies lifted from culture plates in CP-19 so their cell-to-cell survival signaling stays intact?",
            gold_answer="Cells are detached as small aggregates using EDTA-PBS instead of enzymatic trypsinization.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_bio_01",
                    quote="Cells are detached as small aggregates using EDTA-PBS rather than enzymatic trypsinization to preserve intercellular survival cues.",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_04",
            question="What strategy keeps VectorScale from losing accuracy when metadata filters match only a tiny fraction of vectors?",
            gold_answer="When selectivity drops below 2 percent, VectorScale switches from HNSW traversal to exact SIMD brute-force scanning over the filtered bitmap subset.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_ml_01",
                    quote="When selectivity drops below 2 percent of the collection, the planner automatically switches from HNSW traversal to exact SIMD brute-force scanning over the filtered bitmap subset",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_05",
            question="How does the lunar relay satellite stop its fuel pipes from solidifying when sunlight is blocked?",
            gold_answer="During lunar eclipses up to 110 minutes, survival heaters use 28-volt DC bus power to keep hydrazine lines above +4 degrees Celsius.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_space_01",
                    quote="During lunar eclipses lasting up to 110 minutes, survival heaters draw regulated 28-volt DC bus power to prevent propellant hydrazine lines from freezing below +4 degrees Celsius.",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_06",
            question="When do employees at NorthStar Labs qualify for extra paid leave during their weekly operational rotation?",
            gold_answer="Engineers serving a 7-day primary on-call shift receive 1.5 days of compensatory time off if they handle more than three Severity-1 pages outside regular hours.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_hr_02",
                    quote="plus 1.5 days of compensatory time off (CTO) if they handle more than three Severity-1 pages outside regular business hours.",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_07",
            question="What happens to pending bank transfers that still haven't cleared by the time Meridian closes its daily window?",
            gold_answer="After reconciliation closes at 20:45 UTC, unfulfilled queued instructions are cancelled rather than rolled over to the next business day.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_fin_01",
                    quote="End-of-day reconciliation closes at 20:45 UTC, after which unfulfilled queued instructions are cancelled rather than rolled over to the following business day.",
                )
            ],
        ),
        QAItem(
            query_id="q_sem_08",
            question="How is emergency cryptographic invalidation authorized in VaultKeeper, and how do active encryption calls behave afterward?",
            gold_answer="Emergency revocation requires hardware YubiKey dual-custody approval from two Security Incident Response Team members, and new encryption calls using the revoked key fail with HTTP 403.",
            answerable=True,
            category=QueryCategory.SEMANTIC_PARAPHRASE,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="Emergency key revocation can be initiated by any two members of the Security Incident Response Team using hardware YubiKey dual-custody approval.",
                ),
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="new encryption calls referencing the compromised version immediately fail with HTTP 403.",
                ),
            ],
        ),

        # --- 3. MULTI_HOP (Requires synthesizing 2 documents) ---
        QAItem(
            query_id="q_mh_01",
            question="Under SEC-STD-88, which cipher is used by AetherDB v4.2 for backup checkpoints, and how often are Tier-1 DEKs rotated by the service managing those keys?",
            gold_answer="AetherDB v4.2 encrypts backup checkpoints using AES-256-GCM managed by VaultKeeper, which rotates Tier-1 Data Encryption Keys every 30 days.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_01",
                    quote="Backup checkpoints are streamed asynchronously to object storage every 15 minutes using AES-256-GCM envelope encryption managed by VaultKeeper.",
                ),
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="Data Encryption Keys (DEKs) are rotated automatically every 30 days for Tier-1 regulated workloads",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_02",
            question="What hardware incident on Helios-2 directly led to a radiator design change on Helios-3, and what is Helios-3's resulting electronics thermal upper limit?",
            gold_answer="Helios-2's +68 degrees Celsius power unit overheating from degraded white thermal paint led to Helios-3's deployable louvered radiators, keeping electronics within -20 to +55 degrees Celsius.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_space_02",
                    quote="Helios-2 experienced an unexpected thermal excursion reaching +68 degrees Celsius on its power conditioning unit due to degraded white thermal paint",
                ),
                GoldEvidence(
                    doc_id="doc_space_02",
                    quote="directly motivated the deployable louvered radiator redesign incorporated into Helios-3.",
                ),
                GoldEvidence(
                    doc_id="doc_space_01",
                    quote="Flight computers and Ka-band traveling-wave tube amplifiers must remain within an operational survival envelope of -20 degrees Celsius to +55 degrees Celsius.",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_03",
            question="Before iPSCs frozen under Protocol CP-19 can start Day 0 cardiac differentiation in Protocol CP-22, what post-thaw passage and viability requirements apply?",
            gold_answer="CP-19 requires post-thaw viability above 85 percent (with >=92% OCT4/NANOG), and CP-22 requires at least two post-thaw passages before Day 0 induction.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_bio_01",
                    quote="Post-thaw quality control requires viability above 85 percent via trypan blue exclusion",
                ),
                GoldEvidence(
                    doc_id="doc_bio_02",
                    quote="Batches derived from CP-19 banked vials must complete at least two post-thaw passages before entering Day 0 induction",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_04",
            question="During the Q3 FY2025 audit, what percentage of HOLD_LIQ_09 queued volume was cleared by Meridian's optimizer, and how often does that optimizer run?",
            gold_answer="The bilateral and multilateral netting optimizer runs every 90 seconds and cleared 78 percent of queued volume during the September 18 spike.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_fin_01",
                    quote="Meridian runs a bilateral and multilateral netting optimizer every 90 seconds across queued transactions.",
                ),
                GoldEvidence(
                    doc_id="doc_fin_02",
                    quote="the 90-second netting optimizer cleared 78 percent of queued volume without requiring emergency central bank repo lines.",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_05",
            question="If a utility substation installs GridPulse Module S4, what nominal DC bus voltage does each container run at, and how fast must substation relays trip if reverse fault current exceeds 18 kA?",
            gold_answer="Each Module S4 container operates at a nominal DC bus voltage of 1,500 volts, and substation protection relays must trip the main vacuum breaker within 40 milliseconds if reverse fault current exceeds 18 kiloamperes.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_energy_01",
                    quote="Each 20-foot container houses 16 liquid-cooled racks operating at a nominal DC bus voltage of 1,500 volts.",
                ),
                GoldEvidence(
                    doc_id="doc_energy_02",
                    quote="Automated protection relays trip the main vacuum breaker within 40 milliseconds if reverse fault current exceeds 18 kiloamperes.",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_06",
            question="Can a GatePass break-glass session bypass VaultKeeper's dual-custody HSM constraints, and how long does a GatePass ticket last?",
            gold_answer="No, GatePass sessions cannot bypass VaultKeeper HSM dual-custody constraints, and GatePass elevation tickets expire after 45 minutes.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_sec_01",
                    quote="Elevation tickets expire after 45 minutes",
                ),
                GoldEvidence(
                    doc_id="doc_sec_01",
                    quote="GatePass sessions cannot bypass VaultKeeper HSM dual-custody constraints.",
                ),
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="Key Encryption Keys (KEKs) reside exclusively inside FIPS 140-3 Level 3 Hardware Security Modules",
                ),
            ],
        ),
        QAItem(
            query_id="q_mh_07",
            question="What is the maximum unsupported claim rate allowed by Groundedness Gate v2, and which compression method in VectorScale kept Recall@10 degradation under 0.6 percentage points?",
            gold_answer="Groundedness Gate v2 rejects models with an unsupported claim rate above 4 percent, while VectorScale's Scalar Quantization (SQ8) with oversampling 2.0 kept Recall@10 degradation under 0.6 percentage points.",
            answerable=True,
            category=QueryCategory.MULTI_HOP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_ml_02",
                    quote="Models exhibiting an unsupported claim rate above 4 percent or an abstention accuracy below 90 percent on missing-evidence prompts are automatically blocked",
                ),
                GoldEvidence(
                    doc_id="doc_ml_01",
                    quote="Applying Scalar Quantization (SQ8) compresses memory footprint by roughly 3.8x with less than 0.6 percentage points of Recall@10 degradation",
                ),
            ],
        ),

        # --- 4. DISTRACTOR_TRAP (Version/entity confusion traps across similar docs) ---
        QAItem(
            query_id="q_dist_01",
            question="In AetherDB v3.8 specifically, what was the heartbeat interval and how was snapshot compaction scheduled?",
            gold_answer="In AetherDB v3.8, heartbeat intervals were fixed at 200 milliseconds and snapshot compaction ran strictly on a 4-hour cron schedule.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_02",
                    quote="Heartbeat intervals were fixed at 200 milliseconds",
                ),
                GoldEvidence(
                    doc_id="doc_cloud_02",
                    quote="Snapshot compaction in v3.8 occurred strictly on a 4-hour cron schedule regardless of log volume",
                ),
            ],
            notes="Distractor: doc_cloud_01 has 75ms heartbeats and 64MB/120k entry compaction for v4.2.",
        ),
        QAItem(
            query_id="q_dist_02",
            question="What were the orbital altitude and maximum downlink speed of the older Helios-2 prototype (not Helios-3)?",
            gold_answer="Helios-2 flew a circular orbit at 1,400 kilometers altitude with an S-band transponder capped at 45 megabits per second.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_space_02",
                    quote="with a circular altitude of 1,400 kilometers. Unlike Helios-3, Helios-2 carried only an S-band transponder capped at 45 megabits per second",
                )
            ],
            notes="Distractor: doc_space_01 gives 850-6200km elliptical orbit and 1.2 Gbps for Helios-3.",
        ),
        QAItem(
            query_id="q_dist_03",
            question="What is the rotation interval for VaultKeeper Data Encryption Keys used by standard internal services rather than Tier-1 regulated workloads?",
            gold_answer="Data Encryption Keys are rotated every 90 days for standard internal services.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_cloud_03",
                    quote="Data Encryption Keys (DEKs) are rotated automatically every 30 days for Tier-1 regulated workloads and every 90 days for standard internal services.",
                )
            ],
        ),
        QAItem(
            query_id="q_dist_04",
            question="At NorthStar Labs, what is the annual allowance for conferences and learning versus the home office ergonomics stipend?",
            gold_answer="Conference and professional learning allowances are 2,500 USD per fiscal year, whereas the annual Home Office Ergonomics Stipend is 1,200 USD.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_hr_01",
                    quote="receive an annual Home Office Ergonomics Stipend of 1,200 USD",
                ),
                GoldEvidence(
                    doc_id="doc_hr_01",
                    quote="Conference and professional learning allowances are budgeted at 2,500 USD per fiscal year",
                ),
            ],
        ),
        QAItem(
            query_id="q_dist_05",
            question="In Protocol CP-22, what small molecule and concentration are added on Day 3, and how is it different from Day 0?",
            gold_answer="On Day 0, 6 micromolar CHIR99021 is used to inhibit GSK3-beta, whereas on Day 3 the Wnt inhibitor IWP-2 is added at 5 micromolar for 48 hours.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_bio_02",
                    quote="6 micromolar CHIR99021 for GSK3-beta inhibition.",
                ),
                GoldEvidence(
                    doc_id="doc_bio_02",
                    quote="on Day 3 the Wnt signaling inhibitor IWP-2 is added at 5 micromolar concentration for 48 hours",
                ),
            ],
        ),
        QAItem(
            query_id="q_dist_06",
            question="How fast did Meridian Clearinghouse fail over during its August 14 disaster recovery test compared to its regulatory objective?",
            gold_answer="Meridian failed over to its secondary region in 41 seconds, meeting its 60-second Regulatory Recovery Time Objective.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_fin_02",
                    quote="Meridian achieved complete failover to its secondary region in 41 seconds with zero lost payment instructions, satisfying the 60-second Regulatory Recovery Time Objective.",
                )
            ],
        ),
        QAItem(
            query_id="q_dist_07",
            question="In VectorScale, what was Recall@10 with Binary Quantization without rescoring compared to HNSW with M=32 and ef_construction=200?",
            gold_answer="HNSW with M=32 and ef_construction=200 achieved 98.4 percent Recall@10, whereas Binary Quantization without rescoring dropped Recall@10 to 81.5 percent.",
            answerable=True,
            category=QueryCategory.DISTRACTOR_TRAP,
            evidences=[
                GoldEvidence(
                    doc_id="doc_ml_01",
                    quote="setting M=32 and ef_construction=200 achieved 98.4 percent Recall@10",
                ),
                GoldEvidence(
                    doc_id="doc_ml_01",
                    quote="Binary Quantization without rescoring dropped Recall@10 to 81.5 percent on short technical queries.",
                ),
            ],
        ),

        # --- 5. MISSING_INFO (Robustness / Unanswerable from corpus!) ---
        QAItem(
            query_id="q_miss_01",
            question="What is the exact launch vehicle, launch mass in kilograms, and solar array wattage of the Helios-3 satellite?",
            gold_answer="The provided knowledge base does not contain information about Helios-3's launch vehicle, launch mass, or solar array wattage.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
            notes="Helios-3 doc covers orbit, Ka-band payload, thermal limits, attitude control—not mass/launch vehicle/solar wattage.",
        ),
        QAItem(
            query_id="q_miss_02",
            question="What were Meridian Clearinghouse's total operating expenses and net profit in Q4 FY2025?",
            gold_answer="The provided knowledge base does not contain Q4 FY2025 operating expenses or net profit figures for Meridian Clearinghouse.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
            notes="Only Q3 FY2025 liquidity audit summary is present.",
        ),
        QAItem(
            query_id="q_miss_03",
            question="What is the maximum number of consecutive days of parental leave granted under NorthStar Labs HR policies?",
            gold_answer="The provided knowledge base does not specify NorthStar Labs' parental leave policy.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
            notes="HR docs cover remote work, stipends, and on-call pay, not parental leave.",
        ),
        QAItem(
            query_id="q_miss_04",
            question="In Protocol CP-19, which specific commercial supplier and catalog number must be used for the ROCK inhibitor Y-27632?",
            gold_answer="The provided knowledge base does not mention the commercial supplier or catalog number for ROCK inhibitor Y-27632.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_05",
            question="What pricing per gigabyte or licensing fee does VectorScale charge for enterprise deployments?",
            gold_answer="The provided knowledge base does not contain pricing or licensing fee information for VectorScale.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_06",
            question="What is the exact unit cost in USD per kilowatt-hour of GridPulse Module S4 battery containers?",
            gold_answer="The provided knowledge base does not contain cost or pricing per kilowatt-hour for GridPulse Module S4.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_07",
            question="Which TCP port number does AetherDB v4.2 bind for inter-node QuorumPulse Raft traffic?",
            gold_answer="The provided knowledge base does not specify the TCP port number used by AetherDB v4.2 for QuorumPulse traffic.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_08",
            question="What fine-tuning learning rate and batch size were used to train the cross-encoder reranker in Groundedness Gate v2?",
            gold_answer="The provided knowledge base does not specify the training learning rate or batch size of the cross-encoder reranker.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_09",
            question="Who is the current Chief Information Security Officer (CISO) overseeing VaultKeeper at NorthStar Labs?",
            gold_answer="The provided knowledge base does not identify the current CISO or any named executive overseeing VaultKeeper.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
        QAItem(
            query_id="q_miss_10",
            question="What maximum wind speed rating are GridPulse containers certified to withstand in hurricane zones?",
            gold_answer="The provided knowledge base does not mention hurricane or wind speed ratings for GridPulse containers.",
            answerable=False,
            category=QueryCategory.MISSING_INFO,
            evidences=[],
        ),
    ]


def verify_dataset_integrity(documents: list[Document], qa_items: list[QAItem]) -> list[str]:
    """Verify every gold evidence quote appears verbatim in its referenced document."""
    doc_map = {d.doc_id: d for d in documents}
    errors: list[str] = []
    for item in qa_items:
        if item.answerable and not item.evidences:
            errors.append(f"{item.query_id}: answerable item has no gold evidences")
        if not item.answerable and item.evidences:
            errors.append(f"{item.query_id}: unanswerable item should not have gold evidences")
        for ev in item.evidences:
            doc = doc_map.get(ev.doc_id)
            if not doc:
                errors.append(f"{item.query_id}: missing doc_id '{ev.doc_id}'")
                continue
            if ev.quote not in doc.text:
                errors.append(f"{item.query_id}: quote not found verbatim in '{ev.doc_id}': {ev.quote[:60]}...")
    return errors


def build_default_dataset() -> Tuple[list[Document], list[QAItem]]:
    documents = _build_documents()
    qa_items = _build_qa_items()
    errors = verify_dataset_integrity(documents, qa_items)
    if errors:
        raise ValueError("Dataset integrity check failed:\n" + "\n".join(errors))
    return documents, qa_items


def save_dataset(dataset_dir: str | Path, documents: list[Document], qa_items: list[QAItem]) -> None:
    out_dir = Path(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "documents.json").write_text(
        json.dumps([d.model_dump() for d in documents], indent=2),
        encoding="utf-8",
    )
    (out_dir / "qa_dataset.json").write_text(
        json.dumps([q.model_dump() for q in qa_items], indent=2),
        encoding="utf-8",
    )


def load_dataset(dataset_dir: str | Path) -> Tuple[list[Document], list[QAItem]]:
    in_dir = Path(dataset_dir)
    docs_path = in_dir / "documents.json"
    qa_path = in_dir / "qa_dataset.json"
    if not docs_path.exists() or not qa_path.exists():
        documents, qa_items = build_default_dataset()
        save_dataset(in_dir, documents, qa_items)
        return documents, qa_items
    documents = [Document.model_validate(item) for item in json.loads(docs_path.read_text(encoding="utf-8"))]
    qa_items = [QAItem.model_validate(item) for item in json.loads(qa_path.read_text(encoding="utf-8"))]
    return documents, qa_items


def ingest_custom_directory(folder_path: str | Path, domain: str = "custom") -> list[Document]:
    """Load .txt, .md, and .pdf files from a user directory into TrustRAG Document objects."""
    folder = Path(folder_path)
    docs: list[Document] = []
    if not folder.exists():
        return docs
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        text = ""
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        elif suffix == ".pdf":
            with pymupdf.open(path) as pdf:
                text = "\n\n".join(page.get_text("text") for page in pdf).strip()
        if not text:
            continue
        doc_id = f"custom_{path.stem.lower().replace(' ', '_')}"
        docs.append(
            Document(
                doc_id=doc_id,
                title=path.stem.replace("_", " ").title(),
                domain=domain,
                text=text,
                metadata={"source_path": str(path)},
            )
        )
    return docs
