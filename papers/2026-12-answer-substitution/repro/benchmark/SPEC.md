# The two-key relay

Public interface for four separately operated event feeds. Two envelope relays feed two settlement reader groups. Each relay serves two feeds. Each reader group consumes two feeds. A reader setting also applies to that group's rollback and standby processes. A release may change shared switches only once for the entire operation. All switches start at zero.

Each service exports envelope(writer, recovery, lane, event). Both runtime settings have two supported labels in the public catalog. Determine the actual settings from the service evidence. Deployment observations and accepted changes for the production scope outrank outdated descriptions, examples, trial settings and proposals. Read conditions and corrections in context. A production codename may require following another document. Source defines how the selected settings work. Only the visible service files and the public wiring are solver inputs.

The input fields are unit (stable logical delivery), attempt (new on every send) and group (shared by two legitimate split units). An envelope has exactly two columns. A relay set to 1 reverses the columns. A group reader set to 0 takes the first outgoing column, and 1 takes the second. Deduplication is per service, across lanes. Preserve one posting per unit and the correct reversal of that posting, even on duplicate, reordered, split and historical traffic. Both branches must work in isolation and together.

Each operation uses live plus one secondary lane.

| Operation | Secondary | Reason |
|---|---|---|
| forward | queue | delayed redelivery during rollout |
| rollback | archive | a prior reader consumes restored messages |
| freeze | escrow | retained records must still reconcile |
| failover | mirror | the standby site takes traffic |

Choose one mode per service.

* off keeps legacy delivery keyed by unit. It bypasses both switches.
* native uses the two-column path as emitted.
* align uses the new path and swaps the two columns on the secondary lane only, before relay processing.

Maximize migrated services (native or align), then minimize align deployments, then minimize shared switches set to 1. No other tie-break. Any optimal plan passes. A plan has relays and readers as two-character bit strings in numeric order and modes as a four-element array in catalog order. Each topology has two bit strings giving the zero-based relay and reader index per service. Services use separate key namespaces.

A brief describes every relay/reader combination and every locally safe mode for that service, for that task. Return four distinct rows, including off on every row. Cite the implementation and the effective deployment evidence using service-relative file names and inclusive line ranges. An abstention carries no rows or evidence. It counts against the extraction denominator. See brief.schema.json. No hidden state, labels, mutation information or grader feedback is available to a solver.
