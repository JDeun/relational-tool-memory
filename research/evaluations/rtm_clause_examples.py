"""Development clauses for composing matched pipeline release notices."""

TRAIN = (
    (
        "the client uploading transaction batches",
        "the server accepting transaction batches",
        "adopted a new batch format",
        "retained the original batch format",
    ),
    (
        "the broker forwarding status events",
        "the service ingesting status events",
        "switched to a revised event schema",
        "continued using the existing event schema",
    ),
    (
        "the agent transmitting usage counters",
        "the collector receiving usage counters",
        "installed an updated telemetry library",
        "kept its previous telemetry library",
    ),
    (
        "the job exporting inventory records",
        "the job importing inventory records",
        "migrated to a different column layout",
        "stayed with the original column layout",
    ),
    (
        "the application publishing order updates",
        "the worker consuming order updates",
        "upgraded its messaging framework",
        "left its messaging framework unchanged",
    ),
    (
        "the process writing audit logs",
        "the process reading audit logs",
        "began using a revised timestamp format",
        "still uses the previous timestamp format",
    ),
    (
        "the gateway relaying sensor readings",
        "the endpoint taking in sensor readings",
        "received a software patch",
        "remained on the same software build",
    ),
    (
        "the component emitting trace spans",
        "the component collecting trace spans",
        "replaced its tracing library",
        "preserved its existing tracing library",
    ),
    (
        "the utility posting delivery notices",
        "the handler accepting delivery notices",
        "moved to a new protocol version",
        "did not change its protocol version",
    ),
    (
        "the task pushing customer profiles",
        "the task fetching customer profiles",
        "changed how profile identifiers are encoded",
        "kept the encoding of profile identifiers intact",
    ),
    (
        "the producer streaming price quotes",
        "the consumer reading price quotes",
        "adopted a different decimal representation",
        "retained the same decimal representation",
    ),
    (
        "the daemon dispatching work requests",
        "the scheduler taking delivery of work requests",
        "started running a newer executable",
        "continued running the same executable",
    ),
    (
        "the tool supplying catalog entries",
        "the indexer loading catalog entries",
        "changed its text encoding",
        "made no changes to its text encoding",
    ),
    (
        "the module submitting payment details",
        "the processor accepting payment details",
        "transitioned to a revised message layout",
        "retained the established message layout",
    ),
    (
        "the adapter sending record updates",
        "the listener receiving record updates",
        "switched to a replacement serialization module",
        "kept its original serialization module",
    ),
    (
        "the program distributing configuration snapshots",
        "the program downloading configuration snapshots",
        "switched to a different compression format",
        "did not alter its compression format",
    ),
)

CALIBRATION = (
    (
        "the node that broadcasts routing updates",
        "the node that receives routing updates",
        "no longer runs the original software version",
        "has not changed its original software version",
    ),
    (
        "the application that hands off invoice data",
        "the application that takes in invoice data",
        "revised the format of invoice dates",
        "did not revise the format of invoice dates",
    ),
    (
        "the service that delivers notification payloads",
        "the service that accepts notification payloads",
        "now runs a patched notification library",
        "has yet to update its notification library",
    ),
    (
        "the routine that outputs measurement records",
        "the routine that reads measurement records",
        "uses a new representation for missing values",
        "still uses the original representation for missing values",
    ),
    (
        "the connector that pushes changes downstream",
        "the connector that ingests incoming changes",
        "rolled back to an earlier software revision",
        "remained on its installed software revision",
    ),
    (
        "the process that feeds rows into the queue",
        "the process that extracts rows from the queue",
        "no longer uses the old row format",
        "continues to use the old row format",
    ),
    (
        "the plugin that uploads diagnostic reports",
        "the plugin that imports diagnostic reports",
        "replaced the package handling report metadata",
        "left the package handling report metadata untouched",
    ),
    (
        "the device that transmits location packets",
        "the station that captures location packets",
        "has begun using a different coordinate encoding",
        "has not changed the encoding of coordinates",
    ),
)
